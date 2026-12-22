"""The solid's cells, facets and field values as host numpy data for NeoFOAM's nodes."""

from typing import Any, cast

import numpy as np
from neofoam.postprocess.node import PatchDataSet


class SolidCells:
    """The solid's cells as NeoFOAM's ``InternalMesh``: centres and volumes (host numpy)."""

    def __init__(self, centres: np.ndarray, volumes: np.ndarray) -> None:
        self._centres, self._volumes = centres, volumes

    def positions(self) -> np.ndarray:
        return self._centres

    def volumes(self) -> np.ndarray:
        return self._volumes


class SolidFacets:
    """Boundary facets of one patch as NeoFOAM's ``BoundaryMesh``: centres, areas, normals."""

    def __init__(self, centres: np.ndarray, areas: np.ndarray, normals: np.ndarray) -> None:
        self._centres, self._areas, self._normals = centres, areas, normals

    def positions(self) -> np.ndarray:
        return self._centres

    def face_area_magnitudes(self) -> np.ndarray:
        return self._areas

    def face_areas(self) -> np.ndarray:
        return cast(np.ndarray, self._areas[:, None] * self._normals)

    def total_area(self) -> float:
        return float(self._areas.sum())


def solid_region(ctx: Any) -> Any:
    try:
        return ctx.models["solid"].region
    except KeyError:
        raise KeyError("postProcess: a solid source needs a solid region") from None


def dg0(region: Any) -> Any:
    from dolfinx import fem  # noqa: PLC0415

    return fem.functionspace(region.mesh.mesh, ("DG", 0))


def cell_means(region: Any, f: Any) -> np.ndarray:
    """The exact mean of the function ``f`` over every cell of this process."""
    import ufl  # noqa: PLC0415
    from dolfinx import fem  # noqa: PLC0415

    w = ufl.TestFunction(dg0(region))  # type: ignore[no-untyped-call]
    msh = region.mesh.mesh
    n = msh.topology.index_map(msh.topology.dim).size_local
    integral, volume = (fem.assemble_vector(fem.form(g * w * ufl.dx)).array[:n] for g in (f, 1.0))
    return cast(np.ndarray, integral / volume)


def of_all(region: Any, values: np.ndarray) -> np.ndarray:
    """The rows of every process, one after the other."""
    if region.comm.size == 1:
        return values
    return np.concatenate(region.comm.allgather(values))


def cell_values(region: Any, name: str) -> np.ndarray:
    """``T`` or ``D`` (n x 3), as cell means, or the von Mises stress of this process's cells."""
    from dolfinx import fem  # noqa: PLC0415

    msh = region.mesh.mesh
    n = msh.topology.index_map(msh.topology.dim).size_local
    if name == "T":
        if region.thermal is None:
            raise ValueError("postProcess: field 'T' needs the thermal problem")
        return cell_means(region, region.thermal.T)
    if region.mechanical is None:
        raise ValueError(f"postProcess: field {name!r} needs the mechanical problem")
    if name == "D":
        u = region.mechanical.u
        values = np.stack([cell_means(region, c) for c in u.split()], axis=1)
        return np.pad(values, ((0, 0), (0, 3 - values.shape[1])))
    f = fem.Function(dg0(region))
    f.interpolate(region.mechanical.von_mises())
    return cast(np.ndarray, f.x.array[:n].copy())


def solid_cells(region: Any) -> SolidCells:
    import ufl  # noqa: PLC0415
    from dolfinx import fem  # noqa: PLC0415

    W = dg0(region)
    n = region.mesh.mesh.topology.index_map(region.mesh.mesh.topology.dim).size_local
    test = ufl.TestFunction(W)  # type: ignore[no-untyped-call]
    volumes = fem.assemble_vector(fem.form(test * ufl.dx)).array[:n]
    centres = W.tabulate_dof_coordinates()[:n]
    return SolidCells(of_all(region, centres), of_all(region, volumes))


def own_facets(region: Any, patch: str) -> tuple[np.ndarray, np.ndarray]:
    """The patch's facets on this process's cells, and these cells."""
    topology = region.mesh.mesh.topology
    facets = region.mesh.facets(patch)
    topology.create_connectivity(topology.dim - 1, topology.dim)
    f2c = topology.connectivity(topology.dim - 1, topology.dim)
    cells = np.array([f2c.links(f)[0] for f in facets], dtype=np.int32)
    own = cells < topology.index_map(topology.dim).size_local
    return facets[own], cells[own]


def patch_facets(region: Any, patch: str) -> tuple[np.ndarray, np.ndarray, SolidFacets]:
    """The patch's facets on this process's cells, these cells and the facets' geometry."""
    from dolfinx import mesh as dmesh  # noqa: PLC0415

    msh = region.mesh.mesh
    tdim = msh.topology.dim
    facets, cells = own_facets(region, patch)
    vertices = dmesh.entities_to_geometry(msh, tdim - 1, facets, False)
    if vertices.shape[1] in (4, 9):  # quadrilateral, tensor ordering: area from the diagonals
        points = msh.geometry.x[vertices[:, :4]]
        cross = np.cross(points[:, 3] - points[:, 0], points[:, 2] - points[:, 1])
    else:  # triangle
        points = msh.geometry.x[vertices[:, :3]]
        cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / (2 * areas[:, None])
    inside = dmesh.compute_midpoints(msh, tdim, cells)
    centres = points.mean(axis=1)
    flip = np.einsum("fd,fd->f", normals, centres - inside) < 0
    normals[flip] *= -1
    return facets, cells, SolidFacets(centres, areas, normals)


def patch_data(region: Any, name: str, values: np.ndarray, facets: SolidFacets) -> PatchDataSet:
    """The values and facets of every process."""
    parts = (facets._centres, facets._areas, facets._normals)
    geometry = SolidFacets(*(of_all(region, part) for part in parts))
    return PatchDataSet(name=name, field=of_all(region, values), geometry=geometry)


def surface_points(region: Any, patch: str) -> tuple[Any, np.ndarray, SolidFacets]:
    """The integration points on a patch: in the reference facet, the (cell, local facet) pairs
    that have them and their places, areas and normals, facet by facet."""
    import basix  # noqa: PLC0415
    import ufl  # noqa: PLC0415
    from dolfinx import fem  # noqa: PLC0415
    from ufl.geometry import FacetJacobianDeterminant  # noqa: PLC0415

    msh = region.mesh.mesh
    tdim = msh.topology.dim
    facets, cells = own_facets(region, patch)
    msh.topology.create_connectivity(tdim, tdim - 1)
    c2f = msh.topology.connectivity(tdim, tdim - 1)
    local = [int(np.flatnonzero(c2f.links(c) == f)[0]) for c, f in zip(cells, facets)]
    entities = np.array([cells, local], dtype=np.int32).T.reshape(-1, 2)
    facet = basix.cell.subentity_types(msh.basix_cell())[tdim - 1][0]
    points, weights = basix.make_quadrature(facet, 4)
    place = [
        ufl.SpatialCoordinate(msh),  # type: ignore[no-untyped-call]
        ufl.FacetNormal(msh),  # type: ignore[no-untyped-call]
        FacetJacobianDeterminant(msh),  # type: ignore[no-untyped-call]
    ]
    points, weights = np.asarray(points), np.asarray(weights)
    x, normals, scale = (fem.Expression(e, points).eval(msh, entities) for e in place)
    areas = np.abs(scale.reshape(len(entities), len(weights))) * weights
    return points, entities, SolidFacets(rows3(x), areas.ravel(), rows3(normals))


def von_mises(principal: np.ndarray) -> np.ndarray:
    """The von Mises stress of each row of three principal stresses."""
    differences = principal - np.roll(principal, 1, axis=1)
    return np.sqrt(0.5 * (differences**2).sum(axis=1))  # type: ignore[no-any-return]


def rows3(values: np.ndarray) -> np.ndarray:
    """Vectors as rows of three components, zeros added."""
    rows = values.reshape(-1, values.shape[-1])
    return np.pad(rows, ((0, 0), (0, 3 - rows.shape[1])))
