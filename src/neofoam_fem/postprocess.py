# SPDX-License-Identifier: GPL-3.0-or-later
# NB: no ``from __future__ import annotations``: NeoFOAM injects the Context into a source's
# ``resolve`` by matching ``param.annotation is Context`` literally.
"""Post-processing sources of the solid: NeoFOAM's in-situ tables (``system/postProcess.yaml``)
for a solid region.

The sources hand NeoFOAM's nodes (selectors, ``max``, ``mean``, ``volIntegrate``,
``surfIntegrate``, ...) host numpy data on the solid's cells and boundary facets, so a solid
table is declared like a fluid one; ``post_catalog`` of NeoFOAM's MCP lists them once this
module is imported (the ``neofoam.plugins`` entry point does)::

    tables:
      - name: von_mises_max_cup
        source: {type: solidField, field: von_mises, body: cup}
        pipeline: [{type: max}]
      - name: reaction_top
        source: {type: solidReaction, patch: bell_top}
      - name: peak_stress
        source: {type: solidObjective, objective: peak_stress}
      - name: contact_force
        source: {type: solidContact, quantity: force}

Cell values are the exact means of ``T`` and the displacement ``D`` over the cell, so
``volIntegrate`` is the exact integral, and the von Mises stress at its centre;
facet values those of the adjacent cell, the traction ``sigma . n`` with the facet's outward
normal. The reaction is exact: the residual ``a(u, v) - L(v)`` summed over the patch's dofs.

``solidSurface`` takes the values on the patch itself: use it where they change steeply towards
the surface, such as the thermal stress of a heated face.

On several processes every one gets the data of all, so each node sees the whole solid; only the
first process writes the tables.

dolfinx is imported only when a table is evaluated: the plugin registers these sources in any
NeoFOAM environment, so a case and its tables can be authored (MCP) where dolfinx is missing.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Optional, cast

import numpy as np
from neofoam.framework.context import Context
from neofoam.postprocess import TableSet, TableWriter
from neofoam.postprocess.node import (
    AggregatedData,
    AggregatedDataSet,
    InternalDataSet,
    PatchDataSet,
    Source,
)

__all__ = [
    "SolidContact",
    "SolidField",
    "SolidObjective",
    "SolidPatch",
    "SolidReaction",
    "SolidSurface",
]

#: The cell fields a solid table can read.
CellField = Literal["T", "D", "von_mises"]


class _NoFile(TableWriter):  # type: ignore[misc]
    """Writes nothing."""

    type: Literal["none"] = "none"

    def open(self, path_stem: Path, *, append: bool) -> None:
        pass

    def write(self, time: float, result: AggregatedDataSet) -> None:
        pass


def write_on_first_process(tables: TableSet, comm: Any) -> None:
    """Every process evaluates the tables, the first one writes them. NeoFOAM's writer asks
    OpenFOAM for the process, which does not know that the solid runs on several."""
    if comm.rank > 0:
        tables.tables = [replace(table, writer=_NoFile()) for table in tables.tables]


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


def _region(ctx: Any) -> Any:
    try:
        return ctx.models["solid"].region
    except KeyError:
        raise KeyError("postProcess: a solid source needs a solid region") from None


def _dg0(region: Any) -> Any:
    from dolfinx import fem  # noqa: PLC0415

    return fem.functionspace(region.mesh.mesh, ("DG", 0))


def _cell_means(region: Any, f: Any) -> np.ndarray:
    """The exact mean of the function ``f`` over every cell of this process."""
    import ufl  # noqa: PLC0415
    from dolfinx import fem  # noqa: PLC0415

    w = ufl.TestFunction(_dg0(region))  # type: ignore[no-untyped-call]
    msh = region.mesh.mesh
    n = msh.topology.index_map(msh.topology.dim).size_local
    integral, volume = (fem.assemble_vector(fem.form(g * w * ufl.dx)).array[:n] for g in (f, 1.0))
    return cast(np.ndarray, integral / volume)


def _of_all(region: Any, values: np.ndarray) -> np.ndarray:
    """The rows of every process, one after the other."""
    if region.comm.size == 1:
        return values
    return np.concatenate(region.comm.allgather(values))


def _cell_values(region: Any, name: str) -> np.ndarray:
    """``T`` or ``D`` (n x 3), as cell means, or the von Mises stress of this process's cells."""
    from dolfinx import fem  # noqa: PLC0415

    msh = region.mesh.mesh
    n = msh.topology.index_map(msh.topology.dim).size_local
    if name == "T":
        if region.thermal is None:
            raise ValueError("postProcess: field 'T' needs the thermal problem")
        return _cell_means(region, region.thermal.T)
    if region.mechanical is None:
        raise ValueError(f"postProcess: field {name!r} needs the mechanical problem")
    if name == "D":
        u = region.mechanical.u
        values = np.stack([_cell_means(region, c) for c in u.split()], axis=1)
        return np.pad(values, ((0, 0), (0, 3 - values.shape[1])))
    f = fem.Function(_dg0(region))
    f.interpolate(region.mechanical.von_mises())
    return cast(np.ndarray, f.x.array[:n].copy())


def _cells(region: Any) -> SolidCells:
    import ufl  # noqa: PLC0415
    from dolfinx import fem  # noqa: PLC0415

    W = _dg0(region)
    n = region.mesh.mesh.topology.index_map(region.mesh.mesh.topology.dim).size_local
    test = ufl.TestFunction(W)  # type: ignore[no-untyped-call]
    volumes = fem.assemble_vector(fem.form(test * ufl.dx)).array[:n]
    centres = W.tabulate_dof_coordinates()[:n]
    return SolidCells(_of_all(region, centres), _of_all(region, volumes))


def _body_mask(region: Any, body: Optional[str], n: int) -> Optional[np.ndarray]:
    if body is None:
        return None
    mesh = region.mesh
    if body not in mesh.volumes:
        raise KeyError(f"postProcess: no body {body!r}; the mesh has {sorted(mesh.volumes)}")
    mask = np.zeros(n, dtype=np.int32)
    cells = mesh.cell_tags.find(mesh.volumes[body])
    mask[cells[cells < n]] = 1
    return mask


@Source.register
class SolidField(Source):  # type: ignore[misc]
    """A cell field of the solid (cell means), optionally on one body of the mesh::

    {type: solidField, field: von_mises, body: cup} | max
    """

    type: Literal["solidField"] = "solidField"
    field: CellField
    body: Optional[str] = None

    def resolve(self, ctx: Context) -> InternalDataSet:
        region = _region(ctx)
        values = _cell_values(region, self.field)
        mask = _body_mask(region, self.body, len(values))
        if mask is not None:
            mask = _of_all(region, mask)
        values = _of_all(region, values)
        return InternalDataSet(name=self.field, field=values, mask=mask, geometry=_cells(region))


def _own_facets(region: Any, patch: str) -> tuple[np.ndarray, np.ndarray]:
    """The patch's facets on this process's cells, and these cells."""
    topology = region.mesh.mesh.topology
    facets = region.mesh.facets(patch)
    topology.create_connectivity(topology.dim - 1, topology.dim)
    f2c = topology.connectivity(topology.dim - 1, topology.dim)
    cells = np.array([f2c.links(f)[0] for f in facets], dtype=np.int32)
    own = cells < topology.index_map(topology.dim).size_local
    return facets[own], cells[own]


def _patch_facets(region: Any, patch: str) -> tuple[np.ndarray, np.ndarray, SolidFacets]:
    """The patch's facets on this process's cells, these cells and the facets' geometry."""
    from dolfinx import mesh as dmesh  # noqa: PLC0415

    msh = region.mesh.mesh
    tdim = msh.topology.dim
    facets, cells = _own_facets(region, patch)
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


def _patch_data(region: Any, name: str, values: np.ndarray, facets: SolidFacets) -> PatchDataSet:
    """The values and facets of every process."""
    parts = (facets._centres, facets._areas, facets._normals)
    geometry = SolidFacets(*(_of_all(region, part) for part in parts))
    return PatchDataSet(name=name, field=_of_all(region, values), geometry=geometry)


@Source.register
class SolidPatch(Source):  # type: ignore[misc]
    """A field on the facets of one patch: ``T``, ``D``, ``von_mises`` (adjacent cell) or the
    ``traction`` ``sigma . n``; ``surfIntegrate`` of the traction is the patch force::

    {type: solidPatch, field: traction, patch: lugs} | surfIntegrate
    """

    type: Literal["solidPatch"] = "solidPatch"
    field: Literal["T", "D", "von_mises", "traction"]
    patch: str

    def resolve(self, ctx: Context) -> PatchDataSet:
        from dolfinx import fem  # noqa: PLC0415

        region = _region(ctx)
        _, cells, geometry = _patch_facets(region, self.patch)
        if self.field != "traction":
            values = _cell_values(region, self.field)[cells]
            return _patch_data(region, f"{self.field}_{self.patch}", values, geometry)
        if region.mechanical is None:
            raise ValueError("postProcess: the traction needs the mechanical problem")
        msh = region.mesh.mesh
        gdim = msh.geometry.dim
        S = fem.functionspace(msh, ("DG", 0, (3, 3)))
        sigma = fem.Function(S)
        sigma.interpolate(
            fem.Expression(region.mechanical.stress(), S.element.interpolation_points)
        )
        stress = sigma.x.array.reshape(-1, 3, 3)[cells]
        normals = np.pad(geometry._normals[:, :gdim], ((0, 0), (0, 3 - gdim)))
        traction = np.einsum("fij,fj->fi", stress, normals)
        return _patch_data(region, f"traction_{self.patch}", traction, geometry)


def _surface_points(region: Any, patch: str) -> tuple[Any, np.ndarray, SolidFacets]:
    """The integration points on a patch: in the reference facet, the (cell, local facet) pairs
    that have them and their places, areas and normals, facet by facet."""
    import basix  # noqa: PLC0415
    import ufl  # noqa: PLC0415
    from dolfinx import fem  # noqa: PLC0415
    from ufl.geometry import FacetJacobianDeterminant  # noqa: PLC0415

    msh = region.mesh.mesh
    tdim = msh.topology.dim
    facets, cells = _own_facets(region, patch)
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
    return points, entities, SolidFacets(_rows3(x), areas.ravel(), _rows3(normals))


def _von_mises(principal: np.ndarray) -> np.ndarray:
    """The von Mises stress of each row of three principal stresses."""
    differences = principal - np.roll(principal, 1, axis=1)
    return np.sqrt(0.5 * (differences**2).sum(axis=1))  # type: ignore[no-any-return]


def _rows3(values: np.ndarray) -> np.ndarray:
    """Vectors as rows of three components, zeros added."""
    rows = values.reshape(-1, values.shape[-1])
    return np.pad(rows, ((0, 0), (0, 3 - rows.shape[1])))


@Source.register
class SolidSurface(Source):  # type: ignore[misc]
    """A field on a patch itself, at the integration points of its facets: the temperature ``T``,
    the displacement ``D``, the von Mises stress or the largest principal stress
    (``principal_max``, positive in tension)::

    {type: solidSurface, field: von_mises, patch: pads} | max

    ``surfIntegrate`` is exact up to degree 4. The points lie inside the facets, so ``max`` is
    slightly below a peak at an edge of the patch."""

    type: Literal["solidSurface"] = "solidSurface"
    field: Literal["T", "D", "von_mises", "principal_max"]
    patch: str

    def resolve(self, ctx: Context) -> PatchDataSet:
        from dolfinx import fem  # noqa: PLC0415

        region = _region(ctx)
        if (region.thermal if self.field == "T" else region.mechanical) is None:
            raise ValueError(f"postProcess: the case has no {self.field!r}")
        points, entities, geometry = _surface_points(region, self.patch)
        if self.field == "T":
            source = region.thermal.T
        elif self.field == "D":
            source = region.mechanical.u
        else:
            source = region.mechanical.stress()
        values = fem.Expression(source, points).eval(region.mesh.mesh, entities)
        if self.field == "T":
            values = values.ravel()
        elif self.field == "D":
            values = _rows3(values)
        else:
            principal = np.linalg.eigvalsh(values.reshape(-1, 3, 3))  # ascending
            values = _von_mises(principal) if self.field == "von_mises" else principal[:, 2]
        return _patch_data(region, f"{self.field}_{self.patch}", values, geometry)


@Source.register
class SolidReaction(Source):  # type: ignore[misc]
    """The reaction force on a supported patch (N, x/y/z): the residual of the equilibrium
    summed over the patch's displacement dofs, exact for any element order::

    {type: solidReaction, patch: bell_top}
    """

    self_aggregating = True
    type: Literal["solidReaction"] = "solidReaction"
    patch: str

    def resolve(self, ctx: Context) -> AggregatedDataSet:
        import ufl  # noqa: PLC0415
        from dolfinx import fem  # noqa: PLC0415

        region = _region(ctx)
        mech = region.mechanical
        if mech is None:
            raise ValueError("postProcess: the reaction needs the mechanical problem")
        msh = region.mesh.mesh
        gdim = msh.geometry.dim
        internal = ufl.action(mech.a, mech.u)  # type: ignore[no-untyped-call]
        residual = fem.assemble_vector(fem.form(internal - mech.L)).array
        dofs = fem.locate_dofs_topological(
            mech.V, msh.topology.dim - 1, region.mesh.facets(self.patch)
        )
        # every process holds the share of its own cells
        force = region.comm.allreduce(residual.reshape(-1, gdim)[dofs].sum(axis=0))
        value = np.pad(force, (0, 3 - gdim))
        return AggregatedDataSet(
            name=f"reaction_{self.patch}", values=[AggregatedData(value=value)]
        )


@Source.register
class SolidContact(Source):  # type: ignore[misc]
    """One quantity of each contact pair, one row per pair (labelled slave, master):
    ``force`` (N), ``active`` (closed slave nodes), ``area`` (m^2 in contact) or ``min_gap`` (m,
    negative: the penalty's penetration)::

    {type: solidContact, quantity: force}
    """

    self_aggregating = True
    type: Literal["solidContact"] = "solidContact"
    quantity: Literal["force", "active", "area", "min_gap"] = "force"

    def resolve(self, ctx: Context) -> AggregatedDataSet:
        mech = _region(ctx).mechanical
        solver = getattr(mech, "_contact", None)
        if solver is None:
            raise ValueError("postProcess: the case has no contact pairs")
        rows = [
            AggregatedData(
                value=state[self.quantity],
                group=[state["slave"], state["master"]],
                group_name=["slave", "master"],
            )
            for state in solver.pair_states()
        ]
        return AggregatedDataSet(name=f"contact_{self.quantity}", values=rows)


@Source.register
class SolidObjective(Source):  # type: ignore[misc]
    """The value of a named entry of ``adjoint.yaml``, for the solution of this time step::

    {type: solidObjective, objective: peak_stress}
    """

    self_aggregating = True
    type: Literal["solidObjective"] = "solidObjective"
    objective: str

    def resolve(self, ctx: Context) -> AggregatedDataSet:
        gradients = ctx.models.get("gradients")
        if gradients is None:
            raise ValueError("postProcess: solidObjective needs system/<region>/adjoint.yaml")
        value = gradients.value(self.objective)
        return AggregatedDataSet(name=self.objective, values=[AggregatedData(value=value)])
