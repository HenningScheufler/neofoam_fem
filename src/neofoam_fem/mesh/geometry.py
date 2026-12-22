"""Facets, dofs and normals of a boundary patch."""

from typing import cast

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh

from neofoam_fem.mesh.mapping import SurfaceMesh
from neofoam_fem.mesh.solid_mesh import SolidMesh


def _facet_measures(msh: dmesh.Mesh, facets: np.ndarray) -> np.ndarray:
    """Length (2D) or area (3D) of each facet; P1 geometry, simplex or quad facets."""
    tdim = msh.topology.dim
    x = msh.geometry.x
    nodes = dmesh.entities_to_geometry(msh, tdim - 1, facets)
    if tdim == 1:
        return np.ones(len(facets))
    if tdim == 2:
        return cast(np.ndarray, np.linalg.norm(x[nodes[:, 1]] - x[nodes[:, 0]], axis=1))
    p = [x[nodes[:, i]] for i in range(nodes.shape[1])]
    if nodes.shape[1] == 3:
        return cast(np.ndarray, 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]), axis=1))
    # quadrilateral, dolfinx tensor-product vertex order (0, 1, 2, 3 with 3 opposite 0)
    return cast(
        np.ndarray,
        0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]), axis=1)
        + 0.5 * np.linalg.norm(np.cross(p[1] - p[3], p[2] - p[3]), axis=1),
    )


def _cell_volumes(msh: dmesh.Mesh) -> np.ndarray:
    """Volume (area, length) of every local cell."""
    W = fem.functionspace(msh, ("DG", 0))
    w = ufl.TestFunction(W)  # type: ignore[no-untyped-call]
    vec = fem.assemble_vector(fem.form(w * ufl.dx(domain=msh)))
    return cast(np.ndarray, vec.array.copy())


def facet_cells(msh: dmesh.Mesh, facets: np.ndarray) -> np.ndarray:
    """The (single) cell of each boundary facet."""
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    f2c = msh.topology.connectivity(tdim - 1, tdim)
    return np.array([f2c.links(f)[0] for f in facets], dtype=np.int32)


def facet_dofs(V: fem.FunctionSpace, facets: np.ndarray) -> list[np.ndarray]:
    """The (block) dofs on each facet."""
    fdim = V.mesh.topology.dim - 1
    return [fem.locate_dofs_topological(V, fdim, np.array([f], dtype=np.int32)) for f in facets]


def wall_distance(msh: dmesh.Mesh, facets: np.ndarray) -> np.ndarray:
    """Distance from each boundary facet to the opposite side of its cell, ``delta``:
    ``tdim V / A`` for simplices (the height), ``V / A`` for quads/hexes."""
    tdim = msh.topology.dim
    simplex = msh.topology.cell_type in (
        dmesh.CellType.interval,
        dmesh.CellType.triangle,
        dmesh.CellType.tetrahedron,
    )
    volumes = _cell_volumes(msh)[facet_cells(msh, facets)]
    areas = _facet_measures(msh, facets)
    return cast(np.ndarray, (tdim if simplex else 1) * volumes / areas)


def patch_surface(
    V: fem.FunctionSpace, mesh: SolidMesh, patch: str, dofs: np.ndarray, degree: int
) -> SurfaceMesh:
    """The patch as a surface mesh over its interface dofs (P1 only): the target of a
    :class:`~neofoam_fem.mesh.mapping.Projection`."""
    if degree != 1:
        raise ValueError("a patch surface needs degree 1 (vertex dofs)")
    position = {int(d): i for i, d in enumerate(dofs)}
    coords = V.tabulate_dof_coordinates()[dofs, : mesh.gdim]
    facets = []
    for fdofs in facet_dofs(V, mesh.facets(patch)):
        idx = [position[int(d)] for d in fdofs]
        if len(idx) == 4:  # cyclic order around the centroid
            p = coords[idx]
            c = p.mean(axis=0)
            e1 = p[0] - c
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            e2 = np.cross(normal, e1)
            angle = np.arctan2((p - c) @ e2, (p - c) @ e1)
            idx = [idx[i] for i in np.argsort(angle)]
        facets.append(idx)
    return SurfaceMesh(coords, np.array(facets))


def dof_normals(mesh: SolidMesh, patch: str, V: fem.FunctionSpace, dofs: np.ndarray) -> np.ndarray:
    """Outward unit normals at the (block) dofs of ``patch``: area-weighted facet normals."""
    msh = mesh.mesh
    gdim, tdim = mesh.gdim, mesh.tdim
    facets = mesh.facets(patch)
    x = msh.geometry.x
    nodes = dmesh.entities_to_geometry(msh, tdim - 1, facets)
    cells = facet_cells(msh, facets)
    centroids = dmesh.compute_midpoints(msh, tdim, cells)
    mids = dmesh.compute_midpoints(msh, tdim - 1, facets)
    if tdim == 2:
        t = x[nodes[:, 1]] - x[nodes[:, 0]]
        normal = np.stack([t[:, 1], -t[:, 0], np.zeros(len(t))], axis=1)
    else:
        normal = np.cross(x[nodes[:, 1]] - x[nodes[:, 0]], x[nodes[:, 2]] - x[nodes[:, 0]])
    outward = np.sign(np.einsum("ij,ij->i", normal, mids - centroids))
    normal *= outward[:, None]  # length = measure (2D) or 2 * area (3D tri): area-weighted
    sums = np.zeros((V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, 3))
    for nrm, fdofs in zip(normal, facet_dofs(V, facets)):
        sums[fdofs] += nrm
    result = sums[dofs]
    result /= np.linalg.norm(result, axis=1)[:, None]
    return cast(np.ndarray, result[:, :gdim])
