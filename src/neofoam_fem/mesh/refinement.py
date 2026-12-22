"""A finer mesh of a CAD file, with the patches and bodies of the mesh made from it before.

For the ``refinement`` models of the solvers, which say where the cells have to be smaller. It works
on meshes of tetrahedra with straight edges; the modules of dolfinx and gmsh are not needed to
import it.
"""

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["mean_edges", "remesh"]


def mean_edges(msh: Any, cells: np.ndarray) -> np.ndarray:
    """The mean length of the edges of each tetrahedron."""
    corners = msh.geometry.x[msh.geometry.dofmap[cells][:, :4]]
    return _edges(corners)


def _edges(corners: np.ndarray) -> np.ndarray:
    """The mean edge length of tetrahedra, their corners in an array (n, 4, 3)."""
    a, b = np.triu_indices(4, 1)
    return np.linalg.norm(corners[:, a] - corners[:, b], axis=2).mean(axis=1)  # type: ignore[no-any-return]


def remesh(
    first: Path,
    latest: Path,
    geometry: Path,
    target: Path,
    points: np.ndarray,
    sizes: np.ndarray,
    grading: float,
) -> int:
    """Mesh ``geometry`` with the cell sizes of the mesh ``first``, but with ``sizes`` at
    ``points`` (in its unit), growing by ``grading`` per distance, and write it to ``target``
    with the patches and bodies of ``first``; the number of cells.

    ``latest`` is the finest mesh so far, whose nodes carry the new sizes."""
    import gmsh  # noqa: PLC0415
    from scipy.spatial import cKDTree  # noqa: PLC0415

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        for option in ("ExtendFromBoundary", "FromPoints", "FromCurvature"):
            gmsh.option.setNumber(f"Mesh.MeshSize{option}", 0)
        gmsh.merge(str(latest))
        nodes, cells = _tetrahedra(gmsh.model)
        distance, nearest = cKDTree(points).query(nodes)
        wanted = (nodes[cells], (sizes[nearest] + grading * distance)[cells])

        gmsh.clear()
        gmsh.merge(str(first))
        nodes, cells = _tetrahedra(gmsh.model)
        size = np.zeros(len(nodes))
        np.add.at(size, cells.ravel(), np.repeat(_edges(nodes[cells]), 4))
        size /= np.bincount(cells.ravel(), minlength=len(nodes))
        base = (nodes[cells], size[cells])
        groups = _physical_groups(gmsh.model)
        surfaces = {
            tag: gmsh.model.mesh.getNodes(2, tag, True)[1].reshape(-1, 3)
            for _, tag in gmsh.model.getEntities(2)
        }
        # the cells come out a little larger than asked for: ask for less
        scale = 1.0
        scale = (_generate(geometry, surfaces, [base], scale) / len(cells)) ** (1 / 3)
        count = _generate(geometry, surfaces, [base, wanted], scale)
        for dim, tag, name, entities in groups:
            gmsh.model.addPhysicalGroup(dim, entities, tag, name=name)
        gmsh.write(str(target))
    finally:
        gmsh.finalize()
    return count


def _tetrahedra(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """The nodes (n, 3) and the four node indices of every cell."""
    types = list(model.mesh.getElementTypes(3))
    if types != [4]:
        raise ValueError("refinement needs a mesh of tetrahedra with straight edges")
    tags, nodes, _ = model.mesh.getNodes()
    index = np.zeros(int(tags.max()) + 1, dtype=np.int64)
    index[tags.astype(np.int64)] = np.arange(len(tags))
    corners = model.mesh.getElementsByType(4)[1].astype(np.int64)
    return nodes.reshape(-1, 3), index[corners].reshape(-1, 4)


def _physical_groups(model: Any) -> list[tuple[int, int, str, list[int]]]:
    return [
        (
            dim,
            tag,
            model.getPhysicalName(dim, tag),
            list(model.getEntitiesForPhysicalGroup(dim, tag)),
        )
        for dim, tag in model.getPhysicalGroups()
    ]


def _generate(
    geometry: Path,
    surfaces: dict[int, np.ndarray],
    sizes: list[tuple[np.ndarray, np.ndarray]],
    scale: float,
) -> int:
    """Mesh ``geometry`` with the smallest of ``sizes`` (corners and values of cells) times
    ``scale``; the number of cells."""
    import gmsh  # noqa: PLC0415

    gmsh.clear()
    gmsh.model.occ.importShapes(str(geometry))
    gmsh.model.occ.synchronize()
    _check_geometry(gmsh.model, surfaces, geometry)
    mesh_field = gmsh.model.mesh.field
    fields = []
    for corners, values in sizes:
        view = gmsh.view.add("size")
        data = np.hstack([corners.transpose(0, 2, 1).reshape(-1, 12), scale * values])
        gmsh.view.addListData(view, "SS", len(data), data.ravel())
        fields.append(mesh_field.add("PostView"))
        mesh_field.setNumber(fields[-1], "ViewTag", view)
        mesh_field.setNumber(fields[-1], "UseClosest", 1)
    smallest = mesh_field.add("Min")
    mesh_field.setNumbers(smallest, "FieldsList", fields)
    mesh_field.setAsBackgroundMesh(smallest)
    gmsh.model.mesh.generate(3)
    return len(gmsh.model.mesh.getElementsByType(4)[0])


def _check_geometry(model: Any, surfaces: dict[int, np.ndarray], geometry: Path) -> None:
    """The patches go by the numbers of the surfaces, so these have to be the mesh's."""
    same = {tag for _, tag in model.getEntities(2)} == set(surfaces)
    if same:
        extent = np.ptp(np.concatenate(list(surfaces.values())), axis=0).max()
        for tag, nodes in surfaces.items():
            closest = np.reshape(model.getClosestPoint(2, tag, nodes.ravel())[0], (-1, 3))
            same = same and bool(np.abs(closest - nodes).max() < 1e-5 * extent)
    if not same:
        raise ValueError(f"{geometry} is not the geometry, in the same unit, of the case's mesh")
