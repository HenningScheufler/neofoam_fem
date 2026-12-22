"""Meshes with named boundary patches for the dolfinx solid models.

A :class:`SolidMesh` is a dolfinx mesh plus facet tags and a ``name -> tag`` map, so boundary
conditions and coupling interfaces refer to patches by name like an OpenFOAM boundary.

    mesh = create_mesh(Box(lengths=(1, 0.1, 0.1), cells=(40, 4, 4)))
    mesh = create_mesh(GmshFile(path="plate.msh"))   # physical groups become patches
    step_to_msh("plate.step", "plate.msh", size=2e-3, patches={"top": top_selector})
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from dolfinx import mesh as dmesh
from mpi4py import MPI

from neofoam_fem.mesh.configs import Box, GmshFile, Interval, MeshSpec, Rectangle

__all__ = ["SolidMesh", "create_mesh", "read_msh", "step_to_msh", "tag_boundary"]


@dataclass
class SolidMesh:
    """A dolfinx mesh with named boundary patches (facet tags)."""

    mesh: dmesh.Mesh
    facet_tags: dmesh.MeshTags
    patches: dict[str, int]
    cell_tags: Optional[dmesh.MeshTags] = None
    #: named bodies (volume physical groups) -> cell tag
    volumes: dict[str, int] = field(default_factory=dict)
    #: the position in the mesh file of each cell, in the order given to dolfinx (None: the same)
    file_position: Optional[np.ndarray] = None
    _facets: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def gdim(self) -> int:
        return int(self.mesh.geometry.dim)

    @property
    def tdim(self) -> int:
        return self.mesh.topology.dim

    def tag(self, patch: str) -> int:
        try:
            return self.patches[patch]
        except KeyError:
            raise KeyError(f"no patch {patch!r}; the mesh has {sorted(self.patches)}") from None

    def facets(self, patch: str) -> np.ndarray:
        """Local indices of the facets of ``patch``."""
        if patch not in self._facets:
            self._facets[patch] = self.facet_tags.find(self.tag(patch))
        return self._facets[patch]

    def cells_in_file(self) -> np.ndarray:
        """The position of each local cell in the mesh file (of creation if generated)."""
        created = self.mesh.topology.original_cell_index
        return created if self.file_position is None else self.file_position[created]


def tag_boundary(
    msh: dmesh.Mesh, markers: Mapping[str, Callable[[np.ndarray], np.ndarray]]
) -> SolidMesh:
    """Tag boundary facets by geometric markers ``name -> f(x) -> bool[]`` (first match wins)."""
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    entities, values, patches = [], [], {}
    taken: set[int] = set()
    for tag, (name, marker) in enumerate(markers.items(), start=1):
        facets = dmesh.locate_entities_boundary(msh, tdim - 1, marker)
        facets = np.array([f for f in facets if f not in taken], dtype=np.int32)
        taken.update(facets.tolist())
        entities.append(facets)
        values.append(np.full(len(facets), tag, dtype=np.int32))
        patches[name] = tag
    entities_all = np.concatenate(entities) if entities else np.zeros(0, np.int32)
    values_all = np.concatenate(values) if values else np.zeros(0, np.int32)
    order = np.argsort(entities_all)
    tags = dmesh.meshtags(msh, tdim - 1, entities_all[order], values_all[order])
    return SolidMesh(msh, tags, patches)


def _box_markers(lo: np.ndarray, hi: np.ndarray) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    markers: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    tol = 1e-10 * float(np.max(hi - lo))

    def marker(axis: int, boundary: float) -> Callable[[np.ndarray], np.ndarray]:
        return lambda x: np.isclose(x[axis], boundary, atol=tol)

    for axis, name in enumerate("xyz"[: len(lo)]):
        markers[f"{name}min"] = marker(axis, lo[axis])
        markers[f"{name}max"] = marker(axis, hi[axis])
    return markers


def create_mesh(spec: MeshSpec, comm: MPI.Comm = MPI.COMM_WORLD) -> SolidMesh:
    """Build the mesh described by ``spec``."""
    if isinstance(spec, Interval):
        msh = dmesh.create_interval(comm, spec.cells, [spec.x0, spec.x0 + spec.length])
        lo, hi = np.array([spec.x0]), np.array([spec.x0 + spec.length])
        return tag_boundary(msh, _box_markers(lo, hi))
    if isinstance(spec, Rectangle):
        lo = np.array(spec.origin, dtype=float)
        hi = lo + np.array(spec.lengths)
        cell = dmesh.CellType.quadrilateral if spec.quadrilateral else dmesh.CellType.triangle
        msh = dmesh.create_rectangle(comm, [lo, hi], list(spec.cells), cell_type=cell)
        return tag_boundary(msh, _box_markers(lo, hi))
    if isinstance(spec, Box):
        lo = np.array(spec.origin, dtype=float)
        hi = lo + np.array(spec.lengths)
        cell = dmesh.CellType.hexahedron if spec.hexahedral else dmesh.CellType.tetrahedron
        msh = dmesh.create_box(comm, [lo, hi], list(spec.cells), cell_type=cell)
        return tag_boundary(msh, _box_markers(lo, hi))
    if isinstance(spec, GmshFile):
        return read_msh(spec.path, gdim=spec.gdim, scale=spec.scale, comm=comm)
    raise TypeError(f"unknown mesh spec {spec!r}")


def read_msh(
    path: Path | str, gdim: int = 3, scale: float = 1.0, comm: MPI.Comm = MPI.COMM_WORLD
) -> SolidMesh:
    """Read a gmsh ``.msh``; physical groups of dimension ``gdim - 1`` become patches."""
    import gmsh  # noqa: PLC0415
    from dolfinx.io import gmsh as dgmsh  # noqa: PLC0415

    # dolfinx's read_from_msh starts gmsh with its Ctrl-C handler, which Python installs on
    # the main thread only; a multiRun region reads its mesh on a thread of its own
    position = None
    if comm.rank == 0:
        gmsh.initialize(interruptible=False)
        try:
            gmsh.model.add("Mesh from file")
            gmsh.merge(str(path))
            data = dgmsh.model_to_mesh(gmsh.model, comm, 0, gdim=gdim)
            position = _file_position(gmsh.model, data.mesh.topology.dim)
        finally:
            gmsh.finalize()
    else:
        data = dgmsh.model_to_mesh(gmsh.model, comm, 0, gdim=gdim)
    msh = data.mesh
    if scale != 1.0:
        msh.geometry.x[:] *= scale
    tdim = msh.topology.dim
    patches = {
        name: int(group.tag)
        for name, group in data.physical_groups.items()
        if group.dim == tdim - 1
    }
    if data.facet_tags is None:
        raise ValueError(f"{path}: no facet physical groups (patches)")
    volumes = {
        name: int(group.tag) for name, group in data.physical_groups.items() if group.dim == tdim
    }
    msh.topology.create_connectivity(tdim - 1, tdim)
    return SolidMesh(
        msh, data.facet_tags, patches, data.cell_tags, volumes, comm.bcast(position, root=0)
    )


def _file_position(model: Any, tdim: int) -> np.ndarray:
    """The position in the file of each cell; dolfinx takes them by physical group instead."""
    in_file = model.mesh.getElements(tdim)[1][0]
    taken = np.concatenate(
        [
            tags
            for _, group in model.getPhysicalGroups(tdim)
            for entity in model.getEntitiesForPhysicalGroup(tdim, group)
            for tags in model.mesh.getElements(tdim, entity)[1]
        ]
    )
    order = np.argsort(in_file)
    return np.asarray(order[np.searchsorted(in_file, taken, sorter=order)])


def step_to_msh(
    step: Path | str,
    msh: Path | str,
    size: float,
    patches: Mapping[str, Callable[[np.ndarray, np.ndarray], bool]],
    scale: float = 1.0,
    order: int = 1,
) -> Path:
    """Mesh a STEP solid (e.g. exported from FreeCAD) with gmsh into ``msh``.

    ``patches`` maps a patch name to a selector ``f(centre, normal) -> bool`` on each surface
    of the STEP model (centre of mass and normal at the parametric centre, in STEP units
    times ``scale``); the first matching patch wins, unmatched surfaces go to ``wall``.
    ``size`` is the target element size in the same units.
    """
    import gmsh  # noqa: PLC0415

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("solid")
        gmsh.model.occ.importShapes(str(step))
        if scale != 1.0:
            gmsh.model.occ.dilate(gmsh.model.occ.getEntities(), 0, 0, 0, scale, scale, scale)
        gmsh.model.occ.synchronize()
        groups: dict[str, list[int]] = {name: [] for name in patches}
        groups["wall"] = []
        for _, surface in gmsh.model.getEntities(2):
            centre = np.array(gmsh.model.occ.getCenterOfMass(2, surface))
            bounds = gmsh.model.getParametrizationBounds(2, surface)
            uv = [(bounds[0][0] + bounds[1][0]) / 2, (bounds[0][1] + bounds[1][1]) / 2]
            normal = np.array(gmsh.model.getNormal(surface, uv))
            name = next((n for n, sel in patches.items() if sel(centre, normal)), "wall")
            groups[name].append(surface)
        for tag, (name, surfaces) in enumerate(groups.items(), start=1):
            if surfaces:
                gmsh.model.addPhysicalGroup(2, surfaces, tag, name=name)
        volumes = [v for _, v in gmsh.model.getEntities(3)]
        gmsh.model.addPhysicalGroup(3, volumes, 1, name="solid")
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", size)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(order)
        gmsh.write(str(msh))
    finally:
        gmsh.finalize()
    return Path(msh)
