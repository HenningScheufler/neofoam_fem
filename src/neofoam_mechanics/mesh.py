"""Meshes with named boundary patches for the dolfinx solid models.

A :class:`SolidMesh` is a dolfinx mesh plus facet tags and a ``name -> tag`` map, so boundary
conditions and coupling interfaces refer to patches by name like an OpenFOAM boundary.

    mesh = create_mesh(Box(lengths=(1, 0.1, 0.1), cells=(40, 4, 4)))
    mesh = create_mesh(GmshFile(path="plate.msh"))   # physical groups become patches
    step_to_msh("plate.step", "plate.msh", size=2e-3, patches={"top": top_selector})
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
from dolfinx import mesh as dmesh
from mpi4py import MPI

from neofoam_mechanics.io import Box, GmshFile, Interval, MeshSpec, Rectangle

__all__ = ["SolidMesh", "create_mesh", "read_msh", "step_to_msh", "tag_boundary"]


@dataclass
class SolidMesh:
    """A dolfinx mesh with named boundary patches (facet tags)."""

    mesh: dmesh.Mesh
    facet_tags: dmesh.MeshTags
    patches: dict[str, int]
    cell_tags: Optional[dmesh.MeshTags] = None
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


Marker = Callable[[np.ndarray], np.ndarray]


def _on_plane(x: np.ndarray, axis: int, at: float, tol: float) -> np.ndarray:
    on: np.ndarray = np.isclose(x[axis], at, atol=tol)
    return on


def _on_any(x: np.ndarray, parts: Sequence[Marker]) -> np.ndarray:
    on: np.ndarray = np.logical_or.reduce([marker(x) for marker in parts])
    return on


def _box_markers(
    lo: np.ndarray, hi: np.ndarray, groups: Optional[Mapping[str, Sequence[str]]] = None
) -> dict[str, Marker]:
    """The sides' markers; each group of ``groups`` replaces its sides by their union."""
    markers: dict[str, Marker] = {}
    tol = 1e-10 * float(np.max(hi - lo))
    for axis, name in enumerate("xyz"[: len(lo)]):
        markers[f"{name}min"] = partial(_on_plane, axis=axis, at=float(lo[axis]), tol=tol)
        markers[f"{name}max"] = partial(_on_plane, axis=axis, at=float(hi[axis]), tol=tol)
    grouped: dict[str, Marker] = {}
    for group, sides in (groups or {}).items():
        unknown = sorted(set(sides) - set(markers))
        if unknown or group in markers:
            raise ValueError(
                f"patch group {group!r} groups {list(sides)}; a group is no side and groups "
                f"sides of the mesh: {sorted(markers)}"
            )
        parts = [markers[side] for side in sides]
        grouped[group] = partial(_on_any, parts=parts)
    taken = {side for sides in (groups or {}).values() for side in sides}
    return {**grouped, **{name: m for name, m in markers.items() if name not in taken}}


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
        return tag_boundary(msh, _box_markers(lo, hi, spec.groups))
    if isinstance(spec, Box):
        lo = np.array(spec.origin, dtype=float)
        hi = lo + np.array(spec.lengths)
        cell = dmesh.CellType.hexahedron if spec.hexahedral else dmesh.CellType.tetrahedron
        msh = dmesh.create_box(comm, [lo, hi], list(spec.cells), cell_type=cell)
        return tag_boundary(msh, _box_markers(lo, hi, spec.groups))
    if isinstance(spec, GmshFile):
        return read_msh(spec.path, gdim=spec.gdim, scale=spec.scale, comm=comm)
    raise TypeError(f"unknown mesh spec {spec!r}")


def read_msh(
    path: Path | str, gdim: int = 3, scale: float = 1.0, comm: MPI.Comm = MPI.COMM_WORLD
) -> SolidMesh:
    """Read a gmsh ``.msh``; physical groups of dimension ``gdim - 1`` become patches."""
    from dolfinx.io import gmsh as dgmsh

    data = dgmsh.read_from_msh(str(path), comm, 0, gdim=gdim)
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
    msh.topology.create_connectivity(tdim - 1, tdim)
    return SolidMesh(msh, data.facet_tags, patches, data.cell_tags)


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
    import gmsh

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
