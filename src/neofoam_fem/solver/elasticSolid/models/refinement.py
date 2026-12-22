# NB: no ``from __future__ import annotations``: NeoFOAM injects by the live annotations.
"""``refinement``: solve a case, refine its mesh where the stress peaks, and solve it again.

The file ``system/<region>/refinement.yaml`` switches it on. Example::

    patch: hat                      # whose highest von Mises stress counts
    geometry: constant/disc.step    # the CAD file the mesh was made from, in the mesh's unit
    max_passes: 4                   # solves at most, the first on the given mesh included
    max_cells: 100000               # a finer mesh is not solved
    min_size: 2.0e-4                # m, no smaller cells are asked for
    tolerance: 0.03                 # converged: twice in a row the peak changed by less

Every pass runs the whole case from its start time. The solver keeps the highest stress over time
at every point of the patch. Cells where it reaches ``fraction`` of the peak get ``factor`` times
their size, in this and all later passes, and the mesh grows back to the size of the first one
around them. A fraction well below 1 keeps the step from fine to coarse facets, which raises the
stress, away from the peak. The new mesh is made from ``geometry``, so it follows a rounded corner;
splitting the cells would keep the corners of the first mesh, where the stress grows without a
limit. The patches are those of the first mesh.

``refinement/pass0``, ``pass1``, ... are complete cases. ``refinement/report.json`` says why it
ended and lists for every pass the peak, its place and time, the cells and the runtime. Its
``warning`` says when the peak still grew over the last two passes, as it does on any mesh at the
edge of a support or at a sharp corner. The tables and results of the last pass are copied to the
case.

A direct solver needs about 9 GB for 100000 cells of degree 2; ``max_cells`` guards the memory.

Needs a mesh of ``type: gmsh`` with tetrahedra of straight edges.
"""

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, cast

import numpy as np
from neofoam.framework.annotations import Model
from neofoam.framework.context import Context
from neofoam.framework.initialization import InitStep
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelSpec
from neofoam.io import YAML, BaseConfig, IOStrategy, region_file
from pydantic import Field

from neofoam_fem.io.base import Var
from neofoam_fem.solver.elasticSolid.models.elasticSolidModel import elasticSolidModel
from neofoam_fem.solver.elasticSolid.models.solid import SolidModel

__all__ = ["PeakStress", "RefinementConfig", "refine_and_rerun", "refinement"]

CONFIG_FILE = "system/refinement.yaml"
FOLDER = Path("refinement")


@IOStrategy(YAML(CONFIG_FILE))
class RefinementConfig(BaseConfig):  # type: ignore[misc]
    """``system/<region>/refinement.yaml``: refine where the stress peaks, and solve again."""

    patch: str = Field(description="whose highest von Mises stress counts")
    geometry: Path = Field(description="the CAD file (STEP) the mesh was made from")
    max_passes: int = Field(4, ge=1, le=20, description="solves at most, with the first mesh")
    max_cells: int = Field(100_000, ge=1, description="a finer mesh is not solved")
    min_size: float = Var(1e-4, 1e-9, 1e3, "m", "no smaller cells are asked for")
    tolerance: float = Var(0.03, 0.0, 1.0, "-", "converged: twice in a row it changed by less")
    fraction: float = Var(0.75, 0.1, 1.0, "-", "refined where the stress reaches this of the peak")
    factor: float = Var(0.5, 0.1, 0.9, "-", "new size of these cells, over the old one")
    grading: float = Var(0.3, 0.05, 2.0, "-", "growth of the size per distance around them")


@dataclass
class Peak:
    """The highest stress of a pass, gathered from every process."""

    value: float
    time: float
    point: np.ndarray
    #: the points of the patch, with their highest stress over time and the size of their cell
    points: np.ndarray
    highest: np.ndarray
    sizes: np.ndarray
    #: the nearest patch that holds the solid, and how far away it is
    support: Optional[str]
    support_distance: Optional[float]
    cells: int


class PeakStress:
    """The highest von Mises stress over time at the integration points of *patch*."""

    def __init__(self, region: Any, patch: str) -> None:
        from dolfinx import fem  # noqa: PLC0415

        from neofoam_fem.postprocess.sources.geometry import surface_points  # noqa: PLC0415

        if region.mechanical is None:
            raise ValueError("refinement needs the mechanical problem")
        points, self._entities, geometry = surface_points(region, patch)
        self._region = region
        self._patch = patch
        self._points = geometry.positions()
        self._stress = fem.Expression(region.mechanical.stress(), points)
        self._highest = np.zeros(len(self._points))
        self._times = np.zeros(len(self._points))

    def update(self, time: float) -> None:
        from neofoam_fem.postprocess.sources.geometry import von_mises  # noqa: PLC0415

        stress = self._stress.eval(self._region.mesh.mesh, self._entities).reshape(-1, 3, 3)
        now = von_mises(np.linalg.eigvalsh(stress))
        higher = now > self._highest
        self._highest[higher] = now[higher]
        self._times[higher] = time

    def gather(self) -> Peak:
        """The same on every process."""
        from neofoam_fem.postprocess.sources.geometry import of_all  # noqa: PLC0415

        region = self._region
        per_facet = len(self._points) // max(len(self._entities), 1)
        sizes = np.repeat(_mean_edges(region.mesh.mesh, self._entities[:, 0]), per_facet)
        parts = (self._points, self._highest, sizes, self._times)
        points, highest, sizes, times = (of_all(region, part) for part in parts)
        at = int(np.argmax(highest))
        support, distance = self._nearest_support(points[at])
        topology = region.mesh.mesh.topology
        return Peak(
            value=float(highest[at]),
            time=float(times[at]),
            point=points[at],
            points=points,
            highest=highest,
            sizes=sizes,
            support=support,
            support_distance=distance,
            cells=topology.index_map(topology.dim).size_global,
        )

    def _nearest_support(self, point: np.ndarray) -> tuple[Optional[str], Optional[float]]:
        """By the integration points of the patches that hold the solid."""
        from neofoam_fem.fields.bc import Displacement, Fixed, FixedComponents  # noqa: PLC0415
        from neofoam_fem.postprocess.sources.geometry import of_all, surface_points  # noqa: PLC0415

        region = self._region
        distances = {}
        for name, bc in region.mechanical.settings.patches.items():
            if name != self._patch and isinstance(bc, Fixed | FixedComponents | Displacement):
                held = of_all(region, surface_points(region, name)[2].positions())
                distances[name] = float(np.linalg.norm(held - point, axis=1).min())
        if not distances:
            return None, None
        name = min(distances, key=lambda key: distances[key])
        return name, distances[name]


def _mean_edges(msh: Any, cells: np.ndarray) -> np.ndarray:
    """The mean length of the edges of each tetrahedron."""
    corners = msh.geometry.x[msh.geometry.dofmap[cells][:, :4]]
    return _edges(corners)


def _edges(corners: np.ndarray) -> np.ndarray:
    """The mean edge length of tetrahedra, their corners in an array (n, 4, 3)."""
    a, b = np.triu_indices(4, 1)
    return np.linalg.norm(corners[:, a] - corners[:, b], axis=2).mean(axis=1)  # type: ignore[no-any-return]


refinement = ModelSpec("refinement").register_with(elasticSolidModel)
refinement.labeled("Refinement where the stress peaks")
refinement.config(RefinementConfig)


@refinement.detect  # type: ignore[misc]
def detect(case_dir: Path, mesh_region: str = "region0") -> bool:
    return (case_dir / Path(region_file(CONFIG_FILE, mesh_region))).is_file()


# NeoFOAM's default load does not validate: a typing error would go unnoticed
@refinement.load  # type: ignore[misc]
def load(case_dir: Path, _instance_id: str, mesh_region: str = "region0") -> RefinementConfig:
    return cast(RefinementConfig, RefinementConfig.load(case_dir=case_dir, mesh_region=mesh_region))


@refinement.build  # type: ignore[misc]
def build(config: RefinementConfig) -> list[InitStep]:
    return [
        init_model(
            "peak_stress",
            lambda ctx: PeakStress(ctx["models.solid"].region, config.patch),
            depends_on=["models.solid"],
        )
    ]


@refinement.operation(depends_on=["solve_solid"], before=["write_output", "post_process"])  # type: ignore[misc]
def find_peak(ctx: Context, solid: Model[SolidModel], peak_stress: Model[PeakStress]) -> None:
    """Keep the highest stress so far, at every step."""
    peak_stress.update(ctx.time.value)


# --------------------------------------------------------------------------------------------
# the passes


@dataclass
class Pass:
    """One row of the report; SI units."""

    number: int
    cells: int
    #: the mean edge of the cell that has the peak
    size: float
    peak: float
    time: float
    point: list[float]
    #: of the peak, against the pass before
    change: Optional[float]
    support: Optional[str]
    support_distance: Optional[float]
    runtime: float


@dataclass
class _Marks:
    """Where cells have to be smaller: points and sizes, of all passes so far."""

    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    sizes: np.ndarray = field(default_factory=lambda: np.zeros(0))


def refine_and_rerun(
    config: RefinementConfig, solve: Callable[[], Context], mesh_region: str
) -> Context:
    """Run the case of the working directory in passes; the Context of the last one."""
    from mpi4py import MPI  # noqa: PLC0415

    comm = MPI.COMM_WORLD
    case = Path.cwd()
    solid_file = region_file("constant/solid.yaml", mesh_region)
    spec = _checked_mesh(case / solid_file, mesh_region)
    passes: list[Pass] = []
    marks = _Marks()
    if comm.rank == 0:
        shutil.rmtree(case / FOLDER, ignore_errors=True)
        _copy_case(case, case / FOLDER / "pass0")
    comm.Barrier()
    while True:
        folder = case / FOLDER / f"pass{len(passes)}"
        start = time.perf_counter()
        os.chdir(folder)
        try:
            ctx = solve()
        finally:
            os.chdir(case)
        peak = ctx.models["peak_stress"].gather()
        passes.append(_report(passes, peak, time.perf_counter() - start))
        status = _status(config, passes, peak)
        if status is None:
            _mark(marks, config, peak)
            following = case / FOLDER / f"pass{len(passes)}"
            cells = None
            if comm.rank == 0:
                cells = _prepare(case, folder, following, config, spec, marks, solid_file)
            cells = cast(int, comm.bcast(cells))
            if cells > config.max_cells:
                status = f"max_cells: the next mesh has {cells}"
        if comm.rank == 0:
            _write_report(case, passes, status, _warning(config, passes, status))
            if status is not None:
                _publish(folder, case)
        if status is not None:
            comm.Barrier()
            return ctx
        ctx.models["solid"].region.close()


def _checked_mesh(solid_file: Path, mesh_region: str) -> Any:
    from neofoam_fem.mesh.configs import GmshFile  # noqa: PLC0415
    from neofoam_fem.solver.elasticSolid.configs import load_case  # noqa: PLC0415

    region = None if mesh_region == "region0" else mesh_region
    spec = load_case(Path("."), region).mesh
    if not isinstance(spec, GmshFile) or spec.gdim != 3:
        raise ValueError(f"{solid_file}: refinement needs a 3D mesh of type gmsh")
    return spec


def _report(before: list[Pass], peak: Peak, runtime: float) -> Pass:
    change = peak.value / before[-1].peak - 1.0 if before else None
    return Pass(
        number=len(before),
        cells=peak.cells,
        size=float(peak.sizes[np.argmax(peak.highest)]),
        peak=peak.value,
        time=peak.time,
        point=[float(x) for x in peak.point],
        change=change,
        support=peak.support,
        support_distance=peak.support_distance,
        runtime=round(runtime, 2),
    )


def _status(config: RefinementConfig, passes: list[Pass], peak: Peak) -> Optional[str]:
    """Why to stop, or None to go on."""
    changes = [row.change for row in passes[-2:]]
    # once is not enough: the peak may move to another place, or be left in a corner of the
    # first mesh's facets
    if len(passes) > 2 and all(abs(change) < config.tolerance for change in changes):  # type: ignore[arg-type]
        return "converged"
    if len(passes) == config.max_passes:
        return "max_passes"
    # cells come out up to half larger than asked for
    if np.median(peak.sizes[_high(config, peak)]) <= 1.5 * config.min_size:
        return "min_size"
    return None


def _warning(config: RefinementConfig, passes: list[Pass], status: Optional[str]) -> Optional[str]:
    """A peak that still grows at the end has no value that a finer mesh would settle on."""
    if status in (None, "converged") or len(passes) < 3:
        return None
    last = passes[-1]
    growth = last.peak / passes[-3].peak - 1.0
    if growth <= config.tolerance or last.change <= 0.0:  # type: ignore[operator]
        return None
    text = f"the peak still grew by {growth:.1%} over the last two passes"
    if last.support_distance is not None and last.support_distance < 2 * last.size:
        text += f" and lies at the edge of the support {last.support!r}"
    return text + "; at such an edge or a sharp corner it grows with every finer mesh"


def _high(config: RefinementConfig, peak: Peak) -> np.ndarray:
    """The points whose cells are refined."""
    return peak.highest >= config.fraction * peak.value


def _mark(marks: _Marks, config: RefinementConfig, peak: Peak) -> None:
    high = _high(config, peak)
    sizes = np.maximum(config.factor * peak.sizes[high], config.min_size)
    marks.points = np.concatenate([marks.points, peak.points[high]])
    marks.sizes = np.concatenate([marks.sizes, sizes])


def _copy_case(source: Path, target: Path) -> None:
    for name in ("constant", "system"):
        shutil.copytree(source / name, target / name)


def _prepare(
    case: Path,
    previous: Path,
    target: Path,
    config: RefinementConfig,
    spec: Any,
    marks: _Marks,
    solid_file: Path,
) -> int:
    """Write the case of the next pass; its number of cells."""
    import yaml  # noqa: PLC0415

    _copy_case(case, target)
    mesh = target / "constant" / "refined.msh"
    used = previous / "constant" / "refined.msh"
    cells = remesh(
        first=case / spec.path,
        latest=used if used.is_file() else case / spec.path,
        geometry=case / config.geometry,
        target=mesh,
        points=marks.points / spec.scale,
        sizes=marks.sizes / spec.scale,
        grading=config.grading,
    )
    path = target / solid_file
    content = yaml.safe_load(path.read_text())
    content["mesh"]["path"] = "constant/refined.msh"
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    return cells


def _publish(last: Path, case: Path) -> None:
    for name in ("postProcessing", "results"):
        if (last / name).is_dir():
            shutil.copytree(last / name, case / name, dirs_exist_ok=True)


def _write_report(
    case: Path, passes: list[Pass], status: Optional[str], warning: Optional[str]
) -> None:
    last = passes[-1]
    print(
        f"refinement: pass {last.number}, {last.cells} cells, peak {last.peak:.6g} Pa"
        + (f" ({last.change:+.2%})" if last.change is not None else "")
        + f" at t = {last.time:.6g} s, {last.runtime:.1f} s",
        flush=True,
    )
    if status is not None:
        print(f"refinement: ended, {status}", flush=True)
    if warning is not None:
        print(f"refinement: WARNING, {warning}", flush=True)
    report = {
        "status": status or "running",
        "warning": warning,
        "passes": [asdict(row) for row in passes],
    }
    (case / FOLDER / "report.json").write_text(json.dumps(report, indent=2) + "\n")


# --------------------------------------------------------------------------------------------
# the mesh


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
