# NB: no ``from __future__ import annotations`` — NeoFOAM's operations take ``ctx: Context``
# and its dependency resolver matches ``param.annotation is Context``.

"""``fenicsxSolid`` — the dolfinx solid as a NeoFOAM region solver (``coupling/9-heated-plate``).

A region runs its own graph, as NeoFOAM's ``heatConductionNeoN`` does::

    time_loop: set_time_step -> increment_time -> start_step (first) -> solve_solid -> write_output

``multiRun`` runs it on a thread of its own and couples it through the ports of
``system/coupling.yaml``; a coupling loop wraps ``solve_solid``
(``wraps: {solid: {operations: [solve_solid]}}``) and ``start_step``, marked ``first``, runs
once per time step. Each coupled patch of ``solid.yaml`` is a ``@coupled`` port of the region,
named after the patch:

======================  ================================  ================================
``solid.yaml`` type     sends                             receives
======================  ================================  ================================
``coupledHeatFlux``     ``WallTemperature{T}``            ``WallHeatFlux{q}`` (Neumann)
``coupledTemperature``  ``WallHeatFlux{q}``               ``WallTemperature{T}`` (Dirichlet)
``coupledForce``        ``WallDisplacement{D}``           ``WallTraction{traction}``
======================  ================================  ================================

``q`` is the heat flux per area into the sending region, as NeoFOAM's ``WallHeatFlux``. The
rows are the patch dofs this process owns; their points (padded to 3D, as OpenFOAM's face
centres are) are the port's "face centres" for the mapping. A ``coupledConduction`` patch
(per-dof Robin data) is set from Python only, not coupled.

Case files of a region ``<r>`` (``<r>`` is ``.`` for a single-region case)::

    <r>/constant/solid.yaml        a :class:`neofoam_mechanics.io.SolidCase`
    <r>/system/controlDict.yaml    its time control; without it the case's
                                   system/controlDict.yaml (multiRun: also participants)

Results go to ``<r>/results/solid.vtkhdf`` (T, D, von Mises): one VTKHDF part per process
through NeoFOAM's ``neofoam.io.vtkhdf``, or, with a neofoam without it, the local
:mod:`neofoam_mechanics.vtkhdf` (``solid_<rank>.vtkhdf`` per process in parallel).

NeoFOAM's solver registry only scans ``neofoam.solver.<name>``; the ``neofoam.region_solvers``
entry point group of this package is resolved by :mod:`neofoam_mechanics.plugin`.
"""

from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from neofoam.algorithms.solution_loop.config import TimeControlConfig
from neofoam.algorithms.solution_loop.solution_loop import SolutionLoopPredicate, solutionLoop
from neofoam.framework.context import Context
from neofoam.framework.coupling import Array, FaceData, Participant, Patch, coupled, coupling
from neofoam.framework.initialization import (
    InitializerBuilder,
    InitStep,
    LoadResult,
    StagedInitRunner,
    StagedInitSpec,
    field,
)
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelRuntime
from neofoam.framework.operations import IterativeOp, Operation, Operations, StepBuilder
from neofoam.framework.solver import Solver
from neofoam.framework.types import OperationMetadata
from neofoam.io import YAML, IOStrategy
from pydantic import ConfigDict

from neofoam_mechanics import iteration_state  # noqa: F401  registers the Function handler
from neofoam_mechanics.io import CoupledForce, CoupledHeatFlux, CoupledTemperature, SolidCase

__all__ = [
    "SolidControlDictConfig",
    "WallDisplacement",
    "WallHeatFlux",
    "WallTemperature",
    "WallTraction",
    "coupled_ports",
    "fenicsxSolid",
    "load_case",
    "region_dir",
    "run",
]

CASE_FILE = Path("constant") / "solid.yaml"
CONTROL_DICT = Path("system") / "controlDict.yaml"


@IOStrategy(YAML("system/controlDict.yaml"))
class SolidControlDictConfig(TimeControlConfig):
    """``system/controlDict.yaml``: the time control of a fenicsxSolid case or region.

    Other keys (a multiRun case's ``participants``) are ignored, so a region without a
    controlDict of its own reads the case's."""

    model_config = ConfigDict(extra="ignore")


def region_dir(region: Optional[str]) -> Path:
    """The case directory of ``region``: ``<region>/``, or ``.`` without a region."""
    return Path(region) if region is not None else Path(".")


def control_dict(case_dir: Path) -> SolidControlDictConfig:
    """The region's time control: ``<r>/system/controlDict.yaml``, else the case's."""
    own = case_dir / CONTROL_DICT
    return SolidControlDictConfig.load(case_dir=case_dir if own.is_file() else Path("."))


def load_case(case_dir: Path = Path(".")) -> SolidCase:
    """The region's :class:`SolidCase` from ``<case_dir>/constant/solid.yaml``."""
    path = case_dir / CASE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"fenicsxSolid needs {path}")
    return SolidCase.model_validate(yaml.safe_load(path.read_text()))


# --------------------------------------------------------------------------------------------
# what the ports exchange (paired with a partner's models by their field names)


class WallTemperature(FaceData):
    """The wall temperature per row, as NeoFOAM's ``neofoam.solver.regions.WallTemperature``."""

    T: Array


class WallHeatFlux(FaceData):
    """The heat flux per area into the sending region, as NeoFOAM's ``WallHeatFlux``."""

    q: Array


class WallDisplacement(FaceData):
    """The displacement per row, ``(n, 3)``."""

    D: Array


class WallTraction(FaceData):
    """The traction (force per area acting on the solid) per row, ``(n, 3)`` or ``(n, gdim)``."""

    traction: Array


def _pad3(rows: np.ndarray) -> np.ndarray:
    """``(n, dim)`` rows as ``(n, 3)``, zeros added."""
    rows = np.asarray(rows, dtype=float).reshape(len(rows), -1)
    padded = np.zeros((len(rows), 3))
    padded[:, : rows.shape[1]] = rows
    return padded


@coupled
class HeatFluxPort:
    """``coupledHeatFlux``, the Neumann side: takes the partner's heat flux, sends its wall T."""

    def __init__(self, interface: Any) -> None:
        self.interface = interface

    @coupled.sends
    def send(self) -> WallTemperature:
        return WallTemperature(T=self.interface.wall_temperature())

    @coupled.receives
    def receive(self, data: WallHeatFlux) -> None:
        # the partner's q flows into the partner: out of the solid
        self.interface.set_heat_flux_in(-np.asarray(data.q, dtype=float))


@coupled
class TemperaturePort:
    """``coupledTemperature``, the Dirichlet side: takes the partner's wall T, sends its heat
    flux."""

    def __init__(self, interface: Any) -> None:
        self.interface = interface

    @coupled.sends
    def send(self) -> WallHeatFlux:
        return WallHeatFlux(q=self.interface.heat_flux_in())

    @coupled.receives
    def receive(self, data: WallTemperature) -> None:
        self.interface.set_wall_temperature(data.T)


@coupled
class ForcePort:
    """``coupledForce``: takes the partner's traction, sends its displacement."""

    def __init__(self, interface: Any) -> None:
        self.interface = interface

    @coupled.sends
    def send(self) -> WallDisplacement:
        return WallDisplacement(D=_pad3(self.interface.displacement()))

    @coupled.receives
    def receive(self, data: WallTraction) -> None:
        self.interface.receive_traction(data.traction)


def coupled_ports(region: Any) -> dict[str, Any]:
    """The ``@coupled`` port of each coupled patch of the :class:`SolidRegion`, by patch."""
    case = region.case
    thermal = case.thermal.patches if case.thermal else {}
    mechanical = case.mechanical.patches if case.mechanical else {}
    ports: dict[str, Any] = {}
    for patch, bc in thermal.items():
        if isinstance(bc, CoupledHeatFlux):
            ports[patch] = HeatFluxPort(region.thermal_interface(patch))
        elif isinstance(bc, CoupledTemperature):
            ports[patch] = TemperaturePort(region.thermal_interface(patch))
    for patch, bc in mechanical.items():
        if isinstance(bc, CoupledForce):
            if patch in ports:
                raise ValueError(
                    f"patch {patch!r} is coupled thermally ({thermal[patch].type}) and "
                    "mechanically (coupledForce); a port's patch has one set of points, so "
                    "couple one of them on another patch"
                )
            ports[patch] = ForcePort(region.mechanical_interface(patch))
    return ports


class SolidGeometry:
    """The region's :class:`~neofoam.framework.coupling.MeshGeometry`: a coupled patch's
    "faces" are its port's dofs (3D points), their areas the patch area each dof stands for."""

    def __init__(self, ports: dict[str, Any]) -> None:
        self._ports = ports

    def face_centres(self, patch: str) -> Any:
        return _pad3(self._ports[patch].interface.coordinates())

    def face_areas(self, patch: str) -> Any:
        interface = self._ports[patch].interface
        return interface.areas() if hasattr(interface, "areas") else None

    def cell_centres(self) -> Any:
        return None

    def cell_volumes(self) -> Any:
        return None


# --------------------------------------------------------------------------------------------
# the region's models


def _communicator(coupling: Any, region: Optional[str]) -> Any:
    """The region's MPI communicator: multiRun's for a region on several processes, its own
    process for one of a multiRun case under ``mpirun``, else the world."""
    from mpi4py import MPI

    comm = getattr(coupling, "comm", None)
    if comm is not None:
        return comm.comm
    if region is not None and MPI.COMM_WORLD.size > 1:
        return MPI.COMM_SELF
    return MPI.COMM_WORLD


class SolidModel:
    """``models.solid``: the :class:`~neofoam_mechanics.solid.SolidRegion` and its output."""

    def __init__(self, case: SolidCase, case_dir: Path, comm: Any) -> None:
        from neofoam_mechanics.solid import SolidRegion  # dolfinx only here

        self.region = SolidRegion(case, comm=comm, case_dir=case_dir)
        self.comm = comm
        self.results = case_dir / "results" / "solid.vtkhdf"
        self._writer: Optional[_VtkHdfOutput] = None

    def start_step(self) -> None:
        self.region.start_step()

    def solve(self, dt: float) -> None:
        self.region.solve(dt)

    def write(self, time: float) -> None:
        if self._writer is None:
            self._writer = _VtkHdfOutput(self.region, self.results, self.comm)
            self.results = self._writer.path  # solid_<rank>.vtkhdf in a parallel fallback
        self._writer.write(time)


def _vtkhdf_writer(path: Path, export: Any, comm: Any) -> tuple[Any, Path]:
    """NeoFOAM's ``VtkHdfWriter`` (one file, one part per process) or, with a neofoam
    without ``neofoam.io.vtkhdf``, the local :class:`~neofoam_mechanics.vtkhdf.VtkHdfFile`
    (one file per process, ``solid_<rank>.vtkhdf`` in parallel); and the path it writes."""
    try:
        from neofoam.io.vtkhdf import VtkHdfWriter
    except ImportError:
        from neofoam_mechanics.vtkhdf import VtkHdfFile

        if comm.size > 1:
            path = path.with_name(f"{path.stem}_{comm.rank}{path.suffix}")
        nodes = int(export.offsets()[1]) if len(export.offsets()) > 1 else 1
        cells = export.connectivity().reshape(-1, nodes)
        cell_type = int(export.cell_types()[0]) if len(cells) else 0
        return VtkHdfFile(path, export.points(), cells, cell_type), path
    return VtkHdfWriter(path, export, comm=comm), path


class _VtkHdfOutput:
    """``T``, ``D`` (components and magnitude) on P1 and the von Mises stress per cell (this
    process's cells), through :func:`_vtkhdf_writer`."""

    def __init__(self, region: Any, path: Path, comm: Any) -> None:
        from dolfinx import fem

        from neofoam_mechanics.vtk_export import DolfinxMeshExport

        msh = region.mesh.mesh
        self.region = region
        export = DolfinxMeshExport(msh)
        self._V = export.V
        self._n_cells = export.n_cells
        self._file, self.path = _vtkhdf_writer(path, export, comm)
        self._scalar = fem.Function(self._V)
        if region.mechanical is not None:
            gdim = msh.geometry.dim
            self._vector = fem.Function(fem.functionspace(msh, ("Lagrange", 1, (gdim,))))
            self._dg0 = fem.Function(fem.functionspace(msh, ("DG", 0)))

    def write(self, time: float) -> None:
        point_data: dict[str, np.ndarray] = {}
        cell_data: dict[str, np.ndarray] = {}
        if self.region.thermal is not None:
            self._scalar.interpolate(self.region.thermal.T)
            point_data["T"] = self._scalar.x.array.copy()
        if self.region.mechanical is not None:
            mech = self.region.mechanical
            self._vector.interpolate(mech.u)
            D = self._vector.x.array.reshape(-1, mech.gdim)
            for i, c in enumerate("xyz"[: mech.gdim]):
                point_data[f"D_{c}"] = D[:, i].copy()
            point_data["D_mag"] = np.linalg.norm(D, axis=1)
            self._dg0.interpolate(mech.von_mises())
            cell_data["von_mises"] = self._dg0.x.array[: self._n_cells].copy()
        self._file.write(time, point_data=point_data, cell_data=cell_data)


def create_init(case_dir: Path, comm: Any) -> StagedInitRunner:
    """The staged initialization of one fenicsxSolid region (like heatConductionNeoN's)."""
    spec_builder = StagedInitSpec.build("fenicsxSolid")

    @spec_builder.load
    def load_config() -> LoadResult:
        loop = ModelRuntime(
            spec=solutionLoop, name="solutionLoop_main", config=control_dict(case_dir)
        )
        return LoadResult(core_models=[loop, load_case(case_dir)], optional_models=[])

    @spec_builder.build
    def build_lazy(core_models: list[Any], optional_models: list[Any]) -> list[InitStep]:
        loop, case = core_models

        def create_solid(_ctx: dict[str, Any]) -> Any:
            return SolidModel(case, case_dir, comm)

        builder = InitializerBuilder()
        builder.add_core_models([("solution_loop_model", loop)])
        builder.add(
            init_model("solutionLoop", lambda _ctx: loop, depends_on=["models.solution_loop"])
        )
        builder.add(init_model("solid", create_solid))
        if case.thermal is not None:
            builder.add(
                field(
                    "T",
                    lambda ctx: ctx["models.solid"].region.thermal.T,
                    depends_on=["models.solid"],
                )
            )
        if case.mechanical is not None:
            builder.add(
                field(
                    "D",
                    lambda ctx: ctx["models.solid"].region.mechanical.u,
                    depends_on=["models.solid"],
                )
            )
        return builder.build()

    return StagedInitRunner(spec_builder.finalize())


# --------------------------------------------------------------------------------------------
# the solver

fenicsxSolid = Solver("fenicsxSolid")
fenicsxSolid.config(SolidControlDictConfig)


# A region's context built when multiRun instantiates it, by id of its runtime.
_INITIALIZED: dict[int, Context] = {}
_instantiate = fenicsxSolid.instantiate


def _instantiate_initialized(
    argv: Optional[list[Any]] = None, region: Optional[str] = None, coupling: Any = None
) -> Any:
    """``fenicsxSolid.instantiate``; a region of a multiRun case is initialized right away.

    multiRun instantiates every region on the main thread, then runs each on a thread of its
    own. dolfinx compiles its forms with cffi, which changes the process's working directory
    while it compiles: on a region's thread that would move the relative paths of every other
    region (and race a second fenicsxSolid). So a region builds (and compiles) everything here,
    and its run picks the context up.
    """
    runtime = _instantiate(argv=argv, region=region, coupling=coupling)
    if region is not None:
        _INITIALIZED[id(runtime)] = runtime.initialize()
    return runtime


fenicsxSolid.instantiate = _instantiate_initialized  # type: ignore[method-assign]


@fenicsxSolid.initializer
def initialize(self: Any) -> Context:
    """Initialize the runtime's region (the whole case when it has none) and its ports."""
    built = _INITIALIZED.pop(id(self), None)
    if built is not None:
        return built
    case_dir = region_dir(self.region)
    init = create_init(case_dir, _communicator(self.coupling, self.region))
    ctx = init.run()
    self.core_models = init.core_models
    solid = ctx.models["solid"].region
    ports = coupled_ports(solid) if self.coupling is not None else {}
    ctx.models["coupling"] = Participant(self.coupling, SolidGeometry(ports))
    for patch, port in ports.items():
        coupling(ctx).add(Patch(patch), port)
    ctx.models["ports"] = ports
    return ctx


@fenicsxSolid.execution_graph_step
def execution_graph(self: Any, ctx: Context) -> tuple[StepBuilder, Operations]:
    """The time loop: step, solve (wrapped by the coupling loop), write."""
    loop_ops = Operations(ctx.models["solutionLoop"].operations)
    builder = StepBuilder()
    time_loop_op = Operation(
        func=IterativeOp(SolutionLoopPredicate()),
        metadata=OperationMetadata(op_name="time_loop"),
    )
    with builder.loop(time_loop_op) as time_builder:
        time_builder.step(loop_ops["set_time_step"])
        time_builder.step(loop_ops["increment_time"])
        time_builder.step(self.operations["start_step"])
        time_builder.step(self.operations["solve_solid"])
        time_builder.step(self.operations["write_output"])
    return builder, Operations()


@fenicsxSolid.operation(first=True)
def start_step(self: Any, ctx: Context) -> None:
    """Make the current state the old time; ``first``: once per time step in a coupling loop."""
    ctx.models["solid"].start_step()


@fenicsxSolid.operation(depends_on=["start_step"])
def solve_solid(self: Any, ctx: Context) -> None:
    """Solve the temperature, then the displacement, at the end of the current step."""
    ctx.models["solid"].solve(ctx.time.delta_t)


@fenicsxSolid.operation(depends_on=["solve_solid"], final=True)
def write_output(self: Any, ctx: Context) -> None:
    """Write the results on a write step; ``final``: once, after the step's last coupling pass
    (downstream of ``solve_solid``, it is inside the loop that wraps it)."""
    if ctx.time.write_time:
        ctx.models["solid"].write(ctx.time.value)


def run(region: Optional[str] = None) -> Context:
    """Run a fenicsxSolid case (or one region of it) in the working directory with the time
    loop of its ``system/controlDict.yaml``; return the final Context."""
    return fenicsxSolid.instantiate(region=region).run()
