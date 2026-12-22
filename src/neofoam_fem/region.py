# NB: no ``from __future__ import annotations`` — NeoFOAM's operations take ``ctx: Context``
# and its dependency resolver matches ``param.annotation is Context``.

"""``solidFEM`` — the dolfinx solid as a NeoFOAM region solver (NeoFOAM 0.4, ``pr04/9``).

A region runs its own graph, as NeoFOAM's ``heatConductionNeoN`` does::

    time_loop: set_time_step -> increment_time -> start_step (first) -> solve_solid -> write_output

``multiRun`` runs it on a thread of its own and couples it through the exchanges of
``system/coupling.yaml``; a coupling loop wraps ``solve_solid``
(``wraps: {solid: {operations: [solve_solid]}}``) and ``start_step``, marked ``first``, runs
once per time step. Each coupled patch of ``solid.yaml`` is a ``@coupled`` port of the region,
named after the patch:

=====================  ==================================  ==================================
``solid.yaml`` type    sends                               receives
=====================  ==================================  ==================================
``coupledConduction``  ``NearWallTemperature{T, kDelta}``  ``NearWallTemperature{T, kDelta}``
``coupledForce``       ``WallDisplacement{D}``             ``WallTraction{traction}``
=====================  ==================================  ==================================

``coupledConduction`` is Robin on both sides (the partner is ``coupledMixed``): the solid
sends its sink temperature ``T + q_out / h`` and ``h = k / delta`` at the patch dofs. The
port's rows are the patch dofs, padded to 3D: they are its face centres (the thermal data and
``WallTraction``) and its patch points (``WallDisplacement``).

Case files of a region ``<r>`` (``<r>`` empty for a single-region case)::

    system/controlDict.yaml        the case's time control (multiRun: also participants)
    constant/<r>/solid.yaml        a :class:`neofoam_fem.solid.configs.SolidCase`
    system/<r>/adjoint.yaml        optional: objectives, gradients (:mod:`neofoam_fem.adjoint`)
    system/<r>/refinement.yaml     optional: a finer mesh where the stress peaks, and a rerun
                                   (:mod:`neofoam_fem.refinement`)

Results go to ``results/<r>/solid.vtkhdf`` (T, D, von Mises), through NeoN's ``neon.vtkhdf``.
An optional model (:mod:`neofoam_fem.models`) is switched on by its file and adds its operations
to the time loop.

The elastic and thermal solvers share this region lifecycle.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, cast

import numpy as np
from neofoam.algorithms.solution_loop.config import TimeControlConfig
from neofoam.algorithms.solution_loop.solution_loop import SolutionLoopPredicate, solutionLoop
from neofoam.framework.context import Context
from neofoam.framework.coupling import Cells, Participant, Patch, coupled, coupling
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
from neofoam.framework.solver import Solver, SolverSpec
from neofoam.framework.solver.runtime import core_model
from neofoam.framework.types import OperationMetadata, Schedule
from neofoam.io import YAML, BaseConfig, IOStrategy
from neofoam.postprocess import PostProcessConfig, postProcess
from neofoam.solver.regions import NearWallTemperature, WallDisplacement, WallTraction

from neofoam_fem import _mpi
from neofoam_fem import adjoint as _adjoint  # noqa: F401  # registers the model
from neofoam_fem import (
    postprocess as _postprocess,  # also registers the solid sources
)
from neofoam_fem.algorithms.time_steps import TimePhase, next_step
from neofoam_fem.coupling.thermoelastic import temperature_cell_centres
from neofoam_fem.fields.bc import CoupledConduction, CoupledForce
from neofoam_fem.io.case_config import NumericsConfig, load_split_case, read_yaml
from neofoam_fem.io.field_io import FieldIO
from neofoam_fem.models import solidFEMModel
from neofoam_fem.refinement import RefinementConfig, refine_and_rerun  # registers the model
from neofoam_fem.refinement import detect as refines
from neofoam_fem.solid.configs import SolidCase
from neofoam_fem.solid_model import SolidModel

__all__ = [
    "ControlDictConfig",
    "SolidCaseConfig",
    "coupled_ports",
    "solidFEM",
    "load_case",
    "run",
]

CASE_FILE = "solid.yaml"


@IOStrategy(YAML("system/controlDict.yaml"))
class ControlDictConfig(TimeControlConfig):  # type: ignore[misc]
    """``system/controlDict.yaml``: the case's time control (a multiRun case's
    ``participants`` are ignored). ``timeSteps`` gives different steps to the phases of a run
    (:mod:`neofoam_fem.algorithms.time_steps`); ``deltaT`` is then not used."""

    timeSteps: list[TimePhase] = []
    fieldIO: FieldIO | None = None


@IOStrategy(YAML(f"constant/{CASE_FILE}"))
class SolidCaseConfig(SolidCase, BaseConfig):  # type: ignore[misc]
    """``constant/<region>/solid.yaml``: the solid region (mesh, materials, the thermal and
    the mechanical problem with its supports, loads and contact pairs). Declared as a NeoFOAM
    config, so NeoFOAM's case tools (MCP ``list_configs``, ``config_schema``, ``save_case``,
    ``validate_case``) author it like any other solver's files."""


@IOStrategy(YAML("system/numerics.yaml"))
class FemNumericsConfig(NumericsConfig, BaseConfig, extra="allow"):  # type: ignore[misc]
    """Discretization and optional PETSc or Ginkgo settings for FEM regions."""


def case_file(case_dir: Path, region: Optional[str]) -> Path:
    return case_dir / "constant" / (region or "") / CASE_FILE


def load_case(case_dir: Path = Path("."), region: Optional[str] = None) -> SolidCase:
    """The region's :class:`SolidCase` from ``constant/<region>/solid.yaml``."""
    config_region = "" if region is None or region == "region0" else region
    numerics_path = case_dir / "system" / config_region / "numerics.yaml"
    if numerics_path.is_file():
        numerics = read_yaml(numerics_path) or {}
        if "fem" not in numerics or {"thermal", "mechanical"} & numerics.keys():
            return load_split_case(case_dir, region)
    path = case_file(case_dir, region)
    if not path.is_file():
        raise FileNotFoundError(f"solidFEM needs {path}")
    return cast(
        SolidCaseConfig, SolidCaseConfig.load(case_dir=case_dir, mesh_region=region or "region0")
    )


def _pad3(rows: np.ndarray) -> np.ndarray:
    """``(n, dim)`` rows as ``(n, 3)``, zeros added."""
    rows = np.asarray(rows, dtype=float).reshape(len(rows), -1)
    padded = np.zeros((len(rows), 3))
    padded[:, : rows.shape[1]] = rows
    return padded


@coupled
class ConductionPort:
    """``coupledConduction``: Robin, the partner's near-wall temperature and conductance."""

    def __init__(self, interface: Any) -> None:
        self.interface = interface

    @coupled.sends  # type: ignore[misc]
    def send(self) -> NearWallTemperature:
        return NearWallTemperature(
            T=self.interface.sink_temperature(), kDelta=self.interface.heat_transfer_coefficient()
        )

    @coupled.receives  # type: ignore[misc]
    def receive(self, data: NearWallTemperature) -> None:
        self.interface.receive(data.T, data.kDelta)


@coupled
class ForcePort:
    """``coupledForce``: takes the partner's traction, sends its displacement."""

    def __init__(self, interface: Any) -> None:
        self.interface = interface

    @coupled.sends  # type: ignore[misc]
    def send(self) -> WallDisplacement:
        return WallDisplacement(D=_pad3(self.interface.displacement()))

    @coupled.receives  # type: ignore[misc]
    def receive(self, data: WallTraction) -> None:
        gdim = self.interface.coordinates().shape[1]
        self.interface.receive_traction(np.asarray(data.traction)[:, :gdim])


def coupled_ports(region: Any) -> dict[str, Any]:
    """The ``@coupled`` port of each coupled patch of the :class:`SolidRegion`, by patch."""
    case = region.case
    thermal = case.thermal.patches if case.thermal else {}
    mechanical = case.mechanical.patches if case.mechanical else {}
    ports: dict[str, Any] = {}
    for patch, bc in thermal.items():
        if isinstance(bc, CoupledConduction):
            ports[patch] = ConductionPort(region.thermal_interface(patch))
    for patch, bc in mechanical.items():
        if isinstance(bc, CoupledForce):
            if patch in ports:
                raise ValueError(
                    f"patch {patch!r} is both coupledConduction and coupledForce; a port's "
                    "patch has one set of points, so couple one of them on another patch"
                )
            ports[patch] = ForcePort(region.mechanical_interface(patch))
    return ports


class SolidGeometry:
    """The region's mesh geometry for the coupling: a port's faces and points are its dofs."""

    def __init__(self, ports: dict[str, Any], temperature_region: Any = None) -> None:
        self._ports = ports
        self._temperature_region = temperature_region

    def face_centres(self, patch: str) -> Any:
        return _pad3(self._ports[patch].interface.coordinates())

    def face_areas(self, patch: str) -> Any:
        return None

    def patch_points(self, patch: str) -> Any:
        return _pad3(self._ports[patch].interface.coordinates())

    def cell_centres(self) -> Any:
        if self._temperature_region is not None:
            return temperature_cell_centres(self._temperature_region)
        return None

    def cell_volumes(self) -> Any:
        return None


def create_init(
    case_dir: Optional[Path] = None,
    region: Optional[str] = None,
    *,
    spec: SolverSpec | None = None,
    load_solid: Callable[[Path, str | None], SolidCase] = load_case,
) -> StagedInitRunner:
    """Load case settings and build the solid model and its active fields."""
    active_spec = solidFEM if spec is None else spec
    spec_builder = StagedInitSpec.build(active_spec.name)
    resolved_case_dir = case_dir or Path(".")

    @spec_builder.load  # type: ignore[misc]
    def load_config() -> LoadResult:
        from mpi4py import MPI  # only where a case runs: it starts MPI  # noqa: PLC0415

        loop = ModelRuntime(
            spec=solutionLoop,
            name="solutionLoop_main",
            config=ControlDictConfig.load(case_dir=resolved_case_dir),
        )
        # the region's tables (system/<region>/postProcess.yaml), stepped last
        post = postProcess.instantiate(resolved_case_dir, "main", mesh_region=region or "region0")
        _postprocess.write_on_first_process(post.config, MPI.COMM_WORLD)
        return LoadResult(
            core_models=[loop, load_solid(resolved_case_dir, region), post],
            optional_models=active_spec.detect_optional_models(
                resolved_case_dir, region or "region0"
            ),
        )

    @spec_builder.build  # type: ignore[misc]
    def build_lazy(core_models: list[Any], optional_models: list[Any]) -> list[InitStep]:
        loop, case, post = core_models

        def create_solid(_ctx: dict[str, Any]) -> Any:
            return SolidModel(case, resolved_case_dir, region)

        builder = InitializerBuilder()
        builder.add_core_models([("solution_loop_model", loop), ("post_process_model", post)])
        builder.add(
            init_model("solutionLoop", lambda _ctx: loop, depends_on=["models.solution_loop"])
        )
        builder.add(init_model("solid", create_solid))
        # the fields are the dof arrays: multiRun's summary takes np.asarray of a region's
        # fields, which never returns for a dolfinx Function
        if case.thermal is not None:
            builder.add(
                field(
                    "T",
                    lambda ctx: ctx["models.solid"].region.thermal.T.x.array,
                    depends_on=["models.solid"],
                )
            )
        if case.mechanical is not None:
            builder.add(
                field(
                    "D",
                    lambda ctx: ctx["models.solid"].region.mechanical.u.x.array,
                    depends_on=["models.solid"],
                )
            )
        builder.add_optional_models(optional_models)
        for optional in optional_models:
            builder.add_model(optional.spec.name, optional)
        return cast(list[InitStep], builder.build())

    return StagedInitRunner(spec_builder.finalize(), region=region)


solidFEM = Solver("thermoelasticSolid")
solidFEM.config(ControlDictConfig)
solidFEM.config(SolidCaseConfig)
solidFEM.config(FemNumericsConfig)
solidFEM.config(PostProcessConfig)  # in-situ tables (system/postProcess.yaml)
solidFEM.models(solidFEMModel)  # optional: each switched on by its own file
solidFEM.on_instantiate = _mpi.start


@solidFEM.initializer  # type: ignore[misc]
def initialize(self: Any) -> Context:
    """Initialize the runtime's region (the whole case when it has none) and its ports."""
    return initialize_region(self, create_init(region=self.region))


def initialize_region(
    runtime: Any, init: StagedInitRunner, temperature_port: Callable[[Any], Any] | None = None
) -> Context:
    ctx = init.run()
    _mpi.release_at_exit(ctx)
    runtime.core_models = init.core_models
    runtime.optional_models = init.optional_models
    region = ctx.models["solid"].region
    ports = coupled_ports(region) if runtime.coupling is not None else {}
    temperature = None
    if temperature_port is not None and runtime.coupling is not None:
        if "temperature" in runtime.coupling.ports:
            temperature = temperature_port(region)
    temperature_region = region if temperature is not None else None
    ctx.models["coupling"] = Participant(runtime.coupling, SolidGeometry(ports, temperature_region))
    for patch, port in ports.items():
        coupling(ctx).add(Patch(patch), port)
    if temperature is not None:
        coupling(ctx).add(Cells("temperature"), temperature)
    return ctx


class TimeLoopPredicate:
    """Whether the run goes on, with the next step already that of its phase (``timeSteps``):
    the solution loop compares what is left of the run with the step."""

    def __call__(self, ctx: Context) -> bool:
        loop = ctx.models["solution_loop"]
        phases = ctx.models["solutionLoop"].config.timeSteps
        if phases:
            now = loop.state
            step = next_step(phases, now.value - now.start_time, now.end_time - now.start_time)
            loop.set_delta_t(step, adjust=False)
        return bool(SolutionLoopPredicate()(ctx))


@solidFEM.execution_graph_step  # type: ignore[misc]
def execution_graph(self: Any, ctx: Context) -> tuple[StepBuilder, Operations]:
    """The time loop: start step -> solve (T, then D; wrapped by a coupling loop) -> write ->
    the postProcess tables; the optional models place their operations themselves."""
    loop_ops = Operations(ctx.models["solutionLoop"].operations)
    post_ops = Operations(core_model(self.state, "postProcess").operations)
    builder = StepBuilder()
    time_loop_op = Operation(
        func=IterativeOp(TimeLoopPredicate()),
        metadata=OperationMetadata(op_name="time_loop"),
    )
    with builder.loop(time_loop_op) as time_builder:
        time_builder.step(loop_ops["set_time_step"])
        time_builder.step(loop_ops["increment_time"])
        time_builder.step(self.operations["start_step"])
        time_builder.step(self.operations["solve_solid"])
        time_builder.step(self.operations["write_output"])
        # pure readers, last: a CSV row and the results just written agree
        for op in post_ops:
            time_builder.step(op)
    model_ops = Operations()
    for optional in self.optional_models:
        model_ops.add(optional.operations)
    return builder, model_ops


@solidFEM.operation(schedule=Schedule(first=True))  # type: ignore[misc]
def start_step(self: Any, ctx: Context) -> None:
    """Make the current state the old time; ``first``: once per time step in a coupling loop."""
    ctx.models["solid"].start_step()


@solidFEM.operation(depends_on=["start_step"])  # type: ignore[misc]
def solve_solid(self: Any, ctx: Context) -> None:
    """Solve the temperature, then the displacement, at the end of the current step."""
    ctx.models["solid"].solve(ctx.time.delta_t, ctx.time.value)


# no dependency on solve_solid: a coupling loop that wraps solve_solid leaves it outside, so it
# writes once per time step
@solidFEM.operation()  # type: ignore[misc]
def write_output(self: Any, ctx: Context) -> None:
    if ctx.time.write_time:
        ctx.models["solid"].write(ctx.time.value)


def configure_solver(
    spec: SolverSpec,
    config: type[SolidCaseConfig],
    model_family: Any,
    create_fields: Callable[[str | None], StagedInitRunner],
    temperature_port: Callable[[Any], Any],
) -> None:
    spec.config(ControlDictConfig)
    spec.config(config)
    spec.config(FemNumericsConfig)
    spec.config(PostProcessConfig)
    spec.models(model_family)
    spec.on_instantiate = _mpi.start

    @spec.initializer  # type: ignore[misc]
    def initialize(self: Any) -> Context:
        return initialize_region(self, create_fields(self.region), temperature_port)

    spec.execution_graph_step(execution_graph)
    spec.operation(schedule=Schedule(first=True))(start_step)
    spec.operation(depends_on=["start_step"])(solve_solid)
    spec.operation()(write_output)


def run(region: Optional[str] = None) -> Context:
    """Run the combined thermoelastic model in one region."""
    return run_solver(solidFEM, region, refine=True)


def run_solver(spec: SolverSpec, region: str | None, *, refine: bool) -> Context:
    """Run one region and close its output when the solver finishes."""
    mesh_region = region or "region0"

    def solve() -> Context:
        ctx = spec.instantiate(region=region, mesh_region=mesh_region).run()
        ctx.models["solid"].close_output()
        return ctx

    try:
        if refine and refines(Path("."), mesh_region):
            config = RefinementConfig.load(case_dir=Path("."), mesh_region=mesh_region)
            return refine_and_rerun(config, solve, mesh_region)
        return solve()
    except Exception:
        _mpi.abort_if_parallel()
        raise
