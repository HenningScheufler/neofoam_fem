# NB: no ``from __future__ import annotations`` — NeoFOAM's operations take ``ctx: Context``
# and its dependency resolver matches ``param.annotation is Context``.

"""``elasticSolid`` — solid mechanics as a NeoFOAM region solver (NeoFOAM 0.4, ``pr04/9``), with
optional heat conduction on the same mesh. ``thermalSolid`` solves heat conduction alone.

A region runs its own graph, as NeoFOAM's ``heatConductionNeoN`` does::

    time_loop: set_time_step -> increment_time -> start_step (first) -> solve_solid -> write_output

``multiRun`` runs it on a thread of its own and couples it through the exchanges of
``system/coupling.yaml``; a coupling loop wraps ``solve_solid``
(``wraps: {solid: {operations: [solve_solid]}}``) and ``start_step``, marked ``first``, runs
once per time step. Each coupled patch of ``solid.yaml`` is a port of the region
(:mod:`neofoam_fem.coupling.ports`).

Case files of a region ``<r>`` (``<r>`` empty for a single-region case)::

    system/controlDict.yaml        the case's time control (multiRun: also participants)
    constant/<r>/solid.yaml        a :class:`neofoam_fem.solid.configs.SolidCase`
    system/<r>/adjoint.yaml        optional: objectives, gradients (``models/adjoint.py``)
    system/<r>/refinement.yaml     optional: a finer mesh where the stress peaks, and a rerun
                                   (``models/refinement.py``)

Results go to ``results/<r>/solid.vtkhdf`` (T, D, von Mises), through NeoN's ``neon.vtkhdf``.
An optional model (``models/``) is switched on by its file and adds its operations to the time
loop.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from neofoam.algorithms.solution_loop.solution_loop import SolutionLoopPredicate
from neofoam.framework.context import Context
from neofoam.framework.coupling import Cells, Participant, Patch, coupling
from neofoam.framework.operations import IterativeOp, Operation, Operations, StepBuilder
from neofoam.framework.solver.runtime import core_model
from neofoam.framework.types import OperationMetadata, Schedule
from neofoam.postprocess import PostProcessConfig

from neofoam_fem import _mpi
from neofoam_fem.algorithms.time_steps import next_step
from neofoam_fem.coupling.ports import SolidGeometry, coupled_ports
from neofoam_fem.coupling.thermoelastic import TemperatureReceiver, TemperatureSender
from neofoam_fem.solver import run_command
from neofoam_fem.solver.elasticSolid.configs import (
    ControlDictConfig,
    FemNumericsConfig,
    SolidCaseConfig,
)
from neofoam_fem.solver.elasticSolid.create_fields import create_fields
from neofoam_fem.solver.elasticSolid.models import elasticSolidModel
from neofoam_fem.solver.elasticSolid.models.refinement import RefinementConfig, refine_and_rerun
from neofoam_fem.solver.elasticSolid.models.refinement import detect as refines
from neofoam_fem.solver.elasticSolid.solver_spec import elasticSolid

if TYPE_CHECKING:
    from neofoam_fem.solid.region import SolidRegion

elasticSolid.config(ControlDictConfig)
elasticSolid.config(SolidCaseConfig)
elasticSolid.config(FemNumericsConfig)
elasticSolid.config(PostProcessConfig)  # in-situ tables (system/postProcess.yaml)
elasticSolid.models(elasticSolidModel)  # optional: each switched on by its own file
elasticSolid.on_instantiate = _mpi.start


def temperature_port(region: "SolidRegion") -> TemperatureSender | TemperatureReceiver:
    if region.thermal is not None:
        return TemperatureSender(region)
    return TemperatureReceiver(region)


@elasticSolid.initializer  # type: ignore[misc]
def initialize(self: Any) -> Context:
    """Initialize the runtime's region (the whole case when it has none) and its ports."""
    init = create_fields(self.region)
    ctx = init.run()
    _mpi.release_at_exit(ctx)
    self.core_models = init.core_models
    self.optional_models = init.optional_models
    region = ctx.models["solid"].region
    ports = coupled_ports(region) if self.coupling is not None else {}
    temperature = None
    if self.coupling is not None and "temperature" in self.coupling.ports:
        temperature = temperature_port(region)
    temperature_region = region if temperature is not None else None
    ctx.models["coupling"] = Participant(self.coupling, SolidGeometry(ports, temperature_region))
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


@elasticSolid.execution_graph_step  # type: ignore[misc]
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


@elasticSolid.operation(schedule=Schedule(first=True))  # type: ignore[misc]
def start_step(self: Any, ctx: Context) -> None:
    """Make the current state the old time; ``first``: once per time step in a coupling loop."""
    ctx.models["solid"].start_step()


@elasticSolid.operation(depends_on=["start_step"])  # type: ignore[misc]
def solve_solid(self: Any, ctx: Context) -> None:
    """Solve the temperature, then the displacement, at the end of the current step."""
    ctx.models["solid"].solve(ctx.time.delta_t, ctx.time.value)


# no dependency on solve_solid: a coupling loop that wraps solve_solid leaves it outside, so it
# writes once per time step
@elasticSolid.operation()  # type: ignore[misc]
def write_output(self: Any, ctx: Context) -> None:
    if ctx.time.write_time:
        ctx.models["solid"].write(ctx.time.value)


def run(region: Optional[str] = None) -> Context:
    """Run one region and close its output when the solver finishes."""
    mesh_region = region or "region0"

    def solve() -> Context:
        ctx = elasticSolid.instantiate(region=region, mesh_region=mesh_region).run()
        ctx.models["solid"].close_output()
        return ctx

    try:
        if refines(Path("."), mesh_region):
            config = RefinementConfig.load(case_dir=Path("."), mesh_region=mesh_region)
            return refine_and_rerun(config, solve, mesh_region)
        return solve()
    except Exception:
        _mpi.abort_if_parallel()
        raise


def main(argv: list[str]) -> Any:
    return run_command(argv, run)
