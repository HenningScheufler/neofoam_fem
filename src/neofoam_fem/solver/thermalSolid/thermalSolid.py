# NB: no ``from __future__ import annotations`` — NeoFOAM's operations take ``ctx: Context``
# and its dependency resolver matches ``param.annotation is Context``.

"""``thermalSolid`` — heat conduction in a solid as a NeoFOAM region solver, for conjugate heat
transfer in ``multiRun`` or on its own.

The region runs its own graph::

    time_loop: set_time_step -> increment_time -> start_step (first) -> solve_solid -> write_output

In a conjugate heat transfer case, ``multiRun`` runs it on a thread of its own and couples it to
the fluid through ``system/coupling.yaml``. A ``coupledConduction`` patch of the solid sends and
receives the near-wall temperature and conductance (:mod:`neofoam_fem.coupling.ports`). A coupling
loop wraps ``solve_solid``; ``start_step``, marked ``first``, runs once per time step.

Case files of a region ``<r>`` (``<r>`` empty for a single-region case)::

    system/controlDict.yaml        the case's time control (multiRun: also participants)
    constant/<r>/solid.yaml        mesh, materials and the ``thermal`` settings
    system/<r>/adjoint.yaml        optional: objectives, gradients (``models/adjoint.py``) or
                                   the mean temperature's (``models/thermal_adjoint.py``)
    system/<r>/refinement.yaml     optional: a finer mesh where the heat flux peaks, and a rerun;
                                   not in a coupled case (``models/refinement.py``)

Results go to ``results/<r>/solid.vtkhdf`` (T). For the thermal stress on the same mesh, use
``elasticSolid`` with a ``thermal`` block.
"""

from pathlib import Path
from typing import Any, Optional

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
from neofoam_fem.coupling.thermoelastic import TemperatureSender
from neofoam_fem.solver import run_command
from neofoam_fem.solver.thermalSolid.configs import (
    ControlDictConfig,
    FemNumericsConfig,
    SolidCaseConfig,
)
from neofoam_fem.solver.thermalSolid.create_fields import create_fields
from neofoam_fem.solver.thermalSolid.models import thermalSolidModel
from neofoam_fem.solver.thermalSolid.models.refinement import RefinementConfig, refine_and_rerun
from neofoam_fem.solver.thermalSolid.models.refinement import detect as refines
from neofoam_fem.solver.thermalSolid.solver_spec import thermalSolid

thermalSolid.config(ControlDictConfig)
thermalSolid.config(SolidCaseConfig)
thermalSolid.config(FemNumericsConfig)
thermalSolid.config(PostProcessConfig)  # in-situ tables (system/postProcess.yaml)
thermalSolid.models(thermalSolidModel)  # optional: each switched on by its own file
thermalSolid.on_instantiate = _mpi.start


@thermalSolid.initializer  # type: ignore[misc]
def initialize(self: Any) -> Context:
    """Initialize the runtime's region (the whole case when it has none) and its ports."""
    if self.coupling is not None and refines(Path("."), self.region or "region0"):
        raise ValueError("thermalSolid: refinement.yaml does not work in a coupled case")
    init = create_fields(self.region)
    ctx = init.run()
    _mpi.release_at_exit(ctx)
    self.core_models = init.core_models
    self.optional_models = init.optional_models
    region = ctx.models["solid"].region
    ports = coupled_ports(region) if self.coupling is not None else {}
    temperature = None
    if self.coupling is not None and "temperature" in self.coupling.ports:
        temperature = TemperatureSender(region)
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


@thermalSolid.execution_graph_step  # type: ignore[misc]
def execution_graph(self: Any, ctx: Context) -> tuple[StepBuilder, Operations]:
    """The time loop: start step -> solve (wrapped by a coupling loop) -> write ->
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


@thermalSolid.operation(schedule=Schedule(first=True))  # type: ignore[misc]
def start_step(self: Any, ctx: Context) -> None:
    """Make the current state the old time; ``first``: once per time step in a coupling loop."""
    ctx.models["solid"].start_step()


@thermalSolid.operation(depends_on=["start_step"])  # type: ignore[misc]
def solve_solid(self: Any, ctx: Context) -> None:
    """Solve the temperature at the end of the current step."""
    ctx.models["solid"].solve(ctx.time.delta_t, ctx.time.value)


# no dependency on solve_solid: a coupling loop that wraps solve_solid leaves it outside, so it
# writes once per time step
@thermalSolid.operation()  # type: ignore[misc]
def write_output(self: Any, ctx: Context) -> None:
    if ctx.time.write_time:
        ctx.models["solid"].write(ctx.time.value)


def run(region: Optional[str] = None) -> Context:
    """Run one region and close its output when the solver finishes."""
    mesh_region = region or "region0"

    def solve() -> Context:
        ctx = thermalSolid.instantiate(region=region, mesh_region=mesh_region).run()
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
