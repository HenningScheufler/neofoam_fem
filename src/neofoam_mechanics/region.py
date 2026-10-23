# NB: no ``from __future__ import annotations`` — NeoFOAM's operations take ``ctx: Context``
# and its dependency resolver matches ``param.annotation is Context``.

"""``fenicsxSolid`` — the dolfinx solid as a NeoFOAM region solver (multiphysics stack).

It follows the region-solver contract of NeoFOAM's ``feat/fsi`` branch (the built-in
``heatConduction`` and ``linearElasticity`` are the templates): an initializer, a
``time_step`` body ``start_step -> solve (repeat_in_coupling) -> write_output``, a finalizer,
and contributions to the coupling hooks of :mod:`neofoam.framework.coupling`:

==============================================  ==============================================
hook                                            fenicsxSolid
==============================================  ==============================================
``interface.condition(patch)``                  ``("T", "coupledConduction")`` or
                                                ``("D", "coupledForce")`` from ``solid.yaml``
``interface.coordinates(patch)``                patch dofs ``(n, gdim)``
``coupledConduction.sink_temperature``          ``T + q_out / h`` at the dofs
``coupledConduction.heat_transfer_coefficient`` ``k / delta`` at the dofs
``coupledConduction.receive(T_sink, h)``        Robin data of the partner at the dofs
``coupledForce.displacement``                   ``u`` at the dofs ``(n, gdim)``
``coupledForce.receive_traction(t)``            traction (force/area on the solid) at the dofs
==============================================  ==============================================

Case files of a region ``<r>`` (``<r>`` empty for a single-region case)::

    system/controlDict.yaml        shared time control (multiRun: also regionSolvers)
    constant/<r>/solid.yaml        a :class:`neofoam_mechanics.io.SolidCase`

Results go to ``results/<r>/solid.vtkhdf`` (T, D, von Mises), so multiRun joins them into
``results/<case>.vtkhdf`` with the other regions.

NeoFOAM's ``regionSolvers`` registry only scans ``neofoam.solver.<name>``; the
``neofoam.region_solvers`` entry point group of this package is resolved by
:mod:`neofoam_mechanics.plugin` (see there).
"""

from pathlib import Path
from typing import Annotated, Any, Optional

import numpy as np
import yaml
from neofoam.algorithms.solution_loop.solution_loop import SolutionLoopPredicate, solutionLoop
from neofoam.framework.context import Context
from neofoam.framework.coupling import (
    CoupledCondition,
    coupled_conduction,
    coupled_force,
    interface,
)
from neofoam.framework.graph import DAGResolver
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
from neofoam.solver.heatConduction.configs import ControlDictConfig

from neofoam_mechanics.io import CoupledConduction, CoupledForce, SolidCase

__all__ = ["fenicsxSolid", "load_case", "run"]

CASE_FILE = "solid.yaml"


def case_file(case_dir: Path, region: Optional[str]) -> Path:
    return case_dir / "constant" / (region or "") / CASE_FILE


def load_case(case_dir: Path = Path("."), region: Optional[str] = None) -> SolidCase:
    """The region's :class:`SolidCase` from ``constant/<region>/solid.yaml``."""
    path = case_file(case_dir, region)
    if not path.is_file():
        raise FileNotFoundError(f"fenicsxSolid needs {path}")
    return SolidCase.model_validate(yaml.safe_load(path.read_text()))


def coupled_condition_of(case: SolidCase, patch: str) -> CoupledCondition:
    """The coupled condition the solid sets on ``patch`` (the stack allows one per interface)."""
    thermal = case.thermal.patches.get(patch) if case.thermal else None
    mechanical = case.mechanical.patches.get(patch) if case.mechanical else None
    conduction = isinstance(thermal, CoupledConduction)
    force = isinstance(mechanical, CoupledForce)
    if conduction and force:
        raise ValueError(
            f"patch {patch!r} is both coupledConduction and coupledForce; NeoFOAM's coupling "
            "loop exchanges one coupled condition per interface"
        )
    if conduction:
        return CoupledCondition("T", "coupledConduction")
    if force:
        return CoupledCondition("D", "coupledForce")
    if thermal is not None:
        return CoupledCondition("T", thermal.type)
    if mechanical is not None:
        return CoupledCondition("D", mechanical.type)
    raise ValueError(f"the coupling couples patch {patch!r}, which solid.yaml does not list")


class SolidModel:
    """``models.solid``: the :class:`~neofoam_mechanics.solid.SolidRegion` and its output."""

    def __init__(self, case: SolidCase, case_dir: Path, region: Optional[str]) -> None:
        from neofoam_mechanics.solid import SolidRegion  # dolfinx only here

        self.region = SolidRegion(case, case_dir=case_dir)
        self._results = case_dir / "results" / (region or "") / "solid.vtkhdf"
        self._writer: Optional[_VtkHdfOutput] = None

    def start_step(self) -> None:
        self.region.start_step()

    def solve(self, dt: float) -> None:
        self.region.solve(dt)

    def write(self, time: float) -> None:
        if self._writer is None:
            self._writer = _VtkHdfOutput(self.region, self._results)
        self._writer.write(time)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


class _VtkHdfOutput:
    """``T``, ``D`` (components and magnitude) on P1 and the von Mises stress per cell, with
    NeoFOAM's VTKHDF writer (one mesh, appended steps)."""

    # dolfinx tensor-product vertex order -> VTK order
    _PERMUTATION = {4: [0, 1, 3, 2], 8: [0, 1, 3, 2, 4, 5, 7, 6]}

    def __init__(self, region: Any, path: Path) -> None:
        from dolfinx import fem
        from neofoam.io.vtkhdf import VtkCells, VtkHdfWriter

        msh = region.mesh.mesh
        self.region = region
        self._V = fem.functionspace(msh, ("Lagrange", 1))
        cells = self._V.dofmap.list
        n = cells.shape[1]
        # VTK cell types: triangle 5, quad 9, tetra 10, hexahedron 12
        types = {(2, 3): 5, (2, 4): 9, (3, 4): 10, (3, 8): 12}
        cell_type = types[(msh.topology.dim, n)]
        if not (msh.topology.dim == 3 and n == 4) and n in self._PERMUTATION:
            cells = cells[:, self._PERMUTATION[n]]
        points = np.zeros((len(self._V.tabulate_dof_coordinates()), 3))
        points[:, : msh.geometry.dim] = self._V.tabulate_dof_coordinates()[:, : msh.geometry.dim]
        self._file = VtkHdfWriter(path, points, VtkCells.uniform(cells, cell_type))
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
            cell_data["von_mises"] = self._dg0.x.array.copy()
        self._file.write(time, point_data=point_data, cell_data=cell_data)

    def close(self) -> None:
        self._file.close()


def create_init(case_dir: Optional[Path] = None, region: Optional[str] = None) -> StagedInitRunner:
    """The staged initialization of one fenicsxSolid region (like heatConduction's)."""
    spec_builder = StagedInitSpec.build("fenicsxSolid")
    resolved_case_dir = case_dir or Path(".")

    @spec_builder.load
    def load_config() -> LoadResult:
        loop = ModelRuntime(
            spec=solutionLoop,
            name="solutionLoop_main",
            config=ControlDictConfig.load(case_dir=resolved_case_dir),
        )
        return LoadResult(
            core_models=[loop, load_case(resolved_case_dir, region)], optional_models=[]
        )

    @spec_builder.build
    def build_lazy(core_models: list[Any], optional_models: list[Any]) -> list[InitStep]:
        loop, case = core_models

        def create_solid(_ctx: dict[str, Any]) -> Any:
            return SolidModel(case, resolved_case_dir, region)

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


fenicsxSolid = Solver("fenicsxSolid")
fenicsxSolid.config(ControlDictConfig)


@fenicsxSolid.initializer
def initialize(self: Any) -> Context:
    """Initialize the runtime's region (the whole case when it has none)."""
    init = create_init(region=self.region)
    ctx = init.run()
    self.core_models = init.core_models
    return ctx


@fenicsxSolid.execution_graph_step
def execution_graph(self: Any, ctx: Context) -> tuple[StepBuilder, Operations]:
    """Standalone run: the framework time loop around the time step body."""
    loop_ops = Operations(ctx.models["solutionLoop"].operations)
    builder = StepBuilder()
    time_loop_op = Operation(
        func=IterativeOp(SolutionLoopPredicate()),
        metadata=OperationMetadata(op_name="time_loop"),
    )
    with builder.loop(time_loop_op) as time_builder:
        time_builder.step(loop_ops["set_time_step"])
        time_builder.step(loop_ops["increment_time"])
        self.time_step(ctx, time_builder)
    return builder, Operations()


@fenicsxSolid.time_step
def time_step(self: Any, ctx: Context, builder: StepBuilder) -> None:
    """Start step -> solve (T, then D; repeated by a coupling loop) -> write."""
    ops = self.operations
    builder.step(ops["start_step"])
    builder.step(ops["solve_solid"])
    builder.step(ops["write_output"])


@fenicsxSolid.finalizer
def finalize(self: Any, ctx: Context) -> None:
    ctx.models["solid"].close()


@fenicsxSolid.operation()
def start_step(self: Any, ctx: Context) -> None:
    """Make the current state the old time of this step."""
    ctx.models["solid"].start_step()


@fenicsxSolid.operation(depends_on=["start_step"], repeat_in_coupling=True)
def solve_solid(self: Any, ctx: Context) -> None:
    """Solve the temperature, then the displacement, at the end of the current step."""
    ctx.models["solid"].solve(ctx.time.delta_t)


@fenicsxSolid.operation(depends_on=["solve_solid"])
def write_output(self: Any, ctx: Context) -> None:
    if ctx.time.write_time:
        ctx.models["solid"].write(ctx.time.value)


# --------------------------------------------------------------------------------------------
# coupling hooks


@fenicsxSolid.contributes(interface.condition)
def condition(self: Any, patch: str) -> CoupledCondition:
    """The coupled condition on ``patch`` in ``constant/<region>/solid.yaml``."""
    return coupled_condition_of(load_case(Path("."), self.region), patch)


def _side(solid: SolidModel, patch: str) -> Any:
    case = solid.region.case
    kind = coupled_condition_of(case, patch).type
    if kind == "coupledConduction":
        return solid.region.thermal_interface(patch)
    if kind == "coupledForce":
        return solid.region.mechanical_interface(patch)
    raise ValueError(f"patch {patch!r} is {kind}, not a coupled condition")


@fenicsxSolid.contributes(interface.coordinates)
def patch_coordinates(patch: str, solid: Annotated[Any, "models"]) -> np.ndarray:
    """The patch dofs, the vertices a partner maps to."""
    return _side(solid, patch).coordinates()  # type: ignore[no-any-return]


@fenicsxSolid.contributes(coupled_conduction.sink_temperature)
def send_sink_temperature(patch: str, solid: Annotated[Any, "models"]) -> np.ndarray:
    return solid.region.thermal_interface(patch).sink_temperature()  # type: ignore[no-any-return]


@fenicsxSolid.contributes(coupled_conduction.heat_transfer_coefficient)
def send_heat_transfer_coefficient(patch: str, solid: Annotated[Any, "models"]) -> np.ndarray:
    return solid.region.thermal_interface(patch).heat_transfer_coefficient()  # type: ignore[no-any-return]


@fenicsxSolid.contributes(coupled_conduction.receive)
def receive(
    patch: str,
    sink_temperature: np.ndarray,
    heat_transfer_coefficient: np.ndarray,
    solid: Annotated[Any, "models"],
) -> None:
    solid.region.thermal_interface(patch).receive(sink_temperature, heat_transfer_coefficient)


@fenicsxSolid.contributes(coupled_force.displacement)
def send_displacement(patch: str, solid: Annotated[Any, "models"]) -> np.ndarray:
    return solid.region.mechanical_interface(patch).displacement()  # type: ignore[no-any-return]


@fenicsxSolid.contributes(coupled_force.receive_traction)
def receive_traction(patch: str, traction: np.ndarray, solid: Annotated[Any, "models"]) -> None:
    solid.region.mechanical_interface(patch).receive_traction(traction)


def run(region: Optional[str] = None) -> Context:
    """Run a fenicsxSolid case (or one region of it) in the working directory with the
    framework time loop of ``system/controlDict.yaml``."""
    solver = fenicsxSolid.instantiate(region=region)
    ctx = solver.initialize()
    builder, model_ops = solver.execution_graph(ctx=ctx)
    DAGResolver().resolve(builder, model_ops).operations.run(ctx)
    solver.finalize(ctx)
    return ctx
