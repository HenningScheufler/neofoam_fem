"""fenicsxSolid as a region of NeoFOAM's multiRun (``coupling/9-heated-plate``): two fenicsxSolid
regions coupled Dirichlet-Neumann (``coupledTemperature`` / ``coupledHeatFlux``), and a
``coupledForce`` patch under a test "fluid" region that sends a traction. Needs neofoam
(pixi run install-neofoam)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")

pytestmark = pytest.mark.neofoam


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _run_multi_region(case: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from neofoam_mechanics.solver import run_multi_region

    monkeypatch.chdir(case)
    return run_multi_region(["neofoam", "-case", str(case)])


def _outcomes() -> Any:
    """An execution observer that records each coupling loop's iterations per time step, by
    its leader's label (``.iterations``)."""
    from neofoam.framework.execution_observer import ExecutionObserver

    class Outcomes(ExecutionObserver):
        def __init__(self) -> None:
            self.iterations: dict[str, list[int]] = {}

        def coupling_finished(self, coupling: Any, outcome: Any) -> None:
            self.iterations.setdefault(coupling.label, []).append(outcome.iterations)

    return Outcomes()


Q, K_LEFT, K_RIGHT, T_RIGHT = 1000.0, 50.0, 20.0, 300.0


@pytest.fixture
def composite_slab(tmp_path: Path) -> Path:
    """A composite slab of two fenicsxSolid regions with different conductivities: heat flux
    in on the left, 300 K on the right, coupled Dirichlet (left) - Neumann (right)."""
    case = tmp_path / "slab"
    _write(
        case / "system/controlDict.yaml",
        {
            "endTime": 8.0,
            "deltaT": 1.0,
            "writeControl": "timeStep",
            "writeInterval": 8,
            "participants": {"left": "fenicsxSolid", "right": "fenicsxSolid"},
        },
    )
    _write(
        case / "system/coupling.yaml",
        {
            "exchanges": [{"name": "wall", "ports": {"left": "xmax", "right": "xmin"}}],
            "couplings": [
                {
                    "name": "thermal",
                    "scheme": "serial",
                    "maxIterations": 50,
                    # plain iterations amplify a dof-to-dof ripple of the non-matching
                    # interface (gain ~1.7); Aitken damps it
                    "exchanges": [
                        {"name": "wall", "acceleration": {"type": "aitken", "relaxation": 0.5}}
                    ],
                    "convergence": [
                        {"type": "relative", "data": "T", "limit": 1e-10},
                        {"type": "relative", "data": "q", "limit": 1e-10},
                    ],
                    "wraps": {
                        "left": {"operations": ["solve_solid"]},
                        "right": {"operations": ["solve_solid"]},
                    },
                }
            ],
        },
    )
    _write(
        case / "left/constant/solid.yaml",
        {
            "mesh": {
                "type": "rectangle",
                "lengths": [0.5, 0.1],
                "cells": [10, 2],
                "quadrilateral": False,
            },
            "material": {"k": K_LEFT, "rho": 1.0, "cp": 1.0},
            "thermal": {
                "transient": True,
                "T_init": 300.0,
                "patches": {
                    "xmin": {"type": "heatFlux", "q": Q},
                    "xmax": {"type": "coupledTemperature"},
                },
            },
        },
    )
    # non-matching: 7 x 3 quads against the left's 10 x 2 triangles
    _write(
        case / "right/constant/solid.yaml",
        {
            "mesh": {
                "type": "rectangle",
                "lengths": [0.5, 0.1],
                "cells": [7, 3],
                "origin": [0.5, 0.0],
            },
            "material": {"k": K_RIGHT, "rho": 1.0, "cp": 1.0},
            "thermal": {
                "transient": True,
                "T_init": 300.0,
                "patches": {
                    "xmin": {"type": "coupledHeatFlux"},
                    "xmax": {"type": "fixedTemperature", "T": T_RIGHT},
                },
            },
        },
    )
    return case


def test_composite_slab_of_two_solids_dirichlet_neumann(
    composite_slab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neofoam.framework.execution_observer import observe

    outcomes = _outcomes()
    with observe(outcomes):
        regions = _run_multi_region(composite_slab, monkeypatch)

    left = regions["left"].models["solid"].region
    right = regions["right"].models["solid"].region
    # steady composite slab: the same flux through both, linear in each half
    T_interface = T_RIGHT + Q * 0.5 / K_RIGHT  # 325 K
    T_left_end = T_interface + Q * 0.5 / K_LEFT  # 335 K
    x = right.thermal.V.tabulate_dof_coordinates()[:, 0]
    exact = T_RIGHT + Q * (1.0 - x) / K_RIGHT
    assert np.max(np.abs(right.thermal.T.x.array - exact)) < 1e-6
    assert float(left.thermal.T.x.array.max()) == pytest.approx(T_left_end, abs=1e-6)
    # the heat crossing the interface: Q out of the left (Dirichlet: its consistent flux),
    # Q into the right (Neumann: the flux it received)
    assert -left.thermal_interface("xmax").heat_flux_in() == pytest.approx(Q, rel=1e-8)
    assert right.thermal.heat_flow("xmin") == pytest.approx(Q * 0.1, rel=1e-6)
    assert (composite_slab / "right/results/solid.vtkhdf").is_file()
    assert (composite_slab / "left/results/solid.vtkhdf").is_file()
    (iterations,) = outcomes.iterations.values()
    assert len(iterations) == 8 and max(iterations) < 50


def uniform_load_fluid(traction: list[float]) -> Any:
    """A "fluid" region with a time loop and one port ``wall``: it sends a constant traction at
    a row of 50 face centres along y = 0.1 and keeps the displacement it receives at its points
    (the same 50)."""
    from neofoam.algorithms.solution_loop.solution_loop import SolutionLoopPredicate
    from neofoam.framework.context import Context
    from neofoam.framework.coupling import (
        Array,
        FaceData,
        Participant,
        Patch,
        PointData,
        coupled,
        coupling,
    )
    from neofoam.framework.operations import IterativeOp, Operation, Operations, StepBuilder
    from neofoam.framework.solver import Solver
    from neofoam.framework.types import OperationMetadata

    faces = np.stack([(np.arange(50) + 0.5) / 50, np.full(50, 0.1), np.zeros(50)], axis=1)

    class Traction(FaceData):
        traction: Array

    class Displacement(PointData):
        D: Array

    @coupled
    class Wall:
        received = np.zeros((50, 3))

        @coupled.sends
        def send(self) -> Traction:
            return Traction(traction=np.tile(traction, (len(faces), 1)))

        @coupled.receives
        def receive(self, data: Displacement) -> None:
            Wall.received = np.array(data.D)

    class Geometry:
        def face_centres(self, patch: str) -> Any:
            return faces

        def face_areas(self, patch: str) -> Any:
            return np.full(len(faces), 1 / 50)

        def patch_points(self, patch: str) -> Any:
            return faces

        def cell_centres(self) -> Any:
            return None

        def cell_volumes(self) -> Any:
            return None

    fluid = Solver("uniformLoadFluid")

    @fluid.initializer
    def _initialize(self: Any) -> Context:
        ctx = _time_loop_context()
        ctx.models["coupling"] = Participant(self.coupling, Geometry())
        ctx.models["wall"] = Wall()
        coupling(ctx).add(Patch("wall"), ctx.models["wall"])
        return ctx

    @fluid.execution_graph_step
    def _execution_graph(self: Any, ctx: Context) -> tuple[StepBuilder, Operations]:
        loop_ops = Operations(ctx.models["solutionLoop"].operations)
        builder = StepBuilder()
        time_loop = Operation(
            func=IterativeOp(SolutionLoopPredicate()),
            metadata=OperationMetadata(op_name="time_loop"),
        )
        with builder.loop(time_loop) as time_builder:
            time_builder.step(loop_ops["set_time_step"])
            time_builder.step(loop_ops["increment_time"])
            time_builder.step(self.operations["solve"])
        return builder, Operations()

    @fluid.operation()
    def solve(self: Any, ctx: Context) -> None:
        pass

    return fluid, Wall


def _time_loop_context() -> Any:
    """A context with the solution loop (and time) of the case's controlDict, as the solid's."""
    from neofoam.algorithms.solution_loop.solution_loop import solutionLoop
    from neofoam.framework.initialization import (
        InitializerBuilder,
        LoadResult,
        StagedInitRunner,
        StagedInitSpec,
    )
    from neofoam.framework.initialization import model as init_model
    from neofoam.framework.model import ModelRuntime

    from neofoam_mechanics.region import control_dict

    spec = StagedInitSpec.build("uniformLoadFluid")

    @spec.load
    def _load() -> Any:
        config = control_dict(Path("."))
        loop = ModelRuntime(spec=solutionLoop, name="solutionLoop_main", config=config)
        return LoadResult(core_models=[loop], optional_models=[])

    @spec.build
    def _build(core_models: list[Any], optional_models: list[Any]) -> Any:
        (loop,) = core_models
        builder = InitializerBuilder()
        builder.add_core_models([("solution_loop_model", loop)])
        builder.add(
            init_model("solutionLoop", lambda _ctx: loop, depends_on=["models.solution_loop"])
        )
        return builder.build()

    return StagedInitRunner(spec.finalize()).run()


E_BEAM, L_BEAM, H_BEAM, P_BEAM = 68.9e9, 1.0, 0.1, 1e4


def cantilever_case(case: Path, fluid_name: str, solid_processes: int = 1) -> None:
    """A cantilever (``solid``, clamped at x = 0) under the uniform load of ``fluid_name`` on
    its top side; under ``mpirun`` the solid runs on ``solid_processes`` processes."""
    solid: Any = "fenicsxSolid"
    fluid: Any = fluid_name
    if solid_processes > 1:
        solid = {"solver": solid, "processes": solid_processes}
        fluid = {"solver": fluid, "processes": 1}
    _write(
        case / "system/controlDict.yaml",
        {
            "endTime": 1.0,
            "deltaT": 1.0,
            "writeControl": "timeStep",
            "writeInterval": 1,
            "participants": {"fluid": fluid, "solid": solid},
        },
    )
    _write(
        case / "system/coupling.yaml",
        {
            "exchanges": [{"name": "fsi", "ports": {"fluid": "wall", "solid": "ymax"}}],
            "couplings": [
                {
                    "name": "fsi",
                    "scheme": "serial",
                    "maxIterations": 5,
                    "exchanges": ["fsi"],
                    "convergence": [{"type": "relative", "data": "D", "limit": 1e-8}],
                    "wraps": {
                        "fluid": {"operations": ["solve"]},
                        "solid": {"operations": ["solve_solid"]},
                    },
                }
            ],
        },
    )
    _write(
        case / "solid/constant/solid.yaml",
        {
            "mesh": {"type": "rectangle", "lengths": [L_BEAM, H_BEAM], "cells": [40, 4]},
            "material": {"E": E_BEAM, "nu": 0.0},
            "mechanical": {
                "plane": "stress",
                "degree": 2,
                "patches": {"xmin": {"type": "fixed"}, "ymax": {"type": "coupledForce"}},
            },
        },
    )


def use_fluid(monkeypatch: Any, fluid: Any) -> None:
    """Resolve the test fluid's solver name to ``fluid``, other names as the plugin does."""
    from neofoam_mechanics import plugin

    from_entry_points = plugin._from_entry_points
    monkeypatch.setattr(
        plugin,
        "_from_entry_points",
        lambda name: fluid if name == fluid.name else from_entry_points(name),
    )


def test_cantilever_under_a_coupled_traction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    E, L, h, p = E_BEAM, L_BEAM, H_BEAM, P_BEAM
    fluid, wall = uniform_load_fluid([0.0, -p, 0.0])
    use_fluid(monkeypatch, fluid)
    case = tmp_path / "beam"
    cantilever_case(case, fluid.name)

    regions = _run_multi_region(case, monkeypatch)

    solid = regions["solid"].models["solid"].region
    # Euler-Bernoulli, uniform load w = p (unit depth): w L^4 / (8 E I)
    exact = p * L**4 / (8 * E * h**3 / 12)
    side = solid.mechanical_interface("ymax")
    tip = np.isclose(side.coordinates()[:, 0], L)
    assert -side.displacement()[tip, 1].mean() == pytest.approx(exact, rel=1e-2)
    # the fluid got the solid's displacement back at its own points, padded to 3D
    assert wall.received.shape == (50, 3)
    assert -wall.received[-1, 1] == pytest.approx(exact, rel=2e-2)
    assert np.allclose(side.traction(), [0.0, -p])


def test_a_patch_coupled_twice_is_refused(tmp_path: Path) -> None:
    from neofoam_mechanics.io import SolidCase
    from neofoam_mechanics.region import coupled_ports
    from neofoam_mechanics.solid import SolidRegion

    case = SolidCase.model_validate(
        {
            "mesh": {"type": "rectangle", "cells": [2, 2]},
            "thermal": {"patches": {"ymax": {"type": "coupledHeatFlux"}}},
            "mechanical": {"patches": {"ymax": {"type": "coupledForce"}}},
        }
    )
    with pytest.raises(ValueError, match="thermally .* and mechanically"):
        coupled_ports(SolidRegion(case))


def test_region_solver_resolves() -> None:
    from neofoam_mechanics.plugin import resolve_solver
    from neofoam_mechanics.region import fenicsxSolid

    assert resolve_solver("fenicsxSolid") is fenicsxSolid
    assert resolve_solver("heatConductionNeoN").name == "heatConductionNeoN"


def _by_point(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.asarray(values)[np.lexsort(np.asarray(x).T[::-1])]


def test_cantilever_with_the_solid_on_two_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cantilever under ``mpirun -np 3`` (``mpi_cantilever_worker.py``): the solid's mesh is
    partitioned over its two processes, each sends the top side's dofs it owns (none twice);
    the result is the serial one."""
    import shutil
    import subprocess
    import sys

    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("no mpirun")
    fluid, wall = uniform_load_fluid([0.0, -P_BEAM, 0.0])
    use_fluid(monkeypatch, fluid)
    cantilever_case(tmp_path / "serial", fluid.name)
    side = _run_multi_region(tmp_path / "serial", monkeypatch)["solid"].models["solid"]
    serial = side.region.mechanical_interface("ymax")
    serial_fluid = np.array(wall.received)

    out = tmp_path / "parallel.npz"
    worker = Path(__file__).with_name("mpi_cantilever_worker.py")
    run = subprocess.run(
        [mpirun, "-np", "3", sys.executable, str(worker), str(tmp_path / "parallel"), str(out)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    parallel = np.load(out)
    # both processes hold cells and owned dofs of the top side; no dof is sent twice
    assert len(parallel["solid_counts"]) == 2 and min(parallel["solid_counts"]) > 0
    assert parallel["solid_cells"].sum() == 160
    x = parallel["solid_x"]
    assert len(np.unique(x.round(12), axis=0)) == len(x) == len(serial.coordinates())
    assert np.allclose(_by_point(x, x), _by_point(serial.coordinates(), serial.coordinates()))
    assert np.allclose(
        _by_point(x, parallel["solid_D"]),
        _by_point(serial.coordinates(), serial.displacement()),
        rtol=1e-8,
        atol=1e-14,
    )
    assert np.allclose(parallel["fluid_D"], serial_fluid, rtol=1e-8, atol=1e-14)
