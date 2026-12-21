"""thermalSolid and elasticSolid as a region of NeoFOAM's multiRun (NeoFOAM 0.4, pr04/9): coupled to
NeoFOAM's heatConductionNeoN through a Robin interface (coupledConduction against
coupledMixed), and to a "fluid" of constant traction through its coupledForce port.
Needs neofoam (pixi run install-neofoam)."""

import importlib
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")
neofoam = pytest.importorskip(
    "neofoam.framework.coupling",
    reason="needs neofoam (pr04/9), OpenFOAM sourced",
    exc_type=ImportError,
)

pytestmark = pytest.mark.neofoam


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _foam(path: Path, cls: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"FoamFile {{ version 2.0; format ascii; class {cls}; object {path.name}; }}\n{body}\n"
    )


def _run_multi_region(
    case: Path, monkeypatch: pytest.MonkeyPatch, solvers: Any = None
) -> tuple[dict[str, Any], list[Any]]:
    """Each region's final Context and every time step's coupling outcome; ``solvers``
    (name -> spec) are resolved before the registry."""
    from neofoam.framework.execution_observer import ExecutionObserver, observe  # noqa: PLC0415

    from neofoam_fem.solver import run_multi_region  # noqa: PLC0415

    class Outcomes(ExecutionObserver):
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.outcomes: list[Any] = []

        def coupling_finished(self, coupling: Any, outcome: Any) -> None:
            with self.lock:
                self.outcomes.append(outcome)

    multi_run = importlib.import_module("neofoam.solver.multiRun.multiRun")
    resolve = multi_run.resolve_solver
    monkeypatch.setattr(
        multi_run, "resolve_solver", lambda name: (solvers or {}).get(name) or resolve(name)
    )
    monkeypatch.chdir(case)
    observer = Outcomes()
    with observe(observer):
        contexts = run_multi_region(["neofoam", "-case", str(case)])
    return contexts, observer.outcomes


Q, K_LEFT, K_RIGHT, T_RIGHT = 1000.0, 50.0, 20.0, 300.0
T_INTERFACE = T_RIGHT + Q * 0.5 / K_RIGHT  # 325 K
T_LEFT_END = T_INTERFACE + Q * 0.5 / K_LEFT  # 335 K

_CONTROL_DICT = (
    "application multiRun; startFrom startTime; startTime 0; stopAt endTime; endTime 8; "
    "deltaT 1; writeControl timeStep; writeInterval 8; purgeWrite 0; writeFormat ascii; "
    "writePrecision 12; writeCompression off; timeFormat general; timePrecision 6; "
    "runTimeModifiable false;"
)


@pytest.fixture
def composite_slab(tmp_path: Path) -> Path:
    """NeoFOAM's coupledBlocks tutorial with the right block replaced by thermalSolid and other
    conductivities: 335 K on the left, 300 K on the right, so the heat flux Q crosses it."""
    if shutil.which("blockMesh") is None:
        pytest.skip("needs OpenFOAM's blockMesh (OpenFOAM sourced)")
    case = tmp_path / "slab"
    _write(
        case / "system/controlDict.yaml",
        {
            "endTime": 8.0,
            "deltaT": 1.0,
            "writeControl": "timeStep",
            "writeInterval": 8,
            "participants": {"left": "heatConductionNeoN", "right": "thermalSolid"},
        },
    )
    _foam(case / "system/controlDict", "dictionary", _CONTROL_DICT)
    _write(
        case / "system/coupling.yaml",
        {
            "exchanges": [
                {
                    "name": "interface",
                    "ports": {"left": "right", "right": "xmin"},
                    "mapping": "nearest-neighbor",
                }
            ],
            "couplings": [
                {
                    "name": "cht",
                    "scheme": "serial",
                    "maxIterations": 50,
                    "exchanges": [
                        {
                            "name": "interface",
                            "acceleration": {
                                "type": "iqn-ils",
                                "initial-relaxation": 0.5,
                                "max-used-iterations": 2,
                                "time-windows-reused": 0,
                                "data": ["T"],
                            },
                        }
                    ],
                    "convergence": [{"type": "relative", "data": "T", "limit": 1e-10}],
                    "wraps": {
                        "left": {"operations": ["solve_T"]},
                        "right": {"operations": ["solve_solid"]},
                    },
                }
            ],
        },
    )
    # 10 x 2 cells on [0, 0.5] x [0, 0.1]
    _foam(
        case / "system/left/blockMeshDict",
        "dictionary",
        "scale 1;\n"
        "vertices ((0 0 0) (0.5 0 0) (0.5 0.1 0) (0 0.1 0)"
        " (0 0 0.1) (0.5 0 0.1) (0.5 0.1 0.1) (0 0.1 0.1));\n"
        "blocks (hex (0 1 2 3 4 5 6 7) (10 2 1) simpleGrading (1 1 1));\n"
        "boundary (\n"
        " left { type patch; faces ((0 4 7 3)); }\n"
        " right { type patch; faces ((1 2 6 5)); }\n"
        " walls { type wall; faces ((0 1 5 4) (3 7 6 2)); }\n"
        " frontAndBack { type empty; faces ((0 3 2 1) (4 5 6 7)); }\n"
        ");",
    )
    _foam(
        case / "system/left/fvSchemes",
        "dictionary",
        "ddtSchemes { default Euler; } gradSchemes { default Gauss linear; }\n"
        "divSchemes { default none; } laplacianSchemes { default Gauss linear corrected; }\n"
        "interpolationSchemes { default linear; } snGradSchemes { default corrected; }",
    )
    _foam(
        case / "system/left/fvSolution",
        "dictionary",
        "solvers { T { solver PCG; preconditioner DIC; tolerance 1e-14; relTol 0; } }",
    )
    _foam(
        case / "constant/left/thermalProperties",
        "dictionary",
        f"rho 1; cp 1; k {K_LEFT}; heatSource 0;",
    )
    # the temperature that drives Q, not the heat flux itself: NeoFOAM reads a fixedGradient
    # patch's "value", which OpenFOAM does not write for it
    _foam(
        case / "0/left/T",
        "volScalarField",
        "dimensions [0 0 0 1 0 0 0]; internalField uniform 300;\n"
        "boundaryField {\n"
        f" left {{ type fixedValue; value uniform {T_LEFT_END}; }}\n"
        " right { type calculated; coupled coupledMixed; value uniform 300; }\n"
        " walls { type zeroGradient; }\n"
        " frontAndBack { type empty; }\n"
        "}",
    )
    subprocess.run(
        ["blockMesh", "-region", "left"], cwd=case, check=True, capture_output=True, timeout=120
    )
    # non-matching: 7 x 3 quads against the left's 10 x 2 cells
    _write(
        case / "constant/right/solid.yaml",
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
                    "xmin": {"type": "coupledConduction"},
                    "xmax": {"type": "fixedTemperature", "T": T_RIGHT},
                },
            },
        },
    )
    return case


@pytest.mark.openfoam
def test_composite_slab_with_neofoam_heat_conduction(composite_slab: Path) -> None:
    worker = Path(__file__).with_name("_composite_slab_worker.py")
    run = subprocess.run(
        [sys.executable, str(worker)],
        cwd=composite_slab,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, f"{worker.name} failed:\n{run.stdout[-3000:]}{run.stderr[-3000:]}"
    (line,) = [line for line in run.stdout.splitlines() if line.startswith("#RESULT ")]
    result = json.loads(line[len("#RESULT ") :])

    # steady composite slab: same flux through both, linear in each half
    x = np.array(result["solid_x"])
    exact = T_RIGHT + Q * (1.0 - x) / K_RIGHT
    assert np.max(np.abs(np.array(result["solid_T"]) - exact)) < 1e-6
    # finite volumes are exact on the linear profile at the cell centres
    x_left = np.array(result["left_x"])
    np.testing.assert_allclose(
        result["left_T"], T_LEFT_END - Q * x_left / K_LEFT, rtol=0, atol=1e-6
    )
    # the heat flux crossing the interface into the solid equals Q
    assert result["solid_heat_flow"] == pytest.approx(Q * 0.1, rel=1e-6)
    assert (composite_slab / "results/right/solid.vtkhdf").is_file()
    assert result["converged"] == [True] * 8


def _uniform_load_fluid(traction: list[float]) -> Any:
    """A "fluid" region with a coupled patch ``wall``: it sends a constant traction at a row
    of face centres along y = 0.1 and keeps the displacement it receives at its points."""
    from neofoam.algorithms.solution_loop.config import TimeControlConfig  # noqa: PLC0415
    from neofoam.algorithms.solution_loop.solution_loop import (  # noqa: PLC0415
        SolutionLoopPredicate,
        solutionLoop,
    )
    from neofoam.framework.context import Context  # noqa: PLC0415
    from neofoam.framework.coupling import Participant, Patch, coupled, coupling  # noqa: PLC0415
    from neofoam.framework.initialization import (  # noqa: PLC0415
        InitializerBuilder,
        LoadResult,
        StagedInitRunner,
        StagedInitSpec,
    )
    from neofoam.framework.initialization import model as init_model  # noqa: PLC0415
    from neofoam.framework.model import ModelRuntime  # noqa: PLC0415
    from neofoam.framework.operations import (  # noqa: PLC0415
        IterativeOp,
        Operation,
        Operations,
        StepBuilder,
    )
    from neofoam.framework.solver import Solver  # noqa: PLC0415
    from neofoam.framework.types import OperationMetadata  # noqa: PLC0415
    from neofoam.io import YAML, IOStrategy  # noqa: PLC0415
    from neofoam.solver.regions import WallDisplacement, WallTraction  # noqa: PLC0415

    @IOStrategy(YAML("system/controlDict.yaml"))
    class ControlDict(TimeControlConfig):
        pass

    def row(n: int) -> np.ndarray:
        x = (np.arange(n) + 0.5) / n if n == 50 else np.arange(n) / (n - 1)
        return np.stack([x, np.full(n, 0.1), np.zeros(n)], axis=1)

    class Geometry:
        faces, points = row(50), row(51)

        def face_centres(self, patch: str) -> Any:
            return self.faces

        def face_areas(self, patch: str) -> Any:
            return np.full(50, 1 / 50)

        def patch_points(self, patch: str) -> Any:
            return self.points

        def cell_centres(self) -> Any:
            return None

        def cell_volumes(self) -> Any:
            return None

    @coupled
    class Wall:
        received = np.zeros((51, 3))

        @coupled.sends
        def send(self) -> WallTraction:
            return WallTraction(traction=np.tile(traction, (50, 1)))

        @coupled.receives
        def receive(self, data: WallDisplacement) -> None:
            self.received = np.array(data.D)

    fluid = Solver("uniformLoadFluid")

    @fluid.initializer
    def _initialize(self: Any) -> Context:
        spec = StagedInitSpec.build("uniformLoadFluid")

        @spec.load
        def load() -> LoadResult:
            config = ControlDict.load(case_dir=Path("."))
            loop = ModelRuntime(spec=solutionLoop, name="solutionLoop_main", config=config)
            return LoadResult(core_models=[loop], optional_models=[])

        @spec.build
        def build(core_models: list[Any], optional_models: list[Any]) -> list[Any]:
            (loop,) = core_models
            builder = InitializerBuilder()
            builder.add_core_models([("solution_loop_model", loop)])
            builder.add(
                init_model("solutionLoop", lambda _ctx: loop, depends_on=["models.solution_loop"])
            )
            return builder.build()

        init = StagedInitRunner(spec.finalize(), region=self.region)
        ctx = init.run()
        self.core_models = init.core_models
        ctx.models["coupling"] = Participant(self.coupling, Geometry())
        ctx.models["flow"] = Wall()
        coupling(ctx).add(Patch("wall"), ctx.models["flow"])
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

    return fluid


def test_one_way_fsi_cantilever_under_a_coupled_traction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    E, L, h, p = 68.9e9, 1.0, 0.1, 1e4
    fluid = _uniform_load_fluid([0.0, -p, 0.0])
    case = tmp_path / "beam"
    _write(
        case / "system/controlDict.yaml",
        {
            "endTime": 1.0,
            "deltaT": 1.0,
            "writeControl": "timeStep",
            "writeInterval": 1,
            "participants": {"fluid": fluid.name, "solid": "elasticSolid"},
        },
    )
    _write(
        case / "system/coupling.yaml",
        {
            "exchanges": [
                {
                    "name": "interface",
                    "ports": {"fluid": "wall", "solid": "ymax"},
                    "mapping": "nearest-neighbor",
                }
            ],
            "couplings": [
                {
                    "name": "fsi",
                    "scheme": "serial",
                    "maxIterations": 5,
                    "exchanges": [
                        {
                            "name": "interface",
                            "acceleration": {"type": "constant", "relaxation": 1.0},
                        }
                    ],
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
        case / "constant/solid/solid.yaml",
        {
            "mesh": {"type": "rectangle", "lengths": [L, h], "cells": [40, 4]},
            "material": {"E": E, "nu": 0.0},
            "mechanical": {
                "plane": "stress",
                "degree": 2,
                "patches": {"xmin": {"type": "fixed"}, "ymax": {"type": "coupledForce"}},
            },
        },
    )

    contexts, outcomes = _run_multi_region(case, monkeypatch, {fluid.name: fluid})

    solid = contexts["solid"].models["solid"].region
    flow = contexts["fluid"].models["flow"]
    # Euler-Bernoulli, uniform load w = p (unit depth): w L^4 / (8 E I)
    exact = p * L**4 / (8 * E * h**3 / 12)
    side = solid.mechanical_interface("ymax")
    tip = np.isclose(side.coordinates()[:, 0], L)
    assert -side.displacement()[tip, 1].mean() == pytest.approx(exact, rel=1e-2)
    # the fluid got the solid's displacement back at its own points
    assert -flow.received[-1, 1] == pytest.approx(exact, rel=1e-2)
    assert np.allclose(side.traction(), [0.0, -p])
    assert outcomes and all(outcome.converged for outcome in outcomes)


def test_coupled_ports_are_declared_and_the_solver_resolves(tmp_path: Path) -> None:
    from neofoam.framework.solver.registry import resolve_solver  # noqa: PLC0415
    from neofoam.solver.regions import (  # noqa: PLC0415
        NearWallTemperature,
        WallDisplacement,
        WallTraction,
    )

    from neofoam_fem.io import SolidCase  # noqa: PLC0415
    from neofoam_fem.region import (  # noqa: PLC0415
        ConductionPort,
        ForcePort,
        coupled_ports,
    )
    from neofoam_fem.solid import SolidRegion  # noqa: PLC0415

    case = SolidCase.model_validate(
        {
            "mesh": {"type": "rectangle", "lengths": [1.0, 0.1], "cells": [4, 2]},
            "material": {"k": 10.0, "E": 1e9, "nu": 0.3},
            "thermal": {"patches": {"xmax": {"type": "coupledConduction"}}},
            "mechanical": {
                "patches": {"xmin": {"type": "fixed"}, "ymax": {"type": "coupledForce"}}
            },
        }
    )
    ports = coupled_ports(SolidRegion(case, case_dir=tmp_path))

    assert {patch: type(port) for patch, port in ports.items()} == {
        "xmax": ConductionPort,
        "ymax": ForcePort,
    }
    assert ConductionPort.__coupled__.sends == (("send", NearWallTemperature),)
    assert ConductionPort.__coupled__.receives == (("receive", NearWallTemperature),)
    assert ForcePort.__coupled__.sends == (("send", WallDisplacement),)
    assert ForcePort.__coupled__.receives == (("receive", WallTraction),)
    assert resolve_solver("elasticSolid").name == "elasticSolid"
    assert resolve_solver("thermalSolid").name == "thermalSolid"
    assert resolve_solver("heatConductionNeoN").name == "heatConductionNeoN"
