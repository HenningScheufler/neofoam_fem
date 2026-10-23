"""fenicsxSolid as a region of NeoFOAM's multiRun (multiphysics stack, feat/fsi): coupled to
NeoFOAM's own FEniCSx heatConduction through the coupledConduction hooks, and to a
spring "fluid" through the coupledForce hooks. Needs neofoam (pixi run install-neofoam)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")
neofoam = pytest.importorskip(
    "neofoam.framework.coupling",
    reason="needs neofoam (feat/fsi), OpenFOAM sourced",
    exc_type=ImportError,
)

pytestmark = pytest.mark.neofoam


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _run_multi_region(case: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from neofoam_mechanics.solver import run_multi_region

    monkeypatch.chdir(case)
    return run_multi_region(["neofoam", "-case", str(case)])


Q, K_LEFT, K_RIGHT, T_RIGHT = 1000.0, 50.0, 20.0, 300.0


@pytest.fixture
def composite_slab(tmp_path: Path) -> Path:
    """NeoFOAM's coupledSlab tutorial with the right half replaced by fenicsxSolid and a
    different conductivity: heat flux in on the left, 300 K on the right."""
    case = tmp_path / "slab"
    _write(
        case / "system/controlDict.yaml",
        {
            "endTime": 8.0,
            "deltaT": 1.0,
            "writeControl": "timeStep",
            "writeInterval": 8,
            "regionSolvers": {"left": "heatConduction", "right": "fenicsxSolid"},
        },
    )
    _write(
        case / "system/regionCoupling.yaml",
        {
            "interface": {"left": {"patch": "right"}, "right": {"patch": "xmin"}},
            "scheme": "serial",
            "mapping": {"type": "nearest-neighbor"},
            "acceleration": {
                "type": "IQN-ILS",
                "initialRelaxation": 0.5,
                "maxUsedIterations": 2,
                "timeWindowsReused": 0,
            },
            "convergence": [{"type": "relative", "data": "T", "limit": 1e-10}],
            "maxIterations": 50,
        },
    )
    _write(
        case / "constant/left/mesh.yaml",
        {"lower": [0.0, 0.0], "upper": [0.5, 0.1], "cells": [10, 2], "degree": 1},
    )
    _write(case / "constant/left/thermalProperties.yaml", {"rho": 1.0, "cp": 1.0, "k": K_LEFT})
    _write(
        case / "0/left/T.yaml",
        {
            "internalField": 300.0,
            "boundaryField": {
                "left": {"type": "heatFlux", "q": Q},
                "right": {"type": "coupledConduction"},
            },
        },
    )
    # non-matching: 7 x 3 quads against the left's 10 x 2 triangles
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


def test_composite_slab_with_neofoam_heat_conduction(
    composite_slab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _run_multi_region(composite_slab, monkeypatch)

    left = ctx.models["regions"]["left"][1]
    right = ctx.models["regions"]["right"][1]
    # steady composite slab: same flux through both, linear in each half
    T_interface = T_RIGHT + Q * 0.5 / K_RIGHT  # 325 K
    T_left_end = T_interface + Q * 0.5 / K_LEFT  # 335 K
    solid = right.models["solid"].region
    x = solid.thermal.V.tabulate_dof_coordinates()[:, 0]
    exact = T_RIGHT + Q * (1.0 - x) / K_RIGHT
    assert np.max(np.abs(solid.thermal.T.x.array - exact)) < 1e-6
    T_left = left.models["conduction"].T
    assert float(T_left.x.array.max()) == pytest.approx(T_left_end, abs=1e-6)
    # the heat flux crossing the interface into the solid equals Q
    assert solid.thermal.heat_flow("xmin") == pytest.approx(Q * 0.1, rel=1e-6)
    assert (composite_slab / "results/right/solid.vtkhdf").is_file()
    assert ctx.models["coupling"].iterations  # coupled iterations were recorded


def _uniform_load_fluid(traction: list[float]) -> Any:
    """A "fluid" region with a coupledDisplacement patch: it sends a constant traction at a
    row of face centres along y = 0.1 and records the displacement it receives."""
    from typing import Annotated

    from neofoam.framework.context import Context
    from neofoam.framework.coupling import CoupledCondition, coupled_displacement, interface
    from neofoam.framework.operations import StepBuilder
    from neofoam.framework.solver import Solver

    fluid = Solver("uniformLoadFluid")
    faces = np.stack([(np.arange(50) + 0.5) / 50, np.full(50, 0.1)], axis=1)
    points = np.stack([np.arange(51) / 50, np.full(51, 0.1)], axis=1)

    class Flow:
        received = np.zeros((51, 2))

    @fluid.initializer
    def _initialize(self: Any) -> Context:
        return Context(fields={}, models={"flow": Flow()})

    @fluid.time_step
    def _time_step(self: Any, ctx: Context, builder: StepBuilder) -> None:
        builder.step(self.operations["solve"])

    @fluid.operation(repeat_in_coupling=True)
    def solve(self: Any, ctx: Context) -> None:
        pass

    @fluid.contributes(interface.condition)
    def _condition(patch: str) -> CoupledCondition:
        return CoupledCondition("pointDisplacement", "coupledDisplacement")

    @fluid.contributes(interface.coordinates)
    def _coordinates(patch: str) -> np.ndarray:
        return points

    @fluid.contributes(coupled_displacement.traction_coordinates)
    def _traction_coordinates(patch: str) -> np.ndarray:
        return faces

    @fluid.contributes(coupled_displacement.traction)
    def _traction(patch: str) -> np.ndarray:
        return np.tile(traction, (len(faces), 1))

    @fluid.contributes(coupled_displacement.receive_displacement)
    def _receive(patch: str, displacement: np.ndarray, flow: Annotated[Any, "models"]) -> None:
        flow.received = np.array(displacement)

    return fluid


def test_one_way_fsi_cantilever_under_a_coupled_traction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neofoam_mechanics import plugin

    E, L, h, p = 68.9e9, 1.0, 0.1, 1e4
    fluid = _uniform_load_fluid([0.0, -p])
    from_entry_points = plugin._from_entry_points
    monkeypatch.setattr(
        plugin,
        "_from_entry_points",
        lambda name: fluid if name == fluid.name else from_entry_points(name),
    )
    case = tmp_path / "beam"
    _write(
        case / "system/controlDict.yaml",
        {
            "endTime": 1.0,
            "deltaT": 1.0,
            "writeControl": "timeStep",
            "writeInterval": 1,
            "regionSolvers": {"fluid": fluid.name, "solid": "fenicsxSolid"},
        },
    )
    _write(
        case / "system/regionCoupling.yaml",
        {
            "interface": {"fluid": {"patch": "wall"}, "solid": {"patch": "ymax"}},
            "scheme": "serial",
            "mapping": {"type": "nearest-neighbor"},
            "acceleration": {"type": "constant", "initialRelaxation": 1.0},
            "convergence": [{"type": "relative", "data": "D", "limit": 1e-8}],
            "maxIterations": 5,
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

    ctx = _run_multi_region(case, monkeypatch)

    solid = ctx.models["regions"]["solid"][1].models["solid"].region
    flow = ctx.models["regions"]["fluid"][1].models["flow"]
    # Euler-Bernoulli, uniform load w = p (unit depth): w L^4 / (8 E I)
    exact = p * L**4 / (8 * E * h**3 / 12)
    side = solid.mechanical_interface("ymax")
    tip = np.isclose(side.coordinates()[:, 0], L)
    assert -side.displacement()[tip, 1].mean() == pytest.approx(exact, rel=1e-2)
    # the fluid got the solid's displacement back at its own points
    assert -flow.received[-1, 1] == pytest.approx(exact, rel=1e-2)
    assert np.allclose(side.traction(), [0.0, -p])


def test_coupled_condition_and_hooks_are_contributed() -> None:
    from neofoam.framework.coupling import check_contributes

    from neofoam_mechanics.plugin import resolve_solver
    from neofoam_mechanics.region import fenicsxSolid

    check_contributes(fenicsxSolid, "coupledConduction")
    check_contributes(fenicsxSolid, "coupledForce")
    assert resolve_solver("fenicsxSolid") is fenicsxSolid
    assert resolve_solver("heatConduction").name == "heatConduction"
