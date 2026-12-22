"""The adjoint is a model the case files alone switch on, configure and place in the run.

Every test writes config files and runs the solver; nothing is set in Python.
"""

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

pytest.importorskip("dolfinx")
pytest.importorskip("neofoam.framework.coupling", reason="needs neofoam", exc_type=ImportError)

from neofoam_fem.solver.elasticSolid import elasticSolid  # noqa: E402
from neofoam_fem.solver.elasticSolid import run as run_solver  # noqa: E402
from neofoam_fem.solver.elasticSolid.configs import load_case  # noqa: E402

pytestmark = pytest.mark.neofoam

CONTROL = {"startTime": 0.0, "endTime": 1.0, "deltaT": 1.0, "writeInterval": 1.0}
SOLID = {
    "mesh": {"type": "rectangle", "lengths": [2.0, 1.0], "cells": [6, 4]},
    "mechanical": {
        "patches": {
            "xmin": {"type": "fixed"},
            "xmax": {"type": "traction", "value": [1.0e6, 3.0e5]},
        },
    },
}
THERMAL = {"patches": {"xmin": {"type": "fixedTemperature"}}}
STRESS = {"name": "peak", "type": "stress_norm", "patch": "ymax", "power": 20.0}
ADJOINT = {"gradients": [STRESS]}
VOLUME = {"gradients": [{"name": "material", "type": "volume_fraction"}]}
FILE = "results/gradients/peak.npz"


def _case(root: Path, adjoint: Any = None, solid: Any = None, region: str = "") -> Path:
    files = {
        "system/controlDict.yaml": CONTROL,
        f"constant/{region}/solid.yaml": solid or SOLID,
        f"system/{region}/adjoint.yaml": adjoint,
    }
    for name, content in files.items():
        if content is not None:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(content))
    return root


def _gradient(case: Path, region: str = "", name: str = "peak") -> tuple[float, np.ndarray]:
    with np.load(case / "results" / region / "gradients" / f"{name}.npz") as solved:
        return float(solved["value"]), solved["nodes"]


def test_without_its_file_there_is_no_adjoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path))

    ctx = run_solver()

    assert not {"adjoint", "gradients"} & set(ctx.models)
    assert (tmp_path / "results/solid.vtkhdf").is_file()
    assert not (tmp_path / FILE).exists()


def test_its_file_alone_switches_the_adjoint_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neofoam_fem.optimization.objectives import StressNorm  # noqa: PLC0415
    from neofoam_fem.optimization.sensitivity import objective_gradient  # noqa: PLC0415
    from neofoam_fem.solid.region import SolidRegion  # noqa: PLC0415

    monkeypatch.chdir(_case(tmp_path, ADJOINT))

    run_solver()

    region = SolidRegion(load_case(tmp_path))
    region.solve()
    value, gradients = objective_gradient(region.mechanical, StressNorm(patch="ymax", power=20.0))
    gradient = gradients["nodes"]
    written_value, written_gradient = _gradient(tmp_path)
    assert written_value == pytest.approx(value, rel=1e-12)
    np.testing.assert_allclose(written_gradient, gradient, atol=1e-9 * np.abs(gradient).max())


@pytest.mark.parametrize("change", [{"power": 60.0}, {"patch": "ymin"}])
def test_every_entry_of_the_file_reaches_the_adjoint(
    change: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = []
    for name, adjoint in {"before": ADJOINT, "after": {"gradients": [STRESS | change]}}.items():
        monkeypatch.chdir(_case(tmp_path / name, adjoint))
        run_solver()
        values.append(_gradient(tmp_path / name)[0])

    assert values[0] != pytest.approx(values[1], rel=1e-3)


def test_an_empty_list_switches_the_adjoint_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also for a case the adjoint does not support: NeoFOAM's MCP cannot delete the file."""
    monkeypatch.chdir(_case(tmp_path, {"gradients": []}, SOLID | {"thermal": THERMAL}))

    run_solver()

    assert (tmp_path / "results/solid.vtkhdf").is_file()
    assert not (tmp_path / "results/gradients").exists()


def test_every_entry_writes_a_file_of_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = STRESS | {"name": "lower_edge", "patch": "ymin"}
    monkeypatch.chdir(_case(tmp_path, {"gradients": [STRESS, other]}))

    run_solver()

    files = sorted(path.name for path in (tmp_path / "results/gradients").iterdir())
    assert files == ["lower_edge.npz", "peak.npz"]
    assert _gradient(tmp_path)[0] != pytest.approx(_gradient(tmp_path, name="lower_edge")[0])


def test_the_adjoint_runs_directly_behind_the_solve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path, ADJOINT))
    runtime = elasticSolid.instantiate()

    operations = runtime.resolve_operations(runtime.initialize())

    (loop,) = [op for op in operations if op.name == "time_loop"]
    order = [op.operation_name for op in loop.sub_operations]
    solve = order.index("solve_solid")
    assert order[solve:] == [
        "solve_solid",
        "solve_adjoint",
        "write_output",
        "post_process",
    ]


def test_a_table_gets_the_value_of_the_same_time_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = {"name": "stress", "source": {"type": "solidObjective", "objective": "peak"}}
    monkeypatch.chdir(_case(tmp_path, ADJOINT))
    (tmp_path / "system/postProcess.yaml").write_text(yaml.safe_dump({"tables": [table]}))

    run_solver()

    last = (tmp_path / "postProcessing/stress.csv").read_text().split()[-1]
    assert float(last.split(",")[-1]) == pytest.approx(_gradient(tmp_path)[0], rel=1e-6)


def test_a_region_reads_its_own_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_case(tmp_path, ADJOINT, region="plate"))

    run_solver("plate")

    assert _gradient(tmp_path, "plate")[0] > 0.0


def test_another_model_gets_the_adjoint_injected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By the name of its parameter, as NeoFOAM injects every model."""
    from neofoam.framework.annotations import Model  # noqa: PLC0415
    from neofoam.framework.dependency_resolver import DependencyResolver  # noqa: PLC0415

    from neofoam_fem.solver.elasticSolid.models.adjoint import Gradients  # noqa: PLC0415

    def consumer(gradients: Model[Gradients]) -> None: ...

    monkeypatch.chdir(_case(tmp_path, ADJOINT))

    arguments = DependencyResolver().resolve_arguments(consumer, run_solver())

    value, _ = arguments["gradients"].compute("peak")
    assert value == pytest.approx(_gradient(tmp_path)[0], rel=1e-12)


@pytest.mark.parametrize(
    "gradients",
    [
        [STRESS | {"powr": 20.0}],
        [{"name": "peak", "type": "stress_norm", "power": 20.0}],
        [STRESS | {"power": 1.0}],
        [STRESS | {"type": "stress"}],
        [STRESS | {"name": "../peak"}],
        [STRESS, STRESS | {"patch": "ymin"}],
    ],
    ids=["misspelt", "no_patch", "low_power", "unknown_type", "path_as_name", "same_name"],
)
def test_a_wrong_file_is_refused(
    gradients: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path, {"gradients": gradients}))

    with pytest.raises(ValidationError):
        elasticSolid.instantiate().initialize()


COUPLED = {"patches": {"xmin": {"type": "fixed"}, "xmax": {"type": "coupledForce"}}}


@pytest.mark.parametrize(
    ("adjoint", "solid", "message"),
    [
        ({"gradients": [STRESS | {"patch": "nowhere"}]}, SOLID, "no patch 'nowhere'"),
        (ADJOINT, SOLID | {"thermal": THERMAL}, "does not support a thermal problem"),
        (ADJOINT, SOLID | {"mechanical": COUPLED}, "does not support a coupled force"),
        (ADJOINT, {"mesh": SOLID["mesh"], "thermal": THERMAL}, "needs a mechanical problem"),
        (VOLUME, SOLID, "needs a density"),
    ],
)
def test_an_unsupported_case_is_refused_before_the_solve(
    adjoint: Any, solid: Any, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path, adjoint, solid))

    with pytest.raises(Exception, match=message):
        elasticSolid.instantiate().initialize()


def test_neofoam_lists_the_adjoint_as_an_optional_model() -> None:
    from neofoam.framework.solver.configurations import model_catalog  # noqa: PLC0415

    from neofoam_fem.solver.elasticSolid import elasticSolid  # noqa: PLC0415

    (entry,) = [entry for entry in model_catalog(elasticSolid) if entry.name == "adjoint"]

    assert not entry.required
    assert [config.__name__ for config in entry.dicts] == ["AdjointConfig"]


def test_a_case_written_from_configs_runs_from_the_command_line(tmp_path: Path) -> None:
    """The way of a GEMSEO run or an agent: NeoFOAM writes the files, the command solves them."""
    tools = pytest.importorskip("neofoam.mcp.tools", exc_type=ImportError)
    configs = {
        "control_dict_config": CONTROL,
        "solid_case_config": SOLID,
        "adjoint_config": ADJOINT,
    }
    from neofoam_fem.solver.elasticSolid import elasticSolid  # noqa: PLC0415

    tools.save_case(elasticSolid, configs, str(tmp_path))

    subprocess.run(
        ["neofoam", "solver", "elasticsolid"], cwd=tmp_path, env=dict(os.environ), check=True
    )

    assert _gradient(tmp_path)[0] > 0.0
