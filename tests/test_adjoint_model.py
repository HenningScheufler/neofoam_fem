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

from neofoam_fem.region import fenicsxSolid, load_case  # noqa: E402
from neofoam_fem.region import run as run_solver  # noqa: E402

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
ADJOINT = {"patch": "ymax", "power": 20.0}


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


def _gradient(case: Path, region: str = "") -> tuple[float, np.ndarray]:
    with np.load(case / "results" / region / "shape_gradient.npz") as solved:
        return float(solved["value"]), solved["gradient"]


def test_without_its_file_there_is_no_adjoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path))

    ctx = run_solver()

    assert not {"adjoint", "shape_gradient"} & set(ctx.models)
    assert (tmp_path / "results/solid.vtkhdf").is_file()
    assert not (tmp_path / "results/shape_gradient.npz").exists()


def test_its_file_alone_switches_the_adjoint_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neofoam_fem.io import StressNorm
    from neofoam_fem.sensitivity import stress_norm_gradient
    from neofoam_fem.solid import SolidRegion

    monkeypatch.chdir(_case(tmp_path, ADJOINT))

    run_solver()

    region = SolidRegion(load_case(tmp_path))
    region.solve()
    value, gradient = stress_norm_gradient(region.mechanical, StressNorm(**ADJOINT))
    written_value, written_gradient = _gradient(tmp_path)
    assert written_value == pytest.approx(value, rel=1e-12)
    np.testing.assert_allclose(written_gradient, gradient, atol=1e-9 * np.abs(gradient).max())


@pytest.mark.parametrize("change", [{"power": 60.0}, {"patch": "ymin"}])
def test_every_entry_of_the_file_reaches_the_adjoint(
    change: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = []
    for name, adjoint in {"before": ADJOINT, "after": ADJOINT | change}.items():
        monkeypatch.chdir(_case(tmp_path / name, adjoint))
        run_solver()
        values.append(_gradient(tmp_path / name)[0])

    assert values[0] != pytest.approx(values[1], rel=1e-3)


def test_a_region_reads_its_own_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_case(tmp_path, ADJOINT, region="plate"))

    run_solver("plate")

    assert _gradient(tmp_path, "plate")[0] > 0.0


def test_another_model_gets_the_adjoint_injected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By the name of its parameter, as NeoFOAM injects every model."""
    from neofoam.framework.annotations import Model
    from neofoam.framework.dependency_resolver import DependencyResolver

    from neofoam_fem.adjoint import ShapeGradient

    def consumer(shape_gradient: Model[ShapeGradient]) -> None: ...

    monkeypatch.chdir(_case(tmp_path, ADJOINT))

    arguments = DependencyResolver().resolve_arguments(consumer, run_solver())

    value, _ = arguments["shape_gradient"].compute()
    assert value == pytest.approx(_gradient(tmp_path)[0], rel=1e-12)


@pytest.mark.parametrize(
    "adjoint", [{"patch": "ymax", "powr": 20.0}, {"power": 20.0}, {"patch": "ymax", "power": 1.0}]
)
def test_a_wrong_file_is_refused(
    adjoint: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path, adjoint))

    with pytest.raises(ValidationError):
        fenicsxSolid.instantiate().initialize()


THERMAL = {"patches": {"xmin": {"type": "fixedTemperature"}}}
COUPLED = {"patches": {"xmin": {"type": "fixed"}, "xmax": {"type": "coupledForce"}}}


@pytest.mark.parametrize(
    ("adjoint", "solid", "message"),
    [
        (ADJOINT | {"patch": "nowhere"}, SOLID, "no patch 'nowhere'"),
        (ADJOINT, SOLID | {"thermal": THERMAL}, "does not support a thermal problem"),
        (ADJOINT, SOLID | {"mechanical": COUPLED}, "does not support a coupled force"),
        (ADJOINT, {"mesh": SOLID["mesh"], "thermal": THERMAL}, "needs a mechanical problem"),
    ],
)
def test_an_unsupported_case_is_refused_before_the_solve(
    adjoint: Any, solid: Any, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path, adjoint, solid))

    with pytest.raises(Exception, match=message):
        fenicsxSolid.instantiate().initialize()


def test_neofoam_lists_the_adjoint_as_an_optional_model() -> None:
    from neofoam.framework.solver.configurations import model_catalog

    (entry,) = [entry for entry in model_catalog(fenicsxSolid) if entry.name == "adjoint"]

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
    tools.save_case(fenicsxSolid, configs, str(tmp_path))

    subprocess.run(
        ["neofoam", "solver", "fenicsxsolid"], cwd=tmp_path, env=dict(os.environ), check=True
    )

    assert _gradient(tmp_path)[0] > 0.0
