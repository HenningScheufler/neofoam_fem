"""The gradients of ``thermalSolid``, switched on by the case files alone."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

pytest.importorskip("dolfinx")
pytest.importorskip("neofoam.framework.coupling", reason="needs neofoam", exc_type=ImportError)

from neofoam_fem.solver.thermalSolid import run as run_solver  # noqa: E402
from neofoam_fem.solver.thermalSolid import thermalSolid  # noqa: E402

pytestmark = pytest.mark.neofoam

LENGTH, K, Q = 0.2, 167.0, 100.0
MEAN = {"name": "mean", "type": "mean_temperature"}
HOT = {"name": "hot", "type": "temperature_norm", "patch": "xmax"}
PATCHES = {
    "xmin": {"type": "fixedTemperature", "T": 300.0},
    "xmax": {"type": "heatFlux", "q": Q},
}


def _case(root: Path, gradients: Any, region: str = "", **thermal: Any) -> Path:
    files = {
        "system/controlDict.yaml": {
            "startTime": 0.0,
            "endTime": 1.0,
            "deltaT": 1.0,
            "writeInterval": 1.0,
        },
        f"constant/{region}/solid.yaml": {
            "mesh": {"type": "rectangle", "lengths": [LENGTH, 0.02], "cells": [10, 2]},
            "material": {"k": K},
            "thermal": {"patches": PATCHES} | thermal,
        },
        f"system/{region}/adjoint.yaml": {"gradients": gradients},
        "system/postProcess.yaml": {
            "tables": [{"name": "hot", "source": {"type": "solidObjective", "objective": "hot"}}]
        }
        if HOT in gradients and not region
        else {"tables": []},
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(content))
    return root


@pytest.mark.parametrize("region", ["", "solid"])
def test_every_entry_writes_its_value_and_gradients(
    region: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bar heated at its end: T = T0 + q x / k, and + Q (L x - x^2 / 2) / k for a source Q."""
    monkeypatch.chdir(_case(tmp_path, [MEAN, HOT], region, degree=2))

    run_solver(region or None)

    folder = tmp_path / "results" / region / "gradients"
    with np.load(folder / "mean.npz") as mean, np.load(folder / "hot.npz") as hot:
        assert mean["value"] == pytest.approx(300.0 + Q * LENGTH / (2 * K))
        assert mean["heat_flux/xmax"] == pytest.approx(LENGTH / (2 * K))
        assert mean["source"] == pytest.approx(LENGTH**2 / (3 * K))
        assert hot["value"] == pytest.approx(300.0 + Q * LENGTH / K)
        assert hot["heat_flux/xmax"] == pytest.approx(LENGTH / K)
        assert hot["source"] == pytest.approx(LENGTH**2 / (2 * K))
        # a longer bar: only the nodes at the heated end count
        assert hot["nodes"][:, 0].sum() == pytest.approx(0.0, abs=1e-6)
        assert hot["nodes"].shape == (33, 2)
        if not region:
            row = (tmp_path / "postProcessing/hot.csv").read_text().split()[-1]
            assert float(row.split(",")[-1]) == pytest.approx(float(hot["value"]), rel=1e-6)


def test_an_empty_list_does_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(_case(tmp_path, [], transient=True))

    run_solver()

    assert (tmp_path / "results/solid.vtkhdf").is_file()
    assert not (tmp_path / "results/gradients").exists()


@pytest.mark.parametrize(
    ("gradients", "thermal", "message"),
    [
        ([HOT | {"patch": "nowhere"}], {}, "no patch 'nowhere'"),
        ([MEAN], {"transient": True}, "steady"),
        ([MEAN], {"patches": {"xmin": {"type": "coupledConduction"}}}, "coupledConduction"),
        ([MEAN], {"patches": {"xmax": PATCHES["xmax"]}}, "needs a fixed temperature"),
    ],
)
def test_an_unsupported_case_is_refused_before_the_solve(
    gradients: Any,
    thermal: Any,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(_case(tmp_path, gradients, **thermal))

    with pytest.raises(Exception, match=message):
        thermalSolid.instantiate().initialize()


@pytest.mark.parametrize("gradients", [[MEAN, MEAN], [HOT | {"powr": 3.0}], [MEAN | {"type": "x"}]])
def test_a_wrong_file_is_refused(
    gradients: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_case(tmp_path, gradients))

    with pytest.raises(ValidationError):
        thermalSolid.instantiate().initialize()
