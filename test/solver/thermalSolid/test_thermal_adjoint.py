"""End-to-end steady heat-conduction adjoint regression."""

import shutil
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.neofoam
@pytest.mark.parametrize("name", ["thermalSolid", "elasticSolid"])
def test_mean_temperature_adjoint(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("dolfinx")
    pytest.importorskip("neofoam.framework.model", exc_type=ImportError)
    from neofoam_fem.plugin import resolve_solver  # noqa: PLC0415

    example = Path(__file__).resolve().parents[3] / "examples/thermal_plate"
    case = shutil.copytree(example, tmp_path / "plate")
    (case / "0/T.yaml").write_text(
        "internalField: 293.15\nboundaryField:\n"
        "  xmin: {type: fixedTemperature, T: 293.15}\n"
        "  xmax: {type: heatFlux, q: 100.0}\n"
    )
    (case / "system/adjoint.yaml").write_text("heat_flux_patches: [xmax]\n")
    monkeypatch.chdir(case)
    ctx = resolve_solver(name).instantiate().run()
    model = ctx.models["solid"]
    model.close_output()
    length, conductivity = 0.2, 167.0
    with np.load(case / "results/gradients/mean_temperature.npz") as result:
        assert result["value"] == pytest.approx(293.15 + 100.0 * length / (2 * conductivity))
        assert result["source"] == pytest.approx(length**2 / (3 * conductivity), rel=0.001)
        assert result["heat_flux/xmax"] == pytest.approx(length / (2 * conductivity))
