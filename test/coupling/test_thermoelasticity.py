"""Run the thermoelastic example through the NeoFOAM multi-region registry."""

import shutil
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.neofoam
def test_thermal_solid_drives_elastic_expansion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("dolfinx")
    pytest.importorskip("neofoam.framework.coupling", exc_type=ImportError)
    from neofoam_fem.solver import run_multi_region  # noqa: PLC0415

    example = Path(__file__).resolve().parents[2] / "examples/thermoelastic_plate"
    case = shutil.copytree(example, tmp_path / "case")
    monkeypatch.chdir(case)
    contexts = run_multi_region(["neofoam", "-case", str(case)])
    thermal = contexts["thermal"].models["solid"].region
    elastic = contexts["elastic"].models["solid"].region
    assert thermal.mechanical is None
    assert elastic.thermal is None

    displacement = elastic.mechanical.u.x.array.reshape(-1, 2)
    x = elastic.mechanical.V.tabulate_dof_coordinates()[:, 0]
    tip_displacement = displacement[np.isclose(x, 0.2), 0].mean()
    assert tip_displacement == pytest.approx(2.36e-5 * 30 * 0.2, rel=0.1)
