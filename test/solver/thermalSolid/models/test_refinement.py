"""Solve, refine where the heat flux peaks, solve again: driven by the case files alone.

Heat flows through a quarter of a plate past an insulated hole. The flux at the hole is twice that
far away (potential flow round a cylinder); the split case files also have to reach every pass.
"""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("neofoam.framework.coupling", reason="needs neofoam", exc_type=ImportError)
gmsh = pytest.importorskip("gmsh")

from neofoam_fem.mesh.solid_mesh import read_msh, step_to_msh  # noqa: E402

pytestmark = pytest.mark.neofoam

RADIUS, WIDTH, THICKNESS = 10.0, 100.0, 4.0  # mm
FLUX = 1e4


@pytest.fixture(scope="module")
def plate(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A case folder with the STEP file and a coarse mesh, in mm."""
    case = tmp_path_factory.mktemp("plate")
    (case / "constant").mkdir()
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        box = occ.addBox(0, 0, 0, WIDTH, WIDTH, THICKNESS)
        occ.cut([(3, box)], [(3, occ.addCylinder(0, 0, 0, 0, 0, THICKNESS, RADIUS))])
        occ.synchronize()
        gmsh.write(str(case / "constant/plate.step"))
    finally:
        gmsh.finalize()
    patches = {
        "cold": lambda centre, normal: abs(centre[0]) < 1e-6 and abs(normal[0]) > 0.99,
        "heated": lambda centre, normal: abs(centre[0] - WIDTH) < 1e-6 and abs(normal[0]) > 0.99,
        "hole": lambda centre, _: np.hypot(centre[0], centre[1]) < 1.01 * RADIUS,
    }
    step_to_msh(case / "constant/plate.step", case / "constant/plate.msh", 9.0, patches)
    return case


def _write(plate: Path, case: Path, **options: Any) -> None:
    shutil.copytree(plate, case)
    files = {
        "system/controlDict.yaml": {
            "startTime": 0.0,
            "endTime": 1.0,
            "deltaT": 1.0,
            "writeInterval": 1.0,
        },
        "system/numerics.yaml": {"thermal": {"degree": 2}},
        "0/T.yaml": {
            "internalField": 300.0,
            "boundaryField": {
                "cold": {"type": "fixedTemperature", "T": 300.0},
                "heated": {"type": "heatFlux", "q": FLUX},
            },
        },
        "constant/solid.yaml": {
            "mesh": {"type": "gmsh", "path": "constant/plate.msh", "gdim": 3, "scale": 1e-3},
            "thermal": {"transient": False},
        },
        "system/refinement.yaml": {
            "patch": "hole",
            "geometry": "constant/plate.step",
            **options,
        },
    }
    for name, content in files.items():
        (case / name).parent.mkdir(exist_ok=True)
        (case / name).write_text(yaml.safe_dump(content))


def test_the_peak_converges_to_twice_the_flux(plate: Path, tmp_path: Path) -> None:
    case = tmp_path / "case"
    _write(plate, case, max_passes=6)

    run = subprocess.run(
        ["neofoam", "solver", "thermalsolid"], cwd=case, capture_output=True, text=True, timeout=300
    )

    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    report = json.loads((case / "refinement/report.json").read_text())
    passes = report["passes"]
    assert report["status"] == "converged"
    assert report["warning"] is None
    assert passes[-1]["peak"] == pytest.approx(2.0 * FLUX, rel=0.05)
    x, y, _ = passes[-1]["point"]  # where the hole narrows the way of the heat
    assert abs(x) < 2e-3
    assert y == pytest.approx(RADIUS * 1e-3, rel=0.03)
    cells = [row["cells"] for row in passes]
    assert cells == sorted(cells)
    assert cells[-1] > cells[0]
    first = read_msh(plate / "constant/plate.msh")
    last = read_msh(case / f"refinement/pass{len(passes) - 1}/constant/refined.msh")
    assert last.patches == first.patches
    assert (case / "results/solid.vtkhdf").is_file()


def test_a_coupled_case_is_refused(
    plate: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pass is a run of the solid alone; ignoring the file would hide that nothing is refined."""
    from neofoam_fem.solver.thermalSolid import thermalSolid  # noqa: PLC0415

    _write(plate, tmp_path / "case")
    monkeypatch.chdir(tmp_path / "case")
    runtime = thermalSolid.instantiate()
    runtime.coupling = SimpleNamespace(ports=[])

    with pytest.raises(ValueError, match="coupled"):
        runtime.initialize()
