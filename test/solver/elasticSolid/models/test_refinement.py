"""Solve, refine where the stress peaks, solve again: driven by the case files alone.

A quarter of a plate with a hole under tension: the stress peaks on the hole, at about three times
the applied one (Kirsch), and the curved hole shows whether the new meshes follow the CAD file.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("neofoam.framework.coupling", reason="needs neofoam", exc_type=ImportError)
gmsh = pytest.importorskip("gmsh")

from neofoam_fem.mesh.solid_mesh import read_msh, step_to_msh  # noqa: E402

pytestmark = pytest.mark.neofoam

MPIRUN = shutil.which("mpirun", path=str(Path(sys.executable).parent))
RADIUS, WIDTH, THICKNESS = 10.0, 100.0, 4.0  # mm
TENSION = 1e6
SYMMETRY = {
    "cut_x": {"type": "fixedComponents", "components": ["x"]},
    "cut_y": {"type": "fixedComponents", "components": ["y"]},
    "back": {"type": "fixedComponents", "components": ["z"]},
}


def _plane(axis: int, value: float) -> Any:
    return lambda centre, normal: abs(centre[axis] - value) < 1e-6 and abs(normal[axis]) > 0.99


@pytest.fixture(scope="module")
def plate(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A case folder with the STEP file and a coarse mesh, in mm."""
    case = tmp_path_factory.mktemp("plate")
    (case / "constant").mkdir()
    step = case / "constant/plate.step"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        box = occ.addBox(0, 0, 0, WIDTH, WIDTH, THICKNESS)
        hole = occ.addCylinder(0, 0, 0, 0, 0, THICKNESS, RADIUS)
        occ.cut([(3, box)], [(3, hole)])
        occ.synchronize()
        gmsh.write(str(step))
    finally:
        gmsh.finalize()
    patches = {
        "cut_x": _plane(0, 0.0),
        "cut_y": _plane(1, 0.0),
        "back": _plane(2, 0.0),
        "pulled": _plane(0, WIDTH),
        "hole": lambda centre, _: np.hypot(centre[0], centre[1]) < 1.01 * RADIUS,
    }
    step_to_msh(step, case / "constant/plate.msh", 9.0, patches)
    return case


def _run(
    plate: Path,
    case: Path,
    processes: int = 1,
    patches: Any = None,
    split: bool = False,
    **options: Any,
) -> subprocess.CompletedProcess[str]:
    shutil.copytree(plate, case)
    files = {
        "system/controlDict.yaml": {
            "startTime": 0.0,
            "endTime": 1.0,
            "deltaT": 1.0,
            "writeInterval": 1.0,
        },
        "system/postProcess.yaml": {
            "tables": [
                {"name": "pull", "source": {"type": "solidReaction", "patch": "cut_x"}},
                {
                    "name": "stress",
                    "source": {"type": "solidSurface", "field": "von_mises", "patch": "hole"},
                    "pipeline": [{"type": "max"}],
                },
            ]
        },
        "constant/solid.yaml": {
            "mesh": {"type": "gmsh", "path": "constant/plate.msh", "gdim": 3, "scale": 1e-3},
            "mechanical": {
                "degree": 2,
                "patches": patches
                or {**SYMMETRY, "pulled": {"type": "traction", "value": [TENSION, 0.0, 0.0]}},
            },
        },
        "system/refinement.yaml": {
            "patch": "hole",
            "geometry": "constant/plate.step",
            **options,
        },
    }
    if split:  # the conditions and the numerics in files of their own
        mechanical = files["constant/solid.yaml"].pop("mechanical")
        files["constant/solid.yaml"]["mechanical"] = {}
        files["0/D.yaml"] = {"boundaryField": mechanical["patches"]}
        files["system/numerics.yaml"] = {"mechanical": {"degree": mechanical["degree"]}}
    for name, content in files.items():
        (case / name).parent.mkdir(exist_ok=True)
        (case / name).write_text(yaml.safe_dump(content))
    command = ["neofoam", "solver", "elasticsolid"]
    if processes > 1:
        assert MPIRUN is not None
        command = [MPIRUN, "--oversubscribe", "--bind-to", "none", "-n", str(processes), *command]
    return subprocess.run(command, cwd=case, capture_output=True, text=True, timeout=300)


def _report(run: subprocess.CompletedProcess[str], case: Path) -> dict[str, Any]:
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    report: dict[str, Any] = json.loads((case / "refinement/report.json").read_text())
    return report


def _table(case: Path, name: str) -> np.ndarray:
    path = case / f"postProcessing/{name}.csv"
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)[-1, 1:]


@pytest.fixture(scope="module")
def refined(plate: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    case = tmp_path_factory.mktemp("refined") / "case"
    return case, _report(_run(plate, case), case)


def test_the_peak_converges_to_the_stress_concentration(
    refined: tuple[Path, dict[str, Any]],
) -> None:
    _, report = refined
    passes = report["passes"]

    assert report["status"] == "converged"
    assert report["warning"] is None
    assert len(passes) >= 2
    assert passes[-1]["peak"] == pytest.approx(3.0 * TENSION, rel=0.06)
    x, y, _ = passes[-1]["point"]  # where the hole cuts the plane across the pull
    assert abs(x) < 1.5e-3
    assert y == pytest.approx(RADIUS * 1e-3, rel=0.01)
    sizes, cells = ([row[key] for row in passes] for key in ("size", "cells"))
    assert sizes == sorted(sizes, reverse=True)
    assert cells == sorted(cells)
    assert all(row["time"] == 1.0 and row["runtime"] > 0 for row in passes)


def test_the_new_mesh_keeps_the_patches_and_follows_the_cad_file(
    plate: Path, refined: tuple[Path, dict[str, Any]]
) -> None:
    case, report = refined
    last = case / f"refinement/pass{len(report['passes']) - 1}/constant/refined.msh"

    before, after = read_msh(plate / "constant/plate.msh"), read_msh(last)

    assert after.patches == before.patches
    assert after.volumes == before.volumes
    # every point of the hole lies on the cylinder, the first mesh's faces do not
    faces = after.facets("hole")
    assert len(faces) > 2 * len(before.facets("hole"))
    nodes = after.mesh.geometry.x
    after.mesh.topology.create_connectivity(2, 0)
    from dolfinx.mesh import entities_to_geometry  # noqa: PLC0415

    corners = nodes[entities_to_geometry(after.mesh, 2, faces)]
    np.testing.assert_allclose(np.hypot(*corners[..., :2].reshape(-1, 2).T), RADIUS, rtol=1e-6)
    # the load that the boundary conditions put on the plate arrives at its support
    assert _table(case, "pull")[0] == pytest.approx(-TENSION * WIDTH * THICKNESS * 1e-6, rel=1e-6)


def test_the_case_gets_the_tables_of_the_last_pass_and_keeps_its_files(
    plate: Path, refined: tuple[Path, dict[str, Any]]
) -> None:
    case, report = refined

    assert _table(case, "stress")[0] == pytest.approx(report["passes"][-1]["peak"], rel=1e-9)
    assert (case / "results/solid.vtkhdf").is_file()
    mesh = "constant/plate.msh"
    assert (case / mesh).read_bytes() == (plate / mesh).read_bytes()
    assert yaml.safe_load((case / "constant/solid.yaml").read_text())["mesh"]["path"] == mesh


def test_a_mesh_above_the_limit_is_not_solved(plate: Path, tmp_path: Path) -> None:
    case = tmp_path / "case"

    report = _report(_run(plate, case, max_cells=100), case)

    assert report["status"].startswith("max_cells")
    assert len(report["passes"]) == 1


def test_cells_do_not_get_smaller_than_the_limit(plate: Path, tmp_path: Path) -> None:
    case = tmp_path / "case"

    report = _report(_run(plate, case, min_size=0.5, tolerance=0.0), case)

    assert report["status"] == "min_size"
    assert len(report["passes"]) == 1


def test_four_processes_refine_as_one_does(
    plate: Path, refined: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    case = tmp_path / "case"

    report = _report(_run(plate, case, processes=4), case)

    assert report["status"] == refined[1]["status"]
    assert len(report["passes"]) == len(refined[1]["passes"])
    for row, expected in zip(report["passes"], refined[1]["passes"]):
        assert row["cells"] == expected["cells"]
        assert row["peak"] == pytest.approx(expected["peak"], rel=1e-6)


def test_split_case_files_reach_every_pass(
    plate: Path, refined: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    case = tmp_path / "case"

    report = _report(_run(plate, case, split=True, max_passes=2), case)

    assert len(report["passes"]) == 2
    for row, expected in zip(report["passes"], refined[1]["passes"]):
        assert row["peak"] == pytest.approx(expected["peak"], rel=1e-9)


def test_another_geometry_is_refused(plate: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    shutil.copytree(plate, other)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.write(str(other / "constant/plate.step"))
    finally:
        gmsh.finalize()

    run = _run(other, tmp_path / "case", tolerance=0.0)

    assert run.returncode != 0
    assert "is not the geometry" in run.stdout + run.stderr


def test_a_peak_at_the_edge_of_a_support_is_reported(plate: Path, tmp_path: Path) -> None:
    """Clamped next to the hole, the stress there grows with every finer mesh."""
    patches = {
        "cut_y": {"type": "fixed"},
        "pulled": {"type": "traction", "value": [0.0, TENSION, 0.0]},
    }
    case = tmp_path / "case"

    report = _report(_run(plate, case, patches=patches, max_passes=4), case)

    assert report["status"] == "max_passes"
    assert report["passes"][-1]["support"] == "cut_y"
    assert "cut_y" in report["warning"]
