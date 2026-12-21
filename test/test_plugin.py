"""The entry points through which neofoam finds this add-on (installed by
``pixi run install-plugin``), checked through the installed metadata."""

import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest


def test_entry_points_are_installed() -> None:
    entry_points = metadata.distribution("neofoam-fem").entry_points

    assert {(ep.group, ep.name) for ep in entry_points} == {
        ("neofoam.plugins", "fem"),
        ("neofoam.solvers", "elasticSolid"),
        ("neofoam.solvers", "thermalSolid"),
        ("neofoam.solvers", "thermoelasticSolid"),
        ("neofoam.solvers", "multiRunMechanics"),
        ("neofoam.region_solvers", "elasticSolid"),
        ("neofoam.region_solvers", "thermalSolid"),
        ("neofoam.region_solvers", "thermoelasticSolid"),
        ("console_scripts", "neofoam-fem"),
    }


def test_solvers_entry_points_are_run_argv_callables() -> None:
    for ep in metadata.entry_points(group="neofoam.solvers"):
        if ep.value.startswith("neofoam_fem"):
            assert callable(ep.load())


@pytest.mark.neofoam
def test_region_solver_entry_point_resolves_through_the_neofoam_registry() -> None:
    pytest.importorskip("neofoam.framework.coupling", exc_type=ImportError)
    from neofoam.framework.solver import registry  # noqa: PLC0415

    from neofoam_fem import plugin  # importing it installs the lookup  # noqa: PLC0415
    from neofoam_fem.solver.elasticSolid import elasticSolid  # noqa: PLC0415
    from neofoam_fem.solver.thermalSolid import thermalSolid  # noqa: PLC0415

    plugin.install()
    assert registry.resolve_solver("elasticSolid") is elasticSolid
    assert registry.resolve_solver("thermalSolid") is thermalSolid
    assert "elasticSolid" in registry.list_solver_names()
    assert registry.resolve_solver("heatConductionNeoN").name == "heatConductionNeoN"
    with pytest.raises(ValueError):
        registry.resolve_solver("noSuchSolver")


@pytest.mark.neofoam
def test_neofoam_cli_lists_the_plugin_solvers() -> None:
    """``neofoam solver <entry point name, lower-cased>``."""
    pytest.importorskip("neofoam.core.entry_points", reason="neofoam without plugin entry points")
    env = {**os.environ, "COLUMNS": "200"}  # the help table is not cut short
    result = subprocess.run(
        ["neofoam", "solver", "--help"], capture_output=True, text=True, env=env
    )
    assert "elasticsolid" in result.stdout
    assert "thermalsolid" in result.stdout
    assert "thermoelasticsolid" in result.stdout
    assert "multirunmechanics" in result.stdout


def test_cli_solves_a_case_file(tmp_path: Path) -> None:
    pytest.importorskip("dolfinx")
    case = tmp_path / "slab.yaml"
    case.write_text(
        "mesh: {type: interval, length: 0.1, cells: 5}\n"
        "material: {k: 10.0}\n"
        "thermal:\n"
        "  patches:\n"
        "    xmin: {type: fixedTemperature, T: 400.0}\n"
        "    xmax: {type: fixedTemperature, T: 300.0}\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "neofoam_fem.cli", "solve", str(case)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(result.stdout[result.stdout.index("{") :])
    assert out["T_max"] == pytest.approx(400.0)
    assert out["T_mean"] == pytest.approx(350.0)
