"""``solid.yaml`` is a NeoFOAM config of elasticSolid: NeoFOAM's MCP case tools list it, give
its schema (with contact pairs and materials per body) and write it; the solver reads it back."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.neofoam


def _solver():  # type: ignore[no-untyped-def]
    pytest.importorskip("neofoam.mcp.tools", exc_type=ImportError)
    from neofoam_fem import plugin  # noqa: PLC0415

    plugin.install()
    from neofoam.mcp.registry import resolve_solver  # noqa: PLC0415

    return resolve_solver("elasticSolid")


def test_mcp_lists_the_solid_case_with_its_schema() -> None:
    from neofoam.mcp import tools  # noqa: PLC0415

    solver = _solver()
    configs = {c.name: c for c in tools.list_configs(solver)}

    assert configs["solid_case_config"].file == "constant/solid.yaml"
    schema = tools.config_schema(solver, "solid_case_config").json_schema
    assert {"Contact", "Material", "GmshFile"} <= set(schema["$defs"])
    assert "materials" in schema["properties"]


def test_mcp_writes_a_case_the_solver_reads(tmp_path: Path) -> None:
    from neofoam.mcp import tools  # noqa: PLC0415

    from neofoam_fem.solver.elasticSolid.configs import load_case  # noqa: PLC0415

    solver = _solver()
    solid = {
        "mesh": {"type": "box", "lengths": [1.0, 0.1, 0.1], "cells": [10, 2, 2]},
        "materials": {},
        "mechanical": {
            "degree": 1,
            "patches": {
                "xmin": {"type": "fixed"},
                "xmax": {"type": "traction", "value": [0.0, 0.0, -1e3]},
            },
            "contact": [],
        },
    }
    control = {"startTime": 0.0, "endTime": 1.0, "deltaT": 1.0, "writeInterval": 1.0}
    keys = {c.name for c in tools.list_configs(solver)}
    spec = {"solid_case_config": solid, "control_dict_config": control}
    tools.save_case(solver, {k: v for k, v in spec.items() if k in keys}, str(tmp_path))

    case = load_case(tmp_path)

    assert case.mechanical is not None
    assert case.mechanical.patches["xmax"].value == (0.0, 0.0, -1e3)
    assert (tmp_path / "constant" / "solid.yaml").is_file()


def test_mcp_writes_a_gmsh_case(tmp_path: Path) -> None:
    from neofoam.mcp import tools  # noqa: PLC0415

    from neofoam_fem.solver.elasticSolid.configs import load_case  # noqa: PLC0415

    solver = _solver()
    solid = {
        "mesh": {"type": "gmsh", "path": "constant/part.msh", "gdim": 3, "scale": 1e-3},
        "mechanical": {"patches": {"top": {"type": "fixed"}}},
    }
    tools.save_case(solver, {"solid_case_config": solid}, str(tmp_path))

    case = load_case(tmp_path)

    assert str(case.mesh.path) == "constant/part.msh"  # type: ignore[union-attr]
    assert case.mesh.scale == 1e-3  # type: ignore[union-attr]


def test_mcp_fem_numerics(tmp_path: Path) -> None:
    from neofoam.mcp import tools  # noqa: PLC0415

    from neofoam_fem.linear_solvers import FemNumerics  # noqa: PLC0415

    solver = _solver()
    key = "fem_numerics_config"
    assert {c.name: c.file for c in tools.list_configs(solver)}[key] == "system/numerics.yaml"
    schema = tools.config_schema(solver, key).json_schema
    assert {"PetscSettings", "GinkgoSettings", "Multigrid", "PgmCoarsening", "Gamg"} <= set(
        schema["$defs"]
    )
    fem = {
        "thermal": {
            "backend": "ginkgo",
            "solver": "gmres",
            "preconditioner": {
                "type": "Multigrid",
                "nCellsInCoarsestLevel": 128,
                "cycle": "f",
                "smoother_iters": 2,
                "coarsening": {"max_iterations": 4},
            },
        },
        "mechanical": {
            "backend": "petsc",
            "solver": "cg",
            "preconditioner": {"type": "GAMG", "coarse_eq_limit": 1000},
        },
    }
    tools.save_case(solver, {key: {"fem": fem}}, str(tmp_path))
    assert FemNumerics.load(tmp_path) == FemNumerics.model_validate(fem)


def test_mcp_solver_options_share_split_case_numerics(tmp_path: Path) -> None:
    from shutil import copytree  # noqa: PLC0415

    from neofoam.mcp import tools  # noqa: PLC0415

    from neofoam_fem.linear_solvers import FemNumerics, GinkgoSettings  # noqa: PLC0415
    from neofoam_fem.solver.elasticSolid.configs import load_case  # noqa: PLC0415

    example = Path(__file__).resolve().parents[2] / "examples/thermal_plate"
    case_dir = copytree(example, tmp_path / "plate")
    solver = _solver()

    tools.save_case(
        solver,
        {
            "fem_numerics_config": {
                "thermal": {"degree": 1},
                "fem": {"thermal": {"backend": "ginkgo", "solver": "cg"}},
            }
        },
        str(case_dir),
    )

    case = load_case(case_dir)
    assert case.thermal is not None
    assert case.thermal.degree == 1
    assert isinstance(FemNumerics.load(case_dir).thermal, GinkgoSettings)


def test_thermal_solid_takes_heat_conduction_only(tmp_path: Path) -> None:
    from neofoam.mcp import tools  # noqa: PLC0415
    from pydantic import ValidationError  # noqa: PLC0415

    from neofoam_fem.plugin import resolve_solver  # noqa: PLC0415
    from neofoam_fem.solver.thermalSolid.configs import SolidCaseConfig  # noqa: PLC0415

    schema = tools.config_schema(resolve_solver("thermalSolid"), "solid_case_config").json_schema
    assert "thermal" in schema["required"]
    solid = {"mesh": {"type": "rectangle"}, "thermal": {}}
    assert SolidCaseConfig.model_validate(solid).mechanical is None
    with pytest.raises(ValidationError, match="mechanical"):
        SolidCaseConfig.model_validate(solid | {"mechanical": {}})
