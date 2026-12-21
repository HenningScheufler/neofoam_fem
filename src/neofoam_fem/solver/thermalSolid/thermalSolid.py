from typing import Any

from neofoam.framework.context import Context

from neofoam_fem.region import configure_solver, run_solver
from neofoam_fem.solver import run_command
from neofoam_fem.solver.thermalSolid.configs import SolidCaseConfig
from neofoam_fem.solver.thermalSolid.create_fields import create_fields
from neofoam_fem.solver.thermalSolid.models import thermalSolidModel
from neofoam_fem.solver.thermalSolid.models.adjoint import (
    thermal_adjoint as _thermal_adjoint,  # noqa: F401
)
from neofoam_fem.solver.thermalSolid.solver_spec import thermalSolid
from neofoam_fem.solver.thermoelastic import TemperatureSender

configure_solver(thermalSolid, SolidCaseConfig, thermalSolidModel, create_fields, TemperatureSender)


def run(region: str | None = None) -> Context:
    return run_solver(thermalSolid, region, refine=False)


def main(argv: list[str]) -> Any:
    return run_command(argv, run)
