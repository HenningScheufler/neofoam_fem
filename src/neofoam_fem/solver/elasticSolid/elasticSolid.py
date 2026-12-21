from typing import Any

from neofoam.framework.context import Context

from neofoam_fem.region import configure_solver, run_solver
from neofoam_fem.solver import run_command
from neofoam_fem.solver.elasticSolid.configs import SolidCaseConfig
from neofoam_fem.solver.elasticSolid.create_fields import create_fields
from neofoam_fem.solver.elasticSolid.models import elasticSolidModel
from neofoam_fem.solver.elasticSolid.solver_spec import elasticSolid
from neofoam_fem.solver.thermoelastic import TemperatureReceiver

configure_solver(
    elasticSolid, SolidCaseConfig, elasticSolidModel, create_fields, TemperatureReceiver
)


def run(region: str | None = None) -> Context:
    return run_solver(elasticSolid, region, refine=True)


def main(argv: list[str]) -> Any:
    return run_command(argv, run)
