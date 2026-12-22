from typing import TYPE_CHECKING, Any

from neofoam.framework.context import Context

from neofoam_fem.coupling.thermoelastic import TemperatureReceiver, TemperatureSender
from neofoam_fem.region import configure_solver, run_solver
from neofoam_fem.solver import run_command
from neofoam_fem.solver.elasticSolid.configs import SolidCaseConfig
from neofoam_fem.solver.elasticSolid.create_fields import create_fields
from neofoam_fem.solver.elasticSolid.models import elasticSolidModel
from neofoam_fem.solver.elasticSolid.models.thermal_adjoint import (
    thermal_adjoint as _thermal_adjoint,  # noqa: F401
)
from neofoam_fem.solver.elasticSolid.solver_spec import elasticSolid

if TYPE_CHECKING:
    from neofoam_fem.solid.region import SolidRegion


def temperature_port(region: "SolidRegion") -> TemperatureSender | TemperatureReceiver:
    if region.thermal is not None:
        return TemperatureSender(region)
    return TemperatureReceiver(region)


configure_solver(elasticSolid, SolidCaseConfig, elasticSolidModel, create_fields, temperature_port)


def run(region: str | None = None) -> Context:
    return run_solver(elasticSolid, region, refine=True)


def main(argv: list[str]) -> Any:
    return run_command(argv, run)
