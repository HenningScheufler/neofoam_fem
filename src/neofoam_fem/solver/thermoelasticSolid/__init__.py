"""Same-mesh heat conduction and thermal expansion with NeoFOAM postprocessing."""

from neofoam.framework.context import Context

from neofoam_fem.region import run, solidFEM
from neofoam_fem.solver import run_command

thermoelasticSolid = solidFEM

__all__ = ["main", "run", "thermoelasticSolid"]


def main(argv: list[str]) -> Context:
    return run_command(argv, run)
