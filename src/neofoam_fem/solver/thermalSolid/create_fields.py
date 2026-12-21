from pathlib import Path

from neofoam.framework.initialization import StagedInitRunner

from neofoam_fem.region import create_init
from neofoam_fem.solver.thermalSolid.configs import load_config
from neofoam_fem.solver.thermalSolid.solver_spec import thermalSolid


def create_fields(region: str | None = None) -> StagedInitRunner:
    return create_init(Path("."), region, spec=thermalSolid, load_solid=load_config)
