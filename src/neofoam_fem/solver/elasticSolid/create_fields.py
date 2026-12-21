from pathlib import Path

from neofoam.framework.initialization import StagedInitRunner

from neofoam_fem.region import create_init
from neofoam_fem.solver.elasticSolid.configs import load_config
from neofoam_fem.solver.elasticSolid.solver_spec import elasticSolid


def create_fields(region: str | None = None) -> StagedInitRunner:
    return create_init(Path("."), region, spec=elasticSolid, load_solid=load_config)
