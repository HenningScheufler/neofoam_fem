from pathlib import Path

from neofoam.io import YAML, IOStrategy

from neofoam_fem.region import SolidCaseConfig as BaseSolidCaseConfig
from neofoam_fem.region import load_case


@IOStrategy(YAML("constant/solid.yaml"))
class SolidCaseConfig(BaseSolidCaseConfig):
    """Physics configuration for the elasticSolid solver."""


def load_config(case_dir: Path, region: str | None) -> SolidCaseConfig:
    case = load_case(case_dir, region)
    return SolidCaseConfig.model_validate(case.model_dump())
