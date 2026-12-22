"""The case files of ``thermalSolid`` and their loading."""

from pathlib import Path
from typing import Optional, cast

from neofoam.algorithms.solution_loop.config import TimeControlConfig
from neofoam.io import YAML, BaseConfig, IOStrategy

from neofoam_fem.algorithms.time_steps import TimePhase
from neofoam_fem.io.case_config import NumericsConfig, load_split_case, read_yaml
from neofoam_fem.io.field_io import FieldIO
from neofoam_fem.solid.configs import SolidCase, ThermalSettings


@IOStrategy(YAML("system/controlDict.yaml"))
class ControlDictConfig(TimeControlConfig):  # type: ignore[misc]
    """``system/controlDict.yaml``: the case's time control (a multiRun case's
    ``participants`` are ignored). ``timeSteps`` gives different steps to the phases of a run
    (:mod:`neofoam_fem.algorithms.time_steps`); ``deltaT`` is then not used."""

    timeSteps: list[TimePhase] = []
    fieldIO: FieldIO | None = None


@IOStrategy(YAML("constant/solid.yaml"))
class SolidCaseConfig(SolidCase, BaseConfig):  # type: ignore[misc]
    """``constant/<region>/solid.yaml``: the mesh, the materials and the heat conduction of the
    solid. Mechanics needs ``elasticSolid``."""

    thermal: ThermalSettings
    mechanical: None = None


@IOStrategy(YAML("system/numerics.yaml"))
class FemNumericsConfig(NumericsConfig, BaseConfig, extra="allow"):  # type: ignore[misc]
    """Discretization and optional PETSc or Ginkgo settings for FEM regions."""


def load_case(case_dir: Path = Path("."), region: Optional[str] = None) -> SolidCaseConfig:
    """The region's case, from ``solid.yaml`` alone or split into field and numerics files."""
    config_region = "" if region is None or region == "region0" else region
    numerics_path = case_dir / "system" / config_region / "numerics.yaml"
    if numerics_path.is_file():
        numerics = read_yaml(numerics_path) or {}
        if "fem" not in numerics or {"thermal", "mechanical"} & numerics.keys():
            case = load_split_case(case_dir, region)
            return SolidCaseConfig.model_validate(case.model_dump())
    path = case_dir / "constant" / config_region / "solid.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"thermalSolid needs {path}")
    return cast(
        SolidCaseConfig, SolidCaseConfig.load(case_dir=case_dir, mesh_region=region or "region0")
    )
