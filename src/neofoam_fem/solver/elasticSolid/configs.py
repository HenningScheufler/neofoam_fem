"""The case files of ``elasticSolid`` and their loading."""

from pathlib import Path
from typing import Optional, cast

from neofoam.algorithms.solution_loop.config import TimeControlConfig
from neofoam.io import YAML, BaseConfig, IOStrategy

from neofoam_fem.algorithms.time_steps import TimePhase
from neofoam_fem.io.case_config import NumericsConfig, load_split_case, read_yaml
from neofoam_fem.io.field_io import FieldIO
from neofoam_fem.solid.configs import SolidCase

CASE_FILE = "solid.yaml"


@IOStrategy(YAML("system/controlDict.yaml"))
class ControlDictConfig(TimeControlConfig):  # type: ignore[misc]
    """``system/controlDict.yaml``: the case's time control (a multiRun case's
    ``participants`` are ignored). ``timeSteps`` gives different steps to the phases of a run
    (:mod:`neofoam_fem.algorithms.time_steps`); ``deltaT`` is then not used."""

    timeSteps: list[TimePhase] = []
    fieldIO: FieldIO | None = None


@IOStrategy(YAML(f"constant/{CASE_FILE}"))
class SolidCaseConfig(SolidCase, BaseConfig):  # type: ignore[misc]
    """``constant/<region>/solid.yaml``: the solid region (mesh, materials, the thermal and
    the mechanical problem with its supports, loads and contact pairs). Declared as a NeoFOAM
    config, so NeoFOAM's case tools (MCP ``list_configs``, ``config_schema``, ``save_case``,
    ``validate_case``) author it like any other solver's files."""


@IOStrategy(YAML("system/numerics.yaml"))
class FemNumericsConfig(NumericsConfig, BaseConfig, extra="allow"):  # type: ignore[misc]
    """Discretization and optional PETSc or Ginkgo settings for FEM regions."""


def case_file(case_dir: Path, region: Optional[str]) -> Path:
    return case_dir / "constant" / (region or "") / CASE_FILE


def load_case(case_dir: Path = Path("."), region: Optional[str] = None) -> SolidCase:
    """The region's :class:`SolidCase` from ``constant/<region>/solid.yaml``."""
    config_region = "" if region is None or region == "region0" else region
    numerics_path = case_dir / "system" / config_region / "numerics.yaml"
    if numerics_path.is_file():
        numerics = read_yaml(numerics_path) or {}
        if "fem" not in numerics or {"thermal", "mechanical"} & numerics.keys():
            return load_split_case(case_dir, region)
    path = case_file(case_dir, region)
    if not path.is_file():
        raise FileNotFoundError(f"elasticSolid needs {path}")
    return cast(
        SolidCaseConfig, SolidCaseConfig.load(case_dir=case_dir, mesh_region=region or "region0")
    )


def load_config(case_dir: Path, region: str | None) -> SolidCaseConfig:
    case = load_case(case_dir, region)
    return SolidCaseConfig.model_validate(case.model_dump())
