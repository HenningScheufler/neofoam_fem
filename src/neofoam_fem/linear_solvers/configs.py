"""FEM linear solver settings from the shared case numerics file."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from neofoam_fem.linear_solvers.ginkgo.solvers import GinkgoSettings
from neofoam_fem.linear_solvers.petsc.solvers import PetscSettings

LinearSolverSettings = PetscSettings | GinkgoSettings


class FemNumerics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thermal: LinearSolverSettings = Field(default_factory=PetscSettings)
    mechanical: LinearSolverSettings = Field(default_factory=PetscSettings)

    @classmethod
    def load(cls, case_dir: Path | None, region: str | None = None) -> "FemNumerics":
        if case_dir is None:
            return cls()
        base = case_dir / "system"
        paths = [base / "numerics.yaml"]
        if region and region != "region0":
            paths.append(base / region / "numerics.yaml")
        settings = cls()
        for path in paths:
            if not path.is_file():
                continue
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if data is None:
                continue
            if not isinstance(data, dict):
                raise ValueError(f"{path} must contain a mapping")
            section = data.get("fem")
            if section is None:
                continue
            override = cls.model_validate(section)
            settings = settings.model_copy(
                update={field: getattr(override, field) for field in override.model_fields_set}
            )
        return settings
