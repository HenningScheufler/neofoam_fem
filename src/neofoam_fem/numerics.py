"""FEM linear solver settings from the shared case numerics file."""

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field


class LinearSolverSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["petsc", "ginkgo"] = "petsc"
    executor: Literal["reference", "omp", "cuda", "hip"] = "reference"
    device_id: int = Field(0, ge=0, le=2**31 - 1)
    rtol: float = Field(1e-10, gt=0, lt=1)
    max_iterations: int = Field(2000, gt=0, le=2**31 - 1)
    preconditioner: Literal["jacobi", "none"] = "jacobi"


class FemNumerics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thermal: LinearSolverSettings = Field(default_factory=LinearSolverSettings)
    mechanical: LinearSolverSettings = Field(default_factory=LinearSolverSettings)

    @classmethod
    def load(cls, case_dir: Optional[Path]) -> "FemNumerics":
        if case_dir is None:
            return cls()
        path = case_dir / "system" / "numerics.yaml"
        if not path.is_file():
            return cls()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a mapping")
        return cls.model_validate(data.get("fem", {}))
