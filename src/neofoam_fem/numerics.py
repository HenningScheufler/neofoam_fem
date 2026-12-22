"""FEM linear solver settings from the shared case numerics file."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PetscOptions = dict[str, str | int | float | bool]


class IterationControls(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rtol: float = Field(1e-10, gt=0, lt=1)
    max_iterations: int = Field(2000, gt=0, le=2**31 - 1)


class Gamg(BaseModel, extra="forbid"):
    type: Literal["GAMG"]
    coarse_eq_limit: int | None = Field(None, ge=1)
    threshold: float | None = Field(None, ge=0, lt=1)
    agg_nsmooths: int | None = Field(None, ge=0)

    def options(self) -> PetscOptions:
        return {
            key: value
            for key, value in {
                "pc_gamg_coarse_eq_limit": self.coarse_eq_limit,
                "pc_gamg_threshold": self.threshold,
                "pc_gamg_agg_nsmooths": self.agg_nsmooths,
            }.items()
            if value is not None
        }


class PetscSettings(IterationControls):
    backend: Literal["petsc"] = "petsc"
    solver: Literal["cg", "gmres", "bcgs", "lu"] | None = None
    preconditioner: Literal["jacobi", "none", "gamg", "ilu", "icc"] | Gamg | None = None

    @model_validator(mode="after")
    def check_lu(self) -> "PetscSettings":
        if self.solver == "lu" and self.preconditioner:
            raise ValueError("LU does not accept an iterative preconditioner")
        return self

    def options(self, fallback: PetscOptions) -> PetscOptions:
        if self.solver == "lu":
            return dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps")
        if not self.solver and not self.preconditioner:
            options = fallback.copy()
            if "rtol" in self.model_fields_set:
                options["ksp_rtol"] = self.rtol
            if "max_iterations" in self.model_fields_set:
                options["ksp_max_it"] = self.max_iterations
            return options
        preconditioner = self.preconditioner
        if isinstance(preconditioner, Gamg):
            pc = "gamg"
            overrides = preconditioner.options()
        else:
            pc = preconditioner or "gamg"
            overrides = {}
        solver = self.solver or ("gmres" if pc == "ilu" else "cg")
        return {
            **(fallback if pc == "gamg" and fallback["pc_type"] == pc else {}),
            "ksp_type": solver,
            "ksp_norm_type": "unpreconditioned",
            "ksp_pc_side": "right" if solver in ("gmres", "bcgs") else "left",
            "pc_type": pc,
            **overrides,
            "ksp_rtol": self.rtol,
            "ksp_max_it": self.max_iterations,
            "ksp_error_if_not_converged": True,
        }


class Jacobi(BaseModel, extra="forbid"):
    type: Literal["Jacobi"]
    max_block_size: int = Field(1, ge=1, le=32)


class PgmCoarsening(BaseModel, extra="forbid"):
    max_iterations: int = Field(15, ge=1, le=2**31 - 1)
    max_unassigned_ratio: float = Field(0.05, ge=0, le=1)
    deterministic: bool = True
    skip_sorting: bool = False


class Multigrid(BaseModel, extra="forbid"):
    type: Literal["Multigrid"]
    nCellsInCoarsestLevel: int = Field(64, ge=1, le=2**31 - 1)
    max_levels: int = Field(10, ge=1, le=2**31 - 1)
    cycle: Literal["v", "w", "f"] = "v"
    smoother_iters: int = Field(1, ge=1, le=2**31 - 1)
    smoother_relax: float = Field(0.9, gt=0, lt=2)
    coarsening: PgmCoarsening = Field(default_factory=PgmCoarsening)


class GinkgoSettings(IterationControls):
    backend: Literal["ginkgo"]
    executor: Literal["reference", "omp", "cuda", "hip"] = "reference"
    device_id: int = Field(0, ge=0, le=2**31 - 1)
    solver: Literal["cg", "gmres", "bicgstab"] = "cg"
    preconditioner: Literal["jacobi", "none", "multigrid"] | Jacobi | Multigrid = "jacobi"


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
