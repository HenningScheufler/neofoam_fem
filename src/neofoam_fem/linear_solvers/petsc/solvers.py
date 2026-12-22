from typing import Literal

from pydantic import model_validator

from neofoam_fem.linear_solvers.base import IterationControls, PetscOptions
from neofoam_fem.linear_solvers.petsc.preconditioners import Gamg


class PetscSettings(IterationControls):
    backend: Literal["petsc"] = "petsc"
    solver: Literal["cg", "gmres", "bcgs", "lu", "hypre"] | None = None
    preconditioner: Literal["jacobi", "none", "gamg", "ilu", "icc"] | Gamg | None = None

    @model_validator(mode="after")
    def check_preconditioner(self) -> "PetscSettings":
        if self.solver == "lu" and self.preconditioner:
            raise ValueError("LU does not accept an iterative preconditioner")
        if self.solver == "hypre" and self.preconditioner:
            raise ValueError("The hypre solver preset uses the BoomerAMG preconditioner")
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
        elif self.solver == "hypre":
            pc = "hypre"
            overrides = {"pc_hypre_type": "boomeramg"}
        else:
            pc = preconditioner or "gamg"
            overrides = {}
        solver = (
            "gmres" if self.solver == "hypre" else self.solver or ("gmres" if pc == "ilu" else "cg")
        )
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
