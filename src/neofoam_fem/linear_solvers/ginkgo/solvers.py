from typing import Literal

from pydantic import Field

from neofoam_fem.linear_solvers.base import IterationControls
from neofoam_fem.linear_solvers.ginkgo.preconditioners import Jacobi, Multigrid


class GinkgoSettings(IterationControls):
    backend: Literal["ginkgo"]
    executor: Literal["reference", "omp", "cuda", "hip"] = "reference"
    device_id: int = Field(0, ge=0, le=2**31 - 1)
    solver: Literal["cg", "gmres", "bicgstab"] = "cg"
    preconditioner: Literal["jacobi", "none", "multigrid"] | Jacobi | Multigrid = "jacobi"
