"""FEM linear solver configuration shared by the case loaders."""

from .base import PetscOptions
from .configs import FemNumerics, LinearSolverSettings
from .ginkgo.solvers import GinkgoSettings
from .petsc.preconditioners import Gamg
from .petsc.solvers import PetscSettings

__all__ = [
    "FemNumerics",
    "Gamg",
    "GinkgoSettings",
    "LinearSolverSettings",
    "PetscOptions",
    "PetscSettings",
]
