"""The solid model of ``elasticSolid`` and its optional models, each in a module of its own."""

from .elasticSolidModel import elasticSolidModel
from .solid import SolidModel

# isort: split
# imported for their registration in elasticSolidModel, in this order
from . import adjoint, refinement, thermal_adjoint

__all__ = ["SolidModel", "adjoint", "elasticSolidModel", "refinement", "thermal_adjoint"]
