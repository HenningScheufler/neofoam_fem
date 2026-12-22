"""The optional models of ``thermalSolid``, each in a module of its own."""

from .thermalSolidModel import thermalSolidModel

# isort: split
# imported for their registration in thermalSolidModel, in this order
from . import adjoint, refinement, thermal_adjoint

__all__ = ["adjoint", "refinement", "thermalSolidModel", "thermal_adjoint"]
