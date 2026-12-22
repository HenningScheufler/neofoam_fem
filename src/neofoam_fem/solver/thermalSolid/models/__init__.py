"""The optional models of ``thermalSolid``, each in a module of its own."""

from .thermalSolidModel import thermalSolidModel

# isort: split
# imported for its registration in thermalSolidModel
from . import thermal_adjoint

__all__ = ["thermalSolidModel", "thermal_adjoint"]
