from .thermalSolid import main, run

# isort: split
# after the module of the same name, so ``thermalSolid`` is the spec
from .solver_spec import thermalSolid

__all__ = ["main", "run", "thermalSolid"]
