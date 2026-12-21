from . import thermalSolid as _entry_point
from .solver_spec import thermalSolid

main = _entry_point.main
run = _entry_point.run

__all__ = ["thermalSolid", "main", "run"]
