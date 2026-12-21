"""Imported by neofoam through the ``neofoam.plugins`` entry point (and by
:func:`neofoam_fem.solver.run_multi_region`): makes NeoFOAM's solver registry resolve
region solvers of external packages.

NeoFOAM's ``neofoam.framework.solver.registry.resolve_solver`` (which ``multiRun`` uses for
``regionSolvers`` in ``system/controlDict.yaml``) only imports ``neofoam.solver.<name>``.
:func:`install` wraps it so that a name it does not know is looked up in the
``neofoam.region_solvers`` entry point group (``name = "module:SolverSpec"``); built-in names
keep precedence. ``docs/neofoam-region-solvers.patch`` is the same change for NeoFOAM itself.
"""

import sys
from importlib import metadata
from typing import Any, Callable

REGION_SOLVER_GROUP = "neofoam.region_solvers"

__all__ = ["REGION_SOLVER_GROUP", "install", "region_solver_names", "resolve_solver"]


def region_solver_names() -> list[str]:
    """Names of the region solvers installed packages contribute."""
    return sorted(ep.name for ep in metadata.entry_points(group=REGION_SOLVER_GROUP))


def _from_entry_points(name: str) -> Any:
    for ep in metadata.entry_points(group=REGION_SOLVER_GROUP):
        if ep.name == name:
            return ep.load()
    return None


def _wrap(builtin: Callable[[str], Any]) -> Callable[[str], Any]:
    if getattr(builtin, "_neofoam_fem", False):
        return builtin

    def resolve_solver(name: str) -> Any:
        try:
            return builtin(name)
        except ValueError:
            spec = _from_entry_points(name)
            if spec is None:
                raise
            return spec

    resolve_solver._neofoam_fem = True  # type: ignore[attr-defined]
    resolve_solver.__doc__ = builtin.__doc__
    return resolve_solver


def resolve_solver(name: str) -> Any:
    """A built-in solver spec, else one from the ``neofoam.region_solvers`` entry points."""
    from neofoam.framework.solver import registry  # noqa: PLC0415

    return _wrap(registry.resolve_solver)(name)


def install() -> None:
    """Wrap the registry's ``resolve_solver`` (and the binding multiRun imported, if loaded)."""
    from neofoam.framework.solver import registry  # noqa: PLC0415

    registry.resolve_solver = _wrap(registry.resolve_solver)
    builtin_names = registry.list_solver_names
    if not getattr(builtin_names, "_neofoam_fem", False):

        def list_solver_names() -> list[str]:
            return sorted(set(builtin_names()) | set(region_solver_names()))

        list_solver_names._neofoam_fem = True  # type: ignore[attr-defined]
        registry.list_solver_names = list_solver_names
    multi_run = sys.modules.get("neofoam.solver.multiRun.multiRun")
    if multi_run is not None:
        resolve = getattr(multi_run, "resolve_solver")
        setattr(multi_run, "resolve_solver", _wrap(resolve))


try:  # neofoam imports this module as a plugin: install on import
    install()
    # the solid's postProcess sources, so post_catalog (NeoFOAM's MCP) lists them
    from neofoam_fem import postprocess as _postprocess  # noqa: F401
except ImportError:  # neofoam not installed: the solid solver works without it
    pass
