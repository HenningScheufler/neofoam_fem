"""Entry points for ``neofoam solver <name>`` (``neofoam.solvers`` group): ``run(argv)``.

``neofoam solver fenicsxSolid [-case DIR] [-region R]``
    a standalone solid case (``[R/]constant/solid.yaml``, ``system/controlDict.yaml``).
``neofoam solver multiRunMechanics [-case DIR]``
    NeoFOAM's ``multiRun`` with external region solvers (``fenicsxSolid``) resolvable in
    ``participants``; returns each region's final Context, by region.

The same commands are ``neofoam-mechanics region`` / ``neofoam-mechanics multirun``.
"""

import importlib
import os
from pathlib import Path
from typing import Any, Optional


def _option(argv: list[str], name: str) -> Optional[str]:
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
        raise SystemExit(f"{name} needs a value")
    return None


def _enter_case(argv: list[str]) -> None:
    case = _option(argv, "-case")
    if case is not None:
        os.chdir(Path(case))


def run(argv: list[str]) -> Any:
    """Run a fenicsxSolid case (``-case``, ``-region``) with NeoFOAM's time loop."""
    from neofoam_mechanics.region import run as run_region

    _enter_case(argv)
    print("neofoam_mechanics: solver fenicsxSolid", flush=True)
    return run_region(_option(argv, "-region"))


def run_multi_region(argv: list[str]) -> dict[str, Any]:
    """Run NeoFOAM's multiRun on the case (``-case``), resolving external region solvers;
    each region's final Context, by region (under ``mpirun``: this process's region only)."""
    from neofoam_mechanics import plugin

    _enter_case(argv)
    # the package re-exports the spec under the module's name: import the module itself
    multi_run: Any = importlib.import_module("neofoam.solver.multiRun.multiRun")
    plugin.install()
    multi_run.resolve_solver = plugin._wrap(multi_run.resolve_solver)
    print("neofoam_mechanics: solver multiRunMechanics", flush=True)
    contexts: dict[str, Any] = multi_run.run()
    return contexts


def exit_now(status: int = 0) -> None:
    """End the process at once, stdout and stderr flushed, without the interpreter's teardown.

    With an OpenFOAM region beside fenicsxSolid, MPI is initialized by mpi4py (dolfinx), yet
    OpenFOAM finalizes it as its objects go; a dolfinx or PETSc object freed after that aborts
    the process ("MPI_Comm_free() ... after MPI_FINALIZE"). Every result is written by then
    (each write closes its files), so a finished run ends here instead. Under ``mpirun``
    MPI is finalized first, every process at once (the launcher counts a process that
    ends without it as failed); no object is freed after it.
    """
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    mpi = sys.modules.get("mpi4py.MPI")
    if status == 0 and mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized():
        if mpi.COMM_WORLD.size > 1:
            mpi.COMM_WORLD.Barrier()
            mpi.Finalize()
    os._exit(status)


def main(argv: list[str]) -> None:
    """``python -m neofoam_mechanics.solver``: :func:`run_multi_region`, then :func:`exit_now`."""
    run_multi_region(argv)
    exit_now(0)


if __name__ == "__main__":
    import sys

    main(sys.argv)
