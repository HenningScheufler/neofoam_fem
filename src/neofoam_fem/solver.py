"""Entry points for ``neofoam solver <name>`` (``neofoam.solvers`` group): ``run(argv)``.

``neofoam solver solidFEM [-case DIR] [-region R]``
    a standalone solid case (``constant/[R/]solid.yaml``, ``system/controlDict.yaml``);
    also under its former name ``fenicsxSolid``.
``neofoam solver multiRunMechanics [-case DIR]``
    NeoFOAM's ``multiRun`` (``solidFEM`` resolvable in ``participants``); returns each
    region's final Context, by region.

The same commands are ``neofoam-fem region`` / ``neofoam-fem multirun``.
"""

import importlib
import os
import sys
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
    """Run a solidFEM case (``-case``, ``-region``) with NeoFOAM's time loop."""
    from neofoam_fem.region import run as run_region  # noqa: PLC0415

    _enter_case(argv)
    print("neofoam_fem: solver solidFEM", flush=True)
    return run_region(_option(argv, "-region"))


def run_multi_region(argv: list[str]) -> Any:
    """Run NeoFOAM's multiRun on the case (``-case``); each region's final Context, by region.
    NeoFOAM's registry resolves ``solidFEM`` through this package's
    ``neofoam.region_solvers`` entry point."""
    _enter_case(argv)
    # the package re-exports the spec under the module's name: import the module itself
    multi_run = importlib.import_module("neofoam.solver.multiRun.multiRun")
    print("neofoam_fem: solver multiRunMechanics", flush=True)
    return multi_run.run()


if __name__ == "__main__":
    run_multi_region(sys.argv)
