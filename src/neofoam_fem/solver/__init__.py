"""NeoFOAM command entry points shared by the solid solvers."""

import importlib
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, TypeVar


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


_Result = TypeVar("_Result")


def run_command(argv: list[str], run_region: Callable[[Optional[str]], _Result]) -> _Result:
    _enter_case(argv)
    return run_region(_option(argv, "-region"))


def run_multi_region(argv: list[str]) -> Any:
    """Run NeoFOAM multiRun and return the final contexts by region."""
    _enter_case(argv)
    # the package re-exports the spec under the module's name: import the module itself
    multi_run = importlib.import_module("neofoam.solver.multiRun.multiRun")
    print("neofoam_fem: solver multiRunMechanics", flush=True)
    return multi_run.run()
