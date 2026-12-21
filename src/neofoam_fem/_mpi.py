"""dolfinx and PETSc in NeoFOAM's process lifecycle: they end at exit before MPI is finalized."""

import gc
import sys
import traceback
import weakref
from functools import cache

from neofoam.framework.context import Context

_CONTEXTS: list["weakref.ref[Context]"] = []


def start(_argv: list[str]) -> None:
    """Start MPI before the case's first OpenFOAM argList, which would else finalize it."""
    _register()


def release_at_exit(ctx: Context) -> None:
    """Release the dolfinx objects of ``ctx`` before MPI is finalized, if it still lives then."""
    _CONTEXTS.append(weakref.ref(ctx))


def abort_if_parallel() -> None:
    """Print the current exception and end every process, if there are several."""
    from mpi4py import MPI  # noqa: PLC0415

    if MPI.COMM_WORLD.size > 1:
        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)


@cache
def _register() -> None:
    """Register the end of dolfinx and PETSc after MPI, once per process."""
    # imported on the first run, not with the solver: authoring a case (NeoFOAM's MCP) works
    # with a NeoFOAM that has no process lifecycle yet
    from neofoam.lifecycle import register  # noqa: PLC0415
    from neofoam.mpi import initialize  # noqa: PLC0415

    initialize()
    register("dolfinx and PETSc", teardown=_end)


def _end() -> None:
    """Release the living solids, then finalize PETSc."""
    from petsc4py import PETSc  # with dolfinx, imported by a solid only  # noqa: PLC0415

    # a dolfinx object frees its communicator as it goes, PETSc its own in its finalize:
    # either aborts the process after MPI's
    for reference in _CONTEXTS:
        ctx = reference()
        if ctx is not None:
            ctx.fields.clear()
            ctx.models.clear()
    gc.collect()
    PETSc._finalize()  # type: ignore[no-untyped-call]
