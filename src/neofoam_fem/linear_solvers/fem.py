"""A DOLFINx linear problem with the backend of its settings, PETSc or Ginkgo."""

import math
from typing import Any, Optional, cast

from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem, apply_lifting, assemble_vector, assign, set_bc

from neofoam_fem.linear_solvers.base import PetscOptions
from neofoam_fem.linear_solvers.configs import LinearSolverSettings

_COUNTER = iter(range(1_000_000))


class StepProblem(LinearProblem):
    """A linear problem solved step after step. The matrix and its factorisation (or
    preconditioner) are kept as long as ``key``, all that the matrix depends on, stays the same;
    round-off in the time step does not count. ``None`` assembles every time."""

    _key: Optional[float] = None

    def solve(self, key: Optional[float] = None) -> Any:
        if key is None or self._key is None or not math.isclose(key, self._key, rel_tol=1e-9):
            self._key = key
            return super().solve()
        from petsc4py import PETSc  # noqa: PLC0415

        with self.b.localForm() as b:
            b.set(0.0)
        # DOLFINx's dispatcher omits the PETSc Vec overload from its annotations.
        assemble_vector(self.b, cast(fem.Form, self.L))  # type: ignore[arg-type]
        apply_lifting(self.b, [cast(fem.Form, self.a)], bcs=[self.bcs])
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
        set_bc(self.b, self.bcs)
        self.solver.solve(self.b, self.x)
        self.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)  # type: ignore[arg-type]
        # The runtime dispatcher also accepts a vector as its first argument.
        assign(self.x, self.u)  # type: ignore[arg-type]
        return self.u


def linear_problem(
    a: Any,
    L: Any,
    bcs: list[Any],
    u: fem.Function,
    name: str,
    petsc_options: PetscOptions,
    settings: LinearSolverSettings,
) -> StepProblem:
    prefix = f"nfm_{name}_{next(_COUNTER)}_"
    if settings.backend == "petsc":
        return StepProblem(
            a,
            L,
            bcs=bcs,
            u=u,
            petsc_options_prefix=prefix,
            petsc_options=settings.options(petsc_options),
        )

    from neofoam_fem.linear_solvers.ginkgo.fem import GinkgoPC  # noqa: PLC0415

    context = GinkgoPC(settings, u.function_space.mesh.comm)
    problem = StepProblem(
        a,
        L,
        bcs=bcs,
        u=u,
        kind="aij",
        petsc_options_prefix=prefix,
        petsc_options={"ksp_type": "preonly", "ksp_error_if_not_converged": True},
    )
    problem.solver.setType("preonly")
    pc = problem.solver.getPC()
    pc.setType("python")
    pc.setPythonContext(context)
    return problem
