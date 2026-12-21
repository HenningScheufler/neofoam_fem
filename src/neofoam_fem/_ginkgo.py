"""Connect a serial DOLFINx LinearProblem to the optional Ginkgo CSR bridge."""

import numpy as np
from petsc4py import PETSc

from neofoam_fem.numerics import LinearSolverSettings


class GinkgoPC:
    def __init__(self, settings: LinearSolverSettings, comm) -> None:
        if comm.size != 1:
            raise ValueError("The FEM Ginkgo backend requires a single-rank mesh communicator")
        if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
            raise ValueError("The FEM Ginkgo backend requires real double-precision PETSc")
        try:
            from _neofoam_fem_ginkgo import Solver
        except ImportError as exc:
            raise RuntimeError(
                "The FEM Ginkgo backend requires the optional native/ginkgo bridge"
            ) from exc
        self.solver = Solver(
            settings.executor, settings.device_id, settings.rtol,
            settings.max_iterations, settings.preconditioner == "jacobi",
        )

    def apply(self, pc, rhs, solution) -> None:
        matrix, _ = pc.getOperators()
        rows, cols, values = matrix.getValuesCSR()
        if max(matrix.getSize()[0], len(values)) > np.iinfo(np.int32).max:
            raise ValueError("The FEM Ginkgo backend requires CSR indices that fit in int32")
        self.solver.solve(
            rows.astype(np.int32, copy=False),
            cols.astype(np.int32, copy=False),
            values,
            rhs.array_r,
            solution.array_w,
        )
