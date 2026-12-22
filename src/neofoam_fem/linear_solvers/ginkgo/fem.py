"""Connect a serial DOLFINx LinearProblem to the optional Ginkgo CSR bridge."""

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from neofoam_fem.linear_solvers.ginkgo.preconditioners import Jacobi, Multigrid
from neofoam_fem.linear_solvers.ginkgo.solvers import GinkgoSettings


class GinkgoPC:
    def __init__(self, settings: GinkgoSettings, comm: MPI.Comm) -> None:
        if comm.size != 1:
            raise ValueError("The FEM Ginkgo backend requires a single-rank mesh communicator")
        if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
            raise ValueError("The FEM Ginkgo backend requires real double-precision PETSc")
        try:
            from _neofoam_fem_ginkgo import (  # type: ignore[import-not-found]  # noqa: PLC0415
                Solver,
            )
        except ImportError as exc:
            raise RuntimeError(
                "The FEM Ginkgo backend requires the optional native/ginkgo bridge"
            ) from exc
        pc = settings.preconditioner
        mg = pc if isinstance(pc, Multigrid) else Multigrid(type="Multigrid")
        self.solver = Solver(
            settings.executor,
            settings.device_id,
            settings.rtol,
            settings.max_iterations,
            settings.solver,
            pc if isinstance(pc, str) else pc.type.lower(),
            mg.nCellsInCoarsestLevel,
            pc.max_block_size if isinstance(pc, Jacobi) else 1,
            mg.max_levels,
            mg.cycle,
            mg.smoother_iters,
            mg.smoother_relax,
            mg.coarsening.max_iterations,
            mg.coarsening.max_unassigned_ratio,
            mg.coarsening.deterministic,
            mg.coarsening.skip_sorting,
        )

    def apply(self, pc: PETSc.PC, rhs: PETSc.Vec, solution: PETSc.Vec) -> None:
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
