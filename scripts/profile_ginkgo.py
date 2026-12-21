"""Profile one-thread Ginkgo CSR solves across structured thermal meshes.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1.
Print one CSV row per sample. Times are milliseconds.
"""

import argparse
import csv
import os
import random
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    if os.environ.get(variable) != "1":
        raise SystemExit(f"Set {variable}=1 before launch")

import numpy as np
from petsc4py import PETSc

from neofoam_fem._ginkgo import GinkgoPC
from neofoam_fem.io import SolidCase
from neofoam_fem.numerics import GinkgoSettings
from neofoam_fem.solid import SolidRegion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--executor", choices=["reference", "omp"], default="reference")
    parser.add_argument("--coarse-rows", nargs="+", type=int, default=[64])
    parser.add_argument("--ginkgo-only", action="store_true")
    args = parser.parse_args()
    if PETSc.COMM_WORLD.size != 1:
        raise SystemExit("Run on one MPI rank")
    writer = csv.writer(sys.stdout)
    writer.writerow(
        ["cells_per_axis", "unknowns", "nnz", "solver", "sample", "total_ms", "csr_ms",
         "views_ms", "setup_ms", "apply_ms", "check_ms", "iterations", "relative_residual"]
    )
    rng = random.Random(3)
    variants = [("ginkgo", "jacobi", None)] + [
        ("ginkgo", "multigrid", coarse) for coarse in args.coarse_rows
    ]
    if not args.ginkgo_only:
        variants += [("petsc", "jacobi", None), ("petsc", "gamg", None)]
    for count in args.mesh:
        case = SolidCase.model_validate({
            "mesh": {"type": "rectangle", "cells": [count, count]},
            "thermal": {"source": 1e5, "patches": {
                "xmin": {"type": "fixedTemperature", "T": 300},
                "xmax": {"type": "fixedTemperature", "T": 400},
            }},
        })
        region = SolidRegion(case)
        region.solve()
        problem = region.thermal._problem
        A, b = problem.A, problem.b
        x, r = A.createVecRight(), b.duplicate()
        rhs_norm = b.norm()
        nnz = int(A.getInfo()["nz_used"])
        for trial in range(args.repeats + 2):
            for backend, pc, coarse in rng.sample(variants, len(variants)):
                label = f"{backend}/{pc}" if coarse is None else f"{backend}/{pc}/{coarse}"
                x.set(0)
                phases = np.zeros(5)
                start = perf_counter()
                if backend == "ginkgo":
                    preconditioner = pc if coarse is None else {
                        "type": "Multigrid", "nCellsInCoarsestLevel": coarse,
                    }
                    solver = GinkgoPC(GinkgoSettings(
                        backend="ginkgo", executor=args.executor, preconditioner=preconditioner,
                        rtol=1e-8, max_iterations=4000,
                    ), A.comm.tompi4py()).solver
                    extract = perf_counter()
                    rows, cols, values = A.getValuesCSR()
                    rows = rows.astype(np.int32, copy=False)
                    cols = cols.astype(np.int32, copy=False)
                    csr_ms = (perf_counter() - extract) * 1000
                    solver.solve(rows, cols, values, b.array_r, x.array_w, phases)
                else:
                    ksp = PETSc.KSP().create(A.comm)
                    ksp.setOperators(A)
                    ksp.setType("cg")
                    ksp.pc.setType(pc)
                    ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
                    ksp.setTolerances(rtol=1e-8, atol=0, max_it=4000)
                    ksp.setErrorIfNotConverged(True)
                    ksp.solve(b, x)
                    csr_ms = ""
                total_ms = (perf_counter() - start) * 1000
                if backend == "petsc":
                    iterations = ksp.getIterationNumber()
                    ksp.destroy()
                A.mult(x, r)
                r.axpy(-1, b)
                rel = r.norm() / rhs_norm
                if not rel <= 1e-8:
                    raise RuntimeError(f"{backend}/{pc} residual {rel}")
                if trial >= 2:
                    writer.writerow([
                        count, A.size[0], nnz, label, trial - 1, total_ms, csr_ms,
                        *(phases if backend == "ginkgo" else ["", "", "", "", iterations]), rel,
                    ])
                    sys.stdout.flush()
        region.close()


if __name__ == "__main__":
    main()
