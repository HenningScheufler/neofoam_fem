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

import numpy as np  # noqa: E402
from petsc4py import PETSc  # noqa: E402

from neofoam_fem.linear_solvers import Gamg, GinkgoSettings  # noqa: E402
from neofoam_fem.linear_solvers.ginkgo.fem import GinkgoPC  # noqa: E402
from neofoam_fem.solid.configs import SolidCase  # noqa: E402
from neofoam_fem.solid.region import SolidRegion  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--executor", choices=["reference", "omp"], default="reference")
    parser.add_argument("--coarse-rows", nargs="+", type=int, default=[64])
    parser.add_argument("--ginkgo-only", action="store_true")
    parser.add_argument("--amg-grid", action="store_true", help="Compare AMG tuning candidates")
    parser.add_argument(
        "--amg-finalists", action="store_true", help="Run the shortlisted AMG settings"
    )
    args = parser.parse_args()
    if PETSc.COMM_WORLD.size != 1:
        raise SystemExit("Run on one MPI rank")
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "cells_per_axis",
            "unknowns",
            "nnz",
            "solver",
            "sample",
            "total_ms",
            "csr_ms",
            "views_ms",
            "setup_ms",
            "apply_ms",
            "check_ms",
            "iterations",
            "relative_residual",
        ]
    )
    rng = random.Random(3)
    variants = [("ginkgo", "jacobi", "", {})] + [
        ("ginkgo", "multigrid", str(coarse), {"nCellsInCoarsestLevel": coarse})
        for coarse in args.coarse_rows
    ]
    if args.amg_grid or args.amg_finalists:
        for name, options in [
            ("coarse128-relax07", {"smoother_relax": 0.7}),
            ("coarse128-relax11", {"smoother_relax": 1.1}),
            ("coarse128-sweeps2", {"smoother_iters": 2}),
            ("coarse128-W", {"cycle": "w"}),
            ("coarse128-F", {"cycle": "f"}),
            ("coarse128-levels3", {"max_levels": 3}),
            ("coarse128-pgm4", {"coarsening": {"max_iterations": 4}}),
        ]:
            if args.amg_finalists and name != "coarse128-F":
                continue
            variants.append(
                (
                    "ginkgo",
                    "multigrid",
                    name,
                    {
                        "nCellsInCoarsestLevel": 128,
                        **options,
                    },
                )
            )
    if not args.ginkgo_only:
        variants += [("petsc", "jacobi", "", {}), ("petsc", "gamg", "", {})]
        if args.amg_grid or args.amg_finalists:
            variants += [
                ("petsc", "gamg", name, Gamg(type="GAMG", **options).options())
                for name, options in [
                    ("coarse64", {"coarse_eq_limit": 64}),
                    ("coarse256", {"coarse_eq_limit": 256}),
                    ("coarse1000", {"coarse_eq_limit": 1000}),
                    ("threshold01", {"threshold": 0.1}),
                    ("threshold02", {"threshold": 0.2}),
                    ("agg0", {"agg_nsmooths": 0}),
                    ("agg2", {"agg_nsmooths": 2}),
                ]
                if not args.amg_finalists or name == "coarse1000"
            ]
    for count in args.mesh:
        case = SolidCase.model_validate(
            {
                "mesh": {"type": "rectangle", "cells": [count, count]},
                "thermal": {
                    "source": 1e5,
                    "patches": {
                        "xmin": {"type": "fixedTemperature", "T": 300},
                        "xmax": {"type": "fixedTemperature", "T": 400},
                    },
                },
            }
        )
        region = SolidRegion(case)
        region.solve()
        problem = region.thermal._problem
        A, b = problem.A, problem.b
        x, r = A.createVecRight(), b.duplicate()
        rhs_norm = b.norm()
        nnz = int(A.getInfo()["nz_used"])
        for trial in range(args.repeats + 2):
            for backend, pc, name, options in rng.sample(variants, len(variants)):
                label = f"{backend}/{pc}" + (f"/{name}" if name else "")
                x.set(0)
                phases = np.zeros(5)
                start = perf_counter()
                if backend == "ginkgo":
                    preconditioner = {"type": "Multigrid", **options} if options else pc
                    solver = GinkgoPC(
                        GinkgoSettings(
                            backend="ginkgo",
                            executor=args.executor,
                            preconditioner=preconditioner,
                            rtol=1e-8,
                            max_iterations=4000,
                        ),
                        A.comm.tompi4py(),
                    ).solver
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
                    if options:
                        prefix = "fem_profile_"
                        ksp.setOptionsPrefix(prefix)
                        database = PETSc.Options(prefix)
                        for key, value in options.items():
                            database[key] = value
                        try:
                            ksp.setFromOptions()
                        finally:
                            for key in options:
                                del database[key]
                    if args.amg_grid or args.amg_finalists:
                        setup_start = perf_counter()
                        ksp.setUp()
                        phases[1] = (perf_counter() - setup_start) * 1000
                        apply_start = perf_counter()
                        ksp.solve(b, x)
                        phases[2] = (perf_counter() - apply_start) * 1000
                    else:
                        ksp.solve(b, x)
                    csr_ms = ""
                total_ms = (perf_counter() - start) * 1000
                if backend == "petsc":
                    phases[4] = ksp.getIterationNumber()
                    ksp.destroy()
                A.mult(x, r)
                r.axpy(-1, b)
                rel = r.norm() / rhs_norm
                if not rel <= 1e-8:
                    raise RuntimeError(f"{backend}/{pc} residual {rel}")
                if trial >= 2:
                    writer.writerow(
                        [
                            count,
                            A.size[0],
                            nnz,
                            label,
                            trial - 1,
                            total_ms,
                            csr_ms,
                            *(
                                phases
                                if backend == "ginkgo"
                                else ["", phases[1] or "", phases[2] or "", "", phases[4]]
                            ),
                            rel,
                        ]
                    )
                    sys.stdout.flush()
        region.close()


if __name__ == "__main__":
    main()
