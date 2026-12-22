"""Compare the opt-in FEM backend with PETSc on the same assembled problems."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from neofoam_fem.solid.configs import SolidCase  # noqa: E402
from neofoam_fem.solid.region import SolidRegion  # noqa: E402


@pytest.mark.parametrize(
    "options",
    [
        "backend: ginkgo",
        "backend: ginkgo, executor: omp",
        "backend: ginkgo, solver: gmres, "
        "preconditioner: {type: Multigrid, nCellsInCoarsestLevel: 8}",
        "backend: ginkgo, solver: bicgstab, preconditioner: {type: Jacobi, max_block_size: 2}",
        "backend: ginkgo, solver: cg, preconditioner: {type: Multigrid, "
        "nCellsInCoarsestLevel: 8, cycle: f, max_levels: 3, smoother_iters: 2, "
        "smoother_relax: 0.8, coarsening: {max_iterations: 4}}",
        "backend: petsc, solver: cg, preconditioner: gamg",
        "backend: petsc, solver: cg, preconditioner: {type: GAMG, coarse_eq_limit: 64, "
        "threshold: 0.05, agg_nsmooths: 1}",
        "backend: petsc, solver: gmres, preconditioner: jacobi",
        "backend: petsc, solver: bcgs, preconditioner: none",
        "backend: petsc, preconditioner: ilu",
        "backend: petsc, preconditioner: icc",
        "backend: petsc, solver: hypre",
    ],
)
def test_matches_default_lu(tmp_path, options):
    if "solver: hypre" in options:
        from petsc4py import PETSc  # noqa: PLC0415

        if not PETSc.Sys.hasExternalPackage("hypre"):
            pytest.skip("PETSc was built without HYPRE")
    if "ginkgo" in options:
        bridge = pytest.importorskip("_neofoam_fem_ginkgo")
    if "executor: omp" in options:
        try:
            bridge.Solver("omp", 0, 1e-10, 2000, "cg", "jacobi", 64, 1)
        except RuntimeError as exc:
            if "executor or device unavailable" not in str(exc):
                raise
            pytest.skip("Ginkgo was built without OpenMP")
    case = SolidCase.model_validate(
        {
            "mesh": {"type": "rectangle", "lengths": [0.2, 0.1], "cells": [8, 4]},
            "thermal": {
                "patches": {
                    "xmin": {"type": "fixedTemperature", "T": 300},
                    "xmax": {"type": "fixedTemperature", "T": 400},
                }
            },
            "mechanical": {
                "patches": {
                    "xmin": {"type": "fixed"},
                    "xmax": {"type": "traction", "value": [1e6, 0]},
                }
            },
        }
    )
    petsc = SolidRegion(case, case_dir=tmp_path)
    petsc.solve()

    system = tmp_path / "system"
    system.mkdir()
    (system / "numerics.yaml").write_text(
        f"fem:\n  thermal: {{{options}}}\n  mechanical: {{{options}}}\n"
    )
    candidate = SolidRegion(case, case_dir=tmp_path)
    candidate.solve()

    np.testing.assert_allclose(candidate.thermal.T.x.array, petsc.thermal.T.x.array, rtol=1e-8)
    np.testing.assert_allclose(
        candidate.mechanical.u.x.array, petsc.mechanical.u.x.array, rtol=1e-7, atol=1e-11
    )
