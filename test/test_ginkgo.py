"""Compare the opt-in FEM backend with PETSc on the same assembled problems."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from neofoam_fem.io import SolidCase  # noqa: E402
from neofoam_fem.solid import SolidRegion  # noqa: E402


@pytest.mark.parametrize("executor", ["reference", "omp"])
def test_ginkgo_matches_petsc(tmp_path, executor):
    bridge = pytest.importorskip("_neofoam_fem_ginkgo")
    if executor == "omp":
        try:
            bridge.Solver("omp", 0, 1e-10, 2000, True)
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
        f"fem:\n  thermal: {{backend: ginkgo, executor: {executor}}}\n"
        f"  mechanical: {{backend: ginkgo, executor: {executor}}}\n"
    )
    ginkgo = SolidRegion(case, case_dir=tmp_path)
    ginkgo.solve()

    np.testing.assert_allclose(ginkgo.thermal.T.x.array, petsc.thermal.T.x.array, rtol=1e-8)
    np.testing.assert_allclose(
        ginkgo.mechanical.u.x.array, petsc.mechanical.u.x.array, rtol=1e-7, atol=1e-11
    )
