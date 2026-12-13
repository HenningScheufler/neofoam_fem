"""Run the composite slab of ``test_region_coupling`` in the working directory; print what the
test checks as a JSON line prefixed ``#RESULT``.

A subprocess: OpenFOAM (heatConductionNeoN) finalizes MPI as its objects go, although mpi4py
(dolfinx) initialized it, and a dolfinx object freed afterwards aborts the process. So the
worker ends with ``os._exit`` once its result is out.
"""

import json
import os
import sys
import threading
from typing import Any

import numpy as np
from neofoam.framework.coupling import coupling
from neofoam.framework.execution_observer import ExecutionObserver, observe

from neofoam_mechanics.solver import run_multi_region


class Outcomes(ExecutionObserver):
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.converged: list[bool] = []

    def coupling_finished(self, coupling: Any, outcome: Any) -> None:
        with self.lock:
            self.converged.append(bool(outcome.converged))


def main() -> dict[str, Any]:
    observer = Outcomes()
    with observe(observer):
        contexts = run_multi_region(["neofoam"])
    left, right = contexts["left"], contexts["right"]
    solid = right.models["solid"].region
    return {
        "solid_x": solid.thermal.V.tabulate_dof_coordinates()[:, 0].tolist(),
        "solid_T": solid.thermal.T.x.array.tolist(),
        "solid_heat_flow": solid.thermal.heat_flow("xmin"),
        "left_x": np.asarray(coupling(left).geometry.cell_centres())[:, 0].tolist(),
        "left_T": np.asarray(left.fields["T"].internal_vector().copy_to_host()).tolist(),
        "converged": observer.converged,
    }


if __name__ == "__main__":
    print("#RESULT " + json.dumps(main()), flush=True)
    sys.stderr.flush()
    os._exit(0)
