"""Run the coupled case (``neofoam_mechanics.solver``'s multiRun) and probe it every time step.

Writes ``results/probes.csv``, one row per time step after its coupling converged:

- ``tip_x``, ``tip_y``: the flap tip's displacement (the solid's dof at (0, 1));
- ``fluid_tip_x``: the x displacement of the fluid's flap patch points on the flap's top side
  (their mean x; the flap is centred at x = 0): the fluid mesh follows the solid;
- ``force_x``, ``force_y``: the force on the flap, the traction the fluid sends summed over its
  faces (per metre of depth);
- ``iterations``, ``converged``: the coupling iterations of the step (the final one included).

Run by ./Allrun (OpenFOAM sourced).
"""

import csv
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from neofoam.framework.coupling import coupling
from neofoam.framework.execution_observer import ExecutionObserver, observe

from neofoam_mechanics.solver import exit_now, run_multi_region

HERE = Path(__file__).resolve().parent
TIP = (0.0, 1.0)
COLUMNS = (
    "time",
    "tip_x",
    "tip_y",
    "fluid_tip_x",
    "force_x",
    "force_y",
    "iterations",
    "converged",
)


class FlapProbe(ExecutionObserver):
    """Records the coupling's outcome and the flap's state at every time step. Thread safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rows: dict[float, dict[str, Any]] = {}
        self._tip_dof: Any = None
        self._fluid: Any = None
        self._solid_time = 0.0

    def _row(self, t: float) -> dict[str, Any]:
        return self.rows.setdefault(round(t, 10), {"time": round(t, 10)})

    def coupling_finished(self, coupling: Any, outcome: Any) -> None:
        # on the leader's (the solid's) thread, after the step's final pass
        with self._lock:
            row = self._row(self._solid_time)
            row["iterations"], row["converged"] = outcome.iterations, outcome.converged

    def after_operation(self, op: Any, ctx: Any) -> None:
        # write_output: once per step, after the final coupling pass (overwritten per pass if
        # an op downstream of the wrapped ones runs in every pass)
        if op.operation_name != "write_output" or ctx.time is None:
            return
        with self._lock:
            row = self._row(float(ctx.time.value))
            if ctx.region == "solid":
                self._solid_time = float(ctx.time.value)
                row["tip_x"], row["tip_y"] = self._tip(ctx)
            elif ctx.region == "fluid":
                row.update(self._fluid_state(ctx))

    def _tip(self, ctx: Any) -> tuple[float, float]:
        mech = ctx.models["solid"].region.mechanical
        if self._tip_dof is None:
            x = mech.V.tabulate_dof_coordinates()[:, :2]
            self._tip_dof = int(np.argmin(np.linalg.norm(x - TIP, axis=1)))
        u = mech.u.x.array.reshape(-1, mech.gdim)[self._tip_dof]
        return float(u[0]), float(u[1])

    def _fluid_state(self, ctx: Any) -> dict[str, float]:
        geometry = coupling(ctx).geometry
        points = geometry.patch_points("flap")
        if self._fluid is None:  # the points of the flap's top side, y = 1, in both planes
            self._fluid = np.flatnonzero(points[:, 1] > points[:, 1].max() - 1e-3)
        top = self._fluid
        (port,) = [bc for bc in ctx.models["coupled_patches"] if bc.patch == "flap"]
        traction = port.send().traction
        force = (traction * geometry.face_areas("flap")[:, None]).sum(axis=0)
        depth = float(np.ptp(points[:, 2]))
        return {
            "fluid_tip_x": float(points[top, 0].mean() - TIP[0]),
            "force_x": float(force[0] / depth),
            "force_y": float(force[1] / depth),
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
            writer.writeheader()
            for t in sorted(self.rows):
                writer.writerow(self.rows[t])


def main() -> None:
    probe = FlapProbe()
    start = time.perf_counter()
    with observe(probe):
        run_multi_region(sys.argv)
    probe.write(HERE / "results" / "probes.csv")
    print(f"run.py: wall {time.perf_counter() - start:.1f} s, {len(probe.rows)} time steps")
    exit_now(0)


if __name__ == "__main__":
    main()
