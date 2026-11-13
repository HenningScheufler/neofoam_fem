"""Run the coupled case (``neofoam_mechanics.solver``'s multiRun) and probe it every time step.

Writes ``results/probes.csv``, one row per time step after its coupling converged:

- ``tip_x``, ``tip_y``: the flap tip's displacement (the solid's dof at (0, 1), from the
  process that owns it);
- ``fluid_tip_x``: the x displacement of the fluid's flap patch points on the flap's top side
  (their mean x; the flap is centred at x = 0): the fluid mesh follows the solid;
- ``force_x``, ``force_y``: the force on the flap, the traction the fluid sends summed over its
  faces (per metre of depth);
- ``iterations``, ``converged``: the coupling iterations of the step (the final one included).

Run by ./Allrun (OpenFOAM sourced). Under ``mpirun`` (``processes`` in
``system/controlDict.yaml``) every process probes its part: rank 0 gathers the parts, sums
the force and takes the mean over the top side's points, a point that processes share once
(by its coordinates).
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
                tip = self._tip(ctx)
                if tip is not None:  # the process that owns the tip's dof
                    row["tip_x"], row["tip_y"] = tip
            elif ctx.region == "fluid":
                row.update(self._fluid_state(ctx))

    def _tip(self, ctx: Any) -> tuple[float, float] | None:
        """The tip's displacement on the process that owns its dof, else ``None``."""
        mech = ctx.models["solid"].region.mechanical
        if self._tip_dof is None:
            owned = mech.V.dofmap.index_map.size_local
            x = mech.V.tabulate_dof_coordinates()[:owned, :2]
            distance = np.linalg.norm(x - TIP, axis=1)
            nearest = int(np.argmin(distance)) if owned else -1
            self._tip_dof = nearest if owned and distance[nearest] < 1e-9 else -1
        if self._tip_dof < 0:
            return None
        u = mech.u.x.array.reshape(-1, mech.gdim)[self._tip_dof]
        return float(u[0]), float(u[1])

    def _fluid_state(self, ctx: Any) -> dict[str, float]:
        geometry = coupling(ctx).geometry
        points = geometry.patch_points("flap")
        if self._fluid is None:  # the points of the flap's top side, y = 1, in both planes
            self._fluid = np.flatnonzero(points[:, 1] > TIP[1] - 1e-3)
        (port,) = [bc for bc in ctx.models["coupled_patches"] if bc.patch == "flap"]
        traction = port.send().traction
        force = (traction * geometry.face_areas("flap")[:, None]).sum(axis=0)
        # the depth: the mesh's one cell, the same on every process
        depth = float(np.ptp(points[:, 2])) if len(points) else 0.0
        return {"top": points[self._fluid], "force": force, "depth": depth}

    def gathered(self) -> dict[float, dict[str, Any]] | None:
        """Every process's rows merged, on rank 0 (``None`` on the others)."""
        parts = [self.rows]
        if "mpi4py" in sys.modules:
            from mpi4py import MPI

            if MPI.COMM_WORLD.size > 1:
                parts = MPI.COMM_WORLD.gather(self.rows, root=0)
                if parts is None:
                    return None
        rows: dict[float, dict[str, Any]] = {}
        for part in parts:
            for t, row in part.items():
                merged = rows.setdefault(t, {"time": t, "top": [], "force": [], "depth": 0.0})
                for key, value in row.items():
                    if key in ("top", "force"):
                        merged[key].append(value)
                    elif key == "depth":
                        merged[key] = max(merged[key], value)
                    else:
                        merged[key] = value
        for row in rows.values():
            top, force, depth = row.pop("top"), row.pop("force"), row.pop("depth")
            if top:
                points = np.unique(np.concatenate(top).round(12), axis=0)
                force = np.sum(force, axis=0)
                row["fluid_tip_x"] = float(points[:, 0].mean() - TIP[0])
                row["force_x"], row["force_y"] = float(force[0] / depth), float(force[1] / depth)
        return rows

    def write(self, path: Path) -> bool:
        """Write the merged rows on rank 0; whether this process wrote them."""
        rows = self.gathered()
        if rows is None:
            return False
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
            writer.writeheader()
            for t in sorted(rows):
                writer.writerow(rows[t])
        self.rows = rows
        return True


def main() -> None:
    probe = FlapProbe()
    start = time.perf_counter()
    with observe(probe):
        run_multi_region(sys.argv)
    if probe.write(HERE / "results" / "probes.csv"):
        print(f"run.py: wall {time.perf_counter() - start:.1f} s, {len(probe.rows)} time steps")
    exit_now(0)


if __name__ == "__main__":
    main()
