"""Compare the preCICE-coupled run (this case) at t = 1 s with the native one,
../flow_over_heated_plate (fenicsxSolid in NeoFOAM's coupling loop, and NeoFOAM's own
heatConductionNeoN plate in its reference/), and with preCICE's reference result (303.77 K):
the mean fluid wall temperature, the plate's top temperature, the fluid's coupling passes per
time step (its T solves; the native loop runs one final pass more after convergence) and the
runtime.

Run by ./Allrun after both participants ended; the native numbers need ../flow_over_heated_plate
run (its ./Allrun)."""

import importlib.util
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "flow_over_heated_plate"
# the native case's compare.py, for its readers
_spec = importlib.util.spec_from_file_location("native_compare", NATIVE / "compare.py")
assert _spec is not None and _spec.loader is not None
native_compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(native_compare)
END, PRECICE_MEAN_WALL_T = native_compare.END, native_compare.PRECICE_MEAN_WALL_T
patch_values, solid_top = native_compare.patch_values, native_compare.solid_top

STEPS = 100  # 1 s in steps of 0.01 s


def passes_per_step(log: Path) -> float:
    """The fluid's T solves per time step: its passes of the coupling loop."""
    return log.read_text().count("Solving for T") / STEPS


def precice_iterations(log: Path) -> list[int]:
    """preCICE's iterations of each time window, from a participant's log."""
    iterations, last = [], 0
    for line in log.read_text().splitlines():
        found = re.search(r"\bit (\d+) \(min", line)
        if found:
            last = int(found.group(1))
        elif "Time window completed" in line:
            iterations.append(last)
    return iterations


def main() -> None:
    fluid = patch_values(HERE / "fluid-neofoam" / "fluid" / END / "T", "interface").mean()
    native = patch_values(NATIVE / "fluid" / END / "T", "interface").mean()
    reference = patch_values(NATIVE / "reference" / "fluid" / END / "T", "interface").mean()
    print(
        f"mean fluid wall T at t = {END} s: preCICE-coupled {fluid:.3f} K, native fenicsxSolid "
        f"{native:.3f} K, native heatConductionNeoN {reference:.3f} K, preCICE reference "
        f"{PRECICE_MEAN_WALL_T} K"
    )
    x, T = solid_top(HERE / "solid-fenicsx" / "solid" / "results" / "solid.vtkhdf")
    x_native, T_native = solid_top(NATIVE / "solid" / "results" / "solid.vtkhdf")
    diff = T - np.interp(x, x_native, T_native)
    mean = np.trapezoid(T, x) / (x[-1] - x[0])
    mean_native = np.trapezoid(T_native, x_native) / (x_native[-1] - x_native[0])
    print(
        f"mean plate top T: preCICE-coupled {mean:.3f} K, native {mean_native:.3f} K; "
        f"preCICE - native: max |dT| = {np.max(np.abs(diff)):.3e} K"
    )
    iterations = precice_iterations(HERE / "log.solid")
    print(
        f"fluid passes per time step: preCICE {passes_per_step(HERE / 'log.fluid'):.2f} "
        f"(preCICE: {np.mean(iterations):.2f} iterations per window over {len(iterations)}, "
        f"at most {max(iterations)}), native {passes_per_step(NATIVE / 'log.multiRun'):.2f}"
    )
    print(f"runtime: preCICE {(HERE / 'log.runtime').read_text().strip().split('=')[1]} s")


if __name__ == "__main__":
    main()
