"""Compare the plate's top temperature at t = 1 s: fenicsxSolid (this case) against NeoFOAM's
own heatConductionNeoN plate (the unchanged tutorial, run once into reference/), and the
fluid's mean wall temperature of both against preCICE's reference result (303.77 K, from the
tutorial's README).

Run by ./Allrun (OpenFOAM sourced, neofoam installed)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from foamlib import FoamFieldFile

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
PRECICE_MEAN_WALL_T = 303.77
END = "1"


def solid_top(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """x and T (last step) of the fenicsxSolid points on y = 0, sorted by x."""
    with h5py.File(path) as f:
        root = f["VTKHDF"]
        points = root["Points"][:]
        n = len(points)
        offset = int(root["Steps/PointDataOffsets/T"][-1])
        T = root["PointData/T"][offset : offset + n]
    top = np.isclose(points[:, 1], 0.0)
    order = np.argsort(points[top, 0])
    return points[top, 0][order], T[top][order]


def patch_values(path: Path, patch: str) -> np.ndarray:
    """The values of ``patch`` in the OpenFOAM field file ``path``."""
    value = FoamFieldFile(path).boundary_field[patch].value
    return np.atleast_1d(np.asarray(value, dtype=float))


def run_reference() -> Path:
    """NeoFOAM's tutorial, unchanged, in reference/ (once)."""
    if (REFERENCE / "solid" / END / "T").exists():
        return REFERENCE
    shutil.rmtree(REFERENCE, ignore_errors=True)
    shutil.copytree(Path(os.environ["NEOFOAM_SRC"]) / "tutorials/flowOverHeatedPlate", REFERENCE)
    with open(REFERENCE / "log.blockMesh", "w") as log:
        for region in ("fluid", "solid"):
            shutil.rmtree(REFERENCE / region / "0", ignore_errors=True)
            shutil.copytree(REFERENCE / region / "0.orig", REFERENCE / region / "0")
            subprocess.run(["blockMesh", "-case", region], cwd=REFERENCE, stdout=log, check=True)
    with open(REFERENCE / "log.multiRun", "w") as log:
        subprocess.run(
            [sys.executable, "-m", "neofoam.solver.multiRun"],
            cwd=REFERENCE,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return REFERENCE


def main() -> None:
    reference = run_reference()
    x, T = solid_top(HERE / "solid/results/solid.vtkhdf")
    T_ref = patch_values(reference / "solid" / END / "T", "top")
    x_ref = (np.arange(len(T_ref)) + 0.5) / len(T_ref)  # the plate's 100 faces along x
    diff = np.interp(x_ref, x, T) - T_ref
    print(
        f"plate top at t = {END} s: fenicsxSolid {len(x)} points, "
        f"heatConductionNeoN {len(T_ref)} faces"
    )
    print(
        f"fenicsxSolid vs heatConductionNeoN: max |dT| = {np.max(np.abs(diff)):.3e} K, "
        f"RMS = {np.sqrt(np.mean(diff**2)):.3e} K"
    )
    mean = np.trapezoid(T, x) / (x[-1] - x[0])
    print(f"mean plate top T: fenicsxSolid {mean:.3f} K, heatConductionNeoN {T_ref.mean():.3f} K")
    fluid = patch_values(HERE / "fluid" / END / "T", "interface").mean()
    fluid_ref = patch_values(reference / "fluid" / END / "T", "interface").mean()
    print(
        f"mean fluid wall T: with fenicsxSolid {fluid:.3f} K, with heatConductionNeoN "
        f"{fluid_ref:.3f} K, preCICE reference {PRECICE_MEAN_WALL_T} K"
    )


if __name__ == "__main__":
    main()
