"""Compare the plate's top temperature at t = 1 s: fenicsxSolid (this case) against NeoFOAM's
own heatConduction plate (the unchanged tutorial, run once into reference/) and the mean wall
temperature of preCICE's reference result (303.77 K, from the tutorial's README).

Run by ./Allrun (OpenFOAM sourced, neofoam installed)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
PRECICE_MEAN_WALL_T = 303.77


def top_temperature(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """x and T (last step) of the points on y = 0, sorted by x."""
    with h5py.File(path) as f:
        root = f["VTKHDF"]
        points = root["Points"][:]
        n = len(points)
        offset = int(root["Steps/PointDataOffsets/T"][-1])
        T = root["PointData/T"][offset : offset + n]
    top = np.isclose(points[:, 1], 0.0)
    order = np.argsort(points[top, 0])
    return points[top, 0][order], T[top][order]


def run_reference(fluid: str) -> Path:
    result = REFERENCE / "results/solid/T.vtkhdf"
    if result.exists():
        return result
    shutil.rmtree(REFERENCE, ignore_errors=True)
    shutil.copytree(Path(os.environ["NEOFOAM_SRC"]) / "tutorials/flowOverHeatedPlate", REFERENCE)
    control = REFERENCE / "system/controlDict.yaml"
    control.write_text(control.read_text().replace("fluid: incompressibleFluidNeoN", f"fluid: {fluid}"))
    py = [sys.executable, "-c", "from pathlib import Path; from neofoam.solver.heatConductionNeoN"
          ".configs import write_foam_control_dict; write_foam_control_dict(Path('.'))"]
    subprocess.run(py, cwd=REFERENCE, check=True)
    with open(REFERENCE / "log.blockMesh", "w") as log:
        subprocess.run(["blockMesh", "-region", "fluid"], cwd=REFERENCE, stdout=log, check=True)
    with open(REFERENCE / "log.multiRun", "w") as log:
        subprocess.run([sys.executable, "-m", "neofoam.solver.multiRun"], cwd=REFERENCE,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return result


def main() -> None:
    fluid = next(
        line.split(":")[1].strip()
        for line in (HERE / "system/controlDict.yaml").read_text().splitlines()
        if line.strip().startswith("fluid:")
    )
    x, T = top_temperature(HERE / "results/solid/solid.vtkhdf")
    x_ref, T_ref = top_temperature(run_reference(fluid))
    diff = T - np.interp(x, x_ref, T_ref)
    print(f"fluid region: {fluid}; plate top at t = 1 s, {len(x)} points")
    print(f"fenicsxSolid vs NeoFOAM heatConduction: max |dT| = {np.max(np.abs(diff)):.3e} K, "
          f"RMS = {np.sqrt(np.mean(diff**2)):.3e} K")
    mean = np.trapezoid(T, x) / (x[-1] - x[0])
    mean_ref = np.trapezoid(T_ref, x_ref) / (x_ref[-1] - x_ref[0])
    print(f"mean wall T: fenicsxSolid {mean:.3f} K, heatConduction {mean_ref:.3f} K, "
          f"preCICE reference {PRECICE_MEAN_WALL_T} K")


if __name__ == "__main__":
    main()
