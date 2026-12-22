"""Compare the plate's top temperature at t = 1 s: elasticSolid (this case) against NeoFOAM's
own heatConductionNeoN plate (the unchanged tutorial, run once into reference/: its fluid is
incompressibleFluid, coupled Dirichlet-Neumann) and the mean wall temperature of preCICE's
reference result (303.77 K, from the tutorial's README).

Run by ./Allrun (OpenFOAM sourced, neofoam installed)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from foamlib import FoamFile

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


def reference_top_temperature(case: Path) -> tuple[np.ndarray, np.ndarray]:
    """x of the face centres and T (t = 1 s) of the reference plate's patch top, sorted by x."""
    mesh = case / "constant/solid/polyMesh"
    points = np.asarray(FoamFile(mesh / "points")[None])
    faces = FoamFile(mesh / "faces")[None]
    top = FoamFile(mesh / "boundary")[None]
    top = dict(top)["top"] if not isinstance(top, dict) else top["top"]
    start, n = int(top["startFace"]), int(top["nFaces"])
    x = np.array([points[list(face)].mean(axis=0)[0] for face in faces[start : start + n]])
    T = np.asarray(FoamFile(case / "1/solid/T")["boundaryField"]["top"]["value"], dtype=float)
    order = np.argsort(x)
    return x[order], np.broadcast_to(T, x.shape)[order]


def run_reference() -> Path:
    if (REFERENCE / "1/solid/T").exists():
        return REFERENCE
    shutil.rmtree(REFERENCE, ignore_errors=True)
    shutil.copytree(Path(os.environ["NEOFOAM_SRC"]) / "tutorials/flowOverHeatedPlate", REFERENCE)
    shutil.copytree(REFERENCE / "0.orig", REFERENCE / "0")
    for region in ("fluid", "solid"):
        with open(REFERENCE / f"log.blockMesh.{region}", "w") as log:
            subprocess.run(["blockMesh", "-region", region], cwd=REFERENCE, stdout=log, check=True)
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
    fluid = next(
        line.split(":")[1].strip()
        for line in (HERE / "system/controlDict.yaml").read_text().splitlines()
        if line.strip().startswith("fluid:")
    )
    x, T = top_temperature(HERE / "results/solid/solid.vtkhdf")
    x_ref, T_ref = reference_top_temperature(run_reference())
    diff = T - np.interp(x, x_ref, T_ref)
    print(f"fluid region: {fluid}; plate top at t = 1 s, {len(x)} points")
    print(
        f"elasticSolid vs NeoFOAM heatConductionNeoN: max |dT| = {np.max(np.abs(diff)):.3e} K, "
        f"RMS = {np.sqrt(np.mean(diff**2)):.3e} K"
    )
    mean = np.trapezoid(T, x) / (x[-1] - x[0])
    print(
        f"mean wall T: elasticSolid {mean:.3f} K, heatConductionNeoN {np.mean(T_ref):.3f} K, "
        f"preCICE reference {PRECICE_MEAN_WALL_T} K"
    )


if __name__ == "__main__":
    main()
