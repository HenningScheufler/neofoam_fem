"""Readers for the flow-over-heated-plate outputs (same logic as the examples' compare.py)."""

import re
from pathlib import Path

import h5py
import numpy as np
from foamlib import FoamFieldFile

from style import NATIVE, PRECICE

END = "1"
PRECICE_TUTORIAL_MEAN_WALL_T = 303.77  # preCICE tutorial README


def solid_top(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """x and T of the last written step on the plate top (y = 0), sorted by x."""
    with h5py.File(path) as f:
        root = f["VTKHDF"]
        points = root["Points"][:]
        n = len(points)
        offset = int(root["Steps/PointDataOffsets/T"][-1])
        T = root["PointData/T"][offset : offset + n]
    top = np.isclose(points[:, 1], 0.0)
    order = np.argsort(points[top, 0])
    return points[top, 0][order], T[top][order]


def solid_field(path: Path):
    """points, triangle connectivity (n, 3), T and time of the last written step."""
    with h5py.File(path) as f:
        root = f["VTKHDF"]
        points = root["Points"][:]
        conn = root["Connectivity"][:]
        offsets = root["Offsets"][:]
        n = len(points)
        offset = int(root["Steps/PointDataOffsets/T"][-1])
        T = root["PointData/T"][offset : offset + n]
        time = float(root["Steps/Values"][-1])
    sizes = np.diff(offsets)
    return points, conn, offsets, sizes, T, time


def patch_values(path: Path, patch: str) -> np.ndarray:
    value = FoamFieldFile(path).boundary_field[patch].value
    return np.atleast_1d(np.asarray(value, dtype=float))


def neon_top() -> tuple[np.ndarray, np.ndarray]:
    T = patch_values(NATIVE / "reference" / "solid" / END / "T", "top")
    x = (np.arange(len(T)) + 0.5) / len(T)  # the plate's 100 faces along x in [0, 1]
    return x, T


def mean_wall_T() -> dict[str, float]:
    return {
        "native": patch_values(NATIVE / "fluid" / END / "T", "interface").mean(),
        "precice": patch_values(PRECICE / "fluid-neofoam" / "fluid" / END / "T", "interface").mean(),
        "neon": patch_values(NATIVE / "reference" / "fluid" / END / "T", "interface").mean(),
        "reference": PRECICE_TUTORIAL_MEAN_WALL_T,
    }


def native_passes(log: Path = NATIVE / "log.multiRun") -> np.ndarray:
    """Fluid T solves (coupling passes, final pass included) per time step of the native run."""
    counts, n = [], 0
    for line in log.read_text().splitlines():
        if "Solving for T" in line:
            n += 1
        elif line.startswith("ExecutionTime"):
            counts.append(n)
            n = 0
    return np.array(counts)


def precice_iterations(path: Path = PRECICE / "solid-fenicsx" / "precice-Solid-iterations.log"):
    data = np.loadtxt(path, skiprows=1)
    return data[:, 2].astype(int)


def precice_convergence(path: Path = PRECICE / "solid-fenicsx" / "precice-Solid-convergence.log"):
    """(window, iteration, ResRel T, ResRel q) rows."""
    return np.loadtxt(path, skiprows=1)


def native_T_residuals(log: Path = NATIVE / "log.multiRun") -> list[list[float]]:
    """Initial residual of each fluid T solve, grouped per time step (a convergence proxy)."""
    steps, cur = [], []
    pat = re.compile(r"Solving for T, Initial residual = ([0-9.eE+-]+)")
    for line in log.read_text().splitlines():
        m = pat.search(line)
        if m:
            cur.append(float(m.group(1)))
        elif line.startswith("ExecutionTime"):
            steps.append(cur)
            cur = []
    return steps
