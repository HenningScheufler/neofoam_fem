"""Figures and numbers of the perpendicular flap (figures/*.png), run by ./Allrun.

- ``tip_displacement.png``: the flap tip's x displacement over time (results/probes.csv),
  the fluid mesh's flap top beside it, with the reference values: preCICE's OpenFOAM +
  FEniCS watchpoint at t = 0.25, 0.5, 0.75, 1 s and the first peak of NeoFOAM feat/fsi's
  C++ coupling (both from feat/fsi's tutorials/perpendicularFlap README and test);
- ``coupling_iterations.png``: the coupling iterations per time step (the final one
  included), and those of the comparison runs in results/variants/*/probes.csv if present
  (compare_acceleration.py);
- ``coupling_iterations_strong.png``: the same for the strongly coupled variants
  (results/variants/strong-*, the flap as dense as the fluid), if present;
- ``flow_<t>.png``: the velocity magnitude on the moving fluid mesh around the deformed flap.
"""

import csv
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from foamlib import FoamFieldFile, FoamFile  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
# preCICE perpendicular-flap reference-results, openfoam-fenics-v2404 (feat/fsi's test)
PRECICE = {0.25: 0.0715, 0.5: 0.1654, 0.75: 0.1986, 1.0: 0.1452}
# NeoFOAM feat/fsi (C++ bindings, linearElasticity): the first peak, README
FEAT_FSI_PEAK = (0.75, 0.195)
SNAPSHOTS = ("0.7", "1.5")

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def _style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)


def read_probes(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(path.open()))
    columns = {}
    for name in rows[0]:
        if name == "converged":
            columns[name] = np.array([r[name] == "True" for r in rows])
        else:
            columns[name] = np.array([float(r[name]) if r[name] else np.nan for r in rows])
    return columns


def tip_figure(probes: dict[str, np.ndarray], variants: dict[str, dict[str, np.ndarray]]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    _style(ax)
    ax.plot(probes["time"], probes["tip_x"], color=SERIES[0], lw=2, label="this case (IQN-ILS)")
    if "aitken" in variants:
        a = variants["aitken"]
        ax.plot(a["time"], a["tip_x"], color=SERIES[1], lw=1.2, ls="--", label="Aitken")
    ax.plot(
        list(PRECICE),
        list(PRECICE.values()),
        "o",
        ms=8,
        mfc="white",
        mec=INK,
        mew=1.5,
        label="preCICE OpenFOAM + FEniCS",
    )
    ax.plot(*FEAT_FSI_PEAK, "s", ms=8, color=SERIES[2], label="NeoFOAM feat/fsi, first peak")
    ax.set_xlabel("time [s]", color=INK)
    ax.set_ylabel("flap tip x displacement [m]", color=INK)
    ax.set_title("Perpendicular flap: tip displacement", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "tip_displacement.png")
    plt.close(fig)


LABELS = {
    "aitken": "Aitken 0.5, relative 5e-3",
    "iqn-tight": "IQN-ILS, relative 1e-5",
    "aitken-tight": "Aitken 0.5, relative 1e-5",
    "strong-iqn": "IQN-ILS (initial relaxation 0.1)",
    "strong-aitken": "Aitken 0.1",
    "strong-constant": "constant relaxation 0.2",
}


def iterations_figure(runs: dict[str, dict[str, np.ndarray]], name: str, title: str) -> None:
    fig, axes = plt.subplots(
        len(runs), 1, figsize=(8, 1.6 + 1.3 * len(runs)), dpi=150, sharex=True, squeeze=False
    )
    for k, (ax, (label, data)) in enumerate(zip(axes[:, 0], runs.items())):
        _style(ax)
        ax.step(data["time"], data["iterations"], where="mid", color=SERIES[k % 4], lw=1.2)
        mean = np.nanmean(data["iterations"])
        ax.set_title(f"{label}: mean {mean:.2f}", color=INK, loc="left", fontsize=10)
        ax.set_ylim(0, max(9, np.nanmax(data["iterations"]) + 1))
        ax.set_ylabel("iterations", color=INK_2)
    axes[-1, 0].set_xlabel("time [s]", color=INK)
    fig.suptitle(title, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)


def _fluid_cells(fluid: Path, time: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """The front plane polygon of every cell at ``time``, by cell, and the cells."""
    mesh = fluid / "constant" / "polyMesh"
    points = np.asarray(FoamFile(fluid / time / "polyMesh" / "points")[None], dtype=float)
    faces = FoamFile(mesh / "faces")[None]
    owner = np.asarray(FoamFile(mesh / "owner")[None], dtype=int)
    z0 = points[:, 2].min()
    polygons: dict[int, np.ndarray] = {}
    for face, cell in zip(faces, owner[: len(faces)]):
        face = np.asarray(face, dtype=int)
        if np.all(np.abs(points[face, 2] - z0) < 1e-9):
            polygons[int(cell)] = points[face, :2]
    cells = np.array(sorted(polygons))
    return cells, [polygons[c] for c in cells]


def _solid_at(path: Path, time: float) -> tuple[np.ndarray, np.ndarray]:
    """The flap's deformed P1 points and triangles at ``time`` (the nearest written step)."""
    with h5py.File(path) as f:
        root = f["VTKHDF"]
        steps = root["Steps/Values"][:]
        step = int(np.argmin(np.abs(steps - time)))
        n = int(root["NumberOfPoints"][0])
        points = root["Points"][:n, :2]
        offset = int(root["Steps/PointDataOffsets/D_x"][step])
        D = np.stack(
            [
                root["PointData/D_x"][offset : offset + n],
                root["PointData/D_y"][offset : offset + n],
            ],
            axis=1,
        )
        triangles = root["Connectivity"][:].reshape(-1, 3)
    return points + D, triangles


def flow_figure(time: str) -> None:
    fluid = HERE / "fluid"
    cells, polygons = _fluid_cells(fluid, time)
    U = np.asarray(FoamFieldFile(fluid / time / "U").internal_field, dtype=float)
    speed = np.linalg.norm(U[cells, :2], axis=1)
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    collection = PolyCollection(
        polygons, array=speed, cmap="Blues", edgecolors=(1, 1, 1, 0.35), linewidths=0.3
    )
    ax.add_collection(collection)
    points, triangles = _solid_at(HERE / "solid" / "results" / "solid.vtkhdf", float(time))
    ax.tripcolor(
        points[:, 0],
        points[:, 1],
        triangles,
        np.zeros(len(points)),
        cmap="Greys",
        vmin=-1,
        vmax=1.5,
        edgecolors="#52514e",
        linewidth=0.3,
    )
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(0, 2.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]", color=INK)
    ax.set_ylabel("y [m]", color=INK)
    ax.set_title(
        f"t = {time} s: velocity magnitude on the moving mesh, deformed flap (grey)",
        color=INK,
        loc="left",
        fontsize=10,
    )
    bar = fig.colorbar(collection, ax=ax, shrink=0.8)
    bar.set_label("|U| [m/s]", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / f"flow_{time.replace('.', 'p')}s.png")
    plt.close(fig)


def summary(probes: dict[str, np.ndarray]) -> None:
    t, tip = probes["time"], probes["tip_x"]
    print(
        f"{len(t)} time steps to t = {t[-1]:g} s, all converged: {bool(probes['converged'].all())}"
    )
    print(
        f"coupling iterations per step (the final one included): mean "
        f"{np.nanmean(probes['iterations']):.2f}, max {int(np.nanmax(probes['iterations']))}"
    )
    for time, reference in PRECICE.items():
        if time > t[-1] + 1e-9:
            continue
        here = tip[np.argmin(np.abs(t - time))]
        print(
            f"tip x at t = {time:4}: {here:.4f} m, preCICE {reference:.4f} m, "
            f"diff {here - reference:+.4f}"
        )
    peak = int(np.argmax(tip[t < 1.2]))
    print(
        f"first peak: {tip[peak]:.4f} m at t = {t[peak]:.2f} s "
        f"(feat/fsi {FEAT_FSI_PEAK[1]} m at {FEAT_FSI_PEAK[0]} s, preCICE 0.199 m)"
    )
    later = t > 2.0
    if later.any():
        print(f"tip x after 2 s: {tip[later].min():.4f} .. {tip[later].max():.4f} m")
    gap = np.nanmax(np.abs(probes["fluid_tip_x"] - tip))
    print(f"fluid mesh's flap top vs solid tip: max |dx| = {gap:.2e} m")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    probes = read_probes(HERE / "results" / "probes.csv")
    variants = {
        path.parent.name: read_probes(path)
        for path in sorted((HERE / "results" / "variants").glob("*/probes.csv"))
    }
    summary(probes)
    for name, data in variants.items():
        print(
            f"variant {name}: mean iterations {np.nanmean(data['iterations']):.2f}, "
            f"max {int(np.nanmax(data['iterations']))}, "
            f"not converged {int((~data['converged']).sum())} of {len(data['time'])}"
        )
    tip_figure(probes, variants)
    weak = {name: data for name, data in variants.items() if not name.startswith("strong-")}
    iterations_figure(
        {"IQN-ILS, relative 5e-3": probes, **{LABELS.get(k, k): v for k, v in weak.items()}},
        "coupling_iterations.png",
        "Coupling iterations per time step (the final one included)",
    )
    order = ("strong-iqn", "strong-aitken", "strong-constant")
    strong = {LABELS[name]: variants[name] for name in order if name in variants}
    if strong:
        iterations_figure(
            strong,
            "coupling_iterations_strong.png",
            "Flap as dense as the fluid: coupling iterations per time step (relative 5e-3)",
        )
    for time in SNAPSHOTS:
        if (HERE / "fluid" / time / "U").is_file():
            flow_figure(time)
    print("figures:", *sorted(p.name for p in FIGURES.glob("*.png")), file=sys.stdout)


if __name__ == "__main__":
    main()
