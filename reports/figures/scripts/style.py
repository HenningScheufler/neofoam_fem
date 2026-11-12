"""Shared paths, colours and matplotlib style for the results-page figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = REPO / "examples"
NATIVE = EXAMPLES / "flow_over_heated_plate"
PRECICE = EXAMPLES / "flow_over_heated_plate_precice"
COLD = EXAMPLES / "cold_plate_solid"
OUT = Path(__file__).resolve().parents[1]

# one colour per entity, used in every figure (validated categorical order, light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
)
GREY = "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"

C_NATIVE = BLUE          # fenicsxSolid in NeoFOAM's native coupling loop
C_PRECICE = ORANGE       # fenicsxSolid coupled through preCICE
C_NEON = AQUA            # NeoFOAM's heatConductionNeoN plate
C_REFERENCE = GREY       # preCICE tutorial reference value

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.8,
    "legend.frameon": False, "lines.linewidth": 2.0,
})


def save(fig, name: str) -> Path:
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(path)
    return path
