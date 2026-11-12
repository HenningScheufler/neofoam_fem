"""Figure 2: mean fluid wall temperature at t = 1 s (recomputed from the outputs)."""

import matplotlib.pyplot as plt

from heated_plate_data import mean_wall_T
from style import C_NATIVE, C_NEON, C_PRECICE, C_REFERENCE, INK, save

m = mean_wall_T()
rows = [
    ("fenicsxSolid\nnative", m["native"], C_NATIVE),
    ("fenicsxSolid\nvia preCICE", m["precice"], C_PRECICE),
    ("heatConductionNeoN\n(NeoFOAM)", m["neon"], C_NEON),
    ("preCICE tutorial\nreference", m["reference"], C_REFERENCE),
]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
base = 303.70
for i, (label, value, color) in enumerate(rows):
    ax.bar(i, value - base, bottom=base, width=0.6, color=color,
           hatch="//" if label.startswith("preCICE tutorial") else None, edgecolor="white", lw=0)
    ax.text(i, value + 0.002, f"{value:.3f} K", ha="center", va="bottom", fontsize=10, color=INK)
ax.set_xticks(range(len(rows)), [r[0] for r in rows])
ax.set_ylim(base, 303.79)
ax.ticklabel_format(axis="y", useOffset=False)
ax.set_ylabel("mean fluid wall T at t = 1 s [K]")
ax.grid(axis="x", visible=False)
ax.set_title("Mean fluid wall temperature: all runs within 0.041 K;\n"
             "native and preCICE coupling identical to 1e-6 K", loc="left")
ax.text(0.0, -0.22, f"Axis starts at {base} K (zoomed to show 0.04 K differences).",
        transform=ax.transAxes, fontsize=8.5, color="#52514e")
save(fig, "fig2_mean_wall_T.png")
