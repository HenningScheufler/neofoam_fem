"""Figure 1: plate-top temperature along x at t = 1 s, three solids, and their differences."""

import matplotlib.pyplot as plt
import numpy as np

from heated_plate_data import neon_top, solid_top
from style import C_NATIVE, C_NEON, C_PRECICE, INK2, NATIVE, PRECICE, save

x_n, T_n = solid_top(NATIVE / "solid/results/solid.vtkhdf")
x_p, T_p = solid_top(PRECICE / "solid-fenicsx/solid/results/solid.vtkhdf")
x_r, T_r = neon_top()

d_neon = np.interp(x_r, x_n, T_n) - T_r          # fenicsxSolid native - heatConductionNeoN
d_precice = T_p - np.interp(x_p, x_n, T_n)       # fenicsxSolid preCICE - native

fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.5, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
ax.plot(x_r, T_r, color=C_NEON, lw=4.5, alpha=0.55, label="heatConductionNeoN (NeoFOAM, 100 faces)")
ax.plot(x_n, T_n, color=C_NATIVE, label="fenicsxSolid, native coupling (101 points)")
ax.plot(x_p, T_p, color=C_PRECICE, ls=(0, (4, 3)), label="fenicsxSolid, via preCICE")
ax.set_ylabel("plate-top temperature T [K]")
ax.legend(loc="lower center", fontsize=9)
ax.set_title("Heated plate, t = 1 s: the three solids agree within 0.11 K on the plate top", loc="left")

bx.semilogy(x_r, np.abs(d_neon), color=C_NEON, marker="o", ms=3,
            label=f"|fenicsxSolid native − heatConductionNeoN|  (max {np.abs(d_neon).max():.2f} K, "
                  f"RMS {np.sqrt(np.mean(d_neon**2)):.3f} K)")
bx.semilogy(x_p, np.maximum(np.abs(d_precice), 1e-12), color=C_PRECICE, marker="o", ms=3,
            label=f"|fenicsxSolid preCICE − native|  (max {np.abs(d_precice).max():.1e} K)")
bx.set_ylim(1e-10, 1)
bx.set_ylabel("|ΔT| [K]")
bx.set_xlabel("x along the plate top [m]")
bx.legend(loc="lower center", fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
bx.text(0.0, 1.02, "Differences (log scale): coupling backend ≈ 1e-6 K, solid discretisation ≈ 0.1 K",
        transform=bx.transAxes, fontsize=9, color=INK2)
save(fig, "fig1_heated_plate_top_T.png")
