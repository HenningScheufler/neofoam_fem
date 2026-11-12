"""Figure 5: cold plate CHT (NeoFOAM fluid + fenicsxSolid plate), interface along the channel
and coupling iterations per time step."""

import json

import matplotlib.pyplot as plt
import numpy as np

from heated_plate_data import native_passes
from style import BLUE, COLD, GREY, INK2, ORANGE, VIOLET, save

d = json.load(open(COLD / "results/cfd_interface.json"))
one_way = json.load(open(COLD / "results/one_way.json"))
x = 1e3 * np.asarray(d["x"])
T_wall, T_b, q, h = (np.asarray(d[k]) for k in ("T_wall", "T_b", "q", "h"))
passes = native_passes(COLD / "results/log.coupled")
it = d["coupling_iterations"]

fig, axs = plt.subplots(2, 2, figsize=(11, 7.2))
(a, b), (c, e) = axs

a.plot(x, T_wall, color=ORANGE, label="wall T (coupled interface)")
a.plot(x, T_b, color=BLUE, label="coolant bulk T (energy balance)")
a.set_ylabel("temperature [K]")
a.set_xlabel("x along the channel [mm]")
a.legend(loc="center right", fontsize=9)
a.set_title(f"Wall up to {T_wall.max():.1f} K; coolant heats {T_b.min():.2f} → {T_b.max():.2f} K",
            loc="left", fontsize=10)

b.plot(x, 1e-3 * q, color=VIOLET)
b.set_ylabel("interface heat flux q [kW/m²]")
b.set_xlabel("x along the channel [mm]")
b.set_title(f"Heat flux {1e-3 * q.min():.1f}–{1e-3 * q.max():.1f} kW/m²; "
            f"Q into coolant {d['Q_coolant']:.1f} of {d['Q_cells']:.0f} W", loc="left", fontsize=10)

c.plot(x, h, color=VIOLET, label=f"CFD, h = q / (T_wall − T_b)  (mean {d['h_mean']:.0f})")
c.axhline(one_way["h_correlation"], color=GREY, lw=1.5, ls=(0, (4, 3)),
          label=f"correlation used before ({one_way['h_correlation']:.1f})")
c.set_ylabel("heat transfer coefficient h [W/m²K]")
c.set_xlabel("x along the channel [mm]")
c.set_ylim(0, None)
c.legend(loc="upper right", fontsize=9)
c.set_title("CFD h is 4.1× the correlation on average (entrance peak 5.8k)", loc="left", fontsize=10)

steps = np.arange(1, len(passes) + 1)
e.step(steps, passes, where="mid", color=BLUE, lw=1.4)
e.set_xlabel("time step")
e.set_ylabel("coupling iterations per step")
e.set_ylim(0, passes.max() + 2)
e.set_title(f"Coupling iterations: mean {it['mean']:.2f}, max {it['max']}, last {it['last']} (Aitken)",
            loc="left", fontsize=10)

fig.suptitle("Cold plate CHT, NeoFOAM fluid + fenicsxSolid plate: energy balance closes to 0.13 %, "
             "7.6 coupling iterations per step", x=0.01, ha="left", fontweight="bold", fontsize=11.5)
fig.text(0.01, -0.01, "Sources: examples/cold_plate_solid/results/cfd_interface.json (interface data, end of run, "
         f"{d['time_steps']} steps, {d['seconds']:.0f} s), results/one_way.json (correlation h), "
         "results/log.coupled (fluid T solves per step).", fontsize=7.5, color=INK2, va="top")
fig.tight_layout()
save(fig, "fig5_cold_plate_interface.png")
