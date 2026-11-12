"""Figure 4: acceleration on the stiff 40-dof test: residual histories (recomputed) and
iterations per time window (IQN-ILS via preCICE bindings from the report)."""

import matplotlib.pyplot as plt
import numpy as np

from stiff40_spike import IQNILS, Aitken, solve
from style import BLUE, INK2, ORANGE, YELLOW, save

C_BIND, C_PROTO, C_AITKEN = ORANGE, BLUE, YELLOW

its_p, hist_p, err_p = solve(IQNILS(0.1, time_windows_reused=2))
its_a, hist_a, err_a = solve(Aitken(0.1))
assert its_p == [17, 3, 3, 3] and its_a[:2] == [199, 159], (its_p, its_a)
its_b = [17, 7, 2, 2]  # IQN-ILS through NeoFOAM's preCICE-algorithm bindings (report, loop 6)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})

# left: residual vs cumulative iteration, windows separated
for hist, color, label in [(hist_a, C_AITKEN, "Aitken (ω₀ = 0.1)"),
                           (hist_p, C_PROTO, "IQN-ILS, native prototype (reuse 2)")]:
    start = 0
    for w, h in enumerate(hist):
        k = np.arange(start + 1, start + len(h) + 1)
        ax.semilogy(k, h, color=color, lw=1.6, label=label if w == 0 else None)
        start += len(h)
start = 0
for w, h in enumerate(hist_a):
    start += len(h)
    ax.axvline(start + 0.5, color="#c9c8c2", lw=0.8, zorder=0)
ax.axhline(1e-8, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.text(4, 1.6e-8, "convergence limit 1e-8", fontsize=8, color=INK2)
ax.set_xlabel("cumulative coupling iteration (Aitken windows separated by grey lines)")
ax.set_ylabel("relative residual ‖H(x) − x‖ / ‖H(x)‖")
ax.legend(loc="upper right", fontsize=9)
ax.set_title("Residual history: IQN-ILS converges in 17 + 3 + 3 + 3 iterations;\nAitken hits the cap, needs 159, then converges falsely", loc="left")
a3, a4 = sum(map(len, hist_a[:2])), sum(map(len, hist_a))
ax.annotate(f"windows 3–4: 'converged' in 2 iterations,\nbut solution error {err_a[3]:.2f}",
            xy=(a4, hist_a[3][-1]), xytext=(a3 - 210, 1e-11), fontsize=8.5, color=INK2,
            arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))

# right: iterations per window, grouped bars
w = np.arange(1, 5)
width = 0.26
groups = [(its_b, C_BIND, "IQN-ILS, preCICE bindings"),
          (its_p, C_PROTO, "IQN-ILS, native prototype"),
          (its_a, C_AITKEN, "Aitken")]
for i, (its, color, label) in enumerate(groups):
    x = w + (i - 1) * width
    bars = bx.bar(x, its, width=width * 0.92, color=color, label=label,
                  hatch=["", "", "xx", "xx"] if label == "Aitken" else None, edgecolor="white", lw=0)
    for xi, v in zip(x, its):
        bx.text(xi, v * 1.08, str(v), ha="center", va="bottom", fontsize=8, color=INK2)
bx.set_yscale("log")
bx.set_ylim(1, 600)
bx.set_xticks(w, [f"window {i}" for i in w])
bx.set_ylabel("iterations per time window (log)")
bx.grid(axis="x", visible=False)
bx.legend(loc="upper right", fontsize=8.5)
bx.text(3.27, 4.5, "false\nconvergence", ha="center", fontsize=8, color=INK2)
bx.set_title("Iterations per window: IQN-ILS 17, 3–7, 2–3;\nAitken 199 (cap), 159, then false", loc="left")
fig.text(0.01, -0.06,
         "Stiff 40-dof linear fixed point (eigenvalues to −2.5), 4 time windows with b scaled by 1 + 0.05·w; "
         "tolerance 1e-8, 199 iterations max. Curves and native/Aitken bars recomputed with pure-numpy copies of the spike's "
         "IQN-ILS prototype and NeoFOAM's AitkenRelaxation\n(reports/figures/scripts/stiff40_spike.py); "
         "preCICE-binding bars from reports/coupling-refactor-decisions.md (loop 6, time-windows-reused 2). "
         f"Final errors: IQN-ILS prototype {err_p[3]:.0e}, Aitken {err_a[3]:.2f}.",
         fontsize=7.5, color=INK2, va="top")
fig.tight_layout()
save(fig, "fig4_acceleration_stiff40.png")
