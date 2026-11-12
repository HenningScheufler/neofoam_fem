"""Figure 3: coupling passes per time step, heated plate, native Aitken vs preCICE Aitken."""

import matplotlib.pyplot as plt
import numpy as np

from heated_plate_data import native_passes, precice_iterations
from style import C_NATIVE, C_PRECICE, INK2, save

native = native_passes()        # fluid T solves per step, includes the final pass
precice = precice_iterations()  # preCICE iterations per window (= fluid passes)
t = 0.01 * np.arange(1, len(native) + 1)

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.step(t, native, where="mid", color=C_NATIVE,
        label=f"native loop, Aitken: fluid passes incl. final pass (mean {native.mean():.2f})")
ax.step(t, native - 1, where="mid", color=C_NATIVE, lw=1.2, ls=(0, (3, 2)),
        label=f"native loop, without the final pass (mean {native.mean() - 1:.2f})")
ax.step(t, precice, where="mid", color=C_PRECICE,
        label=f"preCICE, Aitken: iterations per window (mean {precice.mean():.2f}, max {precice.max()})")
ax.set_xlabel("time t [s]  (Δt = 0.01 s, 100 steps; all steps converged)")
ax.set_ylabel("coupling passes per time step")
ax.set_ylim(0, 20)
ax.legend(loc="lower left", fontsize=8.5)
ax.set_title("Heated plate: preCICE converges in 9.74 passes per step, the native loop in 12.44", loc="left")
fig.text(0.01, -0.02, "Sources: native — fluid T solves per step in flow_over_heated_plate/log.multiRun; "
         "preCICE — flow_over_heated_plate_precice/solid-fenicsx/precice-Solid-iterations.log.\n"
         "Both use Aitken (initial relaxation 0.1, relative limit 1e-5); the two implementations differ in which data they relax, so the counts differ by design.",
         fontsize=7.5, color=INK2, va="top")
save(fig, "fig3_heated_plate_iterations.png")
