"""Figure 6: fenicsxSolid temperature field of the heated plate at t = 1 s (native run)."""

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from heated_plate_data import solid_field
from style import NATIVE, save

points, conn, offsets, sizes, T, time = solid_field(NATIVE / "solid/results/solid.vtkhdf")
assert np.all(sizes == 3), "expected triangles"
tri = mtri.Triangulation(points[:, 0], points[:, 1], conn.reshape(-1, 3))

ymin, ymax = points[:, 1].min(), points[:, 1].max()
fig, ax = plt.subplots(figsize=(10, 3.6))
levels = np.arange(np.floor(T.min() * 4) / 4, T.max() + 0.25, 0.25)
cs = ax.tricontourf(tri, T, levels=levels, cmap="inferno")
ax.tricontour(tri, T, levels=levels[::4], colors="white", linewidths=0.4, alpha=0.6)
ax.set_aspect("equal")
ax.grid(False)
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
cb = fig.colorbar(cs, ax=ax, pad=0.02, fraction=0.05)
cb.set_label("T [K]")
cb.set_ticks(np.arange(np.ceil(T.min()), T.max() + 0.01, 1.0))
ax.set_title(f"Heated plate solid at t = {time:g} s (fenicsxSolid, native coupling): {T.max():.0f} K at the\n"
             f"heated bottom, cooled by the flow to {T.min():.1f} K at the top's leading edge (x = 0, y = 0)",
             loc="left")
save(fig, "fig6_heated_plate_solid_T.png")
