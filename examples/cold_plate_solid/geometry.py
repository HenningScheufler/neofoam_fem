"""Cold plate geometry and gmsh meshes with named patches.

A battery cold plate: an aluminium plate with two straight cooling channels running through it
along x, two battery cells sitting on its top, bolted to the vehicle at four corner pads.

    plate (3D):    x in [0, L], y in [0, W], z in [0, t]; channels W_c x H_c centred at y_c,
                   z in [z_c, z_c + H_c], open at x = 0 and x = L
    section (2D):  the plate above one channel in the x-y plane of the CFD (x along the flow,
                   y up): x in [0, L], y in [H_c, H_c + t_top]; its bottom is the channel's
                   top wall

Patches (3D): ``cell1``, ``cell2`` (cell footprints on the top), ``top`` (rest of the top),
``bolts`` (corner pads on the bottom, held down in z, sliding in-plane),
``pin_fixed``, ``pin_slide`` (2 mm locating pins in the two pads on y = 0: one fixed in x
and y, one in y only, so the plate expands freely in its plane),
``bottom``, ``channel`` (all channel walls), ``ends`` (x = 0 and x = L faces),
``sides`` (y = 0 and y = W).
Patches (2D section): ``cells`` (footprints on the top), ``top``, ``interface`` (channel wall),
``ends``.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PlateGeometry:
    """Dimensions in metres."""

    L: float = 0.120  # length (flow direction)
    W: float = 0.080  # width
    t: float = 0.010  # thickness
    W_c: float = 0.008  # channel width
    H_c: float = 0.004  # channel height
    z_c: float = 0.003  # channel floor height
    y_c: tuple[float, ...] = (0.025, 0.055)  # channel centre lines
    cells_x: tuple[tuple[float, float], ...] = ((0.010, 0.055), (0.065, 0.110))
    cells_y: tuple[float, float] = (0.010, 0.070)
    pad: float = 0.010  # bolt pad edge length
    pin: float = 0.002  # locating pin edge length (centre of two pads)

    @property
    def t_top(self) -> float:
        """Material between the channel ceiling and the top."""
        return self.t - self.z_c - self.H_c

    @property
    def cell_area(self) -> float:
        dx = self.cells_x[0][1] - self.cells_x[0][0]
        return dx * (self.cells_y[1] - self.cells_y[0])


def _within(value: float, lo: float, hi: float, tol: float = 1e-6) -> bool:
    return lo - tol <= value <= hi + tol


def make_plate(path: Path, g: PlateGeometry = PlateGeometry(), size: float = 2.5e-3) -> Path:
    """Mesh the 3D plate (tetrahedra) into ``path`` (.msh) with the patches above."""
    import gmsh  # noqa: PLC0415

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cold_plate")
        occ = gmsh.model.occ
        plate = occ.addBox(0, 0, 0, g.L, g.W, g.t)
        channels = [occ.addBox(-g.L, y - g.W_c / 2, g.z_c, 3 * g.L, g.W_c, g.H_c) for y in g.y_c]
        cut, _ = occ.cut([(3, plate)], [(3, c) for c in channels])
        # split the top into the cell footprints and the bottom into bolt pads
        tools = [
            (2, occ.addRectangle(x0, g.cells_y[0], g.t, x1 - x0, g.cells_y[1] - g.cells_y[0]))
            for x0, x1 in g.cells_x
        ]
        for x0 in (0.0, g.L - g.pad):
            for y0 in (0.0, g.W - g.pad):
                tools.append((2, occ.addRectangle(x0, y0, 0.0, g.pad, g.pad)))
        for x0 in (0.0, g.L - g.pad):  # pins in the two pads on y = 0
            c = (g.pad - g.pin) / 2
            tools.append((2, occ.addRectangle(x0 + c, c, 0.0, g.pin, g.pin)))
        occ.fragment(cut, tools)
        occ.synchronize()
        volumes = gmsh.model.getEntities(3)
        groups: dict[str, list[int]] = {
            k: []
            for k in (
                "cell1",
                "cell2",
                "top",
                "pin_fixed",
                "pin_slide",
                "bolts",
                "bottom",
                "channel",
                "ends",
                "sides",
            )
        }
        for _, s in gmsh.model.getBoundary(volumes, combined=True, oriented=False):
            x, y, z = occ.getCenterOfMass(2, s)
            if np.isclose(z, g.t):
                name = "top"
                for i, (x0, x1) in enumerate(g.cells_x):
                    if _within(x, x0, x1) and _within(y, *g.cells_y):
                        bb = gmsh.model.getBoundingBox(2, s)
                        if bb[0] >= x0 - 1e-6 and bb[3] <= x1 + 1e-6:
                            name = f"cell{i + 1}"
            elif np.isclose(z, 0.0):
                bb = gmsh.model.getBoundingBox(2, s)
                pad = bb[3] - bb[0] <= g.pad + 1e-6 and bb[4] - bb[1] <= g.pad + 1e-6
                pin = bb[3] - bb[0] <= g.pin + 1e-6 and bb[4] - bb[1] <= g.pin + 1e-6
                if pin:
                    name = "pin_fixed" if x < g.L / 2 else "pin_slide"
                else:
                    name = "bolts" if pad else "bottom"
            elif np.isclose(x, 0.0) or np.isclose(x, g.L):
                name = "ends"
            elif np.isclose(y, 0.0) or np.isclose(y, g.W):
                name = "sides"
            else:
                name = "channel"
            groups[name].append(s)
        for tag, (name, surfaces) in enumerate(groups.items(), start=1):
            gmsh.model.addPhysicalGroup(2, surfaces, tag, name=name)
        gmsh.model.addPhysicalGroup(3, [v for _, v in volumes], 1, name="plate")
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", size)
        # finer around the channels
        field = gmsh.model.mesh.field
        dist = field.add("Distance")
        field.setNumbers(dist, "SurfacesList", groups["channel"])
        thr = field.add("Threshold")
        field.setNumber(thr, "InField", dist)
        field.setNumber(thr, "SizeMin", size / 2)
        field.setNumber(thr, "SizeMax", size)
        field.setNumber(thr, "DistMin", 1e-3)
        field.setNumber(thr, "DistMax", 6e-3)
        field.setAsBackgroundMesh(thr)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.model.mesh.generate(3)
        path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def make_section(path: Path, g: PlateGeometry = PlateGeometry(), size: float = 0.5e-3) -> Path:
    """Mesh the 2D section above one channel (quadrilaterals) into ``path``."""
    import gmsh  # noqa: PLC0415

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("section")
        occ = gmsh.model.occ
        edges = sorted({0.0, g.L, *[x for pair in g.cells_x for x in pair]})
        y0, h = g.H_c, g.t_top
        parts = [(2, occ.addRectangle(a, y0, 0, b - a, h)) for a, b in zip(edges[:-1], edges[1:])]
        occ.fragment(parts[:1], parts[1:])
        occ.synchronize()
        surfaces = gmsh.model.getEntities(2)
        groups: dict[str, list[int]] = {k: [] for k in ("cells", "top", "interface", "ends")}
        for _, c in gmsh.model.getBoundary(surfaces, combined=True, oriented=False):
            x, y, _ = occ.getCenterOfMass(1, c)
            if np.isclose(y, y0):
                name = "interface"
            elif np.isclose(y, y0 + h):
                inside = any(_within(x, a, b) for a, b in g.cells_x)
                name = "cells" if inside else "top"
            else:
                name = "ends"
            groups[name].append(c)
        for tag, (name, curves) in enumerate(groups.items(), start=1):
            gmsh.model.addPhysicalGroup(1, curves, tag, name=name)
        gmsh.model.addPhysicalGroup(2, [s for _, s in surfaces], 1, name="section")
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", size)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 8)
        gmsh.model.mesh.generate(2)
        path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


if __name__ == "__main__":
    here = Path(__file__).parent / "results"
    print(make_plate(here / "plate.msh"), make_section(here / "section.msh"))
