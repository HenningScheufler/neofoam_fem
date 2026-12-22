"""The cold plate as a solid case: inputs/outputs (``Io`` models with limits and units), the
coolant model along the channels, and the GEMSEO discipline (``@solid_case``).

Thermal: each battery cell puts ``P_cell`` into its footprint (``heatFlux``); the channel walls
are a Robin condition ``q = h(x) (T_b(x) - T)`` (``coupledConduction``, set per vertex), with
``h(x)`` from a correlation or mapped from the NeoFOAM CFD (``run_coupled.py``) and the coolant
bulk temperature ``T_b(x)`` from the energy balance of the coolant along the channels; every
other face is adiabatic. Mechanical: held down at the four bolt pads (sliding in-plane) and
located by two pins (one fixed, one sliding along x), so the plate expands freely,
the coolant pressure on the channel walls, thermal strain from 20 degC.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Optional

import numpy as np
from geometry import PlateGeometry, make_plate

from neofoam_fem.fields.bc import CoupledConduction, FixedComponents, HeatFlux, Pressure
from neofoam_fem.io.base import Io, Var
from neofoam_fem.mesh.configs import GmshFile
from neofoam_fem.optimization.discipline import solid_case
from neofoam_fem.solid.configs import ALUMINIUM, MechanicalSettings, SolidCase, ThermalSettings

HERE = Path(__file__).resolve().parent
GEOMETRY = PlateGeometry()
MESH = HERE / "results" / "plate.msh"

# coolant: water at ~25 degC
RHO, CP, K_WATER, NU = 997.0, 4180.0, 0.6, 0.9e-6
YIELD_6061_T6 = 276e6


class PlateDesign(Io):
    """Operating point of the cold plate."""

    P_cell: float = Var(60.0, 0.0, 300.0, "W", "heat of each of the two battery cells")
    U: float = Var(0.2, 0.02, 2.0, "m/s", "mean coolant velocity in each channel")
    T_in: float = Var(298.15, 273.15, 330.0, "K", "coolant inlet temperature")
    p_coolant: float = Var(1.5e5, 0.0, 6e5, "Pa", "coolant gauge pressure")
    h_scale: float = Var(1.0, 0.1, 10.0, "-", "factor on the heat transfer coefficient h(x)")


class PlateQoI(Io):
    """What the cold plate is judged by."""

    T_max: float = Var(300.0, 273.15, 500.0, "K", "maximum plate temperature")
    von_mises_max: float = Var(
        0.0,
        0.0,
        unit="Pa",
        doc="maximum von Mises stress (at a pin or pad edge: a singularity of "
        "the rigid support, grows with mesh refinement)",
    )
    von_mises_body: float = Var(
        0.0,
        0.0,
        YIELD_6061_T6,
        "Pa",
        "maximum von Mises stress away from the supports (3 mm from the pads, 6 mm from the pins)",
    )
    T_out: float = Var(300.0, 273.15, 400.0, "K", "coolant outlet temperature")
    Q_coolant: float = Var(0.0, unit="W", doc="heat taken up by the coolant")


def hydraulic_diameter(g: PlateGeometry = GEOMETRY) -> float:
    return 2 * g.W_c * g.H_c / (g.W_c + g.H_c)


def h_correlation(design: PlateDesign, g: PlateGeometry = GEOMETRY) -> float:
    """Fully developed laminar flow, rectangular duct of aspect ratio 1/2, uniform heat flux on
    all walls: Nu = 4.12 (Shah & London). A lower bound: the CFD shows the developing flow."""
    Re = design.U * hydraulic_diameter(g) / NU
    if Re > 2300:
        raise ValueError(f"Re = {Re:.0f}: the laminar correlation does not apply")
    return 4.12 * K_WATER / hydraulic_diameter(g)


def heat_flux(design: PlateDesign, g: PlateGeometry = GEOMETRY) -> float:
    return design.P_cell / g.cell_area


def coolant_temperature(
    design: PlateDesign, g: PlateGeometry = GEOMETRY
) -> Callable[[np.ndarray], np.ndarray]:
    """``T_b(x)``: the heat of the footprints upstream of ``x`` warms the coolant of all
    channels (the plate spreads it; at the outlet the balance is exact)."""
    m_dot = len(g.y_c) * RHO * design.U * g.W_c * g.H_c
    q_line = heat_flux(design, g) * (g.cells_y[1] - g.cells_y[0])  # W/m along x

    def T_b(x: np.ndarray) -> np.ndarray:
        heated = sum(np.clip(x - x0, 0.0, x1 - x0) for x0, x1 in g.cells_x)
        return design.T_in + q_line * heated / (m_dot * CP)  # type: ignore[no-any-return]

    return T_b


def plate_case(design: PlateDesign, mesh: Path = MESH) -> SolidCase:
    if not mesh.exists():
        make_plate(mesh)
    q = heat_flux(design)
    return SolidCase(
        mesh=GmshFile(path=mesh, gdim=3),
        material=ALUMINIUM,
        thermal=ThermalSettings(
            patches={
                "cell1": HeatFlux(q=q),
                "cell2": HeatFlux(q=q),
                "channel": CoupledConduction(h=h_correlation(design), T_inf=design.T_in),
            }
        ),
        mechanical=MechanicalSettings(
            degree=2,
            linear_solver="iterative",  # CG + GAMG: a fraction of LU's memory
            T_ref=293.15,
            patches={
                "bolts": FixedComponents(components=("z",)),
                "pin_fixed": FixedComponents(components=("x", "y", "z")),
                "pin_slide": FixedComponents(components=("y", "z")),
                "channel": Pressure(p=design.p_coolant),
            },
        ),
    )


def set_channel_robin(
    region: object, design: PlateDesign, h_of_x: Optional[Callable[[np.ndarray], np.ndarray]] = None
) -> None:
    """Per-vertex Robin data on the channel walls: ``h(x)`` (default: the correlation) times
    ``h_scale`` and the coolant temperature ``T_b(x)``."""
    side = region.thermal_interface("channel")  # type: ignore[attr-defined]
    x = side.coordinates()[:, 0]
    h = h_of_x(x) if h_of_x is not None else np.full(len(x), h_correlation(design))
    side.receive(coolant_temperature(design)(x), design.h_scale * h)


def qoi(region: object, design: PlateDesign) -> PlateQoI:
    result = region.result()  # type: ignore[attr-defined]
    Q_coolant = -region.thermal.heat_flow("channel")  # type: ignore[attr-defined]
    T_out = coolant_temperature(design)(np.array([GEOMETRY.L]))[0]
    vm = region.mechanical.von_mises()  # type: ignore[attr-defined]
    x = vm.function_space.tabulate_dof_coordinates()
    g, margin = GEOMETRY, 3e-3
    near_x = (x[:, 0] < g.pad + margin) | (x[:, 0] > g.L - g.pad - margin)
    near_y = (x[:, 1] < g.pad + margin) | (x[:, 1] > g.W - g.pad - margin)
    near_pad = near_x & near_y & (x[:, 2] < margin)
    for x_pin in (g.pad / 2, g.L - g.pad / 2):  # the pins restrain the plate through its thickness
        near_pad |= np.hypot(x[:, 0] - x_pin, x[:, 1] - g.pad / 2) < 2 * margin
    return PlateQoI(
        T_max=result.T_max,
        von_mises_max=result.von_mises_max,
        von_mises_body=float(vm.x.array[~near_pad].max()),
        T_out=T_out,
        Q_coolant=Q_coolant,
    )


@solid_case(inputs=PlateDesign, outputs=PlateQoI, run_root=HERE / "runs")
def cold_plate(x: PlateDesign) -> SolidCase:
    return plate_case(x)


@cold_plate.setup
def _robin(region: object, x: PlateDesign) -> None:
    set_channel_robin(region, x)


@cold_plate.qoi
def _read(region: object, x: PlateDesign) -> PlateQoI:
    return qoi(region, x)
