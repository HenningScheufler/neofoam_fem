"""The coupling views of a dolfinx patch: fluid face data mapped onto solid facets (projection
conserves the integral the solid sees), Robin data and coupled tractions consistent with the
equivalent plain boundary conditions."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from dolfinx import fem  # noqa: E402

from neofoam_fem.fields.bc import (  # noqa: E402
    Convection,
    CoupledConduction,
    CoupledForce,
    Fixed,
    FixedTemperature,
    Pressure,
)
from neofoam_fem.mesh.configs import Box, Rectangle  # noqa: E402
from neofoam_fem.mesh.mapping import NearestNeighbour, Projection  # noqa: E402
from neofoam_fem.solid.configs import MechanicalSettings, SolidCase, ThermalSettings  # noqa: E402
from neofoam_fem.solid.region import SolidRegion  # noqa: E402


def _fluid_faces(n: int, lx: float, ly: float, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Face centres and areas of an n x n "OpenFOAM patch" covering [0, lx] x [0, ly] at z."""
    sx, sy = (np.arange(n) + 0.5) * lx / n, (np.arange(n) + 0.5) * ly / n
    x, y = np.meshgrid(sx, sy, indexing="ij")
    centres = np.stack([x.ravel(), y.ravel(), np.full(n * n, z)], axis=1)
    return centres, np.full(n * n, lx * ly / n**2)


def _plate(**patches: object) -> SolidRegion:
    case = SolidCase(
        mesh=Box(lengths=(0.1, 0.06, 0.01), cells=(9, 5, 2), hexahedral=False),
        thermal=ThermalSettings(patches={"zmin": FixedTemperature(T=300.0), **patches}),
    )
    return SolidRegion(case)


def test_projected_heat_transfer_coefficient_keeps_its_integral() -> None:
    solid = _plate(zmax=CoupledConduction())
    side = solid.thermal_interface("zmax")
    centres, areas = _fluid_faces(40, 0.1, 0.06, 0.01)
    h_fluid = 1000.0 + 5e4 * centres[:, 0] + 3e3 * np.sin(60 * centres[:, 1])

    h_solid = Projection(centres, side.surface()).map(h_fluid)
    side.receive(np.full(len(h_solid), 350.0), h_solid)

    ds = solid.ds(solid.mesh.tag("zmax"))
    integral = fem.assemble_scalar(fem.form(solid.thermal.coupled_h * ds))
    assert integral == pytest.approx(np.sum(areas * h_fluid), rel=2e-3)
    # nearest neighbour onto the coarse solid nodes is not conservative
    h_nn = NearestNeighbour(centres, side.coordinates()).map(h_fluid)
    side.receive(np.full(len(h_nn), 350.0), h_nn)
    integral_nn = fem.assemble_scalar(fem.form(solid.thermal.coupled_h * ds))
    assert abs(integral_nn / np.sum(areas * h_fluid) - 1) > 3 * abs(
        integral / np.sum(areas * h_fluid) - 1
    )


def test_coupled_robin_matches_convection_and_sends_consistent_data() -> None:
    h, T_inf = 800.0, 350.0
    coupled = _plate(zmax=CoupledConduction())
    side = coupled.thermal_interface("zmax")
    n = len(side.coordinates())
    side.receive(np.full(n, T_inf), np.full(n, h))
    coupled.solve()
    reference = _plate(zmax=Convection(h=h, T_inf=T_inf))
    reference.solve()

    assert np.allclose(coupled.thermal.T.x.array, reference.thermal.T.x.array, atol=1e-9)
    assert coupled.thermal.heat_flow("zmax") == pytest.approx(reference.thermal.heat_flow("zmax"))
    # 1D through the thickness: T_wall = (h T_inf + k/t T_0) / (h + k/t)
    k, t = coupled.case.material.k, 0.01
    T_wall = (h * T_inf + k / t * 300.0) / (h + k / t)
    assert np.allclose(side.wall_temperature(), T_wall, rtol=1e-9)
    q_in = side.heat_flux_in()
    assert np.allclose(q_in, h * (T_inf - T_wall))
    # sink temperature: T + q_out / h_self (q_out = -q_in), h_self = k / (one cell height)
    assert np.allclose(side.heat_transfer_coefficient(), k / (t / 2))
    assert np.allclose(side.sink_temperature(), T_wall - q_in / (k / (t / 2)))


def test_coupled_force_with_its_initial_pressure_matches_a_pressure_load() -> None:
    def beam(load: object) -> SolidRegion:
        case = SolidCase(
            mesh=Rectangle(lengths=(1.0, 0.1), cells=(30, 3), quadrilateral=False),
            mechanical=MechanicalSettings(degree=2, patches={"xmin": Fixed(), "ymax": load}),
        )
        return SolidRegion(case)

    coupled, reference = beam(CoupledForce(p=2e4)), beam(Pressure(p=2e4))
    coupled.solve()
    reference.solve()

    assert np.allclose(
        coupled.mechanical.u.x.array, reference.mechanical.u.x.array, rtol=1e-9, atol=1e-15
    )
    side = coupled.mechanical_interface("ymax")
    assert np.allclose(side.traction(), [0.0, -2e4])
    # received tractions replace the initial pressure
    side.receive_traction(np.zeros((len(side.coordinates()), 2)))
    coupled.solve()
    assert np.max(np.abs(coupled.mechanical.u.x.array)) < 1e-20
