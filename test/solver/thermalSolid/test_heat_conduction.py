"""Heat conduction against analytic solutions: slabs (linear, parabolic profiles), a Robin
end, and the decay of a sine mode."""

import math
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from neofoam_fem.fields.bc import Convection, FixedTemperature, HeatFlux  # noqa: E402
from neofoam_fem.mesh.configs import Interval, Rectangle  # noqa: E402
from neofoam_fem.solid.configs import Material, SolidCase, ThermalSettings  # noqa: E402
from neofoam_fem.solid.region import SolidRegion  # noqa: E402

STEEL = Material(k=50.0, rho=7800.0, cp=500.0)


def test_1d_slab_with_fixed_temperatures_is_linear() -> None:
    case = SolidCase(
        mesh=Interval(length=0.2, cells=10),
        material=STEEL,
        thermal=ThermalSettings(
            patches={"xmin": FixedTemperature(T=300.0), "xmax": FixedTemperature(T=400.0)}
        ),
    )
    solid = SolidRegion(case)
    result = solid.run()

    x = solid.thermal.V.tabulate_dof_coordinates()[:, 0]
    exact = 300.0 + 100.0 * x / 0.2
    assert np.max(np.abs(solid.thermal.T.x.array - exact)) < 1e-9
    assert result.T_max == pytest.approx(400.0)
    assert result.T_mean == pytest.approx(350.0)
    # q = k dT/dx = 50 * 500 = 25 kW/m^2 enters at xmax and leaves at xmin
    assert solid.thermal.heat_flow("xmax") == pytest.approx(25e3, rel=1e-9)
    assert solid.thermal.heat_flow("xmin") == pytest.approx(-25e3, rel=1e-9)


def test_2d_slab_with_heat_flux_and_convection() -> None:
    L, H, k, q, h, T_inf = 0.05, 0.02, 50.0, 2e4, 500.0, 300.0
    case = SolidCase(
        mesh=Rectangle(lengths=(L, H), cells=(10, 3)),
        material=STEEL,
        thermal=ThermalSettings(
            patches={"xmin": HeatFlux(q=q), "xmax": Convection(h=h, T_inf=T_inf)}
        ),
    )
    solid = SolidRegion(case)
    result = solid.run()

    x = solid.thermal.V.tabulate_dof_coordinates()[:, 0]
    T_wall = T_inf + q / h  # 340 K at x = L
    exact = T_wall + q * (L - x) / k
    assert np.max(np.abs(solid.thermal.T.x.array - exact)) < 1e-8
    assert result.T_max == pytest.approx(T_wall + q * L / k)
    assert solid.thermal.heat_flow("xmin") == pytest.approx(q * H)
    assert solid.thermal.heat_flow("xmax") == pytest.approx(-q * H)
    assert abs(result.Q_in) < 1e-9 * q * H


def test_volumetric_source_gives_a_parabola() -> None:
    L, k, Q = 0.1, 20.0, 1e6
    case = SolidCase(
        mesh=Interval(length=L, cells=4),
        material=Material(k=k),
        thermal=ThermalSettings(
            source=Q,
            degree=2,
            patches={"xmin": FixedTemperature(T=300.0), "xmax": FixedTemperature(T=300.0)},
        ),
    )
    solid = SolidRegion(case)
    result = solid.run()

    x = solid.thermal.V.tabulate_dof_coordinates()[:, 0]
    exact = 300.0 + Q / (2 * k) * x * (L - x)
    assert np.max(np.abs(solid.thermal.T.x.array - exact)) < 1e-8
    assert result.T_max == pytest.approx(300.0 + Q * L**2 / (8 * k))
    # all the generated heat leaves through the two ends
    assert result.Q_in == pytest.approx(-Q * L, rel=1e-9)


def test_transient_sine_mode_decays_exponentially() -> None:
    L, T_b, A = 0.1, 300.0, 50.0
    mat = Material(k=100.0, rho=2000.0, cp=1000.0)
    kappa = mat.k / (mat.rho * mat.cp)
    tau = L**2 / (kappa * math.pi**2)  # 20 s
    end = 0.5 * tau
    case = SolidCase(
        mesh=Interval(length=L, cells=40),
        material=mat,
        thermal=ThermalSettings(
            transient=True,
            degree=2,
            end_time=end,
            dt=end / 400,
            patches={"xmin": FixedTemperature(T=T_b), "xmax": FixedTemperature(T=T_b)},
        ),
    )
    solid = SolidRegion(case)
    solid.thermal.T.interpolate(lambda x: T_b + A * np.sin(np.pi * x[0] / L))
    result = solid.run()

    amplitude = result.T_max - T_b
    exact = A * math.exp(-end / tau)
    assert amplitude == pytest.approx(exact, rel=2e-3)


@pytest.mark.neofoam
@pytest.mark.parametrize("name", ["thermalSolid", "elasticSolid"])
def test_thermal_solver_spec_runs_the_plate_example(name, tmp_path, monkeypatch):
    pytest.importorskip("neofoam.framework.coupling", exc_type=ImportError)

    from neofoam_fem.plugin import resolve_solver  # noqa: PLC0415

    example = Path(__file__).resolve().parents[3] / "examples/thermal_plate"
    case = copytree(example, tmp_path / "case")
    monkeypatch.chdir(case)
    ctx = resolve_solver(name).instantiate().run()
    model = ctx.models["solid"]
    model.close_output()
    region = model.region
    assert region.mechanical is None
    x = region.thermal.V.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_allclose(region.thermal.T.x.array, 293.15 + 300 * x, atol=1e-8)
