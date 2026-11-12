"""Dynamic linear elasticity (generalized-alpha) against a cantilever's first mode.

The perpendicular flap (0.1 x 1 m, E 4e6 Pa, nu 0.3, rho 3000 kg/m^3, plane strain, 4 x 26
cells, P2, clamped at y = 0) under a step load on one side swings about its static deflection
in its first bending mode. Euler-Bernoulli with the plane strain modulus E / (1 - nu^2):
omega_1 = 1.8751^2 sqrt(E' I / (rho A L^4)), T_1 = 1.617 s; shear deformation lowers the
frequency by about 1 % at h / L = 0.1 (Timoshenko), so the period holds to ``PERIOD_RTOL``.
The mean deflection is the static one, w L^4 / (8 E' I), within ``MEAN_RTOL`` (the step's
higher modes and the alpha method's damping of them).
"""

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from neofoam_mechanics.io import (  # noqa: E402
    CoupledForce,
    Fixed,
    Material,
    MechanicalSettings,
    Rectangle,
    SolidCase,
)
from neofoam_mechanics.solid import SolidRegion  # noqa: E402

E, NU, RHO = 4.0e6, 0.3, 3000.0
H, L = 0.1, 1.0
LOAD = 1.0  # Pa on the flap's side, w = LOAD per unit length
DT, END = 0.01, 3.5
PERIOD_RTOL = 0.02
MEAN_RTOL = 0.03

E_PLANE = E / (1 - NU**2)
I_AREA = H**3 / 12
OMEGA_1 = 1.8751**2 * np.sqrt(E_PLANE * I_AREA / (RHO * H * L**4))
PERIOD = 2 * np.pi / OMEGA_1
STATIC_TIP = LOAD * L**4 / (8 * E_PLANE * I_AREA)


def _flap() -> SolidRegion:
    case = SolidCase(
        mesh=Rectangle(
            lengths=(H, L),
            origin=(-H / 2, 0.0),
            cells=(4, 26),
            quadrilateral=False,
            groups={"flap": ["xmin", "ymax", "xmax"]},
        ),
        material=Material(E=E, nu=NU, rho=RHO, alpha=0.0),
        mechanical=MechanicalSettings(
            dynamic=True,
            degree=2,
            thermal_strain=False,
            patches={"ymin": Fixed(), "flap": CoupledForce()},
        ),
    )
    return SolidRegion(case)


def _tip_history(solid: SolidRegion) -> tuple[np.ndarray, np.ndarray]:
    """The tip's x displacement over time under the coupled traction ``LOAD`` on x = -h/2."""
    mech = solid.mechanical
    assert mech is not None
    flap = solid.mechanical_interface("flap")
    points = flap.coordinates()
    traction = np.zeros((len(points), 2))
    traction[np.isclose(points[:, 0], -H / 2) & (points[:, 1] > 0), 0] = LOAD
    flap.receive_traction(traction)
    tip = int(np.flatnonzero(np.all(np.isclose(points, (0.0, L)), axis=1))[0])
    times, tip_x = [], []
    for step in range(1, int(round(END / DT)) + 1):
        solid.start_step()
        solid.solve(DT)
        times.append(step * DT)
        tip_x.append(flap.displacement()[tip, 0])
    return np.array(times), np.array(tip_x)


def _maxima(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The times of the local maxima, refined by a parabola through each and its neighbours."""
    found = np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])) + 1
    left, mid, right = values[found - 1], values[found], values[found + 1]
    shift = 0.5 * (left - right) / (left - 2 * mid + right)
    return times[found] + shift * (times[1] - times[0])


@pytest.fixture(scope="module")
def history() -> tuple[np.ndarray, np.ndarray]:
    return _tip_history(_flap())


def test_flap_swings_with_the_cantilever_first_mode_period(
    history: tuple[np.ndarray, np.ndarray],
) -> None:
    times, tip_x = history
    peaks = _maxima(times, tip_x)
    assert len(peaks) >= 2, f"fewer than two swings in {END} s: peaks at {peaks}"

    np.testing.assert_allclose(
        peaks[1] - peaks[0], PERIOD, rtol=PERIOD_RTOL, err_msg="first-mode period [s]"
    )


def test_flap_swings_about_its_static_deflection(
    history: tuple[np.ndarray, np.ndarray],
) -> None:
    times, tip_x = history
    peaks = _maxima(times, tip_x)
    one_period = (times > peaks[0] - PERIOD / 2) & (times <= peaks[0] + PERIOD / 2)

    assert tip_x.max() == pytest.approx(2 * STATIC_TIP, rel=0.05), "a step load's overshoot"
    np.testing.assert_allclose(
        tip_x[one_period].mean(), STATIC_TIP, rtol=MEAN_RTOL, err_msg="mean tip x [m]"
    )
