"""The shape gradient against finite differences of the solve itself.

The nodes of a small mesh all move along a smooth field, so the test covers every term: the
stress, the size and normal of the patches, the stiffness, the loads and the supports. The
gradient is the exact derivative of the discrete solution, so the tolerance only covers the
central difference.
"""

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from neofoam_fem.fields.bc import (  # noqa: E402
    Fixed,
    FixedComponents,
    FixedTemperature,
    Pressure,
    Traction,
)
from neofoam_fem.mesh.configs import Box, Rectangle  # noqa: E402
from neofoam_fem.mesh.solid_mesh import create_mesh  # noqa: E402
from neofoam_fem.optimization.objectives import StressNorm  # noqa: E402
from neofoam_fem.optimization.sensitivity import objective_gradient  # noqa: E402
from neofoam_fem.solid.configs import (  # noqa: E402
    Material,
    MechanicalSettings,
    SolidCase,
    ThermalSettings,
)
from neofoam_fem.solid.region import SolidRegion  # noqa: E402

NORM = StressNorm(patch="ymax", power=20.0)
STEP = 1e-6
PLATE = Rectangle(lengths=(2.0, 1.0), cells=(6, 4), quadrilateral=False)
BLOCK = Box(lengths=(2.0, 1.0, 1.0), cells=(3, 2, 2))
PLATE_LOADS = {
    "xmin": Fixed(),
    "xmax": Traction(value=(1e6, 3e5)),
    "ymax": Pressure(p=2e5),
}
BLOCK_LOADS = {
    "xmin": Fixed(),
    "xmax": Traction(value=(1e6, 3e5, 2e5)),
    "ymax": Pressure(p=2e5),
}
CASES = {
    "plane_stress": SolidCase(
        mesh=PLATE, mechanical=MechanicalSettings(patches=PLATE_LOADS, plane="stress", degree=2)
    ),
    "plane_strain_with_gravity": SolidCase(
        mesh=PLATE,
        material=Material(rho=1e4),
        mechanical=MechanicalSettings(patches=PLATE_LOADS, gravity=(0.0, -9.81)),
    ),
    "three_dimensional": SolidCase(mesh=BLOCK, mechanical=MechanicalSettings(patches=BLOCK_LOADS)),
}


def _movement(points: np.ndarray) -> np.ndarray:
    """A smooth field that also deforms the loaded patches."""
    x, y, z = points.T
    return 0.1 * np.stack([np.sin(2 * x + y), np.cos(x - 2 * y), np.sin(x + z) * z], axis=1)


def _solved(case: SolidCase, step: float) -> tuple[SolidRegion, np.ndarray]:
    """The case on its mesh moved by *step*, and the nodes' movement in the mesh's input order."""
    mesh = create_mesh(case.mesh)
    geometry = mesh.mesh.geometry
    movement = _movement(geometry.x)
    movement[:, geometry.dim :] = 0.0
    geometry.x[:] += step * movement
    region = SolidRegion(case, mesh=mesh)
    region.solve()
    ordered = np.empty_like(movement)
    ordered[geometry.input_global_indices] = movement
    return region, ordered[:, : geometry.dim]


@pytest.mark.parametrize("name", CASES)
def test_gradient_matches_a_central_difference(name: str) -> None:
    case = CASES[name]
    region, movement = _solved(case, 0.0)

    _, gradient = objective_gradient(region.mechanical, NORM)

    above, below = (
        objective_gradient(_solved(case, step)[0].mechanical, NORM)[0] for step in (STEP, -STEP)
    )
    assert (gradient["nodes"] * movement).sum() == pytest.approx(
        (above - below) / (2 * STEP), rel=1e-6
    )


def test_norm_of_a_uniform_stress_is_that_stress() -> None:
    supports = {
        "xmin": FixedComponents(components=("x",)),
        "ymin": FixedComponents(components=("y",)),
    }
    case = SolidCase(
        mesh=PLATE,
        mechanical=MechanicalSettings(
            patches=supports | {"xmax": Traction(value=(1e6, 0.0))}, plane="stress"
        ),
    )
    region, _ = _solved(case, 0.0)

    value, _ = objective_gradient(region.mechanical, NORM)

    assert value == pytest.approx(1e6, rel=1e-9)


def test_gradient_refuses_a_thermal_problem() -> None:
    """Its temperature depends on the shape too, which the gradient would leave out."""
    case = CASES["plane_stress"].model_copy(
        update={"thermal": ThermalSettings(patches={"xmin": FixedTemperature()})}
    )
    region, _ = _solved(case, 0.0)

    with pytest.raises(ValueError, match="does not support a thermal problem"):
        objective_gradient(region.mechanical, NORM)
