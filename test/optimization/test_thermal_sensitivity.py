"""The temperature gradients against central differences of the solve itself."""

from typing import Any

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from neofoam_fem.fields.bc import Convection, FixedTemperature, HeatFlux  # noqa: E402
from neofoam_fem.mesh.configs import Box, Rectangle  # noqa: E402
from neofoam_fem.mesh.solid_mesh import create_mesh  # noqa: E402
from neofoam_fem.optimization.objectives import MeanTemperature, TemperatureNorm  # noqa: E402
from neofoam_fem.optimization.thermal_sensitivity import (  # noqa: E402
    objective_gradient,
    objective_value,
)
from neofoam_fem.solid.configs import Material, SolidCase, ThermalSettings  # noqa: E402
from neofoam_fem.solid.region import SolidRegion  # noqa: E402

PATCHES = {
    "xmin": FixedTemperature(T=300.0),
    "xmax": HeatFlux(q=2.0e4),
    "ymin": Convection(h=500.0, T_inf=280.0),
    "ymax": HeatFlux(q=5.0e3, h=50.0, T_inf=310.0),
}
MESHES = {
    "triangles": Rectangle(lengths=(0.2, 0.1), cells=(6, 4), quadrilateral=False),
    "box": Box(lengths=(0.2, 0.1, 0.1), cells=(3, 2, 2)),
}
OBJECTIVES = {
    "mean": MeanTemperature(),
    "norm": TemperatureNorm(patch="ymax", power=100.0),
}


def _solved(mesh: Any, degree: int, step: float = 0.0, source: float = 1e5, q: float = 0.0) -> Any:
    patches = PATCHES | {"xmax": HeatFlux(q=2.0e4 + q)}
    settings = ThermalSettings(patches=patches, source=source, degree=degree)
    case = SolidCase(mesh=mesh, material=Material(k=20.0), thermal=settings)
    solid = create_mesh(mesh)
    x = solid.mesh.geometry.x
    x[:] = x + step * _movement(x)
    region = SolidRegion(case, mesh=solid)
    region.solve()
    return region.thermal


def _movement(x: np.ndarray) -> np.ndarray:
    """A smooth field that also moves and bends every patch; none out of the plane at z = 0."""
    a, b, c = 10 * x.T
    return np.stack([np.sin(a + b), np.cos(a - 2 * b) + c, c * (1 + a)], axis=1)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("name", OBJECTIVES)
def test_the_gradients_match_central_differences(name: str, mesh: str, degree: int) -> None:
    spec, objective = MESHES[mesh], OBJECTIVES[name]
    problem = _solved(spec, degree)

    value, gradients = objective_gradient(problem, objective)

    def slope(argument: str, step: float) -> float:
        values = []
        for sign in (1.0, -1.0):
            change = {argument: sign * step + (1e5 if argument == "source" else 0.0)}
            values.append(objective_value(_solved(spec, degree, **change), objective))
        return (values[0] - values[1]) / (2 * step)

    solid = problem.region.mesh.mesh
    order = np.argsort(solid.geometry.input_global_indices)
    movement = _movement(solid.geometry.x[order])[:, : solid.geometry.dim]
    assert value == pytest.approx(objective_value(problem, objective), rel=1e-12)
    assert (gradients["nodes"] * movement).sum() == pytest.approx(slope("step", 1e-6), rel=1e-5)
    # the mean is linear in these, the norm nearly
    assert gradients["source"] == pytest.approx(slope("source", 1e2), rel=1e-5)
    assert gradients["heat_flux/xmax"] == pytest.approx(slope("q", 10.0), rel=1e-5)
    assert set(gradients) == {"nodes", "source", "heat_flux/xmax", "heat_flux/ymax"}


def test_the_norm_lies_just_below_the_highest_temperature() -> None:
    problem = _solved(MESHES["triangles"], 2)
    facets = problem.region.mesh.facets("ymax")
    from dolfinx import fem  # noqa: PLC0415

    dofs = fem.locate_dofs_topological(problem.V, 1, facets)
    highest = problem.T.x.array[dofs].max()

    low, high = (
        objective_value(problem, TemperatureNorm(patch="ymax", power=p)) for p in (10.0, 1000.0)
    )

    assert low < high < highest
    assert high == pytest.approx(highest, rel=0.01)
