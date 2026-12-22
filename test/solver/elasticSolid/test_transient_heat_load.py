"""Heat loads over time: the energy put in, the analytical slab, and repeated stops whose time
steps change between braking and cooling, on one and on four processes."""

import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

pytest.importorskip("dolfinx")
pytest.importorskip("neofoam.postprocess", exc_type=ImportError)

from neofoam_fem.algorithms.time_steps import TimePhase, next_step  # noqa: E402
from neofoam_fem.fields.bc import HeatFlux, TimeFactor  # noqa: E402
from neofoam_fem.mesh.configs import Box, Interval  # noqa: E402
from neofoam_fem.postprocess import SolidSurface  # noqa: E402
from neofoam_fem.solid.configs import (  # noqa: E402
    Material,
    MechanicalSettings,
    SolidCase,
    ThermalSettings,
)
from neofoam_fem.solid.region import SolidRegion  # noqa: E402

IRON = Material(E=110e9, nu=0.26, alpha=11e-6, k=50.0, rho=7200.0, cp=500.0)
RHO_CP = IRON.rho * IRON.cp
STOP = TimeFactor(points=[(0.0, 1.0), (4.0, 0.0)], period=60.0)
MPIRUN = shutil.which("mpirun", path=str(Path(sys.executable).parent))


def _slab(length: float, cells: int, flux: HeatFlux, dt: float, end: float) -> SolidRegion:
    thermal = ThermalSettings(
        transient=True, T_init=300.0, dt=dt, end_time=end, patches={"xmin": flux}
    )
    mesh = Interval(length=length, cells=cells)
    return SolidRegion(SolidCase(mesh=mesh, material=IRON, thermal=thermal))


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (0.0, 4.0, 0.5),
        (1.0, 2.0, 0.625),
        (3.0, 5.0, 0.0625),  # the corner lies inside
        (59.0, 61.0, 0.4375),  # so does the jump from one stop to the next
        (0.0, 600.0, 2.0 / 60.0),
    ],
)
def test_the_mean_of_a_factor_is_exact(start: float, end: float, expected: float) -> None:
    assert STOP.mean(start, end) == pytest.approx(expected, rel=1e-12)


def test_a_factor_is_constant_outside_its_points_and_may_jump() -> None:
    factor = TimeFactor(points=[(1.0, 2.0), (2.0, 2.0), (2.0, 5.0), (3.0, 5.0)])

    assert factor.mean(0.0, 1.0) == pytest.approx(2.0)
    assert factor.mean(1.5, 2.5) == pytest.approx(3.5)
    assert factor.mean(3.0, 9.0) == pytest.approx(5.0)


@pytest.mark.parametrize(
    "factor",
    [
        {"points": []},
        {"points": [[2.0, 1.0], [1.0, 0.0]]},
        {"points": [[0.0, 1.0], [70.0, 0.0]], "period": 60.0},
    ],
)
def test_a_wrong_factor_is_refused(factor: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TimeFactor.model_validate(factor)


def test_a_factor_needs_a_transient_run() -> None:
    with pytest.raises(ValidationError, match="transient"):
        ThermalSettings(patches={"xmin": HeatFlux(q=1.0, factor=STOP)})


@pytest.mark.parametrize("dt", [0.25, 3.0])
def test_the_slab_stores_the_heat_put_in_whatever_the_step(dt: float) -> None:
    solid = _slab(0.02, 20, HeatFlux(q=2e6, factor=STOP), dt, end=6.0)

    result = solid.run()

    stored = RHO_CP * 0.02 * (result.T_mean - 300.0)
    assert stored == pytest.approx(2e6 * 4.0 / 2, rel=1e-10)


def test_a_constant_flux_heats_the_slab_as_the_series_solution() -> None:
    """Carslaw and Jaeger, 3.8: one side heated, the other insulated."""
    L, q, end = 0.02, 1e6, 2.0
    solid = _slab(L, 80, HeatFlux(q=q), dt=0.005, end=end)

    solid.run()

    x = solid.thermal.V.tabulate_dof_coordinates()[:, 0]
    s, fourier = 1.0 - x / L, IRON.k / RHO_CP * end / L**2
    series = sum(
        (-1) ** n / n**2 * math.exp(-((n * math.pi) ** 2) * fourier) * np.cos(n * math.pi * s)
        for n in range(1, 50)
    )
    rise = q * L / IRON.k * (fourier + (3 * s**2 - 1) / 6 - 2 / math.pi**2 * series)
    assert np.abs(solid.thermal.T.x.array - 300.0 - rise).max() < 2e-3 * rise.max()


def test_flux_and_convection_on_one_patch_reach_their_balance() -> None:
    """All the heat leaves again through the same patch: ``T = T_inf + q / h``."""
    flux = HeatFlux(q=2e4, h=200.0, T_inf=310.0)
    thermal = ThermalSettings(patches={"zmin": flux})
    case = SolidCase(
        mesh=Box(lengths=(0.1, 0.1, 0.02), cells=(2, 2, 3)), material=IRON, thermal=thermal
    )
    solid = SolidRegion(case)

    result = solid.run()

    assert (result.T_min, result.T_max) == pytest.approx((410.0, 410.0), rel=1e-9)
    assert solid.thermal.heat_flow("zmin") == pytest.approx(0.0, abs=1e-6 * 2e4 * 0.01)


def _steps(phases: list[TimePhase], end: float) -> list[float]:
    times = [0.0]
    while times[-1] < end - 1e-9:
        times.append(times[-1] + next_step(phases, times[-1], end))
    return times


def test_steps_land_on_the_ends_of_the_phases() -> None:
    phases = [TimePhase(duration=4.0, deltaT=0.25), TimePhase(duration=56.0, deltaT=4.0)]

    times = _steps(phases, 600.0)

    assert len(times) == 1 + 10 * (16 + 14)
    stops = [60.0 * n + t for n in range(10) for t in (0.0, 4.0)]
    assert all(min(abs(t - s) for t in times) < 1e-9 for s in stops)


def test_a_step_that_does_not_fit_is_shortened() -> None:
    phases = [TimePhase(duration=1.0, deltaT=0.3), TimePhase(duration=9.0, deltaT=4.0)]

    times = _steps(phases, 12.0)

    np.testing.assert_allclose(np.diff(times[:8]), [0.25] * 4 + [3.0] * 3)
    np.testing.assert_allclose(np.diff(times[7:]), [0.25] * 4 + [1.0])


CONTROL = {
    "startTime": 0.0,
    "endTime": 180.0,
    "deltaT": 1.0,
    "writeControl": "runTime",
    "writeInterval": 60.0,
    "timeSteps": [{"duration": 4.0, "deltaT": 0.25}, {"duration": 56.0, "deltaT": 4.0}],
}
HELD = {
    **{side: {"type": "fixedComponents", "components": ["x"]} for side in ("xmin", "xmax")},
    **{side: {"type": "fixedComponents", "components": ["y"]} for side in ("ymin", "ymax")},
    "zmin": {"type": "fixedComponents", "components": ["z"]},
}
LENGTHS, Q = (0.04, 0.03, 0.02), 2e6


TABLES = {
    "T_integral": ({"type": "solidField", "field": "T"}, "volIntegrate"),
    "T_pads": ({"type": "solidPatch", "field": "T", "patch": "zmax"}, "max"),
    "T_surface": ({"type": "solidSurface", "field": "T", "patch": "zmax"}, "max"),
    "T_surface_integral": (
        {"type": "solidSurface", "field": "T", "patch": "zmax"},
        "surfIntegrate",
    ),
    "von_mises": ({"type": "solidSurface", "field": "von_mises", "patch": "zmax"}, "max"),
    "tension": ({"type": "solidSurface", "field": "principal_max", "patch": "zmax"}, "max"),
    "T_pads_integral": ({"type": "solidPatch", "field": "T", "patch": "zmax"}, "surfIntegrate"),
}


def _run(case: Path, processes: int, pads: dict[str, Any]) -> np.ndarray:
    """Three stops from the case files; the time and the value of each table, by steps."""
    files = {
        "system/controlDict.yaml": CONTROL,
        "system/postProcess.yaml": {
            "tables": [
                {"name": name, "source": source, "pipeline": [{"type": node}]}
                for name, (source, node) in TABLES.items()
            ]
        },
        "constant/solid.yaml": {
            "mesh": {"type": "box", "lengths": list(LENGTHS), "cells": [4, 3, 6]},
            "material": IRON.model_dump(),
            "thermal": {"degree": 2, "transient": True, "T_init": 300.0, "patches": {"zmax": pads}},
            "mechanical": {"degree": 2, "patches": HELD},
        },
    }
    for name, content in files.items():
        (case / name).parent.mkdir(parents=True, exist_ok=True)
        (case / name).write_text(yaml.safe_dump(content))
    assert MPIRUN is not None
    command = [MPIRUN, "--oversubscribe", "--bind-to", "none", "-n", str(processes)]
    run = subprocess.run(
        [*command, sys.executable, "-c", "from neofoam_fem.solver.elasticSolid import run; run()"],
        cwd=case,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    time, *values = (
        np.loadtxt(case / f"postProcessing/{name}.csv", delimiter=",", skiprows=1).T
        for name in TABLES
    )
    return np.column_stack([*time, *(value for _, value in values)])


@pytest.mark.neofoam
@pytest.mark.skipif(MPIRUN is None, reason="no mpirun in the environment")
def test_every_stop_of_a_case_puts_in_the_same_energy(tmp_path: Path) -> None:
    pytest.importorskip("neofoam.framework.coupling", exc_type=ImportError)
    pads = {"type": "heatFlux", "q": Q, "factor": STOP.model_dump()}

    one = _run(tmp_path / "1", 1, pads)
    cooled = {**pads, "h": 80.0, "T_inf": 290.0}
    one_cooled, four_cooled = (_run(tmp_path / f"c{n}", n, cooled) for n in (1, 4))

    assert len(one) == 3 * (16 + 14)
    ends = np.isclose(one[:, 0][:, None], [60.0, 120.0, 180.0]).argmax(axis=0)
    heat = RHO_CP * np.diff(one[ends, 1], prepend=300.0 * math.prod(LENGTHS))
    np.testing.assert_allclose(heat, Q * 0.04 * 0.03 * 4.0 / 2, rtol=1e-6)
    np.testing.assert_allclose(four_cooled, one_cooled, rtol=1e-7)
    assert (one_cooled[ends, 1] < one[ends, 1]).all()


def _surface(region: SolidRegion, field: str, patch: str = "zmax") -> Any:
    ctx: Any = SimpleNamespace(models={"solid": SimpleNamespace(region=region)})
    return SolidSurface(field=field, patch=patch).resolve(ctx)


@pytest.mark.parametrize(("linear_solver", "hexahedral"), [("direct", False), ("iterative", True)])
def test_a_slab_held_sideways_has_the_analytical_stress_at_its_surface(
    linear_solver: str, hexahedral: bool
) -> None:
    """``sigma = -E alpha (T - T_ref) / (1 - nu)`` in both directions held, 0 across: heated, then
    cooled below ``T_ref``, which turns the pressure into tension."""
    settings = {"degree": 2, "patches": HELD, "T_ref": 300.0, "linear_solver": linear_solver}
    heated = ThermalSettings(
        transient=True,
        degree=2,
        T_init=300.0,
        patches={"zmax": HeatFlux(q=2e6, factor=TimeFactor(points=[(0.0, 1.0), (1.0, -1.0)]))},
    )
    case = SolidCase(
        mesh=Box(lengths=(0.01, 0.01, 0.02), cells=(2, 2, 32), hexahedral=hexahedral),
        material=IRON,
        thermal=heated,
        mechanical=MechanicalSettings.model_validate(settings),
    )
    solid = SolidRegion(case)
    seen = set()
    for step in range(1, 9):
        solid.time = 0.25 * step
        solid.start_step()
        solid.solve(0.25)

        T = _surface(solid, "T").field
        held = -IRON.E * IRON.alpha * (T - 300.0) / (1 - IRON.nu)
        tolerance = 0.02 * IRON.E * IRON.alpha * 100.0
        np.testing.assert_allclose(_surface(solid, "von_mises").field, abs(held), atol=tolerance)
        tension = _surface(solid, "principal_max").field
        np.testing.assert_allclose(tension, np.maximum(held, 0.0), atol=tolerance)
        seen.add(bool(held.mean() > 0))
    assert seen == {True, False}


def test_surface_points_give_the_exact_integral_and_the_normal() -> None:
    mesh = Box(lengths=(2.0, 1.0, 0.5), cells=(3, 2, 2), hexahedral=False)
    solid = SolidRegion(SolidCase(mesh=mesh, thermal=ThermalSettings(degree=2)))
    solid.thermal.T.interpolate(lambda x: x[0] ** 2 + x[1] * x[2])

    data = _surface(solid, "T")

    areas = data.geometry.face_area_magnitudes()
    assert data.field @ areas == pytest.approx(8 / 3 + 0.5 * 2.0 * 0.5, rel=1e-12)
    np.testing.assert_allclose(data.geometry.face_areas().sum(axis=0), [0, 0, 2.0], atol=1e-12)
    np.testing.assert_allclose(data.geometry.positions()[:, 2], 0.5)


def test_a_kept_factorisation_follows_the_time_step_and_the_load() -> None:
    """Steps of two sizes give what a new region gives that assembles for each of them."""
    solid = _slab(0.02, 20, HeatFlux(q=2e6, factor=STOP, h=500.0), 0.25, end=1.0)
    for end, dt in ((0.5, 0.5), (1.0, 0.5), (1.25, 0.25), (1.5, 0.25), (2.0, 0.5)):
        fresh = _slab(0.02, 20, HeatFlux(q=2e6, factor=STOP, h=500.0), dt, end=1.0)
        fresh.thermal.T.x.array[:] = solid.thermal.T.x.array
        for region in (solid, fresh):
            region.time = end
            region.start_step()
            region.solve(dt)
        np.testing.assert_allclose(solid.thermal.T.x.array, fresh.thermal.T.x.array, rtol=1e-12)
