"""Linear (thermo)elasticity against analytic solutions: a thermally loaded bar (free: no
stress; axially restrained: sigma = -E alpha dT) and a cantilever (Euler-Bernoulli)."""

from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from neofoam_fem.fields.bc import Fixed, FixedComponents, FixedTemperature, Traction  # noqa: E402
from neofoam_fem.mesh.configs import Box, Rectangle  # noqa: E402
from neofoam_fem.solid.configs import (  # noqa: E402
    Material,
    MechanicalSettings,
    SolidCase,
    ThermalSettings,
)
from neofoam_fem.solid.region import SolidRegion  # noqa: E402

AL = Material()  # E = 68.9 GPa, nu = 0.33, alpha = 23.6e-6 1/K
T_REF, DT = 293.15, 100.0
BAR = Box(lengths=(1.0, 0.1, 0.1), cells=(10, 2, 2))
HOT = {p: FixedTemperature(T=T_REF + DT) for p in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}


def _bar(patches: dict) -> SolidRegion:  # type: ignore[type-arg]
    case = SolidCase(
        mesh=BAR,
        material=AL,
        thermal=ThermalSettings(patches=HOT),
        mechanical=MechanicalSettings(T_ref=T_REF, patches=patches),
    )
    return SolidRegion(case)


def test_free_thermal_expansion_is_stress_free() -> None:
    # symmetry planes only: no rigid body motion, no restraint
    solid = _bar(
        {
            "xmin": FixedComponents(components=("x",)),
            "ymin": FixedComponents(components=("y",)),
            "zmin": FixedComponents(components=("z",)),
        }
    )
    result = solid.run()

    strain = AL.alpha * DT
    u = solid.mechanical.u.x.array.reshape(-1, 3)
    x = solid.mechanical.V.tabulate_dof_coordinates()
    assert np.max(np.abs(u - strain * x)) < 1e-12
    assert result.von_mises_max < 1e-6 * AL.E * strain
    assert result.u_max == pytest.approx(strain * np.linalg.norm([1.0, 0.1, 0.1]), rel=1e-9)


def test_axially_restrained_bar_has_sigma_minus_e_alpha_dt() -> None:
    solid = _bar(
        {
            "xmin": FixedComponents(components=("x",)),
            "xmax": FixedComponents(components=("x",)),
            "ymin": FixedComponents(components=("y",)),
            "zmin": FixedComponents(components=("z",)),
        }
    )
    result = solid.run()

    sigma_xx = solid.mechanical.stress_component(0, 0).x.array
    exact = -AL.E * AL.alpha * DT  # -162.6 MPa
    assert np.max(np.abs(sigma_xx - exact)) < 1e-9 * abs(exact)
    assert np.max(np.abs(solid.mechanical.stress_component(1, 1).x.array)) < 1e-6 * abs(exact)
    assert result.von_mises_max == pytest.approx(abs(exact), rel=1e-9)


@pytest.mark.parametrize("plane", ["stress", "strain"])
def test_restrained_plate_in_2d(plane: str) -> None:
    case = SolidCase(
        mesh=Rectangle(lengths=(1.0, 0.1), cells=(10, 2)),
        material=AL,
        thermal=ThermalSettings(
            patches={p: FixedTemperature(T=T_REF + DT) for p in ("xmin", "xmax")}
        ),
        mechanical=MechanicalSettings(
            T_ref=T_REF,
            plane=plane,
            patches={
                "xmin": FixedComponents(components=("x",)),
                "xmax": FixedComponents(components=("x",)),
                "ymin": FixedComponents(components=("y",)),
            },
        ),
    )
    solid = SolidRegion(case)
    solid.run()

    sigma_xx = solid.mechanical.stress_component(0, 0).x.array
    E, nu, a = AL.E, AL.nu, AL.alpha
    # plane stress: uniaxial; plane strain: eps_zz = 0 as well, so sigma_xx = -E a dT / (1 - nu)
    exact = -E * a * DT if plane == "stress" else -E * a * DT / (1 - nu)
    assert np.max(np.abs(sigma_xx - exact)) < 1e-8 * abs(exact)


def test_cantilever_tip_deflection_matches_euler_bernoulli() -> None:
    L, b, h, P = 1.0, 0.05, 0.05, 100.0  # slender (L/h = 20): shear deflection ~0.2 %
    case = SolidCase(
        mesh=Box(lengths=(L, b, h), cells=(40, 2, 2)),
        material=AL,
        mechanical=MechanicalSettings(
            degree=2,
            patches={"xmin": Fixed(), "xmax": Traction(value=(0.0, 0.0, -P / (b * h)))},
        ),
    )
    solid = SolidRegion(case)
    solid.run()

    u = solid.mechanical.u.x.array.reshape(-1, 3)
    x = solid.mechanical.V.tabulate_dof_coordinates()
    tip = np.isclose(x[:, 0], L)
    deflection = -u[tip, 2].mean()
    exact = P * L**3 / (3 * AL.E * b * h**3 / 12)
    assert deflection == pytest.approx(exact, rel=1e-2)


def test_iterative_solver_matches_the_direct_one() -> None:
    def cantilever(linear_solver: str) -> np.ndarray:
        case = SolidCase(
            mesh=Box(lengths=(1.0, 0.1, 0.1), cells=(20, 2, 2), hexahedral=False),
            material=AL,
            thermal=ThermalSettings(patches={"xmax": FixedTemperature(T=T_REF + DT)}),
            mechanical=MechanicalSettings(
                T_ref=T_REF,
                degree=2,
                linear_solver=linear_solver,
                patches={"xmin": Fixed(), "zmax": Traction(value=(0.0, 0.0, -1e4))},
            ),
        )
        solid = SolidRegion(case)
        solid.run()
        u = solid.mechanical.u.x.array.copy()
        solid.close()
        return u

    direct, iterative = cantilever("direct"), cantilever("iterative")
    assert np.max(np.abs(iterative - direct)) < 1e-7 * np.max(np.abs(direct))


@pytest.mark.neofoam
def test_elastic_solver_spec_runs_the_cantilever_example(tmp_path, monkeypatch):
    pytest.importorskip("neofoam.framework.coupling", exc_type=ImportError)

    from neofoam_fem.solver.elasticSolid import elasticSolid  # noqa: PLC0415

    example = Path(__file__).resolve().parents[3] / "examples/elastic_cantilever"
    case = copytree(example, tmp_path / "case")
    monkeypatch.chdir(case)
    ctx = elasticSolid.instantiate().run()
    model = ctx.models["solid"]
    model.close_output()
    region = model.region
    assert region.thermal is None
    assert region.mechanical.u.x.array.reshape(-1, 2)[:, 1].min() < 0
