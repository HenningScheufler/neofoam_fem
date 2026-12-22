"""``@solid_case``: a solid case as a GEMSEO discipline, validated, cached, failing cleanly."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("gemseo")

from neofoam_fem.fields.bc import Convection, HeatFlux  # noqa: E402
from neofoam_fem.io.base import Io, Var  # noqa: E402
from neofoam_fem.mesh.configs import Rectangle  # noqa: E402
from neofoam_fem.optimization.discipline import CaseFailedError, solid_case  # noqa: E402
from neofoam_fem.solid.configs import Material, SolidCase, ThermalSettings  # noqa: E402

K, L = 50.0, 0.05


class Slab(Io):
    q: float = Var(2e4, 0.0, 1e6, "W/m^2", "heat flux in")
    h: float = Var(500.0, 1.0, 1e5, "W/(m^2 K)", "heat transfer coefficient out")


class SolidQoI(Io):
    u_max: float = Var(0.0, 0.0, 1.0, "m", "maximum displacement")


class SlabQoI(Io):
    T_max: float = Var(300.0, 0.0, 2000.0, "K", "maximum temperature")


@solid_case(inputs=Slab, outputs=SlabQoI)
def slab(x: Slab) -> SolidCase:
    return SolidCase(
        mesh=Rectangle(lengths=(L, 0.01), cells=(8, 1)),
        material=Material(k=K),
        thermal=ThermalSettings(
            patches={"xmin": HeatFlux(q=x.q), "xmax": Convection(h=x.h, T_inf=300.0)}
        ),
    )


@pytest.fixture
def slab_case(tmp_path: Path):  # type: ignore[no-untyped-def]
    """The module's case, cached in ``tmp_path``; each evaluation in a fresh process."""
    slab.run_root = tmp_path
    yield slab
    slab.run_root = None


def test_discipline_evaluates_the_analytic_slab(slab_case, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from gemseo import create_scenario  # noqa: PLC0415

    from neofoam_fem.io.base import design_space  # noqa: PLC0415

    discipline = slab_case.discipline()

    out = discipline.execute({"q": np.array([1e4]), "h": np.array([1000.0])})
    assert out["T_max"][0] == pytest.approx(300.0 + 1e4 / 1000.0 + 1e4 * L / K)
    run = next(tmp_path.glob("slab-*"))
    assert (run / "outputs.json").is_file()
    assert json.loads((run / "resources.json").read_text())["peak_rss_MB"] > 0

    # a cached point is not recomputed
    (run / "outputs.json").write_text(json.dumps({"T_max": 1.0}))
    assert slab_case.evaluate(q=1e4, h=1000.0) == {"T_max": 1.0}

    # a small DOE over the design space built from the model
    scenario = create_scenario(
        [discipline],
        "T_max",
        design_space(Slab, fix=["h"]),
        formulation_name="DisciplinaryOpt",
        scenario_type="DOE",
    )
    scenario.execute(algo_name="CustomDOE", samples=np.array([[0.0], [5e3], [2e4]]))
    # q = 0: no heat, the slab sits at the coolant temperature
    assert scenario.optimization_result.f_opt == pytest.approx(300.0, abs=1e-6)


def test_inputs_are_validated_and_bad_outputs_fail(slab_case) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        slab_case.evaluate(q=-1.0)
    # T_max = 300 + 1e6/1 + 1e6 * 0.05 / 50 > 2000 K: outside the output limits
    with pytest.raises(CaseFailedError):
        slab_case.evaluate(q=1e6, h=1.0)
    with pytest.raises(CaseFailedError, match="delete"):
        slab_case.evaluate(q=1e6, h=1.0)


def _rss_mb() -> float:
    return int(Path("/proc/self/statm").read_text().split()[1]) * 4096 / 2**20


def test_in_process_evaluations_do_not_leak_memory() -> None:
    """Five in-process 3D thermoelastic solves (P2, LU): resident memory stays flat."""
    from neofoam_fem.fields.bc import Fixed, Traction  # noqa: PLC0415
    from neofoam_fem.mesh.configs import Box  # noqa: PLC0415
    from neofoam_fem.solid.configs import MechanicalSettings  # noqa: PLC0415

    class Load(Io):
        t: float = Var(1e4, 0.0, 1e6, "Pa", "traction")

    def beam(x: Load) -> SolidCase:
        return SolidCase(
            mesh=Box(lengths=(1.0, 0.1, 0.1), cells=(30, 3, 3), hexahedral=False),
            mechanical=MechanicalSettings(
                degree=2, patches={"xmin": Fixed(), "xmax": Traction(value=(0, 0, -x.t))}
            ),
        )

    case = solid_case(inputs=Load, outputs=SolidQoI, isolate=False)(beam)
    case.evaluate(t=1e4)  # JIT, MUMPS and PETSc set up once
    before = _rss_mb()
    for i in range(5):
        case.evaluate(t=1e4 * (i + 2))
    growth = _rss_mb() - before
    print(f"RSS growth over 5 solves: {growth:.1f} MB")
    assert growth < 200.0
