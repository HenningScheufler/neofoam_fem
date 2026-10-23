"""``@solid_case``: a solid case as a GEMSEO discipline, validated, cached, failing cleanly."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("gemseo")

from neofoam_mechanics.discipline import CaseFailedError, solid_case  # noqa: E402
from neofoam_mechanics.io import (  # noqa: E402
    Convection,
    HeatFlux,
    Io,
    Material,
    Rectangle,
    SolidCase,
    ThermalSettings,
    Var,
)

K, L = 50.0, 0.05


class Slab(Io):
    q: float = Var(2e4, 0.0, 1e6, "W/m^2", "heat flux in")
    h: float = Var(500.0, 1.0, 1e5, "W/(m^2 K)", "heat transfer coefficient out")


class SlabQoI(Io):
    T_max: float = Var(300.0, 0.0, 2000.0, "K", "maximum temperature")


def _slab(x: Slab) -> SolidCase:
    return SolidCase(
        mesh=Rectangle(lengths=(L, 0.01), cells=(8, 1)),
        material=Material(k=K),
        thermal=ThermalSettings(
            patches={"xmin": HeatFlux(q=x.q), "xmax": Convection(h=x.h, T_inf=300.0)}
        ),
    )


def test_discipline_evaluates_the_analytic_slab(tmp_path: Path) -> None:
    from gemseo import create_scenario

    from neofoam_mechanics.io import design_space

    slab = solid_case(inputs=Slab, outputs=SlabQoI, run_root=tmp_path)(_slab)
    discipline = slab.discipline()

    out = discipline.execute({"q": np.array([1e4]), "h": np.array([1000.0])})
    assert out["T_max"][0] == pytest.approx(300.0 + 1e4 / 1000.0 + 1e4 * L / K)
    assert len(list(tmp_path.glob("_slab-*/outputs.json"))) == 1

    # a cached point is not recomputed
    run = next(tmp_path.glob("_slab-*"))
    (run / "outputs.json").write_text(json.dumps({"T_max": 1.0}))
    assert slab.evaluate(q=1e4, h=1000.0) == {"T_max": 1.0}

    # a small DOE over the design space built from the model
    scenario = create_scenario(
        [discipline], "T_max", design_space(Slab, fix=["h"]), formulation_name="DisciplinaryOpt",
        scenario_type="DOE",
    )
    scenario.execute(algo_name="CustomDOE", samples=np.array([[0.0], [5e3], [2e4]]))
    # q = 0: no heat, the slab sits at the coolant temperature
    assert scenario.optimization_result.f_opt == pytest.approx(300.0, abs=1e-6)


def test_inputs_are_validated_and_bad_outputs_fail(tmp_path: Path) -> None:
    slab = solid_case(inputs=Slab, outputs=SlabQoI, run_root=tmp_path)(_slab)
    with pytest.raises(ValueError):
        slab.evaluate(q=-1.0)
    # T_max = 300 + 1e6/1 + 1e6 * 0.05 / 50 > 2000 K: outside the output limits
    with pytest.raises(CaseFailedError):
        slab.evaluate(q=1e6, h=1.0)
    with pytest.raises(CaseFailedError, match="delete"):
        slab.evaluate(q=1e6, h=1.0)
