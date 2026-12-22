"""NeoFOAM's in-situ tables (``system/postProcess.yaml``) on a elasticSolid region.

A cantilever 1 x 0.1 x 0.1 m, clamped at ``xmin``, with a 10 N shear load on ``xmax``: the
reaction of the clamp balances the load exactly, the traction integrated over the loaded end
gives the load back, and the root stress is the beam's M c / I. Two pressed blocks check the
contact source and a body selection. The run itself writes the tables as CSV files, and NeoFOAM's
MCP lists the solid sources."""

import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("neofoam.postprocess", exc_type=ImportError)

from neofoam.postprocess import Max, Mean, Pipeline, SurfIntegrate, VolIntegrate  # noqa: E402

from neofoam_fem.fields.bc import Fixed, Traction  # noqa: E402
from neofoam_fem.mesh.configs import Box  # noqa: E402
from neofoam_fem.postprocess import (  # noqa: E402
    SolidContact,
    SolidField,
    SolidPatch,
    SolidReaction,
)
from neofoam_fem.solid.configs import (  # noqa: E402
    Material,
    MechanicalSettings,
    SolidCase,
    ThermalSettings,
)
from neofoam_fem.solid.region import SolidRegion  # noqa: E402

pytestmark = pytest.mark.neofoam

LENGTH, SIDE, FORCE = 1.0, 0.1, 10.0  # m, m, N
STEEL = Material(E=200e9, nu=0.3)


def _ctx(region: SolidRegion) -> Any:
    return SimpleNamespace(models={"solid": SimpleNamespace(region=region)})


def _cantilever_spec() -> dict[str, Any]:
    return {
        "mesh": {"type": "box", "lengths": [LENGTH, SIDE, SIDE], "cells": [20, 4, 4]},
        "material": {"E": STEEL.E, "nu": STEEL.nu},
        "mechanical": {
            "degree": 2,
            "patches": {
                "xmin": {"type": "fixed"},
                "xmax": {"type": "traction", "value": [0.0, 0.0, -FORCE / SIDE**2]},
            },
        },
    }


@pytest.fixture(scope="module")
def cantilever() -> SolidRegion:
    mech = MechanicalSettings(
        degree=2,
        patches={"xmin": Fixed(), "xmax": Traction(value=(0.0, 0.0, -FORCE / SIDE**2))},
    )
    case = SolidCase(
        mesh=Box(lengths=(LENGTH, SIDE, SIDE), cells=(20, 4, 4)), material=STEEL, mechanical=mech
    )
    region = SolidRegion(case)
    region.mechanical.solve()  # type: ignore[union-attr]
    return region


def test_the_reaction_balances_the_load(cantilever: SolidRegion) -> None:
    (row,) = SolidReaction(patch="xmin").resolve(_ctx(cantilever)).values

    np.testing.assert_allclose(row.value, [0.0, 0.0, FORCE], rtol=0, atol=1e-8 * FORCE)


def test_the_integrated_traction_is_the_load(cantilever: SolidRegion) -> None:
    pipeline = Pipeline(source=SolidPatch(field="traction", patch="xmax")) | SurfIntegrate()

    (row,) = pipeline.compute(_ctx(cantilever)).values

    # cell-mean stresses at the loaded end: the shear load within a few per cent
    np.testing.assert_allclose(row.value, [0.0, 0.0, -FORCE], rtol=0, atol=0.05 * FORCE)


def test_the_highest_stress_is_the_root_bending_stress(cantilever: SolidRegion) -> None:
    pipeline = Pipeline(source=SolidField(field="von_mises")) | Max()

    (row,) = pipeline.compute(_ctx(cantilever)).values

    # cell means sit inside the section and away from the root: below M c / I, not far below
    root = FORCE * LENGTH * (SIDE / 2) / (SIDE**4 / 12)
    assert 0.6 * root < row.value < root


def test_the_volume_integral_of_the_temperature_is_exact_for_degree_2() -> None:
    thermal = ThermalSettings(degree=2)
    region = SolidRegion(SolidCase(mesh=Box(cells=(2, 2, 2), hexahedral=False), thermal=thermal))
    region.thermal.T.interpolate(lambda x: x[0] ** 2 + x[1] * x[2])  # type: ignore[union-attr]

    (row,) = (Pipeline(source=SolidField(field="T")) | VolIntegrate()).compute(_ctx(region)).values

    assert row.value == pytest.approx(1 / 3 + 1 / 4, rel=1e-12)


def test_contact_force_and_a_body_selection(tmp_path: Path) -> None:
    from solver.elasticSolid.test_contact import P, _blocks, _contact_case  # noqa: PLC0415

    region = _contact_case(_blocks(tmp_path / "blocks.msh", glued=False), traction=-P)
    region.mechanical.solve()  # type: ignore[union-attr]
    ctx = _ctx(region)

    (force,) = SolidContact(quantity="force").resolve(ctx).values
    (area,) = SolidContact(quantity="area").resolve(ctx).values
    (reaction,) = SolidReaction(patch="bottom").resolve(ctx).values
    (upper,) = (
        (Pipeline(source=SolidField(field="von_mises", body="upper")) | Mean()).compute(ctx).values
    )

    load = P * 0.01**2
    assert force.group == ["upper_face", "lower_face"]
    assert force.value == pytest.approx(load, rel=1e-3)
    assert reaction.value[2] == pytest.approx(load, rel=1e-6)
    assert 0.9 * 0.01**2 < area.value <= 0.01**2 * (1 + 1e-9)
    assert upper.value == pytest.approx(P, rel=0.02)


@pytest.mark.parametrize(
    "command",
    [
        [sys.executable, "-m", "neofoam_fem.cli", "elasticSolid"],
        ["neofoam", "solver", "elasticsolid"],
    ],
)
def test_a_run_writes_the_declared_tables(tmp_path: Path, command: list[str]) -> None:
    (tmp_path / "constant").mkdir()
    (tmp_path / "system").mkdir()
    solid = _cantilever_spec()
    solid["thermal"] = {"degree": 2, "patches": {"xmin": {"type": "fixedTemperature", "T": 293.15}}}
    (tmp_path / "constant/solid.yaml").write_text(yaml.safe_dump(solid))
    control = {"startTime": 0.0, "endTime": 1.0, "deltaT": 1.0, "writeInterval": 1.0}
    (tmp_path / "system/controlDict.yaml").write_text(yaml.safe_dump(control))
    tables = [
        {"name": "reaction_clamp", "source": {"type": "solidReaction", "patch": "xmin"}},
        {
            "name": "von_mises_max",
            "source": {"type": "solidField", "field": "von_mises"},
            "pipeline": [{"type": "max"}],
        },
    ]
    (tmp_path / "system/postProcess.yaml").write_text(yaml.safe_dump({"tables": tables}))

    run = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    with open(tmp_path / "postProcessing/reaction_clamp.csv") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    *_, last = rows
    assert float(last[-1]) == pytest.approx(FORCE, rel=1e-8)
    assert (tmp_path / "postProcessing/von_mises_max.csv").is_file()
    assert (tmp_path / "results/solid.vtkhdf").is_file()


def test_mcp_lists_the_solid_sources() -> None:
    from neofoam.io.schema import post_catalog  # noqa: PLC0415

    from neofoam_fem import plugin  # noqa: F401, PLC0415

    types = {p.type for p in post_catalog() if p.family == "Source"}

    assert {"solidField", "solidPatch", "solidReaction", "solidContact"} <= types
