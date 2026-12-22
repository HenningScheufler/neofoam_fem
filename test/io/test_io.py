"""``neofoam_fem.io.base``: Io models with limits and units, the solid case schema."""

import math

import pytest
from pydantic import ValidationError

from neofoam_fem.fields.bc import CoupledConduction, CoupledForce
from neofoam_fem.io.base import Io, Var, design_space, limits, unit
from neofoam_fem.mesh.configs import Box, Interval
from neofoam_fem.solid.configs import Material, MechanicalSettings, SolidCase, ThermalSettings


class Plate(Io):
    t: float = Var(8e-3, 4e-3, 20e-3, "m", "plate thickness")
    q: float = Var(2e4, 0.0, 1e5, "W/m^2", "heat flux")


def test_var_declares_default_limits_unit_and_description() -> None:
    field = Plate.model_fields["t"]
    assert Plate().t == 8e-3
    assert limits(field) == (4e-3, 20e-3)
    assert unit(field) == "m"
    assert field.description == "plate thickness"
    assert unit(Material.model_fields["E"]) == "Pa"
    assert limits(Material.model_fields["nu"]) == (0.0, 0.499)


@pytest.mark.parametrize("values", [{"t": 1e-3}, {"q": -1.0}, {"typo": 1.0}, {"q": math.nan}])
def test_io_refuses_out_of_range_unknown_and_non_finite(values: dict) -> None:  # type: ignore[type-arg]
    with pytest.raises(ValidationError):
        Plate(**values)


def test_material_limits() -> None:
    with pytest.raises(ValidationError):
        Material(nu=0.5)
    with pytest.raises(ValidationError):
        Material(E=-1.0)


def test_solid_case_from_yaml_like_data_with_discriminated_conditions() -> None:
    case = SolidCase.model_validate(
        {
            "mesh": {"type": "box", "lengths": [0.1, 0.05, 0.01], "cells": [10, 5, 2]},
            "thermal": {
                "patches": {
                    "zmax": {"type": "heatFlux", "q": 1e4},
                    "channel": {"type": "coupledConduction"},
                    "zmin": {"type": "convection", "h": 10, "T_inf": 300},
                }
            },
            "mechanical": {
                "patches": {"xmin": {"type": "fixed"}, "channel": {"type": "coupledForce"}}
            },
        }
    )
    assert isinstance(case.mesh, Box)
    assert isinstance(case.thermal.patches["channel"], CoupledConduction)
    assert isinstance(case.mechanical.patches["channel"], CoupledForce)
    with pytest.raises(ValidationError):
        SolidCase.model_validate(
            {"mesh": {"type": "box"}, "thermal": {"patches": {"a": {"type": "nonsense"}}}}
        )


def test_solid_case_needs_physics_and_elasticity_needs_2d() -> None:
    with pytest.raises(ValidationError):
        SolidCase(mesh=Box())
    with pytest.raises(ValidationError):
        SolidCase(mesh=Interval(), mechanical=MechanicalSettings())
    SolidCase(mesh=Interval(), thermal=ThermalSettings())


def test_design_space_from_a_model() -> None:
    pytest.importorskip("gemseo")
    space = design_space(Plate, fix=["q"], bounds={"t": (5e-3, 10e-3)})
    assert space.variable_names == ["t"]
    assert space.get_lower_bound("t")[0] == 5e-3
    with pytest.raises(ValueError):
        design_space(Plate, bounds={"t": (1e-3, 10e-3)})
