"""Resolve field files and numerical options into the solid runtime model."""

import csv
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import yaml
from pydantic import AliasChoices, Field

from neofoam_fem.fields.bc import MechanicalBC, ThermalBC, TimeFactor
from neofoam_fem.io.base import Io
from neofoam_fem.io.field_io import FieldIO, UniformData
from neofoam_fem.linear_solvers import FemNumerics
from neofoam_fem.solid.configs import SolidCase

PetscValue = str | int | float | bool


class Numerics(Io):
    degree: int = Field(1, ge=1, le=3)
    family: Literal["Lagrange"] = "Lagrange"
    petsc_options: dict[str, PetscValue] = Field(default_factory=dict)


class ThermalNumerics(Numerics):
    scheme: Literal["backward_euler"] = "backward_euler"


class MechanicalNumerics(Numerics):
    linear_solver: Literal["direct", "iterative"] = "direct"
    density_petsc_options: dict[str, PetscValue] = Field(default_factory=dict)
    alpha_m: float = Field(0.2, ge=0, lt=1)
    alpha_f: float = Field(0.4, ge=0, lt=1)
    contact_iterations: int = Field(50, ge=1, le=1000)


class NumericsConfig(Io):
    fem: FemNumerics | None = None
    thermal: ThermalNumerics | None = None
    mechanical: MechanicalNumerics | None = None


class TemperatureField(Io):
    internalField: float = Field(293.15, ge=0)
    boundaryField: dict[str, ThermalBC] = Field(default_factory=dict)


class DisplacementField(Io):
    internalField: tuple[float, ...] = (0.0, 0.0, 0.0)
    boundaryField: dict[str, MechanicalBC] = Field(default_factory=dict)


class CsvFactor(Io):
    source: Literal["csv"]
    file: Path
    time_column: str = Field(validation_alias=AliasChoices("time_column", "timeColumn"))
    value_column: str = Field(validation_alias=AliasChoices("value_column", "valueColumn"))
    interpolation: Literal["linear"] = "linear"
    period: float | None = None

    def load(self, root: Path) -> dict[str, Any]:
        with (root / self.file).open(newline="") as stream:
            rows = csv.DictReader(stream)
            points = [(float(row[self.time_column]), float(row[self.value_column])) for row in rows]
        return TimeFactor(points=points, period=self.period).model_dump()


def read_yaml(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(path.read_text()))


def load_split_case(root: Path, region: str | None = None) -> SolidCase:
    region = "" if region is None or region == "region0" else region
    physics = read_yaml(root / "constant" / region / "solid.yaml")
    control_path = root / "system/controlDict.yaml"
    control = read_yaml(control_path) if control_path.exists() else {}
    io = FieldIO.model_validate(control.get("fieldIO", {}))
    data = UniformData(root / io.reader.file) if io.reader else None
    dim = {"interval": 1, "rectangle": 2}.get(
        physics.get("mesh", {}).get("type"), physics.get("mesh", {}).get("gdim", 3)
    )
    numerics = NumericsConfig.model_validate(read_yaml(root / "system" / region / "numerics.yaml"))
    for name, field_name, schema in (
        ("thermal", "T", TemperatureField),
        ("mechanical", "D", DisplacementField),
    ):
        settings = physics.get(name)
        options = getattr(numerics, name)
        if settings is None:
            if options is not None:
                raise ValueError(f"numerics configured for inactive {name} problem")
            continue
        if options is None:
            raise ValueError(f"numerics missing for active {name} problem")
        field = read_yaml(root / "0" / region / f"{field_name}.yaml")
        if data:
            field = external_field(root, data, field_name, field, dim)
        for bc in field.get("boundaryField", {}).values():
            factor = bc.get("factor")
            if isinstance(factor, dict) and factor.get("source") == "csv":
                bc["factor"] = CsvFactor.model_validate(factor).load(root)
        field_config = schema.model_validate(field)
        option_values = options.model_dump(exclude={"scheme"})
        initial_key = "T_init" if name == "thermal" else "initial_displacement"
        overlap = settings.keys() & (
            option_values.keys() | {"patches", initial_key, "dt", "end_time"}
        )
        if overlap:
            raise ValueError(
                f"move {name} settings out of solid.yaml: {', '.join(sorted(overlap))}"
            )
        settings.update(option_values, patches=field_config.boundaryField)
        settings[initial_key] = field_config.internalField
    return SolidCase.model_validate(physics)


def external_field(
    root: Path, data: UniformData, name: str, field: dict[str, Any], dim: int
) -> dict[str, Any]:
    if field.keys() != {"boundaryField"}:
        raise ValueError(f"{name}.yaml must contain only boundaryField")
    thermal = name == "T"
    patches = {}
    for patch, config in field["boundaryField"].items():
        bc = dict(config)
        kind = bc.pop("type", None)
        prefix = f"{name}/{patch}/"
        resolved = {"type": kind}
        natural = ("zeroGradient", "symmetry") if thermal else ("tractionFree",)
        if kind in natural:
            if bc:
                raise ValueError(f"Unexpected options for {prefix}")
            continue
        if thermal:
            if kind in ("fixedValue", "fixedTemperature"):
                resolved = dict(type="fixedTemperature", T=data.read(prefix + "value"))
            elif kind in ("heatFlux", "convection"):
                if kind == "heatFlux":
                    series = bc.pop("timeSeries", None)
                    if series is None:
                        resolved["q"] = data.read(prefix + "q")
                    else:
                        factor = CsvFactor.model_validate({"source": "csv", **series})
                        resolved.update(q=1.0, factor=factor.load(root))
                if kind == "convection" or bc.pop("convection", False):
                    for key in ("h", "T_inf"):
                        resolved[key] = data.read(prefix + key)
        elif kind in ("fixedValue", "displacement", "traction"):
            traction = kind == "traction"
            resolved = dict(
                type="traction" if traction else "displacement",
                value=data.read(prefix + ("traction" if traction else "value"), dim),
            )
        elif kind == "pressure":
            resolved["p"] = data.read(prefix + "pressure")
        elif kind in ("fixedComponents", "symmetry"):
            components = bc.pop("components", None)
            if (
                kind == "symmetry"
                and components is None
                and patch
                in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax", "cut_x", "cut_y", "cut_z")
            ):
                components = [patch.removeprefix("cut_")[0]]
            if not components:
                raise ValueError(f"{prefix} requires constrained Cartesian components")
            resolved = dict(type="fixedComponents", components=components)
            if kind == "fixedComponents":
                resolved["values"] = np.atleast_1d(
                    data.read(prefix + "value", len(components))
                ).tolist()
        if bc:
            raise ValueError(f"Unexpected options for {prefix}: {list(bc)}")
        patches[patch] = resolved
    initial: float | tuple[float, ...] | list[float] = data.read(
        name + "/internalField", 1 if thermal else dim
    )
    if not thermal and dim == 1:
        initial = [cast(float, initial)]
    return dict(internalField=initial, boundaryField=patches)
