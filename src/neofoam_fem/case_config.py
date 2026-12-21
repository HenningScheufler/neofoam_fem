"""Resolve field files and numerical options into the solid runtime model."""

import csv
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from neofoam_fem.io import Io, MechanicalBC, SolidCase, ThermalBC, TimeFactor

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
    time_column: str
    value_column: str
    interpolation: Literal["linear"] = "linear"
    period: float | None = None

    def load(self, root: Path) -> dict:
        with (root / self.file).open(newline="") as stream:
            rows = csv.DictReader(stream)
            points = [(float(row[self.time_column]), float(row[self.value_column])) for row in rows]
        return TimeFactor(points=points, period=self.period).model_dump()


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def load_split_case(root: Path, region: str | None = None) -> SolidCase:
    region = "" if region in (None, "region0") else region
    physics = read_yaml(root / "constant" / region / "solid.yaml")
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
        for bc in field.get("boundaryField", {}).values():
            factor = bc.get("factor")
            if isinstance(factor, dict) and factor.get("source") == "csv":
                bc["factor"] = CsvFactor.model_validate(factor).load(root)
        field = schema.model_validate(field)
        option_values = options.model_dump(exclude={"scheme"})
        initial_key = "T_init" if name == "thermal" else "initial_displacement"
        overlap = settings.keys() & (option_values.keys() | {"patches", initial_key, "dt", "end_time"})
        if overlap:
            raise ValueError(f"move {name} settings out of solid.yaml: {', '.join(sorted(overlap))}")
        settings.update(option_values, patches=field.boundaryField)
        settings[initial_key] = field.internalField
    return SolidCase.model_validate(physics)
