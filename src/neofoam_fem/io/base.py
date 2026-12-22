"""Inputs and outputs as pydantic models: one declaration of name, default, validity limits,
unit and description (the same pattern as ``neofoam_mdao.io``).

    class Plate(Io):
        t: float = Var(8e-3, 4e-3, 20e-3, "m", "plate thickness")

    Plate(t=1e-3)                    # ValidationError: below the limit 4e-3
    design_space(Plate)              # GEMSEO design space over t (needs gemseo)

This module also declares the solid case: material, boundary conditions per named patch
(thermal and mechanical, discriminated by ``type``), the mesh, and the scalar results. A case
can be written as YAML/JSON and validated with ``SolidCase.model_validate(...)``.

Units are SI throughout; temperatures are in kelvin. Heat fluxes are positive *into* the solid.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator
from pydantic.fields import FieldInfo

if TYPE_CHECKING:  # gemseo is only needed for design_space
    from gemseo.algos.design_space import DesignSpace

__all__ = [
    "ALUMINIUM",
    "Box",
    "Compliance",
    "Contact",
    "Convection",
    "CoupledConduction",
    "CoupledForce",
    "Density",
    "Displacement",
    "Fixed",
    "FixedComponents",
    "FixedTemperature",
    "GmshFile",
    "HeatFlux",
    "Interval",
    "Io",
    "Material",
    "MechanicalBC",
    "MechanicalSettings",
    "Pressure",
    "Rectangle",
    "SolidCase",
    "SolidResult",
    "StressNorm",
    "ThermalBC",
    "ThermalSettings",
    "TimeFactor",
    "Traction",
    "Var",
    "Vec",
    "VolumeFraction",
    "design_space",
    "limits",
    "unit",
]


class Io(BaseModel):
    """Base of all models: no unknown names, immutable, finite values only."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def Var(  # noqa: N802 (reads like a type in the model declaration)
    default: float,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    unit: str = "-",
    doc: str = "",
) -> Any:
    """A scalar field with its default, validity limits ``lo <= x <= hi``, unit and description."""
    return Field(default, ge=lo, le=hi, description=doc, json_schema_extra={"unit": unit})


def Vec(default: tuple[float, ...], unit: str = "-", doc: str = "") -> Any:  # noqa: N802
    """A vector field (2 or 3 components) with its unit and description."""
    return Field(default, description=doc, json_schema_extra={"unit": unit})


def limits(field: FieldInfo) -> tuple[float, float]:
    """The validity limits of a field (``ge``/``gt``, ``le``/``lt``; infinite if unset)."""
    lo, hi = -math.inf, math.inf
    for item in field.metadata:
        lo = getattr(item, "ge", getattr(item, "gt", lo))
        hi = getattr(item, "le", getattr(item, "lt", hi))
    return lo, hi


def unit(field: FieldInfo) -> str:
    """The unit of a field, ``-`` if it has none."""
    extra = field.json_schema_extra
    return str(extra.get("unit", "-")) if isinstance(extra, dict) else "-"


def design_space(
    model: type[BaseModel],
    fix: Collection[str] = (),
    only: Optional[Collection[str]] = None,
    bounds: Optional[Mapping[str, tuple[float, float]]] = None,
) -> "DesignSpace":
    """A GEMSEO design space over the scalar fields of ``model``, at their defaults.

    ``fix``: fields held at their default; ``only``: the fields to include (in the model's
    order); ``bounds``: narrower bounds than the model's limits for some fields.
    """
    from gemseo import create_design_space  # noqa: PLC0415

    bounds = dict(bounds or {})
    names = [n for n in model.model_fields if n not in fix and (only is None or n in only)]
    unknown = (set(only or ()) | set(fix) | set(bounds)) - set(model.model_fields)
    if unknown:
        raise ValueError(f"{model.__name__} has no fields {sorted(unknown)}")
    if outside := set(bounds) - set(names):
        raise ValueError(f"bounds for fields not in the design space: {sorted(outside)}")
    space = create_design_space()
    for name in names:
        field = model.model_fields[name]
        valid = limits(field)
        lower, upper = bounds.get(name, valid)
        if lower < valid[0] or upper > valid[1]:
            raise ValueError(
                f"{model.__name__}.{name}: bounds ({lower}, {upper}) widen its limits {valid}"
            )
        if not (math.isfinite(lower) and math.isfinite(upper)):
            raise ValueError(f"{model.__name__}.{name} needs finite bounds for a design space")
        space.add_variable(name, lower_bound=lower, upper_bound=upper, value=field.default)
    return space


# --------------------------------------------------------------------------------------------
# Material


class Material(Io):
    """Isotropic linear thermoelastic solid; the defaults are aluminium 6061-T6."""

    E: float = Var(68.9e9, 1e6, 1e13, "Pa", "Young's modulus")
    nu: float = Var(0.33, 0.0, 0.499, "-", "Poisson's ratio")
    alpha: float = Var(23.6e-6, 0.0, 1e-3, "1/K", "linear thermal expansion coefficient")
    k: float = Var(167.0, 1e-3, 1e4, "W/(m K)", "thermal conductivity")
    rho: float = Var(2700.0, 1.0, 3e4, "kg/m^3", "density")
    cp: float = Var(896.0, 1.0, 1e5, "J/(kg K)", "specific heat capacity")


ALUMINIUM = Material()


# --------------------------------------------------------------------------------------------
# Thermal boundary conditions (patches not listed are adiabatic)


class FixedTemperature(Io):
    type: Literal["fixedTemperature"] = "fixedTemperature"
    T: float = Var(293.15, 0.0, 5000.0, "K", "wall temperature")


class TimeFactor(Io):
    """A factor over time: linear between ``points`` ``[time in s, factor]``, constant before the
    first and after the last. Two points at the same time are a jump. With a ``period`` it
    repeats; the points are then those of one period, which starts at time 0."""

    points: list[tuple[float, float]] = Field(min_length=1)
    period: Optional[float] = Field(None, gt=0.0, description="time until it repeats [s]")

    @model_validator(mode="after")
    def _check_times(self) -> "TimeFactor":
        times = [time for time, _ in self.points]
        if times != sorted(times):
            raise ValueError("the times of the points must not decrease")
        if self.period is not None and not 0.0 <= times[0] <= times[-1] <= self.period:
            raise ValueError("the points must lie within one period, from 0 to period")
        return self

    def mean(self, start: float, end: float) -> float:
        """The exact mean over the time from ``start`` to ``end``."""
        return (self._integral(end) - self._integral(start)) / (end - start)

    def _integral(self, time: float) -> float:
        if self.period is None:
            return self._integral_once(time)
        periods, rest = divmod(time, self.period)
        start = self._integral_once(0.0)
        one = self._integral_once(self.period) - start
        return periods * one + self._integral_once(rest) - start

    def _integral_once(self, time: float) -> float:
        """From the first point to ``time``."""
        (first, before), (last, after) = self.points[0], self.points[-1]
        total = min(time - first, 0.0) * before + max(time - last, 0.0) * after
        for (t0, f0), (t1, f1) in zip(self.points, self.points[1:]):
            if t0 < t1 and t0 < time:
                width = min(time, t1) - t0
                total += width * (f0 + 0.5 * (f1 - f0) * width / (t1 - t0))
        return total


class HeatFlux(Io):
    """``q factor(t) + h (T_inf - T)`` into the solid: a heat flux, optionally over time, on a
    surface that convection may cool at the same time. A time step takes the exact mean of
    ``q factor(t)`` over the step, so the heat put in is right for any step."""

    type: Literal["heatFlux"] = "heatFlux"
    q: float = Var(0.0, -1e9, 1e9, "W/m^2", "heat flux into the solid")
    factor: Optional[TimeFactor] = Field(None, description="of q over time (default: 1)")
    h: float = Var(0.0, 0.0, 1e8, "W/(m^2 K)", "heat transfer coefficient (0: no convection)")
    T_inf: float = Var(293.15, 0.0, 5000.0, "K", "ambient (fluid) temperature")


class Convection(Io):
    """``q = h (T_inf - T)`` into the solid."""

    type: Literal["convection"] = "convection"
    h: float = Var(10.0, 0.0, 1e8, "W/(m^2 K)", "heat transfer coefficient")
    T_inf: float = Var(293.15, 0.0, 5000.0, "K", "ambient (fluid) temperature")


class CoupledConduction(Io):
    """A conjugate-heat-transfer interface, NeoFOAM's ``coupledConduction`` (Robin on both
    sides): ``q = h_p (T_sink_p - T)`` with the partner's per-vertex heat transfer coefficient
    ``h_p`` and sink temperature ``T_sink_p``, received every coupling iteration.
    ``h``/``T_inf`` hold until the first exchange (``h = 0``: adiabatic)."""

    type: Literal["coupledConduction"] = "coupledConduction"
    h: float = Var(0.0, 0.0, 1e8, "W/(m^2 K)", "initial heat transfer coefficient")
    T_inf: float = Var(293.15, 0.0, 5000.0, "K", "initial neighbour temperature")


ThermalBC = Annotated[
    Union[FixedTemperature, HeatFlux, Convection, CoupledConduction], Field(discriminator="type")
]


# --------------------------------------------------------------------------------------------
# Mechanical boundary conditions (patches not listed are traction free)


class Fixed(Io):
    type: Literal["fixed"] = "fixed"


class Displacement(Io):
    type: Literal["displacement"] = "displacement"
    value: tuple[float, ...] = Vec((0.0, 0.0, 0.0), "m", "prescribed displacement")


class FixedComponents(Io):
    """Prescribed Cartesian displacements in component order, zero by default."""

    type: Literal["fixedComponents"] = "fixedComponents"
    components: tuple[Literal["x", "y", "z"], ...] = ("x",)
    values: tuple[float, ...] = ()

    @model_validator(mode="after")
    def check_values(self) -> "FixedComponents":
        if self.values and len(self.values) != len(self.components):
            raise ValueError("Expected one value per component")
        return self


class Traction(Io):
    type: Literal["traction"] = "traction"
    value: tuple[float, ...] = Vec((0.0, 0.0, 0.0), "Pa", "surface traction vector")


class Pressure(Io):
    """A normal pressure pushing on the surface (traction ``-p n``)."""

    type: Literal["pressure"] = "pressure"
    p: float = Var(0.0, -1e10, 1e10, "Pa", "pressure")


class CoupledForce(Io):
    """A fluid-structure interface, NeoFOAM's ``coupledForce``: a per-vertex traction (force
    per area) received from the fluid every coupling iteration; the solid sends its
    displacement. ``p`` (a pressure) holds until the first exchange."""

    type: Literal["coupledForce"] = "coupledForce"
    p: float = Var(0.0, -1e10, 1e10, "Pa", "initial pressure")


MechanicalBC = Annotated[
    Union[Fixed, Displacement, FixedComponents, Traction, Pressure, CoupledForce],
    Field(discriminator="type"),
]


# --------------------------------------------------------------------------------------------
# Meshes


class Interval(Io):
    """1D mesh ``[x0, x0 + L]``; patches ``xmin``, ``xmax`` (thermal only)."""

    type: Literal["interval"] = "interval"
    length: float = Var(1.0, 1e-9, 1e6, "m", "length")
    cells: int = Field(20, ge=1)
    x0: float = Var(0.0, unit="m", doc="start")


class Rectangle(Io):
    """2D mesh; patches ``xmin``, ``xmax``, ``ymin``, ``ymax``."""

    type: Literal["rectangle"] = "rectangle"
    lengths: tuple[float, float] = Vec((1.0, 1.0), "m", "side lengths")
    cells: tuple[int, int] = (20, 20)
    origin: tuple[float, float] = Vec((0.0, 0.0), "m", "lower corner")
    quadrilateral: bool = True


class Box(Io):
    """3D mesh; patches ``xmin``, ``xmax``, ``ymin``, ``ymax``, ``zmin``, ``zmax``."""

    type: Literal["box"] = "box"
    lengths: tuple[float, float, float] = Vec((1.0, 1.0, 1.0), "m", "side lengths")
    cells: tuple[int, int, int] = (10, 10, 10)
    origin: tuple[float, float, float] = Vec((0.0, 0.0, 0.0), "m", "lower corner")
    hexahedral: bool = True


class GmshFile(Io):
    """A gmsh ``.msh`` file; patches are its named physical groups of dimension ``gdim - 1``
    (from FreeCAD: export STEP, then :func:`neofoam_fem.mesh.solid_mesh.step_to_msh`)."""

    type: Literal["gmsh"] = "gmsh"
    path: Path
    gdim: int = Field(3, ge=2, le=3)
    scale: float = Var(1.0, 1e-9, 1e9, "-", "coordinate scale (e.g. 1e-3 for mm)")

    @field_serializer("path")
    def _path_as_text(self, path: Path) -> str:
        """A plain string, so the case writes as YAML (NeoFOAM's ``save_case``)."""
        return str(path)


MeshSpec = Annotated[Union[Interval, Rectangle, Box, GmshFile], Field(discriminator="type")]


# --------------------------------------------------------------------------------------------
# Solver settings and the case


class ThermalSettings(Io):
    """Heat conduction ``rho cp dT/dt = div(k grad T) + Q`` (backward Euler), or steady.

    ``end_time``/``dt`` drive a standalone transient run; in a coupled NeoFOAM case the
    shared time loop gives the step instead."""

    patches: dict[str, ThermalBC] = Field(default_factory=dict)
    source: float = Var(0.0, -1e12, 1e12, "W/m^3", "volumetric heat source")
    transient: bool = False
    T_init: float = Var(293.15, 0.0, 5000.0, "K", "initial temperature")
    end_time: float = Var(1.0, 0.0, 1e9, "s", "end time of a standalone transient run")
    dt: float = Var(1.0, 1e-9, 1e9, "s", "time step of a standalone transient run")
    degree: int = Field(1, ge=1, le=3)

    family: Literal["Lagrange"] = "Lagrange"
    petsc_options: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_transient(self) -> "ThermalSettings":
        for name, bc in self.patches.items():
            if isinstance(bc, HeatFlux) and bc.factor is not None and not self.transient:
                raise ValueError(f"patch {name!r}: a factor over time needs transient: true")
        return self


class Contact(Io):
    """Contact of the ``slave`` patch on the ``master`` patch (small sliding).

    ``method: penalty`` (default) uses an active set: a slave node is in contact where its gap to
    the master surface closes; the penalty stiffness is ``penalty * E / h`` per area (``E`` the
    largest Young's modulus of the case, ``h`` the size of the master facet). Slave nodes farther
    than ``search_distance`` from the master surface, or beside it, are never in contact.

    ``method: nitsche`` integrates the contact pressure over both patches (dolfinx_contact).

    ``method: flexibility`` reduces the problem to the contact nodes by their compliance matrix:
    no parameter and no penetration, but a direct solver and one solve per contact node."""

    slave: str
    master: str
    penalty: float = Var(10.0, 1e-3, 1e6, "-", "penalty stiffness in units of E/h")
    search_distance: float = Var(1e-3, 0.0, 1e3, "m", "largest initial gap that can close")
    #: ``penalty``: node-to-surface penalty with an active set (built in, frictionless);
    #: ``nitsche``: unbiased Nitsche from the optional package dolfinx_contact (consistent,
    #: so far less penetration; optional Coulomb friction);
    #: ``flexibility``: compliance matrix of the contact nodes (built in, frictionless, serial).
    #: All pairs of a case use one method.
    method: Literal["penalty", "nitsche", "flexibility"] = "penalty"
    nitsche_gamma: float = Var(10.0, 1e-3, 1e6, "-", "Nitsche stabilisation in units of E/h")
    friction: float = Var(0.0, 0.0, 10.0, "-", "Coulomb friction coefficient (nitsche only)")


class StressNorm(Io):
    """A smooth measure of the highest von Mises stress on ``patch``: its mean of power ``power``,
    ``(integral of von_mises^power / size of the patch)^(1 / power)``.

    It lies below the highest stress and tends to it with a growing power. Unlike the highest
    stress it has a derivative, so an optimisation with gradients can use it."""

    patch: str
    power: float = Var(40.0, 2.0, 200.0, "-", "the higher, the closer to the highest stress")


class Compliance(Io):
    """The work of the loads on the displacement [J, per metre of thickness in 2D]: twice the
    strain energy, so the lower, the stiffer."""


class VolumeFraction(Io):
    """The filtered density averaged over the volume: the share of the material used."""


class Density(Io):
    """A material density per cell, the variable of a topology optimisation
    (:mod:`neofoam_fem.solid.density`). The stiffness is the material's times
    ``min_stiffness + (1 - min_stiffness) * filtered^penalty``, the weight that times ``filtered``.

    ``file`` is a NumPy ``.npy`` array with one value in [0, 1] per cell; a relative path starts
    at the case folder. The order of the cells is

    * ``gmsh``: that of the mesh file (``gmsh.model.mesh.getElements(gdim)``);
    * ``rectangle`` of quadrilaterals: along y first, cell ``(i, j)`` is ``i * cells[1] + j``;
    * ``box`` of hexahedra: along x first, ``(i, j, k)`` is ``i + cells[0] * (j + cells[1] * k)``;
    * triangles and tetrahedra: the order in which dolfinx creates them."""

    file: Path
    penalty: float = Var(3.0, 1.0, 10.0, "-", "SIMP power: above 1, it makes half density poor")
    min_stiffness: float = Var(1e-9, 1e-12, 1.0, "-", "relative stiffness of an empty cell")
    filter_radius: float = Var(0.0, 0.0, 1e6, "m", "radius of the density filter, 0: none")

    @field_serializer("file")
    def _file_as_text(self, file: Path) -> str:
        return str(file)


class MechanicalSettings(Io):
    """Linear (thermo)elasticity, small strain. 2D meshes are plane strain or plane stress.

    Quasi-static by default; ``dynamic`` adds inertia (generalized-alpha, as NeoFOAM's
    ``linearElasticity``), with the step from the coupled time loop or ``dt``/``end_time``."""

    patches: dict[str, MechanicalBC] = Field(default_factory=dict)
    dynamic: bool = False
    end_time: float = Var(1.0, 0.0, 1e9, "s", "end time of a standalone dynamic run")
    dt: float = Var(1e-3, 1e-12, 1e9, "s", "time step of a standalone dynamic run")
    T_ref: float = Var(293.15, 0.0, 5000.0, "K", "stress-free temperature")
    thermal_strain: bool = True
    plane: Literal["strain", "stress"] = "strain"
    gravity: tuple[float, ...] = Vec((0.0, 0.0, 0.0), "m/s^2", "body acceleration")
    degree: int = Field(1, ge=1, le=3)
    #: ``direct``: LU (MUMPS); ``iterative``: CG with smoothed-aggregation AMG (GAMG) and the
    #: rigid body modes as near-null space, for large 3D meshes (much less memory than LU)
    linear_solver: Literal["direct", "iterative"] = "direct"
    #: contact pairs between patches, solved by active-set iterations (quasi-static only)
    contact: list[Contact] = Field(default_factory=list)
    contact_iterations: int = Field(50, ge=1, le=1000)
    #: a density per cell, for topology optimisation
    density: Optional[Density] = None

    family: Literal["Lagrange"] = "Lagrange"
    petsc_options: dict[str, str | int | float | bool] = Field(default_factory=dict)
    density_petsc_options: dict[str, str | int | float | bool] = Field(default_factory=dict)
    initial_displacement: tuple[float, ...] = (0.0, 0.0, 0.0)
    alpha_m: float = Field(0.2, ge=0, lt=1)
    alpha_f: float = Field(0.4, ge=0, lt=1)

    @model_validator(mode="after")
    def _check_contact(self) -> "MechanicalSettings":
        if self.contact and self.dynamic:
            raise ValueError("contact is quasi-static only")
        if self.contact and self.density:
            raise ValueError("contact does not support a density per cell")
        if len({c.method for c in self.contact}) > 1:
            raise ValueError("all contact pairs of a case must use the same method")
        if any(c.friction > 0 and c.method != "nitsche" for c in self.contact):
            raise ValueError("friction needs contact method 'nitsche'")
        return self


class SolidCase(Io):
    """A solid region: mesh, material, and optional thermal and mechanical problems.

    With both, the thermal solution drives the thermal strain of the mechanical problem
    (one-way thermo-mechanical coupling)."""

    mesh: MeshSpec
    material: Material = ALUMINIUM
    #: materials of named bodies (volume physical groups of a gmsh mesh); other cells: ``material``
    materials: dict[str, Material] = Field(default_factory=dict)
    thermal: Optional[ThermalSettings] = None
    mechanical: Optional[MechanicalSettings] = None

    @model_validator(mode="after")
    def _check(self) -> "SolidCase":
        if self.thermal is None and self.mechanical is None:
            raise ValueError("a solid case needs a thermal and/or a mechanical problem")
        if self.mechanical is not None and isinstance(self.mesh, Interval):
            raise ValueError("elasticity needs a 2D or 3D mesh")
        return self


class SolidResult(Io):
    """Scalar results of a solid solve (absent physics give NaN-free defaults of 0)."""

    T_max: float = Var(0.0, unit="K", doc="maximum temperature")
    T_min: float = Var(0.0, unit="K", doc="minimum temperature")
    T_mean: float = Var(0.0, unit="K", doc="volume-averaged temperature")
    Q_in: float = Var(0.0, unit="W", doc="net heat flow into the solid through its boundary")
    u_max: float = Var(0.0, 0.0, unit="m", doc="maximum displacement magnitude")
    von_mises_max: float = Var(0.0, 0.0, unit="Pa", doc="maximum von Mises stress")
    volume: float = Var(0.0, 0.0, unit="m^3", doc="solid volume (area in 2D)")
