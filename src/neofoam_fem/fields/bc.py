"""Boundary conditions per named patch, thermal and mechanical, discriminated by ``type``.

Patches not listed are adiabatic and traction free. Units are SI throughout;
temperatures are in kelvin. Heat fluxes are positive *into* the solid.
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import Field, model_validator

from neofoam_fem.io.base import Io, Var, Vec

__all__ = [
    "Convection",
    "CoupledConduction",
    "CoupledForce",
    "Displacement",
    "Fixed",
    "FixedComponents",
    "FixedTemperature",
    "HeatFlux",
    "MechanicalBC",
    "Pressure",
    "ThermalBC",
    "TimeFactor",
    "Traction",
]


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
