"""Inputs and outputs as pydantic models: one declaration of name, default, validity limits,
unit and description (the same pattern as ``neofoam_mdao.io``).

    class Plate(Io):
        t: float = Var(8e-3, 4e-3, 20e-3, "m", "plate thickness")

    Plate(t=1e-3)                    # ValidationError: below the limit 4e-3
    design_space(Plate)              # GEMSEO design space over t (needs gemseo)
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, ConfigDict, Field
from pydantic.fields import FieldInfo

if TYPE_CHECKING:  # gemseo is only needed for design_space
    from gemseo.algos.design_space import DesignSpace

__all__ = [
    "Io",
    "Var",
    "Vec",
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
