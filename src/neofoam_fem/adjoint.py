# NB: no ``from __future__ import annotations``: NeoFOAM injects by the live annotations.
"""``adjoint``: the optional model of ``fenicsxSolid`` that writes the shape gradient of a stress.

The file ``system/<region>/adjoint.yaml`` switches it on; without it the solver does no adjoint
work. Example::

    patch: hole
    power: 100.0

At every write time it solves the adjoint problem (:mod:`neofoam_fem.sensitivity`) and writes
``results/<region>/shape_gradient.npz`` (``value``, ``gradient``). ``ctx.models["shape_gradient"]``
is the :class:`ShapeGradient`, for other models to use.
"""

from pathlib import Path
from typing import Any

import numpy as np
from neofoam.framework.annotations import Model
from neofoam.framework.context import Context
from neofoam.framework.initialization import InitStep
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelSpec
from neofoam.io import YAML, BaseConfig, IOStrategy, region_file

from neofoam_fem.io import StressNorm
from neofoam_fem.models import fenicsxSolidModel

__all__ = ["AdjointConfig", "ShapeGradient", "adjoint"]

CONFIG_FILE = "system/adjoint.yaml"


@IOStrategy(YAML(CONFIG_FILE))
class AdjointConfig(StressNorm, BaseConfig):
    """``system/<region>/adjoint.yaml``: the stress to differentiate by the mesh nodes."""


class ShapeGradient:
    """The shape gradient of *objective* on the solved *region*.

    Raises at once, before the solve, for a patch or a problem it does not support."""

    def __init__(self, region: Any, objective: StressNorm) -> None:
        from neofoam_fem.sensitivity import check  # dolfinx only here

        check(region.mechanical)
        region.mesh.tag(objective.patch)
        self._region = region
        self._objective = objective

    def compute(self) -> tuple[float, np.ndarray]:
        """The stress [Pa] and its change per metre each node moves, for the current solution."""
        from neofoam_fem.sensitivity import stress_norm_gradient

        return stress_norm_gradient(self._region.mechanical, self._objective)


adjoint = ModelSpec("adjoint").register_with(fenicsxSolidModel).labeled("Shape gradient (adjoint)")
adjoint.config(AdjointConfig)


@adjoint.detect
def detect(case_dir: Path, mesh_region: str = "region0") -> bool:
    return (case_dir / region_file(CONFIG_FILE, mesh_region)).is_file()


# NeoFOAM's default load does not validate: a typing error would go unnoticed
@adjoint.load
def load(case_dir: Path, _instance_id: str, mesh_region: str = "region0") -> AdjointConfig:
    return AdjointConfig.load(case_dir=case_dir, mesh_region=mesh_region)


@adjoint.build
def build(config: AdjointConfig) -> list[InitStep]:
    return [
        init_model(
            "shape_gradient",
            lambda ctx: ShapeGradient(ctx["models.solid"].region, config),
            depends_on=["models.solid"],
        )
    ]


@adjoint.operation(depends_on=["write_output"])
def solve_adjoint(ctx: Context, solid: Model[Any], shape_gradient: Model[ShapeGradient]) -> None:
    """Solve the adjoint problem at a write time and write the gradient."""
    if not ctx.time.write_time:
        return
    value, gradient = shape_gradient.compute()
    solid.results.mkdir(parents=True, exist_ok=True)
    np.savez(solid.results / "shape_gradient.npz", value=value, gradient=gradient)
