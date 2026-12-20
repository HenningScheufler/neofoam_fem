# NB: no ``from __future__ import annotations``: NeoFOAM injects by the live annotations.
"""``adjoint``: the optional model of ``fenicsxSolid`` that writes named objectives' gradients.

The file ``system/<region>/adjoint.yaml`` switches it on; without it, or with an empty list, the
solver does no adjoint work. Example::

    gradients:
      - {name: peak_stress, type: stress_norm, patch: hole, power: 100.0}

At every write time, directly behind the solve, it solves one adjoint problem per entry
(:mod:`neofoam_fem.sensitivity`) and writes ``results/<region>/gradients/<name>.npz``:

* ``value`` -- the objective;
* ``nodes`` -- its change per metre each mesh node moves, a row per node in the mesh file's order.

``ctx.models["gradients"]`` holds the :class:`Gradients`, for other models to use. The table
source ``solidObjective`` (:mod:`neofoam_fem.postprocess`) gives the value of an entry.
"""

from pathlib import Path
from typing import Any, Literal

import numpy as np
from neofoam.framework.annotations import Model
from neofoam.framework.context import Context
from neofoam.framework.initialization import InitStep
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelSpec
from neofoam.io import YAML, BaseConfig, IOStrategy, region_file
from pydantic import Field, model_validator

from neofoam_fem.io import StressNorm
from neofoam_fem.models import fenicsxSolidModel
from neofoam_fem.solid_model import SolidModel

__all__ = ["AdjointConfig", "Gradients", "StressNormEntry", "adjoint"]

CONFIG_FILE = "system/adjoint.yaml"


class StressNormEntry(StressNorm):
    """A named stress norm; ``name`` is also the name of its file."""

    type: Literal["stress_norm"]
    name: str = Field(pattern=r"^\w[\w.-]*$")


@IOStrategy(YAML(CONFIG_FILE))
class AdjointConfig(BaseConfig):
    """``system/<region>/adjoint.yaml``: the objectives to differentiate (none: no adjoint)."""

    gradients: list[StressNormEntry]

    @model_validator(mode="after")
    def _check_names(self) -> "AdjointConfig":
        names = [entry.name for entry in self.gradients]
        if repeated := {name for name in names if names.count(name) > 1}:
            raise ValueError(f"the names of the gradients must be unique: {sorted(repeated)}")
        return self


class Gradients:
    """The named objectives of the solved *region* and their gradients.

    Raises at once, before the solve, for a patch or a problem it does not support."""

    def __init__(self, region: Any, entries: list[StressNormEntry]) -> None:
        from neofoam_fem.sensitivity import check  # dolfinx only here

        for entry in entries:
            check(region.mechanical)
            region.mesh.tag(entry.patch)
        self._region = region
        self._entries = {entry.name: entry for entry in entries}

    @property
    def names(self) -> list[str]:
        return list(self._entries)

    def value(self, name: str) -> float:
        """The objective for the current solution, without an adjoint solve."""
        from neofoam_fem.sensitivity import stress_norm

        return stress_norm(self._region.mechanical, self._entry(name))

    def compute(self, name: str) -> tuple[float, np.ndarray]:
        """The objective and its change per metre each node moves, for the current solution."""
        from neofoam_fem.sensitivity import stress_norm_gradient

        return stress_norm_gradient(self._region.mechanical, self._entry(name))

    def _entry(self, name: str) -> StressNormEntry:
        try:
            return self._entries[name]
        except KeyError:
            raise KeyError(f"no gradient {name!r}; adjoint.yaml has {self.names}") from None


adjoint = ModelSpec("adjoint").register_with(fenicsxSolidModel).labeled("Gradients (adjoint)")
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
            "gradients",
            lambda ctx: Gradients(ctx["models.solid"].region, config.gradients),
            depends_on=["models.solid"],
        )
    ]


# directly behind the solve, whose factorised stiffness it uses. A coupling loop would pull it
# in, but ``check`` refuses every problem that can be coupled. The tables name no dependency of
# their own, so they would move ahead of an operation that only comes before the output
@adjoint.operation(depends_on=["solve_solid"], before=["write_output", "post_process"])
def solve_adjoint(ctx: Context, solid: Model[SolidModel], gradients: Model[Gradients]) -> None:
    """Solve the adjoint problems at a write time and write the gradients."""
    if not ctx.time.write_time:
        return
    for name in gradients.names:
        value, nodes = gradients.compute(name)
        path = solid.results / "gradients" / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, value=value, nodes=nodes)
