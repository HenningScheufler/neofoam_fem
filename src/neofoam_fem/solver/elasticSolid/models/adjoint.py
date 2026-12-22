# NB: no ``from __future__ import annotations``: NeoFOAM injects by the live annotations.
"""``adjoint``: the optional model of ``elasticSolid`` that writes named objectives' gradients.

The file ``system/<region>/adjoint.yaml`` switches it on; without it, or with an empty list, the
solver does no adjoint work. Example::

    gradients:
      - {name: peak_stress, type: stress_norm, patch: hole, power: 100.0}
      - {name: work, type: compliance}         # of the loads
      - {name: material, type: volume_fraction}  # needs mechanical.density in solid.yaml

At every write time, directly behind the solve, it solves one adjoint problem per entry
(:mod:`neofoam_fem.optimization.sensitivity`) and writes ``results/<region>/gradients/<name>.npz``:

* ``value`` -- the objective;
* ``nodes`` -- its change per metre each mesh node moves, a row per node in the mesh file's order;
  not with a density filter;
* ``density`` -- with ``mechanical.density`` in ``solid.yaml``: its change per unit of each value
  in the density file, in the same order, the filter included.

``ctx.models["gradients"]`` holds the :class:`Gradients`, for other models to use. The table
source ``solidObjective`` (:mod:`neofoam_fem.postprocess`) gives the value of an entry.
"""

from pathlib import Path
from typing import Annotated, Any, Literal, Union, cast

import numpy as np
from neofoam.framework.annotations import Model
from neofoam.framework.context import Context
from neofoam.framework.initialization import InitStep
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelSpec
from neofoam.io import YAML, BaseConfig, IOStrategy, region_file
from pydantic import Field, model_validator

from neofoam_fem.io.base import Io
from neofoam_fem.io.case_config import read_yaml
from neofoam_fem.optimization.objectives import Compliance, StressNorm, VolumeFraction
from neofoam_fem.solver.elasticSolid.models.elasticSolidModel import elasticSolidModel
from neofoam_fem.solver.elasticSolid.models.solid import SolidModel

__all__ = ["AdjointConfig", "Gradients", "adjoint"]

CONFIG_FILE = "system/adjoint.yaml"


class _Named(Io):
    name: str = Field(pattern=r"^\w[\w.-]*$", description="also the name of the result file")


class StressNormEntry(_Named, StressNorm):
    type: Literal["stress_norm"]


class ComplianceEntry(_Named, Compliance):
    type: Literal["compliance"]


class VolumeFractionEntry(_Named, VolumeFraction):
    type: Literal["volume_fraction"]


Entry = Annotated[
    Union[StressNormEntry, ComplianceEntry, VolumeFractionEntry], Field(discriminator="type")
]


@IOStrategy(YAML(CONFIG_FILE))
class AdjointConfig(BaseConfig):  # type: ignore[misc]
    """``system/<region>/adjoint.yaml``: the objectives to differentiate (none: no adjoint)."""

    gradients: list[Entry]

    @model_validator(mode="after")
    def _check_names(self) -> "AdjointConfig":
        names = [entry.name for entry in self.gradients]
        if repeated := {name for name in names if names.count(name) > 1}:
            raise ValueError(f"the names of the gradients must be unique: {sorted(repeated)}")
        return self


class Gradients:
    """The named objectives of the solved *region* and their gradients.

    Raises at once, before the solve, for a patch or a problem it does not support."""

    def __init__(self, region: Any, entries: list[Entry]) -> None:
        from neofoam_fem.optimization.sensitivity import check  # dolfinx only here  # noqa: PLC0415

        for entry in entries:
            check(region.mechanical, entry)
        self._region = region
        self._entries = {entry.name: entry for entry in entries}

    @property
    def names(self) -> list[str]:
        return list(self._entries)

    def value(self, name: str) -> float:
        """The objective for the current solution, without an adjoint solve."""
        from neofoam_fem.optimization.sensitivity import objective_value  # noqa: PLC0415

        return objective_value(self._region.mechanical, self._entry(name))

    def compute(self, name: str) -> tuple[float, dict[str, np.ndarray]]:
        """The objective and its gradients by what they are taken, for the current solution."""
        from neofoam_fem.optimization.sensitivity import objective_gradient  # noqa: PLC0415

        return objective_gradient(self._region.mechanical, self._entry(name))

    def _entry(self, name: str) -> Entry:
        try:
            return self._entries[name]
        except KeyError:
            raise KeyError(f"no gradient {name!r}; adjoint.yaml has {self.names}") from None


adjoint = ModelSpec("adjoint").register_with(elasticSolidModel).labeled("Gradients (adjoint)")
adjoint.config(AdjointConfig)


@adjoint.detect  # type: ignore[misc]
def detect(case_dir: Path, mesh_region: str = "region0") -> bool:
    path = case_dir / Path(region_file(CONFIG_FILE, mesh_region))
    return path.is_file() and "gradients" in read_yaml(path)


# NeoFOAM's default load does not validate: a typing error would go unnoticed
@adjoint.load  # type: ignore[misc]
def load(case_dir: Path, _instance_id: str, mesh_region: str = "region0") -> AdjointConfig:
    return cast(AdjointConfig, AdjointConfig.load(case_dir=case_dir, mesh_region=mesh_region))


@adjoint.build  # type: ignore[misc]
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
@adjoint.operation(depends_on=["solve_solid"], before=["write_output", "post_process"])  # type: ignore[misc]
def solve_adjoint(ctx: Context, solid: Model[SolidModel], gradients: Model[Gradients]) -> None:
    """Solve the adjoint problems at a write time and write the gradients."""
    if not ctx.time.write_time:
        return
    for name in gradients.names:
        value, arrays = gradients.compute(name)
        if solid.region.comm.rank == 0:  # the arrays are complete on every process
            path = solid.results / "gradients" / f"{name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, value=value, **arrays)
