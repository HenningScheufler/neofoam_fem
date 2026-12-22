# NB: no ``from __future__ import annotations``: NeoFOAM injects the Context into a source's
# ``resolve`` by matching ``param.annotation is Context`` literally.
"""Fields on a patch itself, where they change steeply towards the surface."""

from typing import Literal

import numpy as np
from neofoam.framework.context import Context
from neofoam.postprocess.node import PatchDataSet, Source

from neofoam_fem.postprocess.sources.geometry import (
    patch_data,
    rows3,
    solid_region,
    surface_points,
    von_mises,
)


@Source.register
class SolidSurface(Source):  # type: ignore[misc]
    """A field on a patch itself, at the integration points of its facets: the temperature ``T``,
    the displacement ``D``, the von Mises stress or the largest principal stress
    (``principal_max``, positive in tension)::

    {type: solidSurface, field: von_mises, patch: pads} | max

    ``surfIntegrate`` is exact up to degree 4. The points lie inside the facets, so ``max`` is
    slightly below a peak at an edge of the patch."""

    type: Literal["solidSurface"] = "solidSurface"
    field: Literal["T", "D", "von_mises", "principal_max"]
    patch: str

    def resolve(self, ctx: Context) -> PatchDataSet:
        from dolfinx import fem  # noqa: PLC0415

        region = solid_region(ctx)
        if (region.thermal if self.field == "T" else region.mechanical) is None:
            raise ValueError(f"postProcess: the case has no {self.field!r}")
        points, entities, geometry = surface_points(region, self.patch)
        if self.field == "T":
            source = region.thermal.T
        elif self.field == "D":
            source = region.mechanical.u
        else:
            source = region.mechanical.stress()
        values = fem.Expression(source, points).eval(region.mesh.mesh, entities)
        if self.field == "T":
            values = values.ravel()
        elif self.field == "D":
            values = rows3(values)
        else:
            principal = np.linalg.eigvalsh(values.reshape(-1, 3, 3))  # ascending
            values = von_mises(principal) if self.field == "von_mises" else principal[:, 2]
        return patch_data(region, f"{self.field}_{self.patch}", values, geometry)
