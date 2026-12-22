# NB: no ``from __future__ import annotations``: NeoFOAM injects the Context into a source's
# ``resolve`` by matching ``param.annotation is Context`` literally.
"""The objectives of ``adjoint.yaml`` as table values."""

from typing import Literal

from neofoam.framework.context import Context
from neofoam.postprocess.node import AggregatedData, AggregatedDataSet, Source


@Source.register
class SolidObjective(Source):  # type: ignore[misc]
    """The value of a named entry of ``adjoint.yaml``, for the solution of this time step::

    {type: solidObjective, objective: peak_stress}
    """

    self_aggregating = True
    type: Literal["solidObjective"] = "solidObjective"
    objective: str

    def resolve(self, ctx: Context) -> AggregatedDataSet:
        gradients = ctx.models.get("gradients")
        if gradients is None:
            raise ValueError("postProcess: solidObjective needs system/<region>/adjoint.yaml")
        value = gradients.value(self.objective)
        return AggregatedDataSet(name=self.objective, values=[AggregatedData(value=value)])
