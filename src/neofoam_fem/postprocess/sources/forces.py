# NB: no ``from __future__ import annotations``: NeoFOAM injects the Context into a source's
# ``resolve`` by matching ``param.annotation is Context`` literally.
"""Reaction and contact forces."""

from typing import Literal

import numpy as np
from neofoam.framework.context import Context
from neofoam.postprocess.node import AggregatedData, AggregatedDataSet, Source

from neofoam_fem.postprocess.sources.geometry import solid_region


@Source.register
class SolidReaction(Source):  # type: ignore[misc]
    """The reaction force on a supported patch (N, x/y/z): the residual of the equilibrium
    summed over the patch's displacement dofs, exact for any element order::

    {type: solidReaction, patch: bell_top}
    """

    self_aggregating = True
    type: Literal["solidReaction"] = "solidReaction"
    patch: str

    def resolve(self, ctx: Context) -> AggregatedDataSet:
        import ufl  # noqa: PLC0415
        from dolfinx import fem  # noqa: PLC0415

        region = solid_region(ctx)
        mech = region.mechanical
        if mech is None:
            raise ValueError("postProcess: the reaction needs the mechanical problem")
        msh = region.mesh.mesh
        gdim = msh.geometry.dim
        internal = ufl.action(mech.a, mech.u)  # type: ignore[no-untyped-call]
        residual = fem.assemble_vector(fem.form(internal - mech.L)).array
        dofs = fem.locate_dofs_topological(
            mech.V, msh.topology.dim - 1, region.mesh.facets(self.patch)
        )
        # every process holds the share of its own cells
        force = region.comm.allreduce(residual.reshape(-1, gdim)[dofs].sum(axis=0))
        value = np.pad(force, (0, 3 - gdim))
        return AggregatedDataSet(
            name=f"reaction_{self.patch}", values=[AggregatedData(value=value)]
        )


@Source.register
class SolidContact(Source):  # type: ignore[misc]
    """One quantity of each contact pair, one row per pair (labelled slave, master):
    ``force`` (N), ``active`` (closed slave nodes), ``area`` (m^2 in contact) or ``min_gap`` (m,
    negative: the penalty's penetration)::

    {type: solidContact, quantity: force}
    """

    self_aggregating = True
    type: Literal["solidContact"] = "solidContact"
    quantity: Literal["force", "active", "area", "min_gap"] = "force"

    def resolve(self, ctx: Context) -> AggregatedDataSet:
        mech = solid_region(ctx).mechanical
        solver = getattr(mech, "_contact", None)
        if solver is None:
            raise ValueError("postProcess: the case has no contact pairs")
        rows = [
            AggregatedData(
                value=state[self.quantity],
                group=[state["slave"], state["master"]],
                group_name=["slave", "master"],
            )
            for state in solver.pair_states()
        ]
        return AggregatedDataSet(name=f"contact_{self.quantity}", values=rows)
