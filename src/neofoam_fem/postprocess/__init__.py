"""Post-processing sources of the solid: NeoFOAM's in-situ tables (``system/postProcess.yaml``)
for a solid region.

The sources hand NeoFOAM's nodes (selectors, ``max``, ``mean``, ``volIntegrate``,
``surfIntegrate``, ...) host numpy data on the solid's cells and boundary facets, so a solid
table is declared like a fluid one; ``post_catalog`` of NeoFOAM's MCP lists them once this
module is imported (the ``neofoam.plugins`` entry point does)::

    tables:
      - name: von_mises_max_cup
        source: {type: solidField, field: von_mises, body: cup}
        pipeline: [{type: max}]
      - name: reaction_top
        source: {type: solidReaction, patch: bell_top}
      - name: peak_stress
        source: {type: solidObjective, objective: peak_stress}
      - name: contact_force
        source: {type: solidContact, quantity: force}

Cell values are the exact means of ``T`` and the displacement ``D`` over the cell, so
``volIntegrate`` is the exact integral, and the von Mises stress at its centre;
facet values those of the adjacent cell, the traction ``sigma . n`` with the facet's outward
normal. The reaction is exact: the residual ``a(u, v) - L(v)`` summed over the patch's dofs.

``solidSurface`` takes the values on the patch itself: use it where they change steeply towards
the surface, such as the thermal stress of a heated face.

On several processes every one gets the data of all, so each node sees the whole solid; only the
first process writes the tables.

dolfinx is imported only when a table is evaluated: the plugin registers these sources in any
NeoFOAM environment, so a case and its tables can be authored (MCP) where dolfinx is missing.
"""

from .sources import (
    SolidContact,
    SolidField,
    SolidObjective,
    SolidPatch,
    SolidReaction,
    SolidSurface,
)
from .writers import write_on_first_process

__all__ = [
    "SolidContact",
    "SolidField",
    "SolidObjective",
    "SolidPatch",
    "SolidReaction",
    "SolidSurface",
    "write_on_first_process",
]
