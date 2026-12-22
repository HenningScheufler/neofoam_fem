# NB: no ``from __future__ import annotations``: NeoFOAM injects the Context into a source's
# ``resolve`` by matching ``param.annotation is Context`` literally.
"""Fields of the solid on its cells, and on the facets of a patch."""

from typing import Any, Literal, Optional

import numpy as np
from neofoam.framework.context import Context
from neofoam.postprocess.node import InternalDataSet, PatchDataSet, Source

from neofoam_fem.postprocess.sources.geometry import (
    cell_values,
    of_all,
    patch_data,
    patch_facets,
    solid_cells,
    solid_region,
)

#: The cell fields a solid table can read.
CellField = Literal["T", "D", "von_mises"]


def _body_mask(region: Any, body: Optional[str], n: int) -> Optional[np.ndarray]:
    if body is None:
        return None
    mesh = region.mesh
    if body not in mesh.volumes:
        raise KeyError(f"postProcess: no body {body!r}; the mesh has {sorted(mesh.volumes)}")
    mask = np.zeros(n, dtype=np.int32)
    cells = mesh.cell_tags.find(mesh.volumes[body])
    mask[cells[cells < n]] = 1
    return mask


@Source.register
class SolidField(Source):  # type: ignore[misc]
    """A cell field of the solid (cell means), optionally on one body of the mesh::

    {type: solidField, field: von_mises, body: cup} | max
    """

    type: Literal["solidField"] = "solidField"
    field: CellField
    body: Optional[str] = None

    def resolve(self, ctx: Context) -> InternalDataSet:
        region = solid_region(ctx)
        values = cell_values(region, self.field)
        mask = _body_mask(region, self.body, len(values))
        if mask is not None:
            mask = of_all(region, mask)
        values = of_all(region, values)
        return InternalDataSet(
            name=self.field, field=values, mask=mask, geometry=solid_cells(region)
        )


@Source.register
class SolidPatch(Source):  # type: ignore[misc]
    """A field on the facets of one patch: ``T``, ``D``, ``von_mises`` (adjacent cell) or the
    ``traction`` ``sigma . n``; ``surfIntegrate`` of the traction is the patch force::

    {type: solidPatch, field: traction, patch: lugs} | surfIntegrate
    """

    type: Literal["solidPatch"] = "solidPatch"
    field: Literal["T", "D", "von_mises", "traction"]
    patch: str

    def resolve(self, ctx: Context) -> PatchDataSet:
        from dolfinx import fem  # noqa: PLC0415

        region = solid_region(ctx)
        _, cells, geometry = patch_facets(region, self.patch)
        if self.field != "traction":
            values = cell_values(region, self.field)[cells]
            return patch_data(region, f"{self.field}_{self.patch}", values, geometry)
        if region.mechanical is None:
            raise ValueError("postProcess: the traction needs the mechanical problem")
        msh = region.mesh.mesh
        gdim = msh.geometry.dim
        S = fem.functionspace(msh, ("DG", 0, (3, 3)))
        sigma = fem.Function(S)
        sigma.interpolate(
            fem.Expression(region.mechanical.stress(), S.element.interpolation_points)
        )
        stress = sigma.x.array.reshape(-1, 3, 3)[cells]
        normals = np.pad(geometry._normals[:, :gdim], ((0, 0), (0, 3 - gdim)))
        traction = np.einsum("fij,fj->fi", stress, normals)
        return patch_data(region, f"traction_{self.patch}", traction, geometry)
