"""One-way cell-temperature transfer from a heat-conduction region to a mechanical one."""

from typing import TYPE_CHECKING, cast

import numpy as np
from neofoam.framework.coupling import Array, CellData, coupled

if TYPE_CHECKING:
    from dolfinx import fem

    from neofoam_fem.solid.region import SolidRegion


def _owned_cells(region: "SolidRegion") -> np.ndarray:
    topology = region.mesh.mesh.topology
    return np.arange(topology.index_map(topology.dim).size_local, dtype=np.int32)


def temperature_cell_centres(region: "SolidRegion") -> np.ndarray:
    from dolfinx.mesh import compute_midpoints  # noqa: PLC0415

    mesh = region.mesh.mesh
    return cast(np.ndarray, compute_midpoints(mesh, mesh.topology.dim, _owned_cells(region)))


def _cell_dofs(field: "fem.Function", cells: np.ndarray) -> np.ndarray:
    dofmap = field.function_space.dofmap
    return np.fromiter((dofmap.cell_dofs(cell)[0] for cell in cells), dtype=np.int32)


class CellTemperature(CellData):  # type: ignore[misc]
    temperature: Array


@coupled
class TemperatureSender:
    def __init__(self, region: "SolidRegion") -> None:
        from dolfinx import fem  # noqa: PLC0415

        if region.thermal is None:
            raise ValueError("the temperature sender needs a thermal problem")
        temperature = region.thermal.T
        space = fem.functionspace(region.mesh.mesh, ("DG", 0))
        self._sampled = fem.Function(space)
        self._at_centres = fem.Expression(temperature, space.element.interpolation_points)
        self._cells = _owned_cells(region)
        self._dofs = _cell_dofs(self._sampled, self._cells)

    @coupled.sends  # type: ignore[misc]
    def send(self) -> CellTemperature:
        self._sampled.interpolate(self._at_centres, cells0=self._cells)
        return CellTemperature(temperature=self._sampled.x.array[self._dofs])


@coupled
class TemperatureReceiver:
    def __init__(self, region: "SolidRegion") -> None:
        if region.mechanical is None or region.mechanical.partner_temperature is None:
            raise ValueError("the temperature receiver needs standalone thermoelastic mechanics")
        self._field = region.mechanical.partner_temperature
        self._dofs = _cell_dofs(self._field, _owned_cells(region))

    @coupled.receives  # type: ignore[misc]
    def receive(self, data: CellTemperature) -> None:
        self._field.x.array[self._dofs] = data.temperature
        self._field.x.scatter_forward()
