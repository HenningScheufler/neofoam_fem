"""The coupled patches of a solid region as NeoFOAM ``@coupled`` ports, named after the patch.

=====================  ==================================  ==================================
``solid.yaml`` type    sends                               receives
=====================  ==================================  ==================================
``coupledConduction``  ``NearWallTemperature{T, kDelta}``  ``NearWallTemperature{T, kDelta}``
``coupledForce``       ``WallDisplacement{D}``             ``WallTraction{traction}``
=====================  ==================================  ==================================

``coupledConduction`` is Robin on both sides (the partner is ``coupledMixed``): the solid
sends its sink temperature ``T + q_out / h`` and ``h = k / delta`` at the patch dofs. The
port's rows are the patch dofs, padded to 3D: they are its face centres (the thermal data and
``WallTraction``) and its patch points (``WallDisplacement``).
"""

from typing import Any

import numpy as np
from neofoam.framework.coupling import coupled
from neofoam.solver.regions import NearWallTemperature, WallDisplacement, WallTraction

from neofoam_fem.coupling.thermoelastic import temperature_cell_centres
from neofoam_fem.fields.bc import CoupledConduction, CoupledForce


def _pad3(rows: np.ndarray) -> np.ndarray:
    """``(n, dim)`` rows as ``(n, 3)``, zeros added."""
    rows = np.asarray(rows, dtype=float).reshape(len(rows), -1)
    padded = np.zeros((len(rows), 3))
    padded[:, : rows.shape[1]] = rows
    return padded


@coupled
class ConductionPort:
    """``coupledConduction``: Robin, the partner's near-wall temperature and conductance."""

    def __init__(self, interface: Any) -> None:
        self.interface = interface

    @coupled.sends  # type: ignore[misc]
    def send(self) -> NearWallTemperature:
        return NearWallTemperature(
            T=self.interface.sink_temperature(), kDelta=self.interface.heat_transfer_coefficient()
        )

    @coupled.receives  # type: ignore[misc]
    def receive(self, data: NearWallTemperature) -> None:
        self.interface.receive(data.T, data.kDelta)


@coupled
class ForcePort:
    """``coupledForce``: takes the partner's traction, sends its displacement."""

    def __init__(self, interface: Any) -> None:
        self.interface = interface

    @coupled.sends  # type: ignore[misc]
    def send(self) -> WallDisplacement:
        return WallDisplacement(D=_pad3(self.interface.displacement()))

    @coupled.receives  # type: ignore[misc]
    def receive(self, data: WallTraction) -> None:
        gdim = self.interface.coordinates().shape[1]
        self.interface.receive_traction(np.asarray(data.traction)[:, :gdim])


def coupled_ports(region: Any) -> dict[str, Any]:
    """The ``@coupled`` port of each coupled patch of the :class:`SolidRegion`, by patch."""
    case = region.case
    thermal = case.thermal.patches if case.thermal else {}
    mechanical = case.mechanical.patches if case.mechanical else {}
    ports: dict[str, Any] = {}
    for patch, bc in thermal.items():
        if isinstance(bc, CoupledConduction):
            ports[patch] = ConductionPort(region.thermal_interface(patch))
    for patch, bc in mechanical.items():
        if isinstance(bc, CoupledForce):
            if patch in ports:
                raise ValueError(
                    f"patch {patch!r} is both coupledConduction and coupledForce; a port's "
                    "patch has one set of points, so couple one of them on another patch"
                )
            ports[patch] = ForcePort(region.mechanical_interface(patch))
    return ports


class SolidGeometry:
    """The region's mesh geometry for the coupling: a port's faces and points are its dofs."""

    def __init__(self, ports: dict[str, Any], temperature_region: Any = None) -> None:
        self._ports = ports
        self._temperature_region = temperature_region

    def face_centres(self, patch: str) -> Any:
        return _pad3(self._ports[patch].interface.coordinates())

    def face_areas(self, patch: str) -> Any:
        return None

    def patch_points(self, patch: str) -> Any:
        return _pad3(self._ports[patch].interface.coordinates())

    def cell_centres(self) -> Any:
        if self._temperature_region is not None:
            return temperature_cell_centres(self._temperature_region)
        return None

    def cell_volumes(self) -> Any:
        return None
