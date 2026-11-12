"""Fallback only: delete this module once the NeoFOAM pin (``NEOFOAM_REF`` in pixi.toml)
includes ``neofoam.io.vtkhdf``, whose ``VtkHdfWriter`` :mod:`neofoam_mechanics.region` uses
when it imports (one file, one part per process; this module writes one file per process).

A transient VTKHDF file (``.vtkhdf``, ParaView >= 5.12) of one unstructured mesh: the points
and cells once, then point and cell data appended per time step.

Every :meth:`VtkHdfFile.write` opens, appends and closes the file, so a run that ends without
a finalizer (a NeoFOAM region has none) leaves a complete file.

    out = VtkHdfFile(path, points, cells, cell_type)
    out.write(0.1, point_data={"T": T}, cell_data={"von_mises": vm})

Layout (VTKHDF 2.1, ``UnstructuredGrid`` with ``Steps``): the data of step ``i`` of a field
starts at ``Steps/PointDataOffsets/<name>[i]`` in ``PointData/<name>``; the mesh offsets of
every step are 0 (one static mesh).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np

__all__ = ["VtkHdfFile"]


def _appendable(group: Any, name: str, data: np.ndarray) -> None:
    """Append ``data`` (rows) to the resizable dataset ``group[name]``, created on first use."""
    data = np.asarray(data)
    if name not in group:
        group.create_dataset(name, data=data, maxshape=(None, *data.shape[1:]), chunks=True)
        return
    dataset = group[name]
    start = dataset.shape[0]
    dataset.resize(start + data.shape[0], axis=0)
    dataset[start:] = data


class VtkHdfFile:
    """One mesh (``points`` ``(n, 3)``, ``cells`` ``(m, k)`` of one VTK ``cell_type``) and its
    fields over time, in ``path`` (overwritten)."""

    def __init__(self, path: Path, points: np.ndarray, cells: np.ndarray, cell_type: int) -> None:
        import h5py

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        points = np.asarray(points, dtype=float)
        cells = np.asarray(cells, dtype=np.int64)
        self.n_points, self.n_cells = len(points), len(cells)
        with h5py.File(self.path, "w") as f:
            root = f.create_group("VTKHDF")
            root.attrs["Version"] = (2, 1)
            kind = "UnstructuredGrid"
            root.attrs.create("Type", np.bytes_(kind), dtype=f"S{len(kind)}")
            root.create_dataset("NumberOfPoints", data=[self.n_points], dtype=np.int64)
            root.create_dataset("NumberOfCells", data=[self.n_cells], dtype=np.int64)
            root.create_dataset("NumberOfConnectivityIds", data=[cells.size], dtype=np.int64)
            root.create_dataset("Points", data=points)
            root.create_dataset("Connectivity", data=cells.reshape(-1))
            offsets = np.arange(0, cells.size + 1, cells.shape[1], dtype=np.int64)
            root.create_dataset("Offsets", data=offsets)
            root.create_dataset("Types", data=np.full(self.n_cells, cell_type, dtype=np.uint8))
            root.create_group("PointData")
            root.create_group("CellData")
            steps = root.create_group("Steps")
            steps.attrs["NSteps"] = 0
            for name in ("PointDataOffsets", "CellDataOffsets"):
                steps.create_group(name)

    def write(
        self,
        time: float,
        point_data: Optional[Mapping[str, np.ndarray]] = None,
        cell_data: Optional[Mapping[str, np.ndarray]] = None,
    ) -> None:
        """Append one time step."""
        import h5py

        with h5py.File(self.path, "a") as f:
            root = f["VTKHDF"]
            steps = root["Steps"]
            _appendable(steps, "Values", np.array([time], dtype=float))
            for name in ("PartOffsets", "PointOffsets", "CellOffsets"):
                _appendable(steps, name, np.zeros(1, dtype=np.int64))
            _appendable(steps, "NumberOfParts", np.ones(1, dtype=np.int64))
            _appendable(steps, "ConnectivityIdOffsets", np.zeros((1, 1), dtype=np.int64))
            for kind, data, size in (
                ("Point", point_data or {}, self.n_points),
                ("Cell", cell_data or {}, self.n_cells),
            ):
                values = root[f"{kind}Data"]
                offsets = steps[f"{kind}DataOffsets"]
                for name, array in data.items():
                    array = np.asarray(array, dtype=float)
                    if len(array) != size:
                        raise ValueError(
                            f"{kind.lower()} data {name}: {len(array)} rows, {size} expected"
                        )
                    start = values[name].shape[0] if name in values else 0
                    _appendable(offsets, name, np.array([start], dtype=np.int64))
                    _appendable(values, name, array)
            steps.attrs["NSteps"] = int(steps["Values"].shape[0])
