"""Uniform field values in a static VTKHDF grid's FieldData."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast
from urllib.parse import quote

import numpy as np
from numpy.typing import ArrayLike

from neofoam_fem.io.base import Io


class Reader(Io):
    type: Literal["vtkhdf"]
    file: Path


class Results(Io):
    type: Literal["vtkhdf", "vtx"]
    file: Path


class Writers(Io):
    results: Results | None = None


class FieldIO(Io):
    reader: Reader | None = None
    writers: Writers = Writers()


def write_uniform(path: Path, values: Mapping[str, ArrayLike]) -> None:
    """One carrier vertex. Each named field array holds exactly one tuple."""
    from vtkmodules.util.numpy_support import numpy_to_vtk  # noqa: PLC0415
    from vtkmodules.vtkCommonCore import vtkPoints  # noqa: PLC0415
    from vtkmodules.vtkCommonDataModel import VTK_VERTEX, vtkUnstructuredGrid  # noqa: PLC0415
    from vtkmodules.vtkIOHDF import vtkHDFWriter  # noqa: PLC0415

    grid = vtkUnstructuredGrid()
    points = vtkPoints()
    points.InsertNextPoint(0, 0, 0)
    grid.SetPoints(points)
    grid.InsertNextCell(VTK_VERTEX, 1, [0])
    for key, value in values.items():
        data = np.asarray(value, dtype=float)
        if data.ndim > 1 or not 1 <= data.size <= 3 or not np.isfinite(data).all():
            raise ValueError(f"Expected a finite uniform scalar or vector for {key}")
        array = numpy_to_vtk(data.reshape(1, -1), deep=True)  # type: ignore[no-untyped-call]
        array.SetName(quote(key, safe=""))
        grid.GetFieldData().AddArray(array)
    writer = vtkHDFWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(grid)
    if not writer.Write():
        raise OSError(f"Cannot write {path}")


class UniformData:
    def __init__(self, path: Path):
        from vtkmodules.vtkIOHDF import vtkHDFReader  # noqa: PLC0415

        reader = vtkHDFReader()
        if not path.is_file() or not reader.CanReadFile(str(path)):
            raise ValueError(f"Cannot read VTKHDF input {path}")
        reader.SetFileName(str(path))
        reader.Update()
        if reader.GetNumberOfSteps() > 1:
            raise ValueError("Expected static VTKHDF FieldData")
        self.data = reader.GetOutputDataObject(0).GetFieldData()

    def read(self, key: str, size: int = 1) -> float | tuple[float, ...]:
        array = self.data.GetArray(quote(key, safe=""))
        if array is None or array.GetNumberOfTuples() != 1 or array.GetNumberOfComponents() != size:
            raise ValueError(f"Expected one FieldData tuple with {size} components for {key}")
        values = cast(tuple[float, ...], array.GetTuple(0))
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite data for {key}")
        return values[0] if size == 1 else values
