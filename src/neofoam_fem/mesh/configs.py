"""The mesh of a solid case: a generated line, rectangle or box, or a gmsh file."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import Field, field_serializer

from neofoam_fem.io.base import Io, Var, Vec

__all__ = [
    "Box",
    "GmshFile",
    "Interval",
    "MeshSpec",
    "Rectangle",
]


class Interval(Io):
    """1D mesh ``[x0, x0 + L]``; patches ``xmin``, ``xmax`` (thermal only)."""

    type: Literal["interval"] = "interval"
    length: float = Var(1.0, 1e-9, 1e6, "m", "length")
    cells: int = Field(20, ge=1)
    x0: float = Var(0.0, unit="m", doc="start")


class Rectangle(Io):
    """2D mesh; patches ``xmin``, ``xmax``, ``ymin``, ``ymax``."""

    type: Literal["rectangle"] = "rectangle"
    lengths: tuple[float, float] = Vec((1.0, 1.0), "m", "side lengths")
    cells: tuple[int, int] = (20, 20)
    origin: tuple[float, float] = Vec((0.0, 0.0), "m", "lower corner")
    quadrilateral: bool = True


class Box(Io):
    """3D mesh; patches ``xmin``, ``xmax``, ``ymin``, ``ymax``, ``zmin``, ``zmax``."""

    type: Literal["box"] = "box"
    lengths: tuple[float, float, float] = Vec((1.0, 1.0, 1.0), "m", "side lengths")
    cells: tuple[int, int, int] = (10, 10, 10)
    origin: tuple[float, float, float] = Vec((0.0, 0.0, 0.0), "m", "lower corner")
    hexahedral: bool = True


class GmshFile(Io):
    """A gmsh ``.msh`` file; patches are its named physical groups of dimension ``gdim - 1``
    (from FreeCAD: export STEP, then :func:`neofoam_fem.mesh.solid_mesh.step_to_msh`)."""

    type: Literal["gmsh"] = "gmsh"
    path: Path
    gdim: int = Field(3, ge=2, le=3)
    scale: float = Var(1.0, 1e-9, 1e9, "-", "coordinate scale (e.g. 1e-3 for mm)")

    @field_serializer("path")
    def _path_as_text(self, path: Path) -> str:
        """A plain string, so the case writes as YAML (NeoFOAM's ``save_case``)."""
        return str(path)


MeshSpec = Annotated[Union[Interval, Rectangle, Box, GmshFile], Field(discriminator="type")]
