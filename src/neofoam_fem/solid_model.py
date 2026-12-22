"""``models.solid`` of a solid region: the solid and its VTKHDF output.

In a module of its own, so an optional model can name the type of what it gets injected::

    def step(ctx: Context, solid: Model[SolidModel]) -> None: ...
"""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from neofoam_fem.io.field_io import FieldIO, Results
from neofoam_fem.solid.configs import SolidCase

if TYPE_CHECKING:
    from neofoam_fem.solid.region import ResultWriter, SolidRegion

__all__ = ["SolidModel"]


class SolidModel:
    """``models.solid``: the :class:`~neofoam_fem.solid.region.SolidRegion` and its output."""

    def __init__(self, case: SolidCase, case_dir: Path, region: Optional[str]) -> None:
        from neofoam_fem.io.case_config import read_yaml  # noqa: PLC0415
        from neofoam_fem.solid.region import SolidRegion  # dolfinx only here  # noqa: PLC0415

        self.region = SolidRegion(case, case_dir=case_dir, region=region)
        #: the folder of the region's results
        self.results = case_dir / "results" / (region or "")

        path = case_dir / "system/controlDict.yaml"
        control = read_yaml(path) if path.exists() else {}
        self._output = output_config(control, case_dir, self.results / "solid.vtkhdf")
        self._writer: ResultWriter | _VtkHdfOutput | None = None

    def start_step(self) -> None:
        self.region.start_step()

    def solve(self, dt: float, time: float) -> None:
        self.region.time = time
        self.region.solve(dt)

    def write(self, time: float) -> None:
        if self._output is None:
            return
        if self._writer is None:
            self._writer = make_writer(self.region, self._output)
        self._writer.write(time)

    def close_output(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class _VtkHdfOutput:
    """``T``, ``D`` (components and magnitude) on P1 and the von Mises stress per cell, with
    NeoN's VTKHDF writer (one mesh, appended steps)."""

    # dolfinx tensor-product vertex order -> VTK order
    _PERMUTATION = {4: [0, 1, 3, 2], 8: [0, 1, 3, 2, 4, 5, 7, 6]}

    def __init__(self, region: Any, path: Path) -> None:
        from dolfinx import fem  # noqa: PLC0415
        from neon.vtkhdf import UnstructuredMesh, VtkHdfWriter  # noqa: PLC0415

        msh = region.mesh.mesh
        self.region = region
        self._V = fem.functionspace(msh, ("Lagrange", 1))
        # every process writes its own cells, with all their points
        self._n_cells = msh.topology.index_map(msh.topology.dim).size_local
        cells = self._V.dofmap.list[: self._n_cells]
        n = cells.shape[1]
        # VTK cell types: line 3, triangle 5, quad 9, tetra 10, hexahedron 12
        types = {(1, 2): 3, (2, 3): 5, (2, 4): 9, (3, 4): 10, (3, 8): 12}
        cell_type = types[(msh.topology.dim, n)]
        if not (msh.topology.dim == 3 and n == 4) and n in self._PERMUTATION:
            cells = cells[:, self._PERMUTATION[n]]
        points = np.zeros((len(self._V.tabulate_dof_coordinates()), 3))
        points[:, : msh.geometry.dim] = self._V.tabulate_dof_coordinates()[:, : msh.geometry.dim]
        n_cells, n_vertices = cells.shape
        mesh = UnstructuredMesh(
            points,
            connectivity=cells.ravel(),
            offsets=np.arange(0, n_cells * n_vertices + 1, n_vertices),
            cell_types=np.full(n_cells, cell_type, dtype=np.uint8),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = VtkHdfWriter(path, mesh, region.comm if region.comm.size > 1 else None)
        self._scalar = fem.Function(self._V)
        if region.mechanical is not None:
            gdim = msh.geometry.dim
            self._vector = fem.Function(fem.functionspace(msh, ("Lagrange", 1, (gdim,))))
            self._dg0 = fem.Function(fem.functionspace(msh, ("DG", 0)))

    def write(self, time: float) -> None:
        point_data: dict[str, np.ndarray] = {}
        cell_data: dict[str, np.ndarray] = {}
        if self.region.thermal is not None:
            self._scalar.interpolate(self.region.thermal.T)
            point_data["T"] = self._scalar.x.array.copy()
        if self.region.mechanical is not None:
            mech = self.region.mechanical
            self._vector.interpolate(mech.u)
            D = self._vector.x.array.reshape(-1, mech.gdim)
            for i, c in enumerate("xyz"[: mech.gdim]):
                point_data[f"D_{c}"] = D[:, i].copy()
            point_data["D_mag"] = np.linalg.norm(D, axis=1)
            self._dg0.interpolate(mech.von_mises())
            cell_data["von_mises"] = self._dg0.x.array[: self._n_cells].copy()
            if mech.density is not None:
                cell_data["density"] = mech.density.filtered.x.array[: self._n_cells].copy()
        self._file.write(time, point_data=point_data, cell_data=cell_data)

    def close(self) -> None:
        # NeoN closes the file after each step.
        pass


def output_config(
    control: Mapping[str, Any], root: Path, default: Path | None = None
) -> Results | None:
    if "fieldIO" not in control:
        return Results(type="vtkhdf", file=default) if default else None
    results = FieldIO.model_validate(control["fieldIO"]).writers.results
    if results:
        return Results(type=results.type, file=root / results.file)
    return None


def make_writer(region: "SolidRegion", output: Results) -> "ResultWriter | _VtkHdfOutput":
    from neofoam_fem.solid.region import ResultWriter  # noqa: PLC0415

    if output.type == "vtx":
        return ResultWriter(region, output.file)
    return _VtkHdfOutput(region, output.file)
