"""A dolfinx mesh as NeoFOAM's ``neofoam.io.vtkhdf.MeshExport``: this process's piece of the
mesh as VTK unstructured-grid arrays, for :class:`neofoam.io.vtkhdf.VtkHdfWriter`.

The piece is linear whatever the field or geometry degree: the points are the dofs of P1 on the
mesh (the vertices this process holds, ghosts included, so every owned cell is complete) and the
cells are the owned cells over them, in VTK vertex order. Point data therefore lives on
:attr:`DolfinxMeshExport.V` (interpolate into it) and cell data on the first :attr:`n_cells`
cells.

    export = DolfinxMeshExport(msh)
    writer = VtkHdfWriter(path, export, comm=msh.comm)
"""

from typing import Any

import numpy as np

__all__ = ["DolfinxMeshExport"]

# dolfinx tensor-product vertex order -> VTK order (quadrilateral, hexahedron)
_PERMUTATION = {4: [0, 1, 3, 2], 8: [0, 1, 3, 2, 4, 5, 7, 6]}
# (topological dimension, vertices per cell) -> VTK cell type:
# line 3, triangle 5, quad 9, tetra 10, hexahedron 12
_VTK_TYPES = {(1, 2): 3, (2, 3): 5, (2, 4): 9, (3, 4): 10, (3, 8): 12}


def _pad3(x: np.ndarray) -> np.ndarray:
    """Points ``(n, gdim)`` as ``(n, 3)``."""
    out = np.zeros((len(x), 3))
    out[:, : x.shape[1]] = x
    return out


class DolfinxMeshExport:
    """This process's owned cells of ``msh`` (a ``dolfinx.mesh.Mesh``) over P1 points."""

    def __init__(self, msh: Any) -> None:
        from dolfinx import fem

        tdim = msh.topology.dim
        self.V = fem.functionspace(msh, ("Lagrange", 1))
        self.n_cells = int(msh.topology.index_map(tdim).size_local)
        cells = self.V.dofmap.list[: self.n_cells]
        n = cells.shape[1]
        self._cell_type = _VTK_TYPES[(tdim, n)]
        if not (tdim == 3 and n == 4) and n in _PERMUTATION:
            cells = cells[:, _PERMUTATION[n]]
        self._cells = np.ascontiguousarray(cells, dtype=np.int64)
        self._points = _pad3(self.V.tabulate_dof_coordinates()[:, : msh.geometry.dim])

    def points(self) -> np.ndarray:
        return self._points

    def connectivity(self) -> np.ndarray:
        return self._cells.reshape(-1)

    def offsets(self) -> np.ndarray:
        n = self._cells.shape[1]
        return np.arange(0, self._cells.size + 1, n, dtype=np.int64)

    def cell_types(self) -> np.ndarray:
        return np.full(self.n_cells, self._cell_type, dtype=np.uint8)
