"""A material density per cell for topology optimisation: SIMP stiffness and density filter.

The values ``x`` in [0, 1] come from a ``.npy`` file. The filter smooths them over the cells
within its radius, which removes checkerboards and features thinner than the radius; the
stiffness follows the filtered density::

    filtered_i = sum_j w_ij x_j / sum_j w_ij,   w_ij = V_j max(0, radius - |c_i - c_j|)
    E_i = E (min_stiffness + (1 - min_stiffness) filtered_i ^ penalty)

``V_j`` is the volume of a cell, ``c_j`` its centre. The weight scales with ``filtered``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

from neofoam_fem.io import Density
from neofoam_fem.mesh import SolidMesh

__all__ = ["CellDensity"]


class CellDensity:
    """The density of *settings* on the cells of *mesh*, read from *path*."""

    def __init__(self, mesh: SolidMesh, settings: Density, path: Path) -> None:
        if mesh.mesh.comm.size > 1:
            raise ValueError("a density per cell does not support several processes")
        self._order = mesh.cells_in_file()
        values = _read(path, len(self._order))
        self._space = fem.functionspace(mesh.mesh, ("DG", 0))
        self._filter = _filter(self._space, settings.filter_radius)
        #: the filtered density, piecewise constant
        self.filtered = fem.Function(self._space, name="density")
        self.filtered.x.array[:] = self._filter @ values[self._order]
        lowest = settings.min_stiffness
        #: the stiffness relative to the full material
        self.stiffness: Any = lowest + (1 - lowest) * self.filtered**settings.penalty

    def derivative(self, functional: Any) -> np.ndarray:
        """The derivative of *functional* by the values of the file, in the file's order."""
        form = ufl.derivative(functional, self.filtered, ufl.TestFunction(self._space))
        derivative = np.empty(len(self._order))
        derivative[self._order] = self._filter.T @ fem.assemble_vector(fem.form(form)).array
        return derivative


def _read(path: Path, n_cells: int) -> np.ndarray:
    values = np.load(path)
    if values.shape != (n_cells,):
        raise ValueError(f"{path}: needs one value per cell, ({n_cells},), not {values.shape}")
    if not np.all((values >= 0.0) & (values <= 1.0)):  # also refuses nan
        raise ValueError(f"{path}: a density must lie between 0 and 1")
    return np.asarray(values, dtype=float)


def _filter(space: fem.FunctionSpace, radius: float) -> csr_matrix:
    """The matrix from the cells' values to their filtered values."""
    msh = space.mesh
    volumes = fem.assemble_vector(fem.form(ufl.TestFunction(space) * ufl.dx)).array
    n = len(volumes)
    if radius == 0.0:
        return diags(np.ones(n), format="csr")
    tree = cKDTree(dmesh.compute_midpoints(msh, msh.topology.dim, np.arange(n, dtype=np.int32)))
    pairs = tree.sparse_distance_matrix(tree, radius, output_type="ndarray")
    weights = (radius - pairs["v"]) * volumes[pairs["j"]]
    matrix = csr_matrix((weights, (pairs["i"], pairs["j"])), shape=(n, n))
    return diags(1.0 / np.asarray(matrix.sum(axis=1)).ravel()) @ matrix
