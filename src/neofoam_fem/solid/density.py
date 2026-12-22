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
from mpi4py import MPI
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

from neofoam_fem.mesh.solid_mesh import SolidMesh
from neofoam_fem.solid.configs import Density

__all__ = ["CellDensity"]


class CellDensity:
    """The density of *settings* on the cells of *mesh*, read from *path*.

    On several processes each one filters its own cells over those of all, so the filter reaches
    across the borders of the partition and gives what one process gives."""

    def __init__(self, mesh: SolidMesh, settings: Density, path: Path) -> None:
        self._comm = mesh.mesh.comm
        self._space = fem.functionspace(mesh.mesh, ("DG", 0))
        dofs = self._space.dofmap
        self._n_owned = dofs.index_map.size_local
        in_file = np.empty(self._n_owned, dtype=np.int64)
        in_file[dofs.list[: self._n_owned, 0]] = mesh.cells_in_file()[: self._n_owned]
        n_cells = dofs.index_map.size_global
        values = _read(path, n_cells)
        self._filter = _filter(self._space, settings.filter_radius, in_file, n_cells)
        #: the filtered density, piecewise constant
        self.filtered = fem.Function(self._space, name="density")
        self.filtered.x.array[: self._n_owned] = self._filter @ values
        self.filtered.x.scatter_forward()
        lowest = settings.min_stiffness
        #: the stiffness relative to the full material
        self.stiffness: Any = lowest + (1 - lowest) * self.filtered**settings.penalty

    def derivative(self, functional: Any) -> np.ndarray:
        """The derivative of *functional* by the values of the file, in the file's order; all of
        it on every process."""
        test = ufl.TestFunction(self._space)  # type: ignore[no-untyped-call]
        form = ufl.derivative(functional, self.filtered, test)  # type: ignore[no-untyped-call]
        by_filtered = fem.assemble_vector(fem.form(form)).array[: self._n_owned]
        return _sum(self._comm, self._filter.T @ by_filtered)


def _sum(comm: MPI.Comm, array: np.ndarray) -> np.ndarray:
    total = np.empty_like(array)
    comm.Allreduce(array, total)
    return total


def _read(path: Path, n_cells: int) -> np.ndarray:
    values = np.load(path)
    if values.shape != (n_cells,):
        raise ValueError(f"{path}: needs one value per cell, ({n_cells},), not {values.shape}")
    if not np.all((values >= 0.0) & (values <= 1.0)):  # also refuses nan
        raise ValueError(f"{path}: a density must lie between 0 and 1")
    return np.asarray(values, dtype=float)


def _filter(
    space: fem.FunctionSpace, radius: float, in_file: np.ndarray, n_cells: int
) -> csr_matrix:
    """The matrix from the values of the file to the filtered values of this process's cells,
    which are at *in_file* in the file."""
    n = len(in_file)
    if radius == 0.0:
        return csr_matrix((np.ones(n), (np.arange(n), in_file)), shape=(n, n_cells))
    centres, volumes = np.zeros((n_cells, 3)), np.zeros(n_cells)
    centres[in_file] = space.tabulate_dof_coordinates()[:n]
    test = ufl.TestFunction(space)  # type: ignore[no-untyped-call]
    volumes[in_file] = fem.assemble_vector(fem.form(test * ufl.dx)).array[:n]
    centres, volumes = _sum(space.mesh.comm, centres), _sum(space.mesh.comm, volumes)
    tree, own = cKDTree(centres), cKDTree(centres[in_file])
    pairs = own.sparse_distance_matrix(tree, radius, output_type="ndarray")
    weights = (radius - pairs["v"]) * volumes[pairs["j"]]
    matrix = csr_matrix((weights, (pairs["i"], pairs["j"])), shape=(n, n_cells))
    return diags(1.0 / np.asarray(matrix.sum(axis=1)).ravel()) @ matrix
