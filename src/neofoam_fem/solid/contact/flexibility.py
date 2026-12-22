# SPDX-License-Identifier: GPL-3.0-or-later
"""Frictionless contact by the flexibility method: the problem reduced to the contact surface.

The bodies are linear, so the contact forces ``f`` (one per node of the slave patch) change the
gaps at these nodes linearly. With ``C`` the mean gap around each node as a function of the
displacement and ``K`` the stiffness,

    g = g_free + S f + H a        S = C K^-1 C^T        (the compliance matrix, dense)
    f >= 0,  g >= 0,  f g = 0     (a linear complementarity problem)

``K`` is factorised once and ``S`` costs one back-substitution per node; after that every change
of the load-free gap (a tolerance, a crown, roughness) is a small dense problem. There is no
penalty and no stabilisation parameter. The method is that of CoFEBEM (Y. Boye, V. A. Yastrebov,
https://github.com/cofebem/cofebem-python); this is an own implementation on dolfinx.

Mortar, small sliding: the pressure is continuous and linear on the slave facets; their quadrature
points are projected once, in the reference configuration, onto the master facets, and the gap
runs along the master's outward normal. A body held only by the contact keeps its rigid motions
``R``: their amplitudes ``a`` are unknowns (``H = C R``) and the forces balance the load.

Serial, tetrahedra, ``K`` by a direct solver: memory limits the mesh (about 5 GB for 100 000
quadratic tetrahedra).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import basix
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import apply_lifting, assemble_matrix, assemble_vector, set_bc
from petsc4py import PETSc
from scipy.spatial import cKDTree

from neofoam_fem.solid.configs import Contact
from neofoam_fem.solid.contact.penalty import ContactResult

if TYPE_CHECKING:
    from neofoam_fem.solid.mechanical import MechanicalProblem

__all__ = ["FlexibilityContactSolver", "solve_contact"]

#: Master facets tried for each quadrature point, nearest centres first.
NEAR_FACETS = 24
#: A node counts when this share of its area faces the master surface.
MIN_COVERAGE = 0.01
#: Back-substitutions per block of right-hand sides.
BLOCK = 64
#: A rigid motion is free when the supports resist it by less than this (motions of unit size).
FREE_MOTION = 1e-8

_KEEP = np.array([[j for j in range(4) if j != i] for i in range(4)])


def solve_contact(
    S: np.ndarray, gap: np.ndarray, H: np.ndarray, load: np.ndarray, max_iterations: int = 50
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    """Forces ``f >= 0`` with gaps ``gap + S f + H a >= 0``, zero product and ``H^T f = -load``.

    Primal-dual active set: exact once the set of closed nodes repeats. Returns the forces, the
    gaps, ``a``, the iterations and whether the set repeated."""
    n, m = H.shape
    stiffness = 1.0 / np.mean(np.diag(S))
    reach = np.abs(H).max() if m else 1.0
    closed = np.ones(n, dtype=bool)
    force, a = np.zeros(n), np.zeros(m)
    for iteration in range(1, max_iterations + 1):
        on = np.flatnonzero(closed)
        if m and len(on) < m:
            raise RuntimeError("contact: too few closed nodes to hold a free body")
        force = np.zeros(n)
        if len(on) + m:
            # forces in units of the stiffness, motions in units of their reach
            matrix = np.zeros((len(on) + m, len(on) + m))
            matrix[: len(on), : len(on)] = S[np.ix_(on, on)] * stiffness
            matrix[: len(on), len(on) :] = H[on] / reach
            matrix[len(on) :, : len(on)] = H[on].T / reach
            rhs = np.concatenate([-gap[on], -load / (stiffness * reach)])
            x = scipy.linalg.solve(matrix, rhs, assume_a="sym")
            force[on], a = x[: len(on)] * stiffness, x[len(on) :] / reach
        gaps = gap + S @ force + H @ a
        gaps[on] = 0.0
        new = force - stiffness * gaps > 0
        if np.array_equal(new, closed):
            return force, gaps, a, iteration, True
        closed = new
    return force, gaps, a, max_iterations, False


def _directions(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All singular values and right singular vectors (rows) of a tall, thin matrix."""
    square = np.vstack([matrix, np.zeros((matrix.shape[1],) * 2)])  # at least as many rows
    _, values, rows = np.linalg.svd(square, full_matrices=False)
    return values, rows


def _triangles(msh: Any, facets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells behind the facets, the facets' corners and their outward unit normals."""
    msh.topology.create_connectivity(2, 3)
    cells = np.array([msh.topology.connectivity(2, 3).links(f)[0] for f in facets], dtype=np.int32)
    corners = msh.geometry.x[dmesh.entities_to_geometry(msh, 2, facets, False)]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    inside = dmesh.compute_midpoints(msh, 3, cells)
    inwards = ((corners.mean(axis=1) - inside) * normal).sum(axis=1) < 0
    normal[inwards] *= -1
    return cells, corners, normal


def _barycentric(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Barycentric weights (n, 3) of each point's projection on its own triangle (n, 3, 3)."""
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    d = points - corners[:, 0]
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    p1, p2 = (d * e1).sum(1), (d * e2).sum(1)
    det = d11 * d22 - d12**2
    w1, w2 = (d22 * p1 - d12 * p2) / det, (d11 * p2 - d12 * p1) / det
    return np.stack([1 - w1 - w2, w1, w2], axis=1)


class _Pair:
    """One ``Contact``: its nodes, their areas and load-free gaps, and the gap operator."""

    def __init__(self, problem: "MechanicalProblem", contact: Contact) -> None:
        msh = problem.V.mesh
        mesh = problem.region.mesh
        slave, master = mesh.facets(contact.slave), mesh.facets(contact.master)
        name = f"contact {contact.slave} -> {contact.master}"
        if len(slave) == 0 or len(master) == 0:
            raise ValueError(f"{name}: an empty patch")
        cells, corners, _ = _triangles(msh, slave)
        reference, weights = basix.make_quadrature(
            basix.CellType.triangle, 2 * problem.settings.degree + 1
        )
        reference = np.asarray(reference)
        weights = np.asarray(weights)
        shape = np.column_stack([1 - reference.sum(axis=1), reference])  # (q, 3)
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        area = (np.linalg.norm(cross, axis=1)[:, None] * weights).ravel()
        points = np.einsum("qk,fkd->fqd", shape, corners).reshape(-1, 3)
        facet = np.repeat(np.arange(len(slave)), len(weights))
        nodes = dmesh.entities_to_geometry(msh, 2, slave, False)[facet]  # (p, 3)
        phi = np.tile(shape, (len(slave), 1))

        partner, normal, gap = self._partners(
            points, *_triangles(msh, master), contact.search_distance
        )
        faced = partner >= 0
        if not faced.any():
            raise ValueError(f"{name}: no slave point faces the master")
        self.contact = contact
        total = np.bincount(nodes.ravel(), (phi * area[:, None]).ravel())
        points, phi, nodes = points[faced], phi[faced], nodes[faced]
        share = phi * area[faced, None]
        covered = np.bincount(nodes.ravel(), share.ravel(), minlength=len(total))
        self.nodes = np.flatnonzero(covered > MIN_COVERAGE * total)
        self.area = covered[self.nodes]
        row = np.full(len(total), -1)
        row[self.nodes] = np.arange(len(self.nodes))

        # mean gap around each node: rows of weights per quadrature point, then the points' gap
        count = len(points)
        used = row[nodes] >= 0
        rows, cols = row[nodes][used], np.repeat(np.arange(count), 3).reshape(-1, 3)[used]
        mean = sp.csr_matrix((share[used], (rows, cols)), (len(self.nodes), count))
        mean = sp.diags(1 / self.area) @ mean
        size = problem.V.dofmap.index_map.size_local * 3
        jump = self._trace(problem, points, cells[facet[faced]], normal[faced], size)
        foot = points - gap[faced, None] * normal[faced]
        jump = jump - self._trace(problem, foot, partner[faced], normal[faced], size)
        self.operator = (mean @ jump).tocsr()
        self.gap0 = mean @ gap[faced]
        self.x = mean @ points

    @staticmethod
    def _partners(
        points: np.ndarray,
        cells: np.ndarray,
        corners: np.ndarray,
        normals: np.ndarray,
        reach: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per point the cell behind its master facet (-1: none), the normal and the gap."""
        count = min(NEAR_FACETS, len(cells))
        _, near = cKDTree(corners.mean(axis=1)).query(points, k=count)
        best = np.full(len(points), np.inf)
        facet = np.full(len(points), -1)
        for candidate in near.reshape(len(points), -1).T:
            inside = _barycentric(points, corners[candidate]).min(axis=1) > -1e-6
            gap = ((points - corners[candidate, 0]) * normals[candidate]).sum(axis=1)
            better = inside & (np.abs(gap) <= reach) & (np.abs(gap) < np.abs(best))
            best[better], facet[better] = gap[better], candidate[better]
        return np.where(facet >= 0, cells[facet], -1), normals[facet], best

    @staticmethod
    def _trace(
        problem: "MechanicalProblem",
        points: np.ndarray,
        cells: np.ndarray,
        normal: np.ndarray,
        size: int,
    ) -> sp.csr_matrix:
        """Displacement along ``normal`` at ``points`` (each in its cell), as a matrix."""
        V = problem.V
        x = V.mesh.geometry.x[V.mesh.geometry.dofmap[cells]]
        edges = (x[:, 1:] - x[:, :1]).swapaxes(1, 2)
        local = np.linalg.solve(edges, (points - x[:, 0])[:, :, None])[:, :, 0]
        element = basix.ufl.element("Lagrange", "tetrahedron", problem.settings.degree)
        basis = np.asarray(element.tabulate(0, local))[0]
        dofs = V.dofmap.list[cells]
        values = basis[:, :, None] * normal[:, None, :]
        columns = 3 * dofs[:, :, None] + np.arange(3)
        rows = np.broadcast_to(np.arange(len(points))[:, None, None], values.shape)
        entries = (values.ravel(), (rows.ravel(), columns.ravel()))
        return sp.csr_matrix(entries, (len(points), size))


class FlexibilityContactSolver:
    """Frictionless contact of a quasi-static :class:`MechanicalProblem` on the contact surface.

    ``compliance`` (m/N), ``gap0`` (m) and ``area`` (m^2) are per contact node, all pairs in one
    array; ``x`` are the centres of the nodes' areas, where the forces act. Change ``gap0`` and
    call :meth:`solve` again for another shape of the surfaces: nothing is factorised twice."""

    def __init__(
        self, problem: "MechanicalProblem", contacts: list[Contact], max_iterations: int = 50
    ) -> None:
        msh = problem.V.mesh
        if msh.comm.size > 1:
            raise NotImplementedError("contact method 'flexibility' runs in serial only")
        if msh.topology.cell_name() != "tetrahedron" or msh.geometry.cmap.degree > 1:
            raise NotImplementedError("contact method 'flexibility' needs straight tetrahedra")
        self.problem = problem
        self.max_iterations = max_iterations
        self.pairs = [_Pair(problem, c) for c in contacts]
        self.gap0 = np.concatenate([p.gap0 for p in self.pairs])
        self.area = np.concatenate([p.area for p in self.pairs])
        self.x = np.concatenate([p.x for p in self.pairs])
        self.force = np.zeros(len(self.gap0))
        self.gap = self.gap0.copy()

        self._C = sp.vstack([p.operator for p in self.pairs]).tocsr()

        prescribed = fem.Function(problem.V)
        prescribed.x.array[:] = np.nan
        for bc in problem.bcs:
            bc.set(prescribed.x.array)
        fixed = ~np.isnan(prescribed.x.array)
        a = fem.form(problem.a)
        K = assemble_matrix(a, bcs=problem.bcs)
        K.assemble()
        self._motions = self._free_motions(K, fixed)
        _, _, pivots = scipy.linalg.qr(self._motions.T, mode="economic", pivoting=True)
        # held there, a free body is determinate; in equilibrium these supports carry nothing
        self._held = pivots[: self._motions.shape[1]].astype(PETSc.IntType)
        K.zeroRowsColumns(self._held, 1.0)

        b = assemble_vector(fem.form(problem.L))
        apply_lifting(b, [a], bcs=[problem.bcs])
        self._hold_sliding(np.where(fixed, 0.0, b.array_r))
        set_bc(b, problem.bcs)
        self._b = b.array_r.copy()
        b.destroy()
        self._b[self._held] = 0.0

        moving = ~fixed
        moving[self._held] = False
        self._Ct = (sp.diags(moving.astype(float)) @ self._C.T).tocsc()
        self._factor(K)
        self._free = self._solve(self._b[:, None])[:, 0]
        self.compliance = self._compliance()

    def _free_motions(self, K: PETSc.Mat, fixed: np.ndarray) -> np.ndarray:
        """The rigid motions of each body that its supports leave free (dofs x motions)."""
        x = self.problem.V.tabulate_dof_coordinates()
        indptr, indices, values = K.getValuesCSR()
        graph = sp.csr_matrix((np.ones(len(values), np.int8), indices, indptr))[::3, :]
        graph = sp.csr_matrix((graph.data, graph.indices // 3, graph.indptr), (len(x), len(x)))
        bodies, body = sp.csgraph.connected_components(graph, directed=False)
        free = []
        for i in range(bodies):
            own = np.flatnonzero(body == i)
            d = x[own] - x[own].mean(axis=0)
            d /= np.abs(d).max()
            modes = np.zeros((len(own), 3, 6))
            modes[:, range(3), range(3)] = 1.0
            for k in range(3):
                modes[:, :, 3 + k] = np.cross(np.eye(3)[k], d)
            held = fixed.reshape(-1, 3)[own]
            strength, basis = _directions(modes[held])
            for motion in basis[strength < FREE_MOTION * np.sqrt(len(own))]:
                full = np.zeros((len(x), 3))
                full[own] = modes @ motion
                full[fixed.reshape(-1, 3)] = 0.0
                free.append(full.ravel())
        return np.array(free).T if free else np.zeros((3 * len(x), 0))

    def _hold_sliding(self, load: np.ndarray) -> None:
        """Keep only the motions the contact can resist; the others (sliding) stay zero."""
        motions = self._motions
        if motions.shape[1]:
            strength, basis = _directions(self._C @ motions)
            resisted = strength > FREE_MOTION * max(strength[0], 1.0)
            sliding = motions @ basis[~resisted].T
            if np.abs(load @ sliding).max(initial=0.0) > 1e-6 * np.abs(load).sum():
                raise ValueError("contact: the load slides a body that only friction could hold")
            motions = motions @ basis[resisted].T
        self._motions = motions
        self._load = motions.T @ load

    def _factor(self, K: PETSc.Mat) -> None:
        K.setOption(PETSc.Mat.Option.SPD, True)  # type: ignore[arg-type]
        self._ksp = PETSc.KSP().create(K.comm)
        self._ksp.setOperators(K)
        self._ksp.setType("preonly")
        pc = self._ksp.getPC()
        pc.setType("cholesky")
        pc.setFactorSolverType("mumps")
        pc.setUp()
        self._K = K

    def _solve(self, rhs: np.ndarray) -> np.ndarray:
        """``K^-1 rhs`` for a block of right-hand sides."""
        comm = self._K.comm
        dense = np.asfortranarray(rhs)
        B = PETSc.Mat().createDense(rhs.shape, array=dense, comm=comm)  # type: ignore[arg-type]
        X = PETSc.Mat().createDense(rhs.shape, comm=comm)
        X.setUp()
        for matrix in (B, X):
            matrix.assemble()
        self._ksp.getPC().getFactorMatrix().matSolve(B, X)
        out = X.getDenseArray().copy()
        B.destroy()
        X.destroy()
        return np.asarray(out)

    def _compliance(self) -> np.ndarray:
        n = self._C.shape[0]
        S = np.empty((n, n))
        for start in range(0, n, BLOCK):
            columns = self._Ct[:, start : start + BLOCK].toarray()
            S[:, start : start + BLOCK] = self._C @ self._solve(columns)
        return np.asarray(0.5 * (S + S.T))

    @property
    def pressure(self) -> np.ndarray:
        """Contact pressure (Pa) per contact node."""
        return np.asarray(self.force / self.area)

    def solve(self) -> ContactResult:
        free_gap = self.gap0 + self._C @ self._free
        H = self._C @ self._motions
        self.force, self.gap, a, iterations, converged = solve_contact(
            self.compliance, free_gap, H, self._load, self.max_iterations
        )
        u = self._solve((self._b + self._Ct @ self.force)[:, None])[:, 0]
        self.problem.u.x.array[:] = u + self._motions @ a
        return ContactResult(
            iterations=iterations,
            converged=converged,
            candidates=len(self.gap0),
            active=int((self.force > 0).sum()),
            force=float(self.force.sum()),
            min_gap=float(self.gap.min()),
        )

    def pair_states(self) -> list[dict[str, Any]]:
        """Per contact pair: ``slave``, ``master``, the normal ``force`` (N), the ``active``
        (closed) slave nodes, their ``area`` (m^2) and ``min_gap`` (m)."""
        states, start = [], 0
        for pair in self.pairs:
            own = slice(start, start + len(pair.nodes))
            start = own.stop
            closed = self.force[own] > 0
            states.append(
                {
                    "slave": pair.contact.slave,
                    "master": pair.contact.master,
                    "force": float(self.force[own].sum()),
                    "active": int(closed.sum()),
                    "area": float(self.area[own][closed].sum()),
                    "min_gap": float(self.gap[own].min()),
                }
            )
        return states
