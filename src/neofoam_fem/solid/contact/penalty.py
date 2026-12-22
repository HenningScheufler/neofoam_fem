# SPDX-License-Identifier: GPL-3.0-or-later
"""Frictionless contact between patches of one mesh: penalty method with an active set.

Node-to-surface, small sliding: every node of the ``slave`` patch with a positive lumped area is
projected once, in the reference configuration, onto the nearest facet of the ``master`` patch
(a P1 triangle). The gap along the master's outward normal ``n`` is

    g = g0 + (u_s - sum_k w_k u_k) . n        (w_k: barycentric weights of the projection)

and contact means ``g >= 0``. A closed pair adds ``k A (g0 + c . u) c`` to the equations (``c``
the 12 entries of the gap's gradient, ``A`` the slave node's area, ``k = penalty * E / h``);
pairs open and close until the active set stops changing. The bodies may be two bodies of one
mesh (disjoint volumes) or two surfaces of one body.

Serial only. Slave nodes beside the master surface (projection outside every facet) or farther
than ``search_distance`` from it are never in contact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import apply_lifting, assemble_matrix, assemble_vector, set_bc
from petsc4py import PETSc
from scipy.spatial import cKDTree

from neofoam_fem.solid.configs import Contact

if TYPE_CHECKING:
    from neofoam_fem.solid.mechanical import MechanicalProblem

__all__ = ["ContactPairs", "ContactResult", "ContactSolver"]


#: Rebuild the preconditioner when more than this share of the slave nodes opened or closed.
REBUILD_FRACTION = 0.05


@dataclass
class ContactResult:
    """The state after a contact solve."""

    iterations: int
    converged: bool
    candidates: int
    active: int
    force: float  # N, sum of the contact forces (normal)
    min_gap: float  # m, most negative gap (penetration of the penalty method)
    linear_iterations: list[int] = field(default_factory=list)  # Krylov iterations per pass
    preconditioner_setups: int = 0  # passes that rebuilt the preconditioner


@dataclass
class ContactPairs:
    """Slave nodes and their projections on the master surface (one ``Contact``)."""

    slave: np.ndarray  # (n,) block dofs of the slave nodes
    master: np.ndarray  # (n, 3) block dofs of the master triangle's vertices
    weights: np.ndarray  # (n, 3) barycentric weights
    normal: np.ndarray  # (n, 3) master outward normal
    gap0: np.ndarray  # (n,) initial gap
    stiffness: np.ndarray  # (n,) k * A in N/m
    area: np.ndarray  # (n,) lumped slave area in m^2

    def gaps(self, u: np.ndarray) -> np.ndarray:
        """Gaps for the displacement ``u`` (nodes x 3)."""
        rel = u[self.slave] - np.einsum("nk,nkd->nd", self.weights, u[self.master])
        return np.asarray(self.gap0 + np.einsum("nd,nd->n", rel, self.normal))


def _master_triangles(
    V: fem.FunctionSpace, facets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex block dofs, vertex coordinates and outward unit normals of the master facets."""
    msh = V.mesh
    tdim = msh.topology.dim
    fdim = tdim - 1
    nodes = dmesh.entities_to_geometry(msh, fdim, facets, False)[:, :3]
    points = msh.geometry.x[nodes]  # (f, 3, 3)
    # the V dofs at these points: V's vertex dofs sit on the geometry nodes
    patch = fem.locate_dofs_topological(V, fdim, facets)
    coords = V.tabulate_dof_coordinates()[patch]
    dist, idx = cKDTree(coords).query(points.reshape(-1, 3))
    scale = np.ptp(coords, axis=0).max()
    if dist.max() > 1e-9 * scale:
        raise ValueError("master facet vertices without a displacement dof (geometry above P1?)")
    dofs = patch[idx].reshape(-1, 3)
    normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    msh.topology.create_connectivity(fdim, tdim)
    f2c = msh.topology.connectivity(fdim, tdim)
    cells = np.array([f2c.links(f)[0] for f in facets], dtype=np.int32)
    inside = dmesh.compute_midpoints(msh, tdim, cells)
    flip = np.einsum("fd,fd->f", normal, points.mean(axis=1) - inside) < 0
    normal[flip] *= -1
    return dofs, points, normal


def _project(x: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, float]:
    """Barycentric weights of the projection of ``x`` on the plane of ``tri`` and their minimum."""
    a, b, c = tri
    v0, v1, v2 = b - a, c - a, x - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    w = np.array([1 - w1 - w2, w1, w2])
    return w, float(w.min())


def build_pairs(problem: "MechanicalProblem", contact: Contact) -> ContactPairs:
    """Project the slave nodes of one ``Contact`` on its master surface."""
    region = problem.region
    V = problem.V
    msh = V.mesh
    fdim = msh.topology.dim - 1
    slave_facets = region.mesh.facets(contact.slave)
    master_facets = region.mesh.facets(contact.master)
    if len(slave_facets) == 0 or len(master_facets) == 0:
        raise ValueError(f"contact {contact.slave} -> {contact.master}: an empty patch")

    # lumped slave areas with the scalar space of V's degree: P2 vertices get 0, mid-edges A/3
    Q = fem.functionspace(msh, ("Lagrange", problem.settings.degree))
    test = ufl.TestFunction(Q)  # type: ignore[no-untyped-call]
    area = assemble_vector(fem.form(test * region.ds(region.mesh.tag(contact.slave))))
    area.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
    area_array = area.array.copy()
    area.destroy()
    slave = fem.locate_dofs_topological(V, fdim, slave_facets)
    slave = slave[area_array[slave] > 0]
    x_slave = V.tabulate_dof_coordinates()[slave]

    dofs, points, normal = _master_triangles(V, master_facets)
    centres = points.mean(axis=1)
    sizes = np.sqrt(
        2
        * 0.5
        * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    )
    tree = cKDTree(centres)
    k_near = min(12, len(centres))
    keep, master, weights, normals, gap0, h = [], [], [], [], [], []
    tol = 1e-6
    for i, x in enumerate(x_slave):
        _, near = tree.query(x, k=k_near)
        best = None
        for f in np.atleast_1d(near):
            w, w_min = _project(x, points[f])
            if w_min < -tol:
                continue
            g = float((x - w @ points[f]) @ normal[f])
            if abs(g) > contact.search_distance:
                continue
            if best is None or abs(g) < abs(best[2]):
                best = (f, w, g)
        if best is None:
            continue
        f, w, g = best
        keep.append(i)
        master.append(dofs[f])
        weights.append(w)
        normals.append(normal[f])
        gap0.append(g)
        h.append(sizes[f])
    keep_arr = np.array(keep, dtype=np.int64)
    stiffness = contact.penalty * problem.E_max / np.array(h) * area_array[slave[keep_arr]]
    return ContactPairs(
        slave=slave[keep_arr],
        master=np.array(master, dtype=np.int32).reshape(-1, 3),
        weights=np.array(weights).reshape(-1, 3),
        normal=np.array(normals).reshape(-1, 3),
        gap0=np.array(gap0),
        stiffness=stiffness,
        area=area_array[slave[keep_arr]],
    )


class ContactSolver:
    """Active-set penalty contact for a quasi-static :class:`MechanicalProblem`."""

    def __init__(
        self, problem: "MechanicalProblem", contacts: list[Contact], max_iterations: int = 50
    ) -> None:
        if problem.V.mesh.comm.size > 1:
            raise NotImplementedError("contact runs in serial only")
        self.problem = problem
        self.max_iterations = max_iterations
        self.contacts = contacts
        self.pairs = [build_pairs(problem, c) for c in contacts]
        for contact, pairs in zip(contacts, self.pairs, strict=True):
            if len(pairs.slave) == 0:
                raise ValueError(
                    f"contact {contact.slave} -> {contact.master}: no slave node faces the master"
                )
        V = problem.V
        self._a = fem.form(problem.a)
        self._L = fem.form(problem.L)
        self._bcs = problem.bcs
        # constrained entries (block dof * 3 + component) and their prescribed values
        marker = fem.Function(V)
        marker.x.array[:] = np.nan
        for bc in self._bcs:
            bc.set(marker.x.array)
        self._fixed = ~np.isnan(marker.x.array)
        self._fixed_values = np.nan_to_num(marker.x.array)
        self._A = assemble_matrix(self._a, bcs=self._bcs)
        self._A.assemble()
        self._b = assemble_vector(self._L)
        apply_lifting(self._b, [self._a], bcs=[self._bcs])
        self._b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
        set_bc(self._b, self._bcs)
        from neofoam_fem.linear_solvers.petsc.fem import AMG, LU, rigid_body_modes  # noqa: PLC0415

        self._ksp = PETSc.KSP().create(PETSc.COMM_SELF)
        prefix = f"nfm_contact_{id(self)}_"
        self._ksp.setOptionsPrefix(prefix)
        options = PETSc.Options()
        self._iterative = problem.settings.linear_solver == "iterative"
        for key, value in (AMG if self._iterative else LU).items():
            options.setValue(prefix + key, value)
        self._ksp.setFromOptions()
        self._null = rigid_body_modes(V) if self._iterative else None
        if self._iterative:
            # each pass starts from the previous pass's displacement (the default convergence
            # test is relative to ||b||, so a good start saves iterations, not accuracy)
            self._ksp.setInitialGuessNonzero(True)

    def _penalty(self, active: list[np.ndarray]) -> tuple[PETSc.Mat | None, np.ndarray]:
        """Penalty matrix and right-hand side of the active pairs."""
        n = self._A.getSize()[0]
        rows, cols, vals = [], [], []
        rhs = np.zeros(n)
        for pairs, on in zip(self.pairs, active, strict=True):
            idx = np.flatnonzero(on)
            if len(idx) == 0:
                continue
            nodes = np.concatenate([pairs.slave[idx, None], pairs.master[idx]], axis=1)  # (m, 4)
            coeff = np.concatenate([np.ones((len(idx), 1)), -pairs.weights[idx]], axis=1)  # (m, 4)
            dof = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(idx), 12)
            c = (coeff[:, :, None] * pairs.normal[idx, None, :]).reshape(len(idx), 12)
            k = pairs.stiffness[idx]
            block = k[:, None, None] * c[:, :, None] * c[:, None, :]
            r = np.broadcast_to(dof[:, :, None], block.shape)
            q = np.broadcast_to(dof[:, None, :], block.shape)
            rows.append(r.ravel())
            cols.append(q.ravel())
            vals.append(block.ravel())
            np.add.at(rhs, dof.ravel(), (-k[:, None] * pairs.gap0[idx, None] * c).ravel())
        if not rows:
            return None, rhs
        r, q, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        # constrained columns move to the right-hand side; constrained rows keep the identity
        free_row = ~self._fixed[r]
        moved = free_row & self._fixed[q]
        np.add.at(rhs, r[moved], -v[moved] * self._fixed_values[q[moved]])
        use = free_row & ~self._fixed[q]
        rhs[self._fixed] = 0.0
        P = PETSc.Mat().createAIJ((n, n), comm=PETSc.COMM_SELF)
        counts = np.bincount(r[use], minlength=n).astype(np.int32)
        P.setPreallocationNNZ(np.minimum(counts, n))
        P.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)  # type: ignore[arg-type]
        for i, j, val in zip(r[use], q[use], v[use], strict=True):
            P.setValue(int(i), int(j), float(val), addv=PETSc.InsertMode.ADD_VALUES)  # type: ignore[arg-type]
        P.assemble()
        return P, rhs

    def pair_states(self) -> list[dict[str, Any]]:
        """Per contact pair at the current displacement: ``slave``, ``master``, the normal
        ``force`` (N), the ``active`` (closed) slave nodes, their ``area`` (m^2) and ``min_gap``
        (m, negative: penetration)."""
        values = self.problem.u.x.array.reshape(-1, 3)
        states = []
        for contact, pairs in zip(self.contacts, self.pairs, strict=True):
            gaps = pairs.gaps(values)
            closed = gaps < 0.0
            states.append(
                {
                    "slave": contact.slave,
                    "master": contact.master,
                    "force": float((pairs.stiffness * np.maximum(-gaps, 0.0)).sum()),
                    "active": int(closed.sum()),
                    "area": float(pairs.area[closed].sum()),
                    "min_gap": float(gaps.min()),
                }
            )
        return states

    def solve(self) -> ContactResult:
        problem = self.problem
        u = problem.u
        active = [np.ones(len(p.slave), dtype=bool) for p in self.pairs]  # start closed
        converged = False
        x = self._b.duplicate()
        x.set(0.0)
        changed = len(active)  # force a preconditioner setup on the first pass
        candidates = sum(len(p.slave) for p in self.pairs)
        linear_iterations: list[int] = []
        setups = 0
        for iteration in range(1, self.max_iterations + 1):
            P, rhs = self._penalty(active)
            A = self._A.copy()
            if P is not None:
                A.axpy(1.0, P, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
                P.destroy()
            b = self._b.copy()
            b_values = cast(np.ndarray, np.asarray(b.array))
            b_values[:] += rhs
            if self._null is not None:
                A.setNearNullSpace(self._null)
            self._ksp.setOperators(A)
            # the stiffness changes only on the slave nodes that opened or closed: keep the
            # preconditioner unless many did (it stays SPD, so CG still converges)
            # (LU is the solve itself: always refactor)
            rebuild = (
                not self._iterative or iteration == 1 or changed > REBUILD_FRACTION * candidates
            )
            self._ksp.getPC().setReusePreconditioner(not rebuild)
            setups += int(rebuild)
            self._ksp.solve(b, x)
            linear_iterations.append(self._ksp.getIterationNumber())
            u.x.array[:] = x.array
            u.x.scatter_forward()
            A.destroy()
            b.destroy()
            values = u.x.array.reshape(-1, 3)
            new = [p.gaps(values) < 0.0 for p in self.pairs]
            changed = sum(int((a != n).sum()) for a, n in zip(active, new, strict=True))
            if changed == 0:
                converged = True
                break
            active = new
        x.destroy()
        values = u.x.array.reshape(-1, 3)
        gaps = [p.gaps(values) for p in self.pairs]
        force = sum(
            float((p.stiffness * np.maximum(-g, 0.0)).sum())
            for p, g in zip(self.pairs, gaps, strict=True)
        )
        return ContactResult(
            iterations=iteration,
            converged=converged,
            candidates=sum(len(p.slave) for p in self.pairs),
            active=int(sum(int(a.sum()) for a in active)),
            force=force,
            min_gap=float(min(g.min() for g in gaps)),
            linear_iterations=linear_iterations,
            preconditioner_setups=setups,
        )
