# SPDX-License-Identifier: GPL-3.0-or-later
"""Contact through dolfinx_contact: unbiased Nitsche, frictionless or with Coulomb friction.

The optional package ``dolfinx_contact`` (https://github.com/Wells-Group/asimov-contact, built
for the installed dolfinx) searches the surfaces and assembles the contact terms; this module
connects it to a :class:`MechanicalProblem`. Both patches of a pair are integrated (unbiased).
At a contact point with normal ``n`` the pressure is

    P = max(0, gamma_h * (-g) - sigma_n)        gamma_h = nitsche_gamma * degree^2 * E / h

with ``g`` the current gap and ``sigma_n`` the stress of the body; unlike a penalty method this
is consistent, so the penetration vanishes with the mesh size, not with ``gamma_h``.

Small sliding, as in :mod:`neofoam_fem.solid.contact.penalty`: the surfaces are searched once,
in the reference configuration, and the unknown is the total displacement.

In parallel each process also holds the cells of the opposite surface near its own contact
facets (:func:`with_contact_ghosts`, applied when the region reads its mesh).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import basix
import numpy as np
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, create_vector
from dolfinx.graph import adjacencylist
from mpi4py import MPI
from petsc4py import PETSc

from neofoam_fem.solid.configs import Contact
from neofoam_fem.solid.contact.penalty import REBUILD_FRACTION, ContactResult

if TYPE_CHECKING:
    from neofoam_fem.mesh.solid_mesh import SolidMesh
    from neofoam_fem.solid.mechanical import MechanicalProblem

__all__ = ["NitscheContactSolver", "with_contact_ghosts"]

#: Quadrature degree of the contact integrals (as in the dolfinx_contact demos).
QUADRATURE_DEGREE = 5
#: Newton stops at this residual, relative to the first one.
NEWTON_RTOL = 1e-8
#: Krylov tolerance of one Newton step (iterative solver): the next step corrects the rest.
KRYLOV_RTOL = 1e-4
#: Least cosine between the projection and the master normal (as dolfinx_contact's cropping).
MIN_ALIGNMENT = 0.7
#: Faces closer than this (m) count as touching: closed in the first Newton step.
TOUCHING = 1e-9
#: Gap (m) given to points without a partner: never closes.
NO_PARTNER = 1e3


def _cell_field(problem: "MechanicalProblem", value: Any) -> fem.Function:
    """A DG0 field of a number or a UFL expression."""
    W = fem.functionspace(problem.region.mesh.mesh, ("DG", 0))
    f = fem.Function(W)
    if isinstance(value, (int, float)):
        f.x.array[:] = value
    else:
        f.interpolate(fem.Expression(value, W.element.interpolation_points))
        f.x.scatter_forward()
    return f


def with_contact_ghosts(mesh: "SolidMesh", contacts: list[Contact]) -> "SolidMesh":
    """``mesh`` with the cells each process needs across the contact (serial: unchanged)."""
    msh = mesh.mesh
    if msh.comm.size == 1:
        return mesh
    from dolfinx_contact.parallel_mesh_ghosting import create_contact_mesh  # noqa: PLC0415

    from neofoam_fem.mesh.solid_mesh import SolidMesh  # noqa: PLC0415

    tdim = msh.topology.dim
    names = list(dict.fromkeys(p for c in contacts for p in (c.slave, c.master)))
    facets = np.unique(np.concatenate([mesh.facets(p) for p in names]))
    size = float(msh.h(tdim - 1, facets).max()) if len(facets) else 0.0
    # partners lie within the search distance; their facets reach one facet size further each
    radius = max(c.search_distance for c in contacts) + 2 * msh.comm.allreduce(size, op=MPI.MAX)
    cell_tags = mesh.cell_tags
    if cell_tags is None:
        cells = np.arange(msh.topology.index_map(tdim).size_local, dtype=np.int32)
        cell_tags = dmesh.meshtags(msh, tdim, cells, np.ones_like(cells))
    for dim in (0, tdim):
        msh.topology.create_connectivity(tdim - 1, dim)
        msh.topology.create_connectivity(tdim, dim)
    new, facet_tags, new_cell_tags = create_contact_mesh(
        msh, mesh.facet_tags, cell_tags, [mesh.tag(p) for p in names], radius
    )
    new.topology.create_connectivity(tdim - 1, tdim)
    kept = new_cell_tags if mesh.cell_tags is not None else None
    return SolidMesh(new, facet_tags, mesh.patches, kept, volumes=mesh.volumes)


def _facet_areas(msh: Any, entities: np.ndarray) -> np.ndarray:
    """Areas of (cell, local facet) pairs of a tetrahedral mesh."""
    vertices = msh.geometry.dofmap[entities[:, 0], :4]
    # local facet i of a tetrahedron lies opposite vertex i
    keep = np.array([[j for j in range(4) if j != i] for i in range(4)])[entities[:, 1]]
    x = msh.geometry.x[np.take_along_axis(vertices, keep, axis=1)]
    cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    return np.asarray(0.5 * np.linalg.norm(cross, axis=1))


class NitscheContactSolver:
    """Quasi-static contact of a :class:`MechanicalProblem` with dolfinx_contact."""

    def __init__(
        self, problem: "MechanicalProblem", contacts: list[Contact], max_iterations: int = 50
    ) -> None:
        try:
            from dolfinx_contact.cpp import ContactMode  # noqa: PLC0415
            from dolfinx_contact.general_contact.contact_problem import (  # noqa: PLC0415
                ContactProblem,
                FrictionLaw,
            )
        except ImportError as error:
            raise ImportError(
                "contact method 'nitsche' needs dolfinx_contact "
                "(https://github.com/Wells-Group/asimov-contact), built for this dolfinx"
            ) from error
        mesh = problem.region.mesh
        msh = mesh.mesh
        self._comm = msh.comm
        if msh.topology.cell_name() != "tetrahedron":
            raise NotImplementedError("contact method 'nitsche' needs a tetrahedral mesh")
        if len({(c.nitsche_gamma, c.friction) for c in contacts}) > 1:
            raise ValueError("all nitsche contact pairs must share nitsche_gamma and friction")
        gamma, friction = contacts[0].nitsche_gamma, contacts[0].friction
        self.problem = problem
        self.contacts = contacts
        self.max_iterations = max_iterations
        V = problem.V
        msh.topology.create_connectivity(2, 3)
        msh.topology.create_connectivity(3, 3)

        # each patch is one surface; each pair is integrated from both sides (slave side first)
        names = list(dict.fromkeys(p for c in contacts for p in (c.slave, c.master)))
        tags = np.array([mesh.tag(p) for p in names], dtype=np.int32)
        pairs = []
        for c in contacts:
            i, j = names.index(c.slave), names.index(c.master)
            pairs += [(i, j), (j, i)]
        self._contact = ContactProblem(
            [mesh.facet_tags],
            adjacencylist(tags, np.array([0, len(tags)], dtype=np.int32)),
            pairs,
            msh,
            QUADRATURE_DEGREE,
            [ContactMode.ClosestPoint] * len(pairs),
        )
        # total displacement: the base state ``u`` of dolfinx_contact stays zero
        self._gamma = problem.E_max * gamma * problem.settings.degree**2
        coefficients = {
            "u": fem.Function(V),
            "du": problem.u,
            "mu": _cell_field(problem, problem._mu),
            "lambda": _cell_field(problem, problem._lam),
        }
        if friction > 0:
            coefficients["fric"] = _cell_field(problem, friction)
        law = FrictionLaw.Coulomb if friction > 0 else FrictionLaw.Frictionless
        self._contact.generate_contact_data(law, V, coefficients, self._gamma, 1.0)
        self._open_points_without_partner()

        trial = problem.a.arguments()[1]
        self._a = fem.form(problem.a)
        residual = ufl.replace(problem.a, {trial: problem.u})  # type: ignore[no-untyped-call]
        self._F = fem.form(residual - problem.L)
        prescribed = fem.Function(V)
        prescribed.x.array[:] = np.nan
        for bc in problem.bcs:
            bc.set(prescribed.x.array)
        self._fixed = np.flatnonzero(~np.isnan(prescribed.x.array)).astype(np.int32)
        self._fixed_values = prescribed.x.array[self._fixed]
        dofs, bs = V.dofmap.index_map, V.dofmap.index_map_bs
        self._owned = dofs.size_local * bs
        owned = self._fixed[self._fixed < self._owned]
        self._fixed_owned = owned
        self._fixed_rows = (dofs.local_to_global(owned // bs) * bs + owned % bs).astype(
            PETSc.IntType
        )

        from neofoam_fem.linear_solvers.petsc.fem import AMG, LU, rigid_body_modes  # noqa: PLC0415

        self._iterative = problem.settings.linear_solver == "iterative"
        self._A = self._contact.create_matrix(self._a)
        if self._iterative:
            self._A.setNearNullSpace(rigid_body_modes(V))
        self._linear_solvers = []
        # a Newton step with few closed points can be indefinite, where CG breaks down: GMRES next
        # (the friction terms are not symmetric: GMRES only)
        krylov = ["gmres"] if friction > 0 else ["cg", "gmres"]
        for method in krylov if self._iterative else ["direct"]:
            ksp = PETSc.KSP().create(msh.comm)
            prefix = f"nfm_nitsche_{id(self)}_{method}_"
            ksp.setOptionsPrefix(prefix)
            options = PETSc.Options()
            settings = dict(AMG if self._iterative else LU)
            if self._iterative:
                settings |= {"ksp_type": method, "ksp_rtol": KRYLOV_RTOL}
                settings |= {"ksp_gmres_restart": 200, "ksp_error_if_not_converged": False}
            for key, value in settings.items():
                options.setValue(prefix + key, value)
            ksp.setFromOptions()
            ksp.setOperators(self._A)
            self._linear_solvers.append(ksp)

    # contact points ---------------------------------------------------------------------------

    def _fields(self, i: int) -> dict[str, np.ndarray]:
        """Views into the packed data of side ``i``: (facet, point, component) arrays."""
        contact = self._contact
        facets = contact.local_facets(contact.contact_pair(i)[0])
        points = contact._num_q_points[i]
        basis = len(self.problem.V.dofmap.cell_dofs(0)) * contact.max_links()
        start, views = 4, {}
        for name, shape in (
            ("gap", (3,)),
            ("normal", (3,)),
            ("test", (3 * basis,)),
            ("u", (3,)),
            ("grad", (3, 3)),
            ("u_opposite", (3,)),
        ):
            size = points * int(np.prod(shape))
            views[name] = contact.coeffs[i][:facets, start : start + size].reshape(
                facets, points, *shape
            )
            start += size
        return views

    def _open_points_without_partner(self) -> None:
        """Keep points beside the other surface or beyond ``search_distance`` open for good."""
        for i in range(2 * len(self.contacts)):
            contact = self.contacts[i // 2]
            f = self._fields(i)
            distance = np.linalg.norm(f["gap"], axis=2)
            along = np.abs((f["gap"] * f["normal"]).sum(axis=2))
            lost = distance > contact.search_distance
            lost |= (distance > 1e-7) & (along < MIN_ALIGNMENT * distance)
            f["gap"][lost] = -NO_PARTNER * f["normal"][lost]
            if self._comm.allreduce(bool(lost.all()), op=MPI.LAND):
                raise ValueError(
                    f"contact {contact.slave} -> {contact.master}: the patches do not face"
                )

    def _points(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pressure (Pa), gap (m) and area (m^2) at the contact points of side ``i``."""
        contact = self._contact
        f = self._fields(i)
        facets = len(f["gap"])
        n = f["normal"]  # out of the opposite surface
        gap = -((f["gap"] + f["u_opposite"] - f["u"]) * n).sum(axis=2)
        mu, lam, _, h = contact.coeffs[i][:facets, :4].T
        eps = 0.5 * (f["grad"] + f["grad"].swapaxes(2, 3))
        sigma_n = lam[:, None] * np.trace(eps, axis1=2, axis2=3)
        sigma_n = sigma_n + 2 * mu[:, None] * np.einsum("fqi,fqij,fqj->fq", n, eps, n)
        pressure = np.maximum(-self._gamma / h[:, None] * gap - sigma_n, 0.0)
        _, weights = basix.make_quadrature(basix.CellType.triangle, QUADRATURE_DEGREE)
        entities = np.asarray(contact.entities[i]).reshape(-1, 2)[:facets]
        areas = (
            _facet_areas(self.problem.V.mesh, entities)[:, None] * 2 * np.asarray(weights)[None, :]
        )
        return pressure, gap, areas

    def _closed(self) -> np.ndarray:
        """The open/closed state of this process's contact points on the slave sides."""
        return np.concatenate([self._points(i)[0].ravel() > 0 for i in self._slave_sides()])

    def _sum(self, value: Any) -> Any:
        return self._comm.allreduce(value, op=MPI.SUM)

    def _slave_sides(self) -> range:
        return range(0, 2 * len(self.contacts), 2)

    def pair_states(self) -> list[dict[str, Any]]:
        """Per contact pair at the current displacement: ``slave``, ``master``, the normal
        ``force`` (N), and on the slave patch the ``active`` (closed) points, their ``area``
        (m^2) and ``min_gap`` (m, negative: penetration).

        The unbiased method transmits half of the pressure of each side, so the force is the
        mean of both sides."""
        self._contact.update_contact_data(self.problem.u)
        states = []
        for i in self._slave_sides():
            pressure, gap, areas = self._points(i)
            opposite, _, opposite_areas = self._points(i + 1)
            closed = pressure > 0
            states.append(
                {
                    "slave": self.contacts[i // 2].slave,
                    "master": self.contacts[i // 2].master,
                    "force": 0.5
                    * self._sum(
                        float((pressure * areas).sum() + (opposite * opposite_areas).sum())
                    ),
                    "active": self._sum(int(closed.sum())),
                    "area": self._sum(float(areas[closed].sum())),
                    "min_gap": self._comm.allreduce(
                        float(gap.min()) if gap.size else np.inf, op=MPI.MIN
                    ),
                }
            )
        return states

    # Newton -----------------------------------------------------------------------------------

    def _residual(self, b: PETSc.Vec) -> float:
        """``b = F(u)`` with the contact terms; its norm over the free dofs."""
        V, u = self.problem.V, self.problem.u
        u.x.scatter_forward()
        self._contact.update_contact_data(u)
        with b.localForm() as local:
            local.set(0.0)
            # with the ghosts: a facet adds to the dofs of the opposite surface
            self._contact.assemble_vector(local.array_w, V)
        assemble_vector(b, self._F)  # type: ignore[arg-type]
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
        free = b.array_r.copy()
        free[self._fixed_owned] = 0.0
        return float(np.sqrt(self._sum(float(free @ free))))

    def _jacobian(self, start_closed: bool) -> None:
        """Assemble the matrix; ``start_closed``: with every touching point closed (at a zero
        gap, round-off would decide)."""
        shifts = []
        if start_closed:
            for i in range(2 * len(self.contacts)):
                f = self._fields(i)
                touching = np.linalg.norm(f["gap"], axis=2) < TOUCHING
                shift = TOUCHING * touching[:, :, None] * f["normal"]
                shifts.append((f["gap"], f["gap"].copy()))
                f["gap"] += shift
        self._A.zeroEntries()
        self._contact.assemble_matrix(self._A, self.problem.V)
        for gap, original in shifts:
            gap[:] = original
        assemble_matrix(self._A, self._a)
        self._A.assemble()
        # the constrained dofs already have their values: no correction there
        self._A.zeroRowsColumns(self._fixed_rows, 1.0)

    def _linear_solve(self, b: PETSc.Vec, dx: PETSc.Vec, rebuild: bool) -> tuple[int, int]:
        """Solve one Newton step; the Krylov iterations and preconditioner setups it took."""
        iterations = setups = 0
        for ksp in self._linear_solvers:
            ksp.getPC().setReusePreconditioner(not rebuild)
            setups += int(rebuild)
            ksp.solve(b, dx)
            iterations += ksp.getIterationNumber()
            if int(cast(int, ksp.getConvergedReason())) > 0:
                return iterations, setups
            rebuild = True
        raise RuntimeError(f"contact: the linear solver failed ({ksp.getConvergedReason()})")

    def solve(self) -> ContactResult:
        u = self.problem.u
        A = self._A
        b, dx = create_vector(self.problem.V), A.createVecRight()
        at_rest = not self._sum(int(np.any(u.x.array)))
        u.x.array[self._fixed] = self._fixed_values
        first = norm = self._residual(b)
        closed = self._closed()
        linear_iterations: list[int] = []
        points = self._sum(closed.size)
        setups, changed = 0, points
        converged = first == 0.0
        while not converged and len(linear_iterations) < self.max_iterations:
            self._jacobian(start_closed=at_rest and not linear_iterations)
            b.array[self._fixed_owned] = 0.0
            rebuild = not self._iterative or setups == 0 or changed > REBUILD_FRACTION * points
            iterations, rebuilt = self._linear_solve(b, dx, rebuild)
            setups += rebuilt
            linear_iterations.append(iterations)
            start, step = u.x.array[: self._owned].copy(), 1.0
            while True:  # backtrack while the residual grows (points that open or close)
                u.x.array[: self._owned] = start - step * dx.array_r
                new = self._residual(b)
                if new < norm or step <= 1 / 64 or len(linear_iterations) == 1:
                    break
                step *= 0.5
            norm = new
            now = self._closed()
            changed, closed = self._sum(int((now != closed).sum())), now
            converged = norm <= NEWTON_RTOL * first
        b.destroy()
        dx.destroy()
        states = self.pair_states()
        return ContactResult(
            iterations=len(linear_iterations),
            converged=converged,
            candidates=points,
            active=sum(s["active"] for s in states),
            force=sum(s["force"] for s in states),
            min_gap=min(s["min_gap"] for s in states),
            linear_iterations=linear_iterations,
            preconditioner_setups=setups,
        )
