"""Linear thermoelasticity on the mesh of a :class:`~neofoam_fem.solid.region.SolidRegion`.

``u`` is vector Lagrange of ``degree``; small strain::

    -div(sigma) = rho g (+ inertia, generalized-alpha, if dynamic)
    sigma = lambda tr(eps) I + 2 mu eps - beta (T - T_ref) I
    beta = (3 lambda + 2 mu) alpha   (3D, plane strain);  E alpha / (1 - nu)   (plane stress,
    with lambda* = 2 lambda mu / (lambda + 2 mu))
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import ufl
from dolfinx import fem

from neofoam_fem.fields.bc import (
    CoupledForce,
    Displacement,
    Fixed,
    FixedComponents,
    Pressure,
    Traction,
)
from neofoam_fem.linear_solvers.fem import StepProblem, linear_problem
from neofoam_fem.linear_solvers.petsc.fem import AMG, AMG_DENSITY, LU, rigid_body_modes
from neofoam_fem.mesh.geometry import dof_normals, patch_surface
from neofoam_fem.mesh.mapping import SurfaceMesh
from neofoam_fem.solid.configs import Material, MechanicalSettings
from neofoam_fem.solid.density import CellDensity

if TYPE_CHECKING:
    from neofoam_fem.solid.region import SolidRegion

__all__ = ["MechanicalInterface", "MechanicalProblem"]


def _lame(mat: Material, plane_stress: bool) -> tuple[float, float, float]:
    """Lame's constants and the thermal stress modulus ``beta`` of one material."""
    E, nu, alpha = mat.E, mat.nu, mat.alpha
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    if plane_stress:
        lam = 2 * lam * mu / (lam + 2 * mu)
        return lam, mu, E * alpha / (1 - nu)
    return lam, mu, (3 * lam + 2 * mu) * alpha


def _lame_fields(region: "SolidRegion", plane_stress: bool) -> tuple[Any, Any, Any]:
    """``_lame`` per cell (DG0) from the case's ``materials`` of named bodies."""
    mesh, case = region.mesh, region.case
    if mesh.cell_tags is None:
        raise ValueError("materials per body need a mesh with volume physical groups")
    if unknown := set(case.materials) - set(mesh.volumes):
        raise ValueError(f"unknown bodies {sorted(unknown)}; the mesh has {sorted(mesh.volumes)}")
    W = fem.functionspace(mesh.mesh, ("DG", 0))
    fields = [fem.Function(W, name=n) for n in ("lambda", "mu", "beta")]
    for f, value in zip(fields, _lame(case.material, plane_stress), strict=True):
        f.x.array[:] = value
    for name, mat in case.materials.items():
        cells = mesh.cell_tags.find(mesh.volumes[name])
        for f, value in zip(fields, _lame(mat, plane_stress), strict=True):
            f.x.array[cells] = value
    for f in fields:
        f.x.scatter_forward()
    return fields[0], fields[1], fields[2]


class MechanicalProblem:
    """Linear thermoelasticity on the region's mesh (see the module docstring)."""

    settings: MechanicalSettings
    region: SolidRegion
    V: fem.FunctionSpace
    u: fem.Function
    a: Any
    L: Any
    bcs: list[Any]
    E_max: float
    _lam: Any
    _mu: Any

    def __init__(self, region: "SolidRegion") -> None:
        settings = region.case.mechanical
        assert settings is not None
        self.settings = settings
        self.region = region
        msh = region.mesh.mesh
        gdim = msh.geometry.dim
        self.gdim = gdim
        mat = region.case.material
        plane_stress = gdim == 2 and settings.plane == "stress"
        lam, mu, beta = _lame(mat, plane_stress)
        if region.case.materials:  # per body: piecewise constant fields over the cell tags
            lam, mu, beta = _lame_fields(region, plane_stress)
        rho: Any = fem.Constant(msh, mat.rho)
        self.density: Optional[CellDensity] = None
        if settings.density is not None:
            path = region.case_path(settings.density.file)
            self.density = CellDensity(region.mesh, settings.density, path)
            lam, mu, beta = (self.density.stiffness * value for value in (lam, mu, beta))
            rho = rho * self.density.filtered
        self._lam, self._mu, self._beta, self._plane_stress = lam, mu, beta, plane_stress
        self.E_max = max([mat.E, *(m.E for m in region.case.materials.values())])

        self.V = fem.functionspace(msh, (settings.family, settings.degree, (gdim,)))
        self.u = fem.Function(self.V, name="u")
        initial = np.asarray(settings.initial_displacement[:gdim], dtype=self.u.x.array.dtype)
        if len(initial) != gdim:
            raise ValueError(f"initial displacement needs at least {gdim} components")
        self.u.x.array.reshape(-1, gdim)[:] = initial
        self.coupled_traction = fem.Function(self.V, name="traction_partner")
        thermal = region.thermal
        self.partner_temperature = None
        if not settings.thermal_strain:
            self.dT: Any = fem.Constant(msh, 0.0)
        elif thermal is not None:
            self.dT = thermal.T - fem.Constant(msh, settings.T_ref)
        else:
            # Keep the coefficient bound to the assembled form while the coupling updates it.
            space = fem.functionspace(msh, ("DG", 0))
            self.partner_temperature = fem.Function(space, name="temperature_partner")
            self.partner_temperature.x.array[:] = settings.T_ref
            self.dT = self.partner_temperature - fem.Constant(msh, settings.T_ref)

        ds, dx = region.ds, region.dx
        n = ufl.FacetNormal(msh)  # type: ignore[no-untyped-call]
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)  # type: ignore[no-untyped-call]
        gravity = np.zeros(gdim)
        gravity[: min(gdim, len(settings.gravity))] = settings.gravity[:gdim]
        g = fem.Constant(msh, gravity)

        loads = rho * ufl.dot(g, v) * dx + beta * self.dT * ufl.div(v) * dx  # type: ignore[no-untyped-call]
        bcs = []
        for name, bc in settings.patches.items():
            tag = region.mesh.tag(name)
            facets = region.mesh.facets(name)
            fdim = msh.topology.dim - 1
            if isinstance(bc, Fixed):
                dofs = fem.locate_dofs_topological(self.V, fdim, facets)
                bcs.append(fem.dirichletbc(np.zeros(gdim), dofs, self.V))
            elif isinstance(bc, Displacement):
                dofs = fem.locate_dofs_topological(self.V, fdim, facets)
                bcs.append(fem.dirichletbc(np.array(bc.value[:gdim], dtype=float), dofs, self.V))
            elif isinstance(bc, FixedComponents):
                for index, comp in enumerate(bc.components):
                    i = "xyz".index(comp)
                    if i >= gdim:
                        raise ValueError(f"patch {name!r}: component {comp} on a {gdim}D mesh")
                    dofs = fem.locate_dofs_topological(self.V.sub(i), fdim, facets)
                    value = bc.values[index] if bc.values else 0.0
                    bcs.append(fem.dirichletbc(np.asarray(value), dofs, self.V.sub(i)))
            elif isinstance(bc, Traction):
                t = fem.Constant(msh, np.array(bc.value[:gdim], dtype=float))
                loads += ufl.dot(t, v) * ds(tag)  # type: ignore[no-untyped-call]
            elif isinstance(bc, Pressure):
                loads += -fem.Constant(msh, bc.p) * ufl.dot(n, v) * ds(tag)  # type: ignore[no-untyped-call]
            elif isinstance(bc, CoupledForce):
                # initial pressure as a traction at the patch dofs, replaced on receive
                dofs = fem.locate_dofs_topological(self.V, fdim, facets)
                normals = dof_normals(region.mesh, name, self.V, dofs)
                values = self.coupled_traction.x.array.reshape(-1, gdim)
                values[dofs] = -bc.p * normals
                loads += ufl.dot(self.coupled_traction, v) * ds(tag)  # type: ignore[no-untyped-call]

        if settings.dynamic:
            a, L = self._dynamic_forms(u, v, rho, loads)
        else:
            a = ufl.inner(self.sigma(u), self.eps(v)) * dx  # type: ignore[no-untyped-call]
            L = loads
        iterative = settings.linear_solver == "iterative"
        self.a, self.L, self.bcs = a, L, bcs
        self._interfaces: dict[str, MechanicalInterface] = {}
        self._von_mises: Optional[fem.Function] = None
        self._contact: Optional[Any] = None
        self._problem: Optional[StepProblem] = None
        if settings.contact:  # the contact solver assembles and solves on its own
            if settings.contact[0].method == "nitsche":
                from neofoam_fem.solid.contact.nitsche import NitscheContactSolver  # noqa: PLC0415

                self._contact = NitscheContactSolver(
                    self, settings.contact, settings.contact_iterations
                )
            elif settings.contact[0].method == "flexibility":
                from neofoam_fem.solid.contact.flexibility import (  # noqa: PLC0415
                    FlexibilityContactSolver,
                )

                self._contact = FlexibilityContactSolver(
                    self, settings.contact, settings.contact_iterations
                )
            else:
                from neofoam_fem.solid.contact.penalty import ContactSolver  # noqa: PLC0415

                self._contact = ContactSolver(self, settings.contact, settings.contact_iterations)
            return
        options = (AMG if iterative else LU) | settings.petsc_options
        if iterative and settings.density is not None:
            options = (
                options
                | (
                    AMG_DENSITY
                    if not settings.petsc_options
                    else {key: value for key, value in AMG_DENSITY.items() if AMG.get(key) != value}
                )
                | settings.density_petsc_options
            )
        self._problem = linear_problem(
            a,
            L,
            bcs,
            self.u,
            "mechanical",
            options,
            region.numerics.mechanical,
        )
        if region.numerics.mechanical.backend == "petsc" and (
            iterative or self._problem.solver.getPC().getType() == "gamg"
        ):
            self._problem.A.setNearNullSpace(rigid_body_modes(self.V))

    # constitutive law ------------------------------------------------------------------------

    @staticmethod
    def eps(u: Any) -> Any:
        return ufl.sym(ufl.grad(u))  # type: ignore[no-untyped-call]

    def sigma(self, u: Any) -> Any:
        """Mechanical stress (without the thermal part), in the mesh dimension."""
        e = self.eps(u)
        return self._lam * ufl.tr(e) * ufl.Identity(self.gdim) + 2 * self._mu * e  # type: ignore[no-untyped-call]

    def stress(self) -> Any:
        """The full 3x3 Cauchy stress of the current ``u`` and ``T`` (UFL expression)."""
        s = self.sigma(self.u) - self._beta * self.dT * ufl.Identity(self.gdim)  # type: ignore[no-untyped-call]
        if self.gdim == 3:
            return s
        if self._plane_stress:
            s_zz: Any = 0.0
        else:  # plane strain: eps_zz = 0
            s_zz = self._lam * ufl.tr(self.eps(self.u)) - self._beta * self.dT  # type: ignore[no-untyped-call]
        return ufl.as_matrix([[s[0, 0], s[0, 1], 0.0], [s[1, 0], s[1, 1], 0.0], [0.0, 0.0, s_zz]])  # type: ignore[no-untyped-call]

    def von_mises(self) -> fem.Function:
        """The von Mises stress, interpolated into DG of degree ``degree - 1``."""
        s = self.stress()
        dev = s - ufl.tr(s) / 3 * ufl.Identity(3)  # type: ignore[no-untyped-call]
        vm = ufl.sqrt(1.5 * ufl.inner(dev, dev))  # type: ignore[no-untyped-call]
        if self._von_mises is None:
            W = fem.functionspace(self.region.mesh.mesh, ("DG", max(self.settings.degree - 1, 0)))
            self._von_mises = fem.Function(W, name="von_mises")
            self._vm_expr = fem.Expression(vm, W.element.interpolation_points)
        self._von_mises.interpolate(self._vm_expr)
        return self._von_mises

    def stress_component(self, i: int, j: int) -> fem.Function:
        """``sigma_ij`` (3x3 indices) interpolated into DG of degree ``degree - 1``."""
        W = fem.functionspace(self.region.mesh.mesh, ("DG", max(self.settings.degree - 1, 0)))
        f = fem.Function(W, name=f"sigma_{i}{j}")
        f.interpolate(fem.Expression(self.stress()[i, j], W.element.interpolation_points))
        return f

    # dynamics ---------------------------------------------------------------------------------

    def _dynamic_forms(self, u: Any, v: Any, rho: Any, loads: Any) -> tuple[Any, Any]:
        msh = self.region.mesh.mesh
        dx = self.region.dx
        self._dt = fem.Constant(msh, self.settings.dt)
        self.u_old = fem.Function(self.V, name="u_old")
        self.v_old = fem.Function(self.V, name="v_old")
        self.a_old = fem.Function(self.V, name="a_old")
        self.velocity = fem.Function(self.V, name="v")
        self.acceleration = fem.Function(self.V, name="a")
        dt = self._dt
        alpha_m, alpha_f = self.settings.alpha_m, self.settings.alpha_f
        beta = (1 + alpha_f - alpha_m) ** 2 / 4
        c0 = 1 / (beta * dt**2)
        a_new = c0 * (u - self.u_old - dt * self.v_old) - (1 - 2 * beta) / (2 * beta) * self.a_old
        inertia = rho * ufl.dot((1 - alpha_m) * a_new + alpha_m * self.a_old, v) * dx  # type: ignore[no-untyped-call]
        stiffness = (
            ufl.inner((1 - alpha_f) * self.sigma(u) + alpha_f * self.sigma(self.u_old), self.eps(v))  # type: ignore[no-untyped-call]
            * dx
        )
        form = inertia + stiffness - loads
        return ufl.lhs(form), ufl.rhs(form)  # type: ignore[no-untyped-call]

    def _update_kinematics(self) -> None:
        dt = float(self._dt.value)
        u, u0, v0, a0 = (f.x.array for f in (self.u, self.u_old, self.v_old, self.a_old))
        gamma = 0.5 + self.settings.alpha_f - self.settings.alpha_m
        beta = (gamma + 0.5) ** 2 / 4
        a1 = (u - u0 - dt * v0) / (beta * dt**2) - (1 - 2 * beta) / (2 * beta) * a0
        self.acceleration.x.array[:] = a1
        self.velocity.x.array[:] = v0 + dt * ((1 - gamma) * a0 + gamma * a1)

    # stepping ---------------------------------------------------------------------------------

    def start_step(self) -> None:
        if self.settings.dynamic:
            self.u_old.x.array[:] = self.u.x.array
            self.v_old.x.array[:] = self.velocity.x.array
            self.a_old.x.array[:] = self.acceleration.x.array

    def solve(self, dt: Optional[float] = None) -> None:
        if self._contact is not None:
            self.contact_result = self._contact.solve()
            return
        step = 1.0  # the static stiffness does not depend on it
        if self.settings.dynamic:
            step = dt if dt is not None else self.settings.dt
            self._dt.value = step
        assert self._problem is not None
        self._problem.solve(step)
        self.u.x.scatter_forward()
        if self.settings.dynamic:
            self._update_kinematics()

    def interface(self, patch: str) -> "MechanicalInterface":
        """The coupling view of a ``coupledForce`` patch, built once per patch."""
        if patch not in self._interfaces:
            bc = self.settings.patches.get(patch)
            if not isinstance(bc, CoupledForce):
                raise ValueError(f"mechanical patch {patch!r} is not coupledForce: {bc}")
            self._interfaces[patch] = MechanicalInterface(self, patch)
        return self._interfaces[patch]


class MechanicalInterface:
    """A ``coupledForce`` patch as coupling vertices: the vector Lagrange nodes on the patch.
    It receives a traction (force per area, acting on the solid) and sends the displacement.
    Same contract as NeoFOAM's ``linearElasticity``."""

    def __init__(self, problem: MechanicalProblem, patch: str) -> None:
        self._problem = problem
        self.patch = patch
        mesh = problem.region.mesh
        self.dofs = fem.locate_dofs_topological(problem.V, mesh.tdim - 1, mesh.facets(patch))
        self._coordinates = problem.V.tabulate_dof_coordinates()[self.dofs, : mesh.gdim]

    def coordinates(self) -> np.ndarray:
        return np.ascontiguousarray(self._coordinates)

    def surface(self) -> SurfaceMesh:
        """The patch as a surface mesh over :meth:`coordinates` (degree 1)."""
        p = self._problem
        return patch_surface(p.V, p.region.mesh, self.patch, self.dofs, p.settings.degree)

    def displacement(self) -> np.ndarray:
        gdim = self._problem.gdim
        return np.array(self._problem.u.x.array.reshape(-1, gdim)[self.dofs])

    def traction(self) -> np.ndarray:
        gdim = self._problem.gdim
        return np.array(self._problem.coupled_traction.x.array.reshape(-1, gdim)[self.dofs])

    def receive_traction(self, traction: np.ndarray) -> None:
        gdim = self._problem.gdim
        traction = np.asarray(traction, dtype=float).reshape(len(self.dofs), -1)
        if traction.shape[1] != gdim:
            raise ValueError(f"traction of dimension {traction.shape[1]} on a {gdim}D solid")
        self._problem.coupled_traction.x.array.reshape(-1, gdim)[self.dofs] = traction
