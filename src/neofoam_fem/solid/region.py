"""The dolfinx solid region: heat conduction and linear thermoelasticity on a :class:`SolidMesh`.

    case = SolidCase(mesh=Box(...), thermal=ThermalSettings(...), mechanical=...)
    solid = SolidRegion(case)
    result = solid.run()             # steady (or a standalone transient run) -> SolidResult

A coupled run (NeoFOAM's ``multiRun`` via :mod:`neofoam_fem.region`) drives the same
object step by step: ``start_step()`` once per time step, ``solve(dt)`` once per coupling
iteration (it re-solves from the same old state, so it may repeat), and the coupling views
``thermal_interface(patch)`` / ``mechanical_interface(patch)``.

Thermal problem (``T`` Lagrange of ``degree``; backward Euler or steady)::

    rho cp (T - T_old)/dt - div(k grad T) = Q
    fixedTemperature: T = T_w;  convection: k dT/dn = h (T_inf - T)
    heatFlux: k dT/dn = q(t) + h (T_inf - T)
    coupledConduction: k dT/dn = h_p (T_sink_p - T)       (per-vertex h_p, T_sink_p)

Mechanical problem (``u`` vector Lagrange of ``degree``; small strain)::

    -div(sigma) = rho g (+ inertia, generalized-alpha, if dynamic)
    sigma = lambda tr(eps) I + 2 mu eps - beta (T - T_ref) I
    beta = (3 lambda + 2 mu) alpha   (3D, plane strain);  E alpha / (1 - nu)   (plane stress,
    with lambda* = 2 lambda mu / (lambda + 2 mu))

Units are SI, temperatures in kelvin. Heat fluxes are positive into the solid.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Protocol, cast

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import LinearProblem, apply_lifting, assemble_vector, assign, set_bc
from mpi4py import MPI

from neofoam_fem.algorithms.time_steps import TimePhase, next_step
from neofoam_fem.fields.bc import (
    Convection,
    CoupledConduction,
    CoupledForce,
    Displacement,
    Fixed,
    FixedComponents,
    FixedTemperature,
    HeatFlux,
    Pressure,
    Traction,
)
from neofoam_fem.linear_solvers import FemNumerics, LinearSolverSettings, PetscOptions
from neofoam_fem.mesh.configs import GmshFile
from neofoam_fem.mesh.mapping import SurfaceMesh
from neofoam_fem.mesh.solid_mesh import SolidMesh, create_mesh
from neofoam_fem.solid.configs import Material, SolidCase, SolidResult
from neofoam_fem.solid.density import CellDensity

__all__ = [
    "MechanicalInterface",
    "MechanicalProblem",
    "SolidRegion",
    "ThermalInterface",
    "ThermalProblem",
]

_LU: dict[str, str | int | float | bool] = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}
_AMG: dict[str, str | int | float | bool] = {
    "ksp_type": "cg",
    "ksp_rtol": 1e-10,
    "ksp_max_it": 2000,
    "ksp_error_if_not_converged": True,
    "pc_type": "gamg",
    "pc_gamg_coarse_eq_limit": 1000,
    "mg_levels_ksp_type": "chebyshev",
    "mg_levels_pc_type": "jacobi",
}
# A density makes the stiffness jump by up to 1e9 between cells. The Chebyshev smoother
# then fails on many layouts. This one converges; a plain solid keeps the other, 5-12 % faster.
_AMG_DENSITY = _AMG | {
    "pc_gamg_threshold": 0.01,
    "mg_levels_ksp_type": "richardson",
    "mg_levels_pc_type": "sor",
}
_COUNTER = iter(range(1_000_000))


class _StepProblem(LinearProblem):
    """A linear problem solved step after step. The matrix and its factorisation (or
    preconditioner) are kept as long as ``key``, all that the matrix depends on, stays the same;
    round-off in the time step does not count. ``None`` assembles every time."""

    _key: Optional[float] = None

    def solve(self, key: Optional[float] = None) -> Any:
        if key is None or self._key is None or not math.isclose(key, self._key, rel_tol=1e-9):
            self._key = key
            return super().solve()
        from petsc4py import PETSc  # noqa: PLC0415

        with self.b.localForm() as b:
            b.set(0.0)
        # DOLFINx's dispatcher omits the PETSc Vec overload from its annotations.
        assemble_vector(self.b, cast(fem.Form, self.L))  # type: ignore[arg-type]
        apply_lifting(self.b, [cast(fem.Form, self.a)], bcs=[self.bcs])
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
        set_bc(self.b, self.bcs)
        self.solver.solve(self.b, self.x)
        self.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)  # type: ignore[arg-type]
        # The runtime dispatcher also accepts a vector as its first argument.
        assign(self.x, self.u)  # type: ignore[arg-type]
        return self.u


def _linear_problem(
    a: Any,
    L: Any,
    bcs: list[Any],
    u: fem.Function,
    name: str,
    petsc_options: PetscOptions,
    settings: LinearSolverSettings,
) -> _StepProblem:
    prefix = f"nfm_{name}_{next(_COUNTER)}_"
    if settings.backend == "petsc":
        return _StepProblem(
            a,
            L,
            bcs=bcs,
            u=u,
            petsc_options_prefix=prefix,
            petsc_options=settings.options(petsc_options),
        )

    from neofoam_fem.linear_solvers.ginkgo.fem import GinkgoPC  # noqa: PLC0415

    context = GinkgoPC(settings, u.function_space.mesh.comm)
    problem = _StepProblem(
        a,
        L,
        bcs=bcs,
        u=u,
        kind="aij",
        petsc_options_prefix=prefix,
        petsc_options={"ksp_type": "preonly", "ksp_error_if_not_converged": True},
    )
    problem.solver.setType("preonly")
    pc = problem.solver.getPC()
    pc.setType("python")
    pc.setPythonContext(context)
    return problem


def _rigid_body_modes(V: fem.FunctionSpace) -> Any:
    """The rigid body modes of a vector space as a PETSc near-null space (for GAMG)."""
    from dolfinx import la  # noqa: PLC0415
    from petsc4py import PETSc  # noqa: PLC0415

    gdim = V.mesh.geometry.dim
    n_modes = 3 if gdim == 2 else 6
    index_map, bs = V.dofmap.index_map, V.dofmap.index_map_bs
    vecs = [la.vector(index_map, bs) for _ in range(n_modes)]
    basis = [v.array.reshape(-1, bs) for v in vecs]
    x = V.tabulate_dof_coordinates()  # one row per node (block)
    for i in range(gdim):  # translations
        basis[i][:, i] = 1.0
    if gdim == 2:
        basis[2][:, 0], basis[2][:, 1] = -x[:, 1], x[:, 0]
    else:
        basis[3][:, 0], basis[3][:, 1] = -x[:, 1], x[:, 0]
        basis[4][:, 0], basis[4][:, 2] = x[:, 2], -x[:, 0]
        basis[5][:, 2], basis[5][:, 1] = x[:, 1], -x[:, 2]
    la.orthonormalize(vecs)
    petsc_vecs = [
        PETSc.Vec().createWithArray(
            # Keep the array view so PETSc uses the existing storage.
            v.array[: bs * index_map.size_local],  # type: ignore[arg-type]
            bsize=bs,
            comm=V.mesh.comm,
        )
        for v in vecs
    ]
    return PETSc.NullSpace().create(vectors=petsc_vecs, comm=V.mesh.comm)


def _allreduce(value: float, op: Any, comm: MPI.Comm) -> float:
    return float(comm.allreduce(value, op=op))


def _local_max(array: np.ndarray, default: float = -np.inf) -> float:
    return float(np.max(array)) if array.size else default


def _local_min(array: np.ndarray, default: float = np.inf) -> float:
    return float(np.min(array)) if array.size else default


# --------------------------------------------------------------------------------------------
# geometry helpers


def _facet_measures(msh: dmesh.Mesh, facets: np.ndarray) -> np.ndarray:
    """Length (2D) or area (3D) of each facet; P1 geometry, simplex or quad facets."""
    tdim = msh.topology.dim
    x = msh.geometry.x
    nodes = dmesh.entities_to_geometry(msh, tdim - 1, facets)
    if tdim == 1:
        return np.ones(len(facets))
    if tdim == 2:
        return cast(np.ndarray, np.linalg.norm(x[nodes[:, 1]] - x[nodes[:, 0]], axis=1))
    p = [x[nodes[:, i]] for i in range(nodes.shape[1])]
    if nodes.shape[1] == 3:
        return cast(np.ndarray, 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]), axis=1))
    # quadrilateral, dolfinx tensor-product vertex order (0, 1, 2, 3 with 3 opposite 0)
    return cast(
        np.ndarray,
        0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]), axis=1)
        + 0.5 * np.linalg.norm(np.cross(p[1] - p[3], p[2] - p[3]), axis=1),
    )


def _cell_volumes(msh: dmesh.Mesh) -> np.ndarray:
    """Volume (area, length) of every local cell."""
    W = fem.functionspace(msh, ("DG", 0))
    w = ufl.TestFunction(W)  # type: ignore[no-untyped-call]
    vec = fem.assemble_vector(fem.form(w * ufl.dx(domain=msh)))
    return cast(np.ndarray, vec.array.copy())


def _facet_cells(msh: dmesh.Mesh, facets: np.ndarray) -> np.ndarray:
    """The (single) cell of each boundary facet."""
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    f2c = msh.topology.connectivity(tdim - 1, tdim)
    return np.array([f2c.links(f)[0] for f in facets], dtype=np.int32)


def _facet_dofs(V: fem.FunctionSpace, facets: np.ndarray) -> list[np.ndarray]:
    """The (block) dofs on each facet."""
    fdim = V.mesh.topology.dim - 1
    return [fem.locate_dofs_topological(V, fdim, np.array([f], dtype=np.int32)) for f in facets]


def _wall_distance(msh: dmesh.Mesh, facets: np.ndarray) -> np.ndarray:
    """Distance from each boundary facet to the opposite side of its cell, ``delta``:
    ``tdim V / A`` for simplices (the height), ``V / A`` for quads/hexes."""
    tdim = msh.topology.dim
    simplex = msh.topology.cell_type in (
        dmesh.CellType.interval,
        dmesh.CellType.triangle,
        dmesh.CellType.tetrahedron,
    )
    volumes = _cell_volumes(msh)[_facet_cells(msh, facets)]
    areas = _facet_measures(msh, facets)
    return cast(np.ndarray, (tdim if simplex else 1) * volumes / areas)


def _patch_surface(
    V: fem.FunctionSpace, mesh: SolidMesh, patch: str, dofs: np.ndarray, degree: int
) -> SurfaceMesh:
    """The patch as a surface mesh over its interface dofs (P1 only): the target of a
    :class:`~neofoam_fem.mesh.mapping.Projection`."""
    if degree != 1:
        raise ValueError("a patch surface needs degree 1 (vertex dofs)")
    position = {int(d): i for i, d in enumerate(dofs)}
    coords = V.tabulate_dof_coordinates()[dofs, : mesh.gdim]
    facets = []
    for fdofs in _facet_dofs(V, mesh.facets(patch)):
        idx = [position[int(d)] for d in fdofs]
        if len(idx) == 4:  # cyclic order around the centroid
            p = coords[idx]
            c = p.mean(axis=0)
            e1 = p[0] - c
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            e2 = np.cross(normal, e1)
            angle = np.arctan2((p - c) @ e2, (p - c) @ e1)
            idx = [idx[i] for i in np.argsort(angle)]
        facets.append(idx)
    return SurfaceMesh(coords, np.array(facets))


# --------------------------------------------------------------------------------------------
# thermal


class ThermalProblem:
    """Heat conduction on the region's mesh (see the module docstring)."""

    def __init__(self, region: "SolidRegion") -> None:
        settings = region.case.thermal
        assert settings is not None
        self.settings = settings
        self.region = region
        msh = region.mesh.mesh
        mat = region.case.material
        self.k = mat.k
        self.V = fem.functionspace(msh, (settings.family, settings.degree))
        self.T = fem.Function(self.V, name="T")
        self.T.x.array[:] = settings.T_init
        self.T_old = fem.Function(self.V, name="T_old")
        self.T_old.x.array[:] = settings.T_init
        # partner data of coupledConduction patches, nonzero only at their dofs
        self.coupled_h = fem.Function(self.V, name="h_partner")
        self.coupled_T_sink = fem.Function(self.V, name="T_sink_partner")
        self._dt = fem.Constant(msh, 1.0)
        transient = 1.0 if settings.transient else 0.0

        ds, dx = region.ds, region.dx
        T, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)  # type: ignore[no-untyped-call]
        k = fem.Constant(msh, mat.k)
        rho_cp = fem.Constant(msh, mat.rho * mat.cp * transient)
        a = k * ufl.inner(ufl.grad(T), ufl.grad(v)) * dx + rho_cp / self._dt * T * v * dx  # type: ignore[no-untyped-call]
        L = fem.Constant(msh, settings.source) * v * dx + rho_cp / self._dt * self.T_old * v * dx
        bcs = []
        self._flux_forms: dict[str, Any] = {}
        self._flux_over_time: list[tuple[fem.Constant, HeatFlux]] = []
        for name, bc in settings.patches.items():
            tag = region.mesh.tag(name)
            facets = region.mesh.facets(name)
            if isinstance(bc, FixedTemperature):
                dofs = fem.locate_dofs_topological(self.V, msh.topology.dim - 1, facets)
                bcs.append(fem.dirichletbc(fem.Constant(msh, bc.T), dofs, self.V))
                n = ufl.FacetNormal(msh)  # type: ignore[no-untyped-call]
                self._flux_forms[name] = k * ufl.dot(ufl.grad(self.T), n) * ds(tag)  # type: ignore[no-untyped-call]
            elif isinstance(bc, HeatFlux):
                q = fem.Constant(msh, bc.q)
                if bc.factor is not None:
                    self._flux_over_time.append((q, bc))
                h, T_inf = fem.Constant(msh, bc.h), fem.Constant(msh, bc.T_inf)
                if bc.h > 0.0:
                    a += h * T * v * ds(tag)
                L += (q + h * T_inf) * v * ds(tag)
                self._flux_forms[name] = (q + h * (T_inf - self.T)) * ds(tag)
            elif isinstance(bc, Convection):
                h, T_inf = fem.Constant(msh, bc.h), fem.Constant(msh, bc.T_inf)
                a += h * T * v * ds(tag)
                L += h * T_inf * v * ds(tag)
                self._flux_forms[name] = h * (T_inf - self.T) * ds(tag)
            elif isinstance(bc, CoupledConduction):
                dofs = fem.locate_dofs_topological(self.V, msh.topology.dim - 1, facets)
                self.coupled_h.x.array[dofs] = bc.h
                self.coupled_T_sink.x.array[dofs] = bc.T_inf
                a += self.coupled_h * T * v * ds(tag)
                L += self.coupled_h * self.coupled_T_sink * v * ds(tag)
                self._flux_forms[name] = self.coupled_h * (self.coupled_T_sink - self.T) * ds(tag)
        self._problem = _linear_problem(
            a,
            L,
            bcs,
            self.T,
            "thermal",
            _LU | settings.petsc_options,
            region.numerics.thermal,
        )
        self._interfaces: dict[str, ThermalInterface] = {}

    def start_step(self) -> None:
        """Make the current ``T`` the old time of the next :meth:`solve`."""
        self.T_old.x.array[:] = self.T.x.array

    def solve(self, dt: Optional[float] = None) -> None:
        """One backward-Euler step of ``dt`` past the old time, to the region's ``time``
        (steady: ``dt`` unused)."""
        dt = dt if dt is not None else self.settings.dt
        self._dt.value = dt
        time = self.region.time
        for q, bc in self._flux_over_time:
            assert bc.factor is not None
            q.value = bc.q * bc.factor.mean(time - dt, time)
        # the partner of a coupled patch changes the matrix too
        coupled = any(isinstance(bc, CoupledConduction) for bc in self.settings.patches.values())
        self._problem.solve(None if coupled else dt)
        self.T.x.scatter_forward()

    def heat_flow(self, patch: str) -> float:
        """Heat flow into the solid through ``patch`` [W] (0 for an adiabatic patch), in a
        transient run its mean over the last step."""
        form = self._flux_forms.get(patch)
        if form is None:
            return 0.0
        local = fem.assemble_scalar(fem.form(form))
        return _allreduce(float(cast(float, local)), MPI.SUM, self.region.comm)

    def interface(self, patch: str) -> "ThermalInterface":
        """The coupling view of a ``coupledConduction`` patch, built once per patch."""
        if patch not in self._interfaces:
            bc = self.settings.patches.get(patch)
            if not isinstance(bc, CoupledConduction):
                raise ValueError(f"thermal patch {patch!r} is not coupledConduction: {bc}")
            self._interfaces[patch] = ThermalInterface(self, patch)
        return self._interfaces[patch]


class ThermalInterface:
    """A ``coupledConduction`` patch as coupling vertices: the Lagrange dofs on the patch.

    ``h = k / delta`` per dof, ``delta`` the cell height normal to the patch (averaged over
    the patch facets a dof touches); the heat flux leaving at a dof is the Robin condition's
    own, ``h_p (T - T_sink_p)``. Same contract as NeoFOAM's ``heatConduction``.
    """

    def __init__(self, problem: ThermalProblem, patch: str) -> None:
        self._problem = problem
        self.patch = patch
        mesh = problem.region.mesh
        facets = mesh.facets(patch)
        self.dofs = fem.locate_dofs_topological(problem.V, mesh.tdim - 1, facets)
        self._coordinates = problem.V.tabulate_dof_coordinates()[self.dofs, : mesh.gdim]
        delta = _wall_distance(mesh.mesh, facets)
        total = np.zeros(len(problem.T.x.array))
        count = np.zeros_like(total)
        for d, dofs in zip(delta, _facet_dofs(problem.V, facets)):
            total[dofs] += d
            count[dofs] += 1
        self._h = problem.k / (total[self.dofs] / count[self.dofs])

    def coordinates(self) -> np.ndarray:
        return np.ascontiguousarray(self._coordinates)

    def surface(self) -> SurfaceMesh:
        """The patch as a surface mesh over :meth:`coordinates` (degree 1)."""
        p = self._problem
        return _patch_surface(p.V, p.region.mesh, self.patch, self.dofs, p.settings.degree)

    def heat_transfer_coefficient(self) -> np.ndarray:
        """``k / delta`` at the patch dofs."""
        return cast(np.ndarray, self._h)

    def wall_temperature(self) -> np.ndarray:
        return np.array(self._problem.T.x.array[self.dofs])

    def heat_flux_in(self) -> np.ndarray:
        """``h_p (T_sink_p - T)`` at the patch dofs [W/m^2], into the solid."""
        p = self._problem
        h = p.coupled_h.x.array[self.dofs]
        return h * (p.coupled_T_sink.x.array[self.dofs] - p.T.x.array[self.dofs])  # type: ignore[no-any-return]

    def sink_temperature(self) -> np.ndarray:
        """``T + q_out / h`` at the patch dofs, ``q_out`` the heat flux leaving."""
        return self.wall_temperature() - self.heat_flux_in() / self._h  # type: ignore[no-any-return]

    def receive(self, sink_temperature: np.ndarray, heat_transfer_coefficient: np.ndarray) -> None:
        """Set the partner's sink temperature and heat transfer coefficient at the dofs."""
        p = self._problem
        p.coupled_T_sink.x.array[self.dofs] = np.asarray(sink_temperature).reshape(-1)
        p.coupled_h.x.array[self.dofs] = np.asarray(heat_transfer_coefficient).reshape(-1)


# --------------------------------------------------------------------------------------------
# mechanical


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
                normals = _dof_normals(region.mesh, name, self.V, dofs)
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
        self._problem: Optional[_StepProblem] = None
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
        options = (_AMG if iterative else _LU) | settings.petsc_options
        if iterative and settings.density is not None:
            options = (
                options
                | (
                    _AMG_DENSITY
                    if not settings.petsc_options
                    else {
                        key: value for key, value in _AMG_DENSITY.items() if _AMG.get(key) != value
                    }
                )
                | settings.density_petsc_options
            )
        self._problem = _linear_problem(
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
            self._problem.A.setNearNullSpace(_rigid_body_modes(self.V))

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


def _dof_normals(mesh: SolidMesh, patch: str, V: fem.FunctionSpace, dofs: np.ndarray) -> np.ndarray:
    """Outward unit normals at the (block) dofs of ``patch``: area-weighted facet normals."""
    msh = mesh.mesh
    gdim, tdim = mesh.gdim, mesh.tdim
    facets = mesh.facets(patch)
    x = msh.geometry.x
    nodes = dmesh.entities_to_geometry(msh, tdim - 1, facets)
    cells = _facet_cells(msh, facets)
    centroids = dmesh.compute_midpoints(msh, tdim, cells)
    mids = dmesh.compute_midpoints(msh, tdim - 1, facets)
    if tdim == 2:
        t = x[nodes[:, 1]] - x[nodes[:, 0]]
        normal = np.stack([t[:, 1], -t[:, 0], np.zeros(len(t))], axis=1)
    else:
        normal = np.cross(x[nodes[:, 1]] - x[nodes[:, 0]], x[nodes[:, 2]] - x[nodes[:, 0]])
    outward = np.sign(np.einsum("ij,ij->i", normal, mids - centroids))
    normal *= outward[:, None]  # length = measure (2D) or 2 * area (3D tri): area-weighted
    sums = np.zeros((V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts, 3))
    for nrm, fdofs in zip(normal, _facet_dofs(V, facets)):
        sums[fdofs] += nrm
    result = sums[dofs]
    result /= np.linalg.norm(result, axis=1)[:, None]
    return cast(np.ndarray, result[:, :gdim])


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
        return _patch_surface(p.V, p.region.mesh, self.patch, self.dofs, p.settings.degree)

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


# --------------------------------------------------------------------------------------------
# the region


class _OutputWriter(Protocol):
    def write(self, time: float) -> None: ...


class SolidRegion:
    """A solid region: the thermal and/or mechanical problem of a :class:`SolidCase`."""

    def __init__(
        self,
        case: SolidCase,
        mesh: Optional[SolidMesh] = None,
        comm: MPI.Comm = MPI.COMM_WORLD,
        case_dir: Optional[Path] = None,
        region: str | None = None,
    ) -> None:
        self.case = case
        self.numerics = FemNumerics.load(case_dir, region)
        if (
            case.mechanical
            and case.mechanical.contact
            and self.numerics.mechanical.backend == "ginkgo"
        ):
            raise ValueError("FEM mechanical contact requires the PETSc backend")
        self.comm = comm
        self._case_dir = case_dir or Path(".")
        if mesh is None:
            spec = case.mesh
            if isinstance(spec, GmshFile):
                spec = spec.model_copy(update={"path": self.case_path(spec.path)})
            mesh = create_mesh(spec, comm)
        contacts = case.mechanical.contact if case.mechanical else []
        if contacts and contacts[0].method == "nitsche":
            from neofoam_fem.solid.contact.nitsche import with_contact_ghosts  # noqa: PLC0415

            mesh = with_contact_ghosts(mesh, contacts)
        self.mesh = mesh
        msh = mesh.mesh
        used = set(case.thermal.patches if case.thermal else ()) | set(
            case.mechanical.patches if case.mechanical else ()
        )
        if unknown := used - set(mesh.patches):
            raise ValueError(
                f"unknown patches {sorted(unknown)}; the mesh has {sorted(mesh.patches)}"
            )
        self.ds = ufl.Measure("ds", domain=msh, subdomain_data=mesh.facet_tags)  # type: ignore[no-untyped-call]
        self.dx = ufl.Measure("dx", domain=msh)  # type: ignore[no-untyped-call]
        self.thermal = ThermalProblem(self) if case.thermal else None
        self.mechanical = MechanicalProblem(self) if case.mechanical else None
        #: the time at the end of the step that :meth:`solve` solves, set by its caller
        self.time = 0.0

    def case_path(self, path: Path) -> Path:
        """A path of the case file, which starts at the case folder unless it is absolute."""
        return self._case_dir / path

    # stepping ---------------------------------------------------------------------------------

    def start_step(self) -> None:
        """Make the current state the old time of the next :meth:`solve`."""
        if self.thermal:
            self.thermal.start_step()
        if self.mechanical:
            self.mechanical.start_step()

    def solve(self, dt: Optional[float] = None) -> None:
        """Solve one step from the old state: temperature, then displacement (repeatable)."""
        if self.thermal:
            self.thermal.solve(dt)
        if self.mechanical:
            self.mechanical.solve(dt)

    def run(
        self,
        writer: _OutputWriter | None = None,
        *,
        time_control: tuple[float, float, float, list[TimePhase]] | None = None,
    ) -> SolidResult:
        """Solve standalone: steady, or the transient/dynamic run to ``end_time``."""
        thermal = self.case.thermal
        mechanical = self.case.mechanical
        transient = (thermal is not None and thermal.transient) or (
            mechanical is not None and mechanical.dynamic
        )
        if not transient:
            self.solve()
            if writer:
                writer.write(0.0)
            return self.result()
        settings = thermal if thermal is not None and thermal.transient else mechanical
        assert settings is not None
        dt, end = settings.dt, settings.end_time
        phases: list[TimePhase]
        if time_control is None:
            start, end, phases = 0.0, max(1, int(round(end / dt))) * dt, []
        else:
            start, end, dt, phases = time_control
            if dt <= 0 or end <= start:
                raise ValueError("time control requires positive deltaT and endTime > startTime")

        self.time = start
        while self.time < end - 1e-10 * dt:
            step = (
                next_step(phases, self.time - start, end - start)
                if phases
                else min(dt, end - self.time)
            )
            self.start_step()
            self.time += step
            self.solve(step)
            if writer:
                writer.write(self.time)
        return self.result()

    def close(self) -> None:
        """Free the PETSc solvers and matrices now (the region and its problems reference each
        other, so without this their memory waits for Python's cycle collector)."""
        for problem in (self.thermal, self.mechanical):
            if problem is not None and problem._problem is not None:
                problem._problem.__del__()  # type: ignore[no-untyped-call]
                problem._problem = None

    # coupling views ---------------------------------------------------------------------------

    def thermal_interface(self, patch: str) -> ThermalInterface:
        if self.thermal is None:
            raise ValueError("the solid case has no thermal problem")
        return self.thermal.interface(patch)

    def mechanical_interface(self, patch: str) -> MechanicalInterface:
        if self.mechanical is None:
            raise ValueError("the solid case has no mechanical problem")
        return self.mechanical.interface(patch)

    # results ----------------------------------------------------------------------------------

    def volume(self) -> float:
        one = fem.Constant(self.mesh.mesh, 1.0)
        local = cast(float, fem.assemble_scalar(fem.form(one * self.dx)))
        return _allreduce(float(local), MPI.SUM, self.comm)

    def result(self) -> SolidResult:
        """Scalar results of the current state."""
        comm = self.comm
        values: dict[str, float] = {"volume": self.volume()}
        if self.thermal:
            T = self.thermal.T
            n_local = T.function_space.dofmap.index_map.size_local
            local = T.x.array[:n_local]
            values["T_max"] = _allreduce(_local_max(local), MPI.MAX, comm)
            values["T_min"] = _allreduce(_local_min(local), MPI.MIN, comm)
            integral = fem.assemble_scalar(fem.form(T * self.dx))
            values["T_mean"] = (
                _allreduce(float(cast(float, integral)), MPI.SUM, comm) / values["volume"]
            )
            values["Q_in"] = sum(self.thermal.heat_flow(p) for p in self.mesh.patches)
        if self.mechanical:
            gdim = self.mechanical.gdim
            u = self.mechanical.u
            n_local = u.function_space.dofmap.index_map.size_local
            mag = np.linalg.norm(u.x.array.reshape(-1, gdim)[:n_local], axis=1)
            values["u_max"] = _allreduce(_local_max(mag, 0.0), MPI.MAX, comm)
            vm = self.mechanical.von_mises()
            n_vm = vm.function_space.dofmap.index_map.size_local
            values["von_mises_max"] = _allreduce(_local_max(vm.x.array[:n_vm], 0.0), MPI.MAX, comm)
        return SolidResult(**values)


class ResultWriter:
    """Writes ``T``, ``u`` and the von Mises stress to ADIOS2 ``.bp`` folders (VTX, ParaView),
    interpolated onto P1 / DG0 so one mesh carries all of them."""

    def __init__(self, region: SolidRegion, directory: Path) -> None:
        from dolfinx.io import VTXWriter  # noqa: PLC0415

        directory.mkdir(parents=True, exist_ok=True)
        self.region = region
        self._writers = []
        msh = region.mesh.mesh
        self._pairs: list[tuple[fem.Function, Any]] = []
        if region.thermal:
            V1 = fem.functionspace(msh, ("Lagrange", 1))
            T1 = fem.Function(V1, name="T")
            self._pairs.append((T1, region.thermal.T))
            self._writers.append(VTXWriter(msh.comm, directory / "T.bp", [T1], engine="BP4"))
        if region.mechanical:
            V1 = fem.functionspace(msh, ("Lagrange", 1, (region.mesh.gdim,)))
            u1 = fem.Function(V1, name="u")
            self._pairs.append((u1, region.mechanical.u))
            self._writers.append(VTXWriter(msh.comm, directory / "u.bp", [u1], engine="BP4"))
            W0 = fem.functionspace(msh, ("DG", 0))
            self._vm0 = fem.Function(W0, name="von_mises")
            self._writers.append(
                VTXWriter(msh.comm, directory / "von_mises.bp", [self._vm0], engine="BP4")
            )

    def write(self, time: float) -> None:
        for target, source in self._pairs:
            target.interpolate(source)
        if self.region.mechanical:
            self._vm0.interpolate(self.region.mechanical.von_mises())
        for writer in self._writers:
            writer.write(time)

    def close(self) -> None:
        for writer in self._writers:
            writer.close()
