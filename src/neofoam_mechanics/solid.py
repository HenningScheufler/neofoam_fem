"""The dolfinx solid region: heat conduction and linear thermoelasticity on a :class:`SolidMesh`.

    case = SolidCase(mesh=Box(...), thermal=ThermalSettings(...), mechanical=...)
    solid = SolidRegion(case)
    result = solid.run()             # steady (or a standalone transient run) -> SolidResult

A coupled run (NeoFOAM's ``multiRun`` via :mod:`neofoam_mechanics.region`) drives the same
object step by step: ``start_step()`` once per time step, ``solve(dt)`` once per coupling
iteration (it re-solves from the same old state, so it may repeat), and the patch views
``thermal_interface(patch)`` / ``mechanical_interface(patch)`` the coupled ports use.

Thermal problem (``T`` Lagrange of ``degree``; backward Euler or steady)::

    rho cp (T - T_old)/dt - div(k grad T) = Q
    fixedTemperature: T = T_w;  heatFlux: k dT/dn = q;  convection: k dT/dn = h (T_inf - T)
    coupledConduction: k dT/dn = h_p (T_sink_p - T)       (per-dof h_p, T_sink_p set from outside)
    coupledHeatFlux: k dT/dn = q_p                         (per-dof q_p, Neumann side)
    coupledTemperature: T = T_p                            (per-dof T_p, Dirichlet side)

Mechanical problem (``u`` vector Lagrange of ``degree``; small strain)::

    -div(sigma) = rho g (+ inertia, generalized-alpha, if dynamic)
    sigma = lambda tr(eps) I + 2 mu eps - beta (T - T_ref) I
    beta = (3 lambda + 2 mu) alpha   (3D, plane strain);  E alpha / (1 - nu)   (plane stress,
    with lambda* = 2 lambda mu / (lambda + 2 mu))

Units are SI, temperatures in kelvin. Heat fluxes are positive into the solid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import ufl
from dolfinx import fem, la
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI

from neofoam_mechanics.io import (
    Convection,
    CoupledConduction,
    CoupledForce,
    CoupledHeatFlux,
    CoupledTemperature,
    Displacement,
    Fixed,
    FixedComponents,
    FixedTemperature,
    HeatFlux,
    Pressure,
    SolidCase,
    SolidResult,
    Traction,
)
from neofoam_mechanics.mapping import SurfaceMesh
from neofoam_mechanics.mesh import SolidMesh, create_mesh

__all__ = [
    "MechanicalInterface",
    "MechanicalProblem",
    "SolidRegion",
    "ThermalInterface",
    "ThermalProblem",
]

_LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
_AMG = {
    "ksp_type": "cg",
    "ksp_rtol": 1e-10,
    "ksp_max_it": 2000,
    "ksp_error_if_not_converged": True,
    "pc_type": "gamg",
    "pc_gamg_coarse_eq_limit": 1000,
    "mg_levels_ksp_type": "chebyshev",
    "mg_levels_pc_type": "jacobi",
}
_COUNTER = iter(range(1_000_000))


def _rigid_body_modes(V: fem.FunctionSpace) -> Any:
    """The rigid body modes of a vector space as a PETSc near-null space (for GAMG)."""
    from dolfinx import la
    from petsc4py import PETSc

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
            v.array[: bs * index_map.size_local],  # type: ignore[arg-type]  # petsc4py's stub: takes an ndarray
            bsize=bs,
            comm=V.mesh.comm,
        )
        for v in vecs
    ]
    return PETSc.NullSpace().create(vectors=petsc_vecs, comm=V.mesh.comm)


# generalized-alpha parameters of NeoFOAM's linearElasticity (preCICE's solid-fenics)
ALPHA_M, ALPHA_F = 0.2, 0.4
GAMMA = 0.5 + ALPHA_F - ALPHA_M
BETA = (GAMMA + 0.5) ** 2 / 4


def _allreduce(value: float, op: Any, comm: MPI.Comm) -> float:
    return float(comm.allreduce(value, op=op))


def _real(value: float | complex) -> float:
    """A scalar of a real PETSc build, which dolfinx types as ``float | complex``."""
    return float(value.real)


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
    measures: np.ndarray
    if tdim == 2:
        measures = np.linalg.norm(x[nodes[:, 1]] - x[nodes[:, 0]], axis=1)
        return measures
    p = [x[nodes[:, i]] for i in range(nodes.shape[1])]
    if nodes.shape[1] == 3:
        measures = 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]), axis=1)
        return measures
    # quadrilateral, dolfinx tensor-product vertex order (0, 1, 2, 3 with 3 opposite 0)
    measures = 0.5 * np.linalg.norm(
        np.cross(p[1] - p[0], p[2] - p[0]), axis=1
    ) + 0.5 * np.linalg.norm(np.cross(p[1] - p[3], p[2] - p[3]), axis=1)
    return measures


def _cell_volumes(msh: dmesh.Mesh) -> np.ndarray:
    """Volume (area, length) of every local cell."""
    W = fem.functionspace(msh, ("DG", 0))
    w = ufl.TestFunction(W)
    vec = fem.assemble_vector(fem.form(w * ufl.dx(domain=msh)))
    return vec.array.copy()


def _facet_cells(msh: dmesh.Mesh, facets: np.ndarray) -> np.ndarray:
    """The (single) cell of each boundary facet."""
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    f2c = msh.topology.connectivity(tdim - 1, tdim)
    return np.array([f2c.links(f)[0] for f in facets], dtype=np.int32)


def _facet_dofs(V: fem.FunctionSpace, facets: np.ndarray) -> list[np.ndarray]:
    """The (block) dofs on each facet of this process (its cell's, ghosts included).

    ``remote=False``: not collective, as the processes have different numbers of facets."""
    fdim = V.mesh.topology.dim - 1
    return [
        fem.locate_dofs_topological(V, fdim, np.array([f], dtype=np.int32), remote=False)
        for f in facets
    ]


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
    distance: np.ndarray = (tdim if simplex else 1) * volumes / areas
    return distance


def _patch_surface(
    V: fem.FunctionSpace, mesh: SolidMesh, patch: str, dofs: np.ndarray, degree: int
) -> SurfaceMesh:
    """The patch as a surface mesh over its interface dofs (P1 only): the target of a
    :class:`~neofoam_mechanics.mapping.Projection`."""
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
        self.V = fem.functionspace(msh, ("Lagrange", settings.degree))
        self.T = fem.Function(self.V, name="T")
        self.T.x.array[:] = settings.T_init
        self.T_old = fem.Function(self.V, name="T_old")
        self.T_old.x.array[:] = settings.T_init
        # per-dof data of the coupled patches, nonzero only at their dofs
        self.coupled_h = fem.Function(self.V, name="h_partner")
        self.coupled_T_sink = fem.Function(self.V, name="T_sink_partner")
        self.coupled_q = fem.Function(self.V, name="q_partner")
        self.coupled_T_wall = fem.Function(self.V, name="T_wall_partner")
        self._dt = fem.Constant(msh, 1.0)
        transient = 1.0 if settings.transient else 0.0

        ds, dx = region.ds, region.dx
        T, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        k = fem.Constant(msh, mat.k)
        rho_cp = fem.Constant(msh, mat.rho * mat.cp * transient)
        a = k * ufl.inner(ufl.grad(T), ufl.grad(v)) * dx + rho_cp / self._dt * T * v * dx
        L = fem.Constant(msh, settings.source) * v * dx + rho_cp / self._dt * self.T_old * v * dx
        bcs = []
        self._flux_forms: dict[str, Any] = {}
        for name, bc in settings.patches.items():
            tag = region.mesh.tag(name)
            facets = region.mesh.facets(name)
            if isinstance(bc, FixedTemperature):
                dofs = fem.locate_dofs_topological(self.V, msh.topology.dim - 1, facets)
                bcs.append(fem.dirichletbc(fem.Constant(msh, bc.T), dofs, self.V))
                n = ufl.FacetNormal(msh)
                self._flux_forms[name] = k * ufl.dot(ufl.grad(self.T), n) * ds(tag)
            elif isinstance(bc, HeatFlux):
                q = fem.Constant(msh, bc.q)
                L += q * v * ds(tag)
                self._flux_forms[name] = q * ds(tag)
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
            elif isinstance(bc, CoupledHeatFlux):
                dofs = fem.locate_dofs_topological(self.V, msh.topology.dim - 1, facets)
                self.coupled_q.x.array[dofs] = bc.q
                L += self.coupled_q * v * ds(tag)
                self._flux_forms[name] = self.coupled_q * ds(tag)
            elif isinstance(bc, CoupledTemperature):
                dofs = fem.locate_dofs_topological(self.V, msh.topology.dim - 1, facets)
                self.coupled_T_wall.x.array[dofs] = settings.T_init if bc.T is None else bc.T
                bcs.append(fem.dirichletbc(self.coupled_T_wall, dofs))
                n = ufl.FacetNormal(msh)
                self._flux_forms[name] = k * ufl.dot(ufl.grad(self.T), n) * ds(tag)
        # a(T, v) - L(v) at the solution: the boundary heat flow at the Dirichlet dofs
        self._residual = fem.form(ufl.action(a, self.T) - L)
        # compiled here: dolfinx's JIT changes the process's working directory while it
        # compiles, which a region running on a thread beside others must not do
        self._flux_forms = {name: fem.form(form) for name, form in self._flux_forms.items()}
        self._problem: Optional[LinearProblem] = LinearProblem(
            a,
            L,
            bcs=bcs,
            u=self.T,
            petsc_options_prefix=f"nfm_thermal_{next(_COUNTER)}_",
            petsc_options=_LU,
        )
        self._interfaces: dict[str, ThermalInterface] = {}

    def start_step(self) -> None:
        """Make the current ``T`` the old time of the next :meth:`solve`."""
        self.T_old.x.array[:] = self.T.x.array

    def solve(self, dt: Optional[float] = None) -> None:
        """One backward-Euler step of ``dt`` past the old time (steady: ``dt`` unused)."""
        self._dt.value = dt if dt is not None else self.settings.dt
        assert self._problem is not None, "the problem is closed"
        self._problem.solve()
        self.T.x.scatter_forward()

    def heat_flow(self, patch: str) -> float:
        """Heat flow into the solid through ``patch`` [W] (0 for an adiabatic patch)."""
        form = self._flux_forms.get(patch)
        if form is None:
            return 0.0
        local = fem.assemble_scalar(form)
        return _allreduce(_real(local), MPI.SUM, self.region.comm)

    def residual(self) -> np.ndarray:
        """``a(T, v) - L(v)`` per dof at the current ``T``, ghosts summed in: zero but at the
        Dirichlet dofs, where it is the heat flow into the solid weighted by the dof's basis
        function."""
        vector = fem.assemble_vector(self._residual)
        vector.scatter_reverse(la.InsertMode.add)
        return vector.array

    def interface(self, patch: str) -> "ThermalInterface":
        """The per-dof view of a coupled patch (``coupledConduction``, ``coupledHeatFlux``,
        ``coupledTemperature``), built once per patch."""
        if patch not in self._interfaces:
            bc = self.settings.patches.get(patch)
            if not isinstance(bc, _COUPLED_THERMAL):
                raise ValueError(f"thermal patch {patch!r} is not a coupled condition: {bc}")
            self._interfaces[patch] = ThermalInterface(self, patch)
        return self._interfaces[patch]


class ThermalInterface:
    """A coupled thermal patch per dof: the Lagrange dofs on the patch this process owns.

    ``coupledHeatFlux`` (Neumann) takes a heat flux and gives its wall temperature;
    ``coupledTemperature`` (Dirichlet) takes a wall temperature and gives the heat flux the
    solution implies there (the consistent boundary flux: the equation's residual at the patch
    dofs, solved against the patch's mass matrix); ``coupledConduction`` takes Robin data
    (``h = k / delta`` is the solid's own heat transfer coefficient, ``delta`` the cell height
    normal to the patch, averaged over the facets a dof touches).
    """

    def __init__(self, problem: ThermalProblem, patch: str) -> None:
        self._problem = problem
        self.patch = patch
        self.condition = problem.settings.patches[patch]
        mesh = problem.region.mesh
        facets = mesh.facets(patch)
        dofs = fem.locate_dofs_topological(problem.V, mesh.tdim - 1, facets)
        self.dofs = dofs[dofs < problem.V.dofmap.index_map.size_local]
        self._coordinates = problem.V.tabulate_dof_coordinates()[self.dofs, : mesh.gdim]
        self._facets = facets
        self._h: Optional[np.ndarray] = None
        self._mass: Optional[Any] = None
        self._areas: Optional[np.ndarray] = None
        if isinstance(self.condition, (CoupledHeatFlux, CoupledTemperature)):
            self.areas()  # its form compiled now, not on a region's thread (see ThermalProblem)

    def coordinates(self) -> np.ndarray:
        return np.ascontiguousarray(self._coordinates)

    def surface(self) -> SurfaceMesh:
        """The patch as a surface mesh over :meth:`coordinates` (degree 1)."""
        p = self._problem
        return _patch_surface(p.V, p.region.mesh, self.patch, self.dofs, p.settings.degree)

    def _boundary_mass(self) -> Any:
        """``int u v ds`` on the patch, between its dofs (scipy CSR, local dofs)."""
        if self._mass is None:
            p = self._problem
            u, v = ufl.TrialFunction(p.V), ufl.TestFunction(p.V)
            ds = p.region.ds(p.region.mesh.tag(self.patch))
            matrix = fem.assemble_matrix(fem.form(u * v * ds)).to_scipy()
            self._mass = matrix[self.dofs][:, self.dofs].tocsc()
        return self._mass

    def areas(self) -> np.ndarray:
        """The patch area each dof stands for, ``int phi_i ds`` (row sums of the mass matrix)."""
        if self._areas is None:
            self._areas = np.asarray(self._boundary_mass().sum(axis=1)).reshape(-1)
        return self._areas

    def heat_transfer_coefficient(self) -> np.ndarray:
        """``k / delta`` at the patch dofs."""
        if self._h is None:
            p = self._problem
            delta = _wall_distance(p.region.mesh.mesh, self._facets)
            total = np.zeros(len(p.T.x.array))
            count = np.zeros_like(total)
            for d, dofs in zip(delta, _facet_dofs(p.V, self._facets)):
                total[dofs] += d
                count[dofs] += 1
            self._h = p.k / (total[self.dofs] / count[self.dofs])
        return self._h

    def wall_temperature(self) -> np.ndarray:
        return np.array(self._problem.T.x.array[self.dofs])

    def heat_flux_in(self) -> np.ndarray:
        """The heat flux into the solid at the patch dofs [W/m^2]."""
        p = self._problem
        if isinstance(self.condition, CoupledHeatFlux):
            return np.array(p.coupled_q.x.array[self.dofs])
        if isinstance(self.condition, CoupledTemperature):
            from scipy.sparse.linalg import spsolve

            flow = p.residual()[self.dofs]
            return np.atleast_1d(spsolve(self._boundary_mass(), flow))
        h = p.coupled_h.x.array[self.dofs]
        return h * (p.coupled_T_sink.x.array[self.dofs] - p.T.x.array[self.dofs])  # type: ignore[no-any-return]

    def sink_temperature(self) -> np.ndarray:
        """``T + q_out / h`` at the patch dofs, ``q_out`` the heat flux leaving."""
        return self.wall_temperature() - self.heat_flux_in() / self.heat_transfer_coefficient()  # type: ignore[no-any-return]

    def _expect(self, kind: type, what: str) -> None:
        if not isinstance(self.condition, kind):
            raise ValueError(f"patch {self.patch!r} is {self.condition.type}; {what}")

    def receive(self, sink_temperature: np.ndarray, heat_transfer_coefficient: np.ndarray) -> None:
        """Set the Robin data (``coupledConduction``) at the dofs."""
        self._expect(CoupledConduction, "only coupledConduction takes Robin data")
        p = self._problem
        p.coupled_T_sink.x.array[self.dofs] = np.asarray(sink_temperature).reshape(-1)
        p.coupled_h.x.array[self.dofs] = np.asarray(heat_transfer_coefficient).reshape(-1)
        p.coupled_T_sink.x.scatter_forward()
        p.coupled_h.x.scatter_forward()

    def set_heat_flux_in(self, q: np.ndarray) -> None:
        """Set the heat flux into the solid at the dofs (``coupledHeatFlux``)."""
        self._expect(CoupledHeatFlux, "only coupledHeatFlux takes a heat flux")
        p = self._problem
        p.coupled_q.x.array[self.dofs] = np.asarray(q, dtype=float).reshape(-1)
        p.coupled_q.x.scatter_forward()

    def set_wall_temperature(self, T: np.ndarray) -> None:
        """Set the wall temperature at the dofs (``coupledTemperature``)."""
        self._expect(CoupledTemperature, "only coupledTemperature takes a wall temperature")
        p = self._problem
        p.coupled_T_wall.x.array[self.dofs] = np.asarray(T, dtype=float).reshape(-1)
        p.coupled_T_wall.x.scatter_forward()


_COUPLED_THERMAL = (CoupledConduction, CoupledHeatFlux, CoupledTemperature)


# --------------------------------------------------------------------------------------------
# mechanical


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
        E, nu, alpha = mat.E, mat.nu, mat.alpha
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        plane_stress = gdim == 2 and settings.plane == "stress"
        if plane_stress:
            lam = 2 * lam * mu / (lam + 2 * mu)
            beta = E * alpha / (1 - nu)
        else:
            beta = (3 * lam + 2 * mu) * alpha
        self._lam, self._mu, self._beta, self._plane_stress = lam, mu, beta, plane_stress

        self.V = fem.functionspace(msh, ("Lagrange", settings.degree, (gdim,)))
        self.u = fem.Function(self.V, name="u")
        self.coupled_traction = fem.Function(self.V, name="traction_partner")
        thermal = region.thermal
        if thermal is not None and settings.thermal_strain:
            self.dT: Any = thermal.T - fem.Constant(msh, settings.T_ref)
        else:
            self.dT = fem.Constant(msh, 0.0)

        ds, dx = region.ds, region.dx
        n = ufl.FacetNormal(msh)
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        rho = fem.Constant(msh, mat.rho)
        gravity = np.zeros(gdim)
        gravity[: min(gdim, len(settings.gravity))] = settings.gravity[:gdim]
        g = fem.Constant(msh, gravity)

        loads = rho * ufl.dot(g, v) * dx + beta * self.dT * ufl.div(v) * dx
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
                for comp in bc.components:
                    i = "xyz".index(comp)
                    if i >= gdim:
                        raise ValueError(f"patch {name!r}: component {comp} on a {gdim}D mesh")
                    dofs = fem.locate_dofs_topological(self.V.sub(i), fdim, facets)
                    bcs.append(fem.dirichletbc(np.asarray(0.0), dofs, self.V.sub(i)))
            elif isinstance(bc, Traction):
                t = fem.Constant(msh, np.array(bc.value[:gdim], dtype=float))
                loads += ufl.dot(t, v) * ds(tag)
            elif isinstance(bc, Pressure):
                loads += -fem.Constant(msh, bc.p) * ufl.dot(n, v) * ds(tag)
            elif isinstance(bc, CoupledForce):
                # initial pressure as a traction at the patch dofs, replaced on receive
                dofs = fem.locate_dofs_topological(self.V, fdim, facets)
                normals = _dof_normals(region.mesh, name, self.V, dofs)
                values = self.coupled_traction.x.array.reshape(-1, gdim)
                values[dofs] = -bc.p * normals
                loads += ufl.dot(self.coupled_traction, v) * ds(tag)

        if settings.dynamic:
            a, L = self._dynamic_forms(u, v, rho, loads)
        else:
            a = ufl.inner(self.sigma(u), self.eps(v)) * dx
            L = loads
        iterative = settings.linear_solver == "iterative"
        self._problem: Optional[LinearProblem] = LinearProblem(
            a,
            L,
            bcs=bcs,
            u=self.u,
            petsc_options_prefix=f"nfm_mechanical_{next(_COUNTER)}_",
            petsc_options=_AMG if iterative else _LU,
        )
        if iterative:
            self._problem.A.setNearNullSpace(_rigid_body_modes(self.V))
        self._interfaces: dict[str, MechanicalInterface] = {}
        self._von_mises: Optional[fem.Function] = None
        # compiled now, not on a region's thread (see ThermalProblem)
        self._von_mises_expression()

    # constitutive law ------------------------------------------------------------------------

    @staticmethod
    def eps(u: Any) -> Any:
        return ufl.sym(ufl.grad(u))

    def sigma(self, u: Any) -> Any:
        """Mechanical stress (without the thermal part), in the mesh dimension."""
        e = self.eps(u)
        return self._lam * ufl.tr(e) * ufl.Identity(self.gdim) + 2 * self._mu * e

    def stress(self) -> Any:
        """The full 3x3 Cauchy stress of the current ``u`` and ``T`` (UFL expression)."""
        s = self.sigma(self.u) - self._beta * self.dT * ufl.Identity(self.gdim)
        if self.gdim == 3:
            return s
        if self._plane_stress:
            s_zz: Any = 0.0
        else:  # plane strain: eps_zz = 0
            s_zz = self._lam * ufl.tr(self.eps(self.u)) - self._beta * self.dT
        return ufl.as_matrix([[s[0, 0], s[0, 1], 0.0], [s[1, 0], s[1, 1], 0.0], [0.0, 0.0, s_zz]])

    def _von_mises_expression(self) -> None:
        """The von Mises stress's DG function and its compiled expression, once."""
        if self._von_mises is None:
            s = self.stress()
            dev = s - ufl.tr(s) / 3 * ufl.Identity(3)
            vm = ufl.sqrt(1.5 * ufl.inner(dev, dev))
            W = fem.functionspace(self.region.mesh.mesh, ("DG", max(self.settings.degree - 1, 0)))
            self._von_mises = fem.Function(W, name="von_mises")
            self._vm_expr = fem.Expression(vm, W.element.interpolation_points)

    def von_mises(self) -> fem.Function:
        """The von Mises stress, interpolated into DG of degree ``degree - 1``."""
        self._von_mises_expression()
        assert self._von_mises is not None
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
        c0 = 1 / (BETA * dt**2)
        a_new = c0 * (u - self.u_old - dt * self.v_old) - (1 - 2 * BETA) / (2 * BETA) * self.a_old
        inertia = rho * ufl.dot((1 - ALPHA_M) * a_new + ALPHA_M * self.a_old, v) * dx
        stiffness = (
            ufl.inner((1 - ALPHA_F) * self.sigma(u) + ALPHA_F * self.sigma(self.u_old), self.eps(v))
            * dx
        )
        form = inertia + stiffness - loads
        return ufl.lhs(form), ufl.rhs(form)

    def _update_kinematics(self) -> None:
        dt = float(self._dt.value)
        u, u0, v0, a0 = (f.x.array for f in (self.u, self.u_old, self.v_old, self.a_old))
        a1 = (u - u0 - dt * v0) / (BETA * dt**2) - (1 - 2 * BETA) / (2 * BETA) * a0
        self.acceleration.x.array[:] = a1
        self.velocity.x.array[:] = v0 + dt * ((1 - GAMMA) * a0 + GAMMA * a1)

    # stepping ---------------------------------------------------------------------------------

    def start_step(self) -> None:
        if self.settings.dynamic:
            self.u_old.x.array[:] = self.u.x.array
            self.v_old.x.array[:] = self.velocity.x.array
            self.a_old.x.array[:] = self.acceleration.x.array

    def solve(self, dt: Optional[float] = None) -> None:
        if self.settings.dynamic:
            self._dt.value = dt if dt is not None else self.settings.dt
        assert self._problem is not None, "the problem is closed"
        self._problem.solve()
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
    """Outward unit normals at the (block) dofs of ``patch``: area-weighted facet normals.

    The facets of every process add in (a dof on a partition boundary may lie on facets of
    another process only); ``dofs`` may include ghosts."""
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
    summed = la.vector(V.dofmap.index_map, 3)
    sums = summed.array.reshape(-1, 3)
    for nrm, fdofs in zip(normal, _facet_dofs(V, facets)):
        sums[fdofs] += nrm
    summed.scatter_reverse(la.InsertMode.add)
    summed.scatter_forward()
    result = np.array(sums[dofs])
    result /= np.linalg.norm(result, axis=1)[:, None]
    normals: np.ndarray = result[:, :gdim]
    return normals


class MechanicalInterface:
    """A ``coupledForce`` patch per node: the vector Lagrange nodes on the patch this process
    owns. It receives a traction (force per area, acting on the solid) and gives the
    displacement."""

    def __init__(self, problem: MechanicalProblem, patch: str) -> None:
        self._problem = problem
        self.patch = patch
        mesh = problem.region.mesh
        dofs = fem.locate_dofs_topological(problem.V, mesh.tdim - 1, mesh.facets(patch))
        self.dofs = dofs[dofs < problem.V.dofmap.index_map.size_local]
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
        if traction.shape[1] < gdim:
            raise ValueError(f"traction of dimension {traction.shape[1]} on a {gdim}D solid")
        # a 3D partner's traction on a 2D solid: its in-plane components
        values = self._problem.coupled_traction.x
        values.array.reshape(-1, gdim)[self.dofs] = traction[:, :gdim]
        values.scatter_forward()


# --------------------------------------------------------------------------------------------
# the region


class SolidRegion:
    """A solid region: the thermal and/or mechanical problem of a :class:`SolidCase`."""

    def __init__(
        self,
        case: SolidCase,
        mesh: Optional[SolidMesh] = None,
        comm: MPI.Comm = MPI.COMM_WORLD,
        case_dir: Optional[Path] = None,
    ) -> None:
        self.case = case
        self.comm = comm
        if mesh is None:
            spec = case.mesh
            if case_dir is not None and getattr(spec, "path", None) is not None:
                path = Path(spec.path)  # type: ignore[union-attr]
                if not path.is_absolute():
                    spec = spec.model_copy(update={"path": case_dir / path})
            mesh = create_mesh(spec, comm)
        self.mesh = mesh
        msh = mesh.mesh
        used = set(case.thermal.patches if case.thermal else ()) | set(
            case.mechanical.patches if case.mechanical else ()
        )
        if unknown := used - set(mesh.patches):
            raise ValueError(
                f"unknown patches {sorted(unknown)}; the mesh has {sorted(mesh.patches)}"
            )
        self.ds = ufl.Measure("ds", domain=msh, subdomain_data=mesh.facet_tags)
        self.dx = ufl.Measure("dx", domain=msh)
        self.thermal = ThermalProblem(self) if case.thermal else None
        self.mechanical = MechanicalProblem(self) if case.mechanical else None
        self.time = 0.0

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

    def run(self, writer: Optional["ResultWriter"] = None) -> SolidResult:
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
        steps = max(1, int(round(end / dt)))
        for _ in range(steps):
            self.start_step()
            self.time += dt
            self.solve(dt)
            if writer:
                writer.write(self.time)
        return self.result()

    def close(self) -> None:
        """Free the PETSc solvers and matrices now (the region and its problems reference each
        other, so without this their memory waits for Python's cycle collector)."""
        for problem in (self.thermal, self.mechanical):
            if problem is not None and problem._problem is not None:
                problem._problem.__del__()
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
        return _allreduce(_real(fem.assemble_scalar(fem.form(one * self.dx))), MPI.SUM, self.comm)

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
            values["T_mean"] = _allreduce(_real(integral), MPI.SUM, comm) / values["volume"]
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
        from dolfinx.io import VTXWriter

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
