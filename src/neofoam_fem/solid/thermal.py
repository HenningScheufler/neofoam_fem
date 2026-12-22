"""Heat conduction on the mesh of a :class:`~neofoam_fem.solid.region.SolidRegion`.

``T`` is Lagrange of ``degree``; backward Euler or steady::

    rho cp (T - T_old)/dt - div(k grad T) = Q
    fixedTemperature: T = T_w;  convection: k dT/dn = h (T_inf - T)
    heatFlux: k dT/dn = q(t) + h (T_inf - T)
    coupledConduction: k dT/dn = h_p (T_sink_p - T)       (per-vertex h_p, T_sink_p)

Units are SI, temperatures in kelvin. Heat fluxes are positive into the solid.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from neofoam_fem.fields.bc import Convection, CoupledConduction, FixedTemperature, HeatFlux
from neofoam_fem.linear_solvers.fem import linear_problem
from neofoam_fem.linear_solvers.petsc.fem import LU
from neofoam_fem.mesh.geometry import facet_dofs, patch_surface, wall_distance
from neofoam_fem.mesh.mapping import SurfaceMesh

if TYPE_CHECKING:
    from neofoam_fem.solid.region import SolidRegion

__all__ = ["ThermalInterface", "ThermalProblem"]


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
        self.a, self.L = a, L
        self._problem = linear_problem(
            a,
            L,
            bcs,
            self.T,
            "thermal",
            LU | settings.petsc_options,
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
        return float(self.region.comm.allreduce(float(cast(float, local)), op=MPI.SUM))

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
        delta = wall_distance(mesh.mesh, facets)
        total = np.zeros(len(problem.T.x.array))
        count = np.zeros_like(total)
        for d, dofs in zip(delta, facet_dofs(problem.V, facets)):
            total[dofs] += d
            count[dofs] += 1
        self._h = problem.k / (total[self.dofs] / count[self.dofs])

    def coordinates(self) -> np.ndarray:
        return np.ascontiguousarray(self._coordinates)

    def surface(self) -> SurfaceMesh:
        """The patch as a surface mesh over :meth:`coordinates` (degree 1)."""
        p = self._problem
        return patch_surface(p.V, p.region.mesh, self.patch, self.dofs, p.settings.degree)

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
