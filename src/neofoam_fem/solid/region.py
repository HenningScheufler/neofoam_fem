"""The dolfinx solid region: heat conduction and linear thermoelasticity on a
:class:`~neofoam_fem.mesh.solid_mesh.SolidMesh`.

    case = SolidCase(mesh=Box(...), thermal=ThermalSettings(...), mechanical=...)
    solid = SolidRegion(case)
    result = solid.run()             # steady (or a standalone transient run) -> SolidResult

A coupled run (NeoFOAM's ``multiRun`` via :mod:`neofoam_fem.solver.elasticSolid`) drives the same
object step by step: ``start_step()`` once per time step, ``solve(dt)`` once per coupling
iteration (it re-solves from the same old state, so it may repeat), and the coupling views
``thermal_interface(patch)`` / ``mechanical_interface(patch)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol, cast

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from neofoam_fem.algorithms.time_steps import TimePhase, next_step
from neofoam_fem.linear_solvers import FemNumerics
from neofoam_fem.mesh.configs import GmshFile
from neofoam_fem.mesh.solid_mesh import SolidMesh, create_mesh
from neofoam_fem.solid.configs import SolidCase, SolidResult
from neofoam_fem.solid.mechanical import MechanicalInterface, MechanicalProblem
from neofoam_fem.solid.thermal import ThermalInterface, ThermalProblem

__all__ = ["SolidRegion"]


def _allreduce(value: float, op: Any, comm: MPI.Comm) -> float:
    return float(comm.allreduce(value, op=op))


def _local_max(array: np.ndarray, default: float = -np.inf) -> float:
    return float(np.max(array)) if array.size else default


def _local_min(array: np.ndarray, default: float = np.inf) -> float:
    return float(np.min(array)) if array.size else default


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
