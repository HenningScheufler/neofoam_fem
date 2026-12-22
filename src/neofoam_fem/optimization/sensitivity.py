"""How an objective changes when the mesh nodes move or the density per cell changes.

FEniCS differentiates the weak form with respect to the displacement, the mesh coordinates and
the density (UFL's automatic differentiation); the adjoint method then needs one more linear
solve, however many nodes or design variables there are. Multiply the gradient by the nodes'
movement per design variable for the derivative with respect to that variable::

    value, gradient = objective_gradient(region.mechanical, StressNorm(patch="hole"))
    d_value_d_width = (gradient["nodes"] * d_nodes_d_width).sum()
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import ufl
from dolfinx import fem, la
from mpi4py import MPI

from neofoam_fem.fields.bc import CoupledForce, Displacement
from neofoam_fem.optimization.objectives import Compliance, StressNorm, VolumeFraction

if TYPE_CHECKING:
    from neofoam_fem.solid.mechanical import MechanicalProblem
    from neofoam_fem.solid.region import SolidRegion

__all__ = ["check", "objective_gradient", "objective_value"]

Objective = Union[StressNorm, Compliance, VolumeFraction]

#: FEniCS would choose the degree by the power, and so use hundreds of points per facet
_QUADRATURE = {"quadrature_degree": 10}


def objective_value(problem: MechanicalProblem, objective: Objective) -> float:
    """The *objective* for the solved *problem*, without an adjoint solve."""
    return _functional(problem, objective)[0]


def objective_gradient(
    problem: MechanicalProblem, objective: Objective
) -> tuple[float, dict[str, np.ndarray]]:
    """The *objective* for the solved *problem*, and its gradients:

    * ``nodes``: the change per metre a mesh node moves, a row per node in the order of the mesh
      file (of creation for a generated mesh) and a column per dimension. Left out with a density
      filter, whose weights change with the nodes too;
    * ``density``: the change per unit of each value in the density file, in the file's order.

    Each is complete on every process. Static, mechanical problems without contact only
    (:func:`check`).
    """
    check(problem, objective)
    value, functional = _functional(problem, objective)
    if problem.u in functional.coefficients():
        adjoint = (
            problem.u if _is_self_adjoint(problem, objective) else _adjoint(problem, functional)
        )
        functional += ufl.action(problem.L - ufl.action(problem.a, problem.u), adjoint)  # type: ignore[no-untyped-call]
    gradients = {}
    density, settings = problem.density, problem.settings.density
    if density is not None:
        gradients["density"] = density.derivative(functional)
    if settings is None or settings.filter_radius == 0.0:
        gradients["nodes"] = _node_derivative(problem.region, functional)
    return value, gradients


def _functional(problem: MechanicalProblem, objective: Objective) -> tuple[float, Any]:
    """The value, and a form whose first variation is that of the value."""
    if isinstance(objective, StressNorm):
        return _stress_norm(problem, objective)
    if isinstance(objective, Compliance):
        work = ufl.action(problem.L, problem.u)  # type: ignore[no-untyped-call]
        return _integral(problem.region, work), work
    return _volume_fraction(problem)


def _volume_fraction(problem: MechanicalProblem) -> tuple[float, Any]:
    assert problem.density is not None  # see check
    region = problem.region
    used = problem.density.filtered * region.dx
    size = fem.Constant(region.mesh.mesh, 1.0) * region.dx
    total = _integral(region, size)
    value = _integral(region, used) / total
    share = fem.Constant(region.mesh.mesh, 1 / total) * used
    return value, share - fem.Constant(region.mesh.mesh, value / total) * size


def _stress_norm(problem: MechanicalProblem, objective: StressNorm) -> tuple[float, Any]:
    """The norm, and a form whose first variation is that of the norm."""
    region = problem.region
    ds = region.ds(region.mesh.tag(objective.patch), metadata=_QUADRATURE)
    stress = problem.stress()
    deviator = stress - ufl.tr(stress) / 3 * ufl.Identity(3)  # type: ignore[no-untyped-call]
    # Squared von Mises stress.
    squared = 1.5 * ufl.inner(deviator, deviator)  # type: ignore[no-untyped-call]
    # relative to the largest stress: its power would overflow
    largest = region.comm.allreduce(float(np.max(problem.von_mises().x.array)), op=MPI.MAX)
    power = (squared / largest**2) ** (objective.power / 2) * ds
    size = fem.Constant(region.mesh.mesh, 1.0) * ds
    total, area = _integral(region, power), _integral(region, size)
    value = largest * (total / area) ** (1 / objective.power)
    # the first variation of the value follows from those of its two integrals
    scale = value / objective.power
    norm = fem.Constant(region.mesh.mesh, scale / total) * power
    norm -= fem.Constant(region.mesh.mesh, scale / area) * size
    return value, norm


def check(problem: Optional[MechanicalProblem], objective: Objective) -> None:
    """Raise if the gradient of *problem* would be wrong, as it leaves out part of the model."""
    if problem is None:
        raise ValueError("a gradient needs a mechanical problem")
    region, settings = problem.region, problem.settings
    unsupported = {
        "contact": bool(settings.contact),
        "dynamics": settings.dynamic,
        "a thermal problem": region.thermal is not None,
        "a coupled force": any(isinstance(bc, CoupledForce) for bc in settings.patches.values()),
    }
    if found := [name for name, present in unsupported.items() if present]:
        raise ValueError(f"a gradient does not support {' and '.join(found)}")
    if isinstance(objective, StressNorm):
        region.mesh.tag(objective.patch)
    if isinstance(objective, VolumeFraction) and problem.density is None:
        raise ValueError("volume_fraction needs a density in solid.yaml")


def _integral(region: SolidRegion, form: Any) -> float:
    return float(region.comm.allreduce(fem.assemble_scalar(fem.form(form))))


def _is_self_adjoint(problem: MechanicalProblem, objective: Objective) -> bool:
    """Whether the displacement is its own adjoint: the work of the loads, with all supports at
    zero. It saves the adjoint solve."""
    supports = problem.settings.patches.values()
    return isinstance(objective, Compliance) and not any(
        isinstance(support, Displacement) for support in supports
    )


def _adjoint(problem: MechanicalProblem, functional: Any) -> fem.Function:
    """The adjoint displacement of *functional*, with the stiffness and the solver of the solve."""
    solved = problem._problem
    assert solved is not None  # only contact problems have none
    adjoint = fem.Function(problem.V)
    load = fem.Function(problem.V)
    derivative = ufl.derivative(functional, problem.u, ufl.TestFunction(problem.V))  # type: ignore[no-untyped-call]
    fem.assemble_vector(load.x.array, fem.form(derivative))
    load.x.scatter_reverse(la.InsertMode.add)
    for support in problem.bcs:  # a supported displacement does not change with the shape
        support.set(load.x.array, alpha=0.0)
    # the stiffness is symmetric, so the adjoint problem has the same matrix
    solved.solver.solve(load.x.petsc_vec, adjoint.x.petsc_vec)
    adjoint.x.scatter_forward()
    return adjoint


def _node_derivative(region: SolidRegion, functional: Any) -> np.ndarray:
    """The derivative of *functional* with respect to the mesh nodes, in the mesh file's order."""
    mesh = region.mesh.mesh
    domain = mesh.ufl_domain()
    assert domain is not None
    nodes = fem.functionspace(mesh, domain.ufl_coordinate_element())  # type: ignore[no-untyped-call]
    movement = ufl.TestFunction(nodes)  # type: ignore[no-untyped-call]
    derivative = ufl.derivative(functional, ufl.SpatialCoordinate(mesh), movement)  # type: ignore[no-untyped-call]
    values = fem.assemble_vector(fem.form(derivative)).array.reshape(-1, mesh.geometry.dim)
    in_file = np.empty(len(values), dtype=np.int64)
    in_file[nodes.dofmap.list] = mesh.geometry.input_global_indices[mesh.geometry.dofmap]
    # a node of the file that no cell uses keeps a zero row
    n_nodes = region.comm.allreduce(int(in_file.max()), op=MPI.MAX) + 1
    gradient = np.zeros((n_nodes, mesh.geometry.dim))
    gradient[in_file] = values  # the share of this process's cells, also for a node of another's
    return region.comm.allreduce(gradient)  # type: ignore[no-any-return]
