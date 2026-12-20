"""How a stress on a patch changes when the mesh nodes move: the shape gradient.

FEniCS differentiates the weak form with respect to the displacement and the mesh coordinates
(UFL's automatic differentiation); the adjoint method then needs one more linear solve, however
many nodes or design variables there are. Multiply the gradient by the nodes' movement per
design variable for the derivative with respect to that variable::

    value, gradient = stress_norm_gradient(region.mechanical, StressNorm(patch="hole"))
    d_value_d_width = (gradient * d_nodes_d_width).sum()
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import ufl
from dolfinx import fem

from neofoam_fem.io import CoupledForce, StressNorm

if TYPE_CHECKING:
    from neofoam_fem.solid import MechanicalProblem, SolidRegion

__all__ = ["check", "stress_norm", "stress_norm_gradient"]

#: FEniCS would choose the degree by the power, and so use hundreds of points per facet
_QUADRATURE = {"quadrature_degree": 10}


def stress_norm(problem: MechanicalProblem, objective: StressNorm) -> float:
    """The norm of *objective* for the solved *problem*, without the adjoint solve."""
    return _stress_norm(problem, objective)[0]


def stress_norm_gradient(
    problem: MechanicalProblem, objective: StressNorm
) -> tuple[float, np.ndarray]:
    """The norm of *objective* for the solved *problem*, and its shape gradient.

    The gradient has a row per mesh node, in the order of the mesh file (of creation for a
    generated mesh), and a column per dimension: the change of the norm per metre the node
    moves. Serial, static, mechanical problems without contact only (:func:`check`).
    """
    check(problem)
    value, norm = _stress_norm(problem, objective)
    adjoint = _adjoint(problem, norm)
    residual = ufl.action(problem.L - ufl.action(problem.a, problem.u), adjoint)
    return value, _node_derivative(problem.region, norm + residual)


def _stress_norm(problem: MechanicalProblem, objective: StressNorm) -> tuple[float, Any]:
    """The norm, and a form whose first variation is that of the norm."""
    region = problem.region
    ds = region.ds(region.mesh.tag(objective.patch), metadata=_QUADRATURE)
    stress = problem.stress()
    deviator = stress - ufl.tr(stress) / 3 * ufl.Identity(3)
    squared = 1.5 * ufl.inner(deviator, deviator)  # of the von Mises stress
    # relative to the largest stress: its power would overflow
    largest = float(np.max(problem.von_mises().x.array))
    power = (squared / largest**2) ** (objective.power / 2) * ds
    size = fem.Constant(region.mesh.mesh, 1.0) * ds
    total, area = _integral(power), _integral(size)
    value = largest * (total / area) ** (1 / objective.power)
    # the first variation of the value follows from those of its two integrals
    scale = value / objective.power
    norm = fem.Constant(region.mesh.mesh, scale / total) * power
    norm -= fem.Constant(region.mesh.mesh, scale / area) * size
    return value, norm


def check(problem: Optional[MechanicalProblem]) -> None:
    """Raise if the gradient of *problem* would be wrong, as it leaves out part of the model."""
    if problem is None:
        raise ValueError("the shape gradient needs a mechanical problem")
    region, settings = problem.region, problem.settings
    unsupported = {
        "several processes": region.comm.size > 1,
        "contact": bool(settings.contact),
        "dynamics": settings.dynamic,
        "a thermal problem": region.thermal is not None,
        "a coupled force": any(isinstance(bc, CoupledForce) for bc in settings.patches.values()),
    }
    if found := [name for name, present in unsupported.items() if present]:
        raise ValueError(f"the shape gradient does not support {' and '.join(found)}")


def _integral(form: Any) -> float:
    return float(fem.assemble_scalar(fem.form(form)))


def _adjoint(problem: MechanicalProblem, functional: Any) -> fem.Function:
    """The adjoint displacement of *functional*, with the factorised stiffness of the solve."""
    solved = problem._problem
    assert solved is not None  # only contact problems have none
    adjoint = fem.Function(problem.V)
    load = fem.Function(problem.V)
    derivative = ufl.derivative(functional, problem.u, ufl.TestFunction(problem.V))
    fem.assemble_vector(load.x.array, fem.form(derivative))
    for support in problem.bcs:  # a supported displacement does not change with the shape
        support.set(load.x.array, alpha=0.0)
    # the stiffness is symmetric, so the adjoint problem has the same matrix
    solved.solver.solve(load.x.petsc_vec, adjoint.x.petsc_vec)
    adjoint.x.scatter_forward()
    return adjoint


def _node_derivative(region: SolidRegion, functional: Any) -> np.ndarray:
    """The derivative of *functional* with respect to the mesh nodes, in the mesh file's order."""
    mesh = region.mesh.mesh
    nodes = fem.functionspace(mesh, mesh.ufl_domain().ufl_coordinate_element())
    movement = ufl.TestFunction(nodes)
    derivative = ufl.derivative(functional, ufl.SpatialCoordinate(mesh), movement)
    values = fem.assemble_vector(fem.form(derivative)).array.reshape(-1, mesh.geometry.dim)
    in_file = np.empty(len(values), dtype=np.int64)
    in_file[nodes.dofmap.list] = mesh.geometry.input_global_indices[mesh.geometry.dofmap]
    # a node of the file that no cell uses keeps a zero row
    gradient = np.zeros((in_file.max() + 1, mesh.geometry.dim))
    gradient[in_file] = values
    return gradient
