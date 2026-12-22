"""How a temperature objective changes when the mesh nodes move, or the heat source or a prescribed
heat flux changes: :mod:`neofoam_fem.optimization.sensitivity` for steady heat conduction::

    value, gradient = objective_gradient(region.thermal, TemperatureNorm(patch="wall"))
    d_value_d_width = (gradient["nodes"] * d_nodes_d_width).sum()
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Union, cast

import numpy as np
import ufl
from dolfinx import fem, la
from mpi4py import MPI

from neofoam_fem.fields.bc import Convection, CoupledConduction, FixedTemperature, HeatFlux
from neofoam_fem.optimization.objectives import MeanTemperature, TemperatureNorm
from neofoam_fem.optimization.sensitivity import _integral, _node_derivative

if TYPE_CHECKING:
    from neofoam_fem.solid.thermal import ThermalProblem

__all__ = ["check", "objective_gradient", "objective_value"]

Objective = Union[MeanTemperature, TemperatureNorm]

#: FEniCS would choose the degree by the power, and so use hundreds of points per facet
_QUADRATURE = {"quadrature_degree": 10}


def objective_value(problem: ThermalProblem, objective: Objective) -> float:
    """The *objective* for the solved *problem*, without an adjoint solve."""
    return _functional(problem, objective)[0]


def objective_gradient(
    problem: ThermalProblem, objective: Objective
) -> tuple[float, dict[str, Any]]:
    """The *objective* for the solved *problem*, and its gradients:

    * ``nodes``: the change per metre a mesh node moves, a row per node in the order of the mesh
      file (of creation for a generated mesh) and a column per dimension;
    * ``source``: the change per W/m^3 of the uniform heat source;
    * ``heat_flux/<patch>``: the change per W/m^2 on each ``heatFlux`` patch.

    Each is complete on every process. Steady heat conduction without coupled patches only
    (:func:`check`).
    """
    check(problem, objective)
    region = problem.region
    value, functional = _functional(problem, objective)
    adjoint = _adjoint(problem, functional)
    residual = ufl.action(problem.L - ufl.action(problem.a, problem.T), adjoint)  # type: ignore[no-untyped-call]
    gradients: dict[str, Any] = {
        "nodes": _node_derivative(region, functional + residual),
        "source": _integral(region, adjoint * region.dx),
    }
    for patch, bc in problem.settings.patches.items():
        if isinstance(bc, HeatFlux):
            ds = region.ds(region.mesh.tag(patch))
            gradients[f"heat_flux/{patch}"] = _integral(region, adjoint * ds)
    return value, gradients


def _functional(problem: ThermalProblem, objective: Objective) -> tuple[float, Any]:
    """The value, and a form whose first variation is that of the value."""
    region = problem.region
    one = fem.Constant(region.mesh.mesh, 1.0)
    if isinstance(objective, MeanTemperature):
        total, size = problem.T * region.dx, one * region.dx
        volume = _integral(region, size)
        value = _integral(region, total) / volume
        return value, _scaled(region, 1 / volume, total) - _scaled(region, value / volume, size)
    ds = region.ds(region.mesh.tag(objective.patch), metadata=_QUADRATURE)
    # relative to the highest temperature: its power would overflow
    largest = region.comm.allreduce(float(np.max(problem.T.x.array)), op=MPI.MAX)
    power, size = (problem.T / largest) ** objective.power * ds, one * ds
    integral, area = _integral(region, power), _integral(region, size)
    value = largest * (integral / area) ** (1 / objective.power)
    # the first variation of the value follows from those of its two integrals
    scale = value / objective.power
    return value, _scaled(region, scale / integral, power) - _scaled(region, scale / area, size)


def _scaled(region: Any, factor: float, form: Any) -> Any:
    return fem.Constant(region.mesh.mesh, factor) * form


def check(problem: ThermalProblem, objective: Objective) -> None:
    """Raise if the gradient of *problem* would be wrong or does not exist."""
    patches = problem.settings.patches
    if problem.settings.transient:
        raise ValueError("a temperature gradient needs steady heat conduction")
    if any(isinstance(bc, CoupledConduction) for bc in patches.values()):
        raise ValueError("a temperature gradient does not support a coupledConduction patch")
    if not any(
        isinstance(bc, FixedTemperature) or (isinstance(bc, (Convection, HeatFlux)) and bc.h > 0)
        for bc in patches.values()
    ):
        raise ValueError("a temperature gradient needs a fixed temperature or a convection patch")
    if isinstance(objective, TemperatureNorm):
        problem.region.mesh.tag(objective.patch)


def _adjoint(problem: ThermalProblem, functional: Any) -> fem.Function:
    """The adjoint temperature of *functional*, with the matrix and the solver of the solve."""
    solved = problem._problem
    adjoint, load = fem.Function(problem.V), fem.Function(problem.V)
    derivative = ufl.derivative(functional, problem.T, ufl.TestFunction(problem.V))  # type: ignore[no-untyped-call]
    fem.assemble_vector(load.x.array, fem.form(derivative))
    load.x.scatter_reverse(la.InsertMode.add)
    for fixed in solved.bcs:  # a fixed temperature does not change with the design
        fixed.set(load.x.array, alpha=0.0)
    # the operator is symmetric, so the adjoint problem has the same matrix
    solved.solver.solve(load.x.petsc_vec, adjoint.x.petsc_vec)
    if cast(int, solved.solver.getConvergedReason()) < 0:
        raise RuntimeError("the linear solve of the temperature adjoint did not converge")
    adjoint.x.scatter_forward()
    return adjoint
