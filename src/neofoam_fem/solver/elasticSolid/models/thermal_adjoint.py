"""Steady heat-conduction adjoint for the volume-mean temperature."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from neofoam.framework.annotations import Model
from neofoam.framework.context import Context
from neofoam.framework.initialization import InitStep
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelSpec
from neofoam.io import YAML, BaseConfig, IOStrategy, region_file
from pydantic import Field

from neofoam_fem.fields.bc import Convection, CoupledConduction, FixedTemperature, HeatFlux
from neofoam_fem.io.case_config import read_yaml
from neofoam_fem.solver.elasticSolid.models.elasticSolidModel import elasticSolidModel
from neofoam_fem.solver.elasticSolid.models.solid import SolidModel

if TYPE_CHECKING:
    from neofoam_fem.solid.thermal import ThermalProblem

CONFIG_FILE = "system/adjoint.yaml"


@IOStrategy(YAML(CONFIG_FILE))
class ThermalAdjointConfig(BaseConfig):  # type: ignore[misc]
    """Request the mean temperature and derivatives for the source and selected fluxes."""

    objective: Literal["mean_temperature"] = "mean_temperature"
    heat_flux_patches: list[str] = Field(default_factory=list)


class ThermalGradients:
    def __init__(self, problem: "ThermalProblem | None", config: ThermalAdjointConfig) -> None:
        if problem is None:
            raise ValueError("the thermal adjoint needs a heat-conduction problem")
        settings = problem.settings
        patches = settings.patches
        if settings.transient or any(isinstance(bc, CoupledConduction) for bc in patches.values()):
            raise ValueError("the thermal adjoint requires steady, uncoupled heat conduction")
        if not any(
            isinstance(bc, FixedTemperature)
            or (isinstance(bc, (Convection, HeatFlux)) and bc.h > 0)
            for bc in patches.values()
        ):
            raise ValueError("the thermal adjoint needs a temperature or convection reference")
        names = config.heat_flux_patches
        if len(set(names)) != len(names):
            raise ValueError("thermal adjoint heat_flux_patches must be unique")
        for patch in names:
            if not isinstance(patches.get(patch), HeatFlux):
                raise ValueError(f"thermal adjoint patch {patch!r} must prescribe heatFlux")
        self.problem = problem
        self.patches = names

    def compute(self) -> tuple[float, dict[str, float]]:
        from dolfinx import fem, la  # noqa: PLC0415
        from ufl import TestFunction  # noqa: PLC0415

        problem = self.problem
        region = problem.region
        volume = region.volume()
        test = TestFunction(problem.V)  # type: ignore[no-untyped-call]
        load = fem.Function(problem.V)
        dual = fem.Function(problem.V)
        fem.assemble_vector(load.x.array, fem.form(test / volume * region.dx))
        load.x.scatter_reverse(la.InsertMode.add)
        solved = problem._problem
        for support in solved.bcs:
            support.set(load.x.array, alpha=0.0)
        # With homogeneous essential conditions the eliminated heat operator is symmetric.
        solved.solver.solve(load.x.petsc_vec, dual.x.petsc_vec)
        if cast(int, solved.solver.getConvergedReason()) < 0:
            raise RuntimeError("thermal adjoint linear solve did not converge")
        dual.x.scatter_forward()

        derivatives = {"source": _integral(problem, dual * region.dx)}
        for patch in self.patches:
            derivatives[f"heat_flux/{patch}"] = _integral(
                problem, dual * region.ds(region.mesh.tag(patch))
            )
        return _integral(problem, problem.T * region.dx) / volume, derivatives


def _integral(problem: "ThermalProblem", form: object) -> float:
    from dolfinx import fem  # noqa: PLC0415
    from mpi4py import MPI  # noqa: PLC0415
    from ufl import Form  # noqa: PLC0415

    local = fem.assemble_scalar(fem.form(cast(Form, form)))
    return float(problem.region.comm.allreduce(local, op=MPI.SUM))


thermal_adjoint = ModelSpec("thermalAdjoint").register_with(elasticSolidModel)
thermal_adjoint.config(ThermalAdjointConfig)


@thermal_adjoint.detect  # type: ignore[misc]
def detect(case_dir: Path, mesh_region: str = "region0") -> bool:
    path = case_dir / Path(region_file(CONFIG_FILE, mesh_region))
    return path.is_file() and "gradients" not in read_yaml(path)


@thermal_adjoint.load  # type: ignore[misc]
def load(case_dir: Path, _instance_id: str, mesh_region: str = "region0") -> ThermalAdjointConfig:
    return cast(
        ThermalAdjointConfig, ThermalAdjointConfig.load(case_dir=case_dir, mesh_region=mesh_region)
    )


@thermal_adjoint.build  # type: ignore[misc]
def build(config: ThermalAdjointConfig) -> list[InitStep]:
    return [
        init_model(
            "thermal_gradients",
            lambda ctx: ThermalGradients(ctx["models.solid"].region.thermal, config),
            depends_on=["models.solid"],
        )
    ]


@thermal_adjoint.operation(depends_on=["solve_solid"], before=["write_output"])  # type: ignore[misc]
def solve_thermal_adjoint(
    ctx: Context, solid: Model[SolidModel], thermal_gradients: Model[ThermalGradients]
) -> None:
    if ctx.time.write_time:
        value, gradients = thermal_gradients.compute()
        if solid.region.comm.rank == 0:
            path = solid.results / "gradients" / "mean_temperature.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, value=value, **gradients)
