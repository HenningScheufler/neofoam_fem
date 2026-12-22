"""The staged initialisation: the time loop, the solid model, its fields and the tables."""

from pathlib import Path
from typing import Any, Optional, cast

from neofoam.algorithms.solution_loop.solution_loop import solutionLoop
from neofoam.framework.initialization import (
    InitializerBuilder,
    InitStep,
    LoadResult,
    StagedInitRunner,
    StagedInitSpec,
    field,
)
from neofoam.framework.initialization import model as init_model
from neofoam.framework.model import ModelRuntime
from neofoam.postprocess import postProcess

from neofoam_fem.postprocess import write_on_first_process
from neofoam_fem.solver.elasticSolid.configs import ControlDictConfig, load_config
from neofoam_fem.solver.elasticSolid.models import SolidModel
from neofoam_fem.solver.elasticSolid.solver_spec import elasticSolid


def create_fields(region: Optional[str] = None) -> StagedInitRunner:
    """Load case settings and build the solid model and its active fields."""
    spec_builder = StagedInitSpec.build(elasticSolid.name)
    case_dir = Path(".")

    @spec_builder.load  # type: ignore[misc]
    def load() -> LoadResult:
        from mpi4py import MPI  # only where a case runs: it starts MPI  # noqa: PLC0415

        loop = ModelRuntime(
            spec=solutionLoop,
            name="solutionLoop_main",
            config=ControlDictConfig.load(case_dir=case_dir),
        )
        # the region's tables (system/<region>/postProcess.yaml), stepped last
        post = postProcess.instantiate(case_dir, "main", mesh_region=region or "region0")
        write_on_first_process(post.config, MPI.COMM_WORLD)
        return LoadResult(
            core_models=[loop, load_config(case_dir, region), post],
            optional_models=elasticSolid.detect_optional_models(case_dir, region or "region0"),
        )

    @spec_builder.build  # type: ignore[misc]
    def build_lazy(core_models: list[Any], optional_models: list[Any]) -> list[InitStep]:
        loop, case, post = core_models

        def create_solid(_ctx: dict[str, Any]) -> Any:
            return SolidModel(case, case_dir, region)

        builder = InitializerBuilder()
        builder.add_core_models([("solution_loop_model", loop), ("post_process_model", post)])
        builder.add(
            init_model("solutionLoop", lambda _ctx: loop, depends_on=["models.solution_loop"])
        )
        builder.add(init_model("solid", create_solid))
        # the fields are the dof arrays: multiRun's summary takes np.asarray of a region's
        # fields, which never returns for a dolfinx Function
        if case.thermal is not None:
            builder.add(
                field(
                    "T",
                    lambda ctx: ctx["models.solid"].region.thermal.T.x.array,
                    depends_on=["models.solid"],
                )
            )
        if case.mechanical is not None:
            builder.add(
                field(
                    "D",
                    lambda ctx: ctx["models.solid"].region.mechanical.u.x.array,
                    depends_on=["models.solid"],
                )
            )
        builder.add_optional_models(optional_models)
        for optional in optional_models:
            builder.add_model(optional.spec.name, optional)
        return cast(list[InitStep], builder.build())

    return StagedInitRunner(spec_builder.finalize(), region=region)
