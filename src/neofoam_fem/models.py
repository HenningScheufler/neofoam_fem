"""The family of optional models of ``solidFEM``, each switched on by its own case file.

A model registers itself and declares its config; the solver then finds, builds and steps it
without naming it::

    mine = ModelSpec("mine").register_with(solidFEMModel)
    mine.config(MineConfig)
"""

from pathlib import Path
from typing import Optional

from neofoam.core.plugin_system import PluginSystem
from neofoam.framework.model import ModelRuntime, ModelSpec
from pydantic import BaseModel

__all__ = ["solidFEMModel"]


class SolidModelFamily(BaseModel):
    """Plugin interface of the solver's optional models."""

    @classmethod
    def all_specs(cls) -> list[ModelSpec]:
        """Every registered model, whether or not a case uses it (NeoFOAM lists their configs)."""
        registry = PluginSystem.get_registered(cls.__name__)
        plugins = registry.plugin_registry if registry else []
        return [plugin.get_model_instance(plugin) for plugin in plugins]

    @classmethod
    def detect_models(
        cls, case_dir: Optional[Path] = None, mesh_region: str = "region0"
    ) -> list[ModelRuntime]:
        """The models the files of *mesh_region* switch on, with their configs loaded."""
        directory = case_dir or Path(".")
        return [
            spec.instantiate(case_dir=directory, mesh_region=mesh_region)
            for spec in cls.all_specs()
            if spec.run_detect(directory, mesh_region)
        ]


@PluginSystem.register(discriminator_variable="model", discriminator="model_type")
class solidFEMModel(SolidModelFamily):
    """Load optional elasticity models, including adjoint and refinement."""
