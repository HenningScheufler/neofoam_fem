from neofoam.core.plugin_system import PluginSystem

from neofoam_fem.models import SolidModelFamily


@PluginSystem.register(discriminator_variable="model", discriminator="model_type")
class thermalSolidModel(SolidModelFamily):
    """Optional model family for thermalSolid."""
