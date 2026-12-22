"""FEniCSx (dolfinx) solid region for NeoFOAM: heat conduction and linear thermoelasticity,
coupled to NeoFOAM fluid regions through the multiphysics stack's coupling hooks.

Nothing heavy is imported here: neofoam imports this package's plugin module on every
command, and :mod:`neofoam_fem.io.base` / :mod:`neofoam_fem.mesh.mapping` work without
dolfinx. The solver lives in :mod:`neofoam_fem.solid.region`, the NeoFOAM region solver in
:mod:`neofoam_fem.region`, the GEMSEO wrapper in :mod:`neofoam_fem.optimization.discipline`.
"""

__version__ = "0.1.0"
