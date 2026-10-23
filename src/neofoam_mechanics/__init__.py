"""FEniCSx (dolfinx) solid region for NeoFOAM: heat conduction and linear thermoelasticity,
coupled to NeoFOAM fluid regions through the multiphysics stack's coupling hooks.

Nothing heavy is imported here: neofoam imports this package's plugin module on every
command, and :mod:`neofoam_mechanics.io` / :mod:`neofoam_mechanics.mapping` work without
dolfinx. The solver lives in :mod:`neofoam_mechanics.solid`, the NeoFOAM region solver in
:mod:`neofoam_mechanics.region`, the GEMSEO wrapper in :mod:`neofoam_mechanics.discipline`.
"""

__version__ = "0.1.0"
