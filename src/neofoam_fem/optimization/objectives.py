"""The scalar objectives with a gradient (:mod:`neofoam_fem.optimization.sensitivity`)."""

from neofoam_fem.io.base import Io, Var

__all__ = [
    "Compliance",
    "StressNorm",
    "VolumeFraction",
]


class StressNorm(Io):
    """A smooth measure of the highest von Mises stress on ``patch``: its mean of power ``power``,
    ``(integral of von_mises^power / size of the patch)^(1 / power)``.

    It lies below the highest stress and tends to it with a growing power. Unlike the highest
    stress it has a derivative, so an optimisation with gradients can use it."""

    patch: str
    power: float = Var(40.0, 2.0, 200.0, "-", "the higher, the closer to the highest stress")


class Compliance(Io):
    """The work of the loads on the displacement [J, per metre of thickness in 2D]: twice the
    strain energy, so the lower, the stiffer."""


class VolumeFraction(Io):
    """The filtered density averaged over the volume: the share of the material used."""
