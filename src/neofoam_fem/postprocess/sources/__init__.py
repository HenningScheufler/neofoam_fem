"""The solid sources; importing this package registers them with NeoFOAM."""

from .fields import SolidField, SolidPatch
from .forces import SolidContact, SolidReaction
from .objectives import SolidObjective
from .surfaces import SolidSurface

__all__ = [
    "SolidContact",
    "SolidField",
    "SolidObjective",
    "SolidPatch",
    "SolidReaction",
    "SolidSurface",
]
