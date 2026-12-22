"""Time steps that differ between the phases of a run, such as braking and cooling.

``timeSteps`` of ``system/controlDict.yaml`` lists the phases. They repeat until ``endTime``, and
every phase starts and ends on a step::

    timeSteps:
      - {duration: 4.0, deltaT: 0.25}
      - {duration: 56.0, deltaT: 4.0}
"""

import math
from itertools import cycle

from neofoam_fem.io.base import Io, Var

__all__ = ["TimePhase", "next_step"]


class TimePhase(Io):
    duration: float = Var(1.0, 1e-9, 1e9, "s", "length of the phase")
    deltaT: float = Var(1.0, 1e-9, 1e9, "s", "longest time step in the phase")


def next_step(phases: list[TimePhase], time: float, end: float) -> float:
    """The step from ``time`` (both since the start of the run): the phase's ``deltaT``, made
    shorter where needed so that whole steps reach the end of the phase or of the run."""
    total = sum(phase.duration for phase in phases)
    phase_end = time // total * total
    for phase in cycle(phases):
        phase_end += phase.duration
        if time < phase_end - 1e-6 * phase.deltaT:  # round-off of the added steps
            break
    left = min(phase_end, end) - time
    if left <= 1e-6 * phase.deltaT:  # the run is over
        return phase.deltaT
    return left / math.ceil(left / phase.deltaT - 1e-6)
