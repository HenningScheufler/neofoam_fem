"""The state handler of ``dolfinx.fem.Function`` for NeoFOAM's coupling iteration state.

Importing this module (:mod:`neofoam_mechanics.region` does) registers the handler, so a
region can declare its functions; a neofoam without ``iteration_state`` (before
``feat/coupling-state``) gets nothing registered. The solid declares nothing: its solves
start from ``T_old`` (dynamic mechanics: ``u_old``, ``v_old``, ``a_old``), set once per time
step in ``start_step`` (``first``), so a repeated pass is idempotent. A region whose solve
changes its state in place declares it after binding its ports, in its initializer::

    thermal = ctx.models["solid"].region.thermal
    coupling(ctx).iteration_state.declare(T=thermal.T)
"""

import numpy as np
from dolfinx import fem

try:
    from neofoam.framework.coupling import register_state_handler
except ImportError:  # neofoam before feat/coupling-state: nothing restores a coupling pass
    register_state_handler = None  # type: ignore[assignment]

__all__ = ["restore_function", "save_function"]


def save_function(function: fem.Function) -> np.ndarray:
    """A copy of the dof values of ``function``, ghosts included.

    The ``save`` of the handler; use :func:`restore_function` to put it back. Example::

        saved = save_function(T)
    """
    return function.x.array.copy()


def restore_function(function: fem.Function, saved: np.ndarray) -> None:
    """Write ``saved`` back into ``function`` in place and update its ghosts.

    The ``restore`` of the handler: ``function`` keeps its array, so forms compiled
    against it stay valid. Collective on the function's communicator. Example::

        restore_function(T, saved)
    """
    function.x.array[:] = saved
    function.x.scatter_forward()


if register_state_handler is not None:
    register_state_handler(fem.Function, save_function, restore_function)
