"""The state handler of a dolfinx Function: saved as a copy, restored in place.

One P1 function on a small serial mesh: ``save``/``restore`` are the handler's pair,
called directly, so these run with any neofoam. Only the registration needs a neofoam with
``iteration_state``.
"""

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from dolfinx import fem, mesh  # noqa: E402
from mpi4py import MPI  # noqa: E402

from neofoam_mechanics.iteration_state import restore_function, save_function  # noqa: E402


@pytest.fixture
def temperature() -> fem.Function:
    """A P1 function on four interval cells, set to ``1, 2, 3, 4, 5``."""
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 4)
    function = fem.Function(fem.functionspace(domain, ("Lagrange", 1)), name="T")
    function.x.array[:] = [1.0, 2.0, 3.0, 4.0, 5.0]
    return function


def test_restore_function_brings_back_the_saved_values(temperature: fem.Function) -> None:
    saved = save_function(temperature)
    temperature.x.array[:] += 10.0

    restore_function(temperature, saved)

    np.testing.assert_array_equal(temperature.x.array, [1.0, 2.0, 3.0, 4.0, 5.0])


def test_restore_function_writes_into_the_array_of_the_function(
    temperature: fem.Function,
) -> None:
    array = temperature.x.array  # a view: forms compiled against T read this memory
    saved = save_function(temperature)
    temperature.x.array[:] = 0.0

    restore_function(temperature, saved)

    np.testing.assert_array_equal(array, [1.0, 2.0, 3.0, 4.0, 5.0])


def test_save_function_is_a_copy(temperature: fem.Function) -> None:
    saved = save_function(temperature)

    temperature.x.array[:] = 0.0

    np.testing.assert_array_equal(saved, [1.0, 2.0, 3.0, 4.0, 5.0])


def test_a_function_is_declarable_as_iteration_state(temperature: fem.Function) -> None:
    coupling = pytest.importorskip("neofoam.framework.coupling", exc_type=ImportError)
    if not hasattr(coupling, "IterationState"):
        pytest.skip("needs neofoam's iteration_state (feat/coupling-state)")
    import neofoam_mechanics.region  # noqa: F401  registers the handler on import

    coupling.IterationState().declare(T=temperature)
