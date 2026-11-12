"""A region that accumulates into a dolfinx Function repeats its coupling passes from its state.

Region ``solid`` adds what it receives to its function ``T`` in place; ``fluid`` sends ``1``
and solves nothing. Without a declared state every pass adds again and ``T`` ends at the
number of passes; restored before every repeated pass by the Function's state handler, it
ends at one pass's result. Never converging, every run takes exactly ``PASSES`` passes. The
regions are bare contexts on threads (no solver, no case files): the lowest level that runs
the coupling loop's snapshot and restore. Needs neofoam's ``iteration_state``.
"""

from functools import partial
from typing import Any, Callable

import numpy as np
import pytest

pytest.importorskip("dolfinx")
coupling_api = pytest.importorskip("neofoam.framework.coupling", exc_type=ImportError)
if not hasattr(coupling_api, "IterationState"):
    pytest.skip("needs neofoam's iteration_state (feat/coupling-state)", allow_module_level=True)

from dolfinx import fem, mesh  # noqa: E402
from mpi4py import MPI  # noqa: E402
from neofoam.framework.context import Context  # noqa: E402
from neofoam.framework.coupling import (  # noqa: E402
    Array,
    CouplingConvergence,
    CouplingLoop,
    CouplingNotConvergedWarning,
    Exchange,
    FaceData,
    InProcessCommChannel,
    IterationState,
    Participant,
    Patch,
    StreamChange,
    coupled,
    coupling,
    participant_exchanges,
    run_participants,
)
from neofoam.framework.graph import DAGResolver  # noqa: E402
from neofoam.framework.operations import (  # noqa: E402
    Operation,
    Operations,
    SequentialOp,
    StepBuilder,
)
from neofoam.framework.types import OperationMetadata  # noqa: E402

import neofoam_mechanics.region  # noqa: E402, F401  registers the Function's state handler

pytestmark = pytest.mark.neofoam

PASSES = 4


class Value(FaceData):
    v: Array


class _Never(CouplingConvergence):
    def __call__(self, changes: list[StreamChange]) -> bool:
        return False


class _Geometry:
    """One face at the origin on every patch."""

    def face_centres(self, patch: str) -> Any:
        return np.zeros((1, 3))

    def face_areas(self, patch: str) -> Any:
        return np.ones(1)

    def cell_centres(self) -> Any:
        return None

    def cell_volumes(self) -> Any:
        return None


@coupled
class _Port:
    """Sends ``value``, keeps the last value it receives in ``received``.

    ``received`` starts at the fluid's ``1``: a parallel loop's first pass receives nothing.
    """

    def __init__(self, value: float) -> None:
        self.value = value
        self.received = 1.0

    @coupled.sends
    def send(self) -> Value:
        return Value(v=[self.value])

    @coupled.receives
    def receive(self, data: Value) -> None:
        self.received = float(data.v[0])


def _regions(scheme: str) -> tuple[dict[str, Context], InProcessCommChannel]:
    channel = InProcessCommChannel()
    loop = CouplingLoop(
        "coupling", ("wall",), max_iterations=PASSES, convergence=(_Never(),), scheme=scheme
    )
    exchanges = [Exchange("wall", (("solid", "wall"), ("fluid", "wall")))]
    by_region = participant_exchanges(["solid", "fluid"], exchanges, channel, loops=[loop])
    contexts = {
        name: Context(
            fields={}, models={"coupling": Participant(by_region[name], _Geometry())}, region=name
        )
        for name in by_region
    }
    return contexts, channel


def _graph(ctx: Context, solve: Callable[[Context], None]) -> Any:
    op = Operation(func=SequentialOp(solve), metadata=OperationMetadata(op_name="solve"))
    couple_ops = coupling(ctx).operations().ops
    return DAGResolver().resolve(StepBuilder([op]), Operations(couple_ops)).operations


def _nothing(state: IterationState, ctx: Context) -> None:
    pass


def _by_name(state: IterationState, ctx: Context) -> None:
    state.declare("T")


def _as_object(state: IterationState, ctx: Context) -> None:
    state.declare(T=ctx.fields["T"])


@pytest.mark.filterwarnings("ignore", category=CouplingNotConvergedWarning)
@pytest.mark.parametrize("scheme", ["serial", "parallel"])
@pytest.mark.parametrize(
    "declare, expected",
    [
        pytest.param(_nothing, float(PASSES), id="nothing declared: every pass adds"),
        pytest.param(_by_name, 1.0, id="T by name"),
        pytest.param(_as_object, 1.0, id="T as object"),
    ],
)
def test_a_solid_repeats_its_passes_from_its_declared_function(
    declare: Callable[[IterationState, Context], None], expected: float, scheme: str
) -> None:
    regions, channel = _regions(scheme)
    solid, fluid = regions["solid"], regions["fluid"]
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 2)
    solid.fields["T"] = temperature = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
    solid_port, fluid_port = _Port(0.0), _Port(1.0)
    coupling(solid).add(Patch("wall"), solid_port)
    coupling(fluid).add(Patch("wall"), fluid_port)
    declare(coupling(solid).iteration_state, solid)

    def accumulate(ctx: Context) -> None:
        ctx.fields["T"].x.array[:] += solid_port.received

    run_participants(
        {
            "solid": partial(_graph(solid, accumulate).run, solid),
            "fluid": partial(_graph(fluid, lambda ctx: None).run, fluid),
        },
        channel,
    )

    np.testing.assert_array_equal(
        temperature.x.array, [expected] * 3, err_msg=f"T of the solid, {scheme}"
    )
