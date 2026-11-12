"""Run by ``test_region_coupling_mpi`` under ``mpirun -np 3``: the cantilever of
``test_region_coupling`` with its test fluid on one process and the solid on two.

``python mpi_cantilever_worker.py <case> <out.npz>``: the solid's root writes the top side's
dof coordinates and displacements of both solid processes, the fluid the displacement it
received, to ``<out.npz>`` (``solid_x``, ``solid_D``, ``fluid_D``, ``solid_counts``).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_region_coupling import (  # noqa: E402
    P_BEAM,
    cantilever_case,
    uniform_load_fluid,
    use_fluid,
)

from neofoam_mechanics.solver import exit_now, run_multi_region  # noqa: E402


def main(case: Path, out: Path) -> None:
    world = MPI.COMM_WORLD
    fluid, wall = uniform_load_fluid([0.0, -P_BEAM, 0.0])
    use_fluid(pytest.MonkeyPatch(), fluid)
    if world.rank == 0:
        cantilever_case(case, fluid.name, solid_processes=2)
    world.Barrier()
    (region, ctx), *_ = run_multi_region(["neofoam", "-case", str(case)]).items()
    solid = None
    if region == "solid":
        model = ctx.models["solid"]
        assert model.comm.size == 2, "the solid is on two processes"
        side = model.region.mechanical_interface("ymax")
        n_cells = model.region.mesh.mesh.topology.index_map(2).size_local
        solid = (side.coordinates(), side.displacement(), n_cells)
    parts = world.gather((region, solid, wall.received if region == "fluid" else None))
    if world.rank == 0:
        assert parts is not None
        solids = [s for r, s, _ in parts if r == "solid" and s is not None]
        (fluid_D,) = [d for r, _, d in parts if r == "fluid"]
        np.savez(
            out,
            solid_x=np.concatenate([s[0] for s in solids]),
            solid_D=np.concatenate([s[1] for s in solids]),
            solid_counts=np.array([len(s[0]) for s in solids]),
            solid_cells=np.array([s[2] for s in solids]),
            fluid_D=fluid_D,
        )
    exit_now(0)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
