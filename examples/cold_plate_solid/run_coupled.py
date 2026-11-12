"""Coupled run (conjugate heat transfer) of a 2D section of the cold plate in NeoFOAM's
multiRun (``coupling/9-heated-plate``): the coolant channel (NeoFOAM ``incompressibleFluid`` on
OpenFOAM, laminar, its energy equation through the Boussinesq model with ``beta 0``) under the
plate above it (neofoam_mechanics ``fenicsxSolid``), coupled Dirichlet-Neumann (the fluid's
``coupledTemperature`` against the plate's ``coupledHeatFlux``; nearest-neighbour, Aitken).

The plate steps pseudo-transiently: its heat capacity is scaled down (``CP_PLATE``) so that it
settles within the run (a steady plate whose only temperature condition is the coupled heat
flux would be singular); the steady state does not depend on it.

From the coupled interface it derives the CFD heat transfer coefficient along the channel,
``h(x) = q(x) / (T_wall(x) - T_b(x))`` with the bulk temperature from the coolant's energy
balance, and writes it to ``results/cfd_interface.json`` for ``run_one_way.py`` (CFD -> 3D FEM).

    source $HOME/OpenFOAM/OpenFOAM-v2406/etc/bashrc      # blockMesh, pybFoam
    pixi run python run_coupled.py                        # ~ minutes; case in runs/coupled
"""

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml
from cold_plate import CP, GEOMETRY, K_WATER, NU, RHO, PlateDesign, heat_flux
from geometry import make_section

HERE = Path(__file__).resolve().parent
CASE = HERE / "runs" / "coupled"
TEMPLATE = HERE / "cfd"

HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""


def foam(path: Path, cls: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER.format(cls=cls, obj=path.name) + body)


def yaml_file(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


# the plate's pseudo-transient heat capacity [J/(kg K)] (aluminium: 896): time constant ~10 ms
CP_PLATE = 1.0


def setup(
    design: PlateDesign, nx: int = 120, ny: int = 20, end: float = 1.0, dt: float = 2e-3
) -> Path:
    g = GEOMETRY
    shutil.rmtree(CASE, ignore_errors=True)
    shutil.copytree(TEMPLATE, CASE)
    fluid = CASE / "fluid"
    L, H = g.L, g.H_c
    foam(
        fluid / "system/blockMeshDict",
        "dictionary",
        f"""
vertices
(
    (0 0 0) ({L} 0 0) ({L} {H} 0) (0 {H} 0)
    (0 0 0.001) ({L} 0 0.001) ({L} {H} 0.001) (0 {H} 0.001)
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 1 1) );
boundary
(
    inlet     {{ type patch; faces ((0 4 7 3)); }}
    outlet    {{ type patch; faces ((1 2 6 5)); }}
    interface {{ type wall;  faces ((3 7 6 2)); }}
    bottom    {{ type wall;  faces ((0 1 5 4)); }}
    frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
""",
    )
    write_interval = int(round(end / dt / 2))
    foam(
        fluid / "system/controlDict",
        "dictionary",
        f"""
application incompressibleFluid; startFrom startTime; startTime 0; stopAt endTime;
endTime {end}; deltaT {dt}; writeControl timeStep; writeInterval {write_interval};
writeFormat ascii; writePrecision 10; timeFormat general; timePrecision 6;
runTimeModifiable false; adjustTimeStep no;
""",
    )
    U, T_in = design.U, design.T_in
    foam(
        fluid / "0/U",
        "volVectorField",
        f"""
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({U} 0 0);
boundaryField
{{
    inlet {{ type fixedValue; value uniform ({U} 0 0); }}
    outlet {{ type zeroGradient; }}
    "(interface|bottom)" {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
""",
    )
    for name in ("p", "alphat"):
        dimensions = "[0 2 -2 0 0 0 0]" if name == "p" else "[0 2 -1 0 0 0 0]"
        foam(
            fluid / f"0/{name}",
            "volScalarField",
            f"""
dimensions {dimensions};
internalField uniform 0;
boundaryField {{ ".*" {{ type calculated; value uniform 0; }} frontAndBack {{ type empty; }} }}
""",
        )
    foam(
        fluid / "0/p_rgh",
        "volScalarField",
        """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    outlet { type fixedValue; value uniform 0; }
    "(inlet|interface|bottom)" { type fixedFluxPressure; value uniform 0; }
    frontAndBack { type empty; }
}
""",
    )
    foam(
        fluid / "0/T",
        "volScalarField",
        f"""
dimensions [0 0 0 1 0 0 0];
internalField uniform {T_in};
boundaryField
{{
    inlet {{ type fixedValue; value uniform {T_in}; }}
    // the Dirichlet side: takes the plate's wall temperature, sends the heat flux
    interface {{ type fixedValue; coupled coupledTemperature; value uniform {T_in}; }}
    "(outlet|bottom)" {{ type zeroGradient; }}
    frontAndBack {{ type empty; }}
}}
""",
    )
    # kinematic, with the energy equation of the Boussinesq model (no buoyancy: beta 0);
    # rho and cp turn the coupled patch's heat flux into W/m^2
    foam(
        fluid / "constant/transportProperties",
        "dictionary",
        f"transportModel Newtonian;\nnu {NU};\nbeta 0;\nTRef {T_in};\n"
        f"Pr {NU * RHO * CP / K_WATER};\nPrt 0.85;\nrho {RHO};\ncp {CP};\n",
    )
    foam(
        fluid / "constant/g",
        "uniformDimensionedVectorField",
        "dimensions [0 1 -2 0 0 0 0];\nvalue (0 0 0);\n",
    )
    plate = CASE / "plate"
    make_section(plate / "constant/section.msh", g)
    yaml_file(
        plate / "constant/solid.yaml",
        {
            "mesh": {"type": "gmsh", "path": "constant/section.msh", "gdim": 2},
            "material": {"cp": CP_PLATE},  # aluminium, pseudo-transient
            "thermal": {
                "transient": True,
                "T_init": T_in,
                "patches": {
                    "cells": {"type": "heatFlux", "q": heat_flux(design)},
                    # the Neumann side: takes the coolant's heat flux, sends its wall T
                    "interface": {"type": "coupledHeatFlux"},
                },
            },
        },
    )
    yaml_file(
        CASE / "system/controlDict.yaml",
        {
            "endTime": end,
            "deltaT": dt,
            "writeControl": "timeStep",
            "writeInterval": write_interval,
            "participants": {"fluid": "incompressibleFluid", "plate": "fenicsxSolid"},
        },
    )
    yaml_file(
        CASE / "system/coupling.yaml",
        {
            "exchanges": [
                {
                    "name": "interface",
                    "ports": {"fluid": "interface", "plate": "interface"},
                    "mapping": "nearest-neighbor",
                }
            ],
            "couplings": [
                {
                    "name": "cht",
                    "scheme": "serial",
                    "maxIterations": 30,
                    "exchanges": [
                        {"name": "interface", "acceleration": {"type": "aitken", "relaxation": 0.5}}
                    ],
                    "convergence": [
                        {"type": "relative", "data": "T", "limit": 1e-6},
                        {"type": "relative", "data": "q", "limit": 1e-5},
                    ],
                    "wraps": {
                        "fluid": {"operations": ["inner_loop"]},
                        "plate": {"operations": ["solve_solid"]},
                    },
                }
            ],
        },
    )
    with open(CASE / "log.blockMesh", "w") as log:
        subprocess.run(["blockMesh", "-case", "fluid"], cwd=CASE, stdout=log, check=True)
    return CASE


def main() -> None:
    from neofoam.framework.execution_observer import ExecutionObserver, observe

    from neofoam_mechanics.solver import run_multi_region

    class Iterations(ExecutionObserver):
        """The coupling iterations of every time step."""

        def __init__(self) -> None:
            self.counts: list[int] = []

        def coupling_finished(self, coupling: object, outcome: object) -> None:
            self.counts.append(outcome.iterations)  # type: ignore[attr-defined]

    design = PlateDesign()
    setup(design)
    recorded = Iterations()
    t0 = time.perf_counter()
    with observe(recorded):
        regions = run_multi_region(["neofoam-mechanics", "-case", str(CASE)])
    seconds = time.perf_counter() - t0
    plate = regions["plate"].models["solid"].region
    side = plate.thermal_interface("interface")
    order = np.argsort(side.coordinates()[:, 0])
    x = side.coordinates()[order, 0]
    T_wall = side.wall_temperature()[order]
    q = -side.heat_flux_in()[order]  # into the coolant, W/m^2
    # bulk temperature from the coolant's energy balance (per unit depth of the 2D section)
    m_dot_cp = RHO * design.U * GEOMETRY.H_c * CP
    Q = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(x))])
    T_b = design.T_in + Q / m_dot_cp
    h = q / np.maximum(T_wall - T_b, 1e-3)
    iterations = recorded.counts
    summary = {
        "design": design.model_dump(),
        "seconds": seconds,
        "time_steps": len(iterations),
        "coupling_iterations": {
            "mean": float(np.mean(iterations)),
            "max": int(np.max(iterations)),
            "last": int(iterations[-1]),
        },
        "Q_cells": heat_flux(design) * sum(b - a for a, b in GEOMETRY.cells_x),
        "Q_coolant": float(Q[-1]),
        "T_max_section": plate.result().T_max,
        "h_mean": float(np.trapezoid(h, x) / (x[-1] - x[0])),
        "x": x.tolist(),
        "T_wall": T_wall.tolist(),
        "T_b": T_b.tolist(),
        "q": q.tolist(),
        "h": h.tolist(),
    }
    out = HERE / "results" / "cfd_interface.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    keys = (
        "seconds",
        "time_steps",
        "coupling_iterations",
        "Q_cells",
        "Q_coolant",
        "T_max_section",
        "h_mean",
    )
    print(json.dumps({k: summary[k] for k in keys}, indent=2))


if __name__ == "__main__":
    from neofoam_mechanics.solver import exit_now

    main()
    exit_now(0)  # OpenFOAM finalizes MPI before dolfinx lets go of it (see exit_now)
