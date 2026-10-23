"""Coupled run (conjugate heat transfer) of a 2D section of the cold plate in NeoFOAM's
multiRun: the coolant channel (NeoN ``incompressibleFluidNeoN``, laminar, with its energy
equation) under the plate above it (neofoam_mechanics ``fenicsxSolid``, steady conduction),
coupled through ``coupledConduction`` (Robin-Robin, nearest-neighbour, IQN-ILS).

From the coupled interface it derives the CFD heat transfer coefficient along the channel,
``h(x) = q(x) / (T_wall(x) - T_b(x))`` with the bulk temperature from the coolant's energy
balance, and writes it to ``results/cfd_interface.json`` for ``run_one_way.py`` (CFD -> 3D FEM).

    source $HOME/OpenFOAM/OpenFOAM-v2406/etc/bashrc      # blockMesh
    pixi run python run_coupled.py                        # ~ minutes; case in runs/coupled
"""

import json
import shutil
import subprocess
import sys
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


def setup(
    design: PlateDesign, nx: int = 120, ny: int = 20, end: float = 1.0, dt: float = 2e-3
) -> Path:
    g = GEOMETRY
    shutil.rmtree(CASE, ignore_errors=True)
    shutil.copytree(TEMPLATE, CASE)
    L, H = g.L, g.H_c
    foam(
        CASE / "system/fluid/blockMeshDict",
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
    U, T_in = design.U, design.T_in
    foam(
        CASE / "0/fluid/U",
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
    foam(
        CASE / "0/fluid/p",
        "volScalarField",
        """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    outlet { type fixedValue; value uniform 0; }
    "(inlet|interface|bottom)" { type zeroGradient; }
    frontAndBack { type empty; }
}
""",
    )
    foam(
        CASE / "0/fluid/T",
        "volScalarField",
        f"""
dimensions [0 0 0 1 0 0 0];
internalField uniform {T_in};
boundaryField
{{
    inlet {{ type fixedValue; value uniform {T_in}; }}
    interface {{ type coupledConduction; value uniform {T_in}; }}
    "(outlet|bottom)" {{ type zeroGradient; }}
    frontAndBack {{ type empty; }}
}}
""",
    )
    foam(
        CASE / "constant/fluid/transportProperties",
        "dictionary",
        f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {NU};\n",
    )
    foam(
        CASE / "constant/fluid/thermalProperties",
        "dictionary",
        f"rho {RHO};\ncp {CP};\nk {K_WATER};\nheatSource 0;\n",
    )
    make_section(CASE / "constant/plate/section.msh", g)
    yaml_file(
        CASE / "constant/plate/solid.yaml",
        {
            "mesh": {"type": "gmsh", "path": "constant/plate/section.msh", "gdim": 2},
            "material": {},  # aluminium
            "thermal": {
                "patches": {
                    "cells": {"type": "heatFlux", "q": heat_flux(design)},
                    # until the first exchange: the correlation's h and the inlet temperature
                    "interface": {"type": "coupledConduction", "h": 500.0, "T_inf": T_in},
                }
            },
        },
    )
    yaml_file(
        CASE / "system/controlDict.yaml",
        {
            "endTime": end,
            "deltaT": dt,
            "writeControl": "timeStep",
            "writeInterval": int(round(end / dt / 2)),
            "writePrecision": 10,
            "regionSolvers": {"fluid": "incompressibleFluidNeoN", "plate": "fenicsxSolid"},
        },
    )
    yaml_file(
        CASE / "system/regionCoupling.yaml",
        {
            "interface": {"fluid": {"patch": "interface"}, "plate": {"patch": "interface"}},
            "scheme": "serial",
            "mapping": {"type": "nearest-neighbor"},
            "acceleration": {
                "type": "IQN-ILS",
                "initialRelaxation": 0.5,
                "maxUsedIterations": 20,
                "timeWindowsReused": 5,
            },
            "convergence": [{"type": "relative", "data": "T", "limit": 1e-6}],
            "maxIterations": 30,
        },
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from neofoam.solver."
            "heatConductionNeoN.configs import write_foam_control_dict; "
            "write_foam_control_dict(Path('.'))",
        ],
        cwd=CASE,
        check=True,
    )
    with open(CASE / "log.blockMesh", "w") as log:
        subprocess.run(["blockMesh", "-region", "fluid"], cwd=CASE, stdout=log, check=True)
    return CASE


def main() -> None:
    from neofoam_mechanics.solver import run_multi_region

    design = PlateDesign()
    setup(design)
    t0 = time.perf_counter()
    ctx = run_multi_region(["neofoam-mechanics", "-case", str(CASE)])
    seconds = time.perf_counter() - t0
    plate = ctx.models["regions"]["plate"][1].models["solid"].region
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
    iterations = ctx.models["coupling"].iterations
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
    main()
