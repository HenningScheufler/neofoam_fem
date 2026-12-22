"""The cold plate with the correlation h (no CFD): max temperature and von Mises stress.

pixi run python run_standalone.py      # -> results/standalone.json, results/standalone/*.bp
"""

import json
import time
from pathlib import Path

from cold_plate import (
    NU,
    PlateDesign,
    h_correlation,
    hydraulic_diameter,
    plate_case,
    qoi,
    set_channel_robin,
)

from neofoam_fem.solid.region import SolidRegion
from neofoam_fem.solid.writer import ResultWriter

HERE = Path(__file__).resolve().parent


def main() -> None:
    design = PlateDesign()
    t0 = time.perf_counter()
    region = SolidRegion(plate_case(design))
    set_channel_robin(region, design)
    writer = ResultWriter(region, HERE / "results" / "standalone")
    region.run(writer)
    writer.close()
    out = qoi(region, design)
    summary = {
        "design": design.model_dump(),
        "Re": design.U * hydraulic_diameter() / NU,
        "h_correlation": h_correlation(design),
        "qoi": out.model_dump(),
        "Q_cells": 2 * design.P_cell,
        "cells": region.mesh.mesh.topology.index_map(3).size_global,
        "seconds": time.perf_counter() - t0,
    }
    (HERE / "results" / "standalone.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
