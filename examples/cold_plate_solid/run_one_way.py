"""One-way CFD -> FEM: the heat transfer coefficient h(x) along the channel from the coupled
NeoFOAM run (``run_coupled.py`` -> results/cfd_interface.json) on the channel walls of the 3D
plate, against the laminar correlation (``run_standalone.py``).

The 2D section gives h(x) on the channel ceiling; it is applied on all channel walls (an
approximation: the side walls and the floor of the real duct see less). The coolant
temperature T_b(x) comes from the 3D energy balance (cold_plate.coolant_temperature).

    pixi run python run_one_way.py      # -> results/one_way.json, results/one_way/*.bp
"""

import json
from pathlib import Path

import numpy as np
from cold_plate import PlateDesign, h_correlation, plate_case, qoi, set_channel_robin

from neofoam_fem.mesh.mapping import NearestNeighbour
from neofoam_fem.solid.region import SolidRegion
from neofoam_fem.solid.writer import ResultWriter

HERE = Path(__file__).resolve().parent


def main() -> None:
    cfd = json.loads((HERE / "results" / "cfd_interface.json").read_text())
    design = PlateDesign(**cfd["design"])
    x_cfd, h_cfd = np.array(cfd["x"]), np.array(cfd["h"])

    def h_of_x(x: np.ndarray) -> np.ndarray:
        # nearest CFD interface vertex by x (the mapping the coupling loop uses, in 1D)
        return NearestNeighbour(x_cfd[:, None], x[:, None]).map(h_cfd)

    region = SolidRegion(plate_case(design))
    set_channel_robin(region, design, h_of_x)
    writer = ResultWriter(region, HERE / "results" / "one_way")
    region.run(writer)
    writer.close()
    one_way = qoi(region, design).model_dump()
    standalone = json.loads((HERE / "results" / "standalone.json").read_text())["qoi"]
    summary = {
        "h_correlation": h_correlation(design),
        "h_cfd_mean": cfd["h_mean"],
        "h_cfd_min_max": [float(h_cfd.min()), float(h_cfd.max())],
        "correlation": standalone,
        "cfd_one_way": one_way,
    }
    (HERE / "results" / "one_way.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
