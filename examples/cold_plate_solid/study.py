"""A GEMSEO DOE over the cold plate discipline (``@solid_case``): cell power and coolant
velocity (through the h_scale factor) -> T_max, von Mises stress, outlet temperature.

    pixi run python study.py            # -> results/doe.json (runs cached in runs/)
"""

import json
from pathlib import Path

import numpy as np
from cold_plate import cold_plate
from gemseo import create_scenario

from neofoam_mechanics.io import design_space

HERE = Path(__file__).resolve().parent


def main() -> None:
    discipline = cold_plate.discipline()
    space = design_space(
        cold_plate.input_model,
        only=["P_cell", "h_scale"],
        bounds={"P_cell": (30.0, 120.0), "h_scale": (0.5, 3.0)},
    )
    scenario = create_scenario(
        [discipline], "T_max", space, formulation_name="DisciplinaryOpt", scenario_type="DOE"
    )
    for name in ("von_mises_body", "T_out"):
        scenario.add_observable(name)
    scenario.execute(
        algo_name="CustomDOE",
        samples=np.array([[p, s] for p in (30.0, 60.0, 120.0) for s in (0.5, 1.0, 3.0)]),
    )
    dataset = scenario.to_dataset()
    rows = dataset.to_dict_of_arrays(False)
    table = {k: np.asarray(v).ravel().tolist() for k, v in rows.items()}
    (HERE / "results" / "doe.json").write_text(json.dumps(table, indent=1))
    print(dataset)


if __name__ == "__main__":
    main()
