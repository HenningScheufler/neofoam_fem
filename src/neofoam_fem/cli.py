"""``neofoam-fem``: solve a solid case, run it as a NeoFOAM region, mesh a STEP file.

    neofoam-fem solve case.yaml --out results/       # SolidCase YAML -> SolidResult JSON
    neofoam-fem schema > solid.schema.json           # JSON schema of solid.yaml
    neofoam-fem elasticSolid -case DIR [-region R]
    neofoam-fem thermalSolid -case DIR [-region R]
    neofoam-fem thermoelasticSolid -case DIR [-region R]
    neofoam-fem multirun -case DIR
    neofoam-fem step-to-msh plate.step plate.msh --size 2 --scale 1e-3 \\
        --patch top:-inf,inf,-inf,inf,7.9,inf               # surfaces by centre bounding box

The two region solvers and ``multirun`` require NeoFOAM (``pixi run install-neofoam``).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from neofoam_fem.solid_model import _VtkHdfOutput


def _solve(args: argparse.Namespace) -> None:
    import yaml  # noqa: PLC0415

    from neofoam_fem.io import SolidCase  # noqa: PLC0415
    from neofoam_fem.solid import ResultWriter, SolidRegion  # noqa: PLC0415

    path = Path(args.case)
    if path.is_dir():
        from neofoam_fem.case_config import load_split_case, read_yaml  # noqa: PLC0415
        from neofoam_fem.time_steps import TimePhase  # noqa: PLC0415

        case = load_split_case(path)
        control = read_yaml(path / "system/controlDict.yaml")
        phases = [TimePhase.model_validate(phase) for phase in control.get("timeSteps", [])]
        steps = (
            float(control.get("startTime", 0)),
            float(control["endTime"]),
            float(control["deltaT"]),
            phases,
        )
        root = path
    else:
        case = SolidCase.model_validate(yaml.safe_load(path.read_text()))
        steps = None
        root = path.parent
    region = SolidRegion(case, case_dir=root.resolve())
    writer: ResultWriter | _VtkHdfOutput | None = (
        ResultWriter(region, Path(args.out)) if args.out else None
    )
    if path.is_dir() and not args.out:
        from neofoam_fem.solid_model import make_writer, output_config  # noqa: PLC0415

        output = output_config(control, root)
        if output:
            writer = make_writer(region, output)
    try:
        result = region.run(writer, time_control=steps)
    finally:
        if writer:
            writer.close()
    print(json.dumps(result.model_dump(), indent=2))


def _patch_selector(text: str) -> tuple[str, object]:
    name, _, box = text.partition(":")
    bounds = np.array([float(v) for v in box.split(",")]).reshape(3, 2)

    def inside(centre: np.ndarray, _normal: np.ndarray) -> bool:
        return bool(np.all((centre >= bounds[:, 0]) & (centre <= bounds[:, 1])))

    return name, inside


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="neofoam-fem", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve", help="solve a SolidCase YAML file")
    solve.add_argument("case", help="case directory or standalone SolidCase YAML")
    solve.add_argument("--out", help="directory for the ADIOS2/VTX results (T, u, von Mises)")
    commands.add_parser("schema", help="print the JSON schema of the solid case")
    commands.add_parser("elasticSolid", help="run elastic mechanics", add_help=False)
    commands.add_parser("thermalSolid", help="run heat conduction", add_help=False)
    commands.add_parser("thermoelasticSolid", help="run same-mesh thermoelasticity", add_help=False)
    commands.add_parser("multirun", help="run a NeoFOAM multiRun case", add_help=False)
    step = commands.add_parser("step-to-msh", help="mesh a STEP solid with gmsh")
    step.add_argument("step")
    step.add_argument("msh")
    step.add_argument("--size", type=float, required=True, help="element size (scaled units)")
    step.add_argument("--scale", type=float, default=1.0)
    step.add_argument("--order", type=int, default=1)
    step.add_argument(
        "--patch", action="append", default=[], help="name:x0,x1,y0,y1,z0,z1 (scaled units)"
    )
    if argv and argv[0] == "elasticSolid":
        from neofoam_fem.solver.elasticSolid import main as run_elastic  # noqa: PLC0415

        run_elastic(["neofoam-fem", *argv[1:]])
        return
    if argv and argv[0] == "thermalSolid":
        from neofoam_fem.solver.thermalSolid import main as run_thermal  # noqa: PLC0415

        run_thermal(["neofoam-fem", *argv[1:]])
        return
    if argv and argv[0] == "thermoelasticSolid":
        from neofoam_fem.solver.thermoelasticSolid import main as run_combined  # noqa: PLC0415

        run_combined(["neofoam-fem", *argv[1:]])
        return
    if argv and argv[0] == "multirun":
        from neofoam_fem.solver import run_multi_region  # noqa: PLC0415

        run_multi_region(["neofoam-fem", *argv[1:]])
        return
    args = parser.parse_args(argv)
    if args.command == "solve":
        _solve(args)
    elif args.command == "schema":
        from neofoam_fem.io import SolidCase  # noqa: PLC0415

        print(json.dumps(SolidCase.model_json_schema(), indent=2))
    elif args.command == "step-to-msh":
        from neofoam_fem.mesh import step_to_msh  # noqa: PLC0415

        patches = dict(_patch_selector(p) for p in args.patch)
        step_to_msh(args.step, args.msh, args.size, patches, args.scale, args.order)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
