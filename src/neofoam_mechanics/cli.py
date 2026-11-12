"""``neofoam-mechanics``: solve a solid case, run it as a NeoFOAM region, mesh a STEP file.

    neofoam-mechanics solve case.yaml --out results/       # SolidCase YAML -> SolidResult JSON
    neofoam-mechanics schema > solid.schema.json           # JSON schema of solid.yaml
    neofoam-mechanics region -case DIR [-region R]          # fenicsxSolid with NeoFOAM's loop
    neofoam-mechanics multirun -case DIR                    # NeoFOAM multiRun + fenicsxSolid
    neofoam-mechanics step-to-msh plate.step plate.msh --size 2 --scale 1e-3 \\
        --patch top:-inf,inf,-inf,inf,7.9,inf               # surfaces by centre bounding box

``region``/``multirun`` need neofoam (``pixi run install-neofoam``, NeoFOAM's
``coupling/9-heated-plate``); with NeoFOAM's
``feat/plugin-entry-points`` they are also ``neofoam solver fenicsxSolid`` /
``neofoam solver multiRunMechanics``.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _solve(args: argparse.Namespace) -> None:
    import yaml

    from neofoam_mechanics.io import SolidCase
    from neofoam_mechanics.solid import ResultWriter, SolidRegion

    path = Path(args.case)
    case = SolidCase.model_validate(yaml.safe_load(path.read_text()))
    region = SolidRegion(case, case_dir=path.parent.resolve())
    writer = ResultWriter(region, Path(args.out)) if args.out else None
    result = region.run(writer)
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
    parser = argparse.ArgumentParser(prog="neofoam-mechanics", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve", help="solve a SolidCase YAML file")
    solve.add_argument("case", help="the case YAML (a neofoam_mechanics.io.SolidCase)")
    solve.add_argument("--out", help="directory for the ADIOS2/VTX results (T, u, von Mises)")
    commands.add_parser("schema", help="print the JSON schema of the solid case")
    commands.add_parser("region", help="run fenicsxSolid with NeoFOAM's time loop", add_help=False)
    commands.add_parser("multirun", help="run NeoFOAM multiRun with fenicsxSolid", add_help=False)
    step = commands.add_parser("step-to-msh", help="mesh a STEP solid with gmsh")
    step.add_argument("step")
    step.add_argument("msh")
    step.add_argument("--size", type=float, required=True, help="element size (scaled units)")
    step.add_argument("--scale", type=float, default=1.0)
    step.add_argument("--order", type=int, default=1)
    step.add_argument(
        "--patch", action="append", default=[], help="name:x0,x1,y0,y1,z0,z1 (scaled units)"
    )
    if argv and argv[0] in ("region", "multirun"):
        from neofoam_mechanics import solver

        if argv[0] == "region":
            solver.run(["neofoam-mechanics", *argv[1:]])
            return
        solver.main(["neofoam-mechanics", *argv[1:]])
    args = parser.parse_args(argv)
    if args.command == "solve":
        _solve(args)
    elif args.command == "schema":
        from neofoam_mechanics.io import SolidCase

        print(json.dumps(SolidCase.model_json_schema(), indent=2))
    elif args.command == "step-to-msh":
        from neofoam_mechanics.mesh import step_to_msh

        patches = dict(_patch_selector(p) for p in args.patch)
        step_to_msh(args.step, args.msh, args.size, patches, args.scale, args.order)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
