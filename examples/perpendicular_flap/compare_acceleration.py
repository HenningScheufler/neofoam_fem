"""Run the case with other coupling settings, for plot.py's iteration comparison.

Each variant is a copy of the case in results/variants/<name>/ with its own
system/coupling.yaml, run by run.py (results/variants/<name>/results/probes.csv is copied
to results/variants/<name>/probes.csv):

- ``aitken``: Aitken (initial relaxation 0.5) instead of IQN-ILS, relative 5e-3;
- ``iqn-tight``, ``aitken-tight``: IQN-ILS and Aitken with relative 1e-5;
- ``strong-iqn``, ``strong-aitken``, ``strong-constant``: strong added-mass coupling, the flap
  as dense as the fluid (rho 1 kg/m^3 instead of 3000), for 1 s; IQN-ILS and Aitken with an
  initial relaxation of 0.1, constant relaxation 0.2. With 0.5, IQN-ILS and Aitken diverge
  in the first time step.

``python compare_acceleration.py [--strong] [name ...]`` (OpenFOAM sourced; after ./Allrun
meshed the fluid): the named variants, else the weakly coupled ones, ``--strong`` the strongly
coupled ones too. The variants run one after the other, about a minute each.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
STRONG_END_TIME = 1.0


def _acceleration(text: str, acceleration: str) -> str:
    return re.sub(r"acceleration:\n(?:.*\n)*?          data: \[D\]\n", acceleration, text)


def _aitken(text: str, relaxation: float = 0.5) -> str:
    return _acceleration(text, f"acceleration: {{type: aitken, relaxation: {relaxation}}}\n")


def _tight(text: str) -> str:
    return text.replace("limit: 5.0e-3", "limit: 1.0e-5")


def _strong(case: Path) -> None:
    """The flap as dense as the fluid, for STRONG_END_TIME."""
    solid = case / "solid" / "constant" / "solid.yaml"
    solid.write_text(solid.read_text().replace("rho: 3000.0", "rho: 1.0"))
    control = case / "system" / "controlDict.yaml"
    control.write_text(
        re.sub(r"^endTime:.*$", f"endTime: {STRONG_END_TIME}", control.read_text(), flags=re.M)
    )


# by name: the change of system/coupling.yaml and of the rest of the case
VARIANTS: dict[str, tuple[Callable[[str], str], Optional[Callable[[Path], None]]]] = {
    "aitken": (_aitken, None),
    "iqn-tight": (_tight, None),
    "aitken-tight": (lambda text: _tight(_aitken(text)), None),
    "strong-iqn": (
        lambda text: text.replace("initial-relaxation: 0.5", "initial-relaxation: 0.1"),
        _strong,
    ),
    "strong-aitken": (lambda text: _aitken(text, 0.1), _strong),
    "strong-constant": (
        lambda text: _acceleration(text, "acceleration: {type: constant, relaxation: 0.2}\n"),
        _strong,
    ),
}


def run(name: str) -> None:
    case = HERE / "results" / "variants" / name
    shutil.rmtree(case, ignore_errors=True)
    case.mkdir(parents=True)
    for part in ("system", "solid", "run.py"):
        source = HERE / part
        if source.is_dir():
            shutil.copytree(source, case / part, ignore=shutil.ignore_patterns("results"))
        else:
            shutil.copy(source, case / part)
    fluid = case / "fluid"
    fluid.mkdir()
    for part in ("constant", "system"):
        shutil.copytree(HERE / "fluid" / part, fluid / part)
    shutil.copytree(HERE / "fluid" / "0.orig", fluid / "0")
    change_coupling, change_case = VARIANTS[name]
    coupling = case / "system" / "coupling.yaml"
    coupling.write_text(change_coupling(coupling.read_text()))
    if change_case is not None:
        change_case(case)
    with (case / "log.multiRun").open("w") as log:
        subprocess.run(
            [sys.executable, "run.py"],
            cwd=case,
            env={**os.environ, "FOAM_SIGFPE": "false"},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    shutil.copy(case / "results" / "probes.csv", case / "probes.csv")
    print(f"{name}: {(case / 'log.multiRun').read_text().splitlines()[-1]}")


if __name__ == "__main__":
    args = sys.argv[1:]
    strong = "--strong" in args
    names = [arg for arg in args if arg != "--strong"]
    for name in names or [v for v in VARIANTS if strong or not v.startswith("strong-")]:
        run(name)
