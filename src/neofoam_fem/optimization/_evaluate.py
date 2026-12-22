"""One evaluation of a ``@solid_case`` in a fresh process (``SolidCaseFunction(isolate=True)``):

    python -m neofoam_fem.optimization._evaluate <source file> <case name> <run dir>

reads ``<run dir>/inputs.json``, writes ``outputs.json`` (or ``failed``, exit code 3) and
``resources.json`` (peak resident memory, CPU time), so memory held by PETSc/dolfinx can never
accumulate over a DOE.
"""

import importlib.util
import json
import resource
import sys
import time
from pathlib import Path


def load_case(source: Path, name: str) -> object:
    sys.path.insert(0, str(source.parent))  # sibling modules of the case file
    spec = importlib.util.spec_from_file_location(source.stem, source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[source.stem] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


def main(argv: list[str]) -> int:
    from neofoam_fem.optimization.discipline import CaseFailedError  # noqa: PLC0415

    source, name, run_dir = Path(argv[0]), argv[1], Path(argv[2])
    case = load_case(source, name)
    values = json.loads((run_dir / "inputs.json").read_text())
    t0 = time.perf_counter()
    try:
        outputs = case._solve(values)  # type: ignore[attr-defined]
        code = 0
    except CaseFailedError as error:
        (run_dir / "failed").write_text(str(error))
        code = 3
    usage = resource.getrusage(resource.RUSAGE_SELF)
    (run_dir / "resources.json").write_text(
        json.dumps(
            {
                "peak_rss_MB": usage.ru_maxrss / 1024,
                "cpu_s": usage.ru_utime + usage.ru_stime,
                "wall_s": time.perf_counter() - t0,
            }
        )
    )
    if code == 0:
        (run_dir / "outputs.json").write_text(json.dumps(outputs, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
