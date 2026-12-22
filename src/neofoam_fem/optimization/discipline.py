"""``@solid_case``: turn a function that describes a solid case into a GEMSEO discipline
(the counterpart of ``neofoam_mdao.discipline.neofoam_case`` for the dolfinx solid).

The decorated function maps an input model (:class:`neofoam_fem.io.base.Io`, with limits
and units) to a :class:`~neofoam_fem.solid.configs.SolidCase`; an optional reader, registered with
``@<case>.qoi`` as ``read(region, inputs)``, turns the solved region into the output model
(default: the fields of ``outputs`` taken from the region's
:class:`~neofoam_fem.solid.configs.SolidResult`). ``@<case>.setup`` registers ``prepare(region,
inputs)``, run before the solve (e.g. mapped CFD data on a coupled patch)::

    class Plate(Io):
        q: float = Var(2e4, 0.0, 1e5, "W/m^2", "heat flux of the cells")
        h: float = Var(2e3, 100.0, 2e4, "W/(m^2 K)", "channel heat transfer coefficient")

    class PlateQoI(Io):
        T_max: float = Var(300.0, 0.0, 600.0, "K", "maximum temperature")
        von_mises_max: float = Var(0.0, 0.0, 2.4e8, "Pa", "maximum von Mises stress")

    @solid_case(inputs=Plate, outputs=PlateQoI)
    def plate(x: Plate) -> SolidCase:
        return SolidCase(mesh=..., thermal=ThermalSettings(patches={"top": HeatFlux(q=x.q), ...}))

    discipline = plate.discipline()       # a gemseo Discipline: inputs q, h; outputs T_max, ...

Each evaluation runs in a fresh process by default (``isolate=True``: memory held by
PETSc/dolfinx cannot accumulate over a DOE; peak memory is logged in ``resources.json``),
or in-process with ``isolate=False`` (each region is closed and collected after use). With a
``run_root`` each evaluation is cached in ``<run_root>/<name>-<hash of inputs>/`` (inputs.json,
outputs.json, ``failed``), so a re-run study only computes the missing points; a failed
evaluation raises :class:`CaseFailedError`, a ``ValueError`` that a GEMSEO DOE logs and skips.
Outputs outside the output model's limits fail the evaluation too.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

from pydantic import BaseModel, ValidationError

from neofoam_fem.solid.configs import SolidCase, SolidResult

if TYPE_CHECKING:
    from gemseo.core.discipline import Discipline

    from neofoam_fem.solid.region import SolidRegion

__all__ = ["CaseFailedError", "SolidCaseFunction", "solid_case"]

QoiReader = Callable[["SolidRegion", Any], Union[Mapping[str, float], BaseModel]]


class CaseFailedError(ValueError):
    """An evaluation failed: invalid case, solver error, or outputs outside their limits."""


class SolidCaseFunction:
    """A solid case parametrised by an input model."""

    def __init__(
        self,
        build: Callable[[Any], SolidCase],
        inputs: type[BaseModel],
        outputs: type[BaseModel],
        run_root: Optional[Path] = None,
        isolate: bool = True,
    ) -> None:
        if isolate and build.__module__ == "__main__":
            raise ValueError(
                f"case {build.__name__!r} is defined in the script being run; move it to a "
                "module (each evaluation imports it in a fresh process) or pass isolate=False"
            )
        self.build = build
        self.isolate = isolate
        self.source_file = Path(inspect.getfile(build)).resolve()
        self.name = build.__name__
        self.input_model = inputs
        self.output_model = outputs
        self.outputs = tuple(outputs.model_fields)
        self.run_root = run_root
        self._read_qoi: Optional[QoiReader] = None
        self._setup: Optional[Callable[["SolidRegion", Any], None]] = None

    @property
    def defaults(self) -> dict[str, float]:
        fields = self.input_model.model_fields
        missing = [n for n, f in fields.items() if f.is_required()]
        if missing:
            raise TypeError(f"case {self.name!r}: inputs {missing} need a default value")
        return {n: float(f.default) for n, f in fields.items()}

    def qoi(self, read: QoiReader) -> QoiReader:
        """Register ``read(region, inputs) -> outputs`` (the solved region and the input model;
        ``region.result()`` has the scalar :class:`SolidResult`)."""
        self._read_qoi = read
        return read

    def setup(self, prepare: Callable[["SolidRegion", Any], None]) -> Callable[..., None]:
        """Register a function ``prepare(region, inputs)`` run on the built region before the
        solve, e.g. to set per-vertex Robin data on a coupledConduction patch from a mapped
        CFD result (``region.thermal_interface(patch).receive(T_sink, h)``)."""
        self._setup = prepare
        return prepare

    def run_dir(self, inputs: Mapping[str, float]) -> Optional[Path]:
        if self.run_root is None:
            return None
        key = json.dumps({n: float(v) for n, v in sorted(inputs.items())})
        return self.run_root / f"{self.name}-{hashlib.sha1(key.encode()).hexdigest()[:12]}"

    def evaluate(self, **inputs: float) -> dict[str, float]:
        """Build and solve the case at ``inputs`` (validated), or reuse a cached run."""
        values = self.input_model(**{**self.defaults, **inputs}).model_dump()
        run_dir = self.run_dir(values)
        if self.isolate:
            return self._evaluate_isolated(values, run_dir)
        if run_dir is not None:
            finished, failed = run_dir / "outputs.json", run_dir / "failed"
            if finished.exists():
                return dict(json.loads(finished.read_text()))
            if failed.exists():
                raise CaseFailedError(f"{failed.read_text()}\n(delete {run_dir} to retry)")
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "inputs.json").write_text(json.dumps(values, indent=2))
        try:
            outputs = self._solve(values)
        except CaseFailedError as error:
            if run_dir is not None:
                (run_dir / "failed").write_text(str(error))
            raise
        if run_dir is not None:
            (run_dir / "outputs.json").write_text(json.dumps(outputs, indent=2))
        return outputs

    def _evaluate_isolated(
        self, values: Mapping[str, float], run_dir: Optional[Path]
    ) -> dict[str, float]:
        """Solve in a fresh ``python -m neofoam_fem.optimization._evaluate`` process."""
        if run_dir is None:
            run_dir = Path(tempfile.mkdtemp(prefix=f"{self.name}-"))
        finished, failed = run_dir / "outputs.json", run_dir / "failed"
        if finished.exists():
            return dict(json.loads(finished.read_text()))
        if failed.exists():
            raise CaseFailedError(f"{failed.read_text()}\n(delete {run_dir} to retry)")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "inputs.json").write_text(json.dumps(dict(values), indent=2))
        command = [
            sys.executable,
            "-m",
            "neofoam_fem.optimization._evaluate",
            str(self.source_file),
            self.name,
            str(run_dir),
        ]
        with (run_dir / "log").open("w") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        if failed.exists():
            raise CaseFailedError(failed.read_text())
        if code != 0 or not finished.exists():
            tail = "\n".join((run_dir / "log").read_text().splitlines()[-20:])
            raise RuntimeError(f"evaluation of {self.name!r} in {run_dir} failed ({code}):\n{tail}")
        return dict(json.loads(finished.read_text()))

    def _solve(self, values: Mapping[str, float]) -> dict[str, float]:
        from neofoam_fem.solid.region import SolidRegion  # noqa: PLC0415

        where = f"case {self.name!r} at {dict(values)}"
        try:
            x = self.input_model(**values)
            region = SolidRegion(self.build(x))
            if self._setup is not None:
                self._setup(region, x)
            result = region.run()
        except Exception as error:  # noqa: BLE001 (a failed point, not a bug in the study)
            raise CaseFailedError(f"{where}: {error}\n{traceback.format_exc()}") from error
        read: Any
        if self._read_qoi is not None:
            read = self._read_qoi(region, x)
        else:
            read = {n: getattr(result, n) for n in self.outputs}
        read = read.model_dump() if isinstance(read, BaseModel) else dict(read)
        region.close()
        del region
        gc.collect()
        outputs = {n: float(v) for n, v in read.items()}
        if set(outputs) != set(self.outputs):
            raise ValueError(f"{where}: qoi returned {sorted(outputs)}, not {sorted(self.outputs)}")
        if not all(math.isfinite(v) for v in outputs.values()):
            raise CaseFailedError(f"{where}: non-finite outputs {outputs}")
        try:
            self.output_model(**outputs)
        except ValidationError as error:
            raise CaseFailedError(f"{where}: outputs outside their limits: {error}") from None
        return outputs

    def discipline(self) -> "Discipline":
        """A GEMSEO discipline evaluating this case (scalars as 1-element arrays)."""
        return _make_discipline(self)


def solid_case(
    *,
    inputs: type[BaseModel],
    outputs: type[BaseModel] = SolidResult,
    run_root: Optional[Union[Path, str]] = None,
    isolate: bool = True,
) -> Callable[[Callable[[Any], SolidCase]], SolidCaseFunction]:
    """Declare a solid case: inputs and outputs as :class:`~neofoam_fem.io.base.Io` models.

    ``isolate``: each evaluation in a fresh process (default; the case must live in an
    importable file), else in this process."""

    def decorate(build: Callable[[Any], SolidCase]) -> SolidCaseFunction:
        root = Path(run_root).resolve() if run_root is not None else None
        return SolidCaseFunction(build, inputs, outputs, root, isolate)

    return decorate


def _make_discipline(case: SolidCaseFunction) -> "Discipline":
    from gemseo.core.discipline import Discipline  # noqa: PLC0415
    from numpy import array  # noqa: PLC0415

    class _SolidDiscipline(Discipline):  # type: ignore[misc]
        """GEMSEO view of a SolidCaseFunction: scalar inputs and outputs as 1-element arrays."""

        def __init__(self, case: SolidCaseFunction) -> None:
            """
            Args:
                case: The solid case to evaluate.
            """
            super().__init__(case.name)
            self.io.input_grammar.update_from_names(list(case.defaults))
            self.io.output_grammar.update_from_names(list(case.outputs))
            self.default_input_data = {n: array([v]) for n, v in case.defaults.items()}
            self._case = case

        def _run(self, input_data: Mapping[str, Any]) -> dict[str, Any]:
            inputs = {n: float(input_data[n][0]) for n in self._case.defaults}
            return {n: array([v]) for n, v in self._case.evaluate(**inputs).items()}

    return _SolidDiscipline(case)
