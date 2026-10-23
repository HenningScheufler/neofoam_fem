"""``@solid_case``: turn a function that describes a solid case into a GEMSEO discipline
(the counterpart of ``neofoam_mdao.discipline.neofoam_case`` for the dolfinx solid).

The decorated function maps an input model (:class:`neofoam_mechanics.io.Io`, with limits
and units) to a :class:`~neofoam_mechanics.io.SolidCase`; an optional reader, registered with
``@<case>.qoi``, turns the solved region into the output model (default: the case's
:class:`~neofoam_mechanics.io.SolidResult`, or the fields of ``outputs`` taken from it)::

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

Evaluations run in-process (dolfinx JIT-compiles each form once per process). With a
``run_root`` each evaluation is cached in ``<run_root>/<name>-<hash of inputs>/`` (inputs.json,
outputs.json, ``failed``), so a re-run study only computes the missing points; a failed
evaluation raises :class:`CaseFailedError`, a ``ValueError`` that a GEMSEO DOE logs and skips.
Outputs outside the output model's limits fail the evaluation too.
"""

from __future__ import annotations

import hashlib
import json
import math
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

from pydantic import BaseModel, ValidationError

from neofoam_mechanics.io import SolidCase, SolidResult

if TYPE_CHECKING:
    from gemseo.core.discipline import Discipline

    from neofoam_mechanics.solid import SolidRegion

__all__ = ["CaseFailedError", "SolidCaseFunction", "solid_case"]

QoiReader = Callable[["SolidRegion", SolidResult], Union[Mapping[str, float], BaseModel]]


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
    ) -> None:
        self.build = build
        self.name = build.__name__
        self.input_model = inputs
        self.output_model = outputs
        self.outputs = tuple(outputs.model_fields)
        self.run_root = run_root
        self._read_qoi: Optional[QoiReader] = None
        self.last_region: Optional["SolidRegion"] = None

    @property
    def defaults(self) -> dict[str, float]:
        fields = self.input_model.model_fields
        missing = [n for n, f in fields.items() if f.is_required()]
        if missing:
            raise TypeError(f"case {self.name!r}: inputs {missing} need a default value")
        return {n: float(f.default) for n, f in fields.items()}

    def qoi(self, read: QoiReader) -> QoiReader:
        """Register the function that reads the outputs from the solved region."""
        self._read_qoi = read
        return read

    def run_dir(self, inputs: Mapping[str, float]) -> Optional[Path]:
        if self.run_root is None:
            return None
        key = json.dumps({n: float(v) for n, v in sorted(inputs.items())})
        return self.run_root / f"{self.name}-{hashlib.sha1(key.encode()).hexdigest()[:12]}"

    def evaluate(self, **inputs: float) -> dict[str, float]:
        """Build and solve the case at ``inputs`` (validated), or reuse a cached run."""
        values = self.input_model(**{**self.defaults, **inputs}).model_dump()
        run_dir = self.run_dir(values)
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

    def _solve(self, values: Mapping[str, float]) -> dict[str, float]:
        from neofoam_mechanics.solid import SolidRegion

        where = f"case {self.name!r} at {dict(values)}"
        try:
            case = self.build(self.input_model(**values))
            region = SolidRegion(case)
            result = region.run()
        except Exception as error:  # noqa: BLE001 (a failed point, not a bug in the study)
            raise CaseFailedError(f"{where}: {error}\n{traceback.format_exc()}") from error
        self.last_region = region
        read: Any
        if self._read_qoi is not None:
            read = self._read_qoi(region, result)
        else:
            read = {n: getattr(result, n) for n in self.outputs}
        read = read.model_dump() if isinstance(read, BaseModel) else dict(read)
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
) -> Callable[[Callable[[Any], SolidCase]], SolidCaseFunction]:
    """Declare a solid case: inputs and outputs as :class:`~neofoam_mechanics.io.Io` models."""

    def decorate(build: Callable[[Any], SolidCase]) -> SolidCaseFunction:
        root = Path(run_root).resolve() if run_root is not None else None
        return SolidCaseFunction(build, inputs, outputs, root)

    return decorate


def _make_discipline(case: SolidCaseFunction) -> "Discipline":
    from gemseo.core.discipline import Discipline
    from numpy import array

    class _SolidDiscipline(Discipline):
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
