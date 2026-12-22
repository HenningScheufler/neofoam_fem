"""``models.solid`` of a solid region: the solid and its VTKHDF output.

In a module of its own, so an optional model can name the type of what it gets injected::

    def step(ctx: Context, solid: Model[SolidModel]) -> None: ...
"""

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from neofoam_fem.solid.configs import SolidCase

if TYPE_CHECKING:
    from neofoam_fem.solid.writer import ResultWriter, VtkHdfOutput

__all__ = ["SolidModel"]


class SolidModel:
    """``models.solid``: the :class:`~neofoam_fem.solid.region.SolidRegion` and its output."""

    def __init__(self, case: SolidCase, case_dir: Path, region: Optional[str]) -> None:
        from neofoam_fem.io.case_config import read_yaml  # noqa: PLC0415
        from neofoam_fem.solid.region import SolidRegion  # dolfinx only here  # noqa: PLC0415
        from neofoam_fem.solid.writer import output_config  # noqa: PLC0415

        self.region = SolidRegion(case, case_dir=case_dir, region=region)
        #: the folder of the region's results
        self.results = case_dir / "results" / (region or "")

        path = case_dir / "system/controlDict.yaml"
        control = read_yaml(path) if path.exists() else {}
        self._output = output_config(control, case_dir, self.results / "solid.vtkhdf")
        self._writer: ResultWriter | VtkHdfOutput | None = None

    def start_step(self) -> None:
        self.region.start_step()

    def solve(self, dt: float, time: float) -> None:
        self.region.time = time
        self.region.solve(dt)

    def write(self, time: float) -> None:
        if self._output is None:
            return
        if self._writer is None:
            from neofoam_fem.solid.writer import make_writer  # noqa: PLC0415

            self._writer = make_writer(self.region, self._output)
        self._writer.write(time)

    def close_output(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
