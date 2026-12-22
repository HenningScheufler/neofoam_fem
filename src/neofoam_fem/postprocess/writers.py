"""Table output of a solid that runs on several processes."""

from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from neofoam.postprocess import TableSet, TableWriter
from neofoam.postprocess.node import AggregatedDataSet


class _NoFile(TableWriter):  # type: ignore[misc]
    """Writes nothing."""

    type: Literal["none"] = "none"

    def open(self, path_stem: Path, *, append: bool) -> None:
        pass

    def write(self, time: float, result: AggregatedDataSet) -> None:
        pass


def write_on_first_process(tables: TableSet, comm: Any) -> None:
    """Every process evaluates the tables, the first one writes them. NeoFOAM's writer asks
    OpenFOAM for the process, which does not know that the solid runs on several."""
    if comm.rank > 0:
        tables.tables = [replace(table, writer=_NoFile()) for table in tables.tables]
