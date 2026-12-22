"""A density per cell, its filter and the gradients of a topology optimisation, from case files.

The gradients are checked against central differences of whole solver runs: the test changes
values in the density file and reads the objectives the runs write.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

pytest.importorskip("dolfinx")
pytest.importorskip("neofoam.framework.coupling", reason="needs neofoam", exc_type=ImportError)

from neofoam_fem.solver.elasticSolid import run as run_solver  # noqa: E402

pytestmark = pytest.mark.neofoam

CELLS = (6, 4)
MESH = {"type": "rectangle", "lengths": [3.0, 2.0], "cells": list(CELLS)}
CONTROL = {"startTime": 0.0, "endTime": 1.0, "deltaT": 1.0, "writeInterval": 1.0}
PATCHES = {"xmin": {"type": "fixed"}, "xmax": {"type": "traction", "value": [0.0, -1e6]}}
OBJECTIVES = [
    {"name": "work", "type": "compliance"},
    {"name": "material", "type": "volume_fraction"},
    {"name": "stress", "type": "stress_norm", "patch": "ymax", "power": 8.0},
]


def _run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    values: Any = None,
    mesh: Any = MESH,
    gradients: Any = OBJECTIVES,
    mechanical: Any = {},
    **density: Any,
) -> Any:
    """Solve the case with the density *values*; each objective's arrays by its name."""
    settings = {"plane": "stress", "patches": PATCHES} | mechanical
    if values is not None:
        settings["density"] = {"file": "constant/density.npy"} | density
    files = {
        "system/controlDict.yaml": CONTROL,
        "constant/solid.yaml": {"mesh": mesh, "mechanical": settings},
        "system/adjoint.yaml": {"gradients": gradients},
    }
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(yaml.safe_dump(content))
    if values is not None:
        np.save(root / "constant/density.npy", values)
    monkeypatch.chdir(root)
    run_solver()
    return {path.stem: dict(np.load(path)) for path in (root / "results/gradients").glob("*.npz")}


def _values(n: int = CELLS[0] * CELLS[1]) -> np.ndarray:
    return np.random.default_rng(1).uniform(0.3, 0.9, n)


@pytest.mark.parametrize("gravity", [0.0, -1e4], ids=["no_weight", "weight"])
@pytest.mark.parametrize("radius", [0.0, 0.8], ids=["no_filter", "filter"])
def test_the_gradients_match_central_differences(
    radius: float, gravity: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values, step = _values(), 1e-4

    def run(name: str, values: np.ndarray) -> Any:
        mechanical = {"gravity": [0.0, gravity]}
        return _run(
            tmp_path / name, monkeypatch, values, mechanical=mechanical, filter_radius=radius
        )

    solved = run("base", values)

    for cell in (0, 9, 22):
        change = step * (np.arange(len(values)) == cell)
        above, below = run("above", values + change), run("below", values - change)
        for name, arrays in solved.items():
            difference = (above[name]["value"] - below[name]["value"]) / (2 * step)
            largest = np.abs(arrays["density"]).max()
            assert arrays["density"][cell] == pytest.approx(
                difference, rel=1e-5, abs=1e-6 * largest
            ), (name, cell)


def test_full_density_is_the_plain_solid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    objectives = [OBJECTIVES[0], OBJECTIVES[2]]
    plain = _run(tmp_path / "plain", monkeypatch, gradients=objectives)

    full = _run(tmp_path / "full", monkeypatch, np.ones(24), gradients=objectives)

    for name in ("work", "stress"):
        assert full[name]["value"] == pytest.approx(plain[name]["value"], rel=1e-10)
        nodes = plain[name]["nodes"]
        np.testing.assert_allclose(full[name]["nodes"], nodes, atol=1e-8 * np.abs(nodes).max())


def test_the_stiffness_follows_the_simp_law(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = _run(tmp_path / "plain", monkeypatch, gradients=OBJECTIVES[:1])

    half = _run(tmp_path / "half", monkeypatch, np.full(24, 0.5), penalty=2.0, min_stiffness=0.1)

    factor = 0.1 + 0.9 * 0.5**2
    assert half["work"]["value"] == pytest.approx(plain["work"]["value"] / factor, rel=1e-10)
    assert half["material"]["value"] == pytest.approx(0.5, rel=1e-12)


def test_the_filter_spreads_one_cell_by_its_distance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cells of 0.5 m, radius 0.75 m: weights 0.75 (itself), 0.25 (4 beside), 0.043 (diagonal).
    Cell (i, j) is number ``i * 4 + j``, also in the output."""
    import h5py  # noqa: PLC0415

    values = np.zeros(24)
    values[2 * 4 + 1] = 1.0

    _run(tmp_path, monkeypatch, values, filter_radius=0.75)

    with h5py.File(tmp_path / "results/solid.vtkhdf") as file:
        group = file["VTKHDF"]
        written = np.asarray(group["CellData/density"])[-24:]
        points = np.asarray(group["Points"])
        connectivity = np.asarray(group["Connectivity"])[:96].reshape(24, 4)
    centres = points[connectivity].mean(axis=1)
    i, j = np.floor(centres[:, :2] / 0.5).astype(int).T
    grid = np.zeros(CELLS)
    grid[i, j] = written
    diagonal = 0.75 - 0.5 * np.sqrt(2)
    inside = 0.75 + 4 * 0.25 + 4 * diagonal
    assert grid[2, 1] == pytest.approx(0.75 / inside)
    assert grid[3, 1] == pytest.approx(0.25 / inside)
    assert grid[3, 2] == pytest.approx(diagonal / inside)
    assert np.count_nonzero(grid > 1e-12) == 9


@pytest.mark.parametrize("radius", [0.0, 0.5], ids=["no_filter", "filter"])
def test_the_values_follow_the_cells_of_a_mesh_file(
    radius: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two bodies whose physical groups are numbered against the order of the file, with cells of
    different sizes; the filter against its formula."""
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        occ.fragment([(2, occ.addRectangle(0, 0, 0, 1, 1))], [(2, occ.addRectangle(1, 0, 0, 1, 1))])
        occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [1], 8, name="left")
        gmsh.model.addPhysicalGroup(2, [2], 3, name="right")
        ends: dict[str, list[int]] = {"xmin": [], "xmax": [], "ymax": []}
        for _, line in gmsh.model.getEntities(1):
            x, y, _ = occ.getCenterOfMass(1, line)
            for name, inside in {
                "xmin": x < 1e-6,
                "xmax": x > 2 - 1e-6,
                "ymax": y > 1 - 1e-6,
            }.items():
                ends[name] += [line] * bool(inside)
        for tag, (name, lines) in enumerate(ends.items(), start=1):
            gmsh.model.addPhysicalGroup(1, lines, tag, name=name)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.4)
        gmsh.model.mesh.generate(2)
        (tmp_path / "constant").mkdir()
        gmsh.write(str(tmp_path / "constant/two.msh"))
        tags = gmsh.model.mesh.getElements(2)[1][0]
        areas = gmsh.model.mesh.getElementQualities(tags, "volume")
        centres = gmsh.model.mesh.getBarycenters(2, -1, False, True).reshape(-1, 3)
        left = np.isin(tags, gmsh.model.mesh.getElements(2, 1)[1][0])
    finally:
        gmsh.finalize()
    mesh = {"type": "gmsh", "path": "constant/two.msh", "gdim": 2}

    values = np.where(left, 0.2, 1.0)
    weights = np.eye(len(areas))
    if radius > 0.0:
        distances = np.linalg.norm(centres[:, None] - centres[None], axis=2)
        weights = np.maximum(radius - distances, 0.0) * areas
        weights /= weights.sum(axis=1)[:, None]

    solved = _run(tmp_path, monkeypatch, values, mesh=mesh, filter_radius=radius)

    shares = areas @ weights / areas.sum()
    assert solved["material"]["value"] == pytest.approx(shares @ values, rel=1e-9)
    np.testing.assert_allclose(solved["material"]["density"], shares, rtol=1e-9)


def test_a_filter_leaves_the_node_gradient_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    solved = _run(tmp_path, monkeypatch, _values(), filter_radius=0.8)

    assert {name: set(arrays) for name, arrays in solved.items()} == {
        name: {"value", "density"} for name in ("work", "material", "stress")
    }


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.ones(23), "one value per cell"),
        (np.ones((6, 4)), "one value per cell"),
        (np.full(24, 1.01), "between 0 and 1"),
        (np.full(24, -0.01), "between 0 and 1"),
        (np.full(24, np.nan), "between 0 and 1"),
    ],
    ids=["length", "shape", "above", "below", "nan"],
)
def test_wrong_values_are_refused(
    values: np.ndarray, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(Exception, match=message):
        _run(tmp_path, monkeypatch, values)


def test_contact_with_a_density_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    contact = {"contact": [{"slave": "ymin", "master": "ymax"}]}

    with pytest.raises(ValidationError, match="contact does not support a density"):
        _run(tmp_path, monkeypatch, np.ones(24), mechanical=contact)
