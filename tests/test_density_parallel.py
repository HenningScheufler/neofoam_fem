"""The density, its gradients and the output on four processes, against the same case on one.

Every run is the command a user starts, ``mpirun -n 4 neofoam solver fenicsxsolid``, on a gmsh
mesh of hexahedra with a load on one row of cells.
"""

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pytest
import yaml

pytest.importorskip("dolfinx")
pytest.importorskip("neofoam.framework.coupling", reason="needs neofoam", exc_type=ImportError)
h5py = pytest.importorskip("h5py")

MPIRUN = shutil.which("mpirun", path=str(Path(sys.executable).parent))
pytestmark = [
    pytest.mark.neofoam,
    pytest.mark.skipif(MPIRUN is None, reason="no mpirun in the environment"),
]

CELLS = (8, 4, 3)
CONTROL = {"startTime": 0.0, "endTime": 1.0, "deltaT": 1.0, "writeInterval": 1.0}
PATCHES = {"clamp": {"type": "fixed"}, "load": {"type": "traction", "value": [0.0, 0.0, -1e6]}}
OBJECTIVES = [
    {"name": "work", "type": "compliance"},
    {"name": "material", "type": "volume_fraction"},
    {"name": "stress", "type": "stress_norm", "patch": "top", "power": 8.0},
]
TABLES = [
    {"name": "reaction", "source": {"type": "solidReaction", "patch": "clamp"}},
    {
        "name": "stress",
        "source": {"type": "solidField", "field": "von_mises"},
        "pipeline": [{"type": "volIntegrate"}],
    },
    {
        "name": "deflection",
        "source": {"type": "solidPatch", "field": "D", "patch": "load"},
        "pipeline": [{"type": "mag"}, {"type": "max"}],
    },
]


@pytest.fixture(scope="module")
def mesh(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A beam 4 x 2 x 1.5 m of cubes; ``load`` is the last row of facets of the top."""
    gmsh = pytest.importorskip("gmsh")
    path: Path = tmp_path_factory.mktemp("mesh") / "beam.msh"
    nx, ny, nz = CELLS
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        for x, length in ((0.0, 0.5 * (nx - 1)), (0.5 * (nx - 1), 0.5)):
            face = occ.addRectangle(x, 0, 0, length, 0.5 * ny)
            occ.extrude([(2, face)], 0, 0, 0.5 * nz, numElements=[nz], recombine=True)
        occ.removeAllDuplicates()
        occ.synchronize()
        groups: dict[str, list[int]] = {"clamp": [], "load": [], "top": []}
        for _, surface in gmsh.model.getEntities(2):
            x, _, z = occ.getCenterOfMass(2, surface)
            if x < 1e-9:
                groups["clamp"].append(surface)
            elif z > 0.5 * nz - 1e-9:
                groups["load" if x > 0.5 * (nx - 1) else "top"].append(surface)
        for tag, (name, surfaces) in enumerate(groups.items(), start=1):
            gmsh.model.addPhysicalGroup(2, surfaces, tag, name=name)
        gmsh.model.addPhysicalGroup(3, [v for _, v in gmsh.model.getEntities(3)], 1, name="beam")
        for _, line in gmsh.model.getEntities(1):
            length = occ.getMass(1, line)
            gmsh.model.mesh.setTransfiniteCurve(line, round(length / 0.5) + 1)
        for _, surface in gmsh.model.getEntities(2):
            gmsh.model.mesh.setTransfiniteSurface(surface)
            gmsh.model.mesh.setRecombine(2, surface)
        gmsh.model.mesh.generate(3)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _solve(
    case: Path,
    mesh: Union[Path, dict[str, Any]],
    processes: int,
    values: np.ndarray,
    radius: float = 0.8,
    solver: str = "iterative",
    gradients: Optional[list[dict[str, Any]]] = None,
    patches: dict[str, Any] = PATCHES,
) -> subprocess.CompletedProcess[str]:
    density = {"file": "constant/density.npy", "filter_radius": radius}
    mechanical = {"patches": patches, "linear_solver": solver, "density": density}
    files = {
        "system/controlDict.yaml": CONTROL,
        "system/postProcess.yaml": {"tables": TABLES if "clamp" in patches else []},
        "system/adjoint.yaml": {"gradients": OBJECTIVES if gradients is None else gradients},
        "constant/solid.yaml": {
            "mesh": mesh
            if isinstance(mesh, dict)
            else {"type": "gmsh", "path": str(mesh), "gdim": 3},
            "mechanical": mechanical,
        },
    }
    for name, content in files.items():
        (case / name).parent.mkdir(parents=True, exist_ok=True)
        (case / name).write_text(yaml.safe_dump(content))
    np.save(case / "constant/density.npy", values)
    assert MPIRUN is not None
    command = [MPIRUN, "--oversubscribe", "--bind-to", "none", "-n", str(processes)]
    command += ["neofoam", "solver", "fenicsxsolid"]
    return subprocess.run(command, cwd=case, capture_output=True, text=True, timeout=120)


def _solved(case: Path, *args: Any, **options: Any) -> dict[str, dict[str, np.ndarray]]:
    run = _solve(case, *args, **options)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    return {path.stem: dict(np.load(path)) for path in (case / "results/gradients").glob("*.npz")}


def _values() -> np.ndarray:
    """Half the cells nearly empty: the contrast of an optimised part."""
    rng = np.random.default_rng(1)
    return np.where(rng.random(np.prod(CELLS)) < 0.5, 0.05, 1.0)


def _written_density(case: Path) -> np.ndarray:
    """The filtered density of the output by the cells' place: centre x, y, z and value."""
    with h5py.File(case / "results/solid.vtkhdf") as file:
        data = {name: np.asarray(file["VTKHDF"][name]) for name in ("Points", "Connectivity")}
        points_per_part = np.asarray(file["VTKHDF/NumberOfPoints"])
        cells_per_part = np.asarray(file["VTKHDF/NumberOfCells"])
        density = np.asarray(file["VTKHDF/CellData/density"])
    first = np.repeat(np.cumsum(points_per_part) - points_per_part, cells_per_part)
    corners = data["Connectivity"].reshape(-1, 8) + first[:, None]
    centres = data["Points"][corners].mean(axis=1).round(6)
    rows = np.column_stack([centres, density])
    return rows[np.lexsort(rows[:, :3].T)]


@pytest.mark.parametrize("solver", ["iterative", "direct"])
@pytest.mark.parametrize("radius", [0.0, 0.8], ids=["no_filter", "filter"])
def test_four_processes_give_the_result_of_one(
    radius: float, solver: str, mesh: Path, tmp_path: Path
) -> None:
    one, four = (_solved(tmp_path / str(n), mesh, n, _values(), radius, solver) for n in (1, 4))

    assert set(four) == {"work", "material", "stress"}
    for name, arrays in one.items():
        assert (
            set(four[name])
            == set(arrays)
            == {"value", "density"} | ({"nodes"} if radius == 0.0 else set())
        )
        for key, expected in arrays.items():
            np.testing.assert_allclose(
                four[name][key], expected, atol=1e-7 * np.abs(expected).max(), err_msg=name + key
            )
    density = _written_density(tmp_path / "1")
    assert len(density) == np.prod(CELLS)
    np.testing.assert_allclose(_written_density(tmp_path / "4"), density, atol=1e-12)
    for table in TABLES:  # one row, of all processes
        file = f"postProcessing/{table['name']}.csv"
        rows, expected = (
            np.loadtxt(tmp_path / n / file, delimiter=",", skiprows=1, ndmin=2) for n in "41"
        )
        assert len(rows) == len(expected) == 1
        np.testing.assert_allclose(rows, expected, atol=1e-6 * np.abs(expected).max())
        if table["name"] == "reaction":
            assert expected[0, -1] == pytest.approx(1e6 * 0.5 * 2.0, rel=1e-6)


def test_the_gradients_match_a_central_difference_on_four_processes(
    mesh: Path, tmp_path: Path
) -> None:
    values, step = np.clip(_values(), 0.1, 0.9), 1e-3
    direction = np.random.default_rng(2).uniform(-1.0, 1.0, len(values))

    solved = _solved(tmp_path / "base", mesh, 4, values)

    above, below = (
        _solved(tmp_path / str(sign), mesh, 4, values + sign * step * direction) for sign in (1, -1)
    )
    for name, arrays in solved.items():
        difference = (above[name]["value"] - below[name]["value"]) / (2 * step)
        assert arrays["density"] @ direction == pytest.approx(difference, rel=1e-4), name


@pytest.mark.parametrize("processes", [1, 4])
@pytest.mark.parametrize("layout", ["flanges", "blocks"])
def test_the_iterative_solver_converges_on_an_optimised_layout(
    layout: str, processes: int, tmp_path: Path
) -> None:
    """Both layouts stopped CG with an indefinite preconditioner under a Chebyshev smoother."""
    cells = (24, 12, 6)
    size = 1 / 12
    z, y, x = np.meshgrid(*[(np.arange(n) + 0.5) * size for n in cells[::-1]], indexing="ij")
    values = {
        "flanges": np.abs(2 * y - 1) ** 6,
        "blocks": (np.floor(4 * x) + np.floor(4 * y) + np.floor(4 * z)) % 2,
    }[layout].ravel()
    box = {"type": "box", "lengths": [n * size for n in cells], "cells": list(cells)}
    patches = {"xmin": {"type": "fixed"}, "xmax": {"type": "traction", "value": [0.0, -3e4, 0.0]}}
    options: dict[str, Any] = {"gradients": OBJECTIVES[:1], "patches": patches}
    options["radius"] = 1.5 * size

    direct, iterative = (
        _solved(tmp_path / solver, box, n, values, solver=solver, **options)["work"]
        for solver, n in (("direct", 1), ("iterative", processes))
    )

    assert iterative["value"] == pytest.approx(float(direct["value"]), rel=1e-7)
    np.testing.assert_allclose(
        iterative["density"], direct["density"], atol=1e-6 * np.abs(direct["density"]).max()
    )


def test_an_error_on_one_process_ends_the_run(tmp_path: Path) -> None:
    """Only the first process reads the mesh; the others wait for it."""
    run = _solve(tmp_path, tmp_path / "missing.msh", 4, _values())

    assert run.returncode != 0
    assert "missing.msh" in run.stderr + run.stdout
