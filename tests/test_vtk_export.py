"""The dolfinx mesh as NeoFOAM's ``MeshExport`` (P1 and P2 geometry), and the solid's VTKHDF
output: through ``neofoam.io.vtkhdf.VtkHdfWriter`` when neofoam has it, else the local
fallback."""

import gc
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from dolfinx import mesh as dmesh  # noqa: E402
from mpi4py import MPI  # noqa: E402

from neofoam_mechanics.io import (  # noqa: E402
    FixedTemperature,
    Material,
    Rectangle,
    SolidCase,
    ThermalSettings,
)
from neofoam_mechanics.vtk_export import DolfinxMeshExport  # noqa: E402


def _check(export: DolfinxMeshExport, nodes: int, vtk_type: int) -> None:
    points, conn = export.points(), export.connectivity()
    offsets, types = export.offsets(), export.cell_types()
    assert points.ndim == 2 and points.shape[1] == 3 and points.dtype == float
    assert conn.dtype == np.int64 and offsets.dtype == np.int64 and types.dtype == np.uint8
    assert len(offsets) == export.n_cells + 1 and len(types) == export.n_cells
    assert offsets[0] == 0 and offsets[-1] == len(conn)
    assert np.all(np.diff(offsets) == nodes)
    assert np.all(types == vtk_type)
    assert np.all((conn >= 0) & (conn < len(points)))  # a process may own no cells
    index_map = export.V.dofmap.index_map
    assert len(points) == index_map.size_local + index_map.num_ghosts


@pytest.mark.parametrize(
    "cell, nodes, vtk_type",
    [(dmesh.CellType.triangle, 3, 5), (dmesh.CellType.quadrilateral, 4, 9)],
)
def test_p1_mesh(cell: dmesh.CellType, nodes: int, vtk_type: int) -> None:
    msh = dmesh.create_unit_square(MPI.COMM_WORLD, 3, 2, cell)
    export = DolfinxMeshExport(msh)
    _check(export, nodes, vtk_type)
    assert np.all(export.points()[:, 2] == 0.0)
    if MPI.COMM_WORLD.size == 1:
        assert export.n_cells == (12 if nodes == 3 else 6) and len(export.points()) == 12


def test_quad_cells_are_in_vtk_order() -> None:
    """VTK's quad goes around the cell, dolfinx's is tensor-product: no diagonal edges."""
    msh = dmesh.create_unit_square(MPI.COMM_WORLD, 2, 2, dmesh.CellType.quadrilateral)
    export = DolfinxMeshExport(msh)
    x = export.points()[export.connectivity().reshape(-1, 4)][:, :, :2]
    edges = np.linalg.norm(x - np.roll(x, -1, axis=1), axis=2)
    assert np.allclose(edges, 0.5)


def test_hexahedra() -> None:
    msh = dmesh.create_unit_cube(MPI.COMM_WORLD, 2, 1, 1, dmesh.CellType.hexahedron)
    _check(DolfinxMeshExport(msh), 8, 12)


def test_p2_geometry_exports_its_vertices() -> None:
    """A mesh with quadratic (6-node) triangles exports its linear cells over its vertices."""
    import basix.ufl
    import ufl

    coord = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 2, shape=(2,)))
    if MPI.COMM_WORLD.rank == 0:
        # two triangles of the unit square; nodes: vertices, then edge midpoints (dolfinx order)
        x = np.array(
            [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5], [0, 0.5], [0.5, 0], [1, 0.5], [0.5, 1]],
            dtype=float,
        )
        cells = np.array([[0, 1, 2, 4, 5, 6], [1, 3, 2, 8, 4, 7]], dtype=np.int64)
    else:
        x, cells = np.zeros((0, 2)), np.zeros((0, 6), dtype=np.int64)
    msh = dmesh.create_mesh(MPI.COMM_WORLD, cells, coord, x)
    assert msh.geometry.cmap.degree == 2
    export = DolfinxMeshExport(msh)
    _check(export, 3, 5)
    if MPI.COMM_WORLD.size == 1:
        assert export.n_cells == 2 and len(export.points()) == 4


# --------------------------------------------------------------------------------------------
# the solid's output (region.py needs neofoam)


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    """Rank 0's ``tmp_path`` on every rank (one case under ``mpirun``); collects garbage on
    every rank at the same point (the previous tests' dolfinx objects)."""
    gc.collect()
    return Path(MPI.COMM_WORLD.bcast(str(tmp_path), root=0))


def _solid_model(tmp_path: Path):  # noqa: ANN202
    pytest.importorskip("neofoam.framework.coupling", exc_type=ImportError)
    from neofoam_mechanics.region import SolidModel

    case = SolidCase(
        mesh=Rectangle(lengths=(1.0, 0.5), cells=(4, 2)),
        material=Material(k=1.0, rho=1.0, cp=1.0),
        thermal=ThermalSettings(
            transient=True,
            patches={"xmin": FixedTemperature(T=400.0), "xmax": FixedTemperature(T=300.0)},
            T_init=300.0,
        ),
    )
    return SolidModel(case, tmp_path, MPI.COMM_WORLD)


def _two_steps(model) -> None:  # noqa: ANN001
    for t in (0.1, 0.2):
        model.start_step()
        model.solve(0.1)
        model.write(t)


def _read_last_T(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """As examples/flow_over_heated_plate/compare.py reads it (one part)."""
    import h5py

    with h5py.File(path) as f:
        root = f["VTKHDF"]
        points = root["Points"][:]
        n = len(points)
        offset = int(root["Steps/PointDataOffsets/T"][-1])
        T = root["PointData/T"][offset : offset + n]
        times = root["Steps/Values"][:]
    return points, T, times


@pytest.mark.neofoam
def test_output_through_neofoam_vtkhdf_writer(case_dir: Path) -> None:
    tmp_path = case_dir
    pytest.importorskip("neofoam.io.vtkhdf", exc_type=ImportError)
    model = _solid_model(tmp_path)
    _two_steps(model)
    path = tmp_path / "results" / "solid.vtkhdf"
    assert model.results == path and path.is_file()
    if MPI.COMM_WORLD.size > 1:  # one part per process in one file
        import h5py

        if MPI.COMM_WORLD.rank == 0:
            with h5py.File(path) as f:
                assert len(f["VTKHDF/NumberOfPoints"]) == MPI.COMM_WORLD.size
                assert list(f["VTKHDF/Steps/NumberOfParts"]) == [MPI.COMM_WORLD.size] * 2
        assert not list(path.parent.glob("solid_*.vtkhdf"))
        return
    points, T, times = _read_last_T(path)
    assert np.allclose(times, [0.1, 0.2])
    assert points.shape == (15, 3) and T.shape == (15,)
    assert np.allclose(T, model.region.thermal.T.x.array)  # P1: the same dofs
    assert 300.0 <= T.min() and T.max() <= 400.0 + 1e-9


@pytest.mark.neofoam
def test_output_falls_back_to_the_local_writer(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path = case_dir
    model = _solid_model(tmp_path)
    monkeypatch.setitem(sys.modules, "neofoam.io.vtkhdf", None)  # import fails
    _two_steps(model)
    name = "solid.vtkhdf" if MPI.COMM_WORLD.size == 1 else f"solid_{MPI.COMM_WORLD.rank}.vtkhdf"
    assert model.results == tmp_path / "results" / name and model.results.is_file()
    points, T, times = _read_last_T(model.results)
    assert np.allclose(times, [0.1, 0.2]) and len(T) == len(points)
