import subprocess
import sys
from pathlib import Path

import pytest

from neofoam_fem.io.case_config import load_split_case
from neofoam_fem.io.field_io import FieldIO, UniformData, write_uniform


def test_uniform_fields_and_csv(tmp_path: Path):
    for folder in ("constant", "system", "0"):
        (tmp_path / folder).mkdir()
    (tmp_path / "constant/solid.yaml").write_text(
        "mesh: {type: rectangle}\nthermal: {transient: true}\nmechanical: {}\n"
    )
    (tmp_path / "system/numerics.yaml").write_text("thermal: {}\nmechanical: {}\n")
    (tmp_path / "system/controlDict.yaml").write_text(
        "fieldIO: {reader: {type: vtkhdf, file: 0/data.vtkhdf}}\n"
    )
    (tmp_path / "0/D.yaml").write_text(
        "boundaryField:\n  xmin: {type: fixedComponents, components: [x]}\n"
        "  xmax: {type: traction}\n  ymin: {type: pressure}\n  ymax: {type: tractionFree}\n"
    )
    (tmp_path / "0/T.yaml").write_text(
        "boundaryField:\n  xmin: {type: fixedValue}\n  xmax: {type: convection}\n"
        "  ymin: {type: heatFlux}\n  ymax:\n    type: heatFlux\n"
        "    timeSeries: {file: flux.csv, timeColumn: t, valueColumn: q, period: 4}\n"
    )
    (tmp_path / "flux.csv").write_text("t,q\n0,100\n2,0\n")
    path = tmp_path / "0/data.vtkhdf"
    write_uniform(
        path,
        {
            "D/internalField": [1, 2],
            "D/xmin/value": 0.1,
            "D/xmax/traction": [3, 4],
            "D/ymin/pressure": 5,
            "T/internalField": 300,
            "T/xmin/value": 320,
            "T/xmax/h": 20,
            "T/xmax/T_inf": 290,
            "T/ymin/q": 12,
        },
    )
    case = load_split_case(tmp_path)
    assert case.mechanical.initial_displacement == (1, 2)
    assert case.mechanical.patches["xmin"].values == (0.1,)
    assert case.mechanical.patches["xmax"].value == (3, 4)
    assert case.mechanical.patches["ymin"].p == 5
    assert case.thermal.T_init == 300
    assert case.thermal.patches["xmin"].T == 320
    assert case.thermal.patches["xmax"].h == 20
    assert case.thermal.patches["ymin"].q == 12
    pulse = case.thermal.patches["ymax"]
    assert pulse.q * pulse.factor.mean(3, 5) == pytest.approx(37.5)
    with pytest.raises(ValueError, match="D/internalField"):
        UniformData(path).read("D/internalField")
    with pytest.raises(ValueError, match="missing"):
        UniformData(path).read("missing")
    (tmp_path / "0/T.yaml").write_text("boundaryField: {xmin: {type: fixedValue, T: 2}}")
    with pytest.raises(ValueError, match="Unexpected options"):
        load_split_case(tmp_path)


def test_unsupported_io():
    with pytest.raises(ValueError):
        FieldIO.model_validate({"writers": {"restart": {"type": "adiosCheckpoint"}}})
    with pytest.raises(ValueError):
        FieldIO.model_validate({"reader": {"type": "vtx", "file": "a.bp"}})


@pytest.mark.neofoam
@pytest.mark.parametrize(
    "command", [["solve"], ["thermalSolid", "-case"], ["elasticSolid", "-case"]]
)
@pytest.mark.parametrize("backend", ["vtkhdf", "vtx"])
def test_directory_entry_points(tmp_path, command, backend):
    import h5py  # noqa: PLC0415

    for folder in ("constant", "system", "0"):
        (tmp_path / folder).mkdir()
    (tmp_path / "constant/solid.yaml").write_text(
        "mesh: {type: interval, cells: 8}\nthermal: {transient: true}\n"
    )
    (tmp_path / "system/numerics.yaml").write_text("thermal: {}\n")
    (tmp_path / "system/controlDict.yaml").write_text(
        "startTime: 0\nendTime: 0.2\ndeltaT: 0.1\nwriteInterval: 1\n"
        "fieldIO:\n  reader: {type: vtkhdf, file: 0/data.vtkhdf}\n"
        f"  writers:\n    results: {{type: {backend}, file: custom/output}}\n"
    )
    (tmp_path / "0/T.yaml").write_text("boundaryField: {xmin: {type: fixedValue}}\n")
    write_uniform(tmp_path / "0/data.vtkhdf", {"T/internalField": 300, "T/xmin/value": 310})
    subprocess.run([sys.executable, "-m", "neofoam_fem.cli", *command, str(tmp_path)], check=True)
    output = tmp_path / "custom/output"
    if backend == "vtkhdf":
        with h5py.File(output) as file:
            assert file["VTKHDF/Steps/Values"][:] == pytest.approx([0.1, 0.2])
            assert file["VTKHDF/PointData/T"][:].max() == pytest.approx(310)
    else:
        assert (output / "T.bp/md.idx").stat().st_size > 0
