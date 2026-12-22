"""Contact (penalty, Nitsche, flexibility) and materials per body, on two stacked blocks (gmsh).

Pressed together, the blocks carry the load through the contact: uniaxial stress p everywhere and
the contact force p * A. Pulled apart, the contact opens and the lower block stays unloaded. Two
materials in series (one glued body) stretch by the sum of their parts."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
gmsh = pytest.importorskip("gmsh")

import ufl  # noqa: E402
from dolfinx import fem  # noqa: E402

from neofoam_fem.fields.bc import Displacement, FixedComponents, Traction  # noqa: E402
from neofoam_fem.mesh.configs import GmshFile  # noqa: E402
from neofoam_fem.solid.configs import Contact, Material, MechanicalSettings, SolidCase  # noqa: E402
from neofoam_fem.solid.region import SolidRegion  # noqa: E402

L, H, P = 0.01, 0.01, 1e6  # m, m, Pa
STEEL = Material(E=200e9, nu=0.3)
SOFT = Material(E=50e9, nu=0.3)


def _blocks(path: Path, glued: bool) -> Path:
    """Two cubes L x L x H on top of each other; glued: one conforming mesh, else two bodies."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        lower = gmsh.model.occ.addBox(0, 0, 0, L, L, H)
        upper = gmsh.model.occ.addBox(0, 0, H, L, L, H)
        if glued:
            gmsh.model.occ.fragment([(3, lower)], [(3, upper)])
        gmsh.model.occ.synchronize()
        names: dict[str, list[int]] = {}
        for _, s in gmsh.model.getEntities(2):
            z = gmsh.model.occ.getCenterOfMass(2, s)[2]
            body = gmsh.model.getAdjacencies(2, s)[0]
            if abs(z) < 1e-12:
                names.setdefault("bottom", []).append(s)
            elif abs(z - 2 * H) < 1e-12:
                names.setdefault("top", []).append(s)
            elif abs(z - H) < 1e-12:
                names.setdefault("upper_face" if body[0] == upper else "lower_face", []).append(s)
            else:
                names.setdefault("sides", []).append(s)
        for tag, (name, surfaces) in enumerate(names.items(), start=1):
            gmsh.model.addPhysicalGroup(2, surfaces, tag, name=name)
        gmsh.model.addPhysicalGroup(3, [lower], 1, name="lower")
        gmsh.model.addPhysicalGroup(3, [upper], 2, name="upper")
        gmsh.option.setNumber("Mesh.MeshSizeMax", L / 4)
        gmsh.model.mesh.generate(3)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _support() -> dict:  # type: ignore[type-arg]
    # lower block on the ground; x and y held on one side each (no rigid motion, no restraint)
    return {"bottom": FixedComponents(components=("x", "y", "z"))}


def _contact_case(
    path: Path, traction: float, linear_solver: str = "direct", method: str = "penalty"
) -> SolidRegion:
    mech = MechanicalSettings(
        degree=2,
        linear_solver=linear_solver,  # type: ignore[arg-type]
        patches={**_support(), "top": Traction(value=(0.0, 0.0, traction))},
        contact=[
            Contact(
                slave="upper_face",
                master="lower_face",
                penalty=100.0,
                method=method,  # type: ignore[arg-type]
            )
        ],
    )
    case = SolidCase(mesh=GmshFile(path=path, gdim=3), material=STEEL, mechanical=mech)
    return SolidRegion(case)


def test_pressed_blocks_carry_the_load_through_the_contact(tmp_path: Path) -> None:
    region = _contact_case(_blocks(tmp_path / "blocks.msh", glued=False), -P)
    region.mechanical.solve()
    result = region.mechanical.contact_result

    assert result.converged
    assert result.active > 0.9 * result.candidates  # edge nodes may lift a little
    assert result.force == pytest.approx(P * L * L, rel=1e-3)
    # the clamped bottom adds lateral restraint near the ground: compare in the upper block
    vm = region.mechanical.von_mises()
    x = vm.function_space.tabulate_dof_coordinates()
    upper = (x[:, 2] > 1.3 * H) & (x[:, 2] < 1.7 * H)
    assert np.median(vm.x.array[upper]) == pytest.approx(P, rel=0.02)
    # penalty penetration: small against the elastic shortening P H / E
    assert -result.min_gap < 0.05 * P * H / STEEL.E


def test_pulled_blocks_separate(tmp_path: Path) -> None:
    path = _blocks(tmp_path / "blocks.msh", glued=False)
    mech = MechanicalSettings(
        degree=1,
        patches={
            **_support(),
            "top": Traction(value=(0.0, 0.0, P)),
            "sides": FixedComponents(components=("x", "y")),
        },
        contact=[Contact(slave="upper_face", master="lower_face")],
    )
    region = SolidRegion(
        SolidCase(mesh=GmshFile(path=path, gdim=3), material=STEEL, mechanical=mech)
    )
    region.mechanical.solve()
    result = region.mechanical.contact_result

    assert result.converged
    assert result.active == 0
    assert result.force == 0.0


def test_two_materials_in_series_stretch_by_the_sum(tmp_path: Path) -> None:
    path = _blocks(tmp_path / "glued.msh", glued=True)
    # nu = 0: no lateral strain, so the bottom may be held in all directions without restraint
    mech = MechanicalSettings(
        degree=1,
        patches={
            "bottom": FixedComponents(components=("x", "y", "z")),
            "top": Traction(value=(0.0, 0.0, P)),
        },
    )
    case = SolidCase(
        mesh=GmshFile(path=path, gdim=3),
        material=Material(E=STEEL.E, nu=0.0),
        materials={"upper": Material(E=SOFT.E, nu=0.0)},
        mechanical=mech,
    )
    region = SolidRegion(case)
    region.mechanical.solve()

    u = region.mechanical.u.x.array.reshape(-1, 3)
    x = region.mechanical.V.tabulate_dof_coordinates()
    top = np.isclose(x[:, 2], 2 * H)
    expected = P * H / STEEL.E + P * H / SOFT.E
    assert np.mean(u[top, 2]) == pytest.approx(expected, rel=1e-6)


def test_the_iterative_solver_gives_the_direct_solution(tmp_path: Path) -> None:
    """CG + AMG starts each active-set pass from the last one and keeps its preconditioner
    while few nodes switch; the result is the direct solver's."""
    path = _blocks(tmp_path / "blocks.msh", glued=False)
    results = {}
    for solver in ("direct", "iterative"):
        region = _contact_case(path, traction=-P, linear_solver=solver)
        region.mechanical.solve()  # type: ignore[union-attr]
        results[solver] = region.mechanical.contact_result  # type: ignore[union-attr]

    direct, iterative = results["direct"], results["iterative"]
    assert iterative.converged
    assert iterative.force == pytest.approx(direct.force, rel=1e-6)
    assert iterative.active == direct.active
    assert len(iterative.linear_iterations) == iterative.iterations
    assert 1 <= iterative.preconditioner_setups <= iterative.iterations


@pytest.mark.parametrize("linear_solver", ["direct", "iterative"])
def test_nitsche_contact_carries_the_load(tmp_path: Path, linear_solver: str) -> None:
    pytest.importorskip("dolfinx_contact")
    path = _blocks(tmp_path / "blocks.msh", glued=False)
    region = _contact_case(path, -P, linear_solver, method="nitsche")
    region.mechanical.solve()
    result = region.mechanical.contact_result

    assert result.converged
    assert result.force == pytest.approx(P * L * L, rel=1e-6)
    assert -result.min_gap < 0.01 * P * H / STEEL.E
    vm = region.mechanical.von_mises()
    x = vm.function_space.tabulate_dof_coordinates()
    upper = (x[:, 2] > 1.3 * H) & (x[:, 2] < 1.7 * H)
    assert np.median(vm.x.array[upper]) == pytest.approx(P, rel=0.02)
    # no compliance of the interface: the same shortening as one glued body
    glued = SolidRegion(
        SolidCase(
            mesh=GmshFile(path=_blocks(tmp_path / "glued.msh", glued=True), gdim=3),
            material=STEEL,
            mechanical=MechanicalSettings(
                degree=2, patches={**_support(), "top": Traction(value=(0.0, 0.0, -P))}
            ),
        )
    )
    glued.mechanical.solve()
    assert _top_displacement(region) == pytest.approx(_top_displacement(glued), rel=1e-3)


def _top_displacement(region: SolidRegion) -> float:
    z = region.mechanical.V.tabulate_dof_coordinates()[:, 2]
    u_z = region.mechanical.u.x.array.reshape(-1, 3)[:, 2]
    return float(u_z[np.isclose(z, 2 * H)].mean())


def _nitsche_region(
    path: Path,
    patches: dict,  # type: ignore[type-arg]
    friction: float = 0.0,
    linear_solver: str = "direct",
) -> SolidRegion:
    contact = Contact(slave="upper_face", master="lower_face", method="nitsche", friction=friction)
    mech = MechanicalSettings(
        degree=1, linear_solver=linear_solver, patches={**_support(), **patches}, contact=[contact]
    )
    return SolidRegion(SolidCase(mesh=GmshFile(path=path, gdim=3), material=STEEL, mechanical=mech))


def test_nitsche_lifted_block_separates(tmp_path: Path) -> None:
    pytest.importorskip("dolfinx_contact")
    lift = 1e-6
    path = _blocks(tmp_path / "blocks.msh", glued=False)
    region = _nitsche_region(path, {"top": Displacement(value=(0.0, 0.0, lift))})
    region.mechanical.solve()
    result = region.mechanical.contact_result

    assert result.converged
    assert result.active == 0
    assert result.force == 0.0
    assert result.min_gap == pytest.approx(lift, rel=1e-3)


@pytest.mark.parametrize("friction", [0.2, 0.5])
def test_nitsche_friction_drags_up_to_mu_times_the_load(tmp_path: Path, friction: float) -> None:
    """The top is pressed down and shifted far enough to slide: the drag is mu N."""
    pytest.importorskip("dolfinx_contact")
    path = _blocks(tmp_path / "blocks.msh", glued=False)
    press, shift = 1e-7, 1e-6
    region = _nitsche_region(path, {"top": Displacement(value=(shift, 0.0, -press))}, friction)
    region.mechanical.solve()
    result = region.mechanical.contact_result
    assert result.converged

    problem = region.mechanical
    reaction = fem.assemble_vector(fem.form(ufl.action(problem.a, problem.u))).array
    facets = region.mesh.facets("bottom")
    dofs = fem.locate_dofs_topological(problem.V, 2, facets)
    drag, _, normal = np.abs(reaction.reshape(-1, 3)[dofs].sum(axis=0))
    assert normal == pytest.approx(result.force, rel=1e-5)
    assert drag == pytest.approx(friction * normal, rel=0.02)


PARALLEL = """
import json, sys
import ufl
from dolfinx import fem
from mpi4py import MPI
from neofoam_fem.solid.configs import SolidCase
from neofoam_fem.solid.region import SolidRegion

region = SolidRegion(SolidCase.model_validate_json(open(sys.argv[1]).read()))
region.mechanical.solve()
u, result = region.mechanical.u, region.mechanical.contact_result
square = MPI.COMM_WORLD.allreduce(fem.assemble_scalar(fem.form(ufl.inner(u, u) * region.dx)))
if MPI.COMM_WORLD.rank == 0:
    print("RESULT", json.dumps({**vars(result), "square": square}))
"""


@pytest.mark.parametrize("linear_solver", ["direct", "iterative"])
def test_nitsche_contact_is_the_same_in_parallel(tmp_path: Path, linear_solver: str) -> None:
    """Pressed and sliding with friction, on 1, 2 and 3 processes."""
    pytest.importorskip("dolfinx_contact")
    mpirun = shutil.which("mpirun", path=str(Path(sys.executable).parent)) or shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("no mpirun")
    top = Displacement(value=(1e-6, 0.0, -1e-7))
    region = _nitsche_region(
        _blocks(tmp_path / "blocks.msh", glued=False), {"top": top}, 0.2, linear_solver
    )
    case = tmp_path / "case.json"
    case.write_text(region.case.model_dump_json())
    runs = []
    for processes in (1, 2, 3):
        command = [mpirun, "--oversubscribe", "--bind-to", "none", "-n", str(processes)]
        command += [sys.executable, "-c", PARALLEL, str(case)]
        out = subprocess.run(command, capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr[-2000:]
        line = next(x for x in out.stdout.splitlines() if x.startswith("RESULT"))
        runs.append(json.loads(line.removeprefix("RESULT")))
    # the inexact Krylov steps leave about 1e-4 in the force, on one process as on three
    accuracy = 1e-6 if linear_solver == "direct" else 1e-3
    for run in runs:
        assert run["converged"]
        assert run["candidates"] == runs[0]["candidates"]
        assert run["active"] == runs[0]["active"]
        for key in ("force", "min_gap", "square"):
            assert run[key] == pytest.approx(runs[0][key], rel=accuracy), key


def test_friction_needs_the_nitsche_method() -> None:
    with pytest.raises(ValueError, match="nitsche"):
        MechanicalSettings(contact=[Contact(slave="a", master="b", friction=0.2)])


def test_flexibility_contact_carries_the_load_without_penetration(tmp_path: Path) -> None:
    """The upper block is held by the contact alone: its free rigid motions are unknowns."""
    region = _contact_case(_blocks(tmp_path / "blocks.msh", glued=False), -P, method="flexibility")
    region.mechanical.solve()
    result = region.mechanical.contact_result

    assert result.converged
    assert result.force == pytest.approx(P * L * L, rel=1e-9)
    assert result.min_gap > -1e-15
    vm = region.mechanical.von_mises()
    x = vm.function_space.tabulate_dof_coordinates()
    upper = (x[:, 2] > 1.3 * H) & (x[:, 2] < 1.7 * H)
    assert np.median(vm.x.array[upper]) == pytest.approx(P, rel=0.02)


def test_flexibility_lifted_block_separates(tmp_path: Path) -> None:
    lift = 1e-6
    path = _blocks(tmp_path / "blocks.msh", glued=False)
    mech = MechanicalSettings(
        degree=1,
        patches={**_support(), "top": Displacement(value=(0.0, 0.0, lift))},
        contact=[Contact(slave="upper_face", master="lower_face", method="flexibility")],
    )
    region = SolidRegion(
        SolidCase(mesh=GmshFile(path=path, gdim=3), material=STEEL, mechanical=mech)
    )
    region.mechanical.solve()
    result = region.mechanical.contact_result

    assert result.converged
    assert result.active == 0
    assert result.force == 0.0
    assert result.min_gap == pytest.approx(lift, rel=1e-3)


def test_flexibility_solves_another_gap_without_a_new_factorisation(tmp_path: Path) -> None:
    """A gap in one half of the interface moves the load to the other half, up to a tilt."""
    region = _contact_case(_blocks(tmp_path / "blocks.msh", glued=False), -P, method="flexibility")
    contact = region.mechanical._contact
    half = contact.x[:, 0] > L / 2
    contact.gap0[half] += 1e-6
    region.mechanical.solve()
    result = region.mechanical.contact_result

    assert result.converged
    assert result.force == pytest.approx(P * L * L, rel=1e-9)
    # moment balance: the resultant stays on the axis, so some of the far half must close
    centre = (contact.force @ contact.x[:, :2]) / contact.force.sum()
    assert centre == pytest.approx([L / 2, L / 2], rel=1e-6)
    assert contact.force[half].sum() < 0.5001 * result.force
    assert contact.gap[half].max() > 1e-7
