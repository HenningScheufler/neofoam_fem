"""Frictionless penalty contact and materials per body, on two stacked blocks (gmsh, two volumes).

Pressed together, the blocks carry the load through the contact: uniaxial stress p everywhere and
the contact force p * A. Pulled apart, the contact opens and the lower block stays unloaded. Two
materials in series (one glued body) stretch by the sum of their parts."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
gmsh = pytest.importorskip("gmsh")

from neofoam_mechanics.io import (  # noqa: E402
    Contact,
    FixedComponents,
    GmshFile,
    Material,
    MechanicalSettings,
    SolidCase,
    Traction,
)
from neofoam_mechanics.solid import SolidRegion  # noqa: E402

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


def _contact_case(path: Path, traction: float, linear_solver: str = "direct") -> SolidRegion:
    mech = MechanicalSettings(
        degree=2,
        linear_solver=linear_solver,  # type: ignore[arg-type]
        patches={**_support(), "top": Traction(value=(0.0, 0.0, traction))},
        contact=[Contact(slave="upper_face", master="lower_face", penalty=100.0)],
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
