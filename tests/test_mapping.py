"""Interface mapping between non-matching patches: nearest neighbour (the stack's mapping),
the lumped L2 projection (conservative on coinciding surfaces) and force summation."""

import numpy as np
import pytest

from neofoam_mechanics.mapping import (
    NearestNeighbour,
    Projection,
    SurfaceMesh,
    conservative_forces,
    create_mapping,
)


def _grid_faces(n: int, size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Centres and areas of an n x n grid of faces on [0, size]^2 at z = 0."""
    s = (np.arange(n) + 0.5) * size / n
    x, y = np.meshgrid(s, s, indexing="ij")
    centres = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], axis=1)
    return centres, np.full(n * n, (size / n) ** 2)


def _triangle_surface(n: int, size: float = 1.0) -> SurfaceMesh:
    s = np.linspace(0, size, n + 1)
    x, y = np.meshgrid(s, s, indexing="ij")
    points = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    tris = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = (
                i * (n + 1) + j,
                (i + 1) * (n + 1) + j,
                (i + 1) * (n + 1) + j + 1,
                i * (n + 1) + j + 1,
            )
            tris += [(a, b, c), (a, c, d)]
    return SurfaceMesh(points, np.array(tris))


def test_nearest_neighbour_on_an_arc() -> None:
    t_src = np.linspace(0, np.pi / 2, 200)
    t_tgt = np.linspace(0, np.pi / 2, 37)
    src = np.stack([np.cos(t_src), np.sin(t_src)], axis=1)
    tgt = np.stack([np.cos(t_tgt), np.sin(t_tgt)], axis=1)
    f = lambda p: 2 * p[:, 0] + 3 * p[:, 1]  # noqa: E731

    mapped = NearestNeighbour(src, tgt).map(f(src))

    # error below |grad f| times half the source spacing
    spacing = np.pi / 2 / 199
    assert np.max(np.abs(mapped - f(tgt))) <= np.hypot(2, 3) * spacing / 2 + 1e-12
    # vectors map row-wise
    vec = NearestNeighbour(src, tgt).map(np.stack([f(src), -f(src)], axis=1))
    assert np.allclose(vec[:, 0], -vec[:, 1])


def test_projection_reproduces_constants_and_conserves_the_integral() -> None:
    centres, areas = _grid_faces(48)
    surface = _triangle_surface(7)
    projection = Projection(centres, surface)

    assert np.allclose(projection.map(np.full(len(centres), 3.5)), 3.5)
    assert projection.lumped_mass.sum() == pytest.approx(1.0)
    assert surface.facet_measures().sum() == pytest.approx(1.0)

    f = 1.0 + centres[:, 0] ** 2 + np.sin(3 * centres[:, 1])
    v = projection.map(f)
    source_integral = np.sum(areas * f)
    target_integral = np.sum(projection.lumped_mass * v)  # = integral of the P1 field
    assert target_integral == pytest.approx(source_integral, rel=2e-3)
    # nearest neighbour onto the coarse nodes does not conserve it
    nn = NearestNeighbour(centres, surface.points).map(f)
    assert abs(np.sum(projection.lumped_mass * nn) - source_integral) > 5 * abs(
        target_integral - source_integral
    )


def test_projection_onto_quads_and_vectors() -> None:
    centres, _ = _grid_faces(30)
    s = np.linspace(0, 1, 5)
    x, y = np.meshgrid(s, s, indexing="ij")
    points = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    quads = [
        (i * 5 + j, (i + 1) * 5 + j, (i + 1) * 5 + j + 1, i * 5 + j + 1)
        for i in range(4)
        for j in range(4)
    ]
    surface = SurfaceMesh(points, np.array(quads))
    traction = np.stack([np.ones(len(centres)), -2 * np.ones(len(centres))], axis=1)

    mapped = create_mapping("projection", centres, surface).map(traction)

    assert mapped.shape == (25, 2)
    assert np.allclose(mapped, [1.0, -2.0])
    assert surface.facet_measures().sum() == pytest.approx(1.0)


def test_conservative_forces_keep_the_total() -> None:
    rng = np.random.default_rng(1)
    src, tgt = rng.random((500, 3)), rng.random((40, 3))
    forces = rng.normal(size=(500, 3))

    mapped = conservative_forces(src, tgt, forces)

    assert np.allclose(mapped.sum(axis=0), forces.sum(axis=0))


def test_mapping_dimension_mismatch_is_refused() -> None:
    with pytest.raises(ValueError):
        NearestNeighbour(np.zeros((3, 2)), np.zeros((3, 3)))
