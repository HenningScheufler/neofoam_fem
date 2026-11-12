"""Mapping data between non-matching interface discretisations (pure numpy/scipy).

A NeoFOAM patch is a set of faces (centres, area vectors); a dolfinx patch is a set of
boundary facets with Lagrange nodes. The multiphysics stack's ``CouplingLoop`` maps with
preCICE's consistent nearest-neighbour mapping, one component at a time, built once from the
initial coordinates; :class:`NearestNeighbour` is the same mapping, for use outside the loop
(one-way couplings, post-processing, tests).

:class:`Projection` is a consistent L2 projection of piecewise-constant face data onto the
nodes of a target surface mesh with a lumped mass matrix:

    v_j = sum_q w_q phi_j(x_q) f(x_q) / sum_q w_q phi_j(x_q)

with ``x_q`` quadrature points on the target facets (``f(x_q)`` the value of the nearest
source face). It reproduces constants exactly and conserves ``integral f dA`` when the two
surfaces coincide (to the quadrature's resolution of the source faces); nearest-neighbour
does neither on a coarse target. :func:`conservative_forces` maps nodal forces (not
tractions) so their sum is kept.

    nn = NearestNeighbour(fluid_face_centres, solid_vertices)
    T_solid = nn.map(T_fluid)                      # (n,) or (n, k)
    pr = Projection(fluid_face_centres, SurfaceMesh(solid_points, solid_facets))
    h_solid = pr.map(h_fluid)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "NearestNeighbour",
    "Projection",
    "SurfaceMesh",
    "conservative_forces",
    "create_mapping",
]


def _points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError(f"points must be (n, dim), got shape {points.shape}")
    return points


class NearestNeighbour:
    """Each target point takes the value of the nearest source point (consistent)."""

    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        source, target = _points(source), _points(target)
        if source.shape[1] != target.shape[1]:
            raise ValueError(f"dimensions differ: {source.shape[1]} vs {target.shape[1]}")
        self.distance, self.index = cKDTree(source).query(target)
        self.n_source = len(source)

    def map(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if len(values) != self.n_source:
            raise ValueError(f"{len(values)} values for {self.n_source} source points")
        mapped: np.ndarray = values[self.index]
        return mapped


@dataclass
class SurfaceMesh:
    """A boundary surface: node coordinates ``(n, dim)`` and facets ``(m, k)`` of node indices
    (k = 2 segments in 2D; 3 triangles or 4 quadrilaterals in 3D, quads in cyclic order)."""

    points: np.ndarray
    facets: np.ndarray

    def __post_init__(self) -> None:
        self.points = _points(self.points)
        self.facets = np.asarray(self.facets, dtype=np.int64)

    def quadrature(self, order: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Quadrature points ``(nq, dim)``, weights ``(nq,)``, and for each point the nodes
        ``(nq, k)`` and linear shape function values ``(nq, k)`` of its facet."""
        k = self.facets.shape[1]
        if k == 2:  # Gauss-Legendre on segments
            g, w = np.polynomial.legendre.leggauss(order)
            s = 0.5 * (g + 1)
            N = np.stack([1 - s, s], axis=1)
            w = 0.5 * w
            jac = np.linalg.norm(
                self.points[self.facets[:, 1]] - self.points[self.facets[:, 0]], axis=1
            )
        elif k == 3:  # sub-triangle midpoints of a uniform refinement (order x order)
            N, w = _triangle_rule(order)
            p = self.points[self.facets]
            jac = 0.5 * _norm_cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        elif k == 4:  # split each quad into two triangles (0, 1, 2), (0, 2, 3)
            tri = SurfaceMesh(
                self.points,
                np.concatenate([self.facets[:, [0, 1, 2]], self.facets[:, [0, 2, 3]]]),
            )
            return tri.quadrature(order)
        else:
            raise ValueError(f"facets with {k} nodes are not supported")
        x = np.einsum("qk,fkd->fqd", N, self.points[self.facets]).reshape(-1, self.points.shape[1])
        weights = (jac[:, None] * w[None, :]).reshape(-1)
        nodes = np.repeat(self.facets, len(w), axis=0)
        shape = np.tile(N, (len(self.facets), 1))
        return x, weights, nodes, shape

    def facet_measures(self) -> np.ndarray:
        """Length (2D) or area (3D) of each facet."""
        p = [self.points[self.facets[:, i]] for i in range(self.facets.shape[1])]
        if len(p) == 2:
            lengths: np.ndarray = np.linalg.norm(p[1] - p[0], axis=1)
            return lengths
        area = 0.5 * _norm_cross(p[1] - p[0], p[2] - p[0])
        if len(p) == 4:
            area = area + 0.5 * _norm_cross(p[2] - p[0], p[3] - p[0])
        return area


def _norm_cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape[1] == 2:
        planar: np.ndarray = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        return planar
    spatial: np.ndarray = np.linalg.norm(np.cross(a, b), axis=1)
    return spatial


def _triangle_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric points and weights (summing to 1) of the n x n uniform sub-triangles."""
    pts, wts = [], []
    for i in range(n):
        for j in range(n - i):
            # upward sub-triangle centroid
            pts.append(((i + 1 / 3) / n, (j + 1 / 3) / n))
            wts.append(1.0)
            if i + j < n - 1:  # downward
                pts.append(((i + 2 / 3) / n, (j + 2 / 3) / n))
                wts.append(1.0)
    p = np.array(pts)
    N = np.stack([1 - p[:, 0] - p[:, 1], p[:, 0], p[:, 1]], axis=1)
    w = np.array(wts) / len(wts)
    return N, w


class Projection:
    """Lumped L2 projection of piecewise-constant source face values onto target nodes."""

    def __init__(self, source: np.ndarray, target: SurfaceMesh, order: int = 4) -> None:
        source = _points(source)
        if source.shape[1] != target.points.shape[1]:
            raise ValueError(f"dimensions differ: {source.shape[1]} vs {target.points.shape[1]}")
        x, w, nodes, shape = target.quadrature(order)
        _, self._nearest = cKDTree(source).query(x)
        self._weights = w[:, None] * shape  # (nq, k)
        self._nodes = nodes
        self._lumped = np.zeros(len(target.points))
        np.add.at(self._lumped, nodes.reshape(-1), self._weights.reshape(-1))
        self.n_source = len(source)
        self.n_target = len(target.points)

    @property
    def lumped_mass(self) -> np.ndarray:
        """``integral phi_j dA`` per target node (the node's share of the surface)."""
        return self._lumped

    def map(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if len(values) != self.n_source:
            raise ValueError(f"{len(values)} values for {self.n_source} source faces")
        f = values[self._nearest]  # (nq,) or (nq, c)
        out_shape = (self.n_target,) + values.shape[1:]
        out = np.zeros(out_shape)
        contrib = (
            self._weights[..., None] * f[:, None, ...] if f.ndim > 1 else self._weights * f[:, None]
        )
        np.add.at(out, self._nodes.reshape(-1), contrib.reshape((-1,) + values.shape[1:]))
        with np.errstate(invalid="ignore", divide="ignore"):
            lumped = self._lumped.reshape((-1,) + (1,) * (values.ndim - 1))
            return np.where(lumped > 0, out / lumped, 0.0)


def conservative_forces(source: np.ndarray, target: np.ndarray, forces: np.ndarray) -> np.ndarray:
    """Nodal forces at ``source`` points summed onto their nearest ``target`` points: the total
    force is kept (preCICE's conservative nearest-neighbour)."""
    source, target = _points(source), _points(target)
    _, index = cKDTree(target).query(source)
    forces = np.asarray(forces, dtype=float)
    out = np.zeros((len(target),) + forces.shape[1:])
    np.add.at(out, index, forces)
    return out


def create_mapping(
    kind: Literal["nearest-neighbor", "nearest-neighbour", "projection"],
    source: np.ndarray,
    target: np.ndarray | SurfaceMesh,
) -> NearestNeighbour | Projection:
    """A mapping by the name the coupling config uses (``mapping: {type: ...}``)."""
    if kind in ("nearest-neighbor", "nearest-neighbour"):
        points = target.points if isinstance(target, SurfaceMesh) else target
        return NearestNeighbour(source, points)
    if kind == "projection":
        if not isinstance(target, SurfaceMesh):
            raise ValueError("a projection needs the target surface mesh")
        return Projection(source, target)
    raise ValueError(f"unknown mapping {kind!r}")
