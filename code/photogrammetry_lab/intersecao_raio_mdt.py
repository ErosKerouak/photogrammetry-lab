"""Intersect forward unit rays with the same masked bilinear surface used in stage 10."""

from dataclasses import dataclass
import math

import numpy as np

from .interpolacao_terreno import bilinear_at_centers


TOLERANCES = {
    "unit_direction_atol": 1e-12,
    "center_snap_pixels": 1e-10,
    "polynomial_atol_m": 1e-10,
    "duplicate_distance_m": 1e-7,
    "vertical_residual_atol_m": 1e-7,
}


@dataclass(frozen=True)
class TerrainHit:
    distance_m: float
    xyz: tuple
    terrain_z_m: float
    vertical_residual_m: float


@dataclass(frozen=True)
class RayIntersections:
    hits: tuple
    state: str
    valid_intervals: int = 0
    nodata_intervals: int = 0
    coincident_intervals: tuple = ()


def _clip(interval, start, speed, lower, upper):
    if speed == 0:
        return interval if lower <= start <= upper else None
    entry, exit = sorted(((lower - start) / speed, (upper - start) / speed))
    low, high = max(interval[0], entry), min(interval[1], exit)
    return (low, high) if low <= high else None


def _crossings(low, high, position, speed, size):
    if speed == 0:
        return np.empty(0)
    lo, hi = sorted((position + low * speed, position + high * speed))
    first, last = max(1, int(np.ceil(lo))), min(size - 2, int(np.floor(hi)))
    distances = (np.arange(first, last + 1) - position) / speed
    return distances[(distances > low) & (distances < high)]


def _quadratic_roots(a, b, c):
    """Return the roots on the normalized interval and flag a coincident segment."""
    epsilon = TOLERANCES["polynomial_atol_m"]
    if abs(a) <= epsilon:
        if abs(b) <= epsilon:
            return (), abs(c) <= epsilon
        return (-c / b,), False
    discriminant = b * b - 4 * a * c
    tolerance = 4 * abs(a) * epsilon
    if discriminant < -tolerance:
        return (), False
    if abs(discriminant) <= tolerance:
        return (-b / (2 * a),), False
    q = -0.5 * (b + math.copysign(math.sqrt(discriminant), b))
    return (q / a, c / q), False


class BilinearTerrain:
    """Trace cell-center grid lines and solve each supported interval independently."""

    def __init__(self, grid, values):
        self.grid = grid
        self.values = np.asarray(values, dtype=np.float64)
        if self.values.shape != grid.shape:
            raise ValueError("As cotas precisam corresponder à grade do MDT.")
        finite = self.values[np.isfinite(self.values)]
        self.elevations = (float(finite.min()), float(finite.max())) if finite.size else None

    def _positions(self, center, direction, distances):
        xyz = center + np.asarray(distances)[..., None] * direction
        row, col = self.grid.fractional_indices(xyz[..., 0], xyz[..., 1])
        indices = np.stack((col, row), axis=-1) - .5
        nearest = np.rint(indices)
        snap = np.abs(nearest - indices) <= TOLERANCES["center_snap_pixels"]
        x, y = self.grid.xy(nearest[..., 1] + .5, nearest[..., 0] + .5)
        xyz[..., :2] = np.where(snap, np.stack((x, y), axis=-1), xyz[..., :2])
        return xyz

    def intersect(self, center, direction):
        center, direction = np.asarray(center, dtype=np.float64), np.asarray(direction, dtype=np.float64)
        norm = np.linalg.norm(direction)
        if (center.shape != (3,) or direction.shape != (3,) or not np.isfinite(center).all()
                or not np.isfinite(norm) or abs(norm - 1) > TOLERANCES["unit_direction_atol"]):
            raise ValueError("A interseção requer um centro finito e um vetor diretor unitário.")
        if self.elevations is None:
            return RayIntersections((), "nodata")

        height, width = self.grid.shape
        row, col = self.grid.fractional_indices(*center[:2])
        axes = ((col - .5, direction[0] / self.grid.resolution, width),
                (row - .5, -direction[1] / self.grid.resolution, height))
        interval = (0.0, np.inf)
        for position, speed, size in axes:
            interval = _clip(interval, position, speed, 0, size - 1)
            if interval is None or interval[1] <= 0:
                return RayIntersections((), "outside_domain")
        interval = _clip(interval, center[2], direction[2], *self.elevations)
        if interval is None or interval[1] <= 0:
            return RayIntersections((), "no_intersection")
        start, stop = interval
        breaks = np.unique(np.concatenate(([start, stop], *(_crossings(start, stop, *axis) for axis in axes))))
        endpoints = self._positions(center, direction, breaks)
        end_z = bilinear_at_centers(self.values, self.grid, endpoints[:, :2])
        epsilon = TOLERANCES["polynomial_atol_m"]
        distances = list(breaks[np.abs(endpoints[:, 2] - end_z) <= epsilon])

        # Three interior samples determine F exactly on each bilinear cell in
        # exact arithmetic. Interior samples keep NoData on either side separate.
        half = np.diff(breaks) / 2
        mid = breaks[:-1] + half
        sample_t = mid[:, None] + .5 * half[:, None] * np.array([-1., 0., 1.])
        xyz = self._positions(center, direction, sample_t).reshape(-1, 3)
        z = bilinear_at_centers(self.values, self.grid, xyz[:, :2])
        residuals = (xyz[:, 2] - z).reshape(-1, 3)
        supported = np.isfinite(residuals).all(axis=1)
        coincident = []
        for index in np.flatnonzero(supported):
            left, middle, right = residuals[index]
            roots, flat = _quadratic_roots(2 * ((left - middle) + (right - middle)), right - left, middle)
            if flat:
                coincident.append((float(breaks[index]), float(breaks[index + 1])))
            else:
                distances.extend(float(mid[index] + half[index] * u) for u in roots if -1 < u < 1)

        # Check each solution against the publication's exact sampler, including
        # roots lying on a line whose adjoining cell may be unsupported.
        unique = []
        duplicate_atol = TOLERANCES["duplicate_distance_m"]
        for distance in sorted(distances):
            if distance <= 0 or any(lo <= distance <= hi for lo, hi in coincident):
                continue
            position = self._positions(center, direction, [distance])
            terrain_z = float(bilinear_at_centers(self.values, self.grid, position[:, :2])[0])
            vertical = float(position[0, 2] - terrain_z)
            if not np.isfinite(vertical) or abs(vertical) > TOLERANCES["vertical_residual_atol_m"]:
                raise ValueError("Uma raiz do intervalo bilinear diverge da interpolação direta do MDT.")
            hit = TerrainHit(float(distance), tuple(map(float, position[0])), terrain_z, vertical)
            if not unique or hit.distance_m - unique[-1].distance_m > duplicate_atol:
                unique.append(hit)
            elif abs(hit.vertical_residual_m) < abs(unique[-1].vertical_residual_m):
                unique[-1] = hit
        valid_intervals = int(supported.sum())
        if coincident:
            state = "coincident"
        elif unique:
            state = "multiple" if len(unique) > 1 else "unique"
        else:
            state = "no_intersection" if valid_intervals or np.isfinite(end_z).any() else "nodata"
        return RayIntersections(tuple(unique), state, valid_intervals, len(supported) - valid_intervals, tuple(coincident))


def validate_intersection():
    """Check a two-root cell, tangency and a vertical ray before processing."""
    from .mosaicos import LocalGrid

    grid = LocalGrid((0., 0., 2., 2.), 1.)
    terrain = BilinearTerrain(grid, [[0., 1.], [0., 0.]])
    # The ray crosses u = v and samples z = u*(1-v).
    diagonal = np.array([1., -1., 0.]) / np.sqrt(2.)
    first = terrain.intersect([.5, 1.5, .16], diagonal)
    second = terrain.intersect([.5, 1.5, .25], diagonal)
    vertical = terrain.intersect([1., 1., 2.], [0., 0., -1.])
    if (len(first.hits) != 2 or len(second.hits) != 1 or len(vertical.hits) != 1
            or not np.allclose([hit.distance_m for hit in first.hits], np.sqrt(2.) * np.array([.2, .8]),
                               rtol=0, atol=TOLERANCES["duplicate_distance_m"])
            or abs(vertical.hits[0].xyz[2] - .25) > TOLERANCES["vertical_residual_atol_m"]):
        raise ValueError("As provas sintéticas de interseção raio–MDT divergiram das soluções conhecidas.")
    return True
