"""Numerical methods for 09C terrain aggregation, interpolation and evaluation."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, QhullError, cKDTree

from .caracterizacao_terreno import MetricGrid, _group_quantiles, _offset_stack, _row_quantile
from .diagnosticos_filtragem import height_summary


@dataclass(frozen=True)
class RasterGrid:
    """A north-up raster aligned to the 09A origin and containing its context."""

    metric: MetricGrid

    @property
    def resolution(self):
        return self.metric.cell

    @property
    def main(self):
        return self.metric.main

    @property
    def context(self):
        return self.metric.context

    @property
    def shape(self):
        lower, _ = self.metric.limits
        upper = np.ceil(
            (np.array(self.context.bounds[2:]) - self.metric.origin) / self.resolution
        ).astype(int)
        width, height = upper - lower
        return int(height), int(width)

    @property
    def bounds(self):
        xmin, _, ymin, _ = self.metric.extent
        height, width = self.shape
        return tuple(float(v) for v in (xmin, ymin, xmin + width * self.resolution, ymin + height * self.resolution))

    @property
    def extent(self):
        xmin, ymin, xmax, ymax = self.bounds
        return xmin, xmax, ymin, ymax

    @property
    def transform(self):
        xmin, _, _, ymax = self.bounds
        return self.resolution, 0.0, xmin, 0.0, -self.resolution, ymax

    def centers(self):
        """Return XY in raster order, with the northernmost pixel centers first."""
        xmin, _, _, ymax = self.bounds
        row, col = np.indices(self.shape, dtype=float)
        return np.column_stack((
            xmin + (col.ravel() + 0.5) * self.resolution,
            ymax - (row.ravel() + 0.5) * self.resolution,
        ))

    def clipped_areas(self, polygon):
        """Use exact polygon intersection as in 09A, in north-up raster order."""
        height, width = self.shape
        areas = self.metric.areas(polygon).reshape(self.metric.shape)
        return areas[:height, :width][::-1]

    def record(self):
        return dict(
            reference_system="original local Cartesian", epsg=None, unit="metre",
            origin=list(self.metric.origin), resolution_metres=self.resolution,
            shape=list(self.shape), bounds=list(self.bounds), transform=list(self.transform),
            pixel_convention="area; values at centers; first row at local north",
            region_masks="positive area of intersection with each polygon",
            main_wkt=self.main.wkt, context_wkt=self.context.wkt,
        )


def cell_keys(points, grid, areas=None):
    """Locate points with 09A's positive-area convention at outer grid lines."""
    areas = grid.areas(grid.context) if areas is None else areas
    positions, keys = grid.point_cells(points[:, :2], areas)
    if len(positions) != len(points):
        raise ValueError("A classe 2 contém coordenadas fora do contexto da 09B.")
    return keys


def _quantiles(values, keys, counts, fractions):
    order = np.lexsort((values, keys))
    return _group_quantiles(values[order], counts, fractions)[counts > 0]


def _median_xy(points, keys, counts):
    return np.column_stack([
        _quantiles(points[:, axis], keys, counts, (0.5,))[:, 0] for axis in (0, 1)
    ])


def median_representatives(points, keys, size):
    """Calculate exact coordinate medians for each occupied cell."""
    counts = np.bincount(keys, minlength=size)
    z = _quantiles(points[:, 2], keys, counts, (0.5,))[:, 0]
    return np.column_stack((_median_xy(points, keys, counts), z))


def aggregate_terrain(points, keys, grid, original_indices):
    """Aggregate all members exactly and retain their original PLY indices by cell."""
    counts = np.bincount(keys, minlength=grid.size)
    occupied = np.flatnonzero(counts)
    z = points[:, 2]
    minimum, q1, median, q3, maximum = _quantiles(
        z, keys, counts, (0, 0.25, 0.5, 0.75, 1)
    ).T
    medians = np.full(grid.size, np.nan)
    medians[occupied] = median
    mad = _quantiles(np.abs(z - medians[keys]), keys, counts, (0.5,))[:, 0]
    order = np.argsort(keys, kind="stable")
    xy = _median_xy(points, keys, counts)
    counts = counts[occupied]
    i, j, _, _ = grid.cells(occupied)
    return dict(
        keys=occupied, ij=np.column_stack((i, j)),
        xyz=np.column_stack((xy, median)),
        count=counts, minimum=minimum, maximum=maximum, q1=q1, q3=q3, iqr=q3 - q1, mad=mad,
        member_starts=np.r_[0, np.cumsum(counts)], original_indices=original_indices[order],
    )


def neighborhood_diagnostics(cells, grid):
    """Measure signed median differences only where at least three neighbours exist."""
    offsets = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx, dy) != (0, 0)]
    z = np.full(grid.size, np.nan)
    z[cells["keys"]] = cells["xyz"][:, 2]
    nearby = _offset_stack(z, grid.shape, offsets, 1)[cells["keys"]]
    count = np.isfinite(nearby).sum(axis=1)
    delta = cells["xyz"][:, 2] - _row_quantile(nearby, 0.5)
    delta[count < 3] = np.nan
    return dict(neighbors=count, neighbor_delta=delta)


class TerrainTIN:
    """Interpolate elevations linearly on a 2D Delaunay triangulation."""

    def __init__(self, vertices):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        if (self.vertices.ndim != 2 or self.vertices.shape[1] != 3
                or len(self.vertices) < 3 or not np.isfinite(self.vertices).all()):
            raise ValueError("O TIN requer ao menos três vértices XYZ finitos.")
        self.offset = self.vertices[0, :2]
        xy = self.vertices[:, :2] - self.offset
        if len(np.unique(xy, axis=0)) != len(xy):
            raise ValueError("O TIN contém vértices XY duplicados.")
        try:
            self.triangulation = Delaunay(xy)
        except QhullError as error:
            raise ValueError("Delaunay falhou para a distribuição planimétrica dos vértices.") from error

        self.simplices = self.triangulation.simplices
        used = np.bincount(self.simplices.ravel(), minlength=len(xy))
        if not used.all():
            raise ValueError("A triangulação descartou vértices planimétricos.")
        a, b, c = xy[self.simplices].transpose(1, 0, 2)
        u, v = (b - a).T, (c - a).T
        self.areas = 0.5 * np.abs(u[0] * v[1] - u[1] * v[0])
        if not np.isfinite(self.areas).all() or np.any(self.areas <= 0):
            raise ValueError("Foram encontrados triângulos degenerados.")
        self.interpolator = LinearNDInterpolator(
            self.triangulation, self.vertices[:, 2], fill_value=np.nan
        )

    def evaluate(self, xy):
        return self.interpolator(np.asarray(xy) - self.offset)

    def simplex_indices(self, xy):
        return self.triangulation.find_simplex(np.asarray(xy) - self.offset)

    def tree(self):
        return cKDTree(self.vertices[:, :2])

    def edges(self):
        """Return triangle maxima and all unique edge lengths."""
        xy = self.vertices[:, :2]
        triangle = xy[self.simplices]
        directions = triangle[:, [1, 2, 0]] - triangle[:, [2, 0, 1]]
        lengths = np.linalg.norm(directions, axis=2)
        unique = self.triangulation.neighbors < np.arange(len(lengths))[:, None]
        return lengths.max(axis=1), lengths[unique]


def observed_cells(xy, grid, keys):
    """Test whether each query lies in an occupied aggregation cell."""
    (i0, j0), _ = grid.limits
    i, j = (np.floor((xy - grid.origin) / grid.cell).astype(np.int64) - (i0, j0)).T
    height, width = grid.shape
    inside = (i >= 0) & (i < width) & (j >= 0) & (j < height)
    occupied = np.zeros(grid.size, dtype=bool)
    occupied[keys] = True
    inside[inside] = occupied[j[inside] * width + i[inside]]
    return inside


def interpolate_raster(tin, raster, regions, aggregation, occupied, *, workers=1):
    """Evaluate at centers and measure support without restricting triangle size."""
    xy = raster.centers()
    main = regions["main"].ravel() > 0
    context = regions["context"].ravel() > 0
    elevation = tin.evaluate(xy)
    simplex = tin.simplex_indices(xy)
    hull = simplex >= 0
    valid = context & hull & np.isfinite(elevation)
    elevation[~valid] = np.nan
    distances = np.full(len(xy), np.nan)
    distances[context], _ = tin.tree().query(xy[context], workers=workers)
    max_edges, unique_edges = tin.edges()
    lengths, areas = np.full(len(xy), np.nan), np.full(len(xy), np.nan)
    lengths[valid], areas[valid] = max_edges[simplex[valid]], tin.areas[simplex[valid]]
    direct = context & observed_cells(xy, aggregation, occupied)
    layers = dict(elevation=elevation, distance=distances, max_edge=lengths, triangle_area=areas,
                  hull=hull, direct=direct, valid=valid, main=main, context=context,
                  simplex=np.where(valid, simplex, -1))
    return {name: values.reshape(raster.shape) for name, values in layers.items()}, unique_edges


def surface_gradients(elevation, resolution):
    """Use centered differences only in finite, four-neighbour raster interiors."""
    east = np.full(elevation.shape, np.nan)
    north = east.copy()
    zone = np.s_[1:-1, 1:-1]
    with np.errstate(invalid="ignore"):
        dx = (elevation[1:-1, 2:] - elevation[1:-1, :-2]) / (2 * resolution)
        dy = (elevation[:-2, 1:-1] - elevation[2:, 1:-1]) / (2 * resolution)
    good = np.isfinite(elevation[zone]) & np.isfinite(dx) & np.isfinite(dy)
    east[zone][good], north[zone][good] = dx[good], dy[good]
    return east, north


def describe(values):
    """Describe the finite population using linear percentiles and unscaled MAD."""
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    median = float(np.median(values)) if len(values) else np.nan
    return dict(
        count=len(values), **height_summary(values),
        mean=float(values.mean()) if len(values) else np.nan,
        sd=float(values.std()) if len(values) else np.nan,
        mad=float(np.median(np.abs(values - median))) if len(values) else np.nan,
    )


def residual_metrics(residual):
    """Aggregate observed-minus-predicted residuals, retaining the validity rate."""
    good = np.isfinite(residual)
    errors = residual[good]
    return describe(errors) | dict(
        samples=len(residual), predictions=len(errors), invalid_predictions=len(residual) - len(errors),
        valid_fraction=float(good.mean()) if len(good) else np.nan,
        mae=float(np.abs(errors).mean()) if len(errors) else np.nan,
        rmse=float(np.sqrt(np.mean(errors**2))) if len(errors) else np.nan,
    )


@dataclass(frozen=True)
class SpatialFolds:
    grid: MetricGrid
    keys: np.ndarray
    assignment: np.ndarray
    splits: int

    @property
    def point_folds(self):
        return self.assignment[self.keys]


def spatial_folds(points, block_grid, splits, seed):
    """Assign the same anchored rectangular block lattice in every configuration."""
    keys = cell_keys(points, block_grid)
    assignment = np.empty(block_grid.size, dtype=np.int32)
    assignment[np.random.default_rng(seed).permutation(block_grid.size)] = (
        np.arange(block_grid.size) % splits
    )
    return SpatialFolds(block_grid, keys, assignment, splits)


def spatial_cross_validation(points, keys, size, evaluation_keys, evaluation_size, blocks):
    """Split all native points by block before forming the training and evaluation medians."""
    point_folds = blocks.point_folds
    partitions, samples = [], []
    for fold in range(blocks.splits):
        holdout = point_folds == fold
        occupied_train = np.unique(blocks.keys[~holdout])
        occupied_validation = np.unique(blocks.keys[holdout])
        target = median_representatives(points[holdout], evaluation_keys[holdout], evaluation_size)
        training = median_representatives(points[~holdout], keys[~holdout], size)
        prediction = np.full(len(target), np.nan)
        issue = None
        try:
            prediction = TerrainTIN(training).evaluate(target[:, :2])
        except ValueError as error:
            issue = str(error)
        residual = target[:, 2] - prediction
        samples.append(np.column_stack((np.full(len(target), fold), target, prediction, residual)))
        partitions.append(residual_metrics(residual) | dict(
            fold=fold + 1, training_blocks=len(occupied_train), validation_blocks=len(occupied_validation),
            training_points=int((~holdout).sum()), validation_points=int(holdout.sum()),
            training_vertices=len(training), issue=issue,
        ))
    sample = np.concatenate(samples)
    summary = residual_metrics(sample[:, -1])
    completed = all(row["validation_blocks"] and row["predictions"] and row["issue"] is None
                    for row in partitions)
    return dict(completed=completed, partitions=partitions, pooled=summary,
                occupied_blocks=len(np.unique(blocks.keys))), sample


def bilinear_at_centers(values, raster, xy):
    """Sample exact XY using four pixel centers and propagate missing contributors."""
    xmin, _, _, ymax = raster.bounds
    col = (xy[:, 0] - xmin) / raster.resolution - 0.5
    row = (ymax - xy[:, 1]) / raster.resolution - 0.5
    left, top = np.floor(col).astype(int), np.floor(row).astype(int)
    u, v = col - left, row - top
    height, width = raster.shape
    result = np.zeros(len(xy), dtype=float)
    for dy, dx, weight in (
        (0, 0, (1 - u) * (1 - v)), (0, 1, u * (1 - v)),
        (1, 0, (1 - u) * v), (1, 1, u * v),
    ):
        x, y = left + dx, top + dy
        active = weight > 0
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        use = active & inside
        result[active & ~inside] = np.nan
        result[use] += weight[use] * values[y[use], x[use]]
    return result
