"""Measure preservation on a metric grid shared by the raw and kept records."""

from dataclasses import dataclass

import numpy as np
import shapely

from .analise_densa import VIEW_COUNTS
from .visualizacao_densa import _sample_indices

PERCENTILES = dict(min=0, p001=.1, p01=1, p05=5, p25=25, median=50, p75=75, p95=95, p99=99, p999=99.9, max=100)
EDGE_METRES = 1.


def height_summary(heights):
    values = np.percentile(heights, list(PERCENTILES.values())) if len(heights) else [np.nan] * len(PERCENTILES)
    return dict(zip(PERCENTILES, values, strict=True))


@dataclass
class Zone:
    name: str
    rows: np.ndarray | None
    keys: np.ndarray
    i: np.ndarray
    j: np.ndarray
    areas: np.ndarray
    area: float
    cells: int

    def __post_init__(self):
        self.counts = np.bincount(self.keys, minlength=len(self.areas))

    def select(self, values):
        return values if self.rows is None else values[self.rows]


def _grid_coordinates(points, cell):
    return np.floor(points[:, :2].astype(np.float64) / cell).astype(np.int64)


def _full_grid(xyz, cell):
    cells = _grid_coordinates(xyz, cell)
    lo, hi = cells.min(axis=0), cells.max(axis=0)
    width, height = map(int, hi - lo + 1)
    if width * height >= np.iinfo(np.int64).max:
        raise ValueError("Extensão da nuvem excede a indexação da grade.")
    indices, keys = np.unique((cells[:, 1] - lo[1]) * width + cells[:, 0] - lo[0], return_inverse=True)
    j, i = np.divmod(indices, width)
    return Zone("integral", None, keys.astype(np.int32), i + lo[0], j + lo[1],
                np.full(len(indices), cell**2), width * height * cell**2, width * height)


def _clipped_grid(xyz, polygon, name, cell, block_size):
    # Match coverage_grid() in 08F/08G. Assign a grid-line point whose floor
    # cell has zero area to a touching cell with positive area.
    lo, hi = np.floor(np.array(polygon.bounds).reshape(2, 2) / cell).astype(np.int64)
    width, height = map(int, hi - lo + 1)
    if width * height > 1_000_000:
        raise ValueError(f"A grade da região {name} ultrapassa um milhão de células.")
    j, i = np.divmod(np.arange(width * height), width)
    i, j = i + lo[0], j + lo[1]
    x, y = i * cell, j * cell
    areas = shapely.area(shapely.intersection(polygon, shapely.box(x, y, x + cell, y + cell)))
    shapely.prepare(polygon)
    rows, keys = [], []
    for first in range(0, len(xyz), block_size):
        block = xyz[first:first + block_size]
        selected = np.flatnonzero(shapely.intersects_xy(polygon, block[:, 0], block[:, 1]))
        inside = block[selected]
        cells = _grid_coordinates(inside, cell) - lo
        indices = cells[:, 1] * width + cells[:, 0]
        for index in np.flatnonzero(areas[indices] == 0):
            ci, cj = cells[index]
            px, py = inside[index, :2]
            for u, v in ((ci, cj), (ci, cj - 1), (ci - 1, cj), (ci - 1, cj - 1)):
                key = v * width + u
                if (0 <= u < width and 0 <= v < height and areas[key] > 0
                        and x[key] <= px <= x[key] + cell and y[key] <= py <= y[key] + cell):
                    indices[index] = key
                    break
        rows.append((selected + first).astype(np.int32))
        keys.append(indices.astype(np.int32))
    return Zone(name, np.concatenate(rows), np.concatenate(keys), i, j, areas, polygon.area, int((areas > 0).sum()))


def _counts(support, selected, n_views):
    return np.bincount(support[selected], minlength=n_views + 1)


class SpatialDiagnostics:
    def __init__(self, cloud, region, context, outlines, cell, n_views, block_size):
        self.cloud = cloud
        self.cell = cell
        self.n_views = n_views
        xyz = cloud.xyz
        self.support = VIEW_COUNTS[cloud.views]
        polygons = {"main": region, "context": context} | outlines | {
            f"{name}_edge": polygon.boundary.buffer(EDGE_METRES) for name, polygon in outlines.items()
        }
        self.zones = [_full_grid(xyz, cell)]
        self.zones.extend(_clipped_grid(xyz, polygon, name, cell, block_size) for name, polygon in polygons.items())
        self.raw_height = {zone.name: height_summary(zone.select(xyz[:, 2])) for zone in self.zones}
        self.minimum = xyz.min(axis=0)
        self.maximum = xyz.max(axis=0)

    def evaluate(self, candidate_id, keep, near, removal_writer, tail_writer):
        """Write sparse per-cell losses and report exact metrics for each region."""
        coverage, heights, views = [], [], []
        z = self.cloud.xyz[:, 2]
        for zone in self.zones:
            local_keep = zone.select(keep)
            retained = int(local_keep.sum())
            before = len(local_keep)
            removed = before - retained
            loss = np.bincount(zone.keys[~local_keep], minlength=len(zone.counts))
            remaining = zone.counts - loss
            effective = zone.areas > 0
            raw_cells = (zone.counts > 0) & effective
            kept_cells = (remaining > 0) & effective
            coverage.append(dict(
                candidate_id=candidate_id, region=zone.name, cell_metres=self.cell, area_m2=zone.area,
                original=before, kept=retained, rejected=removed, fraction_removed=removed / before if before else np.nan,
                density_before=before / zone.area, density_after=retained / zone.area,
                total_cells=zone.cells, occupied_before=int(raw_cells.sum()), occupied_after=int(kept_cells.sum()),
                occupancy_before=raw_cells.sum() / zone.cells, occupancy_after=kept_cells.sum() / zone.cells,
                area_occupancy_before=zone.areas[raw_cells].sum() / zone.area,
                area_occupancy_after=zone.areas[kept_cells].sum() / zone.area,
                cells_emptied=int((raw_cells & ~kept_cells).sum()),
            ))
            changed = loss > 0
            removal_writer.writerows(
                (candidate_id, zone.name, i, j, count, rejected)
                for i, j, count, rejected in zip(zone.i[changed], zone.j[changed], zone.counts[changed], loss[changed])
            )
            local_z = zone.select(z)
            for status, stats in (
                ("original", self.raw_height[zone.name]),
                ("kept", height_summary(local_z[local_keep]) if removed else self.raw_height[zone.name]),
                ("rejected", height_summary(local_z[~local_keep])),
            ):
                heights.append(dict(candidate_id=candidate_id, region=zone.name, status=status, **stats))
            support = zone.select(self.support)
            for status, selected in (("kept", local_keep), ("rejected", ~local_keep), ("near_limit", zone.select(near))):
                counts = _counts(support, selected, self.n_views)
                total = counts.sum()
                views.extend(dict(candidate_id=candidate_id, region=zone.name, status=status, distinct_views=n,
                                  points=int(count), fraction=count / total if total else np.nan)
                             for n, count in enumerate(counts))
        self._tails(candidate_id, keep, tail_writer)
        return coverage, heights, views

    def _tails(self, candidate_id, keep, writer):
        zone = self.zones[0]
        z = self.cloud.xyz[:, 2]
        thresholds = self.raw_height["integral"]
        for tail, selected in (("below_raw_p001", z < thresholds["p001"]), ("above_raw_p999", z > thresholds["p999"])):
            before = np.bincount(zone.keys[selected], minlength=len(zone.areas))
            after = np.bincount(zone.keys[selected & keep], minlength=len(zone.areas))
            present = before > 0
            writer.writerows((candidate_id, tail, i, j, raw, kept) for i, j, raw, kept in
                             zip(zone.i[present], zone.j[present], before[present], after[present]))

    def samples(self, keep, limit):
        """Stratify by outcome and keep independent samples around each building."""
        xyz = self.cloud.xyz
        result = {}
        for zone in (self.zones[0], *(item for item in self.zones if item.name.endswith("_edge"))):
            local_keep = zone.select(keep)
            count = limit if zone.rows is None else max(1, limit // 5)
            for label, selected in (("kept", local_keep), ("rejected", ~local_keep)):
                indices = _sample_indices(np.flatnonzero(selected), count, 419)
                source_index = indices if zone.rows is None else zone.rows[indices]
                result[f"{zone.name}_{label}"] = xyz[source_index]
                if zone.rows is None:
                    result[f"index_{label}"] = source_index
        return result


def tail_clusters(cells):
    """Group adjacent occupied 1 m tail cells as descriptive signals for review."""
    for tail, group in cells.groupby("tail"):
        remaining = {(int(row.i), int(row.j)): int(row.kept)
                     for row in group.itertuples() if row.kept > 0}
        number = 0
        while remaining:
            origin = next(iter(remaining))
            points = remaining.pop(origin)
            connected = [origin]
            for i, j in connected:
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        neighbor = (i + di, j + dj)
                        if neighbor in remaining:
                            points += remaining.pop(neighbor)
                            connected.append(neighbor)
            number += 1
            i, j = zip(*connected)
            yield dict(tail=tail, cluster=number, cells=len(connected), points=points,
                       min_i=min(i), max_i=max(i), min_j=min(j), max_j=max(j))
