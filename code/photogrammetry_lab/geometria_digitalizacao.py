"""Characterize ordered roof outlines and the radiometric regions they traverse."""

from dataclasses import dataclass
import json
from math import atan2, degrees, hypot

import numpy as np
import pandas as pd
import shapely
from rasterio.windows import bounds as window_bounds
from shapely import LineString, MultiLineString, Point, Polygon
from shapely.validation import explain_validity

from .mosaicos import LocalGrid, region_pixels
from .propostas_digitalizacao import TASK_KEY
from .revisao_digitalizacao import REVIEW_STATES

GRID_ATOL_PX = 1e-8
SEAM_FIELDS = dict(seam_relation="none", crossings=0, radiometric_transitions=0,
                   tangencies=0, endpoint_contacts=0, seam_overlap_m=0.0,
                   invalid_length_m=0.0, coverage_boundary_length_m=0.0,
                   no_terrain_support_length_m=0.0, partial_terrain_support_length_m=0.0,
                   source_images="[]", radiometric_segments="[]", seam_contacts="[]")
INTERIOR_FIELDS = ("interior_seam_length_m", "interior_has_seam", "valid_radiometric_area_m2", "invalid_radiometric_area_m2")


def _has_xy(record):
    return pd.notna(record["x_m"]) and pd.notna(record["y_m"])


def outline_geometry(rows):
    """Use ordered active vertices and leave gaps in the original trajectory."""
    xy = [(r["x_m"], r["y_m"]) if _has_xy(r) else None for r in rows]
    points = [point for point in xy if point is not None]
    n = len(xy)
    complete = len(points) == n
    edges, paths = [], []
    for i, (a, b) in enumerate(zip(xy, xy[1:] + xy[:1], strict=True)):
        j = (i + 1) % n
        available = a is not None and b is not None and (i < n - 1 or complete)
        length = float(hypot(b[0] - a[0], b[1] - a[1])) if available else None
        edges.append(dict(
            edge_order=i + 1, start_vertex_id=rows[i]["vertex_id"], end_vertex_id=rows[j]["vertex_id"],
            start_vertex_order=rows[i]["vertex_order"], end_vertex_order=rows[j]["vertex_order"],
            start_image=rows[i].get("radiometric_image"), end_image=rows[j].get("radiometric_image"),
            start_x_m=a[0] if a else None, start_y_m=a[1] if a else None,
            end_x_m=b[0] if b else None, end_y_m=b[1] if b else None,
            available=available, closure=i == n - 1, length_m=length,
            azimuth_deg=degrees(atan2(b[0] - a[0], b[1] - a[1])) % 360 if length else None,
        ))
        if available:
            if i and edges[i - 1]["available"]:
                paths[-1].append(b)
            else:
                paths.append([a, b])

    polygon = Polygon(points) if complete and n >= 3 else None
    trajectory = MultiLineString(paths) if paths else None
    duplicate = len(points) - len(set(points))
    zero_edges = sum(edge["length_m"] == 0 for edge in edges)
    zero_area = polygon.area == 0 if polygon is not None else None
    simple = polygon.exterior.is_simple if polygon is not None else None
    valid = bool(polygon is not None and polygon.is_valid and not (zero_area or duplicate or zero_edges))
    reasons, orientation = [], None
    if not complete:
        reasons.append("Vértices ausentes: " + ", ".join(r["vertex_id"] for r, p in zip(rows, xy, strict=True) if p is None))
    elif polygon is None:
        reasons.append("Menos de três vértices")
    else:
        shifted = np.asarray(points) - points[0]
        following = np.roll(shifted, -1, axis=0)
        signed_area = float(np.sum(shifted[:, 0] * following[:, 1] - following[:, 0] * shifted[:, 1]) / 2)
        orientation = "counterclockwise" if signed_area > 0 else "clockwise" if signed_area < 0 else "degenerate"
        if not polygon.is_valid:
            reasons.append(explain_validity(polygon))
        if zero_area:
            reasons.append("Área nula")
    if duplicate:
        reasons.append(f"Vértices duplicados: {duplicate}")
    if zero_edges:
        reasons.append(f"Arestas nulas: {zero_edges}")
    summary = dict(
        expected_vertices=n, digitized_vertices=len(points), distinct_vertices=len(set(points)),
        duplicate_vertices=duplicate, zero_length_edges=zero_edges, complete=complete, valid=valid,
        geometry_status="valid" if valid else "invalid" if complete else "incomplete",
        geometry_reason=" | ".join(reasons) or None, ring_orientation=orientation,
        self_intersection=not simple if simple is not None else None, zero_area=zero_area,
        area_m2=float(polygon.area) if valid else None, perimeter_m=float(polygon.length) if valid else None,
        trajectory_m=sum(edge["length_m"] for edge in edges if edge["available"]),
    )
    return summary, edges, polygon if valid else None, trajectory


def _grid_coordinates(grid, xy):
    """Normalize to pixels for seam topology while keeping the source XY untouched."""
    xy = np.asarray(xy, dtype=float)
    pixels = (xy - (grid.bounds[0], grid.bounds[3])) / (grid.resolution, -grid.resolution)
    rounded = np.rint(pixels)
    return np.where(np.abs(pixels - rounded) <= GRID_ATOL_PX, rounded, pixels)


def _breakpoints(start, step):
    """Partition a straight segment at the vertical and horizontal grid lines."""
    fractions = [0.0, 1.0]
    tolerance = GRID_ATOL_PX / max(1.0, np.max(np.abs(step)))
    for coordinate, delta in zip(start, step, strict=True):
        if delta == 0:
            continue
        lo, hi = sorted((coordinate, coordinate + delta))
        hits = (np.arange(np.floor(lo) + 1, np.ceil(hi)) - coordinate) / delta
        fractions.extend(hits[(hits > tolerance) & (hits < 1 - tolerance)])
    order = np.sort(fractions)
    return order[np.r_[True, np.diff(order) > tolerance]], tolerance


def _parts(geometry):
    if not geometry.is_empty:
        if geometry.geom_type in {"Point", "LineString"}:
            yield geometry
        else:
            for part in geometry.geoms:
                yield from _parts(part)


@dataclass
class SeamWindow:
    """One verified crop of the categorical provenance and terrain masks."""

    grid: LocalGrid
    source: np.ndarray
    terrain: np.ndarray
    seams: np.ndarray
    codes: dict

    def __post_init__(self):
        self._world_lines = shapely.linestrings(self.seams)
        seam_pixels = np.rint(_grid_coordinates(self.grid, self.seams))
        self._pixel_tree = shapely.STRtree(shapely.linestrings(seam_pixels))

    @classmethod
    def around(cls, audit, xy):
        xy = np.asarray(xy)
        low, high = xy.min(axis=0) - audit.grid.resolution, xy.max(axis=0) + audit.grid.resolution
        window = audit.grid.window_for((*low, *high))
        source, seams = audit.source_window(window)
        band = audit.validity.descriptions.index("terrain") + 1
        terrain = audit.validity.read(band, window=window).astype(bool)
        grid = LocalGrid(tuple(window_bounds(window, audit.mosaic.transform)), audit.grid.resolution, audit.grid.origin)
        return cls(grid, source, terrain, seams, audit.codes)

    def _interval_cells(self, start, step, fractions):
        mid = start + np.mean(np.column_stack((fractions[:-1], fractions[1:])), axis=1)[:, None] * step
        cell = np.floor(mid).astype(int)
        offsets = [(0, 0)]
        for axis in range(2):
            if step[axis] == 0 and start[axis] == round(start[axis]):
                offsets = offsets + [tuple(value - int(i == axis) for i, value in enumerate(o)) for o in offsets]
        col, row = (cell[:, None, :] + offsets).transpose(2, 0, 1)
        inside = (col >= 0) & (col < self.source.shape[1]) & (row >= 0) & (row < self.source.shape[0])
        codes = np.zeros(row.shape, dtype=int)
        supported = np.zeros_like(inside)
        codes[inside] = self.source[row[inside], col[inside]]
        supported[inside] = self.terrain[row[inside], col[inside]]
        return codes, supported

    def edge(self, a, b):
        """Count valid source changes across point contacts in the open edge."""
        length = hypot(b[0] - a[0], b[1] - a[1])
        if not length:
            return SEAM_FIELDS | {"seam_relation": "zero_length"}
        start, end = _grid_coordinates(self.grid, (a, b))
        step = end - start
        if not np.any(step):
            return SEAM_FIELDS | {"seam_relation": "below_grid_tolerance"}
        fractions, tolerance = _breakpoints(start, step)
        codes, supported = self._interval_cells(start, step, fractions)
        length_by_part = np.diff(fractions) * length
        along = [tuple(sorted(set(values))) for values in codes]
        segment = LineString([start, end])
        hit = self._pixel_tree.query(segment, predicate="intersects")
        intersect = shapely.union_all(shapely.intersection(self._pixel_tree.geometries[hit], segment))
        locations, overlap = [], 0.0
        for part in _parts(intersect):
            position = segment.project(part if isinstance(part, Point) else Point(part.coords[0]), normalized=True)
            if isinstance(part, Point):
                locations.append((float(position),))
            else:
                finish = segment.project(Point(part.coords[-1]), normalized=True)
                overlap += part.length / segment.length * length
                locations.append(tuple(sorted((float(position), float(finish)))))

        # Collapse collinear seam fragments before representing overlap endpoints.
        ranges = []
        for lo, hi in sorted(part for part in locations if len(part) == 2):
            if ranges and lo <= ranges[-1][1] + tolerance:
                ranges[-1] = (ranges[-1][0], max(hi, ranges[-1][1]))
            else:
                ranges.append((lo, hi))
        contacts, crossings, tangencies, endpoints = [], 0, 0, 0
        for (t,) in sorted(part for part in locations if len(part) == 1):
            if any(lo - tolerance <= t <= hi + tolerance for lo, hi in ranges):
                continue
            transition = {}
            if t <= tolerance or t >= 1 - tolerance:
                relation, endpoints = "endpoint", endpoints + 1
            else:
                i = int(np.argmin(np.abs(fractions - t)))
                left, right = (along[i - 1], along[i]) if 0 < i < len(along) else ((), ())
                if abs(fractions[i] - t) <= tolerance and len(left) == len(right) == 1 and left != right and 0 not in (*left, *right):
                    relation, crossings = "crossing", crossings + 1
                    transition = dict(source_from=self.codes[left[0]], source_to=self.codes[right[0]])
                else:
                    relation, tangencies = "tangent", tangencies + 1
            point = np.asarray(a) + t * (np.asarray(b) - a)
            contacts.append(dict(kind=relation, fraction=t, x_m=float(point[0]), y_m=float(point[1])) | transition)
        for lo, hi in ranges:
            point = np.asarray(a) + lo * (np.asarray(b) - a)
            finish = np.asarray(a) + hi * (np.asarray(b) - a)
            contacts.append(dict(kind="overlap", fraction=lo, end_fraction=hi, x_m=float(point[0]), y_m=float(point[1]),
                                 end_x_m=float(finish[0]), end_y_m=float(finish[1])))

        runs = []
        for lo, hi, values, support in zip(fractions[:-1], fractions[1:], along, supported, strict=True):
            attributes = dict(images=[self.codes[code] for code in values if code],
                              touches_invalid=0 in values, terrain_valid=bool(support.all()),
                              terrain_partial=bool(support.any() and not support.all()))
            if runs and all(runs[-1][key] == value for key, value in attributes.items()):
                runs[-1]["end_fraction"] = float(hi)
            else:
                runs.append(attributes | dict(start_fraction=float(lo), end_fraction=float(hi)))
        relations = [kind for present, kind in ((crossings, "crossing"), (tangencies, "tangent"),
                     (endpoints, "endpoint"), (overlap, "overlap")) if present]
        return dict(
            seam_relation="|".join(relations) or "none", crossings=crossings, radiometric_transitions=crossings,
            tangencies=tangencies, endpoint_contacts=endpoints, seam_overlap_m=float(overlap),
            invalid_length_m=float(length_by_part[(codes == 0).all(axis=1)].sum()),
            coverage_boundary_length_m=float(length_by_part[(codes == 0).any(axis=1) & (codes > 0).any(axis=1)].sum()),
            no_terrain_support_length_m=float(length_by_part[~supported.any(axis=1)].sum()),
            partial_terrain_support_length_m=float(length_by_part[supported.any(axis=1) & ~supported.all(axis=1)].sum()),
            source_images=json.dumps(sorted({image for run in runs for image in run["images"]})),
            radiometric_segments=json.dumps(runs), seam_contacts=json.dumps(sorted(contacts, key=lambda item: item["fraction"])),
        )

    def interior(self, polygon):
        """Use fractional pixel areas and exclude seams coincident with the outline."""
        region = region_pixels(self.grid, polygon)
        valid = region.area(self.source > 0)
        hit = self._world_lines[shapely.intersects(self._world_lines, polygon)]
        clipped = shapely.difference(shapely.intersection(hit, polygon), polygon.boundary)
        length = float(shapely.length(clipped).sum())
        photos = []
        for code, image in sorted(self.codes.items()):
            mask = self.source == code
            area = region.area(mask)
            photos.append(dict(source_code=code, image=image, pixels=int(np.count_nonzero(mask & region.mask)),
                               area_m2=area, share_of_valid=area / valid if valid else None))
        return dict(interior_seam_length_m=length, interior_has_seam=length > GRID_ATOL_PX * self.grid.resolution,
                    valid_radiometric_area_m2=valid, invalid_radiometric_area_m2=region.area(self.source == 0)), photos


def exact_seam_distances(audit, rows):
    """Extend censored 11A distances with a tiled index of the categorical raster."""
    pending = [r for r in rows if r["seam_distance_m"] is None]
    if not pending:
        return
    # The nearest seam can be outside the roof crop. Read only source/validity tiles,
    # with a one-pixel halo to retain seams between tiles.
    pieces = []
    height, width = audit.grid.shape
    for window in audit.grid.windows(1024):
        halo = type(window)(window.col_off, window.row_off,
                            min(width - window.col_off, window.width + 1),
                            min(height - window.row_off, window.height + 1))
        _, seams = audit.source_window(halo)
        if len(seams):
            pieces.append(seams)
    if pieces:
        tree = shapely.STRtree(shapely.linestrings(np.concatenate(pieces)))
        points = shapely.points([(r["x_m"], r["y_m"]) for r in pending])
        indices, distances = tree.query_nearest(points, return_distance=True, all_matches=False)
        for index, distance in zip(indices[0], distances, strict=True):
            pending[index]["seam_distance_m"] = float(distance)


def characterize_task(task, vertices, audit, inherited):
    """Attach apparent geometry, seam relations and inherited support to one roof."""
    keys = dict(zip(TASK_KEY, task.key, strict=True))
    summary, edges, polygon, trajectory = outline_geometry(vertices)
    xy = [(r["x_m"], r["y_m"]) for r in vertices if _has_xy(r)]
    crop = SeamWindow.around(audit, xy) if xy else None
    edges = [keys | e | (crop.edge((e["start_x_m"], e["start_y_m"]), (e["end_x_m"], e["end_y_m"]))
                         if e["available"] else dict.fromkeys(SEAM_FIELDS)) for e in edges]
    summary |= {state: sum(r["status"] == state for r in vertices) for state in REVIEW_STATES if state != "pending"}
    available = [edge for edge in edges if edge["available"]]
    crossed = sum(e["crossings"] > 0 for e in available)
    interior, shares = crop.interior(polygon) if polygon is not None else (dict.fromkeys(INTERIOR_FIELDS), [])
    properties = keys | summary | inherited | interior | dict(
        radiometric_photos=len({r.get("radiometric_image") for r in vertices} - {None}),
        vertices_near_seam=sum(bool(r.get("near_seamline")) for r in vertices),
        edges_crossing_seams=crossed, radiometric_transitions=sum(e["radiometric_transitions"] for e in available),
        edges_touching_seams=sum(e["seam_relation"] not in {"none", "zero_length", "below_grid_tolerance"} for e in available),
        edges_with_invalid_coverage=sum(e["invalid_length_m"] > 0 for e in available),
        edges_without_terrain_support=sum(e["no_terrain_support_length_m"] > 0 for e in available),
        affected_by_seams=bool(crossed or interior.get("interior_has_seam")),
    )
    for row in vertices:
        row["contour_geometry_status"] = summary["geometry_status"]
    return properties, edges, [keys | row for row in shares], polygon, trajectory


def apparent_statistics(contours, edges):
    """Describe inter-ortho variation only where the supporting contour is valid."""
    valid = contours.loc[contours.valid, list(TASK_KEY)]
    homologous = edges.merge(valid.assign(valid_contour=True), on=list(TASK_KEY), how="left", validate="many_to_one")
    rows = []
    for table, fields, metrics in (
        (contours, ["building_id"], ["area_m2", "perimeter_m"]),
        (homologous.assign(length_m=homologous.length_m.where(homologous.valid_contour.eq(True))),
         ["building_id", "start_vertex_id", "end_vertex_id"], ["length_m"]),
    ):
        for key, group in table.groupby(fields, sort=True):
            group_key = dict(zip(fields, key if isinstance(key, tuple) else (key,), strict=True))
            for metric in metrics:
                values = group[metric].dropna()
                rows.append(group_key | dict(
                    metric=metric, n_configurations=len(values), mean=values.mean(), median=values.median(),
                    minimum=values.min(), maximum=values.max(), range=values.max() - values.min(), sd=values.std(ddof=1),
                ))
    return pd.DataFrame(rows)
