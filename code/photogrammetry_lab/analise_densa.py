"""Read the native dense PLY and evaluate planimetric coverage in metric coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from mmap import ACCESS_READ, mmap
from pathlib import Path
from struct import Struct

import numpy as np
import pandas as pd
import shapely
from PIL import Image

from .camera_colmap import in_sensor, project_pinhole, quaternion_xyzw
from .interface_openmvs import (
    C_FIELDS, K_FIELDS, R_FIELDS, ModelImage, compare_cameras, mvs_intrinsics_in_colmap, mvs_pose,
)
from .mapas_profundidade import backproject, compare_depths, distribution, resize_calibration
from .reconstrucao_telhados import XYZ

PLY_SCALARS = {
    "uchar": "u1", "uint8": "u1", "uint": "<u4", "uint32": "<u4",
    "int": "<i4", "int32": "<i4", "float": "<f4", "float32": "<f4",
    "double": "<f8", "float64": "<f8",
}
XYZ_FIELDS = ("x", "y", "z")
RGB_FIELDS = ("red", "green", "blue")
NORMAL_FIELDS = ("nx", "ny", "nz")
BLOCK_POINTS = 250_000
VIEW_COUNTS = np.array([mask.bit_count() for mask in range(64)], dtype=np.uint8)


@dataclass(frozen=True)
class PointCloud:
    xyz: np.ndarray
    views: np.ndarray | None = None  # one bit per distinct scene-local image index
    rgb: np.ndarray | None = None
    normals: np.ndarray | None = None


def _ply_header(stream):
    if stream.readline(32).strip() != b"ply":
        raise ValueError("Assinatura PLY ausente.")
    if stream.readline(64).strip() != b"format binary_little_endian 1.0":
        raise ValueError("Esperado PLY binário little-endian do OpenMVS.")
    count, fields = None, {}
    for _ in range(128):
        parts = stream.readline(4096).decode("ascii").split()
        if parts == ["end_header"]:
            if count is None or not set(XYZ_FIELDS) <= fields.keys():
                break
            return count, fields
        if parts and parts[0] in {"comment", "obj_info"}:
            continue
        if len(parts) == 3 and parts[:2] == ["element", "vertex"] and count is None:
            count = int(parts[2])
        elif count is not None and len(parts) in (3, 5) and parts[0] == "property" and parts[-1] not in fields:
            if len(parts) == 3 and parts[1] in PLY_SCALARS:
                fields[parts[-1]] = PLY_SCALARS[parts[1]]
            elif (len(parts) == 5 and parts[1] == "list" and parts[-1] in {"view_indices", "view_weights"}
                  and PLY_SCALARS.get(parts[2]) == "u1" and parts[3] in PLY_SCALARS):
                fields[parts[-1]] = ("u1", PLY_SCALARS[parts[3]])
            else:
                break
        else:
            break
    raise ValueError("Cabeçalho PLY incompatível com uma nuvem de vértices.")


def _view_masks(indices, n_images):
    if np.any((indices < 0) | (indices >= n_images)):
        raise ValueError("O PLY referencia uma vista fora da cena.")
    masks = np.bitwise_or.reduce(np.left_shift(np.uint8(1), indices.astype(np.uint8)), axis=-1, initial=0)
    if np.any(VIEW_COUNTS[masks] != indices.shape[-1]):
        raise ValueError("O PLY repete uma vista no mesmo ponto.")
    return masks


def _uniform_vertices(path, offset, count, fields, n_images):
    lists = sum(isinstance(field, tuple) for field in fields.values())
    fixed_bytes = sum(np.dtype(field).itemsize if isinstance(field, str) else np.dtype(field[0]).itemsize
                      for field in fields.values())
    item_bytes = sum(np.dtype(field[1]).itemsize for field in fields.values() if isinstance(field, tuple))
    remaining = path.stat().st_size - offset
    if count == 0 and remaining == 0:
        return PointCloud(np.empty((0, 3)), np.empty(0, dtype="u1") if "view_indices" in fields else None)
    if count <= 0 or remaining < count * fixed_bytes or remaining > count * (fixed_bytes + n_images * item_bytes):
        raise ValueError("Comprimento do PLY incompatível com o total de vértices.")
    candidates = range(n_images + 1) if lists else (0,)
    for length in candidates:
        if count * (fixed_bytes + length * item_bytes) != remaining:
            continue
        dtype_fields = []
        for key, field in fields.items():
            if isinstance(field, tuple):
                dtype_fields.extend([(key + "_count", field[0]), (key, field[1], (length,))])
            else:
                dtype_fields.append((key, field))
        data = np.memmap(path, np.dtype(dtype_fields), mode="r", offset=offset, shape=(count,))
        if any(np.any(data[key + "_count"] != length) for key, field in fields.items() if isinstance(field, tuple)):
            return None
        views = _view_masks(data["view_indices"], n_images) if "view_indices" in fields else None
        return PointCloud(
            np.column_stack([data[field] for field in XYZ_FIELDS]), views,
            np.column_stack([data[field] for field in RGB_FIELDS]) if set(RGB_FIELDS) <= fields.keys() else None,
            np.column_stack([data[field] for field in NORMAL_FIELDS]) if set(NORMAL_FIELDS) <= fields.keys() else None,
        )
    return None


def _variable_vertices(stream, count, fields, n_images):
    # The native exporter writes scalar coordinates and attributes, then the
    # visibility lists. Decode each mixed-length record with one unpack.
    xyz = np.empty((count, 3), dtype="<f4")
    rgb = np.empty((count, 3), dtype="u1") if set(RGB_FIELDS) <= fields.keys() else None
    normals = np.empty_like(xyz) if set(NORMAL_FIELDS) <= fields.keys() else None
    views = np.empty(count, dtype="u1") if "view_indices" in fields else None
    codes = {"u1": "B", "<u4": "I", "<i4": "i", "<f4": "f", "<f8": "d"}
    first_list = next(i for i, field in enumerate(fields.values()) if isinstance(field, tuple))
    prefix = sum(np.dtype(field).itemsize for field in tuple(fields.values())[:first_list])
    descriptors = []
    for length in range(n_images + 1):
        code, numbers, counters = "<", {}, {}
        index = 0
        for name, field in fields.items():
            if isinstance(field, tuple):
                counters[name] = index
                code += f"B{length}{codes[field[1]]}"
                index += length + 1
            else:
                numbers[name] = index
                code += codes[field]
                index += 1
        descriptors.append((Struct(code), numbers, counters))
    offset = stream.tell()
    with mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
        for i in range(count):
            if offset + prefix >= len(data) or data[offset + prefix] > n_images:
                raise ValueError("Lista de vistas truncada ou inválida no PLY.")
            length = data[offset + prefix]
            entry, numbers, counters = descriptors[length]
            if offset + entry.size > len(data):
                raise ValueError("Lista de vistas truncada no PLY.")
            row = entry.unpack_from(data, offset)
            if any(row[loc] != length for loc in counters.values()):
                raise ValueError("Quantidade de índices e pesos de vistas diferente no PLY.")
            xyz[i] = [row[numbers[key]] for key in XYZ_FIELDS]
            if rgb is not None:
                rgb[i] = [row[numbers[key]] for key in RGB_FIELDS]
            if normals is not None:
                normals[i] = [row[numbers[key]] for key in NORMAL_FIELDS]
            if views is not None:
                start = counters["view_indices"] + 1
                mask = 0
                for view in row[start:start + length]:
                    if view >= n_images:
                        raise ValueError("O PLY referencia uma vista fora da cena.")
                    bit = 1 << view
                    if mask & bit:
                        raise ValueError("O PLY repete uma vista no mesmo ponto.")
                    mask |= bit
                views[i] = mask
            offset += entry.size
        complete = offset == len(data)
    if not complete:
        raise ValueError("Dados excedentes após o último vértice do PLY.")
    return PointCloud(xyz, views, rgb, normals)


def read_dense_ply(path, n_images):
    """Consume native view_indices per point, measured as distinct local image IDs."""
    if not 2 <= n_images <= 6:
        raise ValueError("O leitor espera de duas a seis vistas.")
    path = Path(path)
    try:
        with path.open("rb") as stream:
            count, fields = _ply_header(stream)
            if (any(fields[name] != "<f4" for name in XYZ_FIELDS)
                    or any(name in fields and fields[name] != ("u1", dtype)
                           for name, dtype in (("view_indices", "<u4"), ("view_weights", "<f4")))):
                raise ValueError("Tipos de posição ou visibilidade diferentes do exportador OpenMVS.")
            cloud = _uniform_vertices(path, stream.tell(), count, fields, n_images)
            if cloud is None:
                cloud = _variable_vertices(stream, count, fields, n_images)
            return cloud
    except (IndexError, ValueError) as failure:
        raise ValueError(f"PLY inválido {path.name}. {failure}") from failure


def _blocks(array, size):
    if type(size) is not int or size < 1:
        raise ValueError("O bloco deve ter um número positivo de pontos.")
    for start in range(0, len(array), size):
        yield array[start:start + size]


def pointcloud_diagnostics(cloud, cameras, *, block_size=BLOCK_POINTS):
    xyz = cloud.xyz
    finite = np.isfinite(xyz).all(axis=1)
    valid = xyz[finite] if not finite.all() else xyz
    unique = len(np.unique(valid, axis=0))
    report = dict(points=len(xyz), finite_points=len(valid), nonfinite_points=int((~finite).sum()),
                  unique_coordinates=unique, exact_duplicate_records=len(valid) - unique,
                  colors_present=cloud.rgb is not None, normals_present=cloud.normals is not None,
                  visibility_present=cloud.views is not None, **distribution(valid[:, 2], "z_m"))
    if cloud.normals is not None:
        report["finite_normals"] = int(np.isfinite(cloud.normals).all(axis=1).sum())
    for axis, values in zip("xyz", valid.T, strict=True):
        report.update({f"{axis}_min_m": float(values.min()) if values.size else np.nan,
                       f"{axis}_max_m": float(values.max()) if values.size else np.nan,
                       f"{axis}_extent_m": float(np.ptp(values)) if values.size else np.nan,
                       f"centroid_{axis}_m": float(values.mean(dtype=np.float64)) if values.size else np.nan})
    forward = dict.fromkeys(cameras, 0)
    inside = dict.fromkeys(cameras, 0)
    associated, associated_inside = dict.fromkeys(cameras, 0), dict.fromkeys(cameras, 0)
    all_forward, behind_associated = 0, 0
    for block_index, block in enumerate(_blocks(xyz, block_size)):
        block_finite = np.isfinite(block).all(axis=1)
        block = block[block_finite]
        start = block_index * block_size
        views = None if cloud.views is None else cloud.views[start:start + len(block_finite)][block_finite]
        joint = np.ones(len(block), dtype=bool)
        for index, (image, camera) in enumerate(cameras.items()):
            camera_xyz = camera.pose.world_to_camera(block)
            ahead = camera_xyz[:, 2] > 0
            projected = in_sensor(project_pinhole(camera_xyz, camera.intrinsics), camera.intrinsics)
            forward[image] += int(ahead.sum())
            inside[image] += int(projected.sum())
            if views is not None:
                seen = (views & (1 << index)) != 0
                associated[image] += int(seen.sum())
                associated_inside[image] += int((seen & projected).sum())
                behind_associated += int((seen & ~ahead).sum())
            joint &= ahead
        all_forward += int(joint.sum())
    report["front_all_fraction"] = all_forward / len(valid) if len(valid) else np.nan
    report["front_fraction_by_image"] = {k: v / len(valid) if len(valid) else np.nan for k, v in forward.items()}
    report["reprojected_inside_crop_fraction_by_image"] = {
        k: v / len(valid) if len(valid) else np.nan for k, v in inside.items()
    }
    if cloud.views is None:
        return report, pd.DataFrame(columns=["distinct_views", "points", "fraction"])
    report["associated_counts_by_image"] = associated
    report["points_behind_associated_views"] = behind_associated
    report["associated_inside_crop_fraction_by_image"] = {
        k: associated_inside[k] / count if count else np.nan for k, count in associated.items()
    }
    counts = np.bincount(VIEW_COUNTS[cloud.views], minlength=len(cameras) + 1)
    support = pd.DataFrame(dict(distinct_views=np.arange(len(counts)), points=counts,
                                fraction=counts / len(xyz) if len(xyz) else np.nan))
    return report, support


def height_extremes(xyz, cell_metres=1., *, block_size=BLOCK_POINTS):
    """Quantiles of the integral cloud and spatial counts for the P1/P99 tails."""
    col = xyz[:, 2]
    values = col[np.isfinite(xyz).all(axis=1)]
    columns = ["i", "j", "cell_metres", "tail", "points"]
    if not len(values):
        return {}, pd.DataFrame(columns=columns)
    percentiles = (0, 1, 5, 25, 50, 75, 95, 99, 100)
    heights = np.percentile(values, percentiles)
    summary = {f"z_p{percentile:02}_m": float(z) for percentile, z in zip(percentiles, heights, strict=True)}
    summary["z_range_m"] = float(heights[-1] - heights[0])
    del values
    cells = []
    for points in _blocks(xyz, block_size):
        valid = np.isfinite(points).all(axis=1)
        for side, selected in (("below_p01", points[:, 2] < heights[1]), ("above_p99", points[:, 2] > heights[-2])):
            xy = np.floor(points[valid & selected, :2].astype(np.float64) / cell_metres).astype(np.int64)
            ij, counts = np.unique(xy, axis=0, return_counts=True)
            cells.append(pd.DataFrame(dict(i=ij[:, 0], j=ij[:, 1], cell_metres=cell_metres, tail=side, points=counts)))
    grid = pd.concat(cells, ignore_index=True).groupby(columns[:-1], as_index=False).points.sum()
    for side in ("below_p01", "above_p99"):
        summary[side] = int(grid.loc[grid["tail"].eq(side), "points"].sum())
    return summary, grid


def building_outlines(preparation):
    """Use the 07D polygons exclusively to describe the resulting coverage."""
    references = preparation.references.merge(
        preparation.vertices[["building_id", "vertex_id", "ordem"]],
        on=["building_id", "vertex_id"], validate="one_to_one",
    ).sort_values(["building_id", "ordem"])
    return {key: shapely.make_valid(shapely.Polygon(group[XYZ[:2]].to_numpy()))
            for key, group in references.groupby("building_id") if len(group) >= 3}


def coverage_grid(xyz, region, cell_m=1., *, block_size=BLOCK_POINTS):
    """Count all finite points in clipped cells and retain exact height quantiles."""
    if region.is_empty or region.area <= 0 or not np.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("Região ou lado de célula inválido.")
    xmin, ymin, xmax, ymax = region.bounds
    lo = np.floor(np.array([xmin, ymin]) / cell_m).astype(np.int64)
    hi = np.floor(np.array([xmax, ymax]) / cell_m).astype(np.int64)
    width, height = map(int, hi - lo + 1)
    if width * height > 1_000_000:
        raise ValueError("A grade ultrapassa um milhão de células. Aumente CELL_METRES.")
    j, i = np.divmod(np.arange(width * height), width)
    x, y = (lo[0] + i) * cell_m, (lo[1] + j) * cell_m
    areas = shapely.area(shapely.intersection(region, shapely.box(x, y, x + cell_m, y + cell_m)))
    shapely.prepare(region)
    indices, heights = [], []
    boundary_reassigned = 0
    for block in _blocks(xyz, block_size):
        block = block[np.isfinite(block).all(axis=1)]
        inside = block[shapely.intersects_xy(region, block[:, 0], block[:, 1])]
        cells = np.floor(inside[:, :2] / cell_m).astype(np.int64) - lo
        keys = cells[:, 1] * width + cells[:, 0]
        # Boundary points on a grid line belong to the floor cell if it intersects
        # the region with positive area. Otherwise use a touching interior cell.
        boundary = np.flatnonzero(areas[keys] == 0)
        for index in boundary:
            ci, cj = cells[index]
            px, py = inside[index, :2]
            neighbors = ((u, v) for u in (ci, ci - 1) for v in (cj, cj - 1))
            for u, v in neighbors:
                key = v * width + u
                if (0 <= u < width and 0 <= v < height and areas[key] > 0
                        and x[key] <= px <= x[key] + cell_m and y[key] <= py <= y[key] + cell_m):
                    keys[index] = key
                    boundary_reassigned += 1
                    break
        indices.append(keys)
        heights.append(inside[:, 2])
    keys = np.concatenate(indices) if indices else np.empty(0, dtype=np.int64)
    z = np.concatenate(heights) if heights else np.empty(0)
    order = np.lexsort((z, keys))
    counts = np.bincount(keys, minlength=len(areas))
    occupied = counts > 0
    stops = np.cumsum(counts)
    first, last = (stops - counts)[occupied], stops[occupied] - 1
    limits = np.full((3, len(areas)), np.nan)
    limits[:, occupied] = np.vstack([z[order[first]], (z[order[(first + last) // 2]].astype(float)
                                                     + z[order[(first + last + 1) // 2]]) / 2, z[order[last]]])
    effective = areas > 0
    density = np.divide(counts, areas, out=np.full(len(areas), np.nan), where=effective)
    grid = pd.DataFrame(dict(i=i + lo[0], j=j + lo[1], x_min_m=x, y_min_m=y, cell_m=cell_m,
                             area_m2=areas, points=counts, density_per_m2=density,
                             z_min_m=limits[0], z_median_m=limits[1], z_max_m=limits[2],
                             z_range_m=limits[2] - limits[0]))
    occupied_effective = occupied & effective
    metrics = dict(
        points=len(z), fraction=len(z) / len(xyz) if len(xyz) else np.nan,
        outside_fraction=1. - len(z) / len(xyz) if len(xyz) else np.nan, area_m2=region.area,
        density_per_m2=len(z) / region.area, cells=int(effective.sum()),
        occupied_cells=int(occupied_effective.sum()), empty_cells=int((effective & ~occupied).sum()),
        cell_occupancy_fraction=float(occupied_effective.sum() / effective.sum()),
        area_weighted_occupancy=float(areas[occupied_effective].sum() / region.area),
        empty_cell_area_m2=float(areas[effective & ~occupied].sum()),
        boundary_points_reassigned=boundary_reassigned, points_in_zero_area_cells=int(counts[~effective].sum()),
        **distribution(z, "z_m"), **distribution(density[effective], "cell_density_per_m2"),
    )
    return metrics, grid[effective | occupied].reset_index(drop=True)


def matrix_from_row(row, fields):
    return np.asarray([row[name] for name in fields]).reshape(3, 3)


def camera_readback(original, name, matrix, rotation, center, size, samples, representation):
    """Compare XYZ projections and K in the original COLMAP crop convention."""
    before = original[name]
    native = (before.intrinsics.width, before.intrinsics.height)
    recovered = resize_calibration(matrix, size, native)
    after = ModelImage(before.image_id, before.camera_key, mvs_pose(rotation, center),
                       mvs_intrinsics_in_colmap(recovered, *native), quaternion_xyzw(rotation))
    return compare_cameras({name: before}, {name: after}, samples, representation).assign(
        native_width=native[0], native_height=native[1], effective_width=size[0], effective_height=size[1],
        longest_side_scale=max(size) / max(native),
    )


def scene_readback(work, rows, metadata, original_rows, cameras, samples, masks_enabled):
    count = len(original_rows)
    if (metadata["transform_max_abs_from_identity"] != 0 or metadata["camera_scalar_bytes"] != 8
            or metadata["coordinate_bytes"] != 4 or metadata["images"] != count
            or len(rows) != count or set(rows.mvs_index) != set(range(count))):
        raise ValueError("A cena resultante alterou a transformação global, os tipos ou as câmeras.")
    key_fields = ["mvs_index", "mvs_image_id", "mvs_platform_id", "mvs_camera_id", "mvs_pose_id", "path"]
    if not rows[key_fields].equals(original_rows[key_fields]):
        raise ValueError("A cena resultante alterou os identificadores ou os caminhos das imagens.")
    diagnostics = []
    for row in rows.to_dict(orient="records"):
        name = Path(row["path"]).name
        size = (row["width"], row["height"])
        if not (work / row["path"]).is_file() or min(size) <= 0:
            raise ValueError(f"Imagem ou dimensão indisponível na cena publicada. {name}")
        expected_mask = f"workspace/masks/{Path(name).stem}.mask.png" if masks_enabled else ""
        if row["mask_path"] != expected_mask or (expected_mask and not (work / expected_mask).is_file()):
            raise ValueError(f"Referência de máscara incompatível na cena publicada. {name}")
        diagnostics.append(camera_readback(cameras, name, matrix_from_row(row, K_FIELDS),
                                           matrix_from_row(row, R_FIELDS), [row[key] for key in C_FIELDS],
                                           size, samples, "scene_interface"))
    return pd.concat(diagnostics, ignore_index=True)


def projected_depth_masks(depthmap, photo, preparation, photos):
    """Diagnose the 08C silhouette and approximate overlap on a fixed horizontal plane."""
    w, h = depthmap.size
    native = (photo.intrinsics.width, photo.intrinsics.height)
    scale = max(depthmap.image_size) / max(native)
    to_dmap = scale * (np.array(depthmap.size) / depthmap.image_size)
    u0, v0 = preparation.photos[photo.label].crop.offset
    region_full = preparation.photos[photo.label].main.silhouette
    plane = (preparation.settings.z_min_m + preparation.settings.z_max_m) / 2
    roi, overlap = np.empty((h, w), dtype=bool), np.empty((h, w), dtype=bool)
    supported = {}
    for other in photos:
        if other.valid_fraction < 1:
            with Image.open(other.mask) as mask:
                supported[other.label] = np.array(mask) == 255
    for start in range(0, h, 128):
        stop = min(h, start + 128)
        u, v = np.meshgrid(np.arange(w), np.arange(start, stop))
        roi[start:stop] = shapely.intersects_xy(region_full, (u + .5) / to_dmap[0] + u0,
                                                (v + .5) / to_dmap[1] + v0)
        uv = np.column_stack([u.ravel(), v.ravel()])
        rays = backproject(uv, np.ones(len(uv)), depthmap.matrix, depthmap.rotation,
                           np.zeros(3))
        z = rays[:, 2]
        distance = np.divide(plane - depthmap.center[2], z, out=np.zeros(len(z)), where=np.abs(z) > 1e-12)
        common = distance > 0
        xyz = depthmap.center + rays * distance[:, None]
        for other in photos:
            camera = other.intrinsics
            proj = project_pinhole(other.known.pose.world_to_camera(xyz), camera)
            interior = in_sensor(proj, camera)
            if other.label in supported:
                xy = proj[interior].astype(int)
                interior[interior] = supported[other.label][xy[:, 1], xy[:, 0]]
            common &= interior
        overlap[start:stop] = common.reshape(stop - start, w)
    return dict(roi_projection=roi, overlap_plane=overlap), plane


def sparse_depth_comparison(points, cameras, maps, local_indices, settings):
    """Report track-weighted and unique-XYZ diagnostics without altering the input."""
    xyz = points[["x_m", "y_m", "z_m"]].to_numpy()
    tracks = points.views.astype(str).str.split()
    diagnostics, samples = [], []
    for name, camera in cameras.items():
        selected = tracks.map(lambda views: str(local_indices[name]) in views).to_numpy()
        indices = np.flatnonzero(selected)
        _, take = np.unique(xyz[indices], axis=0, return_index=True)
        subsets = {"records": indices, "unique_xyz": indices[np.sort(take)]}
        target = maps.get(camera.image_id)
        for label, subset in subsets.items():
            expected = camera.pose.world_to_camera(xyz[subset])[:, 2]
            row = dict(image=name, sample=label, points=len(subset),
                       **distribution(expected, "sparse_z_camera_m"))
            if target is not None:
                result = compare_depths(xyz[subset], target, settings)
                row.update(
                    depth_available=int(result.measured_m.notna().sum()),
                    availability=float(result.measured_m.notna().mean()),
                    **result.status.value_counts().to_dict(), **distribution(result.delta_m, "delta_m"),
                )
                if label == "records":
                    samples.append(result.assign(image=name, sparse_id=points.iloc[subset].point_id.to_numpy()))
            diagnostics.append(row)
    return pd.DataFrame(diagnostics), (pd.concat(samples, ignore_index=True) if samples else pd.DataFrame())
