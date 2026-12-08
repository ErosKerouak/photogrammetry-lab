"""Read OpenMVS 2.4.0 depth maps and diagnose their fixed-camera geometry."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .camera_colmap import colmap_to_ideal_pixels, project_pinhole
from .interface_openmvs import mvs_intrinsics_in_colmap, mvs_pose

# HeaderDepthDataRaw (Interface.h), ExportDepthDataRaw (DepthMap.cpp) and
# scripts/python/MvsUtils.py, OpenMVS v2.4.0. The tested x64 build is little endian.
HEADER = struct.Struct("<2sBB4I2f")
CHANNELS = (("depth", "<f4", ()), ("normals", "<f4", (3,)),
            ("confidence", "<f4", ()), ("views", "u1", (4,)))


def resize_matrix(matrix, sx, sy):
    """Map integer-centered pixels through an OpenMVS half-pixel resize."""
    if not np.isfinite([sx, sy]).all() or min(sx, sy) <= 0:
        raise ValueError("Escala de raster inválida.")
    return np.array([[sx, 0., (sx - 1.) / 2.],
                     [0., sy, (sy - 1.) / 2.], [0., 0., 1.]]) @ matrix


def resize_calibration(matrix, source_size, target_size):
    """OpenMVS Image::UpdateCamera uses the longest dimension for both axes."""
    scale = max(target_size) / max(source_size)
    return resize_matrix(matrix, scale, scale)


def backproject(pixels, depth, matrix, rotation, center):
    """Use camera-axis Z in metres and integer-centered OpenMVS pixels."""
    pixels, depth = np.asarray(pixels, dtype=float), np.asarray(depth, dtype=float)
    if pixels.shape != depth.shape + (2,):
        raise ValueError("Cada profundidade precisa de um par de coordenadas de imagem.")
    rays = np.concatenate([pixels, np.ones(depth.shape + (1,))], axis=-1)
    xyz = ((rays @ np.linalg.inv(matrix).T) * depth[..., None]) @ rotation + center
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(pixels).all(axis=-1)
    return np.where(valid[..., None], xyz, np.nan)


@dataclass(frozen=True)
class DepthMap:
    path: Path
    image_path: str
    image_size: tuple[int, int]
    image_ids: tuple[int, ...]
    image_matrix: np.ndarray
    rotation: np.ndarray
    center: np.ndarray
    stored_range: tuple[float, float]
    depth: np.ndarray
    normals: np.ndarray | None = None
    confidence: np.ndarray | None = None
    views: np.ndarray | None = None

    @property
    def size(self):
        return self.depth.shape[::-1]

    @property
    def matrix(self):
        return resize_matrix(self.image_matrix, *(np.array(self.size) / self.image_size))

    @property
    def valid(self):
        return np.isfinite(self.depth) & (self.depth > 0)


def read_depthmap(path):
    """Check the complete layout before memory-mapping depth and optional channels."""
    path = Path(path)
    try:
        with path.open("rb") as stream:
            magic, flags, _, iw, ih, w, h, near, far = HEADER.unpack(stream.read(HEADER.size))
            if (magic != b"DR" or not (flags & 1) or flags & ~15
                    or not (0 < w <= iw and 0 < h <= ih)
                    or not np.isfinite([near, far]).all() or not 0 <= near <= far):
                raise ValueError("Cabeçalho DMAP incompatível.")
            name_len, = struct.unpack("<H", stream.read(2))
            name = stream.read(name_len).decode("utf-8")
            count, = struct.unpack("<I", stream.read(4))
            if not name or "\x00" in name or not 1 <= count <= 256:
                raise ValueError("Nome ou quantidade de vistas inválidos no DMAP.")
            ids = struct.unpack(f"<{count}I", stream.read(4 * count))
            if len(set(ids)) != len(ids) or 0xffffffff in ids:
                raise ValueError("Identificadores de vistas inválidos no DMAP.")
            k, r, c = np.split(np.frombuffer(stream.read(21 * 8), dtype="<f8"), [9, 18])
            k, r = k.reshape(3, 3), r.reshape(3, 3)
            offset = stream.tell()
        mvs_pose(r, c)
        mvs_intrinsics_in_colmap(k, iw, ih)
        layout = []
        for bit, (channel, dtype, suffix) in enumerate(CHANNELS):
            if flags & (1 << bit):
                shape = (h, w, *suffix)
                layout.append((channel, dtype, shape, offset))
                offset += h * w * (suffix[0] if suffix else 1) * np.dtype(dtype).itemsize
        if path.stat().st_size != offset:
            raise ValueError("Comprimento do DMAP incompatível com seus canais.")
        arrays = {name: np.memmap(path, dtype, mode="r", shape=shape, offset=start)
                  for name, dtype, shape, start in layout}
        return DepthMap(path, name, (iw, ih), ids, k, r, c, (near, far), **arrays)
    except (ValueError, struct.error) as failure:
        raise ValueError(f"DMAP inválido {path.name}. {failure}") from failure


def distribution(values, prefix):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    keys = ("min", "p05", "median", "p95", "max")
    quantiles = np.percentile(values, [0, 5, 50, 95, 100]) if values.size else [np.nan] * len(keys)
    return {f"{prefix}_{name}": float(value) for name, value in zip(keys, quantiles, strict=True)}


def depth_diagnostics(depthmap, projected_masks=None):
    """Report global, ROI and overlap availability by pixel center."""
    valid = depthmap.valid
    report = dict(pixels=valid.size, finite=int(np.isfinite(depthmap.depth).sum()),
                  positive=int((depthmap.depth > 0).sum()), valid=int(valid.sum()),
                  invalid=int((~valid).sum()), valid_fraction=float(valid.mean()),
                  **distribution(depthmap.depth[valid], "depth_m"))
    for label, mask in (projected_masks or {}).items():
        if mask.shape != valid.shape:
            raise ValueError("Máscara diagnóstica com dimensões diferentes do DMAP.")
        selected = int(mask.sum())
        available = int((mask & valid).sum())
        report.update({f"{label}_pixels": selected, f"{label}_valid": available,
                       f"{label}_valid_fraction": available / selected if selected else np.nan})
    if depthmap.confidence is not None:
        confidence = depthmap.confidence[valid]
        report.update(distribution(confidence, "confidence_raw"))
        report["confidence_finite_on_valid"] = int(np.isfinite(confidence).sum())
    if depthmap.normals is not None:
        normals = depthmap.normals[valid]
        report["normals_finite_on_valid"] = int(np.isfinite(normals).all(axis=1).sum())
        report.update(distribution(np.linalg.norm(normals, axis=1), "normal_norm"))
        for axis, component in zip("xyz", normals.T, strict=True):
            report.update(distribution(component, f"normal_camera_{axis}"))
    return report


@dataclass(frozen=True)
class ConsistencySettings:
    sample_limit: int = 50_000
    tolerance_relative: float = .01
    tolerance_metres: float = .02
    discontinuity_relative: float = .01

    def __post_init__(self):
        limits = (self.tolerance_relative, self.tolerance_metres, self.discontinuity_relative)
        if type(self.sample_limit) is not int or self.sample_limit < 1 or not np.isfinite(limits).all() or min(limits) < 0:
            raise ValueError("Critérios do diagnóstico de profundidade inválidos.")


def sample_depth(depth, pixels, discontinuity_relative):
    """Bilinear lookup using four positive finite samples on one local surface."""
    h, w = depth.shape
    u, v = np.asarray(pixels).T
    finite = np.isfinite(u) & np.isfinite(v)
    inside = finite & (0 <= u) & (u <= w - 1) & (0 <= v) & (v <= h - 1)
    supported = inside & (u < w - 1) & (v < h - 1)
    status = np.full(len(u), "outside", dtype="<U24")
    status[~finite] = "nonfinite"
    status[inside & ~supported] = "no_bilinear_support"
    values = np.full(len(u), np.nan)
    i = np.flatnonzero(supported)
    x, y = np.floor(u[i]).astype(int), np.floor(v[i]).astype(int)
    neighbors = np.array([depth[y, x], depth[y, x + 1], depth[y + 1, x], depth[y + 1, x + 1]])
    valid = np.isfinite(neighbors).all(axis=0) & (neighbors > 0).all(axis=0)
    status[i[~valid]] = "invalid_depth"
    d = neighbors[:, valid]
    sharp = (d.max(axis=0) - d.min(axis=0)) > discontinuity_relative * d.min(axis=0)
    status[i[valid][sharp]] = "discontinuity"
    selected = i[valid][~sharp]
    dx, dy = u[selected] % 1, v[selected] % 1
    weights = np.array([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
    values[selected] = (d[:, ~sharp] * weights).sum(axis=0)
    status[selected] = "sampled"
    return values, status


def compare_depths(xyz, target, settings=ConsistencySettings()):
    """Compare a world sample with the observed Z in one target camera."""
    camera = mvs_pose(target.rotation, target.center).world_to_camera(xyz)
    expected = camera[:, 2]
    uv = colmap_to_ideal_pixels(project_pinhole(camera, mvs_intrinsics_in_colmap(target.matrix, *target.size)))
    observed, status = sample_depth(target.depth, uv, settings.discontinuity_relative)
    status[expected <= 0] = "behind_camera"
    delta = observed - expected
    tolerance = np.maximum(settings.tolerance_metres, settings.tolerance_relative * expected)
    status[np.isfinite(delta) & (np.abs(delta) <= tolerance)] = "consistent"
    status[delta < -tolerance] = "possible_occlusion"
    status[delta > tolerance] = "farther_surface"
    return pd.DataFrame(dict(u_px=uv[:, 0], v_px=uv[:, 1], predicted_m=expected,
                             measured_m=observed, delta_m=delta, status=status))


def reciprocal_depths(source, target, settings=ConsistencySettings()):
    """Take evenly spaced ranks in the raster-order set of valid source pixels."""
    valid = np.flatnonzero(source.valid)
    if len(valid) > settings.sample_limit:
        valid = valid[np.linspace(0, len(valid) - 1, settings.sample_limit, dtype=np.int64)]
    v, u = np.divmod(valid, source.size[0])
    xyz = backproject(np.column_stack((u, v)), source.depth[v, u], source.matrix,
                      source.rotation, source.center)
    return compare_depths(xyz, target, settings).assign(
        source_id=source.image_ids[0], target_id=target.image_ids[0], source_u_px=u, source_v_px=v,
    )
