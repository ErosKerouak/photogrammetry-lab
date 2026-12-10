"""Numerical and raster operations for conventional orthophotos on the local grid."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import shapely
from affine import Affine
from rasterio.features import rasterize
from rasterio.windows import Window

from .fotogrametria import CAM, ground_to_pixels, orientation
from .interpolacao_terreno import bilinear_at_centers
from .preparacao_imagens import MASK_ERRORS, bilinear_samples, map_ideal_pixels

ANGLE_NODATA = -9999.0
HORIZON_TOLERANCE_METRES = 1e-9
GRID_TOLERANCE = 1e-8
VALIDITY_BANDS = ("valid", "terrain", "main", "context")


@dataclass(frozen=True)
class LocalGrid:
    """A north-up raster with corner geotransform and center sampling in local XY."""

    bounds: tuple
    resolution: float
    origin: tuple = (0.0, 0.0)

    def __post_init__(self):
        if (len(self.bounds) != 4 or len(self.origin) != 2
                or not np.isfinite((*self.bounds, *self.origin, self.resolution)).all()
                or self.resolution <= 0):
            raise ValueError("A extensão, a resolução ou a origem da grade é inválida.")
        indices = (np.asarray(self.bounds).reshape(2, 2) - self.origin) / self.resolution
        if np.any(indices[1] <= indices[0]) or not np.allclose(indices, np.rint(indices), atol=GRID_TOLERANCE, rtol=0):
            raise ValueError("A extensão deve se alinhar à resolução e à origem comuns.")

    @classmethod
    def from_dataset(cls, dataset, origin=(0.0, 0.0)):
        transform = dataset.transform
        if (dataset.crs is not None or transform.a <= 0 or transform.b != 0 or transform.d != 0
                or transform.e != -transform.a):
            raise ValueError("Esperado um GeoTIFF cartesiano local com pixels quadrados e norte para cima.")
        grid = cls(tuple(dataset.bounds), transform.a, origin)
        if grid.shape != dataset.shape:
            raise ValueError("As dimensões do GeoTIFF divergem da extensão registrada.")
        return grid

    @property
    def shape(self):
        xmin, ymin, xmax, ymax = self.bounds
        return round((ymax - ymin) / self.resolution), round((xmax - xmin) / self.resolution)

    @property
    def transform(self):
        xmin, _, _, ymax = self.bounds
        return Affine(self.resolution, 0, xmin, 0, -self.resolution, ymax)

    @property
    def extent(self):
        xmin, ymin, xmax, ymax = self.bounds
        return xmin, xmax, ymin, ymax

    def record(self):
        return dict(bounds=list(self.bounds), resolution_metres=self.resolution, origin=list(self.origin),
                    shape=list(self.shape), transform=list(self.transform)[:6], epsg=None,
                    reference_system="original local Cartesian", unit="metre",
                    pixel_convention="external corner affine, center sampling, local north first")

    def windows(self, size):
        height, width = self.shape
        for row in range(0, height, size):
            for col in range(0, width, size):
                yield Window(col, row, min(size, width - col), min(size, height - row))

    def centers(self, window):
        x, y = self.xy(window.row_off + np.arange(window.height) + 0.5,
                       window.col_off + np.arange(window.width) + 0.5)
        xx, yy = np.meshgrid(x, y)
        return np.column_stack((xx.ravel(), yy.ravel()))

    def xy(self, row, col):
        """Translate corner-relative raster coordinates to local XY."""
        xmin, _, _, ymax = self.bounds
        return xmin + col * self.resolution, ymax - row * self.resolution

    def fractional_indices(self, x, y):
        xmin, _, _, ymax = self.bounds
        return (ymax - y) / self.resolution, (x - xmin) / self.resolution

    def pixel(self, x, y):
        """Return the containing row and column of an exact XY coordinate."""
        row, col = self.fractional_indices(x, y)
        height, width = self.shape
        if not (0 <= row < height and 0 <= col < width):
            raise ValueError("A posição está fora da extensão da ortofoto.")
        return int(np.floor(row)), int(np.floor(col))

    def window_for(self, bounds):
        xmin, ymin, xmax, ymax = bounds
        top, left = self.fractional_indices(xmin, ymax)
        bottom, right = self.fractional_indices(xmax, ymin)
        height, width = self.shape
        col0, col1 = max(0, int(np.floor(left))), min(width, int(np.ceil(right)))
        row0, row1 = max(0, int(np.floor(top))), min(height, int(np.ceil(bottom)))
        if row1 <= row0 or col1 <= col0:
            raise ValueError("A região de recorte está fora da extensão da grade.")
        return Window(col0, row0, col1 - col0, row1 - row0)


@dataclass(frozen=True)
class RegionPixels:
    """Pixel intersection mask with fractional areas kept only on the boundary."""

    mask: np.ndarray
    boundary: tuple
    fraction: np.ndarray
    cell_area: float

    def area(self, selection=None):
        if selection is None:
            interior_count = self.mask.sum()
            correction = self.fraction[self.mask[self.boundary]] - 1
        else:
            interior_count = np.count_nonzero(selection & self.mask)
            use = selection[self.boundary] & self.mask[self.boundary]
            correction = self.fraction[use] - 1
        return float((interior_count + correction.sum()) * self.cell_area)


def region_pixels(grid, polygon):
    """Match the 09C positive-area rule using exact clipping on the boundary."""
    if not polygon.is_valid or polygon.is_empty or polygon.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError("A região deve ser um polígono válido.")
    mask = rasterize([polygon], out_shape=grid.shape, transform=grid.transform, dtype=np.uint8).astype(bool)
    border = rasterize([polygon.boundary], out_shape=grid.shape, transform=grid.transform, all_touched=True,
                       dtype=np.uint8)
    row, col = np.nonzero(border)
    x, y = grid.xy(row, col)
    r = grid.resolution
    boxes = shapely.box(x, y - r, x + r, y)
    fraction = np.clip(shapely.area(shapely.intersection(polygon, boxes)) / r**2, 0, 1)
    mask[row, col] = fraction > 0
    return RegionPixels(mask, (row, col), fraction, r**2)


def terrain_heights(mdt_values, mdt_grid, ortho_grid, context, tile_size):
    """Interpolate the approved surface once on the centers of the common fine grid."""
    result = np.full(ortho_grid.shape, np.nan, dtype=np.float64)
    for window in ortho_grid.windows(tile_size):
        span = window.toslices()
        inside = context[span].ravel()
        positions = ortho_grid.centers(window)[inside]
        result[span][inside.reshape(context[span].shape)] = bilinear_at_centers(mdt_values, mdt_grid, positions)
    return result


def project_observed(eop, image, xyz, camera=CAM):
    """Use the project's collinearity and checked Brown inverse on front-facing points."""
    xyz = np.asarray(xyz, dtype=np.float64)
    finite = np.isfinite(xyz).all(axis=1)
    center, rotation = orientation(eop, image)
    delta = xyz - center
    depth = np.einsum("ij,j->i", delta, rotation[2])
    front = finite & (depth < -HORIZON_TOLERANCE_METRES)
    ideal, _ = ground_to_pixels(eop, image, xyz[front], mode="direct", lens=False, camera=camera)
    mapped = map_ideal_pixels(ideal, camera)
    towards_camera = -delta[front][mapped.valid]
    angles = np.degrees(np.arctan2(np.hypot(towards_camera[:, 0], towards_camera[:, 1]), towards_camera[:, 2]))
    valid = front.copy()
    valid[front] = mapped.valid
    stats = {field: int(np.count_nonzero(getattr(mapped, field))) for field in MASK_ERRORS}
    stats.update(nonfinite_xyz=int((~finite).sum()), behind_or_horizon=int((finite & ~front).sum()),
                 geometric_pixels=int(front.sum()) - stats["nonfinite"] - stats["brown_unconverged"]
                 - stats["outside_sensor"], brown_max_cycle_px=mapped.max_finite_cycle_px)
    return mapped, valid, angles, stats


def rectify_photo(photo, eop, image, heights, grid, tile_size, camera=CAM):
    """Rectify a single decoded original using the common terrain and 08C bilinear sampler."""
    if photo.shape != (camera.height, camera.width, 3) or photo.dtype != np.uint8:
        raise ValueError("O JPEG decodificado deve corresponder ao sensor RGB UInt8.")
    start = perf_counter()
    rgb = np.zeros((*grid.shape, 3), dtype=np.uint8)
    incidence = np.full(grid.shape, np.nan, dtype=np.float64)
    counts = dict.fromkeys((*MASK_ERRORS, "nonfinite_xyz", "behind_or_horizon", "geometric_pixels"), 0)
    max_cycle = 0.0
    for window in grid.windows(tile_size):
        span = window.toslices()
        z = heights[span]
        terrain_valid = np.isfinite(z)
        if not terrain_valid.any():
            continue
        xy = grid.centers(window)[terrain_valid.ravel()]
        mapped, valid, angles, stats = project_observed(eop, image, np.column_stack((xy, z[terrain_valid])), camera)
        selected = terrain_valid.copy()
        selected[terrain_valid] = valid
        rgb[span][selected] = bilinear_samples(photo, mapped)[mapped.valid]
        incidence[span][selected] = angles
        for field in counts:
            counts[field] += stats[field]
        max_cycle = max(max_cycle, stats["brown_max_cycle_px"] or 0.0)
    return rgb, incidence, counts | dict(max_brown_cycle_px=max_cycle, rectification_seconds=perf_counter() - start)


def merge_photo(rgb, angle, source, views, photo_rgb, photo_angle, code):
    """Choose the minimum float64 angle, breaking exact ties by global image code."""
    eligible = np.isfinite(photo_angle)
    views += eligible
    take = eligible & ((photo_angle < angle) | ((photo_angle == angle) & (code < source)))
    rgb[take] = photo_rgb[take]
    angle[take] = photo_angle[take]
    source[take] = code


def seam_segments(grid, source):
    """Return shared pixel edges separating two valid radiometric sources."""
    left, right = source[:, :-1], source[:, 1:]
    north, south = source[:-1, :], source[1:, :]
    row, col = np.nonzero((left != right) & (left > 0) & (right > 0))
    x, y = grid.xy(row, col + 1)
    vertical = np.stack((np.column_stack((x, y)), np.column_stack((x, y - grid.resolution))), axis=1)
    row, col = np.nonzero((north != south) & (north > 0) & (south > 0))
    x, y = grid.xy(row + 1, col)
    horizontal = np.stack((np.column_stack((x, y)), np.column_stack((x + grid.resolution, y))), axis=1)
    return np.concatenate((vertical, horizontal))


def write_verified_tiff(path, grid, layers, *, mask=None, nodata=None, rgb=False, units=None, threads=1, tags=None):
    """Write tiled GeoTIFFs, then compare all original values and masks window by window."""
    import rasterio
    from rasterio.enums import ColorInterp

    height, width = grid.shape
    bands = tuple(layers.values())
    dtype = bands[0].dtype
    if any(item.shape != grid.shape or item.dtype != dtype for item in bands):
        raise ValueError("As bandas do GeoTIFF devem compartilhar forma e tipo.")
    if mask is not None and (mask.shape != grid.shape or mask.dtype != np.bool_):
        raise ValueError("A máscara interna deve ser binária e compartilhar a grade.")
    rgb_colours = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
    block = 512
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            path, "w", driver="GTiff", dtype=dtype, width=width, height=height, count=len(bands),
            crs=None, transform=grid.transform, nodata=nodata, compress="deflate",
            predictor=3 if np.issubdtype(dtype, np.floating) else 2, tiled=True, blockxsize=block, blockysize=block,
            num_threads=threads, photometric="RGB" if rgb else "MINISBLACK",
        ) as dst:
            if rgb:
                dst.colorinterp = rgb_colours
            dst.update_tags(AREA_OR_POINT="Area", REFERENCE_SYSTEM="original local Cartesian",
                            HORIZONTAL_UNIT="metre", **(tags or {}))
            for number, name in enumerate(layers, start=1):
                dst.set_band_description(number, name)
                if units is not None:
                    dst.set_band_unit(number, units[number - 1])
            for window in grid.windows(block):
                span = window.toslices()
                dst.write(np.stack([item[span] for item in bands]), window=window)
                if mask is not None:
                    dst.write_mask(mask[span].astype(np.uint8) * 255, window=window)
    with rasterio.open(path) as observed:
        if (observed.shape != grid.shape or observed.transform != grid.transform or observed.crs is not None
                or observed.nodata != nodata or observed.dtypes != (dtype.name,) * len(bands)
                or observed.descriptions != tuple(layers) or (units is not None and observed.units != tuple(units))
                or observed.compression.value.lower() != "deflate" or observed.block_shapes != [(block, block)] * len(bands)
                or (rgb and observed.colorinterp != rgb_colours)
                or (mask is not None and tuple(observed.files) != (str(path),))):
            raise ValueError(f"A geometria, a codificação ou os metadados divergem em {path.name}.")
        for window in grid.windows(block):
            span = window.toslices()
            expected = np.stack([item[span] for item in bands])
            if mask is not None:
                expected_masks = np.broadcast_to(mask[span], expected.shape)
            elif nodata is not None:
                expected_masks = expected != nodata
            else:
                expected_masks = np.ones(expected.shape, dtype=bool)
            if (not np.array_equal(observed.read(window=window), expected)
                    or not np.array_equal(observed.read_masks(window=window) != 0, expected_masks)):
                raise ValueError(f"Os dados ou a máscara do GeoTIFF divergem em {path.name}.")
