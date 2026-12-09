"""Read retained vertices and characterize their elevations on a shared metric grid."""

from contextlib import contextmanager
from dataclasses import dataclass
from mmap import ACCESS_READ, mmap
from pathlib import Path

import numpy as np
import shapely

from .analise_densa import NORMAL_FIELDS, RGB_FIELDS, XYZ_FIELDS, _ply_header, _view_masks
from .diagnosticos_filtragem import height_summary
from .produtos_filtragem import check_source

PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


@dataclass(frozen=True)
class VertexBlock:
    indices: np.ndarray
    offsets: np.ndarray
    attributes: dict
    list_lengths: np.ndarray

    @property
    def xyz(self):
        return np.column_stack([self.attributes[name] for name in XYZ_FIELDS])


def _record_dtype(fields, length):
    layout = []
    for index, (name, kind) in enumerate(fields.items()):
        if isinstance(kind, tuple):
            layout.extend([(f"__count_{index}", kind[0]), (name, kind[1], (length,))])
        else:
            layout.append((name, kind))
    return np.dtype(layout)


class VertexReader:
    """Decode batches while preserving the values and order of native visibility lists."""

    def __init__(self, data, header_bytes, count, fields, n_images):
        if count < 0 or not 1 <= n_images <= 6:
            raise ValueError("Contagem de vértices ou de vistas inválida.")
        self.data = data
        self.header_bytes = header_bytes
        self.count = count
        self.fields = fields
        self.n_images = n_images
        self.count_fields = [
            f"__count_{i}" for i, value in enumerate(fields.values()) if isinstance(value, tuple)
        ]
        lengths = range(n_images + 1) if self.count_fields else range(1)
        self.layouts = tuple(_record_dtype(fields, length) for length in lengths)
        self.prefix = self.layouts[0].fields[self.count_fields[0]][1] if self.count_fields else 0
        self.record_sizes = tuple(layout.itemsize for layout in self.layouts)

    def _uniform_stride(self, raw):
        remaining = len(raw) - self.header_bytes
        for length, size in enumerate(self.record_sizes):
            if size * self.count != remaining:
                continue
            count_offset = self.header_bytes + self.prefix
            if not self.count_fields or np.all(raw[count_offset::size] == length):
                return size
        if not self.count_fields:
            raise ValueError("Comprimento do PLY incompatível com a contagem de vértices.")
        return None

    def blocks(self, keep, block_size):
        if (
            keep.shape != (self.count,)
            or keep.dtype != np.bool_
            or type(block_size) is not int
            or block_size < 1
        ):
            raise ValueError("Máscara ou tamanho do bloco inválido.")
        raw = np.ndarray(len(self.data), dtype=np.uint8, buffer=self.data)
        stride = self._uniform_stride(raw)
        offset = self.header_bytes
        for first in range(0, self.count, block_size):
            number = min(block_size, self.count - first)
            if stride:
                offsets = offset + stride * np.arange(number, dtype=np.int64)
                offset += stride * number
            else:
                # Only the leading list length must be scanned sequentially.
                # The scalar and list payloads are decoded by NumPy below.
                offsets = np.empty(number, dtype=np.int64)
                for row in range(number):
                    if offset + self.prefix >= len(self.data):
                        raise ValueError("Registro PLY truncado.")
                    offsets[row] = offset
                    length = self.data[offset + self.prefix]
                    if length >= len(self.record_sizes):
                        raise ValueError("Comprimento de lista PLY inválido.")
                    offset += self.record_sizes[length]
                if offset > len(self.data):
                    raise ValueError("Comprimento de registro PLY inválido.")
            indices = np.arange(first, first + number, dtype=np.int64)
            # Validate every record, including those excluded by the keep mask.
            block = self.read(indices, offsets)
            selected = keep[first : first + number]
            if selected.all():
                yield block
            elif selected.any():
                yield VertexBlock(
                    indices[selected],
                    offsets[selected],
                    {name: array[selected] for name, array in block.attributes.items()},
                    block.list_lengths[selected],
                )
        if offset != len(self.data):
            raise ValueError("Dados excedentes após os registros PLY.")

    def read(self, indices, offsets):
        """Read an ordered selection by its original indices and byte offsets."""
        raw = np.ndarray(len(self.data), dtype=np.uint8, buffer=self.data)
        if (
            indices.ndim != 1
            or offsets.shape != indices.shape
            or np.any(indices < 0)
            or np.any(indices >= self.count)
            or np.any(offsets < self.header_bytes)
            or np.any(offsets + self.prefix >= len(raw))
        ):
            raise ValueError("Referência de vértice fora do PLY.")
        lengths = (
            raw[offsets + self.prefix] if self.count_fields else np.zeros(len(offsets), dtype=np.uint8)
        )
        if np.any(lengths >= len(self.layouts)):
            raise ValueError("Comprimento de lista PLY inválido.")
        fields = {
            name: (
                np.zeros((len(offsets), self.n_images), dtype=kind[1])
                if isinstance(kind, tuple)
                else np.empty(len(offsets), dtype=kind)
            )
            for name, kind in self.fields.items()
        }
        for length, dtype in enumerate(self.layouts):
            take = np.flatnonzero(lengths == length)
            if not len(take):
                continue
            positions = offsets[take].astype(np.int64, copy=False)
            if positions.max() + dtype.itemsize > len(raw):
                raise ValueError("Registro PLY truncado.")
            packed = raw[positions[:, None] + np.arange(dtype.itemsize)]
            rows = packed.view(dtype).reshape(-1)
            if any(np.any(rows[name] != length) for name in self.count_fields):
                raise ValueError("As listas de índices e pesos de vistas divergem.")
            if "view_indices" in fields:
                _view_masks(rows["view_indices"], self.n_images)
            for name, kind in self.fields.items():
                if isinstance(kind, tuple):
                    fields[name][take, :length] = rows[name]
                else:
                    fields[name][take] = rows[name]
        return VertexBlock(indices, offsets, fields, lengths)


@contextmanager
def open_vertices(path, source):
    """Map the PLY after checking its recorded hash, size and schema."""
    path = Path(path)
    check_source(path, source)
    with path.open("rb") as stream:
        count, fields = _ply_header(stream)
        with mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
            yield VertexReader(data, stream.tell(), count, fields, source["n_images"])


def iter_filtered_blocks(path, source, keep, block_size=100_000):
    """Yield only retained records, in the original order, after byte verification."""
    with open_vertices(path, source) as reader:
        yield from reader.blocks(keep, block_size)


@dataclass(frozen=True)
class MetricGrid:
    cell: float
    origin: tuple
    main: object
    context: object

    def __post_init__(self):
        if (
            not np.isfinite(self.cell)
            or self.cell <= 0
            or len(self.origin) != 2
            or not np.isfinite(self.origin).all()
        ):
            raise ValueError("Origem ou tamanho da grade inválido.")
        for polygon in (self.main, self.context):
            if (
                polygon.geom_type not in {"Polygon", "MultiPolygon"}
                or not polygon.is_valid
                or polygon.area <= 0
            ):
                raise ValueError("Limite de estudo inválido.")
        if not self.context.covers(self.main):
            raise ValueError("A região principal precisa estar contida no contexto.")
        if self.size > 1_000_000:
            raise ValueError("A grade diagnóstica ultrapassa um milhão de células.")

    @property
    def limits(self):
        bounds = (np.asarray(self.context.bounds).reshape(2, 2) - self.origin) / self.cell
        lo, hi = np.floor(bounds).astype(np.int64)
        return tuple(lo), tuple(hi)

    @property
    def shape(self):
        (i0, j0), (i1, j1) = self.limits
        return int(j1 - j0 + 1), int(i1 - i0 + 1)

    @property
    def size(self):
        height, width = self.shape
        return height * width

    @property
    def extent(self):
        (i0, j0), (i1, j1) = self.limits
        return (
            self.origin[0] + self.cell * i0,
            self.origin[0] + self.cell * (i1 + 1),
            self.origin[1] + self.cell * j0,
            self.origin[1] + self.cell * (j1 + 1),
        )

    def cells(self, keys=None):
        """Return integer indices and metric cell centres for linear keys."""
        if keys is None:
            keys = np.arange(self.size)
        (i0, j0), _ = self.limits
        j, i = np.divmod(keys, self.shape[1])
        i, j = i + i0, j + j0
        return i, j, self.origin[0] + (i + 0.5) * self.cell, self.origin[1] + (j + 0.5) * self.cell

    def areas(self, polygon):
        _, _, x, y = self.cells()
        half = self.cell / 2
        boxes = shapely.box(x - half, y - half, x + half, y + half)
        shapely.prepare(polygon)
        inside = shapely.covers(polygon, boxes)
        boundary = ~inside & shapely.intersects(polygon, boxes)
        area = inside.astype(float) * self.cell**2
        area[boundary] = shapely.area(shapely.intersection(polygon, boxes[boundary]))
        return area

    def point_cells(self, xy, areas, polygon=None):
        """Assign XY in the context, including its boundary, to positive-area cells."""
        polygon = self.context if polygon is None else polygon
        shapely.prepare(polygon)
        selected = np.flatnonzero(shapely.intersects_xy(polygon, xy[:, 0], xy[:, 1]))
        if not len(selected):
            return selected, np.empty(0, dtype=np.int32)
        coords = (xy[selected].astype(np.float64) - self.origin) / self.cell
        (i0, j0), _ = self.limits
        height, width = self.shape
        ij = np.floor(coords).astype(np.int64)
        i, j = (ij - (i0, j0)).T
        keys = j * width + i
        valid = (i >= 0) & (i < width) & (j >= 0) & (j < height)
        known = valid & (areas[np.clip(keys, 0, self.size - 1)] > 0)
        # Match the 08H rule at outer boundaries on grid lines.
        for di, dj in ((0, -1), (-1, 0), (-1, -1)):
            unresolved = np.flatnonzero(~known)
            ui, uj = i[unresolved] + di, j[unresolved] + dj
            nearby = (ui >= 0) & (ui < width) & (uj >= 0) & (uj < height)
            if di:
                nearby &= coords[unresolved, 0] == ij[unresolved, 0]
            if dj:
                nearby &= coords[unresolved, 1] == ij[unresolved, 1]
            candidate = uj * width + ui
            nearby &= areas[np.clip(candidate, 0, self.size - 1)] > 0
            keys[unresolved[nearby]] = candidate[nearby]
            known[unresolved[nearby]] = True
        if not known.all():
            raise ValueError("Ponto no limite sem célula de área positiva.")
        return selected, keys.astype(np.int32)


def _group_quantiles(sorted_values, counts, fractions):
    present = counts > 0
    starts = np.cumsum(counts, dtype=np.int64) - counts
    position = (counts[present, None] - 1) * np.asarray(fractions)
    lower = np.floor(position).astype(np.int64)
    upper = np.ceil(position).astype(np.int64)
    lo = sorted_values[starts[present, None] + lower].astype(float)
    hi = sorted_values[starts[present, None] + upper].astype(float)
    output = np.full((len(counts), len(fractions)), np.nan)
    output[present] = lo + (hi - lo) * (position - lower)
    return output


def _row_quantile(values, fraction):
    counts = np.sum(np.isfinite(values), axis=1)
    sorted_values = np.sort(values, axis=1)
    present = np.flatnonzero(counts)
    position = (counts[present] - 1) * fraction
    lo, hi = np.floor(position).astype(int), np.ceil(position).astype(int)
    result = np.full(len(values), np.nan)
    low, high = sorted_values[present, lo], sorted_values[present, hi]
    result[present] = low + (high - low) * (position - lo)
    return result


def _offset_stack(values, shape, offsets, radius):
    height, width = shape
    padded = np.pad(values.reshape(shape), radius, constant_values=np.nan)
    return np.column_stack(
        [
            padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width].ravel()
            for dx, dy in offsets
        ]
    )


def spatial_continuity(median, p05, p10, grid):
    """Summarize support and residual relief around robust pairwise slopes."""
    indicators = {}
    for radius in (1, 2):
        window = 2 * radius + 1
        offsets = [
            (dx, dy)
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if (dx, dy) != (0, 0)
        ]
        neighbours = _offset_stack(median, grid.shape, offsets, radius)
        support = np.sum(np.isfinite(neighbours), axis=1)
        prefix = f"local{window}_"
        indicators[prefix + "neighbors"] = support
        indicators[prefix + "delta_median"] = median - _row_quantile(neighbours, 0.5)
        for name, values in (("p05", p05), ("p10", p10)):
            indicators[prefix + f"delta_{name}"] = values - _row_quantile(
                _offset_stack(values, grid.shape, offsets, radius), 0.5
            )
        indicators[prefix + "relief_raw"] = _row_quantile(neighbours, 0.9) - _row_quantile(neighbours, 0.1)
        slopes = []
        for axis in (0, 1):
            pairs = []
            for stride in range(1, radius + 1):
                for cross in range(-radius, radius + 1):
                    positive, negative = (stride, cross), (-stride, cross)
                    if axis == 1:
                        positive, negative = positive[::-1], negative[::-1]
                    pairs.append(
                        (neighbours[:, offsets.index(positive)] - neighbours[:, offsets.index(negative)])
                        / (2 * stride * grid.cell)
                    )
            pairs = np.column_stack(pairs)
            n_pairs = np.sum(np.isfinite(pairs), axis=1)
            slope = _row_quantile(pairs, 0.5)
            slope[n_pairs < 2] = np.nan
            axis_name = "xy"[axis]
            indicators[prefix + f"slope_{axis_name}_pairs"] = n_pairs
            indicators[prefix + f"slope_{axis_name}"] = slope
            slopes.append(slope)
        detrended = np.isfinite(slopes[0] + slopes[1])
        dx, dy = np.asarray(offsets).T * grid.cell
        neighbours -= np.where(detrended, slopes[0], 0)[:, None] * dx
        neighbours -= np.where(detrended, slopes[1], 0)[:, None] * dy
        residual = median - _row_quantile(neighbours, 0.5)
        spread = _row_quantile(neighbours, 0.9) - _row_quantile(neighbours, 0.1)
        indicators[prefix + "detrended"] = detrended
        indicators[prefix + "relief_residual"] = np.maximum(np.abs(residual), spread)
        indicators[prefix + "slope_degrees"] = np.degrees(np.arctan(np.hypot(*slopes)))
    return indicators


def _vertical_distribution(keys, sorted_z, counts, bin_metres):
    bins = np.floor(sorted_z.astype(float) / bin_metres).astype(np.int64)
    start = (
        np.flatnonzero(np.r_[True, (keys[1:] != keys[:-1]) | (bins[1:] != bins[:-1])]) if len(keys) else []
    )
    cell, levels = keys[start], bins[start]
    frequencies = (
        np.diff(np.r_[start, len(bins)].astype(np.int64)) if len(bins) else np.empty(0, dtype=np.int64)
    )
    stored = dict(
        bins=levels,
        frequencies=frequencies,
        starts=np.r_[0, np.cumsum(np.bincount(cell, minlength=len(counts)))],
    )
    dominant = np.full(len(counts), np.nan)
    lower, upper = dominant.copy(), dominant.copy()
    n_below, n_modes, n_bands = (np.zeros(len(counts), dtype=np.int32) for _ in range(3))
    if len(cell):
        adjacent = (cell[1:] == cell[:-1]) & (np.diff(levels) == 1)
        starts = np.flatnonzero(np.r_[True, ~adjacent])
        ends = np.r_[starts[1:], len(cell)] - 1
        owners = cell[starts]
        mass = np.add.reduceat(frequencies, starts)
        biggest = np.zeros(len(counts), dtype=np.int64)
        np.maximum.at(biggest, owners, mass)
        winners = mass == biggest[owners]
        unique = np.bincount(owners[winners], minlength=len(counts)) == 1
        chosen = winners & unique[owners]
        best_cells = owners[chosen]
        dominant[best_cells] = mass[chosen] / counts[best_cells]
        lower[best_cells], upper[best_cells] = (
            levels[starts[chosen]] * bin_metres,
            (levels[ends[chosen]] + 1) * bin_metres,
        )
        np.add.at(n_below, owners, np.where(levels[ends] * bin_metres < lower[owners], mass, 0))
        np.add.at(n_bands, owners, 1)
        left = np.r_[0, np.where(adjacent, frequencies[:-1], 0)]
        right = np.r_[np.where(adjacent, frequencies[1:], 0), 0]
        peaks = (frequencies >= left) & (frequencies > right) & (frequencies >= 0.10 * counts[cell])
        np.add.at(n_modes, cell[peaks], 1)
    return stored, dict(
        vertical_bands=n_bands,
        vertical_peaks=n_modes,
        lower_separated_points=n_below,
        dominant_fraction=dominant,
        band_z_min=lower,
        band_z_max=upper,
    )


def characterize_blocks(
    blocks, grid, expected_kept, *, bin_metres=0.25, minimum_points=5, reference_dtype=np.uint32
):
    """Aggregate one cloud using all retained heights and exact contextual cell quantiles."""
    if (
        not np.isfinite(bin_metres)
        or bin_metres <= 0
        or type(minimum_points) is not int
        or minimum_points < 1
    ):
        raise ValueError("Parâmetros da caracterização inválidos.")
    cell = np.empty(expected_kept, dtype=np.int32)
    height = np.empty(expected_kept, dtype=np.float64)
    contextual_z = np.empty_like(height)
    references = np.empty((expected_kept, 2), dtype=reference_dtype)
    context_area, main_area = grid.areas(grid.context), grid.areas(grid.main)
    main_count = np.zeros(grid.size, dtype=np.int64)
    colors, normals = np.zeros((3, grid.size)), np.zeros((3, grid.size))
    normal_count = np.zeros(grid.size, dtype=np.int64)
    support = np.zeros((grid.size, 7), dtype=np.int64)
    covered, total = 0, 0
    for block in blocks:
        xyz = block.xyz
        if not np.isfinite(xyz).all() or total + len(xyz) > expected_kept:
            raise ValueError("Coordenada inválida ou contagem divergente da máscara 08H.")
        height[total : total + len(xyz)] = xyz[:, 2]
        total += len(xyz)
        rows, keys = grid.point_cells(xyz[:, :2], context_area)
        _, main_keys = grid.point_cells(xyz[rows, :2], main_area, grid.main)
        main_count += np.bincount(main_keys, minlength=grid.size)
        segment = slice(covered, covered + len(rows))
        references[segment, 0], references[segment, 1] = block.indices[rows], block.offsets[rows]
        cell[segment] = keys
        contextual_z[segment] = xyz[rows, 2]
        covered += len(rows)
        for k, channel in enumerate(RGB_FIELDS):
            if channel in block.attributes:
                colors[k] += np.bincount(keys, weights=block.attributes[channel][rows], minlength=grid.size)
        if set(NORMAL_FIELDS) <= block.attributes.keys():
            vectors = np.column_stack([block.attributes[key][rows] for key in NORMAL_FIELDS]).astype(float)
            lengths = np.linalg.norm(vectors, axis=1)
            valid = np.isfinite(lengths) & (lengths > 0)
            normal_count += np.bincount(keys[valid], minlength=grid.size)
            for k in range(3):
                normals[k] += np.bincount(
                    keys[valid], weights=vectors[valid, k] / lengths[valid], minlength=grid.size
                )
        if "view_indices" in block.attributes:
            support += np.bincount(keys * 7 + block.list_lengths[rows], minlength=grid.size * 7).reshape(
                grid.size, 7
            )
    if total != expected_kept or total == 0:
        raise ValueError("A leitura não reproduziu o total de registros mantidos na 08H.")
    integral = height_summary(height)
    integral_bins, integral_counts = np.unique(
        np.floor(height / bin_metres).astype(np.int64), return_counts=True
    )
    del height
    cell = cell[:covered]
    contextual_z = contextual_z[:covered]
    counts = np.bincount(cell, minlength=grid.size)
    order = np.lexsort((contextual_z, cell))
    z, keys = contextual_z[order], cell[order]
    references = references[:covered][order]
    fractions = np.array((0, *PERCENTILES, 100)) / 100
    quantiles = _group_quantiles(z, counts, fractions)
    median = quantiles[:, 5]
    present = counts > 0
    mean = np.full(grid.size, np.nan)
    mean[present] = np.bincount(keys, weights=z, minlength=grid.size)[present] / counts[present]
    variance = np.bincount(keys, weights=np.square(z - mean[keys]), minlength=grid.size)
    deviation = np.abs(z - median[keys])
    deviation = deviation[np.lexsort((deviation, keys))]
    mad = _group_quantiles(deviation, counts, [0.5])[:, 0]
    del deviation, order, contextual_z, cell
    hist, vertical = _vertical_distribution(keys, z, counts, bin_metres)
    hist.update(integral_bins=integral_bins, integral_counts=integral_counts)
    with np.errstate(invalid="ignore", divide="ignore"):
        density = counts / context_area
        density_main = main_count / main_area
        sd = np.sqrt(variance / counts)
        rgb = (colors / counts).T
        vector = (normals / normal_count).T
        concentration = np.linalg.norm(vector, axis=1)
        orientation = vector / concentration[:, None]
    if not set(RGB_FIELDS) <= block.attributes.keys():
        rgb[:] = np.nan
    metrics = dict(
        count=counts,
        main_count=main_count,
        context_area=context_area,
        main_area=main_area,
        density=density,
        density_main=density_main,
        z_mean=mean,
        z_sd=sd,
        z_mad=mad,
        z_min=quantiles[:, 0],
        z_max=quantiles[:, -1],
        z_iqr=quantiles[:, 6] - quantiles[:, 4],
        z_range=quantiles[:, -1] - quantiles[:, 0],
        z_p95_p05=quantiles[:, 8] - quantiles[:, 2],
        z_p90_p10=quantiles[:, 7] - quantiles[:, 3],
        rgb=rgb,
        normal_direction=orientation,
        normal_concentration=concentration,
        normal_count=normal_count,
        view_support=support,
        low_support=present & (counts < minimum_points),
    )
    metrics.update({f"z_p{p:02}": quantiles[:, k] for k, p in enumerate(PERCENTILES, 1)})
    metrics.update(vertical)
    metrics.update(spatial_continuity(median, metrics["z_p05"], metrics["z_p10"], grid))
    return (
        metrics,
        hist,
        references,
        dict(
            kept=total,
            context=covered,
            main=int(main_count.sum()),
            outside_context=total - covered,
            integral_heights=integral,
        ),
    )
