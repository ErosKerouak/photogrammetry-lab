"""Prepare ideal crops from the published plan and the fixed camera geometry."""

from __future__ import annotations

import errno
import json
import shutil
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import shapely
from PIL import Image
from scipy.ndimage import map_coordinates
from shapely.geometry import Polygon

from .camera_colmap import (
    MIN_DEPTH_M,
    ColmapPose,
    KnownImage,
    PinholeIntrinsics,
    colmap_to_ideal_pixels,
    export_known_camera_model,
    ideal_pixels_to_colmap,
    ideal_to_observed_pixels,
    in_sensor,
    observed_to_ideal_pixels,
    pinhole_from_calibration,
    pose_from_orientation,
    project_pinhole,
    quaternion_wxyz,
)
from .fotogrametria import CAM, CHECK_POINTS, Camera, ground_to_pixels, orientation
from .paths import find_repository_root, module_path
from .proveniencia_armazenamento import checkpoint_source_hash, source_matches
from .publicacao import report_outputs
from .reconstrucao_telhados import XYZ, file_hash, identity, load_experiment_plan
from .sfm_environment import GIB, CondaSettings, _memory_gib, run_pycolmap, software_versions
from .validacao_camera_colmap import max_vector_error

STAGE = Path("data/processed/08_sfm")
PREPARATION = STAGE / "preparation"
MANIFEST = "08c_preparation_manifest.json"
PILOT = "I_357"
TOLERANCE_PX = 1e-6
MASK_ERRORS = ("nonfinite", "brown_unconverged", "outside_sensor", "unsupported")
REGIONS = ("main", "context")
MODEL_FILES = ("cameras.txt", "images.txt", "points3D.txt")
MASK_STATS = (
    *MASK_ERRORS, "brown_warning_blocks", "max_finite_brown_cycle_px",
    "valid_pixels", "invalid_pixels", "total_pixels", "valid_fraction",
    *(f"{region}_{metric}" for region in REGIONS for metric in ("pixels", "invalid_pixels")),
)


@dataclass(frozen=True)
class PreparationSettings:
    """Geometry and block size, with all spatial distances in local metres."""

    z_min_m: float = 0.0
    z_max_m: float = 20.0
    context_buffer_m: float = 10.0
    pixel_margin: int = 64
    block_rows: int = 256

    def __post_init__(self):
        values = (self.z_min_m, self.z_max_m, self.context_buffer_m)
        if not np.isfinite(values).all() or self.z_min_m >= self.z_max_m or self.context_buffer_m < 0:
            raise ValueError("Use cotas crescentes e um buffer horizontal não negativo.")
        for key in ("z_min_m", "z_max_m", "context_buffer_m"):
            object.__setattr__(self, key, float(getattr(self, key)))
        for value, minimum in ((self.pixel_margin, 0), (self.block_rows, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError("A margem em pixels e o tamanho do bloco devem ser inteiros válidos.")


@dataclass(frozen=True)
class Crop:
    """Half-open raster indices, compatible with slicing NumPy arrays."""

    u0: int
    v0: int
    u1: int
    v1: int

    @property
    def width(self):
        return self.u1 - self.u0

    @property
    def height(self):
        return self.v1 - self.v0

    @property
    def offset(self):
        return np.array([self.u0, self.v0])


def plan_crop(uv_colmap, width, height, margin):
    """Enclose continuous COLMAP coordinates and clip to the original sensor."""
    uv = np.asarray(uv_colmap, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not uv.size or not np.isfinite(uv).all():
        raise ValueError("O recorte requer coordenadas projetadas finitas.")
    u0, v0 = (int(v) - margin for v in np.floor(uv.min(axis=0)))
    u1, v1 = (int(v) + 1 + margin for v in np.floor(uv.max(axis=0)))
    requested = Crop(u0, v0, u1, v1)
    final = Crop(max(0, requested.u0), max(0, requested.v0),
                 min(width, requested.u1), min(height, requested.v1))
    if min(final.width, final.height) <= 0:
        raise ValueError("O recorte não intersecta o sensor ideal.")
    return requested, final


@dataclass(frozen=True)
class ProjectedVolume:
    xyz: np.ndarray
    uv: np.ndarray
    silhouette: shapely.Geometry
    min_depth_m: float


def project_volume(region, z_limits, exterior, image, pose, camera=CAM):
    """Project the two caps and vertical faces to obtain the volume silhouette."""
    xyz_parts, uv_parts, pieces, depths = [], [], [], []
    for polygon in shapely.get_parts(region):
        rings = [np.asarray(ring.coords)[:, :2] for ring in (polygon.exterior, *polygon.interiors)]
        size = [len(ring) for ring in rings]
        xy = np.concatenate(rings)
        xyz = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in z_limits])
        depth = pose.world_to_camera(xyz)[:, 2].min()
        if depth <= MIN_DEPTH_M:
            raise ValueError(f"{image}: volume de interesse no horizonte ou atrás da câmera.")
        ideal, _ = ground_to_pixels(exterior, image, xyz, mode="direct", lens=False, camera=camera)
        uv = ideal_pixels_to_colmap(ideal)
        caps = [np.split(cap, np.cumsum(size)[:-1]) for cap in np.split(uv, 2)]
        pieces.extend(Polygon(cap[0], cap[1:]) for cap in caps)
        for low, high in zip(*caps, strict=True):
            # These projected quads are convex; a grazing view can collapse one to a line.
            quads = np.stack((low[:-1], low[1:], high[1:], high[:-1]), axis=1)
            pieces.extend(shapely.convex_hull(shapely.multipoints(quads)))
        xyz_parts.append(xyz)
        uv_parts.append(uv)
        depths.append(depth)
    silhouette = shapely.union_all(pieces)
    shapely.prepare(silhouette)
    return ProjectedVolume(np.vstack(xyz_parts), np.vstack(uv_parts), silhouette, float(min(depths)))


@dataclass(frozen=True)
class PhotoPlan:
    image: str
    source: Path
    image_id: int
    filename: str
    pose: ColmapPose
    requested: Crop
    crop: Crop
    intrinsics: PinholeIntrinsics
    main: ProjectedVolume
    context: ProjectedVolume
    mode: str
    source_sha256: str
    cache_key: str

    @property
    def known_image(self):
        return KnownImage(self.image_id, self.filename, self.image_id, self.pose)


@dataclass(frozen=True)
class PreparationPlan:
    root: Path
    settings: PreparationSettings
    camera: Camera
    exterior: pd.DataFrame
    region: shapely.Geometry
    context: shapely.Geometry
    robust_area_m2: float
    photos: dict[str, PhotoPlan]
    configurations: tuple[dict, ...]
    vertices: pd.DataFrame
    observations: pd.DataFrame
    references: pd.DataFrame
    check_measurements: pd.DataFrame
    input_hashes: dict
    upstream: dict
    method: dict
    versions: dict
    planning_seconds: float


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _hash_matches(path, digest):
    return path.is_file() and file_hash(path) == digest


def _open_image(path):
    # The known originals exceed Pillow's advisory threshold. The dimensions
    # are checked against the calibration before decoding the source raster.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)
        return Image.open(path)


def _photo_cache_key(digest, camera, settings, crop, intrinsics, region, context, pose, method, versions, inputs):
    return identity(dict(
        source_sha256=digest, calibration=asdict(camera), settings=asdict(settings), crop=asdict(crop),
        main=region.wkb_hex, context=context.wkb_hex, intrinsics=asdict(intrinsics),
        rotation=pose.rotation.tolist(), translation=pose.translation.tolist(), method=method, versions=versions,
        code={module: checkpoint_source_hash(module_path(module), inputs[module_path(module)])
              for module in ("preparacao_imagens", "fotogrametria", "camera_colmap")},
    ))


def _checked_08b(root, experiment, inputs):
    relative = STAGE / "camera/08b_camera_manifest.json"
    manifest = _read_json(root / relative)
    expected = dict(
        planning_version=experiment["manifest"]["plan_version"], projection_mode="direct",
        rotation_order="R(kappa) @ R(phi) @ R(omega)", world_coordinates_unit="metre",
        camera_model="PINHOLE", eop_fixed=True, iop_fixed=True, original_calibration=asdict(CAM),
        ideal_intrinsics=asdict(pinhole_from_calibration()),
    )
    if (
        any(manifest.get(k) != v for k, v in expected.items())
        or manifest.get("states", {}).get("numerical_validation") != "passed"
    ):
        raise ValueError("A geometria publicada na 08B diverge do plano ou da calibração atuais.")
    for path in ("data/raw/Pa_exte_trabalho.txt", module_path("camera_colmap"), module_path("fotogrametria")):
        if manifest["inputs"].get(path) != inputs[path]:
            raise ValueError(f"Entrada geométrica divergente da 08B: {path}")
    model = Path(manifest["known_model_path"])
    if not (root / model).resolve().is_relative_to(root / STAGE / "camera"):
        raise ValueError("Caminho inválido para o modelo integral da 08B.")
    for name in MODEL_FILES:
        path = (model / name).as_posix()
        digest = manifest["products"].get(path)
        if not _hash_matches(root / path, digest):
            raise ValueError(f"Modelo integral da 08B ausente ou alterado: {path}")
        inputs[path] = digest
    rows = {row["image"]: row for row in manifest["poses"]}
    if (
        len(rows) != len(manifest["poses"]) or set(rows) != set(experiment["images"])
        or len({r["image_id"] for r in rows.values()}) != len(rows)
        or len({r["ideal_filename"] for r in rows.values()}) != len(rows)
    ):
        raise ValueError("Identidades das oito fotografias incompatíveis com a publicação 08B.")
    return manifest, rows


def plan_preparation(root=None, settings=None):
    """Read verified 07C/08B inputs and plan all eight crops without raster decoding."""
    start = perf_counter()
    root = find_repository_root(root)
    settings = settings or PreparationSettings()
    experiment = load_experiment_plan(root)
    configuration_rows = tuple(experiment["selected"].loc[experiment["selected"].shared_with_sfm].itertuples())
    if tuple(row.experiment_id for row in configuration_rows) != tuple(f"C{i:02}" for i in range(1, 9)):
        raise ValueError("Esperadas as configurações C01 a C08 publicadas pela 07C.")
    configurations = tuple(
        dict(experiment_id=row.experiment_id, configuration_id=row.configuration_id,
             images=experiment["compositions"][row.configuration_id],
             source_selection_status=row.selection_status)
        for row in configuration_rows
    )

    cover = "data/processed/05_recobrimentos"
    regions = ("zona_triagem_com_margem.wkt", "zona_triagem_cotas.wkt")
    reference_path = "data/results/07_intersecao_fotogrametrica/07d_reference_solutions.csv"
    reference_manifest = "data/processed/07_intersecao_fotogrametrica/07d_reconstruction_config.json"
    check_path = "data/processed/02_orientacao_exterior/medidas_pontos_verificacao.csv"
    paths = (
        *(f"{cover}/{name}" for name in regions), f"{cover}/configuracao.json",
        (STAGE / "camera/08b_camera_manifest.json").as_posix(), reference_path,
        reference_manifest, check_path, "code/08c-preparacao_imagens.ipynb",
        *(module_path(name) for name in (
            "preparacao_imagens", "visualizacao_preparacao", "camera_colmap", "fotogrametria",
            "sfm_environment", "pycolmap_probe", "plotting", "latex_utils", "build_variables_tex",
        )),
    )
    inputs = {
        **{record["path"]: record["sha256"] for record in experiment["manifest"]["inputs"].values()},
        **experiment["planning_hashes"],
        **{path: file_hash(root / path) for path in paths},
    }
    previous, rows = _checked_08b(root, experiment, inputs)
    region, robust = (shapely.from_wkt((root / cover / name).read_text()) for name in regions)
    for geometry in (region, robust):
        if geometry.geom_type not in ("Polygon", "MultiPolygon") or not geometry.is_valid or geometry.is_empty:
            raise ValueError("A etapa 05 deve fornecer uma região poligonal de triagem válida.")
    context = region.buffer(settings.context_buffer_m) if settings.context_buffer_m else region
    report05 = _read_json(root / cover / "configuracao.json")
    if not np.allclose((region.area, robust.area),
                       (report05["triage_area_m2"], report05["candidate_intersection_area_m2"]),
                       rtol=0, atol=1e-6):
        raise ValueError("As áreas da triagem divergem da publicação da etapa 05.")
    report07d = _read_json(root / reference_manifest)
    if (
        report07d.get("plan_version") != experiment["manifest"]["plan_version"]
        or report07d.get("products_current") is not True
        or report07d.get("products", {}).get(reference_path, {}).get("sha256") != inputs[reference_path]
    ):
        raise ValueError("As coordenadas de referência da 07D devem corresponder ao plano atual para diagnóstico.")
    references = pd.read_csv(root / reference_path)
    references = references.loc[references.reference_valid, ["building_id", "vertex_id", *XYZ]].copy()
    check_measurements = pd.read_csv(root / check_path)
    versions = software_versions("numpy", "scipy", "pandas", "Pillow", "shapely", "matplotlib")
    versions["jpeg_decoder"] = Image.core.jpeglib_version
    method = dict(
        interpolation="scipy.ndimage.map_coordinates(order=1, mode='constant', prefilter=False)",
        coordinate_dtype="float64", radiometry="uint8, arredondado ao inteiro mais próximo",
        inverse_cycle_tolerance_px=TOLERANCE_PX, resolution_scale=1, simultaneous_images=1,
        color_processing=False, apply_exif_orientation=False, png_compress_level=3,
        mask_values=dict(valid=255, invalid=0), projection_mode="direct",
        world_coordinates="cartesian local, metres", first_pixel_center_colmap=[0.5, 0.5],
    )
    full = pinhole_from_calibration()
    photos = {}
    for image in experiment["images"]:
        row = rows[image]
        source_name = row["source_filename"]
        if Path(source_name).name != source_name or Path(row["ideal_filename"]).name != row["ideal_filename"]:
            raise ValueError(f"Nome de fotografia inválido na 08B: {image}")
        source = root / "data/raw" / source_name
        center, rotation = orientation(experiment["exterior"], image)
        pose = pose_from_orientation(center, rotation)
        rotation08b = [[row[f"r{i}{j}"] for j in range(1, 4)] for i in range(1, 4)]
        if (
            max_vector_error(pose.center, [row[f"{axis}0_m"] for axis in "XYZ"]) > 1e-9
            or np.max(np.abs(pose.rotation - rotation08b)) > 1e-12
            or max_vector_error(pose.translation, [row[f"t{axis}_m"] for axis in "xyz"]) > 1e-9
        ):
            raise ValueError(f"{image}: POE incompatível com a etapa 08B.")
        z = (settings.z_min_m, settings.z_max_m)
        main = project_volume(region, z, experiment["exterior"], image, pose)
        expanded = project_volume(context, z, experiment["exterior"], image, pose)
        requested, crop = plan_crop(expanded.uv, full.width, full.height, settings.pixel_margin)
        intrinsics = full.cropped(crop.u0, crop.v0, crop.width, crop.height)
        with _open_image(source) as original:
            if original.size != (full.width, full.height) or original.mode not in ("L", "RGB", "RGBA"):
                raise ValueError(f"{source.name}: dimensões ou canais inesperados: {original.size}, {original.mode}")
            mode = original.mode
        digest = file_hash(source)
        inputs[source.relative_to(root).as_posix()] = digest
        key = _photo_cache_key(digest, CAM, settings, crop, intrinsics, region, context, pose, method, versions, inputs)
        photos[image] = PhotoPlan(image, source, int(row["image_id"]), row["ideal_filename"],
                                 pose, requested, crop, intrinsics, main, expanded, mode, digest, key)
    upstream = dict(plan_07c=experiment["manifest"]["plan_version"], geometry_08b=previous["run_id"],
                    full_model_08b=previous["known_model_id"], reference_07d=report07d["execution_id"])
    return PreparationPlan(
        root, settings, CAM, experiment["exterior"], region, context, robust.area, photos, configurations,
        experiment["vertices"], experiment["observations"], references, check_measurements,
        inputs, upstream, method, versions, perf_counter() - start,
    )


def crop_inventory(plan):
    """Report planned dimensions, projection depth and what sensor clipping removes."""
    full = pinhole_from_calibration(plan.camera)
    rows = []
    for photo in plan.photos.values():
        c = photo.crop
        main_inside = bool(in_sensor(photo.main.uv, full).all())
        context_inside = bool(in_sensor(photo.context.uv, full).all())
        clip = "none"
        if photo.requested != c:
            clip = "pixel_margin_only" if context_inside else "context_volume" if main_inside else "main_volume"
        bounds = {
            f"{name}_{field}": value
            for name in REGIONS
            for field, value in zip(("min_u", "min_v", "max_u", "max_v"), getattr(photo, name).silhouette.bounds)
        }
        rows.append(dict(
            image=photo.image, **{f"requested_{k}": v for k, v in asdict(photo.requested).items()},
            **asdict(c), width=c.width, height=c.height, original_width=full.width, original_height=full.height,
            original_pixels=full.width * full.height, crop_pixels=c.width * c.height,
            reduction_percent=100 * (1 - c.width * c.height / (full.width * full.height)),
            min_main_depth_m=photo.main.min_depth_m, min_context_depth_m=photo.context.min_depth_m,
            main_in_sensor=main_inside, context_in_sensor=context_inside, sensor_clipping=clip, **bounds,
        ))
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class MappedPixels:
    observed: np.ndarray
    nonfinite: np.ndarray
    brown_unconverged: np.ndarray
    outside_sensor: np.ndarray
    unsupported: np.ndarray
    max_finite_cycle_px: float | None
    brown_warning: bool

    @property
    def valid(self):
        return ~(self.nonfinite | self.brown_unconverged | self.outside_sensor | self.unsupported)


def map_ideal_pixels(ideal, camera, tolerance_px=TOLERANCE_PX):
    """Check the inverse by applying the original forward correction per pixel."""
    ideal = np.asarray(ideal, dtype=np.float64)
    if not ideal.shape or ideal.shape[-1] != 2:
        raise ValueError("Esperadas coordenadas ideais com dois componentes.")
    finite_input = np.isfinite(ideal).all(axis=-1)
    safe = np.where(finite_input[..., None], ideal, 0.0)
    with warnings.catch_warnings(record=True) as caught, np.errstate(over="ignore", invalid="ignore"):
        warnings.simplefilter("always", RuntimeWarning)
        observed = ideal_to_observed_pixels(safe, camera)
        finite_output = np.isfinite(observed).all(axis=-1)
        corrected = observed_to_ideal_pixels(np.where(finite_output[..., None], observed, 0.0), camera)
        cycle = np.linalg.norm(corrected - safe, axis=-1)
    nonfinite = ~(finite_input & finite_output & np.isfinite(cycle))
    brown = ~nonfinite & (cycle > tolerance_px)
    eligible = ~(nonfinite | brown)
    size = np.array([camera.width, camera.height])
    # Undo only roundoff at the outer sample centres after the mm/px round trip.
    atol = 4 * np.finfo(np.float64).eps * max(size)
    observed = np.where(np.abs(observed) <= atol, 0.0, observed)
    observed = np.where(np.abs(observed - (size - 1)) <= atol, size - 1, observed)
    on_sensor = ((observed >= -0.5) & (observed < size - 0.5)).all(axis=-1)
    supported = ((observed >= 0) & (observed <= size - 1)).all(axis=-1)
    return MappedPixels(
        observed, nonfinite, brown, eligible & ~on_sensor, eligible & on_sensor & ~supported,
        float(cycle[~nonfinite].max()) if (~nonfinite).any() else None,
        any("Distorção direta: não convergiu" in str(w.message) for w in caught),
    )


def bilinear_samples(source, mapped):
    """Sample valid centres using float64 weights, rounding only the PNG intensities."""
    valid = mapped.valid
    values = np.zeros(valid.shape + source.shape[2:], dtype=np.uint8)
    coordinates = mapped.observed[valid][:, ::-1].T
    for channel in range(source.shape[2] if source.ndim == 3 else 1):
        band = source if source.ndim == 2 else source[..., channel]
        output = values if source.ndim == 2 else values[..., channel]
        sampled = map_coordinates(band, coordinates, order=1, mode="constant",
                                  prefilter=False, output=np.float64)
        output[valid] = np.rint(sampled).astype(np.uint8)
    return values


def remap_crop(source, crop, camera, block_rows, silhouettes=None):
    """Generate one ideal raster and its 0/255 mask using bounded row blocks."""
    if source.shape[:2] != (camera.height, camera.width) or source.dtype != np.uint8:
        raise ValueError("O array de origem deve corresponder ao sensor e conter intensidades uint8.")
    if source.ndim not in (2, 3):
        raise ValueError("Esperado um array com um ou mais canais de imagem.")
    if block_rows < 1 or not 0 <= crop.u0 < crop.u1 <= camera.width or not 0 <= crop.v0 < crop.v1 <= camera.height:
        raise ValueError("O recorte deve estar contido no sensor e o bloco deve ter pelo menos uma linha.")
    shape = (crop.height, crop.width)
    result = np.empty(shape + source.shape[2:], dtype=np.uint8)
    mask = np.empty(shape, dtype=np.uint8)
    stats = dict.fromkeys((*MASK_ERRORS, "brown_warning_blocks", "valid_pixels"), 0)
    stats["max_finite_brown_cycle_px"] = None
    silhouettes = silhouettes or {}
    for name in silhouettes:
        stats.update({f"{name}_pixels": 0, f"{name}_invalid_pixels": 0})
    columns = np.arange(crop.u0, crop.u1, dtype=np.float64)
    for start in range(0, crop.height, block_rows):
        stop = min(start + block_rows, crop.height)
        rows = np.arange(crop.v0 + start, crop.v0 + stop, dtype=np.float64)
        ideal = np.stack(np.meshgrid(columns, rows), axis=-1)
        mapped = map_ideal_pixels(ideal, camera)
        valid = mapped.valid
        result[start:stop] = bilinear_samples(source, mapped)
        mask[start:stop] = valid * 255
        for key in MASK_ERRORS:
            stats[key] += int(getattr(mapped, key).sum())
        stats["valid_pixels"] += int(valid.sum())
        stats["brown_warning_blocks"] += int(mapped.brown_warning)
        if mapped.max_finite_cycle_px is not None:
            stats["max_finite_brown_cycle_px"] = max(
                stats["max_finite_brown_cycle_px"] or 0.0, mapped.max_finite_cycle_px,
            )
        for name, silhouette in silhouettes.items():
            inside = shapely.intersects_xy(silhouette, columns[None, :] + 0.5, rows[:, None] + 0.5)
            stats[f"{name}_pixels"] += int(inside.sum())
            stats[f"{name}_invalid_pixels"] += int((inside & ~valid).sum())
    total = crop.width * crop.height
    stats.update(total_pixels=total, invalid_pixels=total - stats["valid_pixels"],
                 valid_fraction=stats["valid_pixels"] / total)
    return result, mask, stats


def _raster_paths(photo):
    return f"images/{photo.filename}", f"masks/{photo.filename}"


def _file_record(path):
    return dict(bytes=path.stat().st_size, sha256=file_hash(path))


def _check_png(path, size, mode):
    with Image.open(path) as raster:
        if (raster.format, raster.size, raster.mode) != ("PNG", size, mode):
            raise ValueError(f"PNG incompatível com o recorte: {path}")
        raster.verify()


def _verify_rasters(directory, photo):
    image, mask = _raster_paths(photo)
    size = photo.crop.width, photo.crop.height
    _check_png(directory / image, size, photo.mode)
    _check_png(directory / mask, size, "L")


def _indexed_publications(base):
    """Index the existing immutable publications used as a source of cached rasters."""
    records = {}
    paths = sorted(
        (*base.glob(f"pilot/*/{MANIFEST}"), *base.glob(f"full/*/{MANIFEST}")),
        key=lambda path: path.stat().st_mtime_ns, reverse=True,
    )
    for path in paths:
        try:
            manifest = _read_json(path)
            if manifest["run_id"] != path.parent.name:
                continue
            for record in manifest["rasters"].values():
                records.setdefault(record["cache_key"], []).append(
                    (path.parent, manifest["run_id"], record, manifest["products"])
                )
        except (KeyError, AttributeError, OSError, TypeError, ValueError):
            continue
    return records


def _reuse_rasters(photo, directory, cache):
    for origin, run, record, files in cache.get(photo.cache_key, ()):
        paths = _raster_paths(photo)
        try:
            stats = record["mask_stats"]
            if (
                not set(MASK_STATS).issubset(stats)
                or stats["total_pixels"] != photo.crop.width * photo.crop.height
                or stats["valid_pixels"] + sum(stats[key] for key in MASK_ERRORS) != stats["total_pixels"]
            ):
                continue
            if any(_file_record(origin / path) != files[path] for path in paths):
                continue
            _verify_rasters(origin, photo)
        except (OSError, KeyError, SyntaxError, TypeError, ValueError):
            continue
        for path in paths:
            shutil.copyfile(origin / path, directory / path)
            if _file_record(directory / path) != files[path]:
                raise OSError(f"Falha ao copiar produto 08C verificado: {path}")
        return stats, run
    return None


def _prepare_photo(photo, plan, directory, cache):
    start = perf_counter()
    reused = _reuse_rasters(photo, directory, cache)
    if reused is None:
        with _open_image(photo.source) as original:
            source = np.asarray(original)
        silhouettes = {name: getattr(photo, name).silhouette for name in REGIONS}
        raster, mask, stats = remap_crop(source, photo.crop, plan.camera, plan.settings.block_rows, silhouettes)
        del source
        for path, array in zip(_raster_paths(photo), (raster, mask), strict=True):
            Image.fromarray(array).save(directory / path, compress_level=plan.method["png_compress_level"])
        del raster, mask
        previous = None
    else:
        stats, previous = reused
    _verify_rasters(directory, photo)
    return dict(cache_key=photo.cache_key, reused_from=previous, mask_stats=stats,
                elapsed_seconds=perf_counter() - start, process_peak_rss_bytes=_peak_rss())


def projection_diagnostics(plan):
    """Compare the three projection paths at both caps of both regions."""
    rows, samples = [], {}
    for photo in plan.photos.values():
        xyz = np.vstack((photo.main.xyz, photo.context.xyz))
        pinhole = project_pinhole(photo.pose.world_to_camera(xyz), photo.intrinsics)
        observed, _ = ground_to_pixels(plan.exterior, photo.image, xyz, mode="direct", lens=True, camera=plan.camera)
        corrected = ideal_pixels_to_colmap(observed_to_ideal_pixels(observed, plan.camera)) - photo.crop.offset
        full_cropped = np.vstack((photo.main.uv, photo.context.uv)) - photo.crop.offset
        row = dict(image=photo.image, sample_count=len(xyz),
                   full_vs_cropped_max_px=max_vector_error(full_cropped, pinhole),
                   corrected_vs_cropped_max_px=max_vector_error(corrected, pinhole))
        if not all(np.isfinite(value) and value <= TOLERANCE_PX
                   for key, value in row.items() if key.endswith("_px")):
            raise ValueError(f"{photo.image}: a geometria do recorte excede a tolerância de {TOLERANCE_PX} px.")
        samples[photo.filename] = dict(xyz=xyz, uv=pinhole)
        rows.append(row)
    return pd.DataFrame(rows), samples


def export_cropped_model(destination, photos):
    """Export known poses with one PINHOLE camera per prepared photograph."""
    photos = tuple(photos)
    return export_known_camera_model(destination, {p.image_id: p.intrinsics for p in photos},
                                     (p.known_image for p in photos))


def _validate_model(directory, photos, samples, conda):
    report = run_pycolmap(conda, dict(
        action="model", model_path=str(directory),
        samples={p.filename: samples[p.filename]["xyz"].tolist() for p in photos},
    ))
    if report["status"] == "not_run":
        return dict(status="not_run", reason=report["reason"], command=report["command"]), []
    if report["status"] != "passed":
        raise RuntimeError(f"Falha na releitura do modelo pela PyCOLMAP: {report.get('reason', report['status'])}")
    snapshot = report["models"]["input"]
    images = {row["image_id"]: row for row in snapshot["images"]}
    cameras = {row["camera_id"]: row for row in snapshot["cameras"]}
    ids = {p.image_id for p in photos}
    if (
        images.keys() != ids or cameras.keys() != ids or snapshot["num_reg_images"] != len(photos)
        or snapshot["num_points3D"] or snapshot["num_observations"]
    ):
        raise ValueError("A releitura diverge dos IDs das câmeras/imagens ou contém pontos.")
    rows = []
    tolerances = dict(pycolmap_projection_max_px=TOLERANCE_PX, pycolmap_rotation_max=1e-12,
                      pycolmap_center_error_m=1e-9, pycolmap_translation_error_m=1e-9,
                      pycolmap_intrinsics_max_px=1e-9)
    for p in photos:
        recovered, camera = images[p.image_id], cameras[p.image_id]
        if (
            recovered["name"] != p.filename or recovered["camera_id"] != p.image_id
            or recovered["num_points2D"] or camera["model"] != "PINHOLE"
            or (camera["width"], camera["height"]) != (p.crop.width, p.crop.height)
            or camera["params"][:2] != [p.intrinsics.fx, p.intrinsics.fy]
        ):
            raise ValueError(f"{p.image}: dimensões, focais ou associação imagem-câmera inesperadas na releitura.")
        errors = dict(
            pycolmap_projection_max_px=max_vector_error(recovered["projection"], samples[p.filename]["uv"]),
            pycolmap_rotation_max=float(np.max(np.abs(recovered["rotation"] - p.pose.rotation))),
            pycolmap_center_error_m=max(max_vector_error(recovered[key], p.pose.center)
                                       for key in ("center", "image_projection_center")),
            pycolmap_translation_error_m=max_vector_error(recovered["translation"], p.pose.translation),
            pycolmap_intrinsics_max_px=max_vector_error(camera["params"], p.intrinsics.parameters),
        )
        if not all(np.isfinite(value) and value <= tolerances[key] for key, value in errors.items()):
            raise ValueError(f"{p.image}: discrepância na leitura PyCOLMAP: {errors}")
        rows.append(dict(image=p.image, **errors))
    return dict(status="passed", versions=report["versions"], tolerances=tolerances,
                verified_images=len(rows), points3D=snapshot["num_points3D"]), rows


def _pixel_diagnostic(uv, photo, camera, mask):
    crop_uv = uv - photo.crop.offset
    inside = bool(in_sensor(crop_uv, photo.intrinsics))
    array_uv = colmap_to_ideal_pixels(crop_uv)
    lo, hi = np.floor(array_uv).astype(int), np.ceil(array_uv).astype(int)
    supported_in_crop = bool(((lo >= 0) & (hi < [photo.crop.width, photo.crop.height])).all())
    supported_original = inside and bool(map_ideal_pixels(colmap_to_ideal_pixels(uv)[None, :], camera).valid[0])
    valid = None if mask is None else bool(
        supported_in_crop and supported_original and (mask[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1] == 255).all()
    )
    return dict(u_crop=float(crop_uv[0]), v_crop=float(crop_uv[1]), in_crop=inside,
                original_interpolation_supported=supported_original,
                mapping_supported=supported_in_crop and supported_original,
                raster_prepared=mask is not None, mask_valid=valid)


def _coverage(plan, directory, rasters):
    vertices, checks = [], []
    measured_checks = plan.check_measurements.set_index(["image", "point_id"])
    check_xyz = CHECK_POINTS[["X", "Y", "Z"]].to_numpy()
    for photo in plan.photos.values():
        mask = None
        if photo.image in rasters:
            with Image.open(directory / _raster_paths(photo)[1]) as image:
                mask = np.asarray(image)
        observed = plan.observations.loc[plan.observations.image == photo.image]
        obs_xy = observed[["col_obs", "row_obs"]].to_numpy(float)
        ideal = ideal_pixels_to_colmap(observed_to_ideal_pixels(obs_xy, plan.camera))
        for row, uv in zip(observed.itertuples(), ideal, strict=True):
            vertices.append(dict(
                building_id=row.building_id, vertex_id=row.vertex_id, image=photo.image,
                observation_status=row.status, col_obs=row.col_obs, row_obs=row.row_obs,
                **_pixel_diagnostic(uv, photo, plan.camera, mask),
            ))
        predicted = project_pinhole(photo.pose.world_to_camera(check_xyz), photo.intrinsics) + photo.crop.offset
        for point, full_uv in zip(CHECK_POINTS.itertuples(), predicted, strict=True):
            xy = shapely.Point(point.X, point.Y)
            measured = (photo.image, point.id) in measured_checks.index
            measured_status = {}
            if measured:
                obs = measured_checks.loc[(photo.image, point.id), ["col_obs", "row_obs"]].to_numpy(float)
                uv = ideal_pixels_to_colmap(observed_to_ideal_pixels(obs, plan.camera))
                measured_status = {f"measured_{k}": v for k, v in
                                   _pixel_diagnostic(uv, photo, plan.camera, mask).items()}
            prediction = (
                _pixel_diagnostic(full_uv, photo, plan.camera, mask) if np.isfinite(full_uv).all()
                else dict(in_crop=False, mapping_supported=False,
                          raster_prepared=mask is not None, mask_valid=None if mask is None else False)
            )
            checks.append(dict(
                point_id=point.id, image=photo.image, x_m=point.X, y_m=point.Y, z_m=point.Z,
                in_main_region=plan.region.covers(xy), in_context_region=plan.context.covers(xy),
                distance_to_main_m=plan.region.distance(xy), observation_exists=measured,
                **prediction, **measured_status,
            ))
    return pd.DataFrame(vertices), pd.DataFrame(checks)


def _configuration_coverage(plan, coverage, checks, rasters):
    buildings, check_configs = [], []
    for configuration in plan.configurations:
        names = set(configuration["images"])
        ready = names.issubset(rasters)
        rows = coverage.loc[coverage.image.isin(names)]
        identity_columns = {key: configuration[key] for key in ("experiment_id", "configuration_id")}
        for building_id, vertices in plan.vertices.groupby("building_id", sort=True):
            observations = rows.loc[rows.building_id.eq(building_id)]
            grouped = observations.groupby("vertex_id")
            expected = len(vertices) * len(names)
            buildings.append(dict(
                **identity_columns, images=" ".join(configuration["images"]), building_id=building_id,
                active_vertices=len(vertices), expected_observations=expected, confirmed_observations=len(observations),
                confirmed_vertices_complete=int(grouped.image.nunique().eq(len(names)).sum()),
                planned_vertices_complete=int(grouped.mapping_supported.sum().eq(len(names)).sum()),
                mask_validated_vertices_complete=(
                    int(grouped.mask_valid.apply(lambda col: col.eq(True).sum()).eq(len(names)).sum())
                    if ready else None
                ),
                observations_in_crop=int(observations.in_crop.sum()),
                observations_mapping_supported=int(observations.mapping_supported.sum()),
                observations_in_prepared_images=int(observations.raster_prepared.sum()),
                observations_mask_valid=int(observations.mask_valid.eq(True).sum()),
                configuration_images_prepared=ready,
            ))
        for point, observations in checks.loc[checks.image.isin(names)].groupby("point_id", sort=True):
            planned = observations.loc[observations.mapping_supported]
            masked = planned.loc[planned.mask_valid.eq(True)]
            measured = planned.loc[planned.observation_exists]
            if len(measured):
                measured = measured.loc[measured.measured_mapping_supported.eq(True)]
            confirmed = measured.loc[measured.measured_mask_valid.eq(True)] if len(measured) else measured
            check_configs.append(dict(
                **identity_columns, point_id=point,
                projected_supported_images=" ".join(planned.image),
                mask_validated_images=" ".join(masked.image),
                measured_supported_images=" ".join(measured.image),
                measured_mask_validated_images=" ".join(confirmed.image),
                candidate_at_least_two_projected_views=len(planned) >= 2,
                candidate_at_least_two_existing_measurements=len(measured) >= 2,
                candidate_at_least_two_mask_validated_measurements=len(confirmed) >= 2,
                configuration_images_prepared=ready,
            ))
    return pd.DataFrame(buildings), pd.DataFrame(check_configs)


def _reference_coverage(plan):
    frame = plan.references.copy()
    x, y, z = (frame[column].to_numpy() for column in XYZ)
    frame["in_main_region"] = shapely.intersects_xy(plan.region, x, y)
    frame["in_context_region"] = shapely.intersects_xy(plan.context, x, y)
    frame["within_height_range"] = (z >= plan.settings.z_min_m) & (z <= plan.settings.z_max_m)
    return frame


def _peak_rss():
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        from resource import RUSAGE_SELF, getrusage

        return int(getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    return None


def resource_estimates(plan, images):
    """Budget decoded arrays, a work block, and radiometry/masks before PNG compression."""
    full = pinhole_from_calibration(plan.camera)
    memory, bytes_before_compression = [], 0
    for name in images:
        photo = plan.photos[name]
        pixels = photo.crop.width * photo.crop.height
        channels = {"L": 1, "RGB": 3, "RGBA": 4}[photo.mode]
        output_bytes = pixels * (channels + 1)
        bytes_before_compression += output_bytes
        block_pixels = min(plan.settings.block_rows, photo.crop.height) * photo.crop.width
        memory.append(2 * full.width * full.height * 4 + output_bytes + block_pixels * 256 + 128 * 2**20)
    return dict(raster_bytes_before_png=bytes_before_compression, working_bytes_estimate=max(memory, default=0))


def _table_products(plan, directory, rasters, crops, projections):
    coverage, checks = _coverage(plan, directory, rasters)
    completeness, check_configs = _configuration_coverage(plan, coverage, checks, rasters)
    references = _reference_coverage(plan)
    intrinsics, mapping, masks = [], [], []
    for photo in plan.photos.values():
        image, mask = _raster_paths(photo)
        record = rasters.get(photo.image)
        intrinsics.append(dict(
            image=photo.image, image_id=photo.image_id, camera_id=photo.image_id, camera_model="PINHOLE",
            **asdict(photo.intrinsics), **asdict(photo.crop), included_in_exported_model=record is not None,
        ))
        mapping.append(dict(
            image=photo.image, image_id=photo.image_id, camera_id=photo.image_id, ideal_filename=photo.filename,
            source_filename=photo.source.name, source_path=photo.source.relative_to(plan.root).as_posix(),
            original_sha256=photo.source_sha256, channels=photo.mode, raster_prepared=record is not None,
            image_path=image if record else None, mask_path=mask if record else None,
            rotation=photo.pose.rotation.tolist(), quaternion_wxyz=quaternion_wxyz(photo.pose.rotation).tolist(),
            camera_center_m=photo.pose.center.tolist(), translation_m=photo.pose.translation.tolist(),
        ))
        stats = record["mask_stats"] if record else dict.fromkeys(MASK_STATS)
        masks.append(dict(
            image=photo.image, status="prepared" if record else "not_processed", **stats,
            reused_from=record["reused_from"] if record else None,
            image_bytes=(directory / image).stat().st_size if record else None,
            mask_bytes=(directory / mask).stat().st_size if record else None,
            elapsed_seconds=record["elapsed_seconds"] if record else None,
            process_peak_rss_bytes=record["process_peak_rss_bytes"] if record else None,
        ))
    crops["raster_prepared"] = crops.image.isin(rasters)
    frames = dict(
        crop_inventory=crops, camera_intrinsics=pd.DataFrame(intrinsics), image_mapping=pd.DataFrame(mapping),
        mask_diagnostics=pd.DataFrame(masks), projection_diagnostics=projections, coverage_diagnostics=coverage,
        configuration_coverage=completeness, reference_coverage=references, check_point_diagnostics=checks,
        check_point_configurations=check_configs,
    )
    for name, frame in frames.items():
        frame.to_csv(directory / f"08c_{name}.csv", index=False)
    return frames


def _summarize(plan, tables, rasters, model, approved):
    crops = tables["crop_inventory"]
    observations = tables["coverage_diagnostics"]
    measured = observations.loc[observations.raster_prepared]
    prepared = crops.loc[crops.raster_prepared]
    reference = tables["reference_coverage"]
    mask = [r["mask_stats"] for r in rasters.values()]
    z_range = [float(reference[XYZ[2]].min()), float(reference[XYZ[2]].max())] if len(reference) else None
    summary = dict(
        main_area_m2=plan.region.area, context_area_m2=plan.context.area, robust_area_m2=plan.robust_area_m2,
        reference_height_m=z_range, reference_vertices=len(reference),
        reference_vertices_in_main=int(reference.in_main_region.sum()),
        reference_vertices_in_context=int(reference.in_context_region.sum()),
        reference_vertices_within_height_range=int(reference.within_height_range.sum()),
        planned_images=len(plan.photos), prepared_images=len(rasters),
        planned_crop_width_mean_px=float(crops.width.mean()), planned_crop_height_mean_px=float(crops.height.mean()),
        planned_pixel_reduction_percent=100 * (1 - crops.crop_pixels.sum() / crops.original_pixels.sum()),
        prepared_crop_width_mean_px=float(prepared.width.mean()) if rasters else None,
        prepared_crop_height_mean_px=float(prepared.height.mean()) if rasters else None,
        prepared_pixel_reduction_percent=(
            100 * (1 - prepared.crop_pixels.sum() / prepared.original_pixels.sum()) if rasters else None
        ),
        full_vs_cropped_max_px=float(tables["projection_diagnostics"].full_vs_cropped_max_px.max()),
        corrected_vs_cropped_max_px=float(tables["projection_diagnostics"].corrected_vs_cropped_max_px.max()),
        confirmed_observations=len(observations), confirmed_in_planned_crop=int(observations.in_crop.sum()),
        confirmed_mapping_supported=int(observations.mapping_supported.sum()),
        confirmed_observations_in_processed_photos=len(measured),
        confirmed_mask_valid=int(measured.mask_valid.eq(True).sum()),
        confirmed_buildings=int(observations.building_id.nunique()),
        mask_valid_fraction=sum(s["valid_pixels"] for s in mask) / sum(s["total_pixels"] for s in mask) if mask else None,
        mask_invalid_pixels_in_main=sum(s["main_invalid_pixels"] for s in mask) if mask else None,
        visual_approval_recorded=approved,
    )
    summary["inputs_ready_for_08d"] = bool(
        len(rasters) == len(plan.photos) and approved and model["status"] == "passed"
        and summary["confirmed_mask_valid"] == summary["confirmed_observations"]
        and summary["mask_invalid_pixels_in_main"] == 0 and crops.main_in_sensor.all()
    )
    return summary


def run_preparation(plan, *, mode="pilot", visual_approved=False, conda=None, figures=True):
    """Publish one immutable, verified 08C run and reuse any compatible PNG pairs."""
    if mode not in ("plan", "pilot", "full"):
        raise ValueError("Selecione o modo plan, pilot ou full.")
    if not isinstance(visual_approved, bool):
        raise ValueError("Registre a aprovação visual como True ou False.")
    conda = conda or CondaSettings()
    images = [] if mode == "plan" else [PILOT] if mode == "pilot" else list(plan.photos)
    estimates = resource_estimates(plan, images)
    base = plan.root / PREPARATION
    target = base / mode
    start = perf_counter()
    run_id = uuid4().hex
    try:
        target.mkdir(parents=True, exist_ok=True)
        cache = _indexed_publications(base) if images else {}
        available_disk = shutil.disk_usage(target).free
        available_memory = _memory_gib().get("MemAvailable")
        if available_disk < estimates["raster_bytes_before_png"] + 32 * 2**20:
            raise OSError(errno.ENOSPC, "Espaço insuficiente para os PNGs, máscaras e diagnósticos da 08C.")
        if available_memory is not None and available_memory * GIB < estimates["working_bytes_estimate"]:
            raise MemoryError("RAM disponível abaixo da estimativa da 08C. Reduza block_rows ou feche outros processos.")
        with TemporaryDirectory(prefix=".staging-", dir=target) as staging:
            work = Path(staging)
            for subdir in ("images", "masks"):
                (work / subdir).mkdir()
            projections, samples = projection_diagnostics(plan)
            rasters = {name: _prepare_photo(plan.photos[name], plan, work, cache) for name in images}
            if rasters:
                photos = tuple(plan.photos[name] for name in images)
                model_path = export_cropped_model(work / "camera_model", photos)
                model, diagnostics = _validate_model(model_path, photos, samples, conda)
                if diagnostics:
                    projections = projections.merge(pd.DataFrame(diagnostics), on="image", validate="one_to_one", how="left")
            else:
                model = dict(status="not_run", reason="Modo de planejamento com zero imagens preparadas.")

            tables = _table_products(plan, work, rasters, crop_inventory(plan), projections)
            summary = _summarize(plan, tables, rasters, model, visual_approved)
            if figures:
                from .visualizacao_preparacao import render_diagnostics, write_article_variables

                with report_outputs(plan.root, "08c", work) as reports:
                    render_diagnostics(plan, reports, tables, images, mode, raster_directory=work)
                    write_article_variables(reports, mode, plan, summary)
            for path, digest in plan.input_hashes.items():
                if not (plan.root / path).is_file() or not source_matches(path, digest, file_hash(plan.root / path)):
                    raise ValueError(f"Entrada 08C alterada durante a execução: {path}")
            products = {p.relative_to(work).as_posix(): _file_record(p) for p in sorted(work.rglob("*")) if p.is_file()}
            manifest = dict(
                schema=1, run_id=run_id, mode=mode, run_path=(target / run_id).relative_to(plan.root).as_posix(),
                request_id=identity(dict(inputs=plan.input_hashes, settings=asdict(plan.settings), mode=mode,
                                         versions=plan.versions, figures=figures, conda=asdict(conda),
                                         visual_approved=visual_approved)),
                upstream=plan.upstream, input_sha256=plan.input_hashes, method=plan.method, versions=plan.versions,
                settings=asdict(plan.settings), calibration=asdict(plan.camera), configurations=plan.configurations,
                mask_exclusive_failure_reasons=MASK_ERRORS, rasters=rasters, products=products, summary=summary,
                validation=dict(numerical_projection="passed", tolerance_px=TOLERANCE_PX, pycolmap=model),
                resources=dict(
                    **estimates, available_disk_bytes_at_start=available_disk, available_memory_gib_at_start=available_memory,
                    planning_seconds=plan.planning_seconds, execution_seconds=perf_counter() - start,
                    process_peak_rss_bytes=_peak_rss(), product_bytes=sum(r["bytes"] for r in products.values()),
                ),
            )
            (work / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                         encoding="utf-8")
            work.rename(target / run_id)
    except MemoryError as error:
        raise MemoryError(f"Memória insuficiente para a 08C (bloco de {plan.settings.block_rows} linhas). {error}") from error
    except OSError as error:
        if error.errno in (errno.ENOSPC, errno.EDQUOT):
            raise OSError(error.errno, f"Espaço em disco insuficiente para publicar a 08C em {target}.") from error
        raise
    return target / run_id
