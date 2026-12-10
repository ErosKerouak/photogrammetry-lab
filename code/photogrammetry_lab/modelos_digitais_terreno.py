"""Plan and generate 09C products independently from the approved 09B arrays."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import scipy
import shapely

from . import interpolacao_terreno as interpolation
from .armazenamento import file_record, locked_update, read_json
from .caracterizacao_terreno import MetricGrid
from .catalogo_produtos import EXPERIMENTS, MDT_LINKS, ProductCatalog, _check_reference
from .classificacao_terreno import iter_ground_points
from .etapa_09a import PILOT_EXPERIMENTS, _write_pointer, load_analysis, plan_characterization
from .filtragem_nuvens import _artifact, _publish_artifact
from .reconstrucao_densa import monitor_analysis_memory, resource_snapshot
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference, _review_context, _verify_run
from .revisao_sfm import APPROVED

STAGE = Path("09_mdt/interpolation")
MODES = ("plan", "pilot", "review_pilot", "production", "review_production", "inspect")
CANDIDATES = {"09c-050": 0.50, "09c-100": 1.00}
EVALUATION_SPACING = 1.0
NODATA = -9999.0
PRODUCTS = MDT_LINKS
CELL_FILE = "terrain_cells.npz"
TIN_FILE = "tin.npz"
CV_FILE = "cv_samples.npz"
SUPPORT_BANDS = ("distance", "max_edge", "triangle_area")
FLAG_BANDS = ("valid", "hull", "direct", "main", "context")


@dataclass(frozen=True)
class MDTSettings:
    resolution: float = 0.50
    origin: tuple = (0.0, 0.0)
    block_size: float = 5.0
    splits: int = 5
    seed: int = 42
    max_threads: int = 8

    def __post_init__(self):
        if (not np.isfinite(self.resolution) or self.resolution <= 0
                or len(self.origin) != 2 or not np.isfinite(self.origin).all()):
            raise ValueError("Origem ou resolução do MDT inválida.")
        if (not np.isfinite(self.block_size) or self.block_size <= 0
                or self.block_size % EVALUATION_SPACING != 0):
            raise ValueError("O lado do bloco deve ser um múltiplo positivo de 1 m.")
        if (type(self.splits) is not int or self.splits < 2 or type(self.seed) is not int or self.seed < 0
                or type(self.max_threads) is not int or self.max_threads < 1):
            raise ValueError("Número de partições, semente ou número de threads inválidos.")


@dataclass(frozen=True)
class MDTPlan:
    terrain: object
    settings: MDTSettings
    sources: dict
    analyses: dict
    ground_counts: dict
    building_outlines: dict
    raster: interpolation.RasterGrid | None
    dependencies: dict
    pipeline_validated: bool
    issues: tuple

    @property
    def paths(self):
        return self.terrain.paths

    @property
    def data(self):
        return self.paths.path(self.paths.processed / STAGE)

    @property
    def diagnostics(self):
        return self.paths.diagnostic_stage(STAGE)

    @property
    def inputs_valid(self):
        return self.terrain.ready and set(self.sources) == set(EXPERIMENTS) and self.raster is not None

    @property
    def ready(self):
        return self.inputs_valid and self.pipeline_validated and not self.issues

    def require_ready(self):
        if not self.ready:
            raise ValueError("Entradas ou dependências pendentes na 09C. " + " | ".join(self.issues))

    def metric_grid(self, spacing):
        return MetricGrid(spacing, self.settings.origin, self.raster.main, self.raster.context)

    @cached_property
    def region_areas(self):
        return {name: self.raster.clipped_areas(getattr(self.raster, name))
                for name in ("main", "context")}

    def inventory(self):
        return [dict(experiment=name, ground_points=self.ground_counts.get(name),
                     classification=self.sources.get(name, {}).get("classification_manifest", {}).get("path"))
                for name in EXPERIMENTS]

    def resources(self):
        return resource_snapshot(self.paths.root)


def source_record(entry, characterization):
    """Bind the native files used by 09C without including diagnostic choices."""
    products = entry["products"]
    cloud, keep, classes = (products[name] for name in ("dense", "keep", "ground_classification"))
    return dict(
        cloud={key: cloud[key] for key in ("path", "bytes", "sha256", "point_count", "execution_id")},
        keep={key: keep[key] for key in ("path", "bytes", "sha256")},
        mask_manifest=products["filter_mask"]["manifest"],
        characterization=characterization,
        classification={key: classes[key] for key in ("path", "bytes", "sha256")},
        classification_manifest=classes["manifest"], classification_policy_id=classes["policy_id"],
    )


def _probe_pipeline():
    import rasterio
    from rasterio.io import MemoryFile

    xyz = np.array([[0., 0., 1.], [2., 0., 5.], [0., 2., 7.]])
    tin = interpolation.TerrainTIN(xyz)
    z = tin.evaluate(np.array([[0.5, 0.5], [3., 3.]]))
    if not np.allclose(z, [3.5, np.nan], equal_nan=True):
        raise ValueError("A prova sintética do TIN não reproduziu o plano e o NoData.")
    with MemoryFile() as memfile:
        with memfile.open(driver="GTiff", transform=rasterio.transform.from_origin(0, 1, 0.5, 0.5),
                          width=2, height=1, count=1, dtype="float32", nodata=NODATA,
                          compress="deflate") as raster:
            raster.write(np.array([[z[0], NODATA]], dtype=np.float32), 1)
        with memfile.open() as raster:
            observed = raster.read(1, masked=True)
            if not np.array_equal(observed.mask, [[False, True]]) or observed[0, 0] != z[0]:
                raise ValueError("O GeoTIFF em memória não preservou cota e NoData.")


def plan_interpolation(root=None, settings=MDTSettings()):
    """Audit the official 09B review, its catalog aliases and the local coordinate grid."""
    terrain = plan_characterization(root)
    paths = terrain.paths
    catalog = ProductCatalog(paths.root)
    issues, sources, analyses, counts, outlines, raster = list(terrain.blockers), {}, {}, {}, {}, None
    if terrain.ready:
        try:
            authority = _review_context(paths)
            if authority is None:
                raise ValueError("A revisão consolidada da 09B está indisponível.")
            review, policy, review_path = authority
            if (policy["candidate"] != "E" or policy["method"]["local_lower_filter"]["tolerance_metres"] != 10.0
                    or policy["upstream"] != terrain.upstream or policy["grid"] != terrain.grid_record()):
                raise ValueError("A política vigente diverge da classificação 09B aprovada E.")
            if settings.origin != terrain.grid.origin:
                raise ValueError("A origem da grade 09C precisa coincidir com a origem da 09A.")
            geometry = read_json(_check_reference(paths, terrain.upstream["policy"]))["geometry"]
            outlines = {name: shapely.from_wkt(wkt) for name, wkt in geometry["building_wkt"].items()}
            if set(outlines) != {"E01", "E02", "E03", "E04", "E05"}:
                raise ValueError("Os cinco contornos de diagnóstico estão indisponíveis.")
            raster = interpolation.RasterGrid(
                MetricGrid(settings.resolution, settings.origin, terrain.grid.main, terrain.grid.context)
            )
            entries = catalog.status()["experiments"]
            for name in EXPERIMENTS:
                try:
                    entry = entries[name]
                    classified = entry["products"]["ground_classification"]
                    evidence = review["experiments"][name]
                    decision = review["decisions"][name]
                    if (decision not in APPROVED or name in review["unresolved"]
                            or classified["approval_state"] != decision or classified["manifest"] != evidence["run"]
                            or classified["decision"] != _reference(paths, review_path)
                            or classified["policy_id"] != identity(policy)):
                        raise ValueError("Classificação sem correspondência entre revisão e catálogo.")
                    run = _verify_run(paths, evidence, name, "E", terrain.sources[name])
                    request = run.manifest["request"]
                    analysis = load_analysis(terrain, name)
                    path = catalog.resolve(name, "ground_classification", physical=True)
                    classes = np.load(path, mmap_mode="r", allow_pickle=False)
                    if (request["classes"].get("2") != "terreno" or request["pdal"] != policy["pdal"]
                            or classes.dtype != np.uint8 or classes.shape != (terrain.sources[name]["dense"]["point_count"],)
                            or analysis is None or run.manifest["result"]["counts"]["2"] < 3):
                        raise ValueError("Convenção ou tamanho incompatível no vetor de classificação.")
                    count = run.manifest["result"]["counts"]["2"]
                    sources[name] = source_record(entry, request["characterization"])
                    analyses[name], counts[name] = analysis, count
                except (OSError, ValueError, KeyError, TypeError) as error:
                    issues.append(f"09B {name} · {error}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(f"09B · {error}")

    dependencies = dict(numpy=np.__version__, scipy=scipy.__version__, shapely=shapely.__version__)
    validated = False
    try:
        import rasterio

        dependencies.update(rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__)
        _probe_pipeline()
        validated = True
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        issues.append(f"Interpolação e GeoTIFF · {error}")
    return MDTPlan(terrain, settings, sources, analyses, counts, outlines,
                   raster, dependencies, validated, tuple(issues))


def experiments_for(mode, requested=None):
    if mode not in MODES:
        raise ValueError("Selecione um modo documentado da 09C.")
    available = PILOT_EXPERIMENTS if mode in {"pilot", "review_pilot"} else EXPERIMENTS
    names = available if requested is None else tuple(requested)
    if not names or len(names) != len(set(names)) or not set(names) <= set(available):
        raise ValueError(f"Configurações permitidas em {mode} · {', '.join(available)}.")
    return names


def mdt_request(plan, name, candidate):
    return dict(
        stage="09c_terrain_interpolation", experiment_id=name, candidate=candidate,
        source=plan.sources[name], grid=plan.raster.record(),
        method=dict(
            algorithm_version=1, code_sha256=file_record(Path(interpolation.__file__))["sha256"],
            dependencies=plan.dependencies, aggregation_metres=CANDIDATES[candidate],
            aggregation="one unweighted coordinate-wise median per occupied cell",
            minimum_occupancy=1, source_class=2, triangulation="scipy.spatial.Delaunay XY",
            interpolation="scipy.interpolate.LinearNDInterpolator", extrapolation=False,
            support_limits=None, additional_altimetric_filter=None, nodata=NODATA,
            cv=dict(block_metres=plan.settings.block_size, splits=plan.settings.splits, seed=plan.settings.seed,
                    evaluation_cell_metres=EVALUATION_SPACING,
                    evaluation="one held-out median per occupied cell and fold", residual="observed - predicted"),
        ),
    )


def _verify_classification(plan, name):
    catalog = ProductCatalog(plan.paths.root)
    entry = catalog.status()["experiments"][name]
    source = plan.sources[name]
    path = catalog.resolve(name, "ground_classification", physical=True)
    if source_record(entry, source["characterization"]) != source:
        raise ValueError(f"A entrada aprovada de {name} mudou desde o planejamento.")
    return path


def read_ground(plan, name):
    """Read only one cloud's 09B ground points, keeping their native PLY indices."""
    path = _verify_classification(plan, name)
    count = plan.ground_counts[name]
    original_size = plan.sources[name]["cloud"]["point_count"]
    dtype = np.uint32 if original_size <= np.iinfo(np.uint32).max else np.uint64
    points = np.empty((count, 3), dtype=np.float64)
    indices = np.empty(count, dtype=dtype)
    start = 0
    for block in iter_ground_points(plan.terrain, name, product=path):
        stop = start + len(block.indices)
        if stop > count or np.any(np.diff(block.indices) <= 0) or (start and indices[start - 1] >= block.indices[0]):
            raise ValueError("Os índices de terreno divergem da ordem nativa do PLY.")
        points[start:stop], indices[start:stop] = block.xyz, block.indices
        start = stop
    if start != count or not np.isfinite(points).all():
        raise ValueError("A quantidade ou as coordenadas da classe 2 divergem do manifesto.")
    return points, indices


def write_geotiff(path, grid, layers, units, *, nodata=NODATA, tags=None):
    """Write a local-coordinate raster and verify the complete round trip."""
    import rasterio
    from rasterio.transform import Affine

    transform = Affine(*grid.transform)
    arrays = np.stack(tuple(layers.values()))
    floating = nodata is not None
    dtype = "float32" if floating else "uint8"
    finite = np.isfinite(arrays)
    if floating:
        encoded = np.where(finite, arrays, nodata).astype(dtype)
        if (not np.isfinite(encoded).all() or np.any(encoded[finite] == nodata)):
            raise ValueError("A codificação Float32 contém valores inválidos ou em conflito com NoData.")
    else:
        if not np.isin(arrays, (0, 1)).all():
            raise ValueError("As bandas de validade precisam conter indicadores binários.")
        encoded = arrays.astype(dtype)
    if len(units) != len(layers) or encoded.shape[1:] != grid.shape:
        raise ValueError("As bandas ou unidades não coincidem com a geometria do raster.")
    height, width = grid.shape
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=len(layers),
                       dtype=dtype, transform=transform, crs=None, nodata=nodata,
                       compress="deflate", predictor=3 if floating else 1) as dataset:
        dataset.write(encoded)
        dataset.update_tags(AREA_OR_POINT="Area", REFERENCE_SYSTEM="original local Cartesian",
                            HORIZONTAL_UNIT="metre", **(tags or {}))
        for index, (name, unit) in enumerate(zip(layers, units, strict=True), start=1):
            dataset.set_band_description(index, name)
            dataset.set_band_unit(index, unit)
    with rasterio.open(path) as dataset:
        if (dataset.shape != grid.shape or dataset.transform != transform or dataset.crs is not None
                or dataset.nodata != nodata or dataset.dtypes != (dtype,) * len(layers)
                or dataset.descriptions != tuple(layers) or dataset.units != tuple(units)
                or dataset.compression.value.upper() != "DEFLATE"
                or dataset.tags().get("REFERENCE_SYSTEM") != "original local Cartesian"):
            raise ValueError(f"A geometria, os metadados ou as bandas GeoTIFF divergem em {path.name}.")
        observed = dataset.read(masked=True)
        if not np.array_equal(observed.data, encoded) or not np.array_equal(np.ma.getmaskarray(observed), ~finite):
            raise ValueError(f"Os valores ou a máscara GeoTIFF divergem em {path.name}.")
    return {name: float(np.abs(original[good] - saved[good]).max(initial=0))
            for name, original, saved, good in zip(layers, arrays, encoded, finite, strict=True)}


def read_mdt_rasters(run):
    """Read elevations, support and flags with explicit missing values."""
    import rasterio

    layers = {}
    for product, filename in PRODUCTS.items():
        with rasterio.open(run.directory / filename) as dataset:
            stack = dataset.read(masked=True)
            for values, name in zip(stack, dataset.descriptions, strict=True):
                layers[name] = (values.data.astype(bool) if product == "mdt_validity"
                                else values.astype(np.float64).filled(np.nan))
    return layers


def _region_metrics(areas, layers):
    domain = areas > 0
    valid = domain & layers["valid"]
    direct = valid & layers["direct"]
    total, covered = float(areas.sum()), float(areas[valid].sum())
    return dict(
        area_m2=total, valid_area_m2=covered, nodata_area_m2=max(0.0, total - covered),
        coverage=covered / total if total else None, direct_valid_area_m2=float(areas[direct].sum()),
        gap_valid_area_m2=float(areas[valid & ~direct].sum()),
        context_pixels=int(domain.sum()), valid_pixels=int(valid.sum()),
        used_triangles=len(np.unique(layers["simplex"][valid])),
        nearest_domain=interpolation.describe(layers["distance"][domain]),
        **{name: interpolation.describe(layers[name][valid])
           for name in ("elevation", "distance", "max_edge", "triangle_area", "slope")},
    )


def _summarize_regions(plan, points, cells, layers):
    result = {}
    for name, areas in plan.region_areas.items():
        polygon = getattr(plan.raster, name)
        raw = (np.ones(len(points), dtype=bool) if name == "context"
               else shapely.intersects_xy(polygon, points[:, 0], points[:, 1]))
        xyz = cells["xyz"]
        representatives = shapely.intersects_xy(polygon, xyz[:, 0], xyz[:, 1])
        row = _region_metrics(areas, layers)
        row.update(
            original_points=int(raw.sum()), representatives=int(representatives.sum()),
            reduction_fraction=1 - representatives.sum() / raw.sum() if raw.any() else None,
            source_z=interpolation.describe(points[raw, 2]), cell_z=interpolation.describe(xyz[representatives, 2]),
            **{field: interpolation.describe(cells[field][representatives])
               for field in ("count", "iqr", "mad", "neighbor_delta")},
        )
        result[name] = row
    return result


def _build_mdt(plan, name, candidate, directory, execution_id):
    started = perf_counter()
    with monitor_analysis_memory() as memory:
        points, indices = read_ground(plan, name)
        read_seconds = perf_counter() - started
        aggregation = plan.metric_grid(CANDIDATES[candidate])
        keys = interpolation.cell_keys(points, aggregation)
        cells = interpolation.aggregate_terrain(points, keys, aggregation, indices)
        cells.update(interpolation.neighborhood_diagnostics(cells, aggregation))
        tin = interpolation.TerrainTIN(cells["xyz"])
        layers, edges = interpolation.interpolate_raster(
            tin, plan.raster, plan.region_areas, aggregation, cells["keys"], workers=plan.settings.max_threads
        )
        east, north = interpolation.surface_gradients(layers["elevation"], plan.raster.resolution)
        layers["slope"] = np.degrees(np.arctan(np.hypot(east, north)))
        regions = _summarize_regions(plan, points, cells, layers)

        cv_started = perf_counter()
        evaluation_grid = plan.metric_grid(EVALUATION_SPACING)
        blocks = interpolation.spatial_folds(points, plan.metric_grid(plan.settings.block_size),
                                             plan.settings.splits, plan.settings.seed)
        evaluation_keys = interpolation.cell_keys(points, evaluation_grid)
        cv, samples = interpolation.spatial_cross_validation(
            points, keys, aggregation.size, evaluation_keys, evaluation_grid.size, blocks
        )
        cv_seconds = perf_counter() - cv_started

        np.savez_compressed(directory / CELL_FILE, **cells)
        np.savez_compressed(directory / TIN_FILE, xyz=tin.vertices, simplices=tin.simplices)
        np.savez_compressed(directory / CV_FILE, samples=samples, block_assignment=blocks.assignment,
                            block_origin=blocks.grid.origin, block_limits=blocks.grid.limits)
        tags = dict(MDT_RUN=execution_id, EXPERIMENT=name, AGGREGATION=candidate,
                    CLASSIFICATION_SHA256=plan.sources[name]["classification"]["sha256"])
        round_trip = write_geotiff(directory / PRODUCTS["mdt"], plan.raster, {"elevation": layers["elevation"]},
                                   ("m",), tags=tags)
        round_trip.update(write_geotiff(directory / PRODUCTS["mdt_support"], plan.raster,
                                       {key: layers[key] for key in SUPPORT_BANDS}, ("m", "m", "m2"), tags=tags))
        write_geotiff(directory / PRODUCTS["mdt_validity"], plan.raster, {key: layers[key] for key in FLAG_BANDS},
                      ("1",) * len(FLAG_BANDS), nodata=None, tags=tags)
        if not layers["valid"].any():
            raise ValueError("A superfície ficou sem centros de pixel interpolados.")
        _verify_classification(plan, name)
    return dict(
        regions=regions, triangulation=dict(vertices=len(tin.vertices), triangles=len(tin.simplices),
                                            edges=interpolation.describe(edges),
                                            areas=interpolation.describe(tin.areas)),
        cross_validation=cv, native_indices_verified=len(cells["original_indices"]) == len(points),
        geotiff_verified=True, maximum_float32_rounding=round_trip,
        resources=memory | dict(elapsed_seconds=perf_counter() - started, reading_seconds=read_seconds,
                                cross_validation_seconds=cv_seconds),
        limitations=[
            "Interpolation can bridge occlusions and footprints without direct terrain observations.",
            "Median aggregation can preserve dense residual altimetric inconsistencies.",
            "Spatial CV is conditioned on the pre-existing ground classification.",
        ],
    )


def load_mdt(plan, name, candidate, *, reference=None):
    """Resolve a matching execution by its exact scientific request or signed reference."""
    request = mdt_request(plan, name, candidate)
    base = plan.data / name / candidate
    if reference is None:
        pointer = base / "current.json"
        if not pointer.is_file():
            return None
        reference = read_json(pointer)
    path = _check_reference(plan.paths, reference)
    if path.parent.parent != base:
        raise ValueError(f"Manifesto de MDT fora da configuração e candidato de {name}.")
    run = _artifact(path.parent)
    if {key: value for key, value in run.manifest["request"].items() if key != "attempt"} != request:
        raise ValueError(f"MDT de {name} com entradas ou parâmetros diferentes do planejamento.")
    return run


def _run_mdt(plan, name, candidate, rerun):
    request = mdt_request(plan, name, candidate)
    base = plan.data / name / candidate
    with locked_update(plan.paths, base / ".update") as update:
        if rerun:
            request["attempt"] = uuid4().hex
        else:
            try:
                current = load_mdt(plan, name, candidate)
            except (OSError, ValueError, KeyError, TypeError):
                current = None
            if current is not None:
                return current
        run = _publish_artifact(base, request, lambda directory, execution_id: _build_mdt(
            plan, name, candidate, directory, execution_id
        ))
        _write_pointer(update, base / "current.json", _reference(plan.paths, run.path))
    return run


def run_mdts(plan, mode, *, experiments=None, candidates=None, rerun=False, continue_on_error=True, progress=print):
    """Execute pilots or a selected policy, one experiment at a time."""
    from .revisao_mdt import load_policy

    plan.require_ready()
    names = experiments_for(mode, experiments)
    pinned = {}
    if mode == "production":
        policy = load_policy(plan)
        if policy is None:
            raise ValueError("Registre a política comum depois de revisar os seis pilotos.")
        candidates = (policy["candidate"],)
        pinned = policy["selected_pilots"]
    elif mode == "pilot":
        candidates = tuple(CANDIDATES) if candidates is None else tuple(candidates)
        if not candidates or len(candidates) != len(set(candidates)) or not set(candidates) <= set(CANDIDATES):
            raise ValueError("Escolha os candidatos 09c-050 e/ou 09c-100.")
    else:
        raise ValueError("A geração de MDTs requer o modo pilot ou production.")
    runs, failures = {}, {}
    for name in names:
        for candidate in candidates:
            try:
                if name in pinned:
                    run = load_mdt(plan, name, candidate, reference=pinned[name])
                else:
                    run = _run_mdt(plan, name, candidate, rerun)
                runs[name, candidate] = run
                if progress:
                    progress(f"{name} / {candidate} · {run.id}")
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                failures[name, candidate] = str(error)
                folder = plan.diagnostics / "logs" / name / candidate
                scientific_id = identity(mdt_request(plan, name, candidate))
                with locked_update(plan.paths, folder / ".update") as update:
                    _write_pointer(update, folder / f"{scientific_id}.json", {"failure": str(error)})
                if not continue_on_error:
                    raise
                if progress:
                    progress(f"{name} / {candidate} · {error}")
    return runs, failures
