"""Classify the official 08H points on the complete 09A context using PDAL."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import label
from scipy.spatial import cKDTree
import shapely

from . import caracterizacao_terreno as terrain
from . import interface_pdal as pdal
from . import produtos_filtragem as masks
from .armazenamento import file_record, json_text, locked_update, read_json
from .catalogo_produtos import EXPERIMENTS, ProductCatalog, _check_reference
from .etapa_09a import (PILOT_EXPERIMENTS, analysis_reference, input_cloud, load_analysis,
                        load_arrays, plan_characterization, _write_pointer)
from .filtragem_nuvens import _artifact, _publish_artifact
from .reconstrucao_densa import monitor_analysis_memory, resource_snapshot
from .reconstrucao_telhados import identity

STAGE = Path("09_mdt/classification")
MODES = ("plan", "pilot", "review_pilot", "production", "review_production", "inspect")
BASE_LABELS = {0: "fora_contexto", 1: "nao_terreno", 2: "terreno", 7: "ruido_elm", 255: "rejeitado_08h"}
PDAL_CLASSES = (1, 2, 7)
LOCAL_NOISE = 64
LABELS = BASE_LABELS | {LOCAL_NOISE: "ruido_inferior_local"}
PROCESSED_CLASSES = (*PDAL_CLASSES, LOCAL_NOISE)
CLASS_FILE = "ground_classification.npy"
GRID_FILE = "ground_classification_support.npz"
QUANTILES = (0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100)
ALERT_DROP_METRES = 1.0
LOCAL_TOLERANCES = {"E": 10.0, "F": 5.0}
LOCAL_RADIUS = 2
LOCAL_MIN_POINTS = 10
LOCAL_MIN_NEIGHBORS = 8

# Exact released fingerprints for the original A–D products. The alternate
# method is accepted only with a matching request and verified product bytes.
HISTORICAL_METHOD_HASHES = {
    "analysis_sha256": "a8c29821ba7d07c852d2c92b86681c4c973750b3f0052001f29688861d1af329",
    "engine_sha256": "e1d60e6181203a7aff17f2bb863e29994f2de65056bbca6b7347bdbe2e727d52",
}

CANDIDATES = {
    "A": pdal.pipeline_stages(None, pdal.SMRF),
    "B": pdal.pipeline_stages(pdal.ELM, pdal.SMRF),
    "C": pdal.pipeline_stages(pdal.ELM, pdal.SMRF | {"window": 32.0}),
    "D": pdal.pipeline_stages(pdal.ELM, pdal.SMRF | dict(slope=0.20, window=16.0, threshold=0.45, scalar=1.20)),
}
CANDIDATES.update({candidate: pdal.pipeline_stages(pdal.ELM, pdal.SMRF) for candidate in LOCAL_TOLERANCES})


@dataclass(frozen=True)
class ClassificationPlan:
    terrain: object
    analyses: dict
    backend: pdal.PdalBackend | None
    issues: tuple
    max_threads: int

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
    def inputs_ready(self):
        return self.terrain.ready and set(self.analyses) == set(EXPERIMENTS)

    def require_ready(self):
        if not self.inputs_ready or self.backend is None or not self.backend.report["pipeline_validated"]:
            raise ValueError("09B indisponível. " + " | ".join(self.issues))

    def budget(self):
        host = resource_snapshot(self.paths.root)
        rows = []
        for name, analysis in self.analyses.items():
            n = analysis.manifest["result"]["context"]
            source = self.terrain.sources[name]["dense"]
            rows.append(dict(experiment_id=name, context_points=n, class_bytes=source["point_count"],
                             temporary_array_bytes=n * (pdal.POINT_DTYPE.itemsize + 9),
                             temporary_local_selection_max_bytes=n * pdal.POINT_DTYPE.itemsize,
                             estimated_peak_bytes=(768 << 20) + n * 220 + source["bytes"],
                             ram_available_bytes=host["ram_available_bytes"], disk_free_bytes=host["disk_free_bytes"]))
        return pd.DataFrame(rows)


def plan_classification(root=None, *, environment="pdal-test", max_threads=8, conda=None):
    """Audit the official products and run a small in-memory PDAL probe."""
    if type(max_threads) is not int or max_threads < 1:
        raise ValueError("MAX_THREADS precisa ser um inteiro positivo.")
    upstream = plan_characterization(root)
    issues, analyses, backend = list(upstream.blockers), {}, None
    if upstream.ready:
        for name in EXPERIMENTS:
            try:
                analysis = load_analysis(upstream, name)
                if analysis is None or analysis.manifest["result"]["context"] <= 0:
                    raise ValueError("caracterização válida e com pontos no contexto indisponível")
                analyses[name] = analysis
            except (OSError, ValueError, KeyError, TypeError) as failure:
                issues.append(f"09A {name} · {failure}")
    try:
        backend = pdal.inspect_pdal(environment, conda)
    except (RuntimeError, OSError, ValueError) as failure:
        issues.append(str(failure))
    return ClassificationPlan(upstream, analyses, backend, tuple(issues), max_threads)


def experiments_for(mode, requested=None):
    if mode not in MODES:
        raise ValueError("Selecione um modo documentado da 09B.")
    allowed = PILOT_EXPERIMENTS if mode in {"pilot", "review_pilot"} else EXPERIMENTS
    names = allowed if requested is None else tuple(requested)
    if not names or len(set(names)) != len(names) or not set(names) <= set(allowed):
        raise ValueError(f"Configurações permitidas em {mode} · {', '.join(allowed)}.")
    return names


def _method(candidate=None):
    method = dict(engine_sha256=file_record(Path(pdal.__file__))["sha256"],
                  analysis_sha256=file_record(Path(__file__))["sha256"], numpy=np.__version__,
                  scipy=scipy.__version__, alert_drop_metres=ALERT_DROP_METRES,
                  technical_return=dict(ReturnNumber=1, NumberOfReturns=1, Classification=0),
                  point_order="full native PLY order, restored by OriginalIndex")
    if candidate in LOCAL_TOLERANCES:
        method["local_lower_filter"] = dict(
            tolerance_metres=LOCAL_TOLERANCES[candidate], radius_cells=LOCAL_RADIUS,
            minimum_cell_points=LOCAL_MIN_POINTS, minimum_neighbors=LOCAL_MIN_NEIGHBORS,
            reference="neighbor P10 median, lowered by the smallest opposed P50 pair maximum",
            support="both sides of each axis, at least one opposed pair, P10/P50 medians within tolerance",
            exclusion="reference minus original Z strictly exceeds tolerance before ELM and SMRF",
            class_code=LOCAL_NOISE,
        )
    return method


def _method_matches(candidate, recorded, *, expected=None):
    expected = _method(candidate) if expected is None else expected
    return recorded == expected or (
        candidate in ("A", "B", "C", "D") and recorded == (expected | HISTORICAL_METHOD_HASHES)
    )


def _request(plan, name, candidate):
    labels = LABELS if candidate in LOCAL_TOLERANCES else BASE_LABELS
    return dict(stage="09b_classification", experiment_id=name, candidate=candidate,
                source=plan.terrain.sources[name], upstream=plan.terrain.upstream,
                characterization=analysis_reference(plan.terrain, plan.analyses[name]),
                grid=plan.terrain.grid_record(), pipeline=CANDIDATES[candidate],
                pdal=plan.backend.signature, method=_method(candidate), classes={str(k): v for k, v in labels.items()})


def _current_path(plan, name, candidate):
    return plan.data / name / candidate / "current.json"


def load_classification(plan, name, candidate):
    """Verify a classification against the active sources and scientific method."""
    if name not in EXPERIMENTS or candidate not in CANDIDATES:
        raise ValueError("Configuração ou combinação de classificação inválida.")
    pointer = _current_path(plan, name, candidate)
    if name not in plan.analyses or plan.backend is None or not pointer.is_file():
        return None
    reference = _check_reference(plan.paths, read_json(pointer))
    if reference.parent.parent != pointer.parent:
        raise ValueError("Manifesto de classificação fora da combinação e configuração registradas.")
    run = _artifact(reference.parent, verify=False)
    recorded = {k: v for k, v in run.manifest["request"].items() if k != "attempt"}
    expected = _request(plan, name, candidate)
    if not _method_matches(candidate, recorded.pop("method", None), expected=expected.pop("method")) or recorded != expected:
        return None
    return _artifact(reference.parent)


def _prepare(plan, name, work):
    grid, analysis = plan.terrain.grid, plan.analyses[name]
    arrays = load_arrays(analysis)
    path, source, keep = input_cloud(plan.terrain, name)
    start = path.stat()
    count = analysis.manifest["result"]["context"]
    points = np.lib.format.open_memmap(work / "points.npy", mode="w+", dtype=pdal.POINT_DTYPE, shape=(count,))
    context = np.empty(count, dtype=np.int32)
    main = np.full(count, -1, dtype=np.int32)
    cursor = 0
    for block in terrain.iter_filtered_blocks(path, source, keep, plan.terrain.settings.block_size):
        xyz = block.xyz
        rows, keys = grid.point_cells(xyz[:, :2], arrays["context_area"])
        in_main, main_keys = grid.point_cells(xyz[rows, :2], arrays["main_area"], grid.main)
        stop = cursor + len(rows)
        points[cursor:stop] = pdal.point_records(xyz[rows], block.indices[rows])
        context[cursor:stop] = keys
        main[cursor + in_main] = main_keys
        cursor = stop
    end = path.stat()
    if (start.st_ino, start.st_size, start.st_mtime_ns) != (end.st_ino, end.st_size, end.st_mtime_ns):
        raise ValueError(f"O PLY de {name} mudou durante a leitura.")
    if (cursor != count or not np.array_equal(np.bincount(context, minlength=grid.size), arrays["count"])
            or not np.array_equal(np.bincount(main[main >= 0], minlength=grid.size), arrays["main_count"])):
        raise ValueError(f"A seleção espacial de {name} não reproduziu as contagens vigentes da 09A.")
    points.flush()
    return points, context, main, keep, arrays


def native_labels(keep, original, classes, *, processed_classes=PDAL_CLASSES):
    """Represent every native vertex and distinguish SOR rejection from spatial exclusion."""
    if (classes.dtype != np.uint8 or original.dtype.kind not in "ui" or len(original) != len(classes)
            or not np.isin(classes, processed_classes).all() or np.any(original < 0)
            or np.any(original >= len(keep)) or not keep[original].all()
            or np.any(original[1:] <= original[:-1])):
        raise ValueError("Classificação incompatível com os índices originais ou a máscara 08H.")
    result = np.where(keep, np.uint8(0), np.uint8(255))
    result[original] = classes
    return result


def _heights(z, bin_metres):
    if not len(z):
        return None, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    q = np.percentile(z, QUANTILES)
    result = dict(zip(("min", "p0_1", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "p99_9", "max"),
                      q.tolist(), strict=True))
    result["mad"] = float(np.median(np.abs(z - q[5])))
    bins, counts = np.unique(np.floor(z / bin_metres).astype(np.int64), return_counts=True)
    return result, bins, counts


def _coverage(grid, counts, ground, area, max_threads):
    _, _, x, y = grid.cells()
    xy = np.column_stack((x, y))
    occupied, populated, supported = area > 0, counts > 0, ground > 0
    distance = np.full(grid.size, np.nan)
    if supported.any():
        distance[occupied], _ = cKDTree(xy[supported]).query(xy[occupied], workers=max_threads)
    gaps, n_gaps = label((occupied & ~supported).reshape(grid.shape))
    gap_area = np.bincount(gaps.ravel(), weights=area)
    percentiles = np.percentile(distance[occupied], [50, 90, 100]).tolist() if supported.any() else None
    hull = float(shapely.multipoints(xy[supported]).convex_hull.area) if supported.any() else 0.0
    result = dict(area_m2=float(area.sum()), ground_density_m2=float(ground.sum() / area.sum()),
                  sampled_cells=int(populated.sum()), ground_cells=int(supported.sum()),
                  ground_area_fraction=float(area[supported].sum() / area.sum()),
                  observed_ground_area_fraction=float(area[supported].sum() / area[populated].sum())
                  if populated.any() else 0.0,
                  ground_cell_hull_area_m2=hull, gap_components=n_gaps,
                  largest_gap_m2=float(gap_area[1:].max(initial=0)), distance_p50_p90_max_m=percentiles)
    with np.errstate(invalid="ignore", divide="ignore"):
        density = ground / area
    return result, dict(distance=distance, gaps=gaps.ravel(), density=density)


def classification_metrics(grid, points, context, main, classes, arrays, *, bin_metres, max_threads,
                           processed_classes=PDAL_CLASSES):
    """Measure the exact classes and spatial support for each study polygon."""
    result, layers = {}, {}
    below_band = np.where(arrays["lower_separated_points"] > 0, arrays["band_z_min"], np.nan)
    local_p10 = arrays["z_p10"] - arrays["local5_delta_p10"]
    low = (classes == 2) & ((points["Z"] < below_band[context])
                            | ((arrays["local5_neighbors"][context] >= 3)
                               & (points["Z"] < local_p10[context] - ALERT_DROP_METRES)))
    for region, keys, count_key in (("context", context, "count"), ("main", main, "main_count")):
        included = keys >= 0
        total = int(included.sum())
        region_counts = arrays[count_key]
        statistics, grids = {}, {}
        for code in processed_classes:
            take = included & (classes == code)
            heights, bins, frequency = _heights(points["Z"][take], bin_metres)
            n = int(take.sum())
            statistics[str(code)] = {"points": n, "fraction": n / total if total else None, "heights": heights}
            grids[code] = np.bincount(keys[take], minlength=grid.size)
            layers[f"{region}_class_{code}"] = grids[code]
            layers[f"{region}_bins_{code}"] = bins
            layers[f"{region}_frequency_{code}"] = frequency
        coverage, coverage_grids = _coverage(grid, region_counts, grids[2], arrays[f"{region}_area"], max_threads)
        for name, values in coverage_grids.items():
            layers[f"{region}_{name}"] = values
        suspect = np.bincount(keys[low & included], minlength=grid.size)
        layers[f"{region}_lower_alert"] = suspect
        result[region] = dict(total=total, unprocessed=total - sum(entry["points"] for entry in statistics.values()),
                              classes=statistics, coverage=coverage, lower_alert_points=int(suspect.sum()),
                              lower_alert_cells=int(np.count_nonzero(suspect)))
    return result, layers


def local_reference(grid, arrays, tolerance):
    """Build a conservative, spatially supported height reference from the 09A summaries."""
    if grid.cell != 1.0 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("O tratamento local requer a grade de 1 m e uma tolerância positiva.")
    p10, p50 = arrays["z_p10"], arrays["z_p50"]
    supported = (arrays["count"] >= LOCAL_MIN_POINTS) & np.isfinite(p10) & np.isfinite(p50)
    radius = LOCAL_RADIUS
    offsets = [(dx, dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
               if (dx, dy) != (0, 0)]
    neighbors_p10 = terrain._offset_stack(np.where(supported, p10, np.nan), grid.shape, offsets, radius)
    neighbors_p50 = terrain._offset_stack(np.where(supported, p50, np.nan), grid.shape, offsets, radius)
    median_p10 = terrain._row_quantile(neighbors_p10, 0.5)
    median_p50 = terrain._row_quantile(neighbors_p50, 0.5)
    valid = np.isfinite(neighbors_p10)
    count = valid.sum(axis=1)
    dx, dy = np.asarray(offsets).T
    surrounding = ((arrays["count"] > 0) & (count >= LOCAL_MIN_NEIGHBORS)
                   & valid[:, dx < 0].any(axis=1) & valid[:, dx > 0].any(axis=1)
                   & valid[:, dy < 0].any(axis=1) & valid[:, dy > 0].any(axis=1))
    # Row-major offsets reverse into diametrically opposed cells. Give a lower
    # surface the benefit of the doubt when both cell medians support it.
    half = len(offsets) // 2
    ceilings = np.maximum(neighbors_p50[:, :half], neighbors_p50[:, :half - 1:-1])
    pair_limit = np.where(np.isfinite(ceilings), ceilings, np.inf).min(axis=1)
    surrounding &= np.isfinite(pair_limit)
    ambiguous = surrounding & (median_p50 - median_p10 > tolerance)
    reference = np.where(surrounding & ~ambiguous, np.minimum(median_p10, pair_limit), np.nan)
    return dict(local_reference_m=reference, local_median_p10_m=median_p10, local_median_p50_m=median_p50,
                local_pair_limit_m=np.where(np.isfinite(pair_limit), pair_limit, np.nan),
                local_neighbors=count, local_reference_ambiguous=ambiguous)


def _local_selection(grid, points, context, arrays, tolerance, input_path, filtered_path):
    """Flag low records and transfer the remaining native-indexed points in bounded blocks."""
    layers = local_reference(grid, arrays, tolerance)
    reference = layers["local_reference_m"][context]
    rejected = reference - points["Z"] > tolerance
    n_kept = len(points) - int(rejected.sum())
    if n_kept == 0:
        raise ValueError("O tratamento local deixou o SMRF sem pontos elegíveis.")
    if n_kept < len(points):
        selected = np.lib.format.open_memmap(filtered_path, mode="w+", dtype=points.dtype, shape=(n_kept,))
        cursor = 0
        for start in range(0, len(points), pdal.BLOCK_SIZE):
            block = slice(start, start + pdal.BLOCK_SIZE)
            retained = points[block][~rejected[block]]
            selected[cursor:cursor + len(retained)] = retained
            cursor += len(retained)
        selected.flush()
        input_path = filtered_path
    return input_path, rejected, layers


def _run_pdal(plan, work, request, prepared):
    points, context, main, _, arrays = prepared
    input_path = work / "points.npy"
    spec = request["method"].get("local_lower_filter")
    complement, layers = {}, {}
    with TemporaryDirectory(prefix=".pdal-", dir=work) as folder:
        filtered_path = Path(folder) / "eligible.npy"
        classes_path = Path(folder) / "classes.npy"
        if spec is not None:
            started = perf_counter()
            with monitor_analysis_memory() as memory:
                input_path, rejected, layers = _local_selection(
                    plan.terrain.grid, points, context, arrays, spec["tolerance_metres"], input_path, filtered_path,
                )
                available = np.isfinite(layers["local_reference_m"])[context]
                ambiguity = layers["local_reference_ambiguous"][context]
                main_points = main >= 0
                n_excluded = int(rejected.sum())
                complement = dict(
                    excluded_points=n_excluded, excluded_main_points=int((rejected & main_points).sum()),
                    supported_points=int(available.sum()), supported_main_points=int((available & main_points).sum()),
                    ambiguous_points=int(ambiguity.sum()), ambiguous_main_points=int((ambiguity & main_points).sum()),
                )
            n_expected = len(points) - n_excluded
            complement.update(elapsed_seconds=perf_counter() - started, **memory)
        else:
            n_expected = len(points)
        worker = plan.backend.classify(input_path, classes_path, request["pipeline"])
        classes = np.load(classes_path, allow_pickle=False)
        if (worker.get("point_identity_verified") is not True or worker["points"] != n_expected
                or classes.dtype != np.uint8 or classes.shape != (n_expected,) or not np.isin(classes, PDAL_CLASSES).all()):
            raise ValueError("A identidade dos pontos não foi comprovada pelo processo PDAL.")
    if spec is not None:
        merged = np.full(len(points), LOCAL_NOISE, dtype=np.uint8)
        merged[~rejected] = classes
        classes = merged
    return classes, worker, complement, layers


def _log(plan, name, candidate, fields):
    directory = plan.diagnostics / "logs" / name / candidate
    with locked_update(plan.paths, directory / ".update") as update:
        record = dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(), **fields)
        _write_pointer(update, directory / f"{identity(record)}.json", record)


def classify_experiments(plan, experiments, candidates=("A", "B", "C", "D"), *, rerun=False,
                         continue_on_error=False, progress=print):
    """Process one context at a time, reusing one prepared input across its candidates."""
    plan.require_ready()
    names, candidates = experiments_for("production", experiments), tuple(candidates)
    if not candidates or not set(candidates) <= CANDIDATES.keys() or len(set(candidates)) != len(candidates):
        raise ValueError("Selecione combinações PDAL distintas entre A e F.")
    runs, failures = {}, {}
    with locked_update(plan.paths, plan.data / ".classification-update"):
        for name in names:
            with TemporaryDirectory(prefix=".input-", dir=plan.data) as folder:
                work, prepared = Path(folder), None
                for candidate in candidates:
                    try:
                        if progress:
                            progress(f"09B · {name} / {candidate}")
                        run = None if rerun else load_classification(plan, name, candidate)
                        reused = run is not None
                        if run is None:
                            if prepared is None:
                                started = perf_counter()
                                with monitor_analysis_memory() as preparation_memory:
                                    prepared = _prepare(plan, name, work)
                                preparation = {"elapsed_seconds": perf_counter() - started, **preparation_memory}
                            run = _classify(plan, name, candidate, work, prepared, preparation, rerun)
                        runs[name, candidate] = run
                        _log(plan, name, candidate, dict(state="classified", id=run.id, reused=reused))
                    except (OSError, RuntimeError, ValueError, KeyError, MemoryError) as failure:
                        failures[name, candidate] = str(failure)
                        _log(plan, name, candidate, dict(state="failed", issue=str(failure)))
                        if not continue_on_error or isinstance(failure, MemoryError):
                            raise
                        if progress:
                            progress(f"{name} / {candidate} · {failure}")
    return runs, failures


def _classify(plan, name, candidate, work, prepared, preparation, rerun):
    pointer = _current_path(plan, name, candidate)
    request = _request(plan, name, candidate)
    if rerun:
        request["attempt"] = uuid4().hex
    points, context, main, keep, arrays = prepared
    if load_analysis(plan.terrain, name).id != plan.analyses[name].id:
        raise ValueError(f"A caracterização de {name} mudou desde o planejamento.")

    def build(directory, _):
        started = perf_counter()
        classes, worker, complement, reference_layers = _run_pdal(plan, work, request, prepared)
        codes = PROCESSED_CLASSES if complement else PDAL_CLASSES
        labels = LABELS if complement else BASE_LABELS
        with monitor_analysis_memory() as metrics_memory:
            full = native_labels(keep, points["OriginalIndex"], classes, processed_classes=codes)
            counts = np.bincount(full, minlength=256)
            if counts.sum() != len(keep) or counts[255] != (~keep).sum() or counts[0] != keep.sum() - len(classes):
                raise ValueError("A quantidade de pontos por classe é incompatível com a máscara 08H.")
            np.save(directory / CLASS_FILE, full, allow_pickle=False)
            diagnostics, layers = classification_metrics(
                plan.terrain.grid, points, context, main, classes, arrays,
                bin_metres=plan.terrain.settings.vertical_bin_metres, max_threads=plan.max_threads,
                processed_classes=codes,
            )
            np.savez_compressed(directory / GRID_FILE, **layers, **reference_layers)
        return dict(counts={str(code): int(counts[code]) for code in labels}, regions=diagnostics,
                    pdal_audit={"environment": plan.backend.environment, **plan.backend.report},
                    worker=worker, preparation=preparation, classification_elapsed_seconds=perf_counter() - started,
                    analysis_memory=metrics_memory,
                    output_bytes=sum(item.stat().st_size for item in directory.iterdir())) | (
                        {"complement": complement} if complement else {}
                    )

    run = _publish_artifact(pointer.parent, request, build)
    with locked_update(plan.paths, pointer.parent / ".update") as update:
        _write_pointer(update, pointer, analysis_reference(plan.terrain, run))
    return run


def iter_ground_points(terrain_plan, name, *, product=None):
    """Stream original indices, coordinates and attributes for class 2 in native order."""
    chosen = (ProductCatalog(terrain_plan.paths.root).resolve(name, "ground_classification", physical=True)
              if product is None else product)
    path, source, keep = input_cloud(terrain_plan, name)
    classes = np.load(chosen, mmap_mode="r", allow_pickle=False)
    if classes.shape != keep.shape or classes.dtype != np.uint8 or not np.array_equal(classes == 255, ~keep):
        raise ValueError("O vetor de classificação diverge da máscara 08H.")
    yield from terrain.iter_filtered_blocks(path, source, classes == 2, terrain_plan.settings.block_size)


def export_ground_ply(plan, name, run, destination):
    """Export original vertex records for class 2 to a new optional diagnostic PLY."""
    if run.manifest["request"]["source"] != plan.terrain.sources[name]:
        raise ValueError("Classificação incompatível com a configuração solicitada.")
    _artifact(run.directory)
    path, source, keep = input_cloud(plan.terrain, name)
    classes = np.load(run.directory / CLASS_FILE, mmap_mode="r", allow_pickle=False)
    if classes.shape != keep.shape or classes.dtype != np.uint8 or not np.array_equal(classes == 255, ~keep):
        raise ValueError("A exportação precisa da classificação e da máscara compatíveis.")
    return masks.export_selection(path, source, classes == 2, destination)
