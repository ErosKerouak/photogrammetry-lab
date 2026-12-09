"""Stage 08H planning, immutable checkpoints, review and publication."""

from __future__ import annotations

import csv
import gzip
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import scipy
import shapely

from . import diagnosticos_filtragem as diagnostics
from . import produtos_filtragem as products
from . import reconstrucao_densa as dense
from . import reconstrucoes_experimentais as experiments
from . import vizinhos_nuvens as neighbors
from .analise_densa import VIEW_COUNTS, building_outlines, read_dense_ply
from .dados_selecao import load_vertices
from .latex_utils import save_variable_as_tex
from .paths import ProjectPaths, find_repository_root, module_path
from .proveniencia_armazenamento import checkpoint_source_hash
from .publicacao import AmbiguousPublication, ArticlePublisher, article_files, report_outputs, select_publication
from .reconstrucao_sfm import _file_record, _lock, _products, _read_json, _sha256, _write_json, verify_products
from .reconstrucao_telhados import identity
from .revisao_sfm import APPROVED, STATES, latest_decision, read_decision, review_identity
from .vizinhos_nuvens import FilterRule, candidate_rules

FILTERING = Path("data/processed/08_sfm/filtering")
MANIFEST = "manifest.json"
EXPECTED = tuple(f"C{i:02}" for i in range(1, 9))
PILOT_EXPERIMENTS = ("C01", "C02", "C08")
BUILDING_REFERENCES = "data/results/07_intersecao_fotogrametrica/07d_reference_solutions.csv"
BUILDING_VERTICES = "data/processed/06_selecao_edificacoes/vertices_referencia.csv"
ID_PATTERN = r"[0-9a-f]{64}"
GIB = 2**30


@dataclass(frozen=True)
class FilteringSettings:
    max_threads: int = 8
    query_block_size: int = 100_000
    reserve_ram_gib: float = 1.
    reserve_disk_gib: float = 2.
    sample_size: int = 8000

    def __post_init__(self):
        for value in (self.max_threads, self.query_block_size, self.sample_size):
            if type(value) is not int or value <= 0:
                raise ValueError("Informe números inteiros positivos para a equipe, o bloco e a amostra.")
        for value in (self.reserve_ram_gib, self.reserve_disk_gib):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Reserva de RAM ou disco inválida.")


@dataclass(frozen=True)
class FilteringPlan:
    root: Path
    publication: dict
    sources: dict
    region: object
    context: object
    outlines: dict
    geometry_references: tuple
    cell_metres: float
    settings: FilteringSettings

    @property
    def base(self):
        return self.root / FILTERING

    @property
    def report_runs(self):
        return ProjectPaths(self.root).diagnostic_stage("08_sfm/filtering") / "runs"

    @property
    def geometry(self):
        return dict(main_wkt=self.region.wkt, context_wkt=self.context.wkt, cell_metres=self.cell_metres,
                    grid_origin_m=[0., 0.], building_wkt={name: p.wkt for name, p in self.outlines.items()},
                    building_edges_metres=diagnostics.EDGE_METRES)

    def inventory(self):
        return pd.DataFrame(self.sources.values()).drop(columns=["references"])


def _current_approval(paths, manifests, stage):
    path, record = latest_decision(paths[stage], manifests[stage], stage)
    if path != paths.get(f"{stage}_visual") or record["status"] not in APPROVED:
        raise ValueError(f"A aprovação {stage} atual difere da consolidação 08G.")
    return record["status"]


def _source_approval(paths, manifests, adopted, policy_sources):
    if not adopted:
        _current_approval(paths, manifests, "sparse")
        return _current_approval(paths, manifests, "dense")
    run = SimpleNamespace(directory=paths["dense"].parent, review_id=manifests["dense"]["review_id"])
    _, approval_id, approval = dense._decisions(run, "visual")
    _, production_id, _ = dense._decisions(run, "production")
    if (approval_id != paths["dense_visual"].stem or not approval["useful"]
            or production_id != Path(policy_sources["production"]["path"]).stem):
        raise ValueError("A decisão vigente sobre a C01 diverge da política consolidada pela 08G.")
    return "approved"


def _source_08g(root, row, status, references, policy_sources, reconstruction_policy, inventory):
    paths = {name: experiments._verify_reference(root, ref) for name, ref in references.items()}
    manifests = {name: _read_json(paths[name]) for name in ("sparse", "conversion", "native", "dense")}
    sparse, conversion, native, analysis = (manifests[name] for name in ("sparse", "conversion", "native", "dense"))
    configuration = dict(experiment_id=row.experiment_id, configuration_id=row.configuration_id,
                         images=row.images.split(), source_selection_status=row.selection_status)
    if (
        not all(item["configuration"] == configuration for item in manifests.values())
        or row.n_images != len(configuration["images"]) or not 2 <= row.n_images <= 6
        or not all(status[name] is True for name in (
            "experiment_completed", "common_policy_verified", "dense_visually_approved", "camera_geometry_preserved",
        ))
        or (sparse["execution_id"], conversion["execution_id"], native["execution_id"], analysis["analysis_id"])
        != (status["sparse_id"], status["conversion_id"], status["dense_id"], status["analysis_id"])
        or analysis["execution_id"] != native["execution_id"]
        or analysis["processing_manifest_sha256"] != references["native"]["sha256"]
        or status["dense_review_id"] != analysis["review_id"]
        or conversion["upstream"]["sparse_manifest_sha256"] != references["sparse"]["sha256"]
        or conversion["upstream"]["approved_review_id"] != sparse["review_id"]
        or native["upstream"]["sparse"]["manifest_sha256"] != references["sparse"]["sha256"]
        or native["upstream"]["conversion"]["manifest_sha256"] != references["conversion"]["sha256"]
        or not all(native.get(name) is True for name in ("eop_fixed", "iop_fixed"))
        or native.get("coordinate_normalization") is not False or native.get("world_coordinates_unit") != "metre"
    ):
        raise ValueError(f"Linhagem ou geometria inválida na publicação {row.experiment_id}.")
    if status["adopted_08f"] and references["dense_visual"] != policy_sources["approval"]:
        raise ValueError("A decisão adotada pela 08G precisa corresponder à aprovação da 08F.")
    visual_status = _source_approval(paths, manifests, status["adopted_08f"], policy_sources)
    if visual_status != status["dense_visual_status"]:
        raise ValueError("O estado visual diverge do registro de prontidão da 08G.")
    ply = paths["native"].parent / dense.PLY
    source = dict(path=ply.relative_to(root).as_posix(), **native["products"][dense.PLY])
    entry = inventory.loc[(inventory.experiment_id == row.experiment_id) & (inventory.path == source["path"])
                          & (inventory.stage == "native"), ["bytes", "sha256"]]
    if (entry.to_dict("records") != [native["products"][dense.PLY]]
            or analysis["native_products"][dense.PLY] != native["products"][dense.PLY]):
        raise ValueError(f"PLY sem vínculo único com os produtos da 08G. {ply}")
    count, fields = products.ply_layout(ply)
    if (count < 1 or count != analysis["statistics"]["dense_points"] or "view_indices" not in fields
            or any(fields.get(axis) != "<f4" for axis in ("x", "y", "z"))):
        raise ValueError(f"Contagem ou atributos obrigatórios divergentes. {ply}")
    source |= dict(
        experiment_id=row.experiment_id, configuration_id=row.configuration_id, images=configuration["images"],
        n_images=len(configuration["images"]), selection_status=row.selection_status, point_count=count, fields=fields,
        sparse_id=sparse["execution_id"], conversion_id=conversion["execution_id"], dense_id=native["execution_id"],
        dense_analysis_id=analysis["analysis_id"], reconstruction_policy_id=reconstruction_policy,
        dense_review_id=analysis["review_id"], dense_visual_status=visual_status, adopted_08f=status["adopted_08f"],
        references=references,
    )
    products.check_source(ply, source)
    return source


def _outlines(root, preparation):
    references = []
    for name in (BUILDING_REFERENCES, BUILDING_VERTICES):
        path = root / name
        ref = experiments._reference(root, path)
        if ref["sha256"] != preparation["input_sha256"][name]:
            raise ValueError("Os contornos precisam corresponder à geometria publicada na 08C.")
        references.append(ref)
    positions = pd.read_csv(root / BUILDING_REFERENCES)
    geometry = building_outlines(SimpleNamespace(
        references=positions.loc[positions.reference_valid],
        vertices=load_vertices(root / BUILDING_VERTICES),
    ))
    if len(geometry) != 5 or any(p.is_empty or p.area <= 0 or not p.is_valid for p in geometry.values()):
        raise ValueError("Esperados cinco contornos válidos da etapa 07 para diagnóstico.")
    return geometry, tuple(references)


def plan_filtering(root=None, *, execution_08g=None, cell_metres=1., settings=FilteringSettings()):
    """Audit the official PLYs and their lineage without building spatial trees."""
    root = find_repository_root(root)
    if execution_08g is None:
        publication = experiments.select_consolidation(root, require_complete=True)
        if publication is None:
            raise ValueError("A publicação da 08G precisa estar completa para planejar a 08H.")
    else:
        publication = experiments.load_consolidation(root, execution_08g, verify_sources=False)
    manifest = publication.manifest
    ready = manifest["readiness"]
    if (ready["inputs_ready_for_08h"] is not True or tuple(ready["completed_ids"]) != EXPECTED
            or ready["expected_experiments"] != len(EXPECTED) or ready["completed_experiments"] != len(EXPECTED)
            or ready["failed_experiments"] or ready["pending_experiments"]
            or not all(ready[key] is True for key in ("all_cameras_preserved", "all_experiments_independent",
                                                      "common_production_policy_verified"))):
        raise ValueError("A publicação selecionada da 08G precisa estar completa e pronta para a 08H.")
    request, spatial = manifest["request"], manifest["spatial_support"]
    if (not math.isfinite(cell_metres) or cell_metres <= 0 or cell_metres != request["cell_metres"]
            or cell_metres != spatial["cell_metres"]
            or request["grid_origin_m"] != [0., 0.] or spatial["grid_origin_m"] != [0., 0.]):
        raise ValueError("Use a origem e o lado de célula publicados na 08G.")
    upstream = {name: experiments._verify_reference(root, ref) for name, ref in request["planning_sources"].items()}
    policy = {name: experiments._verify_reference(root, ref) for name, ref in request["policy_sources"].items()}
    reconstruction_policy = manifest["resolution_policy"]["policy_id"]
    if policy["production"].stem != reconstruction_policy or identity(_read_json(policy["production"])) != reconstruction_policy:
        raise ValueError("A política de reconstrução diverge da aprovação publicada.")
    region, context = shapely.from_wkt([spatial["main_wkt"], spatial["context_wkt"]])
    if any(p.is_empty or p.area <= 0 or not p.is_valid for p in (region, context)) or not context.covers(region):
        raise ValueError("Regiões espaciais publicadas inválidas.")
    preparation = _read_json(upstream["08c_preparation_manifest.json"])
    outlines, geometry_references = _outlines(root, preparation)
    rows = publication.table("experiment_inventory").sort_values("experiment_id")
    statuses = {row["experiment_id"]: row for row in request["status"]}
    references = request["publications"]
    if tuple(rows.experiment_id) != EXPECTED or set(statuses) != set(EXPECTED) or set(references) != set(EXPECTED):
        raise ValueError("Inventário 08G incompatível com C01–C08.")
    inventory = publication.table("product_inventory")
    sources = {row.experiment_id: _source_08g(
        root, row, statuses[row.experiment_id], references[row.experiment_id], request["policy_sources"],
        reconstruction_policy, inventory,
    ) for row in rows.itertuples()}
    for key in ("path", "sha256", "configuration_id", "sparse_id", "conversion_id", "dense_id"):
        if len({source[key] for source in sources.values()}) != len(sources):
            raise ValueError(f"As reconstruções precisam ser independentes. Identidade repetida: {key}.")
    ref = experiments._reference(root, publication.directory / experiments.MANIFEST)
    main = publication.table("coverage_summary").loc[lambda table: table.region.eq("main")].set_index("experiment_id")
    heights = publication.table("dense_summary").set_index("experiment_id")
    for name, source in sources.items():
        density = float(main.at[name, "density_per_m2"])
        source["main_density_per_m2"] = density
        source["nominal_plan_spacing_m"] = 1. / math.sqrt(density) if density > 0 else None
        source["z_p05_m"] = float(heights.at[name, "z_p05_m"])
        source["z_p95_m"] = float(heights.at[name, "z_p95_m"])
    return FilteringPlan(root, ref, sources, region, context, outlines, geometry_references, cell_metres, settings)


def _selections(plan, requested):
    names = tuple(plan.sources if requested is None else requested)
    if not names or len(names) != len(set(names)) or not set(names) <= plan.sources.keys():
        raise ValueError("Selecione configurações distintas da publicação 08G.")
    return names


def _check_plan(plan):
    upstream = _read_json(experiments._verify_reference(plan.root, plan.publication))["request"]
    for ref in plan.geometry_references:
        experiments._verify_reference(plan.root, ref)
    for ref in (*upstream["planning_sources"].values(), *upstream["policy_sources"].values()):
        experiments._verify_reference(plan.root, ref)
    for source in plan.sources.values():
        paths = {name: experiments._verify_reference(plan.root, ref) for name, ref in source["references"].items()}
        manifests = {name: _read_json(paths[name]) for name in ("sparse", "dense")}
        if (_source_approval(paths, manifests, source["adopted_08f"], upstream["policy_sources"])
                != source["dense_visual_status"]):
            raise ValueError("As aprovações da 08G mudaram desde o planejamento.")


def resource_plan(plan, spec=neighbors.NeighborSpec(), *, export=False):
    """Conservative byte estimates. Observed RSS and timings are recorded during processing."""
    host = dense.resource_snapshot(plan.root)
    rows = []
    for name, source in plan.sources.items():
        n, ply_bytes = source["point_count"], source["bytes"]
        block = min(n, plan.settings.query_block_size)
        columns = [k for k in spec.columns.values() if k < n]
        stats_bytes = n * len(columns) * 8 + 4096
        query_bytes = block * (1 + max(columns, default=0)) * 32
        reserve_ram = math.ceil(plan.settings.reserve_ram_gib * GIB)
        reserve_disk = math.ceil(plan.settings.reserve_disk_gib * GIB)
        rows.append(dict(
            experiment_id=name, points=n, ply_bytes=ply_bytes, statistics_estimate_bytes=stats_bytes,
            mask_bytes=(n + 7) // 8, query_block_bytes_estimate=query_bytes,
            ram_required_estimate_bytes=(768 << 20) + n * 150 + ply_bytes + query_bytes + reserve_ram,
            disk_required_estimate_bytes=stats_bytes + (512 << 20) + reserve_disk + (ply_bytes if export else 0),
            **host,
        ))
    return pd.DataFrame(rows)


def _check_resources(plan, name, spec, *, export=False):
    row = resource_plan(plan, spec, export=export).set_index("experiment_id").loc[name]
    if row.disk_free_bytes < row.disk_required_estimate_bytes:
        raise experiments.ResourceShortage(f"Disco insuficiente para {name}. Necessários {int(row.disk_required_estimate_bytes)} B.")
    if pd.notna(row.ram_available_bytes) and row.ram_available_bytes < row.ram_required_estimate_bytes:
        raise experiments.ResourceShortage(f"RAM insuficiente para {name}. Necessários {int(row.ram_required_estimate_bytes)} B.")
    return dense._clean_json(row.to_dict())


def _utc():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Artifact:
    directory: Path
    manifest: dict
    reused: bool = False

    @property
    def path(self):
        return self.directory / MANIFEST

    @property
    def id(self):
        return self.manifest["execution_id"]

    @property
    def review_id(self):
        return self.manifest["review_id"]

    @property
    def figures(self):
        return tuple(self.directory / name for name in self.manifest["products"]
                     if name.startswith("figures/") and name.endswith(".png"))

    def table(self, name):
        return pd.read_csv(self.directory / f"{name}.csv")


def _artifact(directory, *, verify=True):
    path = directory / MANIFEST
    manifest = _read_json(path)
    if (path.is_symlink() or directory.is_symlink() or manifest["schema"] != 1
            or directory.name != manifest["execution_id"] or directory.name != identity(manifest["request"])
            or identity({k: v for k, v in manifest.items() if k != "review_id"}) != manifest["review_id"]):
        raise ValueError(f"Identidade inválida da execução 08H. {path}")
    if verify:
        verify_products(directory, manifest["products"])
    return Artifact(directory, manifest, verify)


def _publish_artifact(base, request, build):
    execution_id = identity(request)
    target = base / execution_id
    if target.exists():
        try:
            return _artifact(target)
        except (ValueError, OSError, KeyError, TypeError):
            target.rename(base / f".invalid-{execution_id}-{uuid4().hex}")
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".work-", dir=base) as folder:
        work = Path(folder)
        result = dense._clean_json(build(work, execution_id))
        record = dict(schema=1, execution_id=execution_id, created_at_utc=_utc(), request=request,
                      result=result, products=_products(work))
        verify_products(work, record["products"])
        record["review_id"] = identity(record)
        _write_json(work / MANIFEST, record)
        work.rename(target)
    return Artifact(target, record)


def _artifact_reference(plan, artifact):
    return experiments._reference(plan.root, artifact.path)


def _load_reference(plan, entry):
    path = experiments._verify_reference(plan.root, entry)
    if path.name != MANIFEST or not any(path.is_relative_to(base) for base in (plan.base, plan.report_runs)):
        raise ValueError("Referência de análise fora da 08H.")
    return _artifact(path.parent)


def _report_paths(plan, group):
    return (plan.report_runs / group, plan.base / group)


def _report_artifact(plan, group, execution_id):
    paths = [base / _validate_id(execution_id) for base in _report_paths(plan, group)
             if (base / execution_id / MANIFEST).is_file()]
    if len(paths) != 1:
        raise ValueError(f"Esperado um único registro {group} para {execution_id}.")
    return _artifact(paths[0])


def _publish_report(plan, group, request, build):
    current, legacy = _report_paths(plan, group)
    old = legacy / identity(request)
    if (old / MANIFEST).is_file():
        return _artifact(old)
    return _publish_artifact(current, request, build)


def _find_artifact(base, predicate, *, skip_invalid=False):
    directories = sorted((path for path in base.glob(f"*/{MANIFEST}") if re.fullmatch(ID_PATTERN, path.parent.name)),
                         key=lambda path: (path.stat().st_mtime_ns, path.parent.name), reverse=True)
    for path in directories:
        try:
            observed = _read_json(path)
            if predicate(observed):
                return _artifact(path.parent)
        except (ValueError, OSError, KeyError, TypeError):
            if not skip_invalid:
                raise
    return None


def _neighbor_request(source, spec):
    return dict(stage="neighbors", source={key: source[key] for key in ("experiment_id", "sha256", "point_count")},
                columns=spec.columns, scipy=scipy.__version__, numpy=np.__version__, engine=_sha256(Path(neighbors.__file__)))


def _neighborhood(plan, source, spec, read_cloud):
    request = _neighbor_request(source, spec)
    base = plan.base / "neighborhood_statistics" / source["experiment_id"]
    columns = {name: k for name, k in spec.columns.items() if k < source["point_count"]}
    # A checkpoint with additional columns answers the same exact queries.
    reusable = _find_artifact(base, lambda m: (
        {k: v for k, v in m["request"].items() if k != "columns"} ==
        {k: v for k, v in request.items() if k != "columns"} and
        m["request"]["columns"].items() >= request["columns"].items()
    ), skip_invalid=True)
    if reusable:
        return reusable

    def build(work, _):
        budget = _check_resources(plan, source["experiment_id"], spec)
        start = perf_counter()
        with dense.monitor_analysis_memory() as memory:
            cloud = read_cloud()
            read_seconds = perf_counter() - start
            arrays, timing = neighbors.neighbor_statistics(
                cloud.xyz, spec, block_size=plan.settings.query_block_size,
                workers=plan.settings.max_threads, directory=work,
            )
            del arrays
            products.check_source(plan.root / source["path"], source)
        _write_json(work / "columns.json", columns)
        return dict(columns=columns, read_seconds=read_seconds, budget=budget, **timing, **memory,
                    max_threads=plan.settings.max_threads, query_block_size=plan.settings.query_block_size)

    return _publish_artifact(base, request, build)


def _stat_arrays(artifact, n):
    columns = artifact.manifest["result"]["columns"]
    arrays = {name: np.load(artifact.directory / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in columns}
    if any(values.dtype != np.dtype("<f8") or values.shape != (n,) or not np.isfinite(values).all()
           for values in arrays.values()):
        raise ValueError("Estatística de vizinhança inválida.")
    return arrays


def _write_table(work, name, rows, *, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(work / f"{name}.csv", index=False)


def _distribution_tables(work, arrays):
    summaries = {name: neighbors.distance_summary(values) for name, values in arrays.items()}
    histograms = []
    for name, col in arrays.items():
        cap = float(np.percentile(col, 99))
        counts, edges = np.histogram(col, bins=48, range=(0., cap if cap > 0 else 1.))
        histograms.extend(dict(statistic=name, left=low, right=high, points=int(n))
                          for low, high, n in zip(edges[:-1], edges[1:], counts))
        summaries[name]["above_histogram"] = len(col) - int(counts.sum())
    _write_table(work, "neighbor_summary", (dict(statistic=k, **v) for k, v in summaries.items()),
                 columns=("statistic", "mean_m", "std_m", "median_m", "mad_m", "min_m", "max_m", "above_histogram"))
    _write_table(work, "neighbor_histogram", histograms, columns=("statistic", "left", "right", "points"))
    return summaries


def _candidate_diagnostics(work, spatial, arrays, summaries, rules, sample_size, *, official=None):
    sensitivity, coverage, heights, support = [], [], [], []
    with (gzip.open(work / "removal_grid.csv.gz", "wt", encoding="utf-8", newline="") as losses,
          gzip.open(work / "height_tails.csv.gz", "wt", encoding="utf-8", newline="") as tails):
        loss_writer, tail_writer = csv.writer(losses), csv.writer(tails)
        loss_writer.writerow(("candidate_id", "region", "i", "j", "original", "rejected"))
        tail_writer.writerow(("candidate_id", "tail", "i", "j", "original", "kept"))
        for rule in (None, *rules):
            candidate_id = "raw" if rule is None else rule.candidate_id
            if rule is None:
                keep = np.ones(len(spatial.cloud.xyz), dtype=bool)
                near, thresholds = np.zeros(len(keep), dtype=bool), {"status": "raw"}
            else:
                keep, near, thresholds = neighbors.evaluate_rule(arrays, rule, summaries)
                sensitivity.append(dict(candidate_id=candidate_id, **asdict(rule), **thresholds))
                if keep is None:
                    if official is not None:
                        raise ValueError(f"Limiar da política indisponível. {thresholds['status']}.")
                    continue
            regions, quantiles, views = spatial.evaluate(candidate_id, keep, near, loss_writer, tail_writer)
            coverage.extend(regions)
            heights.extend(quantiles)
            support.extend(views)
            if rule is not None:
                np.savez_compressed(work / f"samples-{candidate_id}.npz", **spatial.samples(keep, sample_size))
                if official is not None:
                    if not keep.any():
                        raise ValueError("A política produziu uma nuvem vazia.")
                    official["mask"] = products.write_keep_mask(work, keep, **official["binding"])
    for name, data in (("filter_candidates", sensitivity), ("coverage", coverage),
                       ("height_statistics", heights), ("view_support", support)):
        _write_table(work, name, data)
    tails = pd.read_csv(work / "height_tails.csv.gz")
    clusters = [dict(candidate_id=key, **row) for key, group in tails.groupby("candidate_id")
                for row in diagnostics.tail_clusters(group)]
    _write_table(work, "tail_clusters", clusters,
                 columns=("candidate_id", "tail", "cluster", "cells", "points", "min_i", "max_i", "min_j", "max_j"))


def _assessment(plan, name, rules, spec, *, policy=None, rerun=False):
    from . import visualizacao_filtragem as figures

    source = plan.sources[name]
    path = plan.root / source["path"]
    products.check_source(path, source)
    cloud = None

    def read_cloud():
        nonlocal cloud
        if cloud is None:
            cloud = read_dense_ply(path, source["n_images"])
            if (len(cloud.xyz) != source["point_count"] or not np.isfinite(cloud.xyz).all()
                    or cloud.views is None or np.any(VIEW_COUNTS[cloud.views] < 2)):
                raise ValueError("A nuvem não satisfaz o contrato de pontos finitos com suporte verificado da 08G.")
        return cloud

    stats = _neighborhood(plan, source, spec, read_cloud)
    group = "pilot_clouds" if policy is None else "production"
    request = dict(
        stage=group, publication=plan.publication, source=source, geometry=plan.geometry,
        neighborhood=_artifact_reference(plan, stats), rules=[asdict(rule) for rule in rules],
        samples=plan.settings.sample_size, diagnostics=_sha256(Path(diagnostics.__file__)),
        assessment_code=checkpoint_source_hash(module_path("filtragem_nuvens"), _sha256(Path(__file__))),
        attributes_code=_sha256(Path(products.__file__)),
        shapely=shapely.__version__, policy_id=policy["policy_id"] if policy else None,
    )
    if policy:
        request["figure_code"] = _sha256(Path(figures.__file__))
    if rerun:
        request["attempt"] = uuid4().hex

    def build(work, execution_id):
        budget = _check_resources(plan, name, spec)
        start = perf_counter()
        with dense.monitor_analysis_memory() as memory:
            values = _stat_arrays(stats, source["point_count"])
            summaries = _distribution_tables(work, values)
            spatial = diagnostics.SpatialDiagnostics(
                read_cloud(), plan.region, plan.context, plan.outlines, plan.cell_metres,
                source["n_images"], plan.settings.query_block_size,
            )
            main = next(zone for zone in spatial.zones if zone.name == "main")
            if not math.isclose(len(main.rows) / main.area, source["main_density_per_m2"], rel_tol=1e-10):
                raise ValueError("A densidade bruta na região principal diverge do inventário da 08G.")
            official = None if policy is None else dict(binding=dict(
                source=source, policy_id=policy["policy_id"], execution_id=execution_id,
            ))
            _candidate_diagnostics(work, spatial, values, summaries, rules, plan.settings.sample_size, official=official)
            extent = {axis: [float(low), float(high)] for axis, low, high in zip("xyz", spatial.minimum, spatial.maximum)}
            del spatial
            analysis_seconds = perf_counter() - start
            start = perf_counter()
            if official:
                with report_outputs(plan.root, "08h", work) as reports:
                    figures.write_spatial_figures(reports / "figures", plan, work, rules[0].candidate_id, name)
            figure_seconds = perf_counter() - start
            products.check_source(path, source)
        return dict(mask=official["mask"] if official else None, extent_m=extent, budget=budget,
                    neighborhood_reused=stats.reused, neighborhood_resources=stats.manifest["result"],
                    analysis_seconds=analysis_seconds, figure_seconds=figure_seconds, **memory)

    base = plan.base / group / name if policy is None else plan.base / group / policy["policy_id"] / name
    return _publish_artifact(base, request, build)


def _event(plan, group, name, status, **details):
    directory = plan.base / "events" / group / name
    directory.mkdir(parents=True, exist_ok=True)
    event = dict(experiment_id=name, status=status, utc=_utc(), publication=plan.publication, **details)
    temporary = directory / f".{uuid4().hex}.part"
    _write_json(temporary, event)
    temporary.replace(temporary.with_suffix(".json"))


def _run_group(plan, names, rules, spec, *, policy, continue_on_error, rerun, progress):
    results, failures = {}, []
    group = "pilot" if policy is None else policy["policy_id"]
    for name in names:
        if progress:
            progress(f"08H · {name} · {'piloto' if policy is None else 'produção'}")
        _event(plan, group, name, "running")
        try:
            run = _assessment(plan, name, rules, spec, policy=policy, rerun=rerun)
        except Exception as failure:
            row = dict(experiment_id=name, category=type(failure).__name__, message=str(failure))
            failures.append(row)
            _event(plan, group, name, "failed", category=row["category"], message=row["message"])
            if progress:
                progress(f"{name} · {row['message']}")
            if isinstance(failure, experiments.ResourceShortage) or not continue_on_error:
                break
        else:
            results[name] = run
            _event(plan, group, name, "completed", execution_id=run.id)
    return results, failures


SUMMARY_TABLES = ("filter_candidates", "coverage", "height_statistics", "view_support", "tail_clusters", "neighbor_summary")


def _combine_tables(runs, names=SUMMARY_TABLES):
    return {
        name: pd.concat([run.table(name).assign(experiment_id=key) for key, run in runs.items()], ignore_index=True)
        if runs else pd.DataFrame(columns=["experiment_id"])
        for name in names
    }


def _resource_table(runs):
    rows = []
    for name, run in runs.items():
        result = run.manifest["result"]
        neighbor = result["neighborhood_resources"]
        rows.append(dict(
            experiment_id=name, neighbor_reused=result["neighborhood_reused"], read_seconds=neighbor["read_seconds"],
            build_seconds=neighbor["build_seconds"], query_seconds=neighbor["query_seconds"],
            analysis_seconds=result["analysis_seconds"], figure_seconds=result["figure_seconds"],
            neighbor_peak_rss_bytes=neighbor["python_sampled_peak_rss_bytes"],
            analysis_peak_rss_bytes=result["python_sampled_peak_rss_bytes"],
            ram_available_bytes=result["budget"]["ram_available_bytes"],
            disk_free_bytes=result["budget"]["disk_free_bytes"],
            ram_required_estimate_bytes=result["budget"]["ram_required_estimate_bytes"],
            disk_required_estimate_bytes=result["budget"]["disk_required_estimate_bytes"],
        ))
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["experiment_id"])


def run_pilot(plan, rules=None, *, experiments_requested=PILOT_EXPERIMENTS, continue_on_error=True, rerun=False, progress=print):
    """Evaluate candidate rules in sequence and publish sensitivity tables for review."""
    from . import visualizacao_filtragem as figures

    names = _selections(plan, experiments_requested)
    rules = candidate_rules() if rules is None else tuple(rules)
    if not {"ror", "sor", "robust_sor"} <= {rule.method for rule in rules}:
        raise ValueError("Inclua os três métodos individuais no piloto.")
    if len({rule.candidate_id for rule in rules}) != len(rules):
        raise ValueError("Parâmetros candidatos repetidos no piloto.")
    spec = neighbors.spec_for_rules(rules)
    with _lock(plan.base):
        _check_plan(plan)
        runs, failures = _run_group(plan, names, rules, spec, policy=None,
                                    continue_on_error=continue_on_error, rerun=rerun, progress=progress)
        request = dict(stage="pilot", publication=plan.publication, geometry=plan.geometry,
                       experiments=list(names), rules=[asdict(rule) for rule in rules], spec=asdict(spec),
                       analyses={name: _artifact_reference(plan, run) for name, run in runs.items()},
                       failures=failures, figures=_sha256(Path(figures.__file__)))
        request = dense._clean_json(request)

        def build(work, _):
            tables = _combine_tables(runs)
            tables["resource_summary"] = _resource_table(runs)
            tables["failures"] = pd.DataFrame(failures, columns=["experiment_id", "category", "message"])
            for name, table in tables.items():
                table.to_csv(work / f"{name}.csv", index=False)
            start = perf_counter()
            if runs:
                figures.write_pilot_figures(work / "figures", plan, tables, runs)
            return dict(completed=list(runs), failed=list(tables["failures"].experiment_id), exploratory=True,
                        figure_seconds=perf_counter() - start)

        return _publish_report(plan, "pilots", request, build)


def _validate_id(value):
    if not isinstance(value, str) or not re.fullmatch(ID_PATTERN, value):
        raise ValueError("Informe o identificador completo da publicação 08H.")
    return value


def load_pilot(plan, analysis_id=None):
    if analysis_id is None:
        candidates = (path for base in _report_paths(plan, "pilots") for path in base.glob(f"*/{MANIFEST}")
                      if re.fullmatch(ID_PATTERN, path.parent.name))
        for path in sorted(candidates, key=lambda item: (item.stat().st_mtime_ns, item.as_posix()), reverse=True):
            request = _read_json(path)["request"]
            if request["publication"] == plan.publication and request["geometry"] == plan.geometry:
                return _artifact(path.parent)
        return None
    pilot = _report_artifact(plan, "pilots", analysis_id)
    _check_pilot(plan, pilot)
    return pilot


def _check_pilot(plan, pilot):
    request = pilot.manifest["request"]
    if request["stage"] != "pilot" or request["publication"] != plan.publication or request["geometry"] != plan.geometry:
        raise ValueError("O piloto corresponde a outra publicação ou suporte espacial.")


def pilot_candidate_review(plan, pilot, rule):
    """Render one candidate's spatial evidence from the pilot samples and tables."""
    from . import visualizacao_filtragem as figures

    with _lock(plan.base):
        _check_plan(plan)
        pilot = load_pilot(plan, pilot.id)
        if asdict(rule) not in pilot.manifest["request"]["rules"]:
            raise ValueError("A regra precisa ter sido avaliada no piloto selecionado.")
        analyses = {name: _load_reference(plan, ref) for name, ref in pilot.manifest["request"]["analyses"].items()}
        available = {
            name: run for name, run in analyses.items()
            if ((rows := run.table("filter_candidates")).candidate_id.eq(rule.candidate_id)
                & rows.status.eq("evaluated")).any()
        }
        request = dict(stage="pilot_review", pilot=_artifact_reference(plan, pilot),
                       rule=asdict(rule), figures=_sha256(Path(figures.__file__)))

        def build(work, _):
            start = perf_counter()
            for name, run in available.items():
                figures.write_spatial_figures(work / "figures", plan, run.directory, rule.candidate_id, name)
            selection = pilot.table("filter_candidates")
            selection.loc[selection.candidate_id.eq(rule.candidate_id)].to_csv(work / "candidate.csv", index=False)
            return dict(available=list(available), candidate_id=rule.candidate_id, figure_seconds=perf_counter() - start)

        return _publish_report(plan, "pilot_reviews", request, build)


@dataclass(frozen=True)
class FilteringPolicy:
    rule: FilterRule
    pilot_review_id: str
    justification: str

    def __post_init__(self):
        _validate_id(self.pilot_review_id)
        if not isinstance(self.justification, str) or not self.justification.strip():
            raise ValueError("Registre a justificativa da seleção da política.")


def _policy_evidence(plan, review):
    if review.manifest["request"]["stage"] != "pilot_review":
        raise ValueError("Produtos de revisão do piloto inválidos.")
    pilot = _load_reference(plan, review.manifest["request"]["pilot"])
    _check_pilot(plan, pilot)
    observed = set(review.manifest["result"]["available"])
    if not set(PILOT_EXPERIMENTS) <= observed or observed != set(pilot.manifest["request"]["experiments"]):
        raise ValueError("A política requer uma avaliação válida do candidato em todos os pilotos, incluindo C01, C02 e C08.")
    if not review.figures:
        raise ValueError("A revisão precisa incluir os diagnósticos espaciais do candidato.")
    return pilot


def select_filtering_policy(plan, review, selection):
    """Record only the researcher-provided rule, justification and exact reviewed product ID."""
    with _lock(plan.base):
        _check_plan(plan)
        review = _report_artifact(plan, "pilot_reviews", review.id)
        pilot = _policy_evidence(plan, review)
        if selection.pilot_review_id != review.review_id or asdict(selection.rule) != review.manifest["request"]["rule"]:
            raise ValueError("O identificador ou os parâmetros divergem do candidato inspecionado.")
        record = dict(schema=1, publication=plan.publication, geometry=plan.geometry,
                      rule=asdict(selection.rule), justification=selection.justification.strip(),
                      pilot=_artifact_reference(plan, pilot), review=_artifact_reference(plan, review),
                      pilot_review_id=review.review_id, spec=pilot.manifest["request"]["spec"])
        policy_id = identity(record)
        path = plan.base / "policies" / f"{policy_id}.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            _write_json(temporary, record)
            temporary.replace(path)
        return load_policy(plan, policy_id)


def load_policy(plan, policy_id):
    path = plan.base / "policies" / f"{_validate_id(policy_id)}.json"
    record = _read_json(path)
    if (path.is_symlink() or record["schema"] != 1 or identity(record) != policy_id
            or record["publication"] != plan.publication or record["geometry"] != plan.geometry):
        raise ValueError("A política selecionada está alterada ou pertence a outra publicação.")
    review = _load_reference(plan, record["review"])
    pilot = _policy_evidence(plan, review)
    if (record["pilot"] != _artifact_reference(plan, pilot) or record["pilot_review_id"] != review.review_id
            or record["rule"] != review.manifest["request"]["rule"] or record["spec"] != pilot.manifest["request"]["spec"]):
        raise ValueError("A política diverge dos produtos inspecionados.")
    return record | {"policy_id": policy_id}


def run_production(plan, policy_id, *, experiments_requested=None, continue_on_error=True, rerun=False, progress=print):
    """Apply one approved rule on each independent cloud using reusable statistics."""
    with _lock(plan.base):
        _check_plan(plan)
        policy = load_policy(plan, policy_id)
        rules = (FilterRule(**policy["rule"]),)
        spec = neighbors.NeighborSpec(**policy["spec"])
        names = _selections(plan, experiments_requested)
        runs, failures = _run_group(plan, names, rules, spec, policy=policy,
                                    continue_on_error=continue_on_error, rerun=rerun, progress=progress)
    rows = [dict(experiment_id=name, execution_id=run.id, review_id=run.review_id,
                 mask_sha256=run.manifest["result"]["mask"]["sha256"]) for name, run in runs.items()]
    return pd.DataFrame([*rows, *failures])


def _validated_run(plan, run, policy, source, *, verify_cloud=False):
    request = run.manifest["request"]
    if (request["stage"] != "production" or request["publication"] != plan.publication or request["source"] != source
            or request["geometry"] != plan.geometry or request["policy_id"] != policy["policy_id"]
            or request["rules"] != [policy["rule"]]):
        raise ValueError("A máscara pertence a outra nuvem, geometria ou política.")
    stats = _load_reference(plan, request["neighborhood"])
    expected = _neighbor_request(source, neighbors.NeighborSpec(**policy["spec"]))
    material = stats.manifest["request"]
    if (material["source"] != expected["source"] or material["stage"] != "neighbors"
            or not material["columns"].items() >= expected["columns"].items()):
        raise ValueError("A máscara não possui estatísticas compatíveis com a nuvem.")
    keep = products.read_keep_mask(run.directory, run.manifest["result"]["mask"], source=source,
                                   policy_id=policy["policy_id"], execution_id=run.id)
    candidate = FilterRule(**policy["rule"]).candidate_id
    coverage = run.table("coverage").loc[lambda rows: rows.candidate_id.eq(candidate)]
    required = {"integral", "main", "context", *plan.outlines, *(name + "_edge" for name in plan.outlines)}
    if (not keep.any() or set(coverage.region) != required or len(coverage) != len(required)
            or coverage.loc[coverage.region.eq("integral"), "kept"].item() != int(keep.sum())):
        raise ValueError("Diagnóstico de cobertura incompleto ou máscara vazia.")
    if verify_cloud:
        products.check_source(plan.root / source["path"], source)
    return keep


def _run_for(plan, policy, name):
    return _find_artifact(
        plan.base / "production" / policy["policy_id"] / name,
        lambda m: m["request"]["publication"] == plan.publication,
    )


def _official_run(plan, policy, name, reference=None):
    base = plan.base / "production" / policy["policy_id"] / name
    if reference:
        run = _load_reference(plan, reference)
        if run.directory.parent != base:
            raise ValueError(f"A inspeção referencia uma execução fora da produção de {name}.")
        return run
    choices = []
    for path in sorted(base.glob(f"*/{MANIFEST}")):
        if not re.fullmatch(ID_PATTERN, path.parent.name):
            continue
        if _read_json(path)["request"]["publication"] == plan.publication:
            choices.append(_artifact(path.parent, verify=False))
    if len(choices) > 1:
        approved = [run for run in choices if (decision := _latest_review(plan, run)[1])
                    and decision["status"] in APPROVED]
        choices = approved or choices
        if len(choices) > 1:
            raise AmbiguousPublication(f"Execuções de filtragem sem seleção inequívoca para {name}.")
    return _artifact(choices[0].directory) if choices else None


@dataclass(frozen=True)
class ReviewItem:
    experiment: str
    product: Artifact
    status: str
    summary: dict

    @property
    def review_id(self):
        return self.product.review_id

    @property
    def figures(self):
        return self.product.figures


def _filter_review_identity(run):
    # Match the shared decision format, using the source experiment rather than an inferred filename.
    manifest = run.manifest | {"configuration": {"experiment_id": run.manifest["request"]["source"]["experiment_id"]}}
    return review_identity(run.path, manifest, "filtering")


def _latest_review(plan, run):
    directory = plan.base / "reviews" / run.id
    expected = _filter_review_identity(run)
    options = [(record["recorded_at_utc"], path, record) for path in directory.glob("*.json")
               if (record := read_decision(path, expected))]
    return max(options, default=(None, None, None))[1:]


def production_reviews(plan, policy_id, *, experiments_requested=None):
    policy = load_policy(plan, policy_id)
    items = []
    candidate = FilterRule(**policy["rule"]).candidate_id
    for name in _selections(plan, experiments_requested):
        run = _run_for(plan, policy, name)
        if run is None:
            continue
        _validated_run(plan, run, policy, plan.sources[name])
        _, decision = _latest_review(plan, run)
        coverage = run.table("coverage")
        retained = coverage.loc[coverage.candidate_id.eq(candidate) & coverage.region.eq("main")].iloc[0]
        mask = run.manifest["result"]["mask"]
        items.append(ReviewItem(
            name, run, decision["status"] if decision else "pending",
            dict(original=mask["point_count"], kept=mask["kept"], rejected=mask["point_count"] - mask["kept"],
                 main_occupancy_before=retained.occupancy_before, main_occupancy_after=retained.occupancy_after,
                 main_cells_emptied=int(retained.cells_emptied)),
        ))
    return tuple(items)


def record_reviews(plan, policy_id, shown, decisions):
    """Bind each explicit researcher decision to the exact displayed production run."""
    with _lock(plan.base):
        _check_plan(plan)
        policy = load_policy(plan, policy_id)
        displayed = {item.experiment: item for item in shown}
        if not decisions.keys() <= displayed.keys():
            raise ValueError("Só é possível decidir sobre configurações exibidas nesta revisão.")
        checked = []
        for name, decision in decisions.items():
            seen = displayed[name]
            run = _run_for(plan, policy, name)
            status, notes = decision.get("status"), decision.get("notes")
            if (run is None or seen.product.directory != run.directory or seen.review_id != run.review_id
                    or decision.get("review_id") != run.review_id or status not in STATES
                    or not isinstance(notes, str) or not notes.strip()):
                raise ValueError(f"Decisão sem vínculo exato ou sem justificativa para {name}.")
            _validated_run(plan, run, policy, plan.sources[name], verify_cloud=True)
            checked.append((name, run, status, notes.strip()))
        recorded = []
        for name, run, status, notes in checked:
            previous, entry = _latest_review(plan, run)
            if entry and (entry["status"], entry["notes"]) == (status, notes):
                recorded.append(previous)
                continue
            entry = dict(schema=1, **_filter_review_identity(run), status=status, notes=notes, recorded_at_utc=_utc())
            base = plan.base / "reviews" / run.id
            base.mkdir(parents=True, exist_ok=True)
            path = base / (identity(entry) + ".json")
            temporary = path.with_suffix(".part")
            _write_json(temporary, entry)
            temporary.replace(path)
            recorded.append(path)
        return recorded


def _open_selection(plan, policy_id, experiment):
    policy = load_policy(plan, policy_id)
    inspection = select_inspection(plan, policy_id)
    reference = inspection.manifest["request"]["runs"].get(experiment) if inspection else None
    run = _official_run(plan, policy, _selections(plan, (experiment,))[0], reference)
    if run is None:
        raise ValueError(f"Máscara oficial indisponível para {experiment}.")
    source = plan.sources[experiment]
    return source, run, _validated_run(plan, run, policy, source)


def iter_filtered_points(plan, policy_id, experiment, *, kept=True, bounds=None):
    """Read original indices and attributes using the verified packed mask."""
    source, _, keep = _open_selection(plan, policy_id, experiment)
    yield from products.iter_selected_points(plan.root / source["path"], source, keep, kept=kept, bounds=bounds)


def export_filtered_ply(plan, policy_id, experiment, destination=None, *, kept=True):
    """Optionally materialize one selection while retaining all vertex bytes."""
    with _lock(plan.base):
        source, run, keep = _open_selection(plan, policy_id, experiment)
        _check_resources(plan, experiment, neighbors.NeighborSpec(), export=True)
        if destination is not None:
            return products.export_selection(plan.root / source["path"], source, keep, destination, kept=kept)
        name = ("kept" if kept else "rejected") + ".ply"
        request = dict(stage="export", run=_artifact_reference(plan, run), selection=name)

        def build(work, _):
            products.export_selection(plan.root / source["path"], source, keep, work / name, kept=kept)
            return {"selection": name}

        return _publish_artifact(plan.base / "exports" / experiment, request, build).directory / name


def _latest_event(plan, policy, name):
    directory = plan.base / "events" / policy["policy_id"] / name
    records = [_read_json(path) for path in directory.glob("*.json")]
    return max((r for r in records if r["publication"] == plan.publication),
               key=lambda r: r["utc"], default=None)


def _production_states(plan, policy, *, verify_cloud=False, inspection=None, strict=False):
    rows, runs, decisions, failures = [], {}, {}, []
    references = inspection.manifest["request"]["runs"] if inspection else {}
    for name, source in plan.sources.items():
        error, run, decision, decision_path, source_verified = None, None, None, None, True
        event = None
        try:
            if verify_cloud:
                source_verified = False
                products.check_source(plan.root / source["path"], source)
                source_verified = True
            if policy:
                run = _official_run(plan, policy, name, references.get(name))
                if run:
                    _validated_run(plan, run, policy, source)
                    decision_path, decision = _latest_review(plan, run)
                else:
                    event = _latest_event(plan, policy, name)
                    if event and event["status"] == "failed":
                        error = event["message"]
        except (OSError, ValueError, KeyError, TypeError) as failure:
            if strict:
                raise
            error = str(failure)
        valid = run is not None and error is None
        status = decision["status"] if decision else "pending"
        approved = valid and status in APPROVED
        if valid:
            runs[name] = run
            if decision:
                decisions[name] = dict(reference=experiments._reference(plan.root, decision_path), **decision)
        if error is not None:
            failures.append(dict(experiment_id=name, message=error))
        rows.append(dict(
            experiment_id=name, execution_id=run.id if run else None, review_id=run.review_id if run else None,
            source_cloud_verified=source_verified, neighborhood_statistics_valid=valid, filtering_policy_verified=bool(policy),
            filter_mask_valid=valid, point_identity_preserved=valid, source_attributes_preserved=valid,
            source_cloud_unchanged=source_verified, coverage_evaluated=valid, filtering_visual_status=status,
            filtering_visually_approved=approved, experiment_completed=approved and source_verified,
            state=("failed" if error is not None else "completed" if approved else "review_pending" if valid
                   else "running" if event and event["status"] == "running" else "pending"),
        ))
    return pd.DataFrame(rows), runs, decisions, failures


def _readiness(plan, policy, status, pilot):
    complete = int(status.experiment_completed.sum())
    failed = int(status.state.eq("failed").sum())
    pilot_complete = pilot is not None and set(PILOT_EXPERIMENTS) <= set(pilot.manifest["result"]["completed"])
    result = dict(
        expected_experiments=len(plan.sources), completed_experiments=complete, failed_experiments=failed,
        pending_experiments=len(plan.sources) - complete - failed, pilot_analysis_completed=pilot_complete,
        filtering_policy_selected=policy is not None,
        common_filtering_policy_verified=bool(policy) and bool(status.filter_mask_valid.all()),
        all_source_clouds_preserved=bool(status.source_cloud_unchanged.all()),
        all_masks_valid=bool(status.filter_mask_valid.all()),
        all_experiments_independent=all(len({row[key] for row in plan.sources.values()}) == len(plan.sources)
                                        for key in ("sha256", "path", "configuration_id", "dense_id")),
    )
    result["inputs_ready_for_09"] = bool(complete == len(EXPECTED) and failed == 0 and all(
        result[k] for k in ("pilot_analysis_completed", "filtering_policy_selected", "common_filtering_policy_verified",
                            "all_source_clouds_preserved", "all_masks_valid", "all_experiments_independent")
    ))
    return result


def execution_status(plan, policy_id=None):
    """Report status and readiness without creating products or decisions."""
    _check_plan(plan)
    policy = load_policy(plan, policy_id) if policy_id is not None else None
    pilot = _load_reference(plan, policy["pilot"]) if policy else load_pilot(plan)
    rows, _, _, failures = _production_states(plan, policy, inspection=select_inspection(plan, policy_id) if policy else None)
    return rows, _readiness(plan, policy, rows, pilot), pd.DataFrame(failures, columns=["experiment_id", "message"])


def inspection_paths(plan):
    paths = ProjectPaths(plan.root)
    return tuple(sorted(paths.path(path, strict=True)
                        for base in _report_paths(plan, "inspections") for path in base.glob(f"*/{MANIFEST}")
                        if re.fullmatch(ID_PATTERN, path.parent.name)))


def _inspection_decisions_current(plan, request):
    if set(request["runs"]) != set(plan.sources) or set(request["approvals"]) != set(plan.sources):
        return False
    for name, ref in request["runs"].items():
        path = experiments._verify_reference(plan.root, ref)
        run = _artifact(path.parent, verify=False)
        approval_path, decision = _latest_review(plan, run)
        if (approval_path is None or decision["status"] not in APPROVED
                or experiments._reference(plan.root, approval_path) != request["approvals"][name]):
            return False
    return True


def select_inspection(plan, policy_id=None):
    """Find the exact complete inspection, independent of file and directory dates."""
    candidates = {}
    for path in inspection_paths(plan):
        manifest = _read_json(path)
        request = manifest["request"]
        if (request["publication"] == plan.publication and (policy_id is None or request["policy_id"] == policy_id)
                and manifest["result"]["inputs_ready_for_09"] is True and _inspection_decisions_current(plan, request)):
            candidates[path] = manifest["products"]
    selected = select_publication(plan.root, "08h", candidates)
    return _report_artifact(plan, "inspections", selected.parent.name) if selected else None


def _inspection_matches(plan, inspection, runs, decisions):
    request = inspection.manifest["request"]
    return (request["runs"] == {name: _artifact_reference(plan, run) for name, run in runs.items()}
            and request["approvals"] == {name: entry["reference"] for name, entry in decisions.items()})


def inspect_filtering(plan, policy_id):
    """Read an existing inspection with its current approvals and no new computations."""
    _check_plan(plan)
    policy = load_policy(plan, policy_id)
    inspection = select_inspection(plan, policy_id)
    if inspection:
        _, runs, decisions, _ = _production_states(plan, policy, inspection=inspection)
        if _inspection_matches(plan, inspection, runs, decisions):
            return inspection
    return None


def _tex_text(value):
    reserved = {"\\": r"\textbackslash{}", "%": r"\%", "#": r"\#", "$": r"\$", "&": r"\&",
                "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return " ".join(value.split()).translate(str.maketrans(reserved))


def _write_macros(work, policy, tables, decisions):
    names = dict(zip(EXPECTED, ("one", "two", "three", "four", "five", "six", "seven", "eight"), strict=True))
    values = {key: value for key, value in policy["rule"].items() if value is not None}
    values["method"] = _tex_text(values["method"])
    values["justification"] = _tex_text(policy["justification"])
    for key, value in values.items():
        save_variable_as_tex(f"sfm_filtering_{key}", value, work / "variables" / f"08h_{key}.tex", rebuild=False)
    initial = tables["filtering_summary"]
    for name in EXPECTED:
        rows = initial.loc[initial.experiment_id.eq(name)].set_index("region")
        main, full = rows.loc["main"], rows.loc["integral"]
        resources = tables["resource_summary"].set_index("experiment_id").loc[name]
        effective = tables["filter_candidates"].set_index("experiment_id").loc[name]
        values = dict(
            original=int(full.original), kept=int(full.kept), rejected=int(full.rejected),
            removed_percent=100 * full.fraction_removed, density_before=main.density_before,
            density_after=main.density_after, occupancy_before_percent=100 * main.occupancy_before,
            occupancy_after_percent=100 * main.occupancy_after, cells_emptied=int(main.cells_emptied),
            tree_seconds=resources.build_seconds, query_seconds=resources.query_seconds,
            analysis_seconds=resources.analysis_seconds, figure_seconds=resources.figure_seconds,
            sor_threshold_m=effective.sor_threshold_m, review_notes=_tex_text(decisions[name]["notes"]),
        )
        for building, row in rows.loc[rows.index.str.fullmatch(r"E[0-9]+")].iterrows():
            stem = "building_" + names[f"C{int(building[1:]):02}"]
            values |= {f"{stem}_occupancy_before_percent": 100 * row.occupancy_before,
                       f"{stem}_occupancy_after_percent": 100 * row.occupancy_after,
                       f"{stem}_cells_emptied": int(row.cells_emptied)}
        for key, value in values.items():
            if pd.notna(value):
                save_variable_as_tex(f"sfm_filtering_c_{names[name]}_{key}", value,
                                     work / "variables" / f"08h_{name.lower()}_{key}.tex", rebuild=False)


def consolidate(plan, policy_id):
    """Publish a versioned inspection snapshot, with article artifacts only after every review."""
    from . import visualizacao_filtragem as figures

    with _lock(plan.base):
        _check_plan(plan)
        policy = load_policy(plan, policy_id)
        pilot = _load_reference(plan, policy["pilot"])
        previous = select_inspection(plan, policy_id)
        states, runs, decisions, failures = _production_states(plan, policy, verify_cloud=True, inspection=previous)
        if previous and _inspection_matches(plan, previous, runs, decisions) and not failures:
            return previous
        readiness = _readiness(plan, policy, states, pilot)
        request = dict(
            stage="inspection", publication=plan.publication, policy_id=policy_id, pilot=policy["pilot"],
            runs={name: _artifact_reference(plan, run) for name, run in runs.items()},
            approvals={name: entry["reference"] for name, entry in decisions.items()},
            failures=failures, figures=_sha256(Path(figures.__file__)), code=_sha256(Path(__file__)),
        )

        def build(work, _):
            tables = _combine_tables(runs)
            candidate = FilterRule(**policy["rule"]).candidate_id
            for name in ("coverage", "height_statistics", "view_support", "tail_clusters"):
                if runs:
                    tables[name] = tables[name].loc[tables[name].candidate_id.eq(candidate)]
            tables["filtering_summary"] = tables.pop("coverage")
            tables["building_coverage"] = (tables["filtering_summary"].loc[
                tables["filtering_summary"].region.isin(plan.outlines) |
                tables["filtering_summary"].region.str.endswith("_edge")
            ] if runs else tables["filtering_summary"])
            tables["resource_summary"] = _resource_table(runs)
            tables["execution_status"] = states
            tables["failures"] = pd.DataFrame(failures, columns=["experiment_id", "message"])
            for name, table in tables.items():
                table.to_csv(work / f"{name}.csv", index=False)
            start = perf_counter()
            if runs:
                figures.write_comparison_figures(work / "figures", tables, complete=readiness["inputs_ready_for_09"])
            if readiness["inputs_ready_for_09"]:
                _write_macros(work, policy, tables, decisions)
            return readiness | {"figure_seconds": perf_counter() - start}

        inspection = _publish_report(plan, "inspections", request, build)
        if readiness["inputs_ready_for_09"]:
            publisher = ArticlePublisher(plan.root)
            publisher.prepare("08h", inspection.directory, article_files(inspection.manifest["products"]),
                              manifest=inspection.path)
    if readiness["inputs_ready_for_09"]:
        from .catalogo_produtos import refresh_existing_catalog

        refresh_existing_catalog(plan.root)
    return inspection


def publish_article(plan, inspection):
    """Promote only a complete inspection whose product and visual references are still current."""
    with _lock(plan.base):
        _check_plan(plan)
        inspection = _report_artifact(plan, "inspections", inspection.id)
        request = inspection.manifest["request"]
        policy = load_policy(plan, request["policy_id"])
        states, runs, decisions, _ = _production_states(plan, policy, verify_cloud=True, inspection=inspection)
        if (not inspection.manifest["result"]["inputs_ready_for_09"] or not states.experiment_completed.all()
                or not _inspection_matches(plan, inspection, runs, decisions)):
            raise ValueError("A divulgação requer as oito máscaras revisadas na inspeção vigente.")
        publisher = ArticlePublisher(plan.root)
        candidate = publisher.prepare("08h", inspection.directory, article_files(inspection.manifest["products"]),
                                      manifest=inspection.path)
        limited = any(entry["status"] == "approved_with_limitations" for entry in decisions.values())
        updates = publisher.publish(candidate, approval_check=lambda: "approved_with_limitations" if limited else "approved")
    from .catalogo_produtos import refresh_existing_catalog

    refresh_existing_catalog(plan.root)
    return updates
