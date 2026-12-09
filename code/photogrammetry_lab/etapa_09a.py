"""Orchestrate terrain characterization using the official 08H inputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import shapely

from . import caracterizacao_terreno as terrain
from . import produtos_filtragem as masks
from .armazenamento import file_record, json_text, locked_update, read_json
from .catalogo_produtos import EXPERIMENTS, ProductCatalog, _check_reference
from .filtragem_nuvens import _artifact, _publish_artifact
from .paths import ProjectPaths
from .reconstrucao_densa import monitor_analysis_memory, resource_snapshot
from .reconstrucao_telhados import identity
from .revisao_sfm import APPROVED

PILOT_EXPERIMENTS = ("C01", "C02", "C08")
STAGE = Path("09_mdt/characterization")
MODES = ("plan", "pilot", "review_pilot", "production", "review_seeds", "inspect")
EXPECTED_FILTER = {"method": "sor", "k_neighbors": 32, "multiplier": 5.0}


@dataclass(frozen=True)
class TerrainSettings:
    cell_metres: float = 1.0
    vertical_bin_metres: float = 0.25
    min_cell_points: int = 5
    block_size: int = 100_000
    max_threads: int = 8

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in (self.cell_metres, self.vertical_bin_metres)):
            raise ValueError("O tamanho da célula e a classe de cota devem ser positivos.")
        if any(
            type(v) is not int or v < 1 for v in (self.min_cell_points, self.block_size, self.max_threads)
        ):
            raise ValueError(
                "A contagem mínima, o tamanho do bloco e as threads devem ser inteiros positivos."
            )

    def method(self):
        return dict(
            cell_metres=self.cell_metres,
            vertical_bin_metres=self.vertical_bin_metres,
            minimum_points=self.min_cell_points,
            percentile="linear",
            sd_ddof=0,
            mad="median_absolute_deviation_unscaled",
            vertical_origin_m=0,
            versions={"numpy": np.__version__, "shapely": shapely.__version__},
            scientific_code=file_record(Path(terrain.__file__))["sha256"],
        )


@dataclass(frozen=True)
class TerrainPlan:
    paths: ProjectPaths
    settings: TerrainSettings
    sources: dict
    upstream: dict
    grid: terrain.MetricGrid | None
    blockers: tuple

    @property
    def ready(self):
        return not self.blockers and self.grid is not None and set(self.sources) == set(EXPERIMENTS)

    @property
    def data(self):
        return self.paths.path(self.paths.processed / STAGE)

    @property
    def diagnostics(self):
        return self.paths.diagnostic_stage(STAGE)

    def require_ready(self):
        if not self.ready:
            raise ValueError("Entradas 08H indisponíveis para a 09A. " + " | ".join(self.blockers))

    def grid_record(self):
        return dict(
            cell_metres=self.grid.cell,
            origin=list(self.grid.origin),
            shape=list(self.grid.shape),
            main_wkt=self.grid.main.wkt,
            context_wkt=self.grid.context.wkt,
            unit="metre",
            reference_system="original local Cartesian",
            epsg=None,
            cells="floor with a positive-area touching cell on outer grid-line boundaries",
        )

    def inputs(self):
        rows = []
        for name in EXPERIMENTS:
            source = self.sources.get(name)
            row = dict(experiment_id=name, estado="verificado" if source and self.ready else "pendente")
            if source:
                row.update(
                    configuration_id=source["configuration"]["configuration_id"],
                    fotos=" ".join(source["configuration"]["images"]),
                    pontos_originais=source["dense"]["point_count"],
                    pontos_mantidos=source["mask"]["kept"],
                    aprovacao=source["mask_approval"],
                    politica_08h=source["mask"]["policy_id"],
                )
            rows.append(row)
        return pd.DataFrame(rows)

    def budget(self):
        """Estimate memory envelopes from the file sizes and the output layouts."""
        host = resource_snapshot(self.paths.root)
        estimates = []
        for name, source in self.sources.items():
            points = source["mask"]["kept"]
            size = self.grid.size if self.grid else 0
            ref_bytes = 4 if source["dense"]["bytes"] <= np.iinfo(np.uint32).max else 8
            # Native mmap and a conservative envelope for sorting, heights and histograms.
            estimates.append(
                dict(
                    experiment_id=name,
                    point_index_max_bytes=2 * ref_bytes * points,
                    estimated_ram_envelope_bytes=(
                        source["dense"]["bytes"] + 128 * points + 2_048 * size + 256 * 2**20
                    ),
                    ram_available_bytes=host["ram_available_bytes"],
                    disk_free_bytes=host["disk_free_bytes"],
                )
            )
        return pd.DataFrame(estimates)


def _catalog_source(entry):
    products = entry["products"]
    dense, masked, keep = (products[key] for key in ("dense", "filter_mask", "keep"))
    if any(
        not item["available"] or item["approval_state"] not in APPROVED for item in (dense, masked, keep)
    ):
        raise ValueError("Nuvem ou máscara sem aprovação vigente.")
    mask = masked["mask"]
    if (
        dense["sha256"] != mask["source_sha256"]
        or mask["point_count"] != dense["point_count"]
        or mask["sha256"] != keep["sha256"]
        or keep["bytes"] != mask["bytes"]
    ):
        raise ValueError("Associação da máscara com o PLY divergente.")
    return dict(
        configuration=entry["configuration"],
        dense={key: dense[key] for key in ("path", "bytes", "sha256", "point_count", "execution_id")},
        keep_path=keep["path"],
        mask=mask,
        mask_approval=masked["approval_state"],
        mask_manifest=masked["manifest"],
        mask_decision=masked["decision"],
    )


def plan_characterization(root=None, settings=TerrainSettings()):
    """Audit official selections and plan resources without decoding vertex records."""
    catalog = ProductCatalog(root)
    blockers, sources, upstream, grid = [], {}, {}, None
    try:
        status = catalog.status()
        # Keep per-experiment explanations when the aggregate readiness is false.
        for name in EXPERIMENTS:
            try:
                sources[name] = _catalog_source(status["experiments"][name])
            except (KeyError, ValueError) as failure:
                blockers.append(f"{name}: {failure}")
        filtering = status["filtering"]
        readiness = filtering.get("readiness", {})
        if readiness.get("inputs_ready_for_09") is not True:
            pending = [key for key, state in readiness.items() if state is False]
            blockers.append("A 08H sinaliza entradas pendentes. " + ", ".join(pending))
            blockers.extend(str(item) for item in filtering.get("failures", ()))
        if not blockers:
            catalog.validate(include_ground_seeds=False)
            policy_path = _check_reference(catalog.paths, filtering["policy"])
            policy = read_json(policy_path)
            if identity(policy) != filtering["policy_id"] or any(
                policy["rule"][k] != v for k, v in EXPECTED_FILTER.items()
            ):
                raise ValueError(
                    "A política 08H vigente diverge do SOR auditado de 32 vizinhos com multiplicador 5."
                )
            if len({source["dense"]["sha256"] for source in sources.values()}) != len(EXPERIMENTS):
                raise ValueError("As nuvens vigentes precisam ter identidades independentes.")
            if any(source["mask"]["policy_id"] != filtering["policy_id"] for source in sources.values()):
                raise ValueError("Há máscaras vinculadas a outra política 08H.")
            geometry = policy["geometry"]
            grid = terrain.MetricGrid(
                settings.cell_metres,
                tuple(geometry["grid_origin_m"]),
                shapely.from_wkt(geometry["main_wkt"]),
                shapely.from_wkt(geometry["context_wkt"]),
            )
            upstream = dict(
                policy_id=filtering["policy_id"],
                rule=policy["rule"],
                policy=filtering["policy"],
                reconstruction=status["reconstruction"]["manifest"],
            )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as failure:
        blockers.append(f"08H: {failure}")
    return TerrainPlan(catalog.paths, settings, sources, upstream, grid, tuple(blockers))


def selected_experiments(mode, experiments=None):
    if mode not in MODES:
        raise ValueError("Selecione um modo documentado da 09A.")
    defaults = PILOT_EXPERIMENTS if mode in ("pilot", "review_pilot") else EXPERIMENTS
    names = defaults if experiments is None else tuple(experiments)
    if not names or len(names) != len(set(names)) or not set(names) <= set(defaults):
        raise ValueError(f"Configurações permitidas em {mode}: {', '.join(defaults)}.")
    return names


def _request(plan, name):
    return dict(
        stage="09a_characterization",
        experiment_id=name,
        upstream=plan.upstream,
        source=plan.sources[name],
        grid=plan.grid_record(),
        method=plan.settings.method(),
    )


def analysis_reference(plan, analysis):
    return dict(path=plan.paths.relative(analysis.path), **file_record(analysis.path))


def input_cloud(plan, name, *, check_current=True):
    """Read the bound mask and return the native path and binary layout."""
    plan.require_ready()
    source = plan.sources[name]
    if check_current:
        catalog = ProductCatalog(plan.paths.root)
        current = catalog.status()
        if (
            current["filtering"]["readiness"].get("inputs_ready_for_09") is not True
            or current["filtering"]["policy"] != plan.upstream["policy"]
            or _catalog_source(current["experiments"][name]) != source
        ):
            raise ValueError(f"Entradas oficiais de {name} mudaram desde o planejamento.")
        catalog.resolve(name, "filter_mask")
    cloud = plan.paths.path(source["dense"]["path"], strict=True)
    keep_path = plan.paths.path(source["keep_path"], strict=True)
    filtering_run = read_json(_check_reference(plan.paths, source["mask_manifest"]))
    fields = filtering_run["request"]["source"]["fields"]
    binary = source["dense"] | dict(fields=fields, n_images=len(source["configuration"]["images"]))
    keep = masks.read_keep_mask(
        keep_path.parent,
        source["mask"],
        source=binary,
        policy_id=plan.upstream["policy_id"],
        execution_id=source["mask"]["execution_id"],
    )
    return cloud, binary, keep


def _write_pointer(update, target, record):
    with TemporaryDirectory(dir=update.directory, prefix="work-") as tmp:
        staged = Path(tmp) / "pointer.json"
        staged.write_text(json_text(record), encoding="utf-8")
        update.replace({target: staged})


def load_analysis(plan, name):
    plan.require_ready()
    pointer = plan.data / name / "current.json"
    if not pointer.is_file():
        return None
    reference = read_json(pointer)
    path = _check_reference(plan.paths, reference)
    if path.parent.parent != pointer.parent:
        raise ValueError(f"Manifesto de caracterização fora da configuração {name}.")
    analysis = _artifact(path.parent)
    recorded = analysis.manifest["request"]
    if {key: value for key, value in recorded.items() if key != "attempt"} != _request(plan, name):
        raise ValueError(f"Caracterização de {name} desatualizada. Verifique as entradas e execute a 09A.")
    return analysis


def characterize(plan, name, *, rerun=False):
    plan.require_ready()
    if name not in EXPERIMENTS:
        raise ValueError("Configuração 09A inválida.")
    base = plan.data / name
    request = _request(plan, name)
    with locked_update(plan.paths, plan.data / ".characterization-update") as update:
        if not rerun:
            pointer = base / "current.json"
            if pointer.is_file():
                path = _check_reference(plan.paths, read_json(pointer))
                if path.parent.parent != base:
                    raise ValueError(f"Manifesto de caracterização fora da configuração {name}.")
                current = _artifact(path.parent)
                prior = {
                    key: value for key, value in current.manifest["request"].items() if key != "attempt"
                }
                if prior == request:
                    cloud, source, _ = input_cloud(plan, name)
                    masks.check_source(cloud, source)
                    return current
        else:
            request["attempt"] = uuid4().hex
        cloud, source, keep = input_cloud(plan, name)
        budget = plan.budget().set_index("experiment_id").loc[name]
        if (
            budget["ram_available_bytes"]
            and budget["ram_available_bytes"] < budget["estimated_ram_envelope_bytes"]
        ):
            raise MemoryError(f"Memória disponível abaixo da estimativa para {name}.")
        if budget["disk_free_bytes"] < budget["point_index_max_bytes"] * 2 + 128 * 2**20:
            raise OSError(f"Espaço insuficiente para a caracterização de {name}.")

        def build(work, _):
            started = perf_counter()
            before = cloud.stat()
            dtype = np.uint32 if source["bytes"] <= np.iinfo(np.uint32).max else np.uint64
            with monitor_analysis_memory() as memory:
                blocks = terrain.iter_filtered_blocks(cloud, source, keep, plan.settings.block_size)
                arrays, histograms, references, result = terrain.characterize_blocks(
                    blocks,
                    plan.grid,
                    plan.sources[name]["mask"]["kept"],
                    bin_metres=plan.settings.vertical_bin_metres,
                    minimum_points=plan.settings.min_cell_points,
                    reference_dtype=dtype,
                )
                np.savez_compressed(work / "cells.npz", **arrays)
                np.savez_compressed(work / "vertical_histograms.npz", **histograms)
                np.save(work / "point_refs.npy", references, allow_pickle=False)
            after = cloud.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ):
                raise ValueError(f"O PLY de {name} mudou durante a leitura.")
            return result | dict(elapsed_seconds=perf_counter() - started, **memory)

        analysis = _publish_artifact(base, request, build)
        _write_pointer(update, base / "current.json", analysis_reference(plan, analysis))
    return analysis


def run_characterizations(plan, experiments, *, rerun=False, continue_on_error=True, progress=print):
    """Run independent configurations in sequence and preserve per-run diagnostics."""
    plan.require_ready()
    runs, failures = {}, {}
    for name in selected_experiments("production", experiments):
        try:
            if progress:
                progress(f"09A · caracterização de {name}")
            runs[name] = characterize(plan, name, rerun=rerun)
        except (OSError, ValueError, MemoryError) as failure:
            failures[name] = str(failure)
            if not continue_on_error:
                _write_log(plan, name, "failed", {"message": failures[name]})
                raise
            if progress:
                progress(f"{name} · {failure}")
        if name in runs:
            run = runs[name]
            _write_log(
                plan,
                name,
                "characterized",
                dict(
                    analysis_id=run.id,
                    reused=run.reused,
                    **run.manifest["result"],
                    output_bytes=sum(item["bytes"] for item in run.manifest["products"].values()),
                ),
            )
        else:
            _write_log(plan, name, "failed", {"message": failures[name]})
    return runs, failures


def _write_log(plan, name, state, details):
    directory = plan.diagnostics / "logs"
    with locked_update(plan.paths, directory / ".update") as update:
        record = dict(
            experiment_id=name,
            state=state,
            recorded_at_utc=datetime.now(timezone.utc).isoformat(),
            **details,
        )
        _write_pointer(update, directory / name / f"{identity(record)}.json", record)


def load_arrays(analysis, file="cells.npz"):
    with np.load(analysis.directory / file, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def cell_references(analysis, arrays):
    refs = np.load(analysis.directory / "point_refs.npy", mmap_mode="r", allow_pickle=False)
    if refs.shape != (arrays["count"].sum(), 2) or refs.dtype.kind != "u":
        raise ValueError("Índice de vértices incompatível com as células.")
    return refs, np.r_[0, np.cumsum(arrays["count"], dtype=np.int64)]
