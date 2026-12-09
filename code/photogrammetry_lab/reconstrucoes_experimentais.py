"""Orchestrate the independent fixed-pose SfM/MVS experiments in stage 08G."""

from __future__ import annotations

import math
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import shapely

from . import interface_openmvs as e
from . import reconstrucao_densa as f
from . import reconstrucao_sfm as d
from .analise_densa import height_extremes, read_dense_ply
from .latex_utils import save_variable_as_tex
from .mapas_profundidade import ConsistencySettings, read_depthmap
from .paths import ProjectPaths, find_repository_root
from .proveniencia_armazenamento import source_maps_match
from .publicacao import ArticlePublisher, article_files, published_matches, select_publication
from .reconstrucao_telhados import identity
from .revisao_sfm import APPROVED, STATES, latest_decision, save_decision
from .sfm_environment import CondaSettings

EXPERIMENTS = d.STAGE / "experiments"
MANIFEST = "08g_experiments_manifest.json"
SELECTION = Path("data/results/07_intersecao_fotogrametrica/07c_selected_configurations.csv")
FOOTPRINTS = Path("data/processed/07_intersecao_fotogrametrica/07c_selected_coverage_wkt.csv")
PLAN_07C = Path("data/processed/07_intersecao_fotogrametrica/07c_experiment_config.json")
GIB = 1024**3
NAMES = ("one", "two", "three", "four", "five", "six", "seven", "eight")
PROCESS_MODES = {"sparse", "convert", "dense_ready", "dense", "resume"}


class ResourceShortage(RuntimeError):
    """A host-wide shortage that suspends the batch."""


def _manifest_paths(base, name):
    return sorted((path for path in base.glob(f"*/{name}") if re.fullmatch(f.ID_PATTERN, path.parent.name)),
                  key=lambda path: (path.stat().st_mtime_ns, path.parent.name), reverse=True)


def _reference(root, path):
    return dict(path=path.relative_to(root).as_posix(), **d._file_record(path))


def _verify_reference(root, entry):
    path = root / entry["path"]
    if (Path(entry["path"]).is_absolute() or path.is_symlink() or not path.resolve().is_relative_to(root)
            or d._file_record(path) != {key: entry[key] for key in ("bytes", "sha256")}):
        raise ValueError(f"Referência histórica ausente ou alterada. {path}")
    return path


def _configuration_inventory(root, plans):
    raw = d._read_json(root / PLAN_07C)
    selected = pd.read_csv(root / SELECTION)
    rows = selected.loc[selected.shared_with_sfm.eq(True)].sort_values("experiment_id")
    if len(rows) != 8 or rows.experiment_id.duplicated().any() or set(rows.experiment_id) != set(plans):
        raise ValueError("A seleção 07C deve conter exatamente os oito experimentos compartilhados com SfM/MVS.")
    for row in rows.itertuples():
        config = plans[row.experiment_id].configuration
        if (row.configuration_id != config["configuration_id"] or tuple(row.images.split()) != tuple(config["images"])
                or row.n_images != len(config["images"]) or not 2 <= row.n_images <= 6):
            raise ValueError(f"Composição experimental incompatível com a 07C/08C. {row.experiment_id}")
    if FOOTPRINTS.as_posix() not in raw["products"]:
        raise ValueError("Os recobrimentos nominais precisam ser publicados na 07C.")
    footprints = pd.read_csv(root / FOOTPRINTS)
    footprints = footprints.loc[footprints.experiment_id.isin(plans)].copy()
    expected = {(row.experiment_id, row.configuration_id) for row in rows.itertuples()}
    if (set(zip(footprints.experiment_id, footprints.configuration_id)) != expected
            or footprints.duplicated(["experiment_id", "z_m"]).any()):
        raise ValueError("Os recobrimentos nominais divergem das configurações aprovadas pela 07C.")
    if not np.isfinite(footprints.z_m).all() or not shapely.is_valid(shapely.from_wkt(footprints.common_wkt)).all():
        raise ValueError("Recobrimento nominal da 07C com geometria ou cota inválida.")
    columns = ["experiment_id", "configuration_id", "images", "n_images", "sequence", "predecessor",
               "selection_status", "common_area_m2"]
    inventory = rows[columns].copy()
    inventory["native_pixels"] = [sum(p.intrinsics.width * p.intrinsics.height for p in plans[key].photos)
                                  for key in inventory.experiment_id]
    return inventory, footprints


@dataclass(frozen=True)
class VerifiedPolicy:
    pilot: f.DenseRun
    sparse: e.OpenMVSPlan
    input: f.DensePlan
    decision: dict
    decision_path: Path
    visual_path: Path
    options: f.DenseOptions
    arguments: dict
    ini: dict
    sparse_settings: d.SparseSettings
    interface_options: e.InterfaceOptions
    consistency: ConsistencySettings

    @property
    def backend(self):
        return self.pilot.processing.manifest["backend"]

    @property
    def identity(self):
        return self.decision_path.stem


def _published_policy(root, plans, cell_metres):
    records = []
    base = root / f.DENSE / "C01"
    for path in base.glob("*/analysis/*/review/production/*.json"):
        if re.fullmatch(f.ID_PATTERN, path.parents[4].name) and re.fullmatch(f.ID_PATTERN, path.parents[2].name):
            entry = d._read_json(path)
            records.append((entry["recorded_at_utc"], path))
    if not records:
        raise ValueError("A 08F ainda não publicou uma política definitiva vinculada à revisão visual.")
    _, decision_path = max(records)
    pilot = f.inspect_run(root, decision_path.parents[4].name, decision_path.parents[2].name)
    _, visual_id, visual = f._decisions(pilot, "visual")
    _, policy_id, decision = f._decisions(pilot, "production")
    readiness = f.readiness(pilot)
    if (not readiness["inputs_ready_for_08g"] or policy_id != decision_path.stem
            or visual is None or decision["visual_decision_id"] != visual_id):
        raise ValueError("A decisão definitiva da 08F exige a aprovação ativa da mesma análise.")
    policy = f.ProductionPolicy(**decision["policy"])
    native = pilot.processing.manifest
    checks = pilot.manifest["validation"]
    required = ("inputs_verified", "external_program_completed", "neighbors_verified", "depthmaps_valid",
                "dense_fusion_valid", "camera_geometry_preserved", "two_view_support_verified",
                "coverage_evaluated", "pilot_technically_valid")
    if not all(checks.get(key) is True for key in required):
        raise ValueError("A execução de origem da 08F não cumpre as verificações técnicas obrigatórias.")
    options = f.DenseOptions(**native["options"])
    expected = dict(fusion_mode=0, fusion_filter=policy.fusion_filter, min_resolution=policy.min_resolution,
                    geometric_iterations=policy.geometric_iterations, patchmatch_iterations=policy.patchmatch_iterations,
                    subresolution_levels=policy.subresolution_levels)
    max_side = max(max(p.intrinsics.width, p.intrinsics.height) for plan in plans.values() for p in plan.photos)
    if (policy.max_resolution != "native" or policy.fusion_filter != 1 or options.max_resolution <= max_side
            or any(getattr(options, key) != value for key, value in expected.items())
            or native["runtime"]["returncode"] != 0):
        raise ValueError("A política definitiva deve corresponder à fusão convencional em resolução nativa verificada.")
    if (pilot.manifest["analysis_settings"]["cell_metres"] != cell_metres
            or not math.isfinite(cell_metres) or cell_metres <= 0):
        raise ValueError("Use a célula comum adotada na análise da C01 para manter a comparabilidade espacial.")
    if (native["backend"]["reported_version"] != f.VERSION or native["backend"]["package"]["build_string"] != f.CPU_BUILD
            or native["eop_fixed"] is not True or native["iop_fixed"] is not True
            or native["coordinate_normalization"] is not False or native["world_coordinates_unit"] != "metre"):
        raise ValueError("A execução aprovada tem ambiente ou referencial incompatível.")
    line = native["upstream"]
    sparse = e.load_openmvs_plan(root, "C01", sparse=plans["C01"], manifest_path=root / line["sparse"]["manifest"])
    dense_input = f.load_dense_input(sparse, root / line["conversion"]["manifest"])
    if native["upstream"] != f._upstream_records(dense_input) or native["inputs"] != f._input_records(dense_input):
        raise ValueError("A linhagem do piloto aprovado diverge das entradas atuais da C01.")
    options_record = d._read_json(pilot.processing.directory / "diagnostics/08f_effective_options.json")
    arguments = options_record["effective_arguments"]
    ini = f.parse_ini((pilot.processing.directory / f.INI).read_text(encoding="utf-8"))
    required_arguments = options.arguments(dense_input.use_masks, dense_input.candidate)
    auditable_values = {"--fusion-depth-diff-threshold", "--fusion-reprojection-threshold", "--postprocess-dmaps",
                        "--estimate-colors", "--estimate-normals"}
    if (arguments != native["input_options"] or options_record["requested_arguments"] != arguments
            or options_record["version"] != native["backend"] or options_record["effective_ini"] != ini
            or set(arguments) != set(required_arguments)
            or any(arguments[flag] != value for flag, value in required_arguments.items() if flag not in auditable_values)
            or native.get("replay") is not None
            or any(ini[key] != str(arguments[flag]) for flag, key in f.CLI_TO_INI.items())):
        raise ValueError("As opções efetivas ou o Densify.ini divergem do método auditado na 08F.")
    inventory = {row["image_id"]: row for row in pilot.manifest["statistics"]["depthmaps"]}
    if set(inventory) != set(dense_input.rows.mvs_image_id):
        raise ValueError("A análise de origem não contém um mapa nativo por fotografia da C01.")
    for image in dense_input.rows.itertuples():
        row = inventory[image.mvs_image_id]
        path = pilot.processing.directory / row["file"]
        if (row["file"] not in native["products"] or Path(row["file"]).name != row["file"]
                or native["products"][row["file"]] != {key: row[key] for key in ("bytes", "sha256")}):
            raise ValueError("Inventário DMAP aprovado incompatível com o manifesto nativo.")
        depth = read_depthmap(path)
        if (depth.image_ids[0] != image.mvs_image_id or depth.size != (image.width, image.height)
                or depth.image_size != depth.size or (row["width"], row["height"]) != depth.size):
            raise ValueError("Os cabeçalhos dos DMAPs não confirmam a resolução nativa da C01.")
    if f.PLY not in native["products"] or pilot.manifest["statistics"]["ply_role"] != "fused_cloud":
        raise ValueError("O PLY denso da C01 está ausente da revisão aprovada.")
    commands = dense_input.manifest["commands"]
    try:
        command = commands["importing"]
        interface_options = e.InterfaceOptions(int(command[command.index("--max-threads") + 1]))
    except (ValueError, IndexError) as failure:
        raise ValueError("A execução de referência não identifica as opções da conversão binária.") from failure
    if any(commands[key] != interface_options.arguments(direction)
           for key, direction in (("importing", "import"), ("exporting", "export"))):
        raise ValueError("Os argumentos da conversão de referência divergem do contrato binário verificado.")
    return VerifiedPolicy(pilot, sparse, dense_input, decision, decision_path,
                          pilot.directory / "review/visual" / f"{visual_id}.json",
                          options, arguments, ini, d.SparseSettings(**sparse.manifest["settings"]), interface_options,
                          ConsistencySettings(**pilot.manifest["analysis_settings"]["consistency"]))


@dataclass(frozen=True)
class BatchPlan:
    root: Path
    sparse_plans: dict
    configurations: pd.DataFrame
    footprints: pd.DataFrame
    policy: VerifiedPolicy | None
    policy_blocker: str | None
    cell_metres: float

    @property
    def preparation(self):
        return next(iter(self.sparse_plans.values())).preparation


def plan_experiments(root=None, *, cell_metres=1.):
    """Read published inputs and approvals. This entry point never launches a reconstruction."""
    root = find_repository_root(root)
    if not math.isfinite(cell_metres) or cell_metres <= 0:
        raise ValueError("Informe o tamanho positivo da célula de comparação.")
    plans = d.load_sparse_plans(root)
    configurations, footprints = _configuration_inventory(root, plans)
    policy, blocker = None, None
    try:
        if not all(plan.ready for plan in plans.values()):
            raise ValueError("A produção depende da preparação integral aprovada da 08C.")
        policy = _published_policy(root, plans, cell_metres)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as failure:
        blocker = str(failure)
    return BatchPlan(root, plans, configurations, footprints, policy, blocker, cell_metres)


def select_experiments(batch, experiments=None):
    names = tuple(batch.configurations.experiment_id)
    requested = names if experiments is None else tuple(experiments)
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(names):
        raise ValueError(f"Selecione configurações distintas publicadas pela 07C para SfM/MVS. {requested}")
    return requested


@dataclass(frozen=True)
class BatchLimits:
    min_available_ram_gib: float = 2.
    reserve_disk_gib: float = 2.
    disk_multiplier: float = 2.5
    ram_multiplier: float = 1.15
    sparse_timeout_seconds: int = 3600
    dense_timeout_seconds: float = 7200.

    def __post_init__(self):
        values = asdict(self)
        if (not all(math.isfinite(value) and value > 0 for value in values.values())
                or min(self.disk_multiplier, self.ram_multiplier) < 1.):
            raise ValueError("Limites de recursos ou margens do lote inválidos.")


def resource_plan(batch, limits=BatchLimits()):
    host = f.resource_snapshot(batch.root)
    table = batch.configurations[["experiment_id", "n_images", "native_pixels"]].copy()
    for key, value in host.items():
        table[key] = value
    if batch.policy is None:
        return table
    reference = batch.policy.pilot
    native = reference.processing.manifest["runtime"]
    pixels = sum(row["native_pixels"] for row in reference.manifest["statistics"]["depthmaps"])
    maps = sum(size for name, size in native["native_products_bytes"].items() if name.endswith(".dmap"))
    ply = native["native_products_bytes"][f.PLY]
    ratio = table.native_pixels / pixels
    # PLY records carry variable-length view indices and weights. Use the
    # maximum plausible record width for the configuration in the disk budget.
    growth = (29 + 8 * table.n_images) / (29 + 8 * reference.manifest["statistics"]["images"])
    table["maps_bytes_estimate"] = np.ceil(maps * ratio).astype("int64")
    table["ply_bytes_estimate"] = np.ceil(ply * ratio * growth).astype("int64")
    sparse_bytes = sum(entry["bytes"] for entry in batch.policy.sparse.manifest["products"].values())
    table["sparse_workspace_estimate_bytes"] = np.ceil((sparse_bytes + (64 << 20)) * ratio * growth).astype("int64")
    table["dense_workspace_estimate_bytes"] = np.ceil(
        (table.maps_bytes_estimate + table.ply_bytes_estimate) * limits.disk_multiplier + (64 << 20)
    ).astype("int64")
    table["disk_required_bytes"] = (
        table.dense_workspace_estimate_bytes + table.sparse_workspace_estimate_bytes + math.ceil(limits.reserve_disk_gib * GIB)
    )
    dense_rss = native.get("external_peak_rss_bytes") or limits.min_available_ram_gib * GIB
    sparse_rss = max((stage.get("worker_peak_rss_bytes") or 0 for stage in
                      batch.policy.sparse.manifest["resources"]["stages"].values()), default=0)
    table["dense_ram_estimate_bytes"] = np.ceil(
        dense_rss * (1 + .55 * (ratio - 1).clip(lower=0)) * (1 + .05 * (table.n_images - 2)) * limits.ram_multiplier
    ).astype("int64")
    table["sparse_ram_estimate_bytes"] = math.ceil(max(sparse_rss, limits.min_available_ram_gib * GIB) * limits.ram_multiplier)
    table["analysis_ram_estimate_bytes"] = np.ceil((1 * GIB + 2 * table.ply_bytes_estimate) * limits.ram_multiplier).astype("int64")
    return table


def _check_resources(root, budget, limits, stage):
    snapshot = f.resource_snapshot(root)
    reserve = math.ceil(limits.reserve_disk_gib * GIB)
    disk = {
        "sparse": budget["sparse_workspace_estimate_bytes"],
        "conversion": min(budget["sparse_workspace_estimate_bytes"], 512 << 20),
        "dense": budget["dense_workspace_estimate_bytes"],
        "analysis": 128 << 20,
    }[stage] + reserve
    ram = {
        "sparse": budget["sparse_ram_estimate_bytes"], "conversion": 0,
        "dense": budget["dense_ram_estimate_bytes"], "analysis": budget["analysis_ram_estimate_bytes"],
    }[stage]
    ram = max(ram, math.ceil(limits.min_available_ram_gib * GIB))
    if snapshot["disk_free_bytes"] < disk:
        raise ResourceShortage(f"Disco disponível {snapshot['disk_free_bytes']} B. Orçamento de {disk} B para {stage}.")
    if snapshot["ram_available_bytes"] is not None and snapshot["ram_available_bytes"] < ram:
        raise ResourceShortage(f"RAM disponível {snapshot['ram_available_bytes']} B. Orçamento de {ram} B para {stage}.")
    return snapshot, disk, ram


@dataclass
class ExperimentState:
    experiment: str
    sparse: e.OpenMVSPlan | None = None
    conversion: f.DensePlan | None = None
    native: f.ProcessingRun | None = None
    dense: f.DenseRun | None = None
    dense_decision: tuple | None = None
    adopted: bool = False
    policy_verified: bool = False
    issue: str | None = None
    issue_stage: str | None = None
    event: dict | None = None

    @property
    def dense_checks(self):
        return self.dense.manifest["validation"] if self.dense else {}

    @property
    def dense_valid(self):
        verification = self.dense_checks
        return bool(self.policy_verified and verification.get("dense_technically_valid", verification.get("pilot_technically_valid")))

    @property
    def all_views(self):
        return bool(self.dense_checks.get("all_nominal_views_participate", self.adopted))

    @property
    def coverage_alerts(self):
        return [row["region"] for row in self.dense.manifest["statistics"]["coverage"] if row["points"] == 0] if self.dense else []

    @property
    def visual_status(self):
        if self.dense_decision:
            return self.dense_decision[1]["status"]
        return "approved" if self.adopted else "pending"

    @property
    def completed(self):
        approved = self.visual_status in APPROVED and (not self.coverage_alerts or self.visual_status == "approved_with_limitations")
        return bool(self.sparse and self.sparse.ready and self.conversion and self.dense_valid and self.all_views and approved)

    def row(self):
        sparse_approved = bool(self.sparse and self.sparse.ready)
        dense_approved = self.visual_status in APPROVED and self.dense_valid
        phase = ("completed" if self.completed else "dense_review_pending" if self.dense_valid else
                 "dense_analysis_pending" if self.native and not self.dense else
                 "conversion_valid" if self.conversion and not self.dense else "sparse_approved" if sparse_approved else
                 "sparse_review_pending" if self.sparse else "pending")
        failed = bool(self.issue_stage or (self.event and self.event["status"] == "failed" and not self.completed))
        if failed:
            phase = "failed"
        elif self.event and self.event["status"] == "running":
            phase = f"{self.event['stage']}_running"
        return dict(
            experiment_id=self.experiment, state=phase, sparse_valid=self.sparse is not None,
            sparse_approved=sparse_approved, conversion_valid=self.conversion is not None,
            dense_valid=self.dense_valid, camera_geometry_preserved=bool(self.dense_checks.get("camera_geometry_preserved")),
            minimum_view_support_verified=bool(self.dense_checks.get("minimum_view_support_verified")
                                               or self.dense_checks.get("two_view_support_verified")),
            coverage_evaluated=bool(self.dense_checks.get("coverage_evaluated")), all_nominal_views_participate=self.all_views,
            dense_visual_status=self.visual_status, dense_visually_approved=dense_approved,
            experiment_completed=self.completed, common_policy_verified=self.policy_verified,
            adopted_08f=self.adopted, coverage_alert_regions=" ".join(self.coverage_alerts),
            sparse_id=self.sparse.manifest["execution_id"] if self.sparse else None,
            conversion_id=self.conversion.manifest["execution_id"] if self.conversion else None,
            dense_id=self.native.manifest["execution_id"] if self.native else None,
            analysis_id=self.dense.manifest["analysis_id"] if self.dense else None,
            sparse_review_id=self.sparse.manifest["review_id"] if self.sparse else None,
            dense_review_id=self.dense.review_id if self.dense else None,
            issue=self.issue, issue_stage=self.issue_stage,
        )


def _latest_event(batch, experiment):
    base = batch.root / EXPERIMENTS / ".events" / experiment
    records = [path for path in base.glob("*.json") if re.fullmatch(f.ID_PATTERN, path.stem)]
    if not records:
        return None
    path = max(records, key=lambda p: (p.stat().st_mtime_ns, p.name))
    event = d._read_json(path)
    if event["experiment_id"] != experiment or event["event_id"] != path.stem:
        raise ValueError(f"Registro de execução incompatível. {path}")
    return event


def _event(batch, experiment, stage, status, **details):
    directory = batch.root / EXPERIMENTS / ".events" / experiment
    directory.mkdir(parents=True, exist_ok=True)
    event_id = uuid4().hex
    entry = dict(event_id=event_id, experiment_id=experiment, stage=stage, status=status,
                 recorded_at_utc=datetime.now(timezone.utc).isoformat(), **details)
    staged = directory / (event_id + ".part")
    d._write_json(staged, entry)
    staged.replace(staged.with_suffix(".json"))
    return entry


def _sparse_input(batch, plan):
    expected = asdict(batch.policy.sparse_settings) if batch.policy else None
    paths = _manifest_paths(batch.root / d.SPARSE / plan.experiment, d.MANIFEST)
    for path in paths:
        record = d._read_json(path)
        if (record.get("upstream", {}).get("preparation_manifest_sha256") == plan.manifest_sha256
                and (expected is None or record.get("settings") == expected)
                and (batch.policy is None or record.get("backend_sha256") == batch.policy.sparse.manifest["backend_sha256"])):
            return e.load_openmvs_plan(batch.root, plan.experiment, sparse=plan, manifest_path=path), None
    reason = "Publicações 08D com outros insumos, critérios ou compilação PyCOLMAP." if paths else None
    return None, reason


def _conversion_input(batch, sparse):
    paths = _manifest_paths(batch.root / e.OPENMVS / sparse.sparse.experiment, e.MANIFEST)
    for path in paths:
        record = d._read_json(path)
        if record.get("upstream", {}).get("sparse_manifest_sha256") != sparse.manifest_sha256:
            continue
        if batch.policy and record.get("tools") != batch.policy.input.manifest["tools"]:
            continue
        expected = batch.policy.input.manifest["commands"] if batch.policy else record.get("commands")
        if record.get("commands") == expected:
            return f.load_dense_input(sparse, path), None
    reason = "Publicações 08E com outros insumos, opções ou compilação OpenMVS." if paths else None
    return None, reason


def _native_input(batch, conversion):
    paths = _manifest_paths(batch.root / f.DENSE / conversion.upstream.sparse.experiment, f.PROCESS_MANIFEST)
    for path in paths:
        record = d._read_json(path)
        if record.get("upstream") != f._upstream_records(conversion):
            continue
        if batch.policy:
            method = batch.policy
            cli = f.production_arguments(method.arguments, conversion)
            if (record.get("processing_purpose") != "fixed_pose_experiment" or record.get("backend") != method.backend
                    or record.get("input_options") != cli or record.get("replay") is not None):
                continue
            expected_ini = method.ini | {key: str(cli[flag]) for flag, key in f.CLI_TO_INI.items() if flag in cli}
            if f.parse_ini((path.parent / f.INI).read_text(encoding="utf-8")) != expected_ini:
                continue
        native = f.load_processing(batch.root, path.parent)
        if (native.manifest["experiment"] != conversion.upstream.sparse.experiment
                or identity(native.manifest["configuration"]) != identity(conversion.manifest["configuration"])
                or native.manifest["inputs"] != f._input_records(conversion)):
            raise ValueError("O checkpoint denso referencia outra configuração ou outros rasters.")
        return native, None
    reason = "Execuções densas com insumos ou método diferentes da política vigente." if paths else None
    return None, reason


def _current_analysis(batch, native):
    paths = _manifest_paths(native.directory / "analysis", f.MANIFEST)
    for path in paths:
        record = d._read_json(path)
        if batch.policy and (record["analysis_settings"]["cell_metres"] != batch.cell_metres
                             or record["analysis_settings"]["consistency"] != asdict(batch.policy.consistency)):
            continue
        return f._load_analysis(native, path.parent)
    return None


def _uses_native_rasters(state):
    dimensions = {int(row.image_id): (int(row.width), int(row.height)) for row in state.conversion.inventory.itertuples()}
    maps = state.dense.manifest["statistics"]["depthmaps"]
    return all(dimensions.get(row["image_id"]) == (row["width"], row["height"]) for row in maps)


def inspect_experiment(batch, experiment):
    if experiment not in batch.sparse_plans:
        raise ValueError(f"Configuração experimental fora da 07C. {experiment}")
    state = ExperimentState(experiment, event=_latest_event(batch, experiment))
    phase = "sparse"
    try:
        if experiment == "C01" and batch.policy:
            policy = batch.policy
            state.sparse, state.conversion, state.native, state.dense = policy.sparse, policy.input, policy.pilot.processing, policy.pilot
            state.adopted, state.policy_verified = True, True
        else:
            state.sparse, state.issue = _sparse_input(batch, batch.sparse_plans[experiment])
            if state.sparse is None or not state.sparse.ready:
                return state
            phase = "conversion"
            state.conversion, state.issue = _conversion_input(batch, state.sparse)
            if state.conversion is None:
                return state
            phase = "dense"
            state.native, state.issue = _native_input(batch, state.conversion)
            if state.native is None:
                return state
            phase = "analysis"
            state.dense = _current_analysis(batch, state.native)
            if state.dense is None:
                return state
            state.policy_verified = bool(batch.policy and _uses_native_rasters(state))
        phase = "review_dense"
        path, entry = latest_decision(state.dense.directory / f.MANIFEST, state.dense.manifest, "dense")
        state.dense_decision = (path, entry) if entry else None
        if not state.dense_valid and batch.policy:
            state.issue = "\n".join(problem["detail"] for problem in state.dense.manifest["statistics"]["problems"])
            state.issue = state.issue or "A análise densa não cumpre a validação técnica ou a política de resolução."
            state.issue_stage = "dense"
        return state
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as failure:
        state.issue = str(failure)
        state.issue_stage = phase
        return state


def execution_status(batch):
    return pd.DataFrame([inspect_experiment(batch, key).row() for key in select_experiments(batch)])


def policy_summary(batch):
    policy = batch.policy
    if policy is None:
        return dict(inputs_ready_for_08g=False, reason=batch.policy_blocker)
    return dict(inputs_ready_for_08g=True, execution_id=policy.pilot.processing.directory.name,
                analysis_id=policy.pilot.directory.name, review_id=policy.pilot.review_id,
                policy_id=policy.identity, policy=policy.decision["policy"],
                effective_cli=policy.arguments, effective_ini=policy.ini)


def _require_policy(batch):
    if batch.policy is None:
        raise ValueError(batch.policy_blocker or "A produção requer a decisão definitiva e aprovada da 08F.")
    current = _published_policy(batch.root, batch.sparse_plans, batch.cell_metres)
    if current.identity != batch.policy.identity:
        raise ValueError("A política definitiva mudou depois do planejamento. Atualize o inventário.")
    return current


@dataclass(frozen=True)
class ReviewItem:
    experiment: str
    stage: str
    manifest_path: Path
    manifest_sha256: str
    review_id: str
    figures: tuple[Path, ...]
    summary: dict


def review_items(batch, stage, experiments=None):
    if stage not in {"sparse", "dense"}:
        raise ValueError("Selecione a revisão esparsa ou densa.")
    items = []
    for experiment in select_experiments(batch, experiments):
        state = inspect_experiment(batch, experiment)
        if stage == "sparse" and state.sparse:
            path, manifest = state.sparse.manifest_path, state.sparse.manifest
        elif stage == "dense" and state.dense:
            path, manifest = state.dense.directory / f.MANIFEST, state.dense.manifest
        else:
            continue
        figures = tuple(path.parent / name for name in manifest["products"]
                        if name.startswith("figures/") and name.endswith(".png"))
        statistics = manifest["statistics"]
        summary = {name: statistics[name] for name in
                   ("images", "points", "observations", "dense_points", "effective_images", "coverage")
                   if name in statistics}
        summary |= dict(technical_valid=state.dense_valid if stage == "dense" else True,
                        coverage_alert_regions=state.coverage_alerts if stage == "dense" else [])
        items.append(ReviewItem(experiment, stage, path, d._sha256(path), manifest["review_id"], figures, summary))
    return tuple(items)


def record_reviews(batch, shown, decisions):
    """Register a batch of explicit decisions for the exact figures shown to the researcher."""
    entries = {item.experiment: item for item in shown}
    if (len(entries) != len(shown) or not set(decisions) <= entries.keys()
            or len({item.stage for item in shown}) > 1):
        raise ValueError("Cada decisão exige um conjunto de produtos identificado e apresentado para revisão.")
    prepared = []
    with d._lock(batch.root / EXPERIMENTS):
        for experiment, choice in decisions.items():
            item = entries[experiment]
            state = inspect_experiment(batch, experiment)
            if item.stage == "sparse" and state.sparse:
                path, manifest = state.sparse.manifest_path, state.sparse.manifest
                technical = True
            elif item.stage == "dense" and state.dense:
                path, manifest = state.dense.directory / f.MANIFEST, state.dense.manifest
                technical = state.dense_valid
            else:
                raise ValueError(f"Produtos atuais ausentes para {experiment}.")
            status, notes = choice["status"], choice["notes"]
            if (item.manifest_path != path or item.manifest_sha256 != d._sha256(path)
                    or item.review_id != manifest["review_id"] or choice["review_id"] != item.review_id):
                raise ValueError(f"Identificador da revisão incompatível com os produtos apresentados. {experiment}")
            if status not in STATES or not isinstance(notes, str) or not notes.strip():
                raise ValueError(f"Registre a decisão e a justificativa de {experiment}.")
            if status in APPROVED and not technical:
                raise ValueError(f"A aprovação exige validação geométrica e técnica. {experiment}")
            if item.stage == "dense" and status == "approved" and state.coverage_alerts:
                raise ValueError(f"Documente a limitação de cobertura de {experiment} na decisão visual.")
            d.verify_products(path.parent, manifest["products"])
            if item.stage == "dense":
                f.load_processing(batch.root, state.dense.processing.directory)
            prepared.append((item, path, manifest, status, notes))
        return {item.experiment: save_decision(path, manifest, item.stage, status, notes)
                for item, path, manifest, status, notes in prepared}


class _Processors:
    """Reuse the executable audits and isolated synthetic controls within a batch."""

    def __init__(self, conda, policy, limits, control_dir):
        self.conda, self.policy, self.limits, self.controls = conda, policy, limits, control_dir
        self.pycolmap = self.sparse_control = self.converter = self.conversion_control = self.openmvs = None

    def sparse(self, plan):
        if self.pycolmap is None:
            self.pycolmap = d.inspect_pycolmap(self.conda)
            if (self.pycolmap["status"] != "passed"
                    or self.pycolmap["backend_sha256"] != self.policy.sparse.manifest["backend_sha256"]):
                raise RuntimeError("O PyCOLMAP instalado diverge da compilação usada na referência aprovada.")
            self.sparse_control = d.run_synthetic(self.conda, settings=self.policy.sparse_settings, api=self.pycolmap,
                                                  destination=self.controls / "pycolmap")
        run = d.SparseRun(plan, self.policy.sparse_settings, self.conda, timeout=self.limits.sparse_timeout_seconds,
                          api=self.pycolmap, synthetic=self.sparse_control)
        for stage in d.STAGES:
            run.execute(stage)
        return run.publish() / d.MANIFEST

    def convert(self, plan):
        if self.converter is None:
            self.converter = e.inspect_openmvs(self.conda)
            reference = self.policy.input.manifest["tools"]
            if (self.converter["status"] != "passed" or self.converter["reader"] is None
                    or self.converter["package"] != reference["openmvs"]
                    or self.converter["executable_sha256"] != reference["executable_sha256"]):
                raise RuntimeError("O conversor ou leitor SDK instalado diverge do ambiente aprovado.")
            self.conversion_control = e.run_synthetic(self.conda, backend=self.converter,
                                                      options=self.policy.interface_options,
                                                      destination=self.controls / "openmvs")
        run = e.OpenMVSRun(plan, self.conda, options=self.policy.interface_options, backend=self.converter,
                           synthetic=self.conversion_control, pinned=True)
        for stage in e.STAGES:
            run.execute(stage)
        if run.results["inspect"]["direct_status"] != "passed":
            raise RuntimeError("A produção requer leitura direta da cena OpenMVS validada.")
        return run.publish() / e.MANIFEST

    def densifier(self):
        if self.openmvs is None:
            self.openmvs = f.audit_densifier(self.conda)
            if self.openmvs.provenance != self.policy.backend:
                raise f.DenseFailure("interoperability", "O backend denso diverge da política definitiva.")
        return self.openmvs

    def process_dense(self, plan, budget, progress, rerun):
        limits = f.ResourceLimits(
            minimum_ram_gib=int(budget["dense_ram_estimate_bytes"]) / GIB,
            minimum_disk_gib=(int(budget["dense_workspace_estimate_bytes"]) / GIB) + self.limits.reserve_disk_gib,
            timeout_seconds=self.limits.dense_timeout_seconds,
        )
        return f.process_production(plan, self.densifier(), self.policy.options, limits,
                                    approved_arguments=self.policy.arguments, approved_ini=self.policy.ini,
                                    approved_backend=self.policy.backend, progress=progress, rerun=rerun)

    def analyze(self, plan, native, cell_metres):
        return f.analyze_production(plan, native, self.densifier(), cell_metres=cell_metres,
                                    consistency=self.policy.consistency)


def _failure_artifacts(root, experiment, stage):
    base = {"sparse": root / d.SPARSE, "conversion": root / e.OPENMVS,
            "dense": root / f.DENSE, "analysis": root / f.DENSE}[stage] / experiment
    patterns = (".failed-*", ".failures/*/*", "*/analysis/.failed-*")
    candidates = [path for pattern in patterns for path in base.glob(pattern) if path.is_dir()]
    latest = max(candidates, key=lambda path: path.stat().st_mtime_ns, default=None)
    return latest.relative_to(root).as_posix() if latest else None


def _category(failure):
    if isinstance(failure, ResourceShortage):
        return "resources"
    if isinstance(failure, KeyboardInterrupt):
        return "interrupted"
    if isinstance(failure, f.DenseFailure):
        return failure.category
    if isinstance(failure, (ValueError, KeyError)):
        return "validation"
    return "external_execution"


def _run_phase(batch, experiment, stage, budget, limits, action, *, progress, failure_source=None):
    start = perf_counter()
    try:
        before, disk, ram = _check_resources(batch.root, budget, limits, stage)
        _event(batch, experiment, stage, "running", before=before, disk_required_bytes=int(disk),
               ram_required_bytes=int(ram))
        if progress:
            progress(f"{experiment} · {stage}")
        result = action()
        if isinstance(result, f.ProcessingRun):
            path = result.directory / f.PROCESS_MANIFEST
        elif isinstance(result, f.DenseRun):
            path = result.directory / f.MANIFEST
        else:
            path = result
        _event(batch, experiment, stage, "finished", product=_reference(batch.root, path),
               elapsed_seconds=perf_counter() - start)
        return result
    except BaseException as failure:
        # The native runners preserve their staging folders. Record where to
        # continue inspection even if the exception escapes the notebook.
        _event(batch, experiment, stage, "failed", category=_category(failure), detail=str(failure),
               resumable=True, elapsed_seconds=perf_counter() - start,
               failure_source=failure_source or _failure_artifacts(batch.root, experiment, stage),
               notes=list(getattr(failure, "__notes__", [])))
        raise


def _process_experiment(batch, processor, experiment, mode, budget, limits, *, progress, rerun):
    state = inspect_experiment(batch, experiment)
    if state.adopted:
        return state
    relevant_stages = {"sparse"} if mode == "sparse" else {"sparse", "conversion"} if mode == "convert" else {
        "sparse", "conversion", "dense", "analysis",
    }
    if state.issue_stage in relevant_stages and not (rerun and state.issue_stage == "dense" and state.native):
        raise ValueError(state.issue)
    if mode in {"sparse", "resume"} and state.sparse is None:
        path = _run_phase(batch, experiment, "sparse", budget, limits,
                          lambda: processor.sparse(batch.sparse_plans[experiment]), progress=progress)
        state.sparse = e.load_openmvs_plan(batch.root, experiment, sparse=batch.sparse_plans[experiment], manifest_path=path)
    if mode == "sparse" or not state.sparse or not state.sparse.ready:
        return state
    if mode in {"convert", "dense", "resume"} and state.conversion is None:
        path = _run_phase(batch, experiment, "conversion", budget, limits,
                          lambda: processor.convert(state.sparse), progress=progress)
        state.conversion = f.load_dense_input(state.sparse, path)
    if mode == "convert" or state.conversion is None or state.dense_valid:
        return state
    if state.native and state.native.manifest["runtime"]["returncode"] != 0 and not rerun and state.dense:
        return state
    if state.native is None or (rerun and not state.dense_valid):
        state.native = _run_phase(batch, experiment, "dense", budget, limits,
                                  lambda: processor.process_dense(state.conversion, budget, progress, rerun),
                                  progress=progress)
        state.dense = None
    if state.dense is None:
        log = state.native.directory.relative_to(batch.root) / "logs/densify.log"
        state.dense = _run_phase(batch, experiment, "analysis", budget, limits,
                                 lambda: processor.analyze(state.conversion, state.native, batch.cell_metres),
                                 progress=progress, failure_source=log.as_posix())
        problems = state.dense.manifest["statistics"]["problems"]
        if not state.dense.manifest["validation"]["dense_technically_valid"]:
            categories = [row["category"] for row in problems]
            shortage = "resources" in categories
            details = "\n".join(row["detail"] for row in problems)
            _event(batch, experiment, "dense", "failed", category="resources" if shortage else
                   (categories[0] if categories else "validation"), detail=details,
                   failure_source=log.as_posix(), resumable=True, execution_id=state.native.directory.name,
                   analysis_id=state.dense.directory.name)
            if shortage:
                raise ResourceShortage(details)
    return inspect_experiment(batch, experiment)


def run_batch(batch, *, mode, experiments=None, conda=None, max_threads=8, limits=BatchLimits(),
              continue_on_error=True, rerun=False, progress=print):
    """Run authorized stages sequentially and stop at the configured review gates."""
    if mode not in PROCESS_MODES:
        raise ValueError("O lote exige um modo explícito de processamento.")
    requested = select_experiments(batch, experiments)
    conda = conda or CondaSettings()
    base = batch.root / EXPERIMENTS
    if batch.policy is None:
        _require_policy(batch)
    selected = []
    with d._lock(base), TemporaryDirectory(prefix="08g-controls-") as folder:
        policy = _require_policy(batch)
        if max_threads != policy.options.max_threads or max_threads != policy.sparse_settings.threads:
            raise ValueError("Use o número de threads auditado na política definitiva.")
        budgets = resource_plan(batch, limits).set_index("experiment_id").to_dict(orient="index")
        worker = _Processors(conda, policy, limits, Path(folder))
        for experiment in requested:
            try:
                _process_experiment(batch, worker, experiment, mode, budgets[experiment], limits,
                                    progress=progress, rerun=rerun)
            except (ValueError, OSError, RuntimeError, KeyError) as failure:
                last = _latest_event(batch, experiment)
                if not last or last["status"] != "failed" or last.get("detail") != str(failure):
                    _event(batch, experiment, "audit", "failed", category=_category(failure), detail=str(failure),
                           resumable=isinstance(failure, ResourceShortage))
                selected.append(inspect_experiment(batch, experiment).row())
                if (isinstance(failure, ResourceShortage) or (getattr(failure, "category", None) == "resources"
                                                            and "Tempo limite" not in str(failure))
                        or not continue_on_error):
                    break
            else:
                selected.append(inspect_experiment(batch, experiment).row())
    return pd.DataFrame(selected)


def _source_records(batch, state):
    root = batch.root
    references = {}
    products = []
    for stage, item, path in (
        ("sparse", state.sparse, state.sparse.manifest_path if state.sparse else None),
        ("conversion", state.conversion, state.conversion.manifest_path if state.conversion else None),
        ("native", state.native, state.native.directory / f.PROCESS_MANIFEST if state.native else None),
        ("dense", state.dense, state.dense.directory / f.MANIFEST if state.dense else None),
    ):
        if item is None:
            continue
        references[stage] = _reference(root, path)
        products.append(dict(stage=stage, **references[stage]))
        products.extend(dict(stage=stage, path=(path.parent / name).relative_to(root).as_posix(), **record)
                        for name, record in item.manifest["products"].items())
    if state.sparse and state.sparse.decision:
        references["sparse_visual"] = _reference(root, state.sparse.decision[0])
    if state.dense_decision:
        references["dense_visual"] = _reference(root, state.dense_decision[0])
    elif state.adopted:
        references["dense_visual"] = _reference(root, batch.policy.visual_path)
    for name in ("sparse_visual", "dense_visual"):
        if name in references:
            products.append(dict(stage=name, **references[name]))
    return references, products


def _height_checkpoint(batch, state, limits, budget):
    native = state.native
    # The cloud and geometry, rather than the batch figure files, identify these metrics.
    source = dict(experiment=state.experiment, ply=native.manifest["products"][f.PLY],
                  cell_metres=batch.cell_metres, context_wkt=batch.preparation.context.wkt,
                  analysis_code=d._sha256(Path(__file__).with_name("analise_densa.py")), sample_size=50_000, schema=1)
    base = batch.root / EXPERIMENTS / ".metrics" / state.experiment

    def build(work):
        if budget:
            _check_resources(batch.root, budget, limits, "analysis")
        start = perf_counter()
        with f.monitor_analysis_memory() as memory:
            cloud = read_dense_ply(native.directory / f.PLY, state.dense.manifest["statistics"]["images"])
            summary, extremes = height_extremes(cloud.xyz, batch.cell_metres)
            extremes.to_csv(work / "extremes.csv", index=False)
            xyz = cloud.xyz
            bounds = batch.preparation.context.bounds
            candidates = np.flatnonzero(np.isfinite(xyz).all(axis=1)
                                        & (xyz[:, 0] >= bounds[0]) & (xyz[:, 0] <= bounds[2])
                                        & (xyz[:, 1] >= bounds[1]) & (xyz[:, 1] <= bounds[3]))
            if len(candidates) > source["sample_size"]:
                sample = np.random.default_rng(808).choice(candidates, source["sample_size"], replace=False)
            else:
                sample = candidates
            np.save(work / "preview.npy", xyz[sample], allow_pickle=False)
        return dict(summary=summary, displayed_points=len(sample), elapsed_seconds=perf_counter() - start,
                    **memory)

    return d._stage_cache(base, "height", source, build)


def _resources(state, height_resource=None):
    sparse = state.sparse.manifest["resources"] if state.sparse else {}
    stages = sparse.get("stages", {})
    sparse_time = sparse.get("staged_processing_seconds")
    sparse_analysis = stages.get("validate", {}).get("elapsed_seconds")
    conversion = state.conversion.manifest["resources"] if state.conversion else {}
    conversion_time = (sum(conversion[step]["wall_seconds"] for step in ("imported", "exported"))
                       + conversion["publish_check_seconds"]) if conversion else None
    dense = state.native.manifest["runtime"] if state.native else {}
    analysis = state.dense.manifest["resource_diagnostics"] if state.dense else {}
    times = (sparse_time, sparse_analysis, conversion_time, dense.get("elapsed_seconds"), analysis.get("analysis_seconds"))
    dense_sizes = dense.get("native_products_bytes", {})
    python_peaks = [entry.get("python_sampled_peak_rss_bytes") for entry in (analysis, height_resource or {})]
    return dict(
        sparse_seconds=sparse_time, sparse_analysis_seconds=sparse_analysis, conversion_recorded_seconds=conversion_time,
        dense_seconds=dense.get("elapsed_seconds"), dense_analysis_seconds=analysis.get("analysis_seconds"),
        inspection_seconds=(height_resource or {}).get("elapsed_seconds"),
        total_recorded_seconds=sum(times) if all(value is not None for value in times) else None,
        sparse_peak_rss_bytes=max((entry.get("worker_peak_rss_bytes") or 0 for entry in stages.values()), default=0) or None,
        dense_peak_rss_bytes=dense.get("external_peak_rss_bytes"),
        dense_sampled_tree_peak_rss_bytes=dense.get("sampled_tree_peak_rss_bytes"),
        dense_host_peak_swap_bytes=dense.get("sampled_host_peak_swap_used_bytes"),
        python_sampled_peak_rss_bytes=max((value for value in python_peaks if value is not None), default=None),
        dense_free_disk_at_start_bytes=dense.get("before", {}).get("disk_free_bytes"),
        map_bytes=sum(size for name, size in dense_sizes.items() if name.endswith(".dmap")) if dense_sizes else None,
        ply_bytes=dense_sizes.get(f.PLY), native_bytes=sum(dense_sizes.values()) if dense_sizes else None,
    )


def _collect_tables(batch, states, limits, budgets):
    table_names = (
        "sparse_summary", "track_lengths", "dense_summary", "coverage_summary", "building_coverage", "view_support",
        "view_neighbors", "depth_consistency", "image_participation", "map_inventory", "resource_summary",
        "camera_preservation", "height_extreme_grid", "failures", "product_inventory",
    )
    tables = {name: [] for name in table_names}
    references, previews = {}, {}
    for state in states:
        key = state.experiment
        refs, artifacts = _source_records(batch, state)
        references[key] = refs
        tables["product_inventory"].extend(dict(experiment_id=key, **entry) for entry in artifacts)
        manifest = state.sparse.manifest if state.sparse else None
        if manifest:
            statistics = manifest["statistics"]
            features = statistics.get("features")
            if features is None and "diagnostics/08d_feature_diagnostics.csv" in manifest["products"]:
                features = int(pd.read_csv(state.sparse.manifest_path.parent / "diagnostics/08d_feature_diagnostics.csv").features.sum())
            tables["sparse_summary"].append(dict(
                experiment_id=key, images=statistics["images"], features=features,
                **{name: statistics[name] for name in ("descriptor_matches", "ransac_inliers", "verified_matches",
                                                       "matches_in_final_tracks", "points", "observations")},
                rmse_px=statistics["reprojection_px"]["rmse"], median_px=statistics["reprojection_px"]["median"],
                **{f"angle_{name}": statistics["intersection_angle_deg"][name] for name in ("min", "p05", "median", "p95", "max")},
            ))
            tables["track_lengths"].extend(dict(experiment_id=key, track_length=int(length), points=count)
                                           for length, count in statistics["track_length_counts"].items())
        for source, directory, relative in (
            (manifest, state.sparse.manifest_path.parent if state.sparse else None, "diagnostics/08d_camera_preservation.csv"),
            (state.conversion.manifest if state.conversion else None,
             state.conversion.manifest_path.parent if state.conversion else None, "diagnostics/08e_camera_preservation.csv"),
            (state.dense.manifest if state.dense else None, state.dense.directory if state.dense else None,
             "diagnostics/08f_camera_preservation.csv"),
        ):
            if source and relative in source["products"]:
                representation = Path(relative).name[:3]
                tables["camera_preservation"].extend(
                    pd.read_csv(directory / relative).assign(experiment_id=key, stage=representation).to_dict(orient="records"))
        metrics = None
        if state.dense:
            statistics = state.dense.manifest["statistics"]
            sparse_structure = statistics.get("scene_retains_sparse_structure")
            scene_points = statistics.get("scene_points")
            scene_table = "scene_readback/scene_points.csv"
            if state.adopted and scene_table in state.dense.manifest["products"]:
                restored = pd.read_csv(state.dense.directory / scene_table, keep_default_na=False)
                keys = ["point_id", "x_m", "y_m", "z_m", "views"]
                scene_points = len(restored)
                sparse_structure = restored[keys].equals(state.conversion.sparse_points[keys])
            for target, diagnostic in (("view_support", "view_support"), ("view_neighbors", "view_neighbors"),
                                       ("depth_consistency", "depth_consistency"), ("map_inventory", "depthmap_inventory"),
                                       ("image_participation", "image_participation")):
                observed = f.read_diagnostic(state.dense, diagnostic)
                if not observed.empty:
                    tables[target].extend(observed.assign(experiment_id=key).to_dict(orient="records"))
            if state.adopted and "diagnostics/08f_image_participation.csv" not in state.dense.manifest["products"]:
                tables["image_participation"].extend(dict(experiment_id=key, image=row["image"], image_id=row["image_id"],
                                                           map_valid=True, dense_points_seen=statistics["dense_points"])
                                                     for row in statistics["depthmaps"])
            for coverage in statistics["coverage"]:
                target = "coverage_summary" if coverage["region"] in {"main", "context"} else "building_coverage"
                tables[target].append(dict(experiment_id=key, **coverage))
            pixels = sum(row["width"] * row["height"] for row in statistics["depthmaps"])
            points = statistics["pointcloud"]
            if statistics["dense_points"] and statistics["ply_role"] == "fused_cloud":
                checkpoint = _height_checkpoint(batch, state, limits, budgets.get(key))
                metrics = checkpoint.record["result"]
                tables["height_extreme_grid"].extend(pd.read_csv(checkpoint.directory / "extremes.csv")
                                                     .assign(experiment_id=key).to_dict(orient="records"))
                previews[key] = checkpoint.directory / "preview.npy"
            tables["dense_summary"].append(dict(
                experiment_id=key, nominal_images=statistics["images"],
                effective_images=statistics.get("effective_images", statistics["images"] if state.adopted else None),
                maps=statistics["maps"], processed_pixels=pixels, valid_depth_pixels=statistics["valid_depth_pixels"],
                valid_depth_fraction=statistics["valid_depth_pixels"] / pixels if pixels else None,
                dense_points=statistics["dense_points"], unique_points=points.get("unique_coordinates"),
                densification_factor=points.get("densification_factor"), scene_points=scene_points,
                scene_retains_sparse_structure=sparse_structure,
                native_ply_role=statistics["ply_role"], preview_points=metrics["displayed_points"] if metrics else None,
                **(metrics["summary"] if metrics else {}),
            ))
            tables["failures"].extend(dict(experiment_id=key, stage="dense", execution_id=state.native.directory.name,
                                            log=(state.native.directory / "logs/densify.log").relative_to(batch.root).as_posix(),
                                            resumable=True, **problem) for problem in statistics["problems"])
        if manifest or state.native:
            tables["resource_summary"].append(dict(experiment_id=key, **_resources(state, metrics)))
        if state.issue:
            tables["failures"].append(dict(experiment_id=key, stage=state.issue_stage or "audit",
                                            category="validation" if state.issue_stage else "invalidated", detail=state.issue,
                                            resumable=True))
        event_base = batch.root / EXPERIMENTS / ".events" / key
        for path in sorted(event_base.glob("*.json")):
            event = d._read_json(path)
            if event["status"] == "failed":
                tables["failures"].append(dict(
                    experiment_id=key, stage=event["stage"], category=event["category"], detail=event["detail"],
                    execution_id=event.get("execution_id"), event_id=event["event_id"],
                    log=event.get("failure_source"), resumable=event.get("resumable"), recorded_at_utc=event["recorded_at_utc"],
                ))
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}, references, previews


def batch_readiness(batch, states):
    rows = [state.row() for state in states]
    completed = [row["experiment_id"] for row in rows if row["experiment_completed"]]
    failed = [row["experiment_id"] for row in rows if row["state"] == "failed"]
    expected = list(batch.configurations.experiment_id)
    pending = [key for key in expected if key not in completed and key not in failed]
    paths = [state.native.directory for state in states if state.native]
    db_paths = [state.sparse.manifest_path.parent / "database.db" for state in states if state.sparse]
    snapshots = [tuple(batch.sparse_plans[key].configuration["images"]) for key in expected]
    independent = (len(paths) == len(set(paths)) and len(db_paths) == len(set(db_paths))
                   and len(snapshots) == len(set(snapshots)))
    all_independent = independent and len(paths) == len(expected) == len(db_paths)
    all_cameras = len(rows) == len(expected) and all(row["camera_geometry_preserved"] for row in rows)
    common = batch.policy is not None and all(not state.native or state.policy_verified for state in states)
    return dict(
        expected_experiments=len(expected), completed_experiments=len(completed), failed_experiments=len(failed),
        pending_experiments=len(pending), completed_ids=completed, failed_ids=failed, pending_ids=pending,
        all_cameras_preserved=all_cameras, all_experiments_independent=all_independent,
        independence_verified_for_available=independent, common_production_policy_verified=common,
        inputs_ready_for_08h=len(completed) == len(expected) and all_cameras and all_independent and common,
    )


def _write_macros(stage, batch, tables, readiness):
    """Write macros only for individual experiments that passed the visual gate."""
    policy = batch.policy
    if not policy or not readiness["completed_ids"]:
        return
    support = tables["view_support"]
    resources = tables["resource_summary"].set_index("experiment_id")
    sparse = tables["sparse_summary"].set_index("experiment_id")
    dense = tables["dense_summary"].set_index("experiment_id")
    mains = tables["coverage_summary"].loc[lambda rows: rows.region.eq("main")].set_index("experiment_id")
    values = dict(expected=readiness["expected_experiments"], completed=readiness["completed_experiments"],
                  result_status="Completo" if readiness["inputs_ready_for_08h"] else "Parcial",
                  resolution="Nativa", max_resolution=policy.options.max_resolution,
                  fusion_filter=policy.options.fusion_filter, minimum_views=policy.arguments["--number-views-fuse"])
    for key, value in values.items():
        save_variable_as_tex(f"sfm_experiments_{key}", value, stage / "variables" / f"08g_{key}.tex", rebuild=False)
    for experiment in readiness["completed_ids"]:
        macro = "sfm_experiments_c_" + NAMES[int(experiment[1:]) - 1]
        view = support.loc[support.experiment_id.eq(experiment) & support.distinct_views.ge(2)]
        share = view.set_index("distinct_views").fraction.to_dict()
        r = resources.loc[experiment]
        metrics = dict(
            images=int(dense.at[experiment, "nominal_images"]), effective_images=int(dense.at[experiment, "effective_images"]),
            sparse_points=int(sparse.at[experiment, "points"]), dense_points=int(dense.at[experiment, "dense_points"]),
            density=mains.at[experiment, "density_per_m2"], occupancy_percent=100 * mains.at[experiment, "cell_occupancy_fraction"],
            rmse_px=sparse.at[experiment, "rmse_px"], median_residual_px=sparse.at[experiment, "median_px"],
            sparse_seconds=r.sparse_seconds, dense_seconds=r.dense_seconds, total_recorded_seconds=r.total_recorded_seconds,
            dense_peak_gib=r.dense_peak_rss_bytes / GIB if pd.notna(r.dense_peak_rss_bytes) else None,
            native_mib=r.native_bytes / 2**20 if pd.notna(r.native_bytes) else None,
        )
        metrics |= {f"{NAMES[n - 1]}_views_percent": 100 * share.get(n, 0.)
                    for n in range(2, metrics["images"] + 1)}
        for key, value in metrics.items():
            if value is not None and pd.notna(value):
                save_variable_as_tex(f"{macro}_{key}", value,
                                     stage / "variables" / f"08g_{experiment.lower()}_{key}.tex", rebuild=False)


@dataclass(frozen=True)
class Consolidation:
    root: Path
    directory: Path
    manifest: dict

    def table(self, name):
        relative = f"08g_{name}.csv"
        if relative not in self.manifest["products"]:
            raise ValueError(f"Tabela ausente da consolidação. {name}")
        return pd.read_csv(self.directory / relative)


def _consolidation_base(root):
    return ProjectPaths(root).diagnostic_stage("08_sfm/experiments") / "runs"


def consolidation_paths(root):
    """Find both legacy and current-format inventories without ranking them by age."""
    paths = ProjectPaths(root)
    return tuple(sorted(
        paths.path(path, strict=True) for base in (root / EXPERIMENTS, _consolidation_base(root))
        for path in base.glob(f"*/{MANIFEST}") if re.fullmatch(f.ID_PATTERN, path.parent.name)
    ))


def select_consolidation(root, *, require_complete=False):
    root = find_repository_root(root)
    records = {path: d._read_json(path) for path in consolidation_paths(root)}
    complete = {path: record["products"] for path, record in records.items()
                if record["readiness"]["inputs_ready_for_08h"] is True}
    candidates = complete or ({} if require_complete else
                              {path: record["products"] for path, record in records.items()})
    verified = {path: load_consolidation(root, path.parent.name, verify_sources=False) for path in candidates}
    selected = select_publication(root, "08g", candidates)
    return verified.get(selected)


def load_consolidation(root, execution_id, *, verify_sources=True):
    root = find_repository_root(root)
    if not re.fullmatch(f.ID_PATTERN, execution_id):
        raise ValueError("Identificador de consolidação inválido.")
    directories = [base / execution_id for base in (root / EXPERIMENTS, _consolidation_base(root))
                   if (base / execution_id).exists() or (base / execution_id).is_symlink()]
    if len(directories) > 1:
        raise ValueError(f"Identificador 08G presente em dois locais: {execution_id}")
    directory = directories[0] if directories else root / EXPERIMENTS / execution_id
    ProjectPaths(root).path(directory, strict=True)
    path = directory / MANIFEST
    manifest = d._read_json(path)
    if (directory.is_symlink() or path.is_symlink() or manifest["schema"] != 1
            or manifest["execution_id"] != execution_id
            or manifest["run_path"] != directory.relative_to(root).as_posix()
            or manifest["request_id"] != identity(manifest["request"])):
        raise ValueError("Identidade inválida da consolidação 08G.")
    d.verify_products(directory, manifest["products"])
    if verify_sources:
        for entry in manifest["request"]["planning_sources"].values():
            _verify_reference(root, entry)
        for entries in manifest["request"]["publications"].values():
            for entry in entries.values():
                _verify_reference(root, entry)
        for entry in manifest["request"]["policy_sources"].values():
            _verify_reference(root, entry)
        artifacts = pd.read_csv(directory / "08g_product_inventory.csv")
        for entry in artifacts.to_dict(orient="records"):
            _verify_reference(root, entry)
    return Consolidation(root, directory, manifest)


def _policy_references(batch):
    if batch.policy is None:
        return {}
    return {"approval": _reference(batch.root, batch.policy.visual_path),
            "production": _reference(batch.root, batch.policy.decision_path)}


def consolidate(batch, *, limits=BatchLimits(), progress=print):
    """Publish a versioned, possibly partial, snapshot of already existing results."""
    from . import visualizacao_experimental as figures

    root = batch.root
    base = root / EXPERIMENTS
    with d._lock(base):
        if batch.policy:
            _require_policy(batch)
        states = [inspect_experiment(batch, experiment) for experiment in select_experiments(batch)]
        readiness = batch_readiness(batch, states)
        refs = {state.experiment: _source_records(batch, state)[0] for state in states}
        preparation = next(iter(batch.sparse_plans.values()))
        planning = {path.name: _reference(root, path) for path in (
            root / PLAN_07C, root / SELECTION, root / FOOTPRINTS, preparation.publication / d.PREPARATION_MANIFEST,
        )}
        if planning[d.PREPARATION_MANIFEST]["sha256"] != preparation.manifest_sha256:
            raise ValueError("A preparação integral mudou durante a consolidação.")
        code = {Path(name).name: d._sha256(Path(name)) for name in (__file__, figures.__file__)}
        events = [path for path in (base / ".events").glob("*/*.json")]
        request = f._clean_json(dict(
            planning_sources=planning, publications=refs, policy_sources=_policy_references(batch),
            cell_metres=batch.cell_metres, grid_origin_m=[0., 0.], status=[state.row() for state in states],
            events={path.relative_to(root).as_posix(): d._sha256(path) for path in events}, code=code,
        ))
        request_id = identity(request)
        for path in consolidation_paths(root):
            old = d._read_json(path)["request"]
            if {key: value for key, value in old.items() if key != "code"} == {
                key: value for key, value in request.items() if key != "code"
            } and source_maps_match(old.get("code", {}), code):
                return load_consolidation(root, path.parent.name, verify_sources=False)
        execution_id = uuid4().hex
        reports = _consolidation_base(root)
        stage, target = reports / f".work-{execution_id}", reports / execution_id
        stage.mkdir(parents=True)
        try:
            budgets = resource_plan(batch, limits).set_index("experiment_id").to_dict(orient="index") if batch.policy else {}
            if progress:
                progress(f"Consolidação 08G · {readiness['completed_experiments']}/{readiness['expected_experiments']} configurações concluídas")
            tables, checked, previews = _collect_tables(batch, states, limits, budgets)
            if refs != checked:
                raise ValueError("As referências de origem mudaram durante a consolidação.")
            tables["execution_status"] = pd.DataFrame(request["status"])
            tables["experiment_inventory"] = batch.configurations
            tables["nominal_coverage"] = batch.footprints
            tables["resource_plan"] = resource_plan(batch, limits)
            checks = pd.read_csv(preparation.publication / "08c_check_point_configurations.csv")
            tables["reserved_checks"] = checks.loc[checks.experiment_id.isin(batch.sparse_plans) & checks.point_id.isin([33, 35, 36])]
            for name, table in tables.items():
                if len(table.columns) == 0:
                    table = pd.DataFrame(columns=["experiment_id"])
                table.to_csv(stage / f"08g_{name}.csv", index=False)
            figures.write_comparison_figures(stage / "figures", batch, tables, readiness["completed_ids"], previews)
            _write_macros(stage, batch, tables, readiness)
            record = dict(
                schema=1, execution_id=execution_id, run_path=target.relative_to(root).as_posix(),
                created_at_utc=datetime.now(timezone.utc).isoformat(), request_id=request_id, request=request,
                resolution_policy=policy_summary(batch), results_status="complete" if readiness["inputs_ready_for_08h"] else "partial",
                readiness=readiness, scientific_geometry=dict(eop_fixed=True, iop_fixed=True,
                    world_coordinates_unit="metre", normalization=False),
                spatial_support=dict(main_wkt=batch.preparation.region.wkt, context_wkt=batch.preparation.context.wkt,
                                     grid_origin_m=[0., 0.], cell_metres=batch.cell_metres),
                reuse=dict(C01=("adopted_exact_08f_publication" if states[0].adopted else "pending")),
                products=d._products(stage),
            )
            d._write_json(stage / MANIFEST, record)
            d.verify_products(stage, record["products"])
            stage.rename(target)
        except BaseException:
            if stage.is_dir():
                stage.rename(reports / f".failed-{execution_id}")
            raise
    publication = load_consolidation(root, execution_id, verify_sources=False)
    if readiness["completed_ids"]:
        ArticlePublisher(root).prepare("08g", publication.directory, article_files(publication.manifest["products"]),
                                       manifest=publication.directory / MANIFEST)
    if readiness["inputs_ready_for_08h"]:
        from .catalogo_produtos import refresh_existing_catalog

        refresh_existing_catalog(root)
    return publication


def publish_article(batch, publication):
    """Promote consolidated figures and macros of the exact currently approved results."""
    root = batch.root
    with d._lock(root / EXPERIMENTS):
        _require_policy(batch)
        original = load_consolidation(root, publication.directory.name)
        included = original.manifest["readiness"]["completed_ids"]
        if not included:
            return []
        if not original.manifest["readiness"]["inputs_ready_for_08h"]:
            paths = ProjectPaths(root)
            for path in consolidation_paths(root):
                prior = d._read_json(path)
                if prior["readiness"]["inputs_ready_for_08h"] and published_matches(paths, prior["products"]):
                    raise ValueError("O artigo já contém a publicação integral da 08G.")
        for experiment in included:
            state = inspect_experiment(batch, experiment)
            references, _ = _source_records(batch, state)
            if not state.completed or references != original.manifest["request"]["publications"][experiment]:
                raise ValueError(f"Os produtos aprovados mudaram desde a consolidação. {experiment}")
        publisher = ArticlePublisher(root)
        candidate = publisher.prepare("08g", original.directory, article_files(original.manifest["products"]),
                                      manifest=original.directory / MANIFEST)
        limited = any(row["dense_visual_status"] == "approved_with_limitations" for row in
                      original.manifest["request"]["status"] if row["experiment_id"] in included)
        updates = publisher.publish(candidate, approval_check=lambda: "approved_with_limitations" if limited else "approved")
    from .catalogo_produtos import refresh_existing_catalog

    refresh_existing_catalog(root)
    return updates
