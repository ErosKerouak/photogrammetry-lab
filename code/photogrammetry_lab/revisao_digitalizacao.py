"""Audit, record and resume human reviews of immutable roof digitization proposals."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from shapely import Polygon
from shapely.validation import explain_validity

from .armazenamento import file_record, json_text, locked_update, read_json
from .catalogo_produtos import _check_reference
from .interpolacao_terreno import bilinear_at_centers
from .ortorretificacao import PRODUCTS, read_terrain
from .propostas_digitalizacao import (
    STAGE, VERTEX_KEY, MosaicAudit, ProposalSettings, _check_source_snapshot, _terrain_evidence,
    load_proposals, plan_proposals, proposal_status,
)
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference, _text
from .verificacao_ortofotos import _local_position

DEFAULT_REVIEWER = "Eros Kerouak Cordeiro Pereira"
DEFAULT_NOTES = "Feição identificada visualmente na ortofoto."
REVIEW_STATES = {
    "pending": "Pendente", "confirmed_proposal": "Proposta confirmada",
    "confirmed_alternative": "Alternativa confirmada", "manually_corrected": "Corrigido com clique",
    "manually_digitized": "Medido com clique", "not_identifiable": "Não identificável",
}
MEASURED = set(REVIEW_STATES) - {"pending", "not_identifiable"}
REASONS = (
    "Oclusão pela vegetação", "Oclusão por outra estrutura", "Descontinuidade na costura",
    "Ausência da feição no mosaico", "Ambiguidade na identificação", "Deformação na ortorretificação", "Outro motivo",
)
GEOMETRIC_STATES = {
    "unique_candidate": "Proposta compatível", "seamline_review": "Próximo de costura",
    "ray_ambiguity_review": "Interseção múltipla", "multiple_candidates": "Candidatos múltiplos",
    "source_mismatch": "Origem incompatível", "invalid_coverage": "Cobertura inválida",
    "no_intersection": "Sem interseção", "no_observation": "Sem observação original",
}
_PRODUCT_COLUMNS = ("proposal_run_id", "proposal_case_id", "orthophoto_id", "mdt_id", "configuration_id")
_POSITION_COLUMNS = (
    "x_m", "y_m", "col_ortho", "row_ortho", "pixel_col", "pixel_row", "image", "view_angle_deg",
    "mdt_z_m", "mdt_valid", "seam_distance_m", "seam_search_m", "near_seamline", "near_invalid_coverage",
    "mdt_hull", "mdt_direct", "mdt_context", "support_distance_m", "support_max_edge_m", "support_triangle_area_m2",
)
RECORD_COLUMNS = (
    "phase", *VERTEX_KEY, "vertex_order", *_PRODUCT_COLUMNS, "status", "acquisition", "candidate_id",
    "proposed_candidate_id", "proposed_x_m", "proposed_y_m", *_POSITION_COLUMNS, "correction_distance_m",
    "reviewer", "notes", "reason", "reason_detail", "prior_exposure_declared", "timestamp",
)


def _rows(table):
    return table.astype(object).where(table.notna(), None).to_dict("records")


def _key(row):
    return tuple(row[field] for field in VERTEX_KEY)


@dataclass(frozen=True)
class ReviewTask:
    key: tuple
    vertices: tuple
    images: tuple
    bounds: tuple
    control_bounds: tuple
    products: dict
    issues: tuple
    limitation: str


@dataclass(frozen=True)
class ReviewInputs:
    plan: object
    batch: object
    batch_reference: dict
    tasks: dict
    proposals: dict
    candidates: dict
    control: tuple
    control_seed: int

    @property
    def paths(self):
        return self.plan.paths

    @property
    def review_base(self):
        return self.plan.base.parent / "review"

    def observations(self, task):
        return self.plan.observations[task[1]]

    def verify_current(self):
        _check_source_snapshot(self.plan)
        pointer = self.plan.base / "production_current.json"
        if read_json(pointer) != self.batch_reference:
            raise ValueError("O lote da 11A mudou. Reabra o notebook para revisar a versão vigente.")
        _check_reference(self.paths, self.batch_reference)


def load_review_inputs(root=None, *, settings=ProposalSettings()):
    """Bind the stored production queue to the current approved ortho/MDT versions."""
    plan = plan_proposals(root, settings)
    batch = load_proposals(plan, "production")
    if batch is None or not proposal_status(plan, production=batch)["inputs_ready_for_11b"]:
        raise ValueError("A revisão precisa de uma fila íntegra da 11A vinculada aos produtos aprovados vigentes.")
    contour = {(r["experiment"], r["building_id"]): r for r in _rows(batch.table("contornos"))}
    rows = _rows(batch.table("propostas"))
    proposals = {_key(r): r for r in rows}
    if len(proposals) != len(rows) or any(row["review_status"] != "pending" for row in rows):
        raise ValueError("A tabela da 11A precisa de chaves únicas e propostas pendentes.")
    candidates = {}
    for item in _rows(batch.table("candidatos")):
        vertex = _key(item)
        cid = item["candidate_id"]
        if vertex not in proposals or cid in candidates:
            raise ValueError("O identificador de candidato ou sua chave de vértice diverge da 11A.")
        candidates[cid] = item
    approval = read_json(_check_reference(plan.paths, plan.review["manifest"]))
    tasks = {}
    for row in _rows(batch.table("fila_revisao")):
        task = row["experiment"], row["building_id"]
        experiment, building = task
        run = plan.runs[experiment]
        source = plan.ortho.sources[experiment]
        vertices = tuple(json.loads(row["ordered_vertex_ids"]))
        expected = tuple(v["vertex_id"] for v in plan.vertices[building])
        images = tuple(json.loads(row["images"]))
        if (task in tasks or vertices != expected or row["expected_vertices"] != len(vertices)
                or row["proposal_run_id"] != batch.id or row["orthophoto_id"] != run.id
                or row["proposal_case_id"] != Path(batch.manifest["request"]["cases"]["/".join(task)]["path"]).parent.name
                or set(images) != set(plan.images(experiment))):
            raise ValueError(f"A tarefa {experiment}/{building} diverge do lote ou dos produtos aprovados.")
        product_ids = dict(proposal_run_id=batch.id, proposal_case_id=row["proposal_case_id"], orthophoto_id=run.id,
                           mdt_id=Path(source["mdt_manifest"]["path"]).parent.name,
                           configuration_id=source["configuration"]["configuration_id"])
        for item in plan.vertices[building]:
            key = (*task, item["vertex_id"])
            proposal = proposals.get(key)
            if proposal is None or proposal["vertex_order"] != item["vertex_order"]:
                raise ValueError(f"A ordem dos vértices de {experiment}/{building} diverge da fila.")
            ids = json.loads(proposal["candidate_ids"])
            compatibles = json.loads(proposal["compatible_ids"])
            if (len(ids) != len(set(ids)) or len(ids) != proposal["intersection_count"]
                    or len(compatibles) != proposal["compatible_count"]
                    or any(cid not in candidates or _key(candidates[cid]) != key
                           or candidates[cid]["orthophoto_id"] != run.id
                           or candidates[cid]["mdt_id"] != product_ids["mdt_id"] for cid in ids)
                    or compatibles != [cid for cid in ids if candidates[cid]["compatible"]]
                    or (proposal["main_candidate_id"] is not None
                        and (proposal["main_candidate_id"] not in compatibles or proposal["ambiguous"]))):
                raise ValueError(f"Candidatos incompatíveis com a chave {'/'.join(key)}.")
            proposal["candidate_ids"], proposal["compatible_ids"] = tuple(ids), tuple(compatibles)
        x, y = plan.centers[building]
        radius = plan.settings.recognition_radius_m + plan.settings.review_margin_m
        geometry = contour[task]
        issues = tuple(label for count, label in (
            (row["manual_vertices"], f'{row["manual_vertices"]} sem candidato compatível'),
            (row["ambiguous_vertices"], f'{row["ambiguous_vertices"]} com ambiguidade'),
            (row["seamline_vertices"], f'{row["seamline_vertices"]} perto de costura'),
            (geometry["edges_crossing_seams"], f'{geometry["edges_crossing_seams"]} arestas cruzam costuras'),
            (geometry["contour_complete"] and not geometry["contour_diagnostically_valid"], "Geometria proposta irregular"),
        ) if count)
        limitation = approval["limitations"].get(experiment, "")
        if building not in limitation:
            limitation = ""
        bounds = tuple(json.loads(row["review_bounds"]))
        plan.ortho.grid.window_for(bounds)
        tasks[task] = ReviewTask(task, vertices, images, bounds, (x-radius, y-radius, x+radius, y+radius),
                                 product_ids, issues, limitation)
    if tuple(tasks) != plan.tasks or len(proposals) != sum(len(t.vertices) for t in tasks.values()):
        raise ValueError("A fila não contém todas as tarefas e os vértices planejados.")
    sample = _rows(batch.table("amostra_controle"))
    control = tuple(_key(r) for r in sample)
    seed = batch.manifest["request"]["settings"]["control_seed"]
    if (len(control) != len(set(control)) or set(control) - set(proposals)
            or len(control) != min(len(proposals), batch.manifest["request"]["settings"]["control_sample_size"])
            or any(r["show_proposals"] is not False or r["control_seed"] != seed for r in sample)):
        raise ValueError("A amostra de controle diverge da seleção armazenada na 11A.")
    inputs = ReviewInputs(plan, batch, _reference(plan.paths, batch.path), tasks, proposals, candidates, control, seed)
    inputs.verify_current()
    return inputs


@dataclass(frozen=True)
class Choice:
    kind: str
    xy: tuple | None = None
    candidate_id: str | None = None
    notes: str = DEFAULT_NOTES
    reason: str = ""
    detail: str = ""
    prior_exposure: bool = False


@contextmanager
def review_rasters(inputs, experiment):
    """Open the approved mosaic and terrain once for a group of measurements."""
    plan = inputs.plan
    run = plan.runs[experiment]
    source = plan.ortho.sources[experiment]
    # Recheck the exact rasters consulted by this save, independently of the preview.
    files = [*PRODUCTS.values()]
    for name in files:
        _check_reference(inputs.paths, {"path": inputs.paths.relative(run.directory / name),
                                        **run.manifest["products"][name]})
    grid, values, flags = read_terrain(inputs.paths, source, plan.ortho.settings.origin)
    with ExitStack() as stack:
        audit = MosaicAudit(stack, run, plan.ortho.grid, plan.settings)
        terrain = stack.enter_context(rasterio.open(_check_reference(inputs.paths, source["mdt_support"])))
        yield audit, (grid, values, flags, terrain)


def sample_review_position(audit, terrain, key, x, y):
    """Return the persisted 11B attributes and the full 11A mosaic sample."""
    left, bottom, right, top = audit.mosaic.bounds
    if not (left <= x < right and bottom < y <= top):
        raise ValueError(f"{key} está fora do raster da ortofoto.")
    row, col = audit.mosaic.index(x, y)
    if not (0 <= row < audit.mosaic.height and 0 <= col < audit.mosaic.width):
        raise ValueError(f"{key} está fora do raster da ortofoto.")
    window = Window(col, row, 1, 1)
    code = int(audit.source.read(1, window=window)[0, 0])
    image = audit.codes.get(code)
    if not image or not audit.mosaic.dataset_mask(window=window)[0, 0]:
        raise ValueError(f"{key} está em um pixel sem cobertura radiométrica válida.")
    sample = audit.sample(image, x, y)
    grid, values, flags, raster = terrain
    z = bilinear_at_centers(values, grid, np.array([[x, y]]))[0]
    support = _terrain_evidence(SimpleNamespace(grid=grid), flags, raster, x, y)
    position = support | dict(
        x_m=x, y_m=y, col_ortho=sample["col_ortho"], row_ortho=sample["row_ortho"],
        pixel_col=col, pixel_row=row, image=image, view_angle_deg=sample["mosaic_view_angle_deg"],
        mdt_z_m=float(z) if np.isfinite(z) else None, mdt_valid=bool(np.isfinite(z)),
        seam_distance_m=sample["seam_distance_m"], seam_search_m=sample["seam_search_m"],
        near_seamline=sample["near_seamline"], near_invalid_coverage=sample["near_invalid_coverage"],
    )
    return position, sample | {"source_code": code}


def _sample_positions(inputs, task, points):
    with review_rasters(inputs, task.key[0]) as (audit, terrain):
        return {key: sample_review_position(audit, terrain, key, x, y)[0] for key, (x, y) in points.items()}


@dataclass
class ReviewSnapshot:
    manifest: dict | None = None
    records: dict = field(default_factory=lambda: {"assisted": {}, "control": {}})
    heads: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    exposures: dict = field(default_factory=dict)

    def add(self, event, reference):
        phase = event["phase"]
        task = tuple(event["task"])
        scope = phase, task
        if event["previous"] != self.heads.get(scope):
            raise ValueError("O encadeamento do histórico da tarefa diverge dos registros vigentes.")
        for record in event["records"]:
            self.records[phase][_key(record)] = record
        for vertex in event["exposed"]:
            self.exposures.setdefault((*task, vertex), event["timestamp"])
        self.events.append((event, reference))
        self.heads[scope] = event["id"]


def _outline(points):
    """Report geometry separately from human review completion."""
    complete = len(points) >= 3 and all(xy is not None for xy in points)
    if not complete:
        return False, None, None
    vertices = np.asarray(points)
    edges = np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1)
    polygon = Polygon(vertices)
    if np.any(edges <= 1e-7):
        return True, False, "Aresta de comprimento nulo."
    if not polygon.is_valid or polygon.area <= 0:
        return True, False, explain_validity(polygon)
    return True, True, None


def review_tables(inputs, snapshot):
    """Expose flat, phase-specific observation tables and the decision inventory."""
    records = snapshot.records
    current = []
    for phase, keys in (("assisted", tuple(inputs.proposals)), ("control", inputs.control)):
        for key in keys:
            task = inputs.tasks[key[:2]]
            base = dict(zip(VERTEX_KEY, key, strict=True)) | task.products | {
                "phase": phase, "vertex_order": inputs.proposals[key]["vertex_order"], "status": "pending",
            }
            current.append(base | records[phase].get(key, {}) | {"assistance_presented_at": snapshot.exposures.get(key)})
    history = []
    for event, _ in snapshot.events:
        meta = {name: event[name] for name in ("phase", "action", "reviewer", "timestamp", "previous")}
        meta.update(event_id=event["id"], experiment=event["task"][0], building_id=event["task"][1],
                    exposed_vertices=json.dumps(event["exposed"]), proposal_run_id=inputs.batch.id)
        history.extend([meta | record for record in event["records"]] or [meta])
    return {
        "observacoes_ortofotos": pd.DataFrame([r for r in records["assisted"].values() if r["status"] in MEASURED],
                                             columns=RECORD_COLUMNS),
        "observacoes_controle": pd.DataFrame([
            r | {"assistance_presented_at": snapshot.exposures.get(key)} for key, r in records["control"].items()
            if r["status"] in MEASURED
        ], columns=(*RECORD_COLUMNS, "assistance_presented_at")),
        "estado_revisao": pd.DataFrame(current, columns=(*RECORD_COLUMNS, "assistance_presented_at")),
        "historico_revisao": pd.DataFrame(history, columns=(*RECORD_COLUMNS, "event_id", "action", "previous", "exposed_vertices")),
    }


def _task_state(task, records):
    return sum((*task.key, v) in records for v in task.vertices)


def review_status(inputs, snapshot):
    """Count persisted decisions and distinguish reviewed tasks from complete contours."""
    assisted, control = snapshot.records["assisted"], snapshot.records["control"]
    counts = Counter(record["status"] for record in assisted.values())
    by_task = [_task_state(task, assisted) for task in inputs.tasks.values()]
    complete = sum(n == len(task.vertices) for n, task in zip(by_task, inputs.tasks.values(), strict=True))
    outlines = sum(all(assisted.get((*task.key, v), {}).get("status") in MEASURED for v in task.vertices)
                   for task in inputs.tasks.values())
    control_not_identifiable = sum(r["status"] == "not_identifiable" for r in control.values())
    return dict(
        inputs_11a_valid=True, proposal_version_verified=True, proposal_run_id=inputs.batch.id,
        expected_digitization_cases=len(inputs.proposals), expected_review_tasks=len(inputs.tasks),
        expected_vertices=len(inputs.proposals), expected_tasks=len(inputs.tasks),
        confirmed_proposals=counts["confirmed_proposal"], confirmed_alternatives=counts["confirmed_alternative"],
        manually_corrected=counts["manually_corrected"], manually_digitized=counts["manually_digitized"],
        not_identifiable=counts["not_identifiable"], pending=len(inputs.proposals) - len(assisted),
        reviewed_tasks=complete, completed_tasks=complete, partially_reviewed_tasks=sum(n > 0 for n in by_task) - complete,
        pending_tasks=len(inputs.tasks) - complete, complete_contours=outlines,
        control_expected=len(inputs.control), control_measured=len(control) - control_not_identifiable,
        control_not_identifiable=control_not_identifiable, control_pending=len(inputs.control) - len(control),
        all_cases_reviewed=bool(inputs.tasks) and complete == len(inputs.tasks),
        all_control_cases_reviewed=len(control) == len(inputs.control),
        review_history_available=bool(snapshot.events),
        measurement_provenance_available=any(r.get("image") for phase in (assisted, control) for r in phase.values()),
        reference_xyz_used=False, source_products_preserved=True,
        inputs_ready_for_11c=bool(inputs.tasks) and complete == len(inputs.tasks) and len(control) == len(inputs.control),
    )


class ReviewStore:
    """Commit an immutable history event and its verified current tables atomically."""

    def __init__(self, inputs):
        self.inputs = inputs
        self.paths = inputs.paths
        self.directory = inputs.review_base / inputs.batch.id
        self.manifest_path = self.directory / "manifest.json"
        self.journal = self.directory / ".update"

    def other_versions(self):
        return tuple(p.parent.name for p in sorted(self.directory.parent.glob("*/manifest.json"))
                     if p != self.manifest_path)

    def read(self):
        if not self.directory.exists():
            return ReviewSnapshot()
        with locked_update(self.paths, self.journal):
            return self._read_verified()

    def _read_verified(self):
        if self.manifest_path.is_symlink():
            raise ValueError("O manifesto da revisão precisa ser um arquivo físico.")
        if not self.manifest_path.is_file():
            return ReviewSnapshot()
        data = read_json(self.manifest_path)
        identity_fields = {k: v for k, v in data.items() if k != "snapshot_id"}
        if (data.get("schema") != 1 or data.get("stage") != "11b_roof_review"
                or data.get("proposal") != self.inputs.batch_reference or data.get("control_seed") != self.inputs.control_seed
                or data.get("snapshot_id") != identity(identity_fields)):
            raise ValueError("O inventário da revisão está vinculado a outra versão ou perdeu a integridade.")
        if set(data["products"]) != {
            "observacoes_ortofotos", "observacoes_controle", "estado_revisao", "historico_revisao",
        }:
            raise ValueError("O manifesto da revisão está sem as tabelas vigentes.")
        for table, reference in data["products"].items():
            if _check_reference(self.paths, reference) != self.directory / f"{table}.csv":
                raise ValueError("O manifesto aponta para uma tabela de outra revisão.")
        snapshot = ReviewSnapshot(manifest=data)
        seen = set()
        for reference in data["events"]:
            path = _check_reference(self.paths, reference)
            event = read_json(path)
            phase, task, eid = event["phase"], tuple(event["task"]), event["id"]
            if (phase not in snapshot.records or task not in self.inputs.tasks or eid in seen
                    or eid != identity({k: v for k, v in event.items() if k != "id"})
                    or path != self.directory / "history" / phase / f"{eid}.json"):
                raise ValueError("Um registro histórico não corresponde ao manifesto da revisão.")
            allowed = self.inputs.tasks[task]
            for record in event["records"]:
                rk = _key(record)
                status = record["status"]
                if (rk[:2] != task or rk[2] not in allowed.vertices or record["phase"] != phase
                        or (phase == "control" and (rk not in self.inputs.control or status not in {
                            "not_identifiable", "manually_digitized"}))
                        or any(record.get(k) != v for k, v in allowed.products.items())
                        or (status in MEASURED and (not record.get("image") or not np.isfinite([
                            record.get(k, np.nan) if record.get(k) is not None else np.nan
                            for k in ("x_m", "y_m", "col_ortho", "row_ortho")
                        ]).all()))
                        or (status == "not_identifiable" and any(record.get(k) is not None for k in _POSITION_COLUMNS))
                        or status not in MEASURED | {"not_identifiable"}):
                    raise ValueError("Uma observação histórica possui coordenadas, estado ou produto inválidos.")
            snapshot.add(event, reference)
            seen.add(eid)
        return snapshot

    def _records_for(self, snapshot, phase, task, choices, reviewer, timestamp):
        coordinates, records = {}, {}
        for vertex, choice in choices.items():
            key = (*task.key, vertex)
            if vertex not in task.vertices or (phase == "control" and key not in self.inputs.control):
                raise ValueError(f"{vertex} está fora desta tarefa.")
            if phase == "assisted" and key in self.inputs.control and key not in snapshot.records["control"]:
                raise ValueError(f"Revise {vertex} na amostra de controle antes de apresentar sua assistência.")
            proposal = self.inputs.proposals[key]
            previous = snapshot.records[phase].get(key, {})
            candidate = None
            base_candidate = None
            if phase == "assisted":
                baseline = proposal["main_candidate_id"] or previous.get("proposed_candidate_id")
                base_candidate = self.inputs.candidates.get(baseline)
            if choice.kind in {"proposal", "alternative"}:
                if phase != "assisted" or choice.candidate_id not in proposal["compatible_ids"]:
                    raise ValueError(f"{vertex} precisa de um candidato radiometricamente compatível nesta tarefa.")
                candidate = self.inputs.candidates[choice.candidate_id]
                if choice.kind == "proposal" and (
                    proposal["ambiguous"] or choice.candidate_id != proposal["main_candidate_id"] or previous
                ):
                    raise ValueError(f"{vertex} exige uma decisão explícita ou já possui um registro vigente.")
                coordinates[vertex] = candidate["x_ortho_m"], candidate["y_ortho_m"]
                status = "confirmed_proposal" if choice.kind == "proposal" else "confirmed_alternative"
                base_candidate = base_candidate or candidate
            elif choice.kind == "click":
                coordinates[vertex] = _local_position(choice.xy)
                status = "manually_corrected" if base_candidate else "manually_digitized"
            elif choice.kind == "not_identifiable":
                if choice.reason not in REASONS:
                    raise ValueError("Selecione o motivo da não identificação.")
                if choice.reason == "Outro motivo":
                    _text(choice.detail, "a descrição do outro motivo")
                status = "not_identifiable"
            else:
                raise ValueError("A ação selecionada é inválida para o registro.")
            records[vertex] = dict(zip(VERTEX_KEY, key, strict=True)) | task.products | {
                "phase": phase, "vertex_order": proposal["vertex_order"], "status": status,
                "acquisition": "unassisted_control" if phase == "control" else status,
                "candidate_id": choice.candidate_id if candidate else None,
                "proposed_candidate_id": base_candidate["candidate_id"] if base_candidate else None,
                "proposed_x_m": base_candidate["x_ortho_m"] if base_candidate else None,
                "proposed_y_m": base_candidate["y_ortho_m"] if base_candidate else None,
                "reviewer": reviewer, "notes": _text(choice.notes, "as observações da revisão"), "timestamp": timestamp,
                "reason": choice.reason.strip() or None, "reason_detail": choice.detail.strip() or None,
                "prior_exposure_declared": bool(choice.prior_exposure) if phase == "control" else None,
            } | dict.fromkeys(_POSITION_COLUMNS)
        samples = _sample_positions(self.inputs, task, coordinates) if coordinates else {}
        for vertex, measured in samples.items():
            record = records[vertex]
            if record["candidate_id"] and self.inputs.candidates[record["candidate_id"]]["image"] != measured["image"]:
                raise ValueError(f"A proveniência atual do candidato de {vertex} diverge da fotografia aprovada.")
            record.update(measured)
            if record["status"] == "manually_corrected":
                record["correction_distance_m"] = float(np.hypot(
                    record["x_m"] - record["proposed_x_m"], record["y_m"] - record["proposed_y_m"],
                ))
        return list(records.values())

    def commit(self, phase, task, *, expected, choices=None, reviewer, action="save", exposed=()):
        """Check for concurrent edits and re-read the event and tables before acknowledging it."""
        choices = choices or {}
        reviewer = _text(reviewer, "o nome do pesquisador")
        if (phase not in {"assisted", "control"} or task not in self.inputs.tasks
                or action not in {"save", "defer", "exposure"} or (action == "save") != bool(choices)
                or (action == "exposure") != bool(exposed) or (exposed and phase != "assisted")):
            raise ValueError("A ação de revisão não corresponde à tarefa ou fase.")
        request = identity(dict(phase=phase, task=task, expected=expected, reviewer=reviewer, action=action,
                                choices={v: asdict(choice) for v, choice in choices.items()}, exposed=exposed))
        with locked_update(self.paths, self.journal) as update:
            self.inputs.verify_current()
            snapshot = self._read_verified()
            current = snapshot.heads.get((phase, task))
            if current != expected:
                earlier = next((event for event, _ in reversed(snapshot.events) if event["id"] == current), None)
                if earlier and earlier["request"] == request:
                    # The commit completed on disk before a previous read-back returned.
                    return snapshot
                raise ValueError("A tarefa mudou em outra sessão. Atualize o inventário antes de corrigir o registro vigente.")
            if any((*task, v) not in snapshot.records["control"] for v in exposed):
                raise ValueError("A amostra de controle deste vértice ainda está pendente.")

            timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            task_info = self.inputs.tasks[task]
            records = self._records_for(snapshot, phase, task_info, choices, reviewer, timestamp)
            event = dict(phase=phase, task=list(task), request=request, action=action, previous=expected,
                         reviewer=reviewer, timestamp=timestamp, exposed=list(exposed), records=records)
            event["id"] = identity(event)
            path = self.directory / "history" / phase / f"{event['id']}.json"
            with TemporaryDirectory(prefix="work-", dir=update.directory) as temporary:
                work = Path(temporary)
                staged = work / "event.json"
                staged.write_text(json_text(event), encoding="utf-8")
                ref = {"path": self.paths.relative(path), **file_record(staged)}
                snapshot.add(event, ref)
                changes = {path: staged}
                products = {}
                for name, table in review_tables(self.inputs, snapshot).items():
                    staged_table = work / f"{name}.csv"
                    staged_table.write_text(table.to_csv(index=False), encoding="utf-8")
                    target = self.directory / staged_table.name
                    changes[target] = staged_table
                    products[name] = {"path": self.paths.relative(target), **file_record(staged_table)}
                manifest = dict(schema=1, stage="11b_roof_review", proposal=self.inputs.batch_reference,
                                control_seed=self.inputs.control_seed, events=[r for _, r in snapshot.events], products=products)
                manifest["snapshot_id"] = identity(manifest)
                staged_manifest = work / "manifest.json"
                staged_manifest.write_text(json_text(manifest), encoding="utf-8")
                changes[self.manifest_path] = staged_manifest
                update.replace(changes)
            persisted = self._read_verified()
            if persisted.manifest != manifest or persisted.events[-1] != (event, ref):
                raise ValueError("A releitura divergiu da gravação. A tarefa e seus cliques foram mantidos na sessão.")
            return persisted


class DigitizationSession:
    """Keep in-memory clicks separate from explicit decisions and confirmed records."""

    def __init__(self, store):
        self.store, self.inputs = store, store.inputs
        self.snapshot = store.read()
        self.drafts = {}
        self.staged = {}
        self.intent_heads = {}
        self.phase = "control" if any(k not in self.snapshot.records["control"] for k in self.inputs.control) else "assisted"
        self.select_first(self.phase)

    @property
    def task(self):
        return self.inputs.tasks[self.key[:2]]

    @property
    def scope(self):
        return self.phase, self.task.key

    @property
    def vertex(self):
        return (*self.task.key, self.vertex_id)

    @property
    def vertices(self):
        return (self.key[-1],) if self.phase == "control" else self.task.vertices

    @property
    def records(self):
        return self.snapshot.records[self.phase]

    def keys(self, phase=None):
        return self.inputs.control if (phase or self.phase) == "control" else tuple(self.inputs.tasks)

    def eligible(self, vertex):
        return self.phase == "control" or vertex not in self.inputs.control or vertex in self.snapshot.records["control"]

    def remaining(self, key):
        if len(key) == 3:
            return (key[-1],) if key not in self.snapshot.records["control"] else ()
        return tuple(v for v in self.inputs.tasks[key].vertices if (*key, v) not in self.snapshot.records["assisted"])

    def select_first(self, phase):
        keys = self.keys(phase)
        self.select(phase, next((key for key in keys if self.remaining(key)), keys[0]))

    def select(self, phase, key):
        if phase not in {"assisted", "control"} or key not in self.keys(phase):
            raise ValueError("Selecione uma tarefa da fase vigente.")
        self.phase, self.key = phase, key
        self.vertex_id = (self.remaining(key) or self.vertices)[0]

    def select_vertex(self, vertex):
        if vertex not in self.vertices:
            raise ValueError("Selecione um vértice ativo da tarefa.")
        self.vertex_id = vertex

    def next_pending(self, keys=None):
        keys = tuple(keys or self.keys())
        if self.key in keys:
            i = keys.index(self.key)
            keys = keys[i+1:] + keys[:i]
        following = next((k for k in keys if k != self.key and self.remaining(k)), None)
        if following:
            self.select(self.phase, following)
        return following is not None

    def _edit_key(self):
        if not self.eligible(self.vertex):
            raise ValueError("Primeiro revise este vértice na amostra de controle.")
        self.intent_heads.setdefault(self.scope, self.snapshot.heads.get(self.scope))
        return self.phase, self.vertex

    def capture(self, xy):
        point = _local_position(xy)
        key = self._edit_key()
        if key in self.staged:
            raise ValueError("Limpe a alternativa em espera antes de capturar um novo clique.")
        self.drafts[key] = point

    def choose(self, candidate_id, *, notes, reason=""):
        if self.phase != "assisted" or candidate_id not in self.inputs.proposals[self.vertex]["compatible_ids"]:
            raise ValueError("Escolha um candidato compatível deste vértice para registrar a alternativa.")
        key = self._edit_key()
        if key in self.drafts:
            raise ValueError("Limpe o clique em espera antes de escolher a alternativa.")
        self.staged[key] = Choice("alternative", candidate_id=candidate_id, notes=notes, reason=reason)

    def current_drafts(self):
        group = self.task.key
        return {v[-1]: xy for (phase, v), xy in self.drafts.items()
                if phase == self.phase and v[:2] == group and v[-1] in self.vertices}

    def current_staged(self):
        group = self.task.key
        return {v[-1]: choice for (phase, v), choice in self.staged.items()
                if phase == self.phase and v[:2] == group and v[-1] in self.vertices}

    def clear(self):
        key = self.phase, self.vertex
        self.drafts.pop(key, None)
        self.staged.pop(key, None)
        if not self._has_scope_edits():
            self.intent_heads.pop(self.scope, None)

    def _has_scope_edits(self):
        return any(phase == self.phase and key[:2] == self.task.key for phase, key in (*self.drafts, *self.staged))

    def refresh(self):
        self.inputs.verify_current()
        self.snapshot = self.store.read()
        return review_status(self.inputs, self.snapshot)

    def _commit(self, reviewer, *, choices=None, action="save", exposed=()):
        scope = self.scope
        expected = self.intent_heads.get(scope, self.snapshot.heads.get(scope))
        snapshot = self.store.commit(self.phase, self.task.key, expected=expected, reviewer=reviewer,
                                     choices=choices, action=action, exposed=exposed)
        self.snapshot = snapshot
        for vertex in choices or ():
            key = self.phase, (*self.task.key, vertex)
            self.drafts.pop(key, None)
            self.staged.pop(key, None)
        if self._has_scope_edits():
            self.intent_heads[scope] = snapshot.heads.get(scope)
        else:
            self.intent_heads.pop(scope, None)

    def save_vertex(self, reviewer, *, notes, reason="", prior_exposure=False):
        key = self.phase, self.vertex
        if key in self.drafts:
            choice = Choice("click", xy=self.drafts[key], notes=notes, reason=reason, prior_exposure=prior_exposure)
        elif key in self.staged:
            choice = self.staged[key]
        else:
            raise ValueError("Capture um clique ou escolha uma alternativa antes de salvar a posição.")
        self._commit(reviewer, choices={self.vertex_id: choice})

    def save_staged(self, reviewer):
        choices = self.current_staged()
        if not choices:
            raise ValueError("Use Salvar vértice para confirmar um clique capturado.")
        self._commit(reviewer, choices=choices)

    def mark_unidentifiable(self, reviewer, *, notes, reason, detail="", prior_exposure=False):
        key = self.phase, self.vertex
        if key in self.drafts or key in self.staged:
            raise ValueError("Limpe a posição em espera antes de registrar a não identificação.")
        self._commit(reviewer, choices={self.vertex_id: Choice(
            "not_identifiable", notes=notes, reason=reason, detail=detail, prior_exposure=prior_exposure,
        )})

    def principal_choices(self, notes):
        if self.phase != "assisted":
            return {}
        choices = {}
        for vertex in self.task.vertices:
            key = (*self.task.key, vertex)
            edit = self.phase, key
            if not self.eligible(key) or key in self.records or edit in self.drafts or edit in self.staged:
                continue
            row = self.inputs.proposals[key]
            if not row["ambiguous"] and row["main_candidate_id"]:
                choices[vertex] = Choice("proposal", candidate_id=row["main_candidate_id"], notes=notes)
        return choices

    def confirm_contour(self, reviewer, *, notes, keys=None):
        choices = self.principal_choices(notes) | self.current_staged()
        if self.phase != "assisted" or not choices:
            raise ValueError("As pendências exigem clique, escolha de candidato ou justificativa de não identificação.")
        self._commit(reviewer, choices=choices)
        remaining = self.remaining(self.key)
        advanced = not remaining and not self._has_scope_edits() and self.next_pending(keys)
        return len(choices), remaining, advanced

    def defer(self, reviewer, *, keys=None):
        self._commit(reviewer, action="defer")
        return self.next_pending(keys)

    def note_exposure(self, reviewer):
        if self.phase == "assisted":
            vertices = tuple(key[2] for key in self.inputs.control if key[:2] == self.task.key
                             and self.eligible(key) and key not in self.snapshot.exposures
                             and self.inputs.proposals[key]["candidate_ids"])
            if vertices:
                self._commit(reviewer, action="exposure", exposed=vertices)
