"""Bind persisted digitizations to their review, geometric candidates and source pixels."""

from dataclasses import dataclass
from datetime import datetime
from io import StringIO
import json
from math import hypot, isclose, isfinite
from numbers import Real
import re
from time import perf_counter

import numpy as np
import pandas as pd

from .armazenamento import locked_update, read_json
from .catalogo_produtos import _check_reference
from .filtragem_nuvens import _artifact
from .geometria_digitalizacao import exact_seam_distances
from .paths import ProjectPaths
from .propostas_digitalizacao import PILOT_EXPERIMENT, STAGE, TASK_KEY, VERTEX_KEY, ProposalSettings
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference
from .revisao_digitalizacao import (
    MEASURED, REASONS, ReviewStore, _POSITION_COLUMNS, load_review_inputs, review_rasters,
    review_status, review_tables, sample_review_position,
)
from .revisao_mdt import _current_review as current_mdt_review
from .revisao_ortofotos import run_references

XY_ATOL_M = 1e-9
PIXEL_ATOL = 1e-8
VALUE_ATOL = 1e-9
CONFIRMATIONS = {"confirmed_proposal", "confirmed_alternative"}
ASSISTED = CONFIRMATIONS | {"manually_corrected"}
_FLOAT_COLUMNS = {
    "x_m", "y_m", "col_ortho", "row_ortho", "proposed_x_m", "proposed_y_m", "view_angle_deg",
    "mdt_z_m", "seam_distance_m", "seam_search_m", "support_distance_m", "support_max_edge_m",
    "support_triangle_area_m2", "correction_distance_m", "vertex_order", "pixel_col", "pixel_row",
}
_INTEGER_COLUMNS = {"vertex_order", "pixel_col", "pixel_row"}


def vertex_key(row):
    return tuple(row[name] for name in VERTEX_KEY)


def _case(key):
    return "/".join(map(str, key))


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


def _same_number(first, second, tolerance):
    if first is None or second is None:
        return first is None and second is None
    return _finite(first) and _finite(second) and isclose(first, second, rel_tol=0, abs_tol=tolerance)


def _different_fields(first, second, fields):
    differences = []
    for name in fields:
        a, b = first.get(name), second.get(name)
        tolerance = PIXEL_ATOL if name in {"col_ortho", "row_ortho"} else VALUE_ATOL
        same = _same_number(a, b, tolerance) if name in _FLOAT_COLUMNS - _INTEGER_COLUMNS else a == b
        if not same:
            differences.append(name)
    return differences


def index_observations(records, expected, phase):
    """Require one explicit decision per expected key and report all key mismatches."""
    found, duplicates = {}, set()
    for row in records:
        key = vertex_key(row)
        if key in found:
            duplicates.add(key)
        found[key] = row
    actual = set(found)
    issues = [(label, keys) for label, keys in (
        ("duplicadas", duplicates), ("ausentes", expected - actual), ("fora do plano", actual - expected),
        ("pendentes", {key for key, r in found.items() if r.get("status") == "pending"}),
    ) if keys]
    if issues:
        message = " | ".join(f"{label}: {', '.join(sorted(map(_case, keys)))}" for label, keys in issues)
        raise ValueError(f"Observações da fase {phase}: {message}.")
    return found


def _timestamp(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        raise ValueError("O instante registrado precisa indicar o fuso horário.")
    return timestamp


def audit_records(review, records, *, phase):
    """Check current human decisions against the official plan and proposal IDs."""
    expected = set(review.control if phase == "control" else review.proposals)
    indexed = index_observations(records, expected, phase)
    observations = {r["observation_id"]: r for rows in review.plan.observations.values() for r in rows}
    for key, record in indexed.items():
        task = review.tasks[key[:2]]
        proposal = review.proposals[key]
        status = record["status"]
        candidate_id = record.get("candidate_id")
        baseline_id = record.get("proposed_candidate_id")
        if (record["phase"] != phase or record["vertex_order"] != proposal["vertex_order"]
                or any(record.get(field) != value for field, value in task.products.items())
                or not isinstance(record.get("reviewer"), str) or not record["reviewer"].strip()):
            raise ValueError(f"{phase}/{_case(key)}: fase, ordem, revisor ou versão do produto incompatível.")
        if status in MEASURED:
            if any(not _finite(record.get(name)) for name in ("x_m", "y_m", "col_ortho", "row_ortho")):
                raise ValueError(f"{phase}/{_case(key)}: posição medida com coordenadas não finitas.")
            if record.get("image") not in task.images:
                raise ValueError(f"{phase}/{_case(key)}: fotografia medida fora da configuração oficial.")
        elif (status != "not_identifiable" or record.get("reason") not in REASONS
              or any(record.get(name) is not None for name in _POSITION_COLUMNS)):
            raise ValueError(f"{phase}/{_case(key)}: estado, motivo ou coordenadas de feição não identificável inválidos.")

        if phase == "control":
            if (status not in {"manually_digitized", "not_identifiable"} or record["acquisition"] != "unassisted_control"
                    or not isinstance(record.get("prior_exposure_declared"), bool) or candidate_id is not None
                    or baseline_id is not None or any(record.get(k) is not None for k in ("proposed_x_m", "proposed_y_m"))):
                raise ValueError(f"{phase}/{_case(key)}: o controle contém assistência ou declaração inválida.")
            continue
        if (record["acquisition"] != status or (candidate_id is not None) != (status in CONFIRMATIONS)
                or (status == "confirmed_proposal" and candidate_id != proposal["main_candidate_id"])
                or (status == "manually_corrected" and baseline_id is None)
                or (status == "manually_digitized" and (baseline_id is not None or proposal["main_candidate_id"] is not None))
                or (status in CONFIRMATIONS and baseline_id is None)
                or (proposal["main_candidate_id"] is not None and baseline_id != proposal["main_candidate_id"])):
            raise ValueError(f"{phase}/{_case(key)}: a decisão diverge da associação prevista com a 11A.")
        for selected_id in {candidate_id, baseline_id} - {None}:
            _audit_candidate(review, task, key, selected_id, observations)
        if baseline_id is None:
            baseline_xy = (None, None)
        else:
            baseline = review.candidates[baseline_id]
            baseline_xy = baseline["x_ortho_m"], baseline["y_ortho_m"]
        if not all(_same_number(record.get(f"proposed_{axis}_m"), value, XY_ATOL_M)
                   for axis, value in zip("xy", baseline_xy, strict=True)):
            raise ValueError(f"{phase}/{_case(key)}: posição da proposta de partida divergente.")
        if status in CONFIRMATIONS:
            candidate = review.candidates[candidate_id]
            if (record["image"] != candidate["image"] or not all(
                    _same_number(record[f"{axis}_m"], candidate[f"{axis}_ortho_m"], XY_ATOL_M) for axis in "xy")):
                raise ValueError(f"{phase}/{_case(key)}: coordenadas confirmadas ou origem divergem do candidato {candidate_id}.")
        if status == "manually_corrected":
            correction = hypot(record["x_m"] - baseline_xy[0], record["y_m"] - baseline_xy[1])
            if not _same_number(record.get("correction_distance_m"), correction, XY_ATOL_M):
                raise ValueError(f"{phase}/{_case(key)}: distância de correção divergente.")
    return indexed


def _audit_candidate(review, task, key, candidate_id, observations):
    candidate = review.candidates.get(candidate_id, {})
    proposal = review.proposals[key]
    obs = observations.get(candidate.get("observation_id"), {})
    if (not candidate or candidate_id not in proposal["compatible_ids"] or candidate.get("candidate_id") != candidate_id
            or vertex_key(candidate) != key or candidate["image"] not in task.images
            or candidate["image"] != candidate["mosaic_image"] or not candidate["mosaic_valid"]
            or not candidate["individual_valid"] or not candidate["compatible"]
            or candidate["coverage_state"] != "compatible"
            or any(candidate[field] != task.products[field] for field in ("mdt_id", "orthophoto_id"))
            or not obs or any(obs[k] != candidate[k] for k in ("building_id", "vertex_id", "image"))
            or any(obs[field] != candidate[target] for field, target in (
                ("status", "observation_status"), ("origem", "observation_origin"),
                ("history_event_id", "history_event_id"), ("history_action", "history_action"),
            ))
            or not all(_same_number(candidate[k], obs[k], PIXEL_ATOL) for k in ("row_obs", "col_obs"))
            or identity(dict(execution_id=task.products["proposal_case_id"], observation_id=obs["observation_id"],
                             root=candidate["root_index"])) != candidate_id):
        raise ValueError(f"{_case(key)}: candidato {candidate_id} ou observação fotográfica sem proveniência compatível.")
    if candidate_id == proposal["main_candidate_id"]:
        if (proposal["proposed_image"] != candidate["image"]
                or not all(_same_number(proposal[f"proposed_{axis}_m"], candidate[f"{axis}_ortho_m"], XY_ATOL_M)
                           for axis in "xy")
                or not all(_same_number(proposal[f"proposed_{axis}"], candidate[f"{axis}_ortho"], PIXEL_ATOL)
                           for axis in ("col", "row"))):
            raise ValueError(f"{_case(key)}: a sugestão principal diverge do candidato referenciado.")


def audit_history(review, snapshot):
    """Verify event metadata and track the first stored control and exposure dates."""
    latest, first_control = {}, {}
    for event, _ in snapshot.events:
        phase, task = event["phase"], tuple(event["task"])
        action, stamp = event["action"], event["timestamp"]
        _timestamp(stamp)
        records = event["records"]
        exposed = [(*task, vertex) for vertex in event["exposed"]]
        keys = [vertex_key(row) for row in records]
        if (not event["reviewer"].strip() or (action == "save") != bool(records)
                or (action == "exposure") != bool(exposed) or action not in {"save", "defer", "exposure"}
                or len(keys) != len(set(keys)) or len(exposed) != len(set(exposed))
                or (exposed and phase != "assisted")
                or any(key not in first_control for key in exposed)
                or any(row["reviewer"] != event["reviewer"] or row["timestamp"] != stamp for row in records)):
            raise ValueError(f"Histórico inválido na fase {phase}/{_case(task)}, evento {event['id']}.")
        for key in keys:
            latest[phase, key] = event["id"]
            if phase == "control":
                first_control.setdefault(key, stamp)
            elif key in review.control and key not in first_control:
                raise ValueError(f"{_case(key)}: decisão assistida registrada antes da fase de controle.")
    return latest, first_control


def _audit_csv_projection(paths, review, snapshot):
    """Match the CSV projections to the verified events, allowing float round-trips."""
    for name, frame in review_tables(review, snapshot).items():
        path = _check_reference(paths, snapshot.manifest["products"][name])
        read_args = dict(dtype=str, keep_default_na=False)
        persisted = pd.read_csv(path, **read_args)
        rebuilt = pd.read_csv(StringIO(frame.to_csv(index=False)), **read_args)
        if persisted.shape != rebuilt.shape or not persisted.columns.equals(rebuilt.columns):
            raise ValueError(f"Dimensões ou colunas de {path.name} divergem do histórico.")
        differing = []
        for column in persisted:
            a, b = persisted[column], rebuilt[column]
            equal = a.eq(b).to_numpy(copy=True)
            if column in _FLOAT_COLUMNS:
                tolerance = 0 if column in _INTEGER_COLUMNS else PIXEL_ATOL if column in {"row_ortho", "col_ortho"} else VALUE_ATOL
                values = [pd.to_numeric(series, errors="coerce").to_numpy(dtype=float) for series in (a, b)]
                equal |= np.isclose(*values, rtol=0, atol=tolerance)
            differing.extend(np.flatnonzero(~equal))
        if differing:
            row = persisted.iloc[min(differing)]
            raise ValueError(f"{path.name} diverge do histórico na linha {min(differing) + 2} ({_case(vertex_key(row))}).")


def _table_reference(paths, report, key):
    path = report.directory / f"tables/{key}.csv"
    return _reference(paths, _check_reference(paths, dict(path=paths.relative(path),
                      **report.manifest["products"][f"tables/{key}.csv"])))


def _inherited_evidence(review):
    paths = review.paths
    plan = review.plan
    mdt, mdt_path, _, mdt_policy = current_mdt_review(paths)
    ortho_path = _check_reference(paths, plan.review["manifest"])
    ortho = read_json(ortho_path)
    ortho_report = _artifact(_check_reference(paths, ortho["report"]).parent)
    mdt_report = _artifact(_check_reference(paths, mdt["report"]).parent)
    if ortho_report.manifest["request"]["runs"] != run_references(paths, plan.runs):
        raise ValueError("O relatório aprovado das costuras diverge das ortofotos vigentes.")
    mdt_table = _table_reference(paths, mdt_report, "edificacoes")
    ortho_table = _table_reference(paths, ortho_report, "cobertura")
    evidence = dict(
        mdt=dict(manifest=_reference(paths, mdt_path), report=mdt["report"], building_metrics=mdt_table,
                 current=_reference(paths, mdt_path.parent / "current.json"),
                 policy=_reference(paths, mdt_policy), policy_current=mdt["policy_current"]),
        ortho=dict(manifest=plan.review["manifest"], report=ortho["report"], coverage=ortho_table,
                   current=plan.review["current"], policy_current=ortho["policy_current"]),
    )
    tables = []
    for ref in (mdt_table, ortho_table):
        table = pd.read_csv(paths.path(ref["path"]), float_precision="round_trip").rename(columns={"region": "building_id"})
        table = table.loc[table.building_id.isin(plan.vertices)].set_index(list(TASK_KEY), verify_integrity=True)
        if set(table.index) != set(review.tasks):
            raise ValueError(f"Os diagnósticos de entrada não cobrem todas as tarefas: {ref['path']}.")
        tables.append(table.to_dict("index"))

    inherited = {}
    for key in review.tasks:
        experiment, building = key
        mdt_notes = mdt["limitations"].get(experiment, "")
        ortho_notes = ortho["limitations"].get(experiment, "")
        clauses = re.split(r"(?<=[.!?;])\s+|\s+e\s+(?=indícios\b)", " ".join((mdt_notes, ortho_notes)), flags=re.I)
        local = [part for part in clauses
                 if re.search(r"\b" + re.escape(building) + r"\b", part)]
        terrain = tables[0][key]
        orthophoto = tables[1][key]
        inherited[key] = dict(
            mdt_limitation=mdt_notes or None, orthophoto_limitation=ortho_notes or None,
            building_limitation=" ".join(local) or None,
            mdt_elevated_surface_alert=any(re.search(r"contamina|incorpora|superfícies elevadas", text, re.I) for text in local),
            reference_mdt_coverage_pct=terrain["coverage_pct"],
            reference_mdt_limited_gap_area_m2=terrain["limited_gap_area_m2"],
            reference_seam_length_m=orthophoto["seam_length_m"],
            **{name: orthophoto[name] for name in (
                "mdt_direct_fraction", "mdt_median_minus_ring_m", "mdt_distance_p95_m",
                "mdt_max_edge_p95_m", "mdt_triangle_area_p95_m2",
            )},
        )
    return evidence, inherited


@dataclass(frozen=True)
class ConsolidationInputs:
    review: object
    snapshot: object
    inventory: dict
    event_ids: dict
    first_control: dict
    sources: dict
    inherited: dict
    audit_seconds: float

    @property
    def paths(self):
        return self.review.paths


def load_consolidation_inputs(root=None):
    """Read the current review under its lock without recomputing the 11A proposals."""
    start = perf_counter()
    paths = ProjectPaths(root)
    pointer = paths.processed / STAGE / "proposals" / "production_current.json"
    proposal = _check_reference(paths, read_json(pointer))
    batch = _artifact(proposal.parent, verify=False)
    review = load_review_inputs(paths.root, settings=ProposalSettings(**batch.manifest["request"]["settings"]))
    if review.batch.path != proposal:
        raise ValueError("A proposta vigente mudou durante a leitura. Execute novamente.")
    store = ReviewStore(review)
    if not store.manifest_path.is_file():
        raise FileNotFoundError(f"A revisão vigente ainda não tem manifesto: {store.manifest_path}")
    with locked_update(paths, store.journal):
        snapshot = store._read_verified()
        reference = _reference(paths, store.manifest_path)
        _audit_csv_projection(paths, review, snapshot)
        event_ids, first_control = audit_history(review, snapshot)
        for phase, records in snapshot.records.items():
            audit_records(review, records.values(), phase=phase)
        inventory = review_status(review, snapshot)
    if not inventory["inputs_ready_for_11c"]:
        raise ValueError("O inventário da revisão não satisfaz a prontidão da etapa 11C.")
    approvals, inherited = _inherited_evidence(review)
    configurations = {}
    ortho_data = review.plan.ortho.data
    for experiment, run in review.plan.runs.items():
        terrain = review.plan.ortho.sources[experiment]
        configurations[experiment] = dict(
            configuration=terrain["configuration"], resolution_m=review.plan.ortho.grid.resolution,
            mdt=terrain, orthophoto=_reference(paths, run.path),
            orthophoto_current=(_reference(paths, ortho_data / experiment / "current.json")
                                if experiment != PILOT_EXPERIMENT else None),
            orthophoto_products={name: dict(path=paths.relative(run.directory / name), **metadata)
                                 for name, metadata in run.manifest["products"].items()},
            photographs=run.manifest["request"]["photographs"],
        )
    sources = dict(
        selection=review.plan.sources, authority=review.plan.ortho.authority, approvals=approvals,
        proposals=dict(manifest=review.batch_reference, current=_reference(paths, pointer),
                       cases=batch.manifest["request"]["cases"],
                       tables={name: dict(path=paths.relative(batch.directory / name), **metadata)
                               for name, metadata in batch.manifest["products"].items()}),
        review=dict(snapshot_id=snapshot.manifest["snapshot_id"], manifest=reference,
                    tables=snapshot.manifest["products"], events=snapshot.manifest["events"]),
        configurations=configurations,
    )
    return ConsolidationInputs(review, snapshot, inventory, event_ids, first_control, sources, inherited,
                               perf_counter() - start)


def _verify_sample(record, audit, terrain, key, candidate=None):
    position, sample = sample_review_position(audit, terrain, _case(key), record["x_m"], record["y_m"])
    bad = _different_fields(record, position, _POSITION_COLUMNS)
    if candidate:
        if not sample["compatible"] or any(candidate.get(name) != sample.get(name) for name in (
                "coverage_state", "mosaic_image", "mosaic_valid", "individual_valid", "eligible_photos",
        )):
            bad.append("candidate_radiometry")
        if any(not _same_number(candidate[name], position[name], PIXEL_ATOL) for name in ("col_ortho", "row_ortho")):
            bad.append("candidate_affine")
        if not _same_number(candidate["mosaic_view_angle_deg"], position["view_angle_deg"], VALUE_ATOL):
            bad.append("candidate_view_angle")
    if bad:
        raise ValueError(f"{record['phase']}/{_case(key)}: dados persistidos divergem do raster ({', '.join(bad)}).")
    if not all(_same_number(i, j, XY_ATOL_M) for i, j in zip(
            audit.mosaic.transform * (position["col_ortho"] + .5, position["row_ortho"] + .5),
            (record["x_m"], record["y_m"]), strict=True)):
        raise ValueError(f"{record['phase']}/{_case(key)}: a transformação afim não recompõe a posição subpixel.")
    grid, _, flags, _ = terrain
    ij = grid.pixel(record["x_m"], record["y_m"])
    return dict(source_code=sample["source_code"], eligible_photos=sample["eligible_photos"],
                local_photo_count=sample["local_photo_count"], local_source_fraction=sample["local_source_fraction"],
                local_invalid_fraction=sample["local_invalid_fraction"],
                multiple_local_photos=sample["local_photo_count"] > 1,
                valid_raster_pixel=sample["mosaic_valid"], seam_distance_review_m=record["seam_distance_m"],
                mdt_native_valid=bool(flags["valid"][ij]), mdt_main=bool(flags["main"][ij]))


def _consolidated_vertex(inputs, key, record):
    review = inputs.review
    proposal = review.proposals[key]
    selected = review.candidates.get(record.get("candidate_id"), {})
    baseline = review.candidates.get(record.get("proposed_candidate_id"), {})
    inherited = inputs.inherited[key[:2]]
    return {k: v for k, v in record.items() if k not in {"phase", "image", "mdt_z_m"}} | dict(
        radiometric_image=record["image"], mdt_z_aux_m=record["mdt_z_m"],
        proposal_image=baseline.get("image"), selected_candidate_image=selected.get("image"),
        visual_reference_image=record.get("visual_reference_image"),
        original_observation_id=selected.get("observation_id"),
        original_observation_event_id=selected.get("history_event_id"),
        original_observation_col=selected.get("col_obs"), original_observation_row=selected.get("row_obs"),
        original_observation_status=selected.get("observation_status"),
        original_observation_origin=selected.get("observation_origin"),
        main_candidate_id=proposal["main_candidate_id"], raw_proposal_x_m=proposal["proposed_x_m"],
        raw_proposal_y_m=proposal["proposed_y_m"], raw_proposal_image=proposal["proposed_image"],
        geometric_state=proposal["geometric_state"], ambiguous_11a=proposal["ambiguous"],
        candidates_11a=proposal["intersection_count"], compatible_candidates_11a=proposal["compatible_count"],
        candidate_ids_11a=json.dumps(proposal["candidate_ids"]),
        compatible_candidate_ids_11a=json.dumps(proposal["compatible_ids"]),
        digitized=record["status"] in MEASURED, review_event_id=inputs.event_ids["assisted", key],
        assistance_presented_at=inputs.snapshot.exposures.get(key),
        mdt_limitation=inherited["mdt_limitation"], building_limitation=inherited["building_limitation"],
        mdt_elevated_surface_alert=inherited["mdt_elevated_surface_alert"],
    )


def audited_experiment(inputs, experiment, audit, terrain):
    """Recover every exact XY from one mosaic, sampling categorical values by pixel."""
    snapshot, review = inputs.snapshot, inputs.review
    vertices, controls, measured = {}, {}, []
    for phase, target in (("assisted", vertices), ("control", controls)):
        keys = review.proposals if phase == "assisted" else review.control
        for key in keys:
            if key[0] != experiment:
                continue
            record = snapshot.records[phase][key]
            row = _consolidated_vertex(inputs, key, record) if phase == "assisted" else dict(record)
            row["valid_raster_pixel"] = None
            if record["status"] in MEASURED:
                candidate = review.candidates.get(record.get("candidate_id"))
                row |= _verify_sample(record, audit, terrain, key, candidate)
                measured.append(row)
            target[key] = row
    exact_seam_distances(audit, measured)
    return vertices, controls


def manual_diagnostics(review, vertices):
    """Retain per-candidate distances for unassisted final clicks without promotion."""
    expected = {key for key, p in review.proposals.items()
                if not p["compatible_count"] or (p["ambiguous"] and p["main_candidate_id"] is None)}
    measured = {key for key, row in vertices.items() if row["status"] == "manually_digitized"}
    diagnostics = []
    fields = ("geometric_state", "ambiguous_11a", "candidates_11a", "compatible_candidates_11a", "status", "x_m", "y_m",
              "radiometric_image", "view_angle_deg", "seam_distance_m", "reviewer", "notes", "review_event_id")
    for key in sorted(expected | measured):
        row = vertices[key]
        candidates = []
        for candidate_id in review.proposals[key]["candidate_ids"]:
            r = review.candidates[candidate_id]
            distance = hypot(row["x_m"] - r["x_ortho_m"], row["y_m"] - r["y_ortho_m"]) if row["digitized"] else None
            candidates.append(dict(candidate_id=candidate_id, compatible=r["compatible"], image=r["image"],
                                   distance_to_final_m=distance))
        diagnostics.append({name: row.get(name) for name in (*VERTEX_KEY, *fields)} | dict(
            expected_without_main=key in expected, manually_digitized=key in measured,
            candidate_distances=json.dumps(candidates, allow_nan=False),
        ))
    columns = [*VERTEX_KEY, *fields, "expected_without_main", "manually_digitized", "candidate_distances"]
    return pd.DataFrame(diagnostics, columns=columns), dict(
        expected_problem_keys=[list(key) for key in sorted(expected)],
        manual_keys=[list(key) for key in sorted(measured)], keys_match=expected == measured,
        expected_without_compatible=sum(not review.proposals[key]["compatible_count"] for key in expected),
        expected_ambiguous_with_compatible=sum(bool(review.proposals[key]["compatible_count"]) for key in expected),
        expected_not_manual=[list(key) for key in sorted(expected - measured)],
        unexpected_manual=[list(key) for key in sorted(measured - expected)],
    )
