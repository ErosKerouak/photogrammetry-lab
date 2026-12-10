"""Bind the 09B pilot choice and consolidated review to verified artifacts."""

from pathlib import Path

import numpy as np
import pandas as pd

from .armazenamento import file_record, locked_update, read_json
from .catalogo_produtos import EXPERIMENTS, ProductCatalog, _check_reference, _status
from .classificacao_terreno import (CANDIDATES, CLASS_FILE, GRID_FILE, STAGE, _current_path, _method, _method_matches,
                                   load_classification)
from .etapa_09a import PILOT_EXPERIMENTS, STAGE as STAGE_09A, _catalog_source, _write_pointer
from .filtragem_nuvens import _artifact
from .reconstrucao_telhados import identity
from .revisao_sfm import APPROVED


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Informe {label}.")
    return value.strip()


def _reference(paths, path):
    return dict(path=paths.relative(path), **file_record(path))


def _read_decision(paths, pointer, directory):
    if not pointer.is_file():
        return None
    path = _check_reference(paths, read_json(pointer))
    if path.parent != directory or path.is_symlink():
        raise ValueError("Referência de decisão 09B incompatível.")
    record = read_json(path)
    if identity(record) != path.stem:
        raise ValueError("A identidade da decisão 09B diverge de seu conteúdo.")
    return record, path


def _save_decision(paths, directory, pointer, record):
    with locked_update(paths, directory / ".update") as update:
        destination = directory / f"{identity(record)}.json"
        _write_pointer(update, destination, record)
        _write_pointer(update, pointer, _reference(paths, destination))
    return record


def _evidence(plan, name, run):
    return dict(run=_reference(plan.paths, run.path),
                current=_reference(plan.paths, _current_path(plan, name, run.manifest["request"]["candidate"])),
                characterization=_reference(plan.paths, plan.terrain.data / name / "current.json"))


def _still_current(paths, evidence):
    for key in ("current", "characterization"):
        ref = evidence[key]
        path = paths.path(ref["path"])
        if not path.is_file() or _reference(paths, path) != ref:
            return False
    return True


def _verify_run(paths, evidence, name, candidate, source):
    if not _still_current(paths, evidence):
        raise ValueError(f"A classificação ou a caracterização de {name} mudou.")
    path = _check_reference(paths, evidence["run"])
    if path.parent.parent != paths.processed / STAGE / name / candidate:
        raise ValueError(f"Classificação localizada fora da configuração {name}.")
    run = _artifact(path.parent)
    request = run.manifest["request"]
    current = read_json(paths.path(evidence["current"]["path"]))
    characterized = read_json(paths.path(evidence["characterization"]["path"]))
    if (request["stage"] != "09b_classification" or request["experiment_id"] != name
            or request["candidate"] != candidate or request["source"] != source
            or request["pipeline"] != CANDIDATES[candidate] or not _method_matches(candidate, request["method"])
            or request["characterization"] != characterized or evidence["run"] != current
            or run.manifest["result"]["worker"].get("point_identity_verified") is not True):
        raise ValueError(f"Vínculos científicos da classificação incompatíveis em {name}.")
    return run


def select_policy(plan, *, candidate, pilot_runs, reviewer, notes, minimum_main_ground_area_fraction):
    """Record one explicit choice based on the three independently processed pilots."""
    plan.require_ready()
    if (candidate not in CANDIDATES or set(pilot_runs) != set(PILOT_EXPERIMENTS)
            or not np.isfinite(minimum_main_ground_area_fraction) or not 0 < minimum_main_ground_area_fraction <= 1):
        raise ValueError("Selecione a combinação, os IDs dos três pilotos e a fração mínima da área observada.")
    evidence = {}
    for name in PILOT_EXPERIMENTS:
        run = load_classification(plan, name, candidate)
        if run is None or pilot_runs[name] != run.id:
            raise ValueError(f"Informe o ID da combinação {candidate} efetivamente revisada em {name}.")
        evidence[name] = _evidence(plan, name, run)
    record = dict(stage="09b_policy", candidate=candidate, pdal=plan.backend.signature, method=_method(candidate),
                  pipeline=CANDIDATES[candidate], upstream=plan.terrain.upstream, grid=plan.terrain.grid_record(),
                  pilots=evidence, reviewer=_text(reviewer, "o revisor"), notes=_text(notes, "a justificativa"),
                  minimum_main_ground_area_fraction=float(minimum_main_ground_area_fraction))
    return _save_decision(plan.paths, plan.data / "policies", plan.data / "policy_current.json", record)


def load_policy(plan):
    loaded = _read_decision(plan.paths, plan.data / "policy_current.json", plan.data / "policies")
    if loaded is None:
        return None
    policy, _ = loaded
    if (not plan.inputs_ready or policy["upstream"] != plan.terrain.upstream
            or policy["grid"] != plan.terrain.grid_record() or not _method_matches(policy["candidate"], policy["method"])
            or policy["pipeline"] != CANDIDATES[policy["candidate"]]
            or (plan.backend and policy["pdal"] != plan.backend.signature)):
        raise ValueError("A política de classificação não corresponde às dependências vigentes.")
    for name, evidence in policy["pilots"].items():
        _verify_run(plan.paths, evidence, name, policy["candidate"], plan.terrain.sources[name])
    return policy


def _sufficient(run, policy):
    coverage = run.manifest["result"]["regions"]["main"]["coverage"]
    return (coverage["ground_cell_hull_area_m2"] > 0 and coverage["observed_ground_area_fraction"]
            >= policy["minimum_main_ground_area_fraction"])


def record_review(plan, *, reviewed_runs, decisions, reviewer, notes, limitations=None, unresolved=None,
                  refresh_catalog=True):
    """Record one explicit eight-configuration decision, including any blocking issues."""
    plan.require_ready()
    policy = load_policy(plan)
    if policy is None or set(reviewed_runs) != set(EXPERIMENTS) or set(decisions) != set(EXPERIMENTS):
        raise ValueError("Informe as oito classificações da política vigente e a decisão de cada configuração.")
    limitations, unresolved = limitations or {}, unresolved or {}
    if not (set(limitations) | set(unresolved)) <= set(EXPERIMENTS):
        raise ValueError("Registre limitações e pendências nas configurações C01–C08.")
    limitations = {name: _text(value, "a limitação") for name, value in limitations.items()}
    unresolved = {name: _text(value, "a pendência científica") for name, value in unresolved.items()}
    evidence = {}
    for name in EXPERIMENTS:
        run = load_classification(plan, name, policy["candidate"])
        status = decisions[name]
        if run is None or reviewed_runs[name] != run.id or status not in {*APPROVED, "blocked", "rejected"}:
            raise ValueError(f"Informe o ID vigente e a decisão explícita de {name}.")
        if status in APPROVED and (name in unresolved or not _sufficient(run, policy)):
            raise ValueError(f"{name} tem uma pendência científica ou suporte espacial insuficiente.")
        if ((status == "approved_with_limitations" and name not in limitations)
                or (status in {"blocked", "rejected"} and name not in unresolved)):
            raise ValueError(f"Descreva a limitação ou pendência que fundamenta a decisão de {name}.")
        evidence[name] = _evidence(plan, name, run)
    policy_pointer = plan.data / "policy_current.json"
    record = dict(stage="09b_consolidated_review", policy_id=identity(policy),
                  policy_current=_reference(plan.paths, policy_pointer), policy_record=read_json(policy_pointer),
                  experiments=evidence, decisions=decisions, reviewer=_text(reviewer, "o revisor"),
                  notes=_text(notes, "a justificativa consolidada"), limitations=limitations, unresolved=unresolved)
    directory = plan.paths.reviews(STAGE)
    output = _save_decision(plan.paths, directory, directory / "current.json", record)
    if refresh_catalog:
        ProductCatalog(plan.paths.root).refresh()
    return output


def _review_context(paths):
    directory = paths.reviews(STAGE)
    loaded = _read_decision(paths, directory / "current.json", directory)
    if loaded is None:
        return None
    record, decision = loaded
    current = paths.path(record["policy_current"]["path"])
    if not current.is_file() or _reference(paths, current) != record["policy_current"]:
        return None
    policy = read_json(_check_reference(paths, record["policy_record"]))
    if (record["stage"] != "09b_consolidated_review" or identity(policy) != record["policy_id"]
            or not _method_matches(policy["candidate"], policy["method"])
            or policy["pipeline"] != CANDIDATES[policy["candidate"]]
            or any(not _still_current(paths, item) for item in policy["pilots"].values())):
        return None
    return record, policy, decision


def add_classification_products(paths, catalog):
    """Expose only scientifically approved classifications with current provenance."""
    if catalog["filtering"].get("readiness", {}).get("inputs_ready_for_09") is not True:
        return
    context = _review_context(paths)
    if context is None:
        return
    record, policy, decision = context
    if policy["upstream"]["policy"] != catalog["filtering"]["policy"]:
        return
    sources = {name: _catalog_source(entry) for name, entry in catalog["experiments"].items()}
    for name, evidence in policy["pilots"].items():
        run = _verify_run(paths, evidence, name, policy["candidate"], sources[name])
        if run.manifest["request"]["pdal"] != policy["pdal"]:
            raise ValueError(f"Ambiente PDAL divergente do piloto revisado em {name}.")
    for name, entry in catalog["experiments"].items():
        evidence = record["experiments"][name]
        status = record["decisions"][name]
        if status not in APPROVED or name in record["unresolved"] or not _still_current(paths, evidence):
            continue
        run = _verify_run(paths, evidence, name, policy["candidate"], sources[name])
        if not _sufficient(run, policy) or run.manifest["request"]["pdal"] != policy["pdal"]:
            continue
        tracked = {
            "review": _reference(paths, decision), "review_current": _reference(paths, decision.parent / "current.json"),
            "policy": record["policy_record"], "policy_current": record["policy_current"], **evidence,
            "characterization_manifest": run.manifest["request"]["characterization"],
        }
        for pilot, details in policy["pilots"].items():
            tracked.update({f"pilot_{pilot}_{k}": v for k, v in details.items()})
        entry["dependencies"].update({f"classification_{k}": v for k, v in tracked.items()})
        for product, filename in (("ground_classification", CLASS_FILE), ("ground_classification_support", GRID_FILE)):
            access = {"stable_path": paths.relative(paths.experiments / name / filename)} if filename == CLASS_FILE else {}
            entry["products"][product] = _status(
                "technically_valid", status, stage="09B", kind="file", path=paths.relative(run.directory / filename),
                manifest=evidence["run"], decision=_reference(paths, decision), policy_id=record["policy_id"],
                limitations=[record["limitations"][name]] if name in record["limitations"] else [],
                **run.manifest["products"][filename], **access,
            )


def classification_status(plan):
    """Derive pilot and production readiness from the active, verified products."""
    issues = list(plan.issues)
    policy, review = None, None
    try:
        policy = load_policy(plan)
        review = _review_context(plan.paths) if policy else None
    except (OSError, ValueError, KeyError, TypeError) as failure:
        issues.append(str(failure))
    rows = []
    for name in EXPERIMENTS:
        for candidate in CANDIDATES:
            selected = bool(policy and policy["candidate"] == candidate)
            row = dict(experiment_id=name, candidate=candidate, state="pending", selected=selected,
                       identity_verified=False)
            try:
                run = load_classification(plan, name, candidate)
                if run is not None:
                    row.update(state="classified", id=run.id,
                               identity_verified=run.manifest["result"]["worker"]["point_identity_verified"])
                    if selected and review and review[1] == policy and _still_current(plan.paths, review[0]["experiments"][name]):
                        reviewed = review[0]["decisions"][name]
                        if reviewed not in APPROVED or _sufficient(run, policy):
                            row["state"] = reviewed
                elif plan.inputs_ready:
                    logs = plan.diagnostics / "logs" / name / candidate
                    last = max((read_json(path) for path in logs.glob("*.json")),
                               key=lambda value: value["recorded_at_utc"], default=None)
                    if last and last["state"] == "failed":
                        row.update(state="failed", issue=last["issue"])
            except (OSError, ValueError, KeyError, TypeError) as failure:
                row.update(state="invalid", issue=str(failure))
            rows.append(row)
    available = {row["experiment_id"] for row in rows if row["identity_verified"]}
    approved = {row["experiment_id"] for row in rows if row["selected"] and row["state"] in APPROVED}
    failed = {row["experiment_id"] for row in rows if row["state"] in {"invalid", "failed"}}
    pilots = [row for row in rows if row["experiment_id"] in PILOT_EXPERIMENTS]
    selected = [row for row in rows if row["selected"]]
    matched = len({row["experiment_id"] for row in selected if row["identity_verified"]})
    valid = plan.terrain.ready
    independent = valid and len({entry["dense"]["sha256"] for entry in plan.terrain.sources.values()}) == len(EXPERIMENTS)
    identity_verified = bool(available and any(row["identity_verified"] for row in rows)
                             and all(row["identity_verified"] for row in rows if "id" in row))
    summary = dict(inputs_08h_valid=valid, characterization_09a_valid=plan.inputs_ready,
                   inputs_ready_for_09b_automatic=plan.inputs_ready, pdal_available=plan.backend is not None,
                   pdal_pipeline_validated=bool(plan.backend and plan.backend.report["pipeline_validated"]),
                   pilot_analysis_completed=all(row["identity_verified"] for row in pilots),
                   classification_policy_selected=policy is not None, expected_experiments=len(EXPERIMENTS),
                   classified_experiments=matched if policy else len(available), approved_experiments=len(approved),
                   failed_experiments=len(failed), source_clouds_preserved=valid, source_masks_preserved=valid,
                   point_identity_preserved=identity_verified, all_experiments_independent=independent,
                   inputs_ready_for_09c=bool(len(approved) == len(EXPERIMENTS) and independent
                                            and plan.inputs_ready and not issues))
    return pd.DataFrame(rows), summary, issues
