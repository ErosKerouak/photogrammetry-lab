"""Sessões persistentes, consolidação e comparação das rodadas da 07F."""
from contextlib import contextmanager
from copy import copy
from datetime import datetime
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4
from zoneinfo import ZoneInfo
import fcntl
import os

import numpy as np
import pandas as pd

from .dados_selecao import CONFIRMED, KEY, ReviewLog, contour_error, save_json, save_table, sensor_point
from .intersecao_fotogrametrica import intersect_point
from .reconstrucao_telhados import FIT_KEY, PIXELS, SIGMAS, VERTEX_KEY, XYZ, file_hash, require_keys
from .paths import module_path
from .revisao_observacoes import (CHANGE_FILES, MANIFEST_E, OBS_FILE, P07, R07, REVIEW_DATA,
    StaleReviewError, checked_hashes, read_json)
from .selecao_edificacoes import SelecaoEdificacoes, SelectionSettings

UTC = ZoneInfo("UTC")
PIXEL_ACTIONS = {"correct", "confirm_pending", "swap"}
ACTIONS = PIXEL_ACTIONS | {"keep", "unidentifiable", "defer"}

SNAPSHOT_TABLES = dict(quality="quality", reference="reference", diagnostics="diagnostic", pending="pending",
                       queue="queue", readiness="readiness")


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _native(value):
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _read(path):
    return pd.read_csv(path, float_precision="round_trip")


def _selection(root):
    from dataclasses import fields
    config = read_json(root / CHANGE_FILES[0].parent / "configuracao.json")
    names = {field.name for field in fields(SelectionSettings)}
    opts = {k: tuple(v) if isinstance(v, list) else v for k, v in config.items() if k in names}
    return SelecaoEdificacoes(root=root, settings=SelectionSettings(**opts))


@contextmanager
def _lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _atomic_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.part")
    try:
        copyfile(source, temporary)
        with temporary.open("rb") as fd:
            os.fsync(fd.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _transactions(root):
    return root / REVIEW_DATA / "transactions"


def _recover_locked(root):
    """Interrupções deixam um diário e cópias para concluir a reversão."""
    for folder in sorted(_transactions(root).glob("*")):
        journal = folder / "journal.json"
        if not journal.exists():
            continue
        record = read_json(journal)
        if record["status"] != "prepared":
            continue
        for path, digests in record["files"].items():
            if not (root / path).is_file() or file_hash(root / path) not in digests.values():
                raise StaleReviewError(f"Alteração concorrente durante a recuperação de {path}. Preserve os backups em {folder}.")
        for path in record["files"]:
            _atomic_copy(folder / "before" / path, root / path)
        save_json(record | {"status": "rolled_back", "rolled_back_at": now()}, journal)


def recover_transactions(root):
    root = Path(root).resolve()
    with _lock(root / REVIEW_DATA):
        _recover_locked(root)


def snapshot_review_round(inputs, diagnostics):
    """Publica uma vez o registro basal de uma versão da análise."""
    root = inputs["root"]
    home = root / REVIEW_DATA
    report = inputs["report"]
    version = report["analysis_id"]
    round_id = "round_" + version[:16]
    parent = home / "rounds"
    destination = parent / round_id
    with _lock(home):
        _recover_locked(root)
        if destination.exists():
            if read_json(destination / "snapshot.json")["analysis_id"] != version:
                raise RuntimeError("Colisão de identificadores da rodada.")
            return ReviewSession(root, destination)
        changed = checked_hashes(root, inputs["hashes"])
        if changed:
            raise StaleReviewError("A versão mudou durante o diagnóstico: " + ", ".join(changed))
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent, prefix=".snapshot-") as temporary:
            staging = Path(temporary) / "snapshot"
            staging.mkdir()
            for path in (*CHANGE_FILES, MANIFEST_E, P07 / "07d_reconstruction_config.json",
                         P07 / "07c_experiment_config.json", R07 / "07c_selected_configurations.csv"):
                _atomic_copy(root / path, staging / "source" / path)
            for name, key in SNAPSHOT_TABLES.items():
                save_table(diagnostics[key], staging / f"{name}.csv")
            solutions = inputs["tables"]["solutions"]
            fields = [*FIT_KEY,"images_required","valid_solution","rmse_2d_px","variance_factor",*XYZ]
            save_table(solutions[fields], staging / "fits.csv")
            reference_keys = diagnostics["reference"].loc[diagnostics["reference"].reference_valid,
                VERTEX_KEY+["reference_configuration_id"]].rename(columns={"reference_configuration_id":"configuration_id"})
            residuals = inputs["tables"]["residuals"].merge(reference_keys,on=FIT_KEY,validate="many_to_one")
            residuals["images_required"] = residuals.configuration_id.map(
                {cid: " ".join(photos) for cid,photos in inputs["plan"]["compositions"].items()})
            save_table(residuals[[*KEY,"configuration_id","images_required","delta_col_px","delta_row_px","magnitude_2d_px"]],
                       staging / "reference_residuals.csv")
            save_json(dict(round_id=round_id, analysis_id=version, plan_version=report["plan_version"],
                reconstruction_execution_id=report["reconstruction_execution_id"], created_at=now(),
                thresholds=diagnostics["thresholds"], source_hashes=inputs["hashes"],
                selected={row.experiment_id: " ".join(sorted(row.images.split())) for row in inputs["plan"]["selected"].itertuples()},
                snapshot_hashes={str(p.relative_to(staging)):file_hash(p) for p in staging.rglob("*") if p.is_file()}),
                staging / "snapshot.json")
            staging.replace(destination)
    return ReviewSession(root, destination)


class ReviewSession:
    """Decisões explícitas vinculadas à versão, com o histórico de observações da 06 como fonte oficial."""

    def __init__(self, root, directory):
        self.root = Path(root).resolve()
        self.directory = Path(directory)
        self.metadata = read_json(self.directory / "snapshot.json")
        self.home = self.root / REVIEW_DATA
        self.state_path = self.home / "sessions" / f"{self.metadata['round_id']}.json"

    def state(self):
        if self.state_path.exists():
            state = read_json(self.state_path)
            if state["analysis_id"] != self.metadata["analysis_id"]:
                raise StaleReviewError("O cursor ou as propostas pertencem a outra versão da análise.")
            return state
        return dict(analysis_id=self.metadata["analysis_id"], cursor=None, events=[], closed=False)

    def proposals(self, state=None):
        state = self.state() if state is None else state
        active = {}
        for event in state["events"]:
            if event["type"] == "proposal":
                active[event["task_id"]] = event
            elif event["type"] == "undo":
                active.pop(event["task_id"], None)
            elif event["type"] == "applied":
                active.clear()
        return active

    def _check_current(self, state):
        if state["closed"]:
            raise StaleReviewError("A sessão está encerrada.")
        bad = checked_hashes(self.root, self.metadata["source_hashes"])
        if bad:
            raise StaleReviewError("Diagnóstico histórico. Reprocesse os produtos após as alterações: " + ", ".join(bad))

    def _edit(self, update, *, check=True):
        with _lock(self.home):
            _recover_locked(self.root)
            state = self.state()
            if check:
                self._check_current(state)
            update(state)
            save_json(state, self.state_path)
        return state

    def move(self, task_id):
        return self._edit(lambda state: state.update(cursor=task_id))

    def queue(self):
        return _read(self.directory / "queue.csv")

    def plan_before(self):
        return _read(self.directory / "source" / CHANGE_FILES[2]).set_index(KEY)

    def propose(self, task_id, action, reviewer, reason="", *, pixel=None, visual_confirmed=False, withdraw=False):
        if action not in ACTIONS or not reviewer.strip():
            raise ValueError("Informe uma ação e a identificação do pesquisador.")
        if action != "defer" and not visual_confirmed:
            raise ValueError("Confirme explicitamente a inspeção visual.")
        if action in PIXEL_ACTIONS | {"unidentifiable"} and not reason.strip():
            raise ValueError("Informe uma justificativa para a intervenção.")
        tasks = self.queue().set_index("task_id")
        if task_id not in tasks.index:
            raise ValueError("Tarefa ausente na fila desta rodada.")
        task = tasks.loc[task_id]
        selection = _selection(self.root)
        key = tuple(task[KEY])
        if action != "defer" and selection.jpeg_paths.get(key[2]) is None:
            raise FileNotFoundError(f"JPEG necessário à inspeção: {key[2]}.")
        plan = self.plan_before()
        original = plan.loc[key]
        exists = original.status in CONFIRMED
        if action in {"correct","swap","keep"} and not exists:
            raise ValueError("A ação requer uma observação confirmada.")
        if action == "confirm_pending" and exists:
            raise ValueError("A observação já está confirmada. Use Corrigir.")
        if withdraw and (action != "unidentifiable" or not exists or key[2] == selection.ref):
            raise ValueError("A desconfirmação exige uma medição confirmada em foto adicional e justificativa.")
        if action in {"correct","confirm_pending"} and (pixel is None or not sensor_point(*pixel)):
            raise ValueError("Selecione uma posição válida clicada na fotografia.")
        keys = [key]
        new = [list(pixel) if action in {"correct","confirm_pending"} else None]
        origins = ["referencia" if key[2] == selection.ref else "manual"]
        if action == "swap":
            if task.category != "swap" or pd.isna(task.other_vertex_id):
                raise ValueError("Selecione uma hipótese de troca válida.")
            keys.append((key[0], task.other_vertex_id, key[2]))
            pair = plan.loc[keys]
            if not pair.status.isin(CONFIRMED).all():
                raise ValueError("A troca exige duas medições confirmadas.")
            new = pair[PIXELS].to_numpy(float)[::-1].tolist()
            origins = pair.origem.iloc[::-1].tolist()
        edits = []
        changes_pixels = action in PIXEL_ACTIONS or withdraw
        before = plan.loc[keys]
        for record, coords, origin in zip(before.reset_index().to_dict("records"), new, origins):
            edits.append({**{col: record[col] for col in KEY},
                          "previous": {k: _native(record[k]) for k in [*PIXELS,"status","origem"]},
                          "new": {"col_obs": coords[0] if coords else None, "row_obs": coords[1] if coords else None,
                                  "origem": origin if coords else "",
                                  "status": "medido_revisado" if coords else "pendente"}})
        event = dict(type="proposal", event_id=uuid4().hex, task_id=task_id,
            timestamp=now(), action=action, reviewer=reviewer.strip(), reason=reason.strip(), visual_confirmed=visual_confirmed,
            changes_pixels=changes_pixels, observations=edits,
            diagnostics=_native(task.to_dict()), round_id=self.metadata["round_id"],
            analysis_id=self.metadata["analysis_id"], reconstruction_execution_id=self.metadata["reconstruction_execution_id"])
        return self._edit(lambda state: state["events"].append(event))

    def undo(self, task_id):
        def update(state):
            if task_id not in self.proposals(state):
                raise ValueError("A tarefa não tem proposta ativa.")
            state["events"].append(dict(type="undo",task_id=task_id,timestamp=now()))
        return self._edit(update)

    def close(self, reviewer, reason="", *, confirmed=False):
        if not (confirmed and reviewer.strip()):
            raise ValueError("O encerramento exige confirmação explícita e identificação.")
        def update(state):
            if self.proposals(state):
                raise ValueError("Consolide ou desfaça as propostas ativas antes do encerramento.")
            state["events"].append(dict(type="closed",reviewer=reviewer.strip(),reason=reason,timestamp=now()))
            state["closed"] = True
        return self._edit(update)

    def reopen(self, reviewer, reason, *, confirmed=False):
        if not (confirmed and reviewer.strip() and reason.strip()):
            raise ValueError("Confirme o reinício e identifique o pesquisador e o motivo.")
        def update(state):
            if not state["closed"]:
                raise ValueError("A rodada já está aberta.")
            bad = checked_hashes(self.root,self.metadata["source_hashes"])
            if bad:
                raise StaleReviewError("Reprocesse as fontes alteradas para iniciar outra versão de revisão.")
            state["closed"] = False
            state["events"].append(dict(type="reopened",reviewer=reviewer.strip(),reason=reason,timestamp=now()))
        return self._edit(update,check=False)

    def inspection_table(self):
        rows = []
        for event in self.proposals().values():
            for record in event["observations"]:
                before, after = record["previous"], record["new"] if event["changes_pixels"] else record["previous"]
                offset = (float(np.hypot(after["col_obs"]-before["col_obs"], after["row_obs"]-before["row_obs"]))
                          if None not in (after["col_obs"],before["col_obs"],after["row_obs"],before["row_obs"]) else None)
                rows.append({**{key:record[key] for key in KEY}, "event_id":event["event_id"],
                             "action":event["action"], "reviewer":event["reviewer"], "reason":event["reason"],
                             **{f"before_{k}":v for k,v in before.items()}, **{f"after_{k}":v for k,v in after.items()},
                             "shift_px":offset,"changes_pixels":event["changes_pixels"]})
        return pd.DataFrame(rows)


def _stage_selection(selection, staging):
    staged = copy(selection)
    for name in ("processed_dir","results_dir","candidate_file","vertex_file","visibility_file","plan_file",
                 "confirmed_file","readiness_file","summary_file","approved_file","suggestion_file"):
        src = getattr(selection, name)
        dst = staging / src.relative_to(selection.root)
        setattr(staged, name, dst)
        if src.is_file():
            _atomic_copy(src,dst)
    path = staging / selection.review_log.path.relative_to(selection.root)
    _atomic_copy(selection.review_log.path,path)
    staged.review_log = ReviewLog(path)
    return staged


def _stage_changes(selection, folder, events):
    staged = _stage_selection(selection, folder)
    sources = staged.review_log.load()
    original = selection.plan_df().set_index(KEY)
    vertices = staged._all_vertices()
    reference_buildings = set()
    keys_seen = set()
    for event in events:
        for row in event["observations"]:
            key = tuple(row[k] for k in KEY)
            if key in keys_seen:
                raise ValueError(f"Propostas sobrepostas para {key}. Desfaça uma delas.")
            keys_seen.add(key)
            before, new = row["previous"], row["new"]
            current = original.loc[key]
            if any(_native(current[k]) != before[k] and not (k == "origem" and not current[k] and before[k] is None)
                   for k in before):
                raise StaleReviewError(f"Medição original alterada: {key}.")
            if selection.jpeg_paths.get(key[2]) is None:
                raise FileNotFoundError(f"JPEG necessário à consolidação: {key[2]}.")
            if new["status"] in CONFIRMED and not sensor_point(new["col_obs"],new["row_obs"]):
                raise ValueError(f"Coordenada fora do sensor: {key}.")
            if key[2] == selection.ref:
                if new["status"] not in CONFIRMED:
                    raise ValueError("A referência exige uma posição confirmada.")
                mask = vertices.building_id.eq(key[0]) & vertices.vertex_id.eq(key[1]) & vertices.ativo
                if int(mask.sum()) != 1:
                    raise ValueError(f"Identidade inválida no contorno: {key}.")
                vertices.loc[mask, PIXELS] = [new["col_obs"],new["row_obs"]]
                reference_buildings.add(key[0])
            else:
                staged._validate_review_key(*key)
            sources.append(dict(zip(KEY,key)) | new | dict(
                observacoes=event["reason"], acao="07f_"+event["action"], proposta=None,
                revisao_07f={k:v for k,v in event.items() if k not in ("observations", "diagnostics")} |
                            {"anterior":before, "diagnostico":event["diagnostics"]}))
    for bid in reference_buildings:
        active = vertices.loc[vertices.building_id.eq(bid) & vertices.ativo].sort_values("ordem")
        error = contour_error(active)
        if error:
            raise ValueError(f"{bid}: {error}")
    if reference_buildings:
        save_table(vertices,staged.vertex_file)
    staged.review_log.save(sources)
    if reference_buildings:
        _, final = staged.build_summary_and_plan()
    else:
        final = staged._sync_observation_exports()
    require_keys(final,KEY,"plano após revisão")
    confirmed = final.loc[final.status.isin(CONFIRMED)]
    same_pixel = confirmed.loc[confirmed.duplicated(["building_id","image",*PIXELS],keep=False)]
    if keys_seen.intersection(map(tuple,same_pixel[KEY].to_numpy())):
        raise ValueError("Duas identidades da mesma edificação ficaram associadas ao mesmo pixel.")
    return final


def apply_review_changes(session, reviewer, *, confirmed=False):
    """Aplica somente propostas justificadas e conferidas em uma sessão explicitamente confirmada."""
    if not confirmed or not reviewer.strip():
        raise ValueError("Confirme a consolidação e informe o responsável.")
    root = session.root
    with _lock(session.home):
        _recover_locked(root)
        state = session.state()
        session._check_current(state)
        events = list(session.proposals(state).values())
        if not events:
            raise ValueError("Não há propostas ativas. Use Encerrar para concluir sem alterações.")
        pixel_events = [event for event in events if event["changes_pixels"]]
        selection = _selection(root)
        for event in events:
            if event["action"] != "defer" and any(selection.jpeg_paths.get(row["image"]) is None
                                                  for row in event["observations"]):
                raise FileNotFoundError("O JPEG usado na inspeção deixou de estar disponível.")
        inspection = _native(session.inspection_table().to_dict("records"))
        commit = dict(type="applied", timestamp=now(), reviewer=reviewer.strip(),
                      changes_pixels=bool(pixel_events), proposal_ids=[e["event_id"] for e in events],
                      decisions=inspection)
        if not pixel_events:
            state["events"].append(commit)
            save_json(state,session.state_path)
            export_session(session)
            return commit
        transaction = _transactions(root) / (session.metadata["round_id"] + "-" + uuid4().hex)
        before, after = transaction / "before", transaction / "after"
        _stage_changes(selection,after,pixel_events)
        files = [p for p in CHANGE_FILES if (after/p).is_file() and file_hash(after/p)!=file_hash(root/p)]
        state_file = session.state_path.relative_to(root)
        commit["reprocessing_required"] = bool(files)
        commit["changed_files"] = {str(p): {"before":file_hash(root/p),"after":file_hash(after/p)} for p in files}
        commit["observations_changed"] = OBS_FILE in files
        commit["reference_vertices_changed"] = CHANGE_FILES[0] in files
        commit["availability_changed"] = any((row["before_status"] in CONFIRMED) != (row["after_status"] in CONFIRMED)
                                             for row in inspection)
        commit["required_steps"] = ["07C","07D","07E","07F"] if files else []
        commit["selection_baseline"] = session.metadata["selected"]
        state["events"].append(commit)
        if files:
            state["closed"] = True
        save_json(state,after/state_file)
        files.append(state_file)
        session._check_current(session.state())
        checks = {}
        for path in files:
            _atomic_copy(root/path,before/path)
            checks[str(path)] = {"before":file_hash(before/path),"after":file_hash(after/path)}
        record = dict(status="prepared",created_at=now(),files=checks,round_id=session.metadata["round_id"],commit=commit)
        save_json(record,transaction/"journal.json")
        try:
            for path in files:
                if file_hash(root/path) != checks[str(path)]["before"]:
                    raise StaleReviewError(f"Arquivo alterado durante a consolidação: {path}.")
                _atomic_copy(after/path,root/path)
            save_json(record | {"status":"applied","applied_at":now()},transaction/"journal.json")
        except BaseException:
            _recover_locked(root)
            raise
        export_session(session)
        return commit


def export_session(session):
    """Atualiza os produtos de sessão usando os eventos persistidos."""
    state = session.state()
    applied = [entry | {"revision_reviewer":event["reviewer"],"applied_at":event["timestamp"]}
               for event in state["events"] if event["type"]=="applied" for entry in event["decisions"]]
    inspection = session.inspection_table()
    columns = [*KEY,"event_id","action","reviewer","reason","before_col_obs","before_row_obs","before_status",
               "before_origem","after_col_obs","after_row_obs","after_status","after_origem","shift_px","changes_pixels"]
    stale = checked_hashes(session.root,session.metadata["source_hashes"])
    status = ("reprocessing_required" if stale else "closed" if state["closed"] else
              "changes_pending" if not inspection.empty else "review_in_progress" if state["events"] else "diagnosis_current")
    save_table(inspection.reindex(columns=columns),session.home/"07f_proposed_changes.csv")
    save_table(pd.DataFrame(applied,columns=columns+["revision_reviewer","applied_at"]),session.home/"07f_applied_changes.csv")
    save_json(state | {"status":status,"round_id":session.metadata["round_id"],"outdated_inputs":stale},
              session.home/"07f_review_state.json")
    save_json({"round_id":session.metadata["round_id"],"events":state["events"]},session.home/"07f_review_history.json")
    proposed = set(session.proposals(state))
    applied_ids = {identifier for done in state["events"] if done["type"]=="applied" for identifier in done["proposal_ids"]}
    decided = {event["task_id"] for event in state["events"] if event["type"]=="proposal"
               and event["event_id"] in applied_ids and event["action"]!="defer"}
    reviewed = session.queue()[["task_id",*KEY,"category"]].copy()
    reviewed["task_status"] = np.select([reviewed.task_id.isin(proposed),reviewed.task_id.isin(decided)],
        ["proposed","decided"],default="pending")
    save_table(reviewed,session.home/"07f_review_task_state.csv")
    marker = session.home / "07f_review_config.json"
    if stale and marker.exists():
        cfg = read_json(marker)
        if cfg.get("round_id") == session.metadata["round_id"]:
            save_json(cfg | {"products_current":False,"mode":"awaiting_reprocessing","outdated_inputs":stale},marker)
    return status


def record_experimental_decision(session, row, researcher, reason, criterion, *, confirmed=False):
    """Registra justificativa de mudança de composição por decisão explícita."""
    if not confirmed or not all(str(v).strip() for v in (researcher,reason,criterion)) or not row["composition_changed"]:
        raise ValueError("Confirme a mudança e informe pesquisador, justificativa e critério experimental.")
    if row["round_after"] != session.metadata["round_id"]:
        raise StaleReviewError("A mudança experimental não pertence à rodada atual.")
    event = dict(type="experimental_composition_decision",timestamp=now(),researcher=researcher,
                 reason=reason,criterion=criterion,plan_version=session.metadata["plan_version"],
                 **_native({k:row[k] for k in ("experiment_id","before","after","round_before","round_after")}))
    session._edit(lambda state:state["events"].append(event))
    export_session(session)
    return event


def simulate_observation_change(session, task_id, exterior, options):
    """Reajusta apenas os vértices da proposta, em memória e por solicitação."""
    event = session.proposals().get(task_id)
    if not event or not event["changes_pixels"]:
        raise ValueError("A tarefa precisa de uma proposta de alteração ativa.")
    session._check_current(session.state())
    plan = session.plan_before()
    images = list(exterior.index)
    rows = []
    for edit in event["observations"]:
        vertex = tuple(edit[k] for k in VERTEX_KEY)
        before = plan.loc[vertex].reindex(images)
        after = before.copy()
        after.loc[edit["image"],PIXELS+["status"]] = [edit["new"][k] for k in PIXELS+["status"]]
        record = dict(zip(VERTEX_KEY,vertex))
        for kind, pixels in (("before",before),("simulated",after)):
            obs = pixels.loc[pixels.status.isin(CONFIRMED)]
            if len(obs) < 2:
                record[f"{kind}_status"] = "insufficient_rays"
                continue
            photographs = tuple(obs.index)
            result = intersect_point(exterior,photographs,obs[PIXELS].to_numpy(float),**options)
            record.update({f"{kind}_status":result["status"],f"{kind}_images":" ".join(photographs)})
            geom = (result.get("ray_diagnostics") or {}).get("adjusted")
            if not result["converged"] or geom is None or not geom["valid_geometry"].all():
                continue
            coordinates = result["point_adjusted"]
            summary = dict(zip(XYZ,coordinates)) | dict(
                rmse_2d_px=result["metrics_adjusted"]["rmse_2d_px"], variance_factor=result["variance_factor"],
                max_residual_px=np.linalg.norm(result["residuals_px"].reshape(-1,2),axis=1).max())
            summary.update(dict(zip(SIGMAS,[*result["precision_prior"],*result["precision_posterior"]])))
            record.update({f"{kind}_{k}":v for k,v in summary.items()})
        if all(f"{kind}_{XYZ[0]}" in record for kind in ("before","simulated")):
            record["shift_3d_m"] = np.linalg.norm([record[f"simulated_{k}"]-record[f"before_{k}"] for k in XYZ])
        rows.append(record)
    return pd.DataFrame(rows).assign(result_kind="auxiliary_simulation")


def _equivalent_fits(previous,current):
    keys = VERTEX_KEY+["composition"]
    def valid(table):
        frame = table.loc[table.valid_solution].copy()
        frame["composition"] = frame.images_required.map(lambda s:" ".join(sorted(s.split())))
        require_keys(frame,keys,"soluções por composição")
        return frame.drop(columns=["valid_solution","images_required"])
    a,b = valid(previous),valid(current)
    paired = a.merge(b,on=keys,validate="one_to_one",suffixes=("_before","_after"))
    for col in XYZ+["rmse_2d_px","variance_factor"]:
        paired["delta_"+col] = paired[f"{col}_after"]-paired[f"{col}_before"]
    paired["shift_3d_m"] = np.linalg.norm(paired[["delta_"+x for x in XYZ]],axis=1)
    return paired


def _recorded_geometry_hashes(metadata):
    """Read the original geometry digests from either repository layout."""
    hashes = metadata["source_hashes"]
    return (
        hashes.get("data/raw/Pa_exte_trabalho.txt"),
        *(hashes.get(module_path(name), hashes.get(f"code/{name}.py"))
          for name in ("fotogrametria", "intersecao_fotogrametrica")),
    )


def compare_review_rounds(session):
    """Retorna a evolução cronológica, os denominadores e os efeitos comparáveis."""
    current = session.metadata
    home = session.home / "rounds"
    previous = []
    history = []
    for path in home.glob("*/snapshot.json"):
        meta = read_json(path)
        folder = path.parent
        if meta["round_id"] != current["round_id"]:
            if meta.get("created_at","") > current["created_at"]:
                continue
            if _recorded_geometry_hashes(meta) == _recorded_geometry_hashes(current):
                previous.append((meta,folder))
        history.append(_read(folder/"quality.csv").assign(round_id=meta["round_id"],created_at=meta["created_at"]))
    result = {"round_history":pd.concat(history,ignore_index=True).sort_values(["created_at","round_id"])}
    if not previous:
        return result
    old, folder = max(previous,key=lambda x:(x[0]["created_at"],x[0]["round_id"]))
    bad = checked_hashes(folder,old["snapshot_hashes"]) + checked_hashes(session.directory,current["snapshot_hashes"])
    if bad:
        raise StaleReviewError("Instantâneo histórico alterado: " + ", ".join(bad))
    a,b = (_read(path/"quality.csv").iloc[0] for path in (folder,session.directory))
    global_changes = pd.DataFrame({"metric":a.index,"before":a.to_numpy(),"after":b[a.index].to_numpy()})
    global_changes["change"] = global_changes.after-global_changes.before
    pairs = _equivalent_fits(_read(folder/"fits.csv"),_read(session.directory/"fits.csv"))
    n = len(pairs)
    global_changes = pd.concat([global_changes,pd.DataFrame([
        dict(metric="paired_fit_median_rmse_px",before=pairs.rmse_2d_px_before.median(),
             after=pairs.rmse_2d_px_after.median(),change=pairs.rmse_2d_px_after.median()-pairs.rmse_2d_px_before.median()),
        dict(metric="paired_valid_intersections",before=n,after=n,change=0),
        dict(metric="paired_vertices",before=len(pairs[VERTEX_KEY].drop_duplicates()),
             after=len(pairs[VERTEX_KEY].drop_duplicates()),change=0)])],ignore_index=True)
    previous_session = ReviewSession(session.root,folder)
    observations = previous_session.plan_before().reset_index().merge(session.plan_before().reset_index(),on=KEY,
        suffixes=("_before","_after"),validate="one_to_one",how="outer")
    def changed(key):
        left,right = observations[key+"_before"],observations[key+"_after"]
        return ~(left.eq(right) | (left.isna() & right.isna()))
    changed_rows = observations.loc[changed("col_obs") | changed("row_obs") | changed("status")].copy()
    changed_rows["shift_px"] = np.hypot(changed_rows.col_obs_after-changed_rows.col_obs_before,
                                       changed_rows.row_obs_after-changed_rows.row_obs_before)
    diagn_cols = [*KEY,"fit_images","reference_residual_px","prediction_error_px","influence_3d_m","category"]
    for tag,path in (("before",folder),("after",session.directory)):
        frame = _read(path/"diagnostics.csv")[diagn_cols].rename(columns={k:k+"_"+tag for k in diagn_cols if k not in KEY})
        changed_rows=changed_rows.merge(frame,on=KEY,how="left",validate="one_to_one")
    comparable = changed_rows.fit_images_before.notna() & changed_rows.fit_images_before.eq(changed_rows.fit_images_after)
    before, after = (changed_rows[f"prediction_error_px_{tag}"] for tag in ("before","after"))
    limit = max(old["thresholds"]["residual_px"],current["thresholds"]["residual_px"])
    changed_rows["assessment"] = np.select(
        [~before.notna() | ~after.notna(), ~comparable, before.ge(limit)&after.lt(limit),
         after.lt(before), after.gt(before)],
        ["unavailable","inconclusive_composition","apparently_resolved","reduced","aggravated"],default="persistent")
    obs_keys = [*KEY,"images_required"]
    old_res,new_res = (_read(path/"reference_residuals.csv") for path in (folder,session.directory))
    changed_vertices = changed_rows[VERTEX_KEY].drop_duplicates()
    effects = old_res.merge(new_res,on=obs_keys,suffixes=("_before","_after"),how="outer",validate="one_to_one").merge(
        changed_vertices,on=VERTEX_KEY,validate="many_to_one")
    effects["delta_magnitude_px"] = effects.magnitude_2d_px_after-effects.magnitude_2d_px_before
    selection = pd.DataFrame([dict(experiment_id=x,before=old["selected"].get(x),after=current["selected"].get(x))
                              for x in sorted(set(old["selected"]) | set(current["selected"]))])
    selection["composition_changed"] = selection.before.ne(selection.after)
    selection["comparison_status"] = np.where(selection.composition_changed,
        "researcher_justification_required","equivalent_composition")
    decisions = {e["experiment_id"]: e for e in session.state()["events"] if e["type"]=="experimental_composition_decision"
                 and e["round_before"]==old["round_id"]}
    selection.loc[selection.composition_changed & selection.experiment_id.isin(decisions),"comparison_status"] = (
        "different_composition_justification_recorded")
    for field in ("researcher","reason","criterion","plan_version"):
        selection[field] = selection.experiment_id.map({k:v[field] for k,v in decisions.items()})
    for frame in (global_changes,pairs,changed_rows,effects,selection):
        frame["round_before"],frame["round_after"] = old["round_id"],current["round_id"]
    result.update(round_comparison=global_changes,paired_round_comparison=pairs,correction_impact=changed_rows,
                  impact_other_rays=effects,experimental_composition_changes=selection)
    return result
