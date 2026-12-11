"""Consolidate the definitive local XY measurements and expose them to stage 12."""

from dataclasses import asdict
from importlib.metadata import version
from math import hypot, isclose
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from .armazenamento import file_record, locked_update, read_json
from .auditoria_digitalizacao import (
    ASSISTED, CONFIRMATIONS, PIXEL_ATOL, VALUE_ATOL, XY_ATOL_M, _timestamp,
    audited_experiment, index_observations, manual_diagnostics, vertex_key,
)
from .catalogo_produtos import ProductCatalog, _check_reference
from .etapa_09a import _write_pointer
from .filtragem_nuvens import _artifact, _publish_artifact
from .geometria_digitalizacao import GRID_ATOL_PX, apparent_statistics, characterize_task
from .paths import ProjectPaths, module_path
from .propostas_digitalizacao import STAGE, TASK_KEY, VERTEX_KEY
from .reconstrucao_telhados import require_keys
from .revisao_classificacao import _reference
from .revisao_digitalizacao import MEASURED, REVIEW_STATES, review_rasters
from .vetores_digitalizacao import GPKG, export_geopackage, ogr_version, vector_features

CONSOLIDATION = Path(STAGE) / "consolidation"
RUN_STAGE = "11c_roof_digitization_consolidation"
SCIENCE_TABLES = (
    "vertices", "arestas", "contornos", "controle", "controle-estatisticas", "assistencia", "costuras",
    "manuais", "geometria-estatisticas", "contribuicoes", "configuracoes",
)
PRODUCT_FILES = {name: f"{name}.csv" for name in SCIENCE_TABLES} | {"geopackage": GPKG, "manifest": "manifest.json"}
TOLERANCES = dict(persisted_xy_atol_m=XY_ATOL_M, persisted_pixel_atol=PIXEL_ATOL,
                  persisted_scalar_atol=VALUE_ATOL, grid_intersection_atol_px=GRID_ATOL_PX, statistics_atol=1e-12)
DISCREPANCY_COLUMNS = ("delta_x_m", "delta_y_m", "distance_m", "delta_x_px", "delta_y_px", "distance_px")
CONTROL_FIELDS = (
    *VERTEX_KEY, "vertex_order", "orthophoto_id", "mdt_id", "configuration_id", "resolution_m", "control_status",
    "final_status", "final_with_assistance", "pair_valid", "pair_unavailable_reason", "manual_x_m", "manual_y_m",
    "final_x_m", "final_y_m", "raw_proposal_x_m", "raw_proposal_y_m", "raw_proposal_available", "main_candidate_id",
    "raw_proposal_image", "final_candidate_id", "manual_radiometric_image", "final_radiometric_image",
    "same_radiometric_image", "manual_source_code", "final_source_code", "manual_view_angle_deg", "final_view_angle_deg",
    "manual_seam_distance_m", "final_seam_distance_m", "manual_col_ortho", "manual_row_ortho", "final_col_ortho",
    "final_row_ortho", "manual_reviewer", "final_reviewer", "same_reviewer", "manual_notes", "final_notes", "manual_reason",
    "final_reason", "manual_event_id", "final_event_id", "manual_timestamp", "final_timestamp", "first_control_at",
    "first_assistance_at", "prior_exposure_declared", "exposed_before_or_at_control", "control_at_or_before_final",
    "first_control_at_or_before_assistance", *DISCREPANCY_COLUMNS, *("raw_" + key for key in DISCREPANCY_COLUMNS), "above_two_pixels",
)
LIMITATIONS = (
    "A conferência de coordenadas confirma a integridade da transcrição dos candidatos já aceitos.",
    "A amostra descreve a concordância intrapessoal na mesma ortofoto. Casos podem compartilhar "
    "fotografias e edificações. Memória, familiarização e exposição anterior são possíveis mesmo "
    "quando a interface oculta a assistência durante a medição de controle.",
    "Áreas e perímetros descrevem a projeção aparente das coberturas. A cota auxiliar do MDT caracteriza "
    "a superfície usada na ortorretificação.",
    "O histórico 11B registra a origem radiométrica, o candidato escolhido e a sua observação original. "
    "O identificador de uma fotografia usada apenas como referência visual está disponível quando gravado.",
    "As diferenças entre candidatos e cliques são separações geométricas descritivas.",
)


def summarize_assistance(vertices):
    """Report the three assistance ratios with their own denominators."""
    rows = []
    scopes = (("global", []), ("experiment", ["experiment"]), ("building", ["building_id"]),
              ("experiment_building", list(TASK_KEY)))
    for scope, columns in scopes:
        groups = vertices.groupby(columns, sort=True) if columns else [((), vertices)]
        for key, group in groups:
            keys = dict(zip(columns, key, strict=True))
            counts = {state: int(group.status.eq(state).sum()) for state in REVIEW_STATES if state != "pending"}
            planned = len(group)
            compatible = int(group.compatible_candidates_11a.gt(0).sum())
            offered = int(group.main_candidate_id.notna().sum())
            principal = counts["confirmed_proposal"]
            direct = principal + counts["confirmed_alternative"]
            rows.append(dict(scope=scope, experiment=None, building_id=None) | keys | counts | dict(
                planned=planned, digitized=int(group.digitized.sum()), compatible_cases=compatible,
                direct_confirmations=direct, principal_available=offered,
                assistance_pct=100 * compatible / planned, direct_confirmation_pct=100 * direct / planned,
                principal_uptake_pct=100 * principal / offered if offered else None,
            ))
    return pd.DataFrame(rows)


def _deltas(x, y, target_x, target_y, resolution, *, prefix=""):
    if not all(pd.notna(v) for v in (x, y, target_x, target_y)):
        return {prefix + key: None for key in DISCREPANCY_COLUMNS}
    dx, dy = x - target_x, y - target_y
    distance = hypot(dx, dy)
    return {prefix + key: value for key, value in dict(
        delta_x_m=dx, delta_y_m=dy, distance_m=distance, delta_x_px=dx / resolution,
        delta_y_px=dy / resolution, distance_px=distance / resolution,
    ).items()}


def _ordered_timestamps(first, second):
    return _timestamp(first) <= _timestamp(second) if first and second else None


def evaluate_control(selection, manual_records, final_records, proposals, resolutions, exposures, first_control, event_ids):
    """Join the original control sample to the final review by the full vertex key."""
    if len(selection) != len(set(selection)):
        raise ValueError("A seleção de controle contém chaves duplicadas.")
    selected = set(selection)
    manual = index_observations(manual_records, selected, "control")
    final = index_observations([r for r in final_records if vertex_key(r) in selected], selected, "final do controle")
    rows = []
    for key in selection:
        control, definitive, raw = manual[key], final[key], proposals[key]
        if control["orthophoto_id"] != definitive["orthophoto_id"]:
            raise ValueError(f"Versões de ortofoto divergentes no par {'/'.join(key)}.")
        if any(record["status"] in MEASURED and not record.get("valid_raster_pixel") for record in (control, definitive)):
            raise ValueError(f"Posição sem proveniência radiométrica verificada no par {'/'.join(key)}.")
        eligible = control["status"] in MEASURED and definitive["status"] in MEASURED
        initial = first_control.get(key)
        first_exposure = exposures.get(key)
        control_time, final_time = control.get("timestamp"), definitive.get("timestamp")
        x, y = control["x_m"], control["y_m"]
        xf, yf = definitive["x_m"], definitive["y_m"]
        xp, yp = raw["proposed_x_m"], raw["proposed_y_m"]
        resolution = resolutions[key[0]]
        row = {name: definitive[name] for name in VERTEX_KEY} | dict(
            vertex_order=definitive["vertex_order"], orthophoto_id=definitive["orthophoto_id"],
            mdt_id=definitive["mdt_id"], configuration_id=definitive["configuration_id"], resolution_m=resolution,
            control_status=control["status"], final_status=definitive["status"],
            final_with_assistance=definitive["status"] in ASSISTED,
            pair_valid=eligible, pair_unavailable_reason=None if eligible else "Feição sem posição em pelo menos uma fase.",
            manual_x_m=x, manual_y_m=y, final_x_m=xf, final_y_m=yf, raw_proposal_x_m=xp, raw_proposal_y_m=yp,
            raw_proposal_available=raw["main_candidate_id"] is not None, main_candidate_id=raw["main_candidate_id"],
            raw_proposal_image=raw["proposed_image"], final_candidate_id=definitive["candidate_id"],
            manual_radiometric_image=control["image"], final_radiometric_image=definitive["radiometric_image"],
            same_radiometric_image=control["image"] == definitive["radiometric_image"] if eligible else None,
            manual_source_code=control.get("source_code"), final_source_code=definitive.get("source_code"),
            manual_view_angle_deg=control["view_angle_deg"], final_view_angle_deg=definitive["view_angle_deg"],
            manual_seam_distance_m=control["seam_distance_m"], final_seam_distance_m=definitive["seam_distance_m"],
            manual_col_ortho=control["col_ortho"], manual_row_ortho=control["row_ortho"],
            final_col_ortho=definitive["col_ortho"], final_row_ortho=definitive["row_ortho"],
            manual_reviewer=control["reviewer"], final_reviewer=definitive["reviewer"],
            same_reviewer=control["reviewer"] == definitive["reviewer"],
            manual_notes=control["notes"], final_notes=definitive["notes"],
            manual_reason=control.get("reason"), final_reason=definitive.get("reason"),
            manual_event_id=event_ids.get(("control", key)), final_event_id=definitive["review_event_id"],
            manual_timestamp=control_time, final_timestamp=final_time, first_control_at=initial,
            first_assistance_at=first_exposure, prior_exposure_declared=control.get("prior_exposure_declared"),
            exposed_before_or_at_control=_ordered_timestamps(first_exposure, control_time),
            control_at_or_before_final=_ordered_timestamps(control_time, final_time),
            first_control_at_or_before_assistance=_ordered_timestamps(initial, first_exposure),
        ) | _deltas(x, y, xf, yf, resolution) | _deltas(x, y, xp, yp, resolution, prefix="raw_")
        row["above_two_pixels"] = row["distance_px"] > 2 if eligible else None
        rows.append(row)
    return pd.DataFrame(rows, columns=CONTROL_FIELDS)


def _discrepancy_statistics(frame, columns):
    values = frame.reindex(columns=columns).to_numpy(dtype=float).reshape((-1, 3))
    n = len(values)
    if not n:
        return dict.fromkeys((
            "mean_delta_x", "mean_delta_y", "sd_delta_x", "sd_delta_y", "rmse_x", "rmse_y", "rmse_xy",
            "mean_vector", "mean", "median", "minimum", "maximum", "p05", "p25", "p75", "p95",
        ))
    x, y, distances = values.T
    rmse_x, rmse_y, rmse_xy = np.sqrt(np.mean(values ** 2, axis=0))
    if not isclose(rmse_xy, hypot(rmse_x, rmse_y), rel_tol=TOLERANCES["statistics_atol"],
                   abs_tol=TOLERANCES["statistics_atol"]):
        raise ValueError("A identidade entre o EMQ planimétrico e os EMQs por componente falhou.")
    p05, p25, p75, p95 = np.quantile(distances, [.05, .25, .75, .95])
    return dict(
        mean_delta_x=x.mean(), mean_delta_y=y.mean(), sd_delta_x=x.std(ddof=1) if n > 1 else None,
        sd_delta_y=y.std(ddof=1) if n > 1 else None, rmse_x=rmse_x, rmse_y=rmse_y, rmse_xy=rmse_xy,
        mean_vector=hypot(x.mean(), y.mean()), mean=distances.mean(), median=np.median(distances),
        minimum=distances.min(), maximum=distances.max(), p05=p05, p25=p25, p75=p75, p95=p95,
    )


def control_statistics(control):
    """Summarize final concordance, its acquisition subsets and raw main proposals."""
    groups = {"all_final": control, "assisted_final": control.loc[control.final_with_assistance.eq(True)],
              "manual_final": control.loc[control.final_status.eq("manually_digitized")]}
    groups.update({state: control.loc[control.final_status.eq(state)] for state in REVIEW_STATES if state != "pending"})
    groups["raw_main"] = control
    rows = []
    for name, group in groups.items():
        prefix = "raw_" if name == "raw_main" else ""
        pairs = group.loc[group[prefix + "distance_m"].notna()]
        n = len(pairs)
        row = dict(group=name, selected=len(group), valid_pairs=n)
        for unit in ("m", "px"):
            columns = [f"{prefix}{metric}_{unit}" for metric in ("delta_x", "delta_y", "distance")]
            row |= {f"{metric}_{unit}": value for metric, value in _discrepancy_statistics(pairs, columns).items()}
        for limit, label in ((1, "one"), (2, "two")):
            count = int(pairs[prefix + "distance_px"].le(limit).sum()) if n else 0
            row |= {f"within_{label}_pixel_count": count, f"within_{label}_pixel_pct": count / n * 100 if n else None}
        row["rmse_identity_verified"] = bool(n)
        rows.append(row)
    return pd.DataFrame(rows)


def _seam_contacts(edges):
    fields = [*TASK_KEY, "edge_order", "start_vertex_id", "end_vertex_id"]
    contacts = [{field: row[field] for field in fields} | item
                for row in edges.loc[edges.available].to_dict("records") for item in json.loads(row["seam_contacts"])]
    return pd.DataFrame(contacts, columns=[*fields, "kind", "source_from", "source_to", "fraction", "x_m", "y_m",
                                          "end_fraction", "end_x_m", "end_y_m"])


def _configuration_tables(inputs, work):
    """Process one approved raster set at a time and discard it after sampling."""
    vertices, manual, edges, contours, contributions, geometry, configurations = {}, {}, [], [], [], {}, []
    review = inputs.review
    proposed = review.batch.table("contornos").set_index(list(TASK_KEY), verify_integrity=True)
    resolutions = {}
    for name, lineage in inputs.sources["configurations"].items():
        mdt = lineage["mdt"]
        images = list(lineage["photographs"])
        with review_rasters(review, name) as (audit, terrain):
            resolution = audit.mosaic.transform.a
            resolutions[name] = resolution
            if images != list(review.plan.images(name)) or set(images) != set(lineage["configuration"]["images"]):
                raise ValueError(f"Fotografias divergentes na configuração {name}.")
            config = dict(experiment=name, configuration_id=lineage["configuration"]["configuration_id"],
                          orthophoto_id=Path(lineage["orthophoto"]["path"]).parent.name,
                          mdt_id=Path(mdt["mdt_manifest"]["path"]).parent.name, n_photos=len(images),
                          official_images=json.dumps(images), resolution_m=resolution,
                          source_codes=json.dumps(audit.codes, sort_keys=True))
            configurations.append(config)
            final_rows, control_rows = audited_experiment(inputs, name, audit, terrain)
            vertices.update(final_rows)
            manual.update(control_rows)
            for key, task in review.tasks.items():
                if key[0] != name:
                    continue
                rows = [final_rows[(*key, vertex)] for vertex in task.vertices]
                for row in rows:
                    row.update(resolution_m=resolution, n_photos=len(images))
                summary, segments, shares, polygon, trajectory = characterize_task(task, rows, audit, inputs.inherited[key])
                old_crossings = int(proposed.loc[key, "edges_crossing_seams"])
                contours.append(config | summary | dict(proposed_edges_crossing_seams_11a=old_crossings))
                edges.extend(segments)
                contributions.extend(shares)
                geometry[key] = polygon, trajectory

    vertices_table, contour_table = pd.DataFrame(vertices.values()), pd.DataFrame(contours)
    edge_table = pd.DataFrame(edges)
    control = evaluate_control(review.control, manual.values(), vertices.values(), review.proposals, resolutions,
                               inputs.snapshot.exposures, inputs.first_control, inputs.event_ids)
    clicks, manual_summary = manual_diagnostics(review, vertices)
    tables = {
        "vertices": vertices_table, "arestas": edge_table, "contornos": contour_table, "controle": control,
        "controle-estatisticas": control_statistics(control), "assistencia": summarize_assistance(vertices_table),
        "costuras": _seam_contacts(edge_table), "manuais": clicks,
        "geometria-estatisticas": apparent_statistics(contour_table, edge_table),
        "contribuicoes": pd.DataFrame(contributions, columns=[*TASK_KEY, "source_code", "image", "pixels", "area_m2", "share_of_valid"]),
        "configuracoes": pd.DataFrame(configurations),
    }
    for name, fields in (("vertices", VERTEX_KEY), ("contornos", TASK_KEY), ("controle", VERTEX_KEY),
                         ("arestas", (*TASK_KEY, "edge_order")), ("configuracoes", ("experiment",))):
        require_keys(tables[name], list(fields), name)
    if (len(vertices_table) != inputs.inventory["expected_vertices"] or set(geometry) != set(review.tasks)
            or len(edge_table) != len(vertices_table) or len(control) != len(review.control)):
        raise ValueError("As contagens e chaves consolidadas divergem da fila verificada.")
    for name, table in tables.items():
        table.to_csv(work / f"{name}.csv", index=False)
    vectors = vector_features(vertices_table, edge_table, contour_table, control, geometry)
    vector_proof = export_geopackage(work / GPKG, vectors)
    return tables, vector_proof, manual_summary


def verify_source_snapshot(paths, sources, *, rasters=False):
    """Fail closed when an input authority changed since the audited review."""
    refs = [*sources["selection"].values(), *sources["authority"].values(),
            *(ref for group in sources["approvals"].values() for ref in group.values()),
            sources["proposals"]["manifest"], sources["proposals"]["current"],
            *sources["proposals"]["tables"].values(), *sources["proposals"]["cases"].values()]
    review = sources["review"]
    if read_json(_check_reference(paths, review["manifest"]))["snapshot_id"] != review["snapshot_id"]:
        raise ValueError("O estado da revisão 11B mudou. Execute uma nova consolidação.")
    refs.extend([*review["tables"].values(), *review["events"]])
    for config in sources["configurations"].values():
        refs.extend((config["mdt"]["mdt_manifest"], config["orthophoto"]))
        if config["orthophoto_current"]:
            refs.append(config["orthophoto_current"])
        if rasters:
            refs.extend([*config["orthophoto_products"].values(), *(
                config["mdt"][name] for name in ("mdt", "mdt_validity", "mdt_support"))])
    for reference in refs:
        _check_reference(paths, reference)
    _check_reference(paths, review["manifest"])
    return True


def _store_review_snapshot(inputs, work):
    """Keep the exact mutable 11B manifests and projections with the immutable run."""
    review = inputs.sources["review"]
    target = work / "review_snapshot"
    target.mkdir()
    for ref in (review["manifest"], *review["tables"].values()):
        source = _check_reference(inputs.paths, ref)
        frozen = target / source.name
        shutil.copyfile(source, frozen)
        if file_record(frozen) != {key: ref[key] for key in ("bytes", "sha256")}:
            raise ValueError(f"O registro da revisão mudou durante a consolidação: {source}.")


def _build(inputs, work):
    start = perf_counter()
    tables, vector_proof, manual_summary = _configuration_tables(inputs, work)
    _store_review_snapshot(inputs, work)
    inputs.review.verify_current()
    sources_preserved = verify_source_snapshot(inputs.paths, inputs.sources, rasters=True)
    contours, control = tables["contornos"], tables["controle"]
    counts = inputs.inventory
    readiness = dict(
        inputs_11b_valid=counts["inputs_ready_for_11c"], all_cases_reviewed=counts["all_cases_reviewed"],
        proposal_version_verified=counts["proposal_version_verified"], review_snapshot_verified=sources_preserved,
        expected_vertices=counts["expected_vertices"], digitized_vertices=int(tables["vertices"].digitized.sum()),
        not_identifiable_vertices=counts["not_identifiable"], pending_vertices=counts["pending"],
        confirmed_proposals=counts["confirmed_proposals"], confirmed_alternatives=counts["confirmed_alternatives"],
        manually_corrected=counts["manually_corrected"], manually_digitized=counts["manually_digitized"],
        expected_contours=counts["expected_tasks"], complete_contours=int(contours.complete.sum()),
        valid_contours=int(contours.valid.sum()), invalid_contours=int(contours.geometry_status.eq("invalid").sum()),
        incomplete_contours=int(contours.geometry_status.eq("incomplete").sum()),
        control_expected=counts["control_expected"], control_measured=counts["control_measured"],
        control_valid_pairs=int(control.pair_valid.sum()), control_comparison_completed=len(control) == len(inputs.review.control),
        measurement_provenance_verified=bool(tables["vertices"].loc[tables["vertices"].digitized, "valid_raster_pixel"].eq(True).all()),
        seamline_diagnostics_completed=int(tables["arestas"].available.sum()) ==
        int(tables["arestas"].reindex(columns=["seam_relation"]).seam_relation.notna().sum()),
        vector_products_exported=(work / GPKG).is_file(), vector_products_verified=bool(vector_proof["layers"]),
        reference_xyz_used=counts["reference_xyz_used"], source_products_preserved=sources_preserved,
    )
    readiness["inputs_ready_for_12"] = (
        all(readiness[key] for key in ("inputs_11b_valid", "all_cases_reviewed", "proposal_version_verified",
                                       "review_snapshot_verified", "control_comparison_completed",
                                       "measurement_provenance_verified", "seamline_diagnostics_completed"))
        and len(contours) == counts["expected_tasks"]
        and all((work / f"{name}.csv").is_file() for name in SCIENCE_TABLES)
    )
    return dict(
        readiness=readiness, manual=manual_summary, vector_verification=vector_proof, review_events=len(inputs.snapshot.events),
        control_seed=inputs.review.control_seed, tables={name: len(table) for name, table in tables.items()},
        audit_seconds=inputs.audit_seconds, processing_seconds=perf_counter() - start,
    )


def run_consolidation(inputs, *, rerun=False, refresh_catalog=True):
    """Reuse a verified run or consolidate one exact review state in immutable storage."""
    request = dict(
        stage=RUN_STAGE, sources=inputs.sources, reference_xyz_used=False,
        parameters=dict(proposal_settings=asdict(inputs.review.plan.settings), informative_cutoff_px=2,
                        coordinate_convention=inputs.review.plan.ortho.grid.record(), tolerances=TOLERANCES),
        dependencies=inputs.review.plan.ortho.dependencies | dict(
            python=sys.version.split()[0], pandas=pd.__version__, sqlite=sqlite3.sqlite_version,
            geopackage_driver=ogr_version(), lab=version("photogrammetry-lab"),
        ),
        code={name: file_record(inputs.paths.path(module_path(name)))["sha256"] for name in (
            "auditoria_digitalizacao", "consolidacao_digitalizacao", "geometria_digitalizacao",
            "revisao_digitalizacao", "vetores_digitalizacao",
        )},
        limitations=list(LIMITATIONS),
    )
    if rerun:
        request["attempt"] = uuid4().hex
    base = inputs.paths.processed / CONSOLIDATION
    with locked_update(inputs.paths, base / ".update") as update:
        inputs.review.verify_current()
        verify_source_snapshot(inputs.paths, inputs.sources)
        run = _publish_artifact(base, request, lambda work, _: _build(inputs, work))
        verify_source_snapshot(inputs.paths, request["sources"])
        if run.manifest["result"]["readiness"]["inputs_ready_for_12"]:
            _write_pointer(update, base / "current.json", _reference(inputs.paths, run.path))
    if refresh_catalog:
        ProductCatalog(inputs.paths.root).refresh(digitization_only=True)
    return run


def verify_consolidation(root, run, *, rasters=False):
    """Verify an artifact and its current source snapshot before publication or use."""
    paths = ProjectPaths(root)
    verified = _artifact(run.directory)
    if (verified.manifest != run.manifest or verified.directory.parent != paths.processed / CONSOLIDATION
            or verified.manifest["request"]["stage"] != RUN_STAGE
            or not verified.manifest["result"]["readiness"]["inputs_ready_for_12"]):
        raise ValueError("A consolidação não corresponde a um produto científico íntegro da 11C.")
    verify_source_snapshot(paths, verified.manifest["request"]["sources"], rasters=rasters)
    return verified


def digitization_catalog_entry(paths, *, strict=False):
    """Resolve the current science pointer or withdraw a superseded snapshot."""
    base = paths.processed / CONSOLIDATION
    pointer = base / "current.json"
    if not pointer.is_file():
        return None
    try:
        run = _artifact(_check_reference(paths, read_json(pointer)).parent)
        verify_consolidation(paths.root, run)
    except (OSError, KeyError, TypeError, ValueError):
        if strict:
            raise
        return None
    products = {name: _reference(paths, run.directory / file) for name, file in PRODUCT_FILES.items()}
    return dict(execution_id=run.id, review_snapshot_id=run.manifest["request"]["sources"]["review"]["snapshot_id"],
                manifest=products["manifest"], products=products,
                readiness=run.manifest["result"]["readiness"])


def load_current_consolidation(root=None):
    """Return the hash-verified current data for stage 12."""
    paths = ProjectPaths(root)
    manifest = ProductCatalog(paths.root).resolve_digitization("manifest", physical=True)
    return _artifact(manifest.parent)


def scientific_table(artifact, name):
    """Load a consolidated CSV without reducing the precision of its XY values."""
    return pd.read_csv(artifact.directory / PRODUCT_FILES[name], float_precision="round_trip")
