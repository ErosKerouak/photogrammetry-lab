"""Consolidate photogrammetric evidence and sensitivity analyses without changing source geometry."""

import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from .analise_precisao import describe, safe_divide
from .armazenamento import locked_update, read_json
from .auditoria_sintese import verify_synthesis_sources
from .catalogo_produtos import ProductCatalog, _check_reference
from .etapa_09a import _write_pointer
from .filtragem_nuvens import _artifact, _publish_artifact
from .metricas_comparacao import (
    CASE_KEY, POINT_I, POINT_O, SAMPLES, STRATEGIES, TOLERANCES, VECTOR, VERTEX_KEY, discrepancy_statistics, key_list,
)
from .metricas_relevo import ALL_SAMPLES, KEY, MODEL_SAMPLES, POINT_T, ROOF_KEY, VECTORS, magnitude_metrics, vector_components
from .paths import ProjectPaths, module_path
from .reconstrucao_telhados import FIT_KEY, require_keys
from .revisao_classificacao import _reference

STAGE = Path("12_comparacao/synthesis")
RUN_STAGE = "12c_scientific_synthesis"
NOTEBOOK = "code/12c-sintese_resultados.ipynb"
MAIN, EXTENDED, MATCHED = STRATEGIES
COMMON, STRICT = SAMPLES[1:]
STAT_FIELDS = ("n_pairs", "n_vertices", "n_buildings", "n_configurations", "rmse_x_m", "rmse_y_m", "rmse_xy_m",
               "median_distance_m", "mean_distance_m", "max_distance_m", "mean_x_m", "mean_y_m",
               "sum_xy2_m2", "mse_xy_m2", "equal_building_rmse_xy_m")
RELIEF_FIELDS = ("n_used", "n_vertices", "n_buildings", "n_configurations", "n_directional",
                 "obs_rmse_xy_m", "pred_rmse_xy_m", "res_rmse_xy_m", "rmse_gain_pct", "mse_gain_pct", "cross_term_m2",
                 "obs_mse_xy_m2", "pred_mse_xy_m2", "res_mse_xy_m2", "direction_difference_deg_median",
                 "residual_parallel_m_median", "residual_transverse_m_median")
TABLES = (
    "auditoria_individuais", "configuracoes_experimentais", "sintese_intersecao", "sintese_comparacao_planimetrica",
    "metodos_referencia_fixa", "contrastes_configuracoes", "decomposicao_hierarquica", "sintese_contornos",
    "sintese_deslocamento_relevo", "comparacao_modelos", "analises_sensibilidade", "sensibilidade_edificacoes",
    "sensibilidade_controle", "controle_individual", "disponibilidade_modelagem", "sintese_costuras", "sintese_mdt",
    "dependencia_assistencia", "verificacao_independente", "atendimento_enunciado", "matriz_evidencias",
)
PRODUCTS_12C = {key: f"{key}.csv" for key in TABLES} | {"manifest": "manifest.json"}


def _xy_stats(frame):
    record = discrepancy_statistics(frame)
    return {key: record[key] for key in STAT_FIELDS}


def _keys(frame):
    return set(frame[KEY].itertuples(index=False, name=None))


def audit_individual(inputs):
    """Cross-check all modeled rows, roots, samples and the corresponding published aggregates."""
    a, b = (inputs.tables[key] for key in ("comparison", "relief"))
    measurements, model = a["discrepancias_vertices"], b["deslocamento_relevo"]
    inventory, relief_inventory = a["inventario_comparacoes"], b["inventario_modelagem"]
    roots = b["intersecoes_previstas"]
    for df, label in ((measurements, "pares 12A"), (model, "previsões 12B"), (inventory, "inventário 12A"),
                      (relief_inventory, "inventário 12B")):
        require_keys(df, KEY, label)
    require_keys(roots, [*KEY, "root_id"], "raízes 12B")
    if not _keys(inventory.loc[inventory.eligible]) == _keys(measurements) == _keys(model) or _keys(inventory) != _keys(relief_inventory):
        raise ValueError("Os inventários e as comparações individuais divergem entre 12A e 12B.")
    flags = ["eligible", *SAMPLES]
    pd.testing.assert_frame_equal(inventory.set_index(KEY)[flags].sort_index(),
                                  relief_inventory.set_index(KEY)[flags].sort_index(), check_exact=True)
    fields = [*POINT_I, *POINT_O, *VECTOR, "distance_m", *SAMPLES, "orthophoto_id", "mdt_id", "radiometric_image"]
    pd.testing.assert_frame_equal(measurements.set_index(KEY)[fields].sort_index(), model.set_index(KEY)[fields].sort_index(),
                                  check_dtype=False, check_exact=True)
    obs = measurements[POINT_I[:2]].to_numpy() - measurements[POINT_O].to_numpy()
    np.testing.assert_allclose(obs, measurements[VECTOR], rtol=0, atol=TOLERANCES["coordinates_m"])
    use = model.loc[model.model_eligible]
    chosen = roots.loc[roots.is_selected]
    if (_keys(use) != _keys(chosen) or len(chosen) != len(use) or not chosen.forward.all()
            or not chosen.compatible.all() or not _keys(roots) <= _keys(model)):
        raise ValueError("As raízes selecionadas da 12B não reproduzem os casos modelados.")
    pd.testing.assert_frame_equal(use.set_index(KEY)[POINT_T].sort_index(), chosen.set_index(KEY)[POINT_T].sort_index(),
                                  check_dtype=False, check_exact=True)
    for name, values in zip(VECTORS, vector_components(use[POINT_I[:2]], use[POINT_O], use[POINT_T[:2]]), strict=True):
        np.testing.assert_allclose(values, use[VECTORS[name]], rtol=0, atol=TOLERANCES["coordinates_m"])
    if model.loc[~model.model_eligible, POINT_T + VECTORS["res"]].notna().any(axis=None):
        raise ValueError("Predições indisponíveis devem preservar coordenadas e diferenças residuais vazias.")
    rows = []
    a_metrics = a["metricas_globais"].set_index(["strategy", "sample"])
    b_metrics = b["metricas_deslocamento"].loc[lambda df: df.scope.eq("global")].set_index(["strategy", "sample"])
    for strategy in STRATEGIES:
        for label, df, published in (("12A", measurements, a_metrics), ("12B", model, b_metrics)):
            block = df.loc[df.strategy.eq(strategy)]
            for sample in (SAMPLES if label == "12A" else ALL_SAMPLES):
                target = published.loc[(strategy, sample)]
                subset = block.loc[block[sample]]
                if label == "12A":
                    stats = _xy_stats(subset)
                    fields = ["n_pairs", "rmse_x_m", "rmse_y_m", "rmse_xy_m", "sum_xy2_m2"]
                else:
                    stats = magnitude_metrics(subset.loc[subset.model_eligible])
                    fields = ["n_used", "obs_rmse_xy_m", "pred_rmse_xy_m", "res_rmse_xy_m", "mse_gain_pct", "cross_term_m2"]
                np.testing.assert_allclose([stats[key] for key in fields], target[fields].to_numpy(dtype=float),
                                           rtol=TOLERANCES["identity"], atol=TOLERANCES["identity"], equal_nan=True)
                rows.append(dict(stage=label, strategy=strategy, sample=sample, pairs_read=len(subset),
                                 metrics_checked=json.dumps(fields), verified=True))
    return pd.DataFrame(rows)


def photogrammetric_summary(inputs):
    """Summarize all published fits by ray count, keeping internal stability separate."""
    d = inputs.tables["intersection"]
    solutions, tests, contours = (d[name] for name in ("solutions", "stochastic", "contours"))
    joined = solutions.merge(tests[FIT_KEY + ["test_status"]], on=FIT_KEY, how="left", validate="one_to_one")
    internal = d["internal"]
    strict = internal.loc[internal.comparable & ~internal.self_comparison & internal.reference_type.eq("eight_rays")]
    rows = []
    formal = [f"{kind}_sigma_{axis}_m" for kind in ("prior", "posterior") for axis in ("x", "y", "z", "horizontal", "3d")]
    for n, group in joined.groupby("n_images", sort=True):
        valid = group.loc[group.valid_solution]
        shape = contours.loc[contours.n_images.eq(n)]
        differences = strict.loc[strict.n_images.eq(n)]
        weights = valid.test_status.value_counts()
        row = dict(n_rays=n, n_planned=len(group), n_executed=int(group.executed.sum()), n_valid=len(valid),
                   n_configurations_planned=group.configuration_id.nunique(), n_configurations_valid=valid.configuration_id.nunique(),
                   n_valid_vertices=valid[VERTEX_KEY].drop_duplicates().shape[0], n_buildings=valid.building_id.nunique(),
                   n_test_accepted=int(weights.get("nao_rejeitado", 0)), n_test_rejected=int(weights.get("rejeitado", 0)),
                   n_contours_planned=len(shape), n_contours_closed=int(shape.closed_contour.sum()),
                   n_contours_valid_xy=int(shape.valid_polygon_xy.sum()), n_internal_pairs=len(differences),
                   internal_reference="fixed_eight_ray_reference", internal_excludes_self=True)
        for field in [*formal, "rmse_2d_px", "variance_factor", "geometric_condition", "max_acute_angle_deg"]:
            row[f"{field}_n"] = valid[field].count()
            row[f"{field}_median"] = valid[field].median()
            row[f"{field}_p95"] = valid[field].quantile(.95)
        row["internal_rmse_xy_m"] = describe(differences.delta_horizontal_m)["rmse"]
        row["internal_rmse_xyz_m"] = describe(differences.delta_3d_m)["rmse"]
        rows.append(row)
    return pd.DataFrame(rows)


def configuration_summary(inputs):
    """Combine experimental composition, cloud counts, terrain support and availability."""
    paths = inputs.tables
    d, a, s = (paths[name] for name in ("intersection", "comparison", "cloud"))
    geo_fields = ["experiment_id", "configuration_id", "n_images", "images", "common_area_m2", "union_area_m2",
                  "pair_ratio_min", "pair_ratio_mean", "pair_jaccard_mean", "n_camera_groups", "camera_group_composition",
                  "baseline_xy_max_m", "representative_acute_angle_deg", "median_geometric_condition_available",
                  "required_observations", "confirmed_observations", "incomplete_vertices", "complete_ready_buildings"]
    selected = d["selected"][geo_fields].rename(columns={"experiment_id": "experiment", "configuration_id": "ortho_configuration_id"})
    expected = a["configuracoes"].merge(selected, on=["experiment", "ortho_configuration_id"], validate="one_to_one")
    if len(expected) != len(a["configuracoes"]) or not expected.n_images.eq(expected.n_photos).all():
        raise ValueError("O inventário experimental da síntese diverge da 12A.")
    terrain = s["support_regions"].loc[lambda df: df.region.eq("main"), [
        "experiment", "coverage_pct", "distance_valid_p95", "max_edge_valid_p95", "triangle_area_valid_p95",
    ]].rename(columns={"coverage_pct": "mdt_main_coverage_pct"})
    cv = s["mdt_cv"].loc[lambda df: df.fold.astype(str).eq("all"), ["experiment", "rmse", "valid_fraction", "predictions"]].rename(
        columns={"rmse": "spatial_cv_rmse_m", "predictions": "spatial_cv_predictions", "valid_fraction": "spatial_cv_valid_fraction"})
    ortho = s["ortho_coverage"].loc[lambda df: df.region.eq("main"), ["experiment", "coverage", "angle_median_deg"]].rename(
        columns={"coverage": "orthophoto_main_coverage_fraction", "angle_median_deg": "orthophoto_main_median_view_angle_deg"})
    digit = paths["digitization"]["vertices"].groupby("experiment").digitized.sum().rename("digitized_vertices")
    cont = paths["digitization"]["contornos"].groupby("experiment").valid.sum().rename("valid_digitized_contours")
    availability = a["inventario_comparacoes"].pivot_table(index="experiment", columns="strategy", values="eligible", aggfunc="sum")
    expected = expected.join(digit, on="experiment").join(cont, on="experiment").join(availability, on="experiment")
    for part in (s["product_configs"], terrain, cv, ortho):
        if set(part.experiment) != set(expected.experiment):
            raise ValueError("Uma tabela de cobertura ou suporte não contém as oito configurações oficiais.")
        expected = expected.merge(part, on="experiment", validate="one_to_one")
    return expected


def planimetric_summary(frame):
    rows = []
    for scope, columns in (("global", []), ("configuration", ["experiment"]), ("building", ["building_id"]),
                           ("photo_count", ["n_photos"])):
        for keys, group in frame.groupby(["strategy", *columns], sort=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            tags = dict(zip(["strategy", *columns], keys, strict=True)) | {"scope": scope}
            for sample in SAMPLES:
                take = group.loc[group[sample]]
                rows.append(tags | dict(sample=sample, unit="m", weighting="per_pair and equal_building",
                                        vertex_keys=key_list(take)) | _xy_stats(take))
    return pd.DataFrame(rows)


def reference_method_comparison(frame):
    """Compare experimental intersections and ortho digitization against identical fixed references."""
    fields = KEY[1:] + POINT_I + POINT_O + VECTOR
    primary = frame.loc[frame.strategy.eq(MAIN) & frame[STRICT], fields]
    same = frame.loc[frame.strategy.eq(MATCHED) & frame[STRICT], CASE_KEY + POINT_I + POINT_O]
    pair = primary.merge(same, on=CASE_KEY, validate="one_to_one", suffixes=("", "_experiment"))
    if len(pair) != len(primary) or len(pair) != len(same):
        raise ValueError("As comparações por procedimento precisam usar as mesmas chaves e a mesma ortofoto.")
    np.testing.assert_allclose(pair[POINT_O], pair[[col+"_experiment" for col in POINT_O]], atol=0, rtol=0)
    rows = []
    for exp, data in pair.groupby("experiment"):
        differences = data[POINT_I[:2]].to_numpy() - data[[f"{key}_experiment" for key in POINT_I[:2]]].to_numpy()
        adjusted = data[CASE_KEY].assign(delta_x_m=differences[:, 0], delta_y_m=differences[:, 1])
        for label, values in (("orthophoto", data), ("experimental_intersection", adjusted)):
            rows.append(dict(experiment=exp, method=label, strategy=MAIN, sample=STRICT, sign="fixed_reference minus method",
                             coordinate_dimension="XY", unit="m", vertex_keys=key_list(data)) | _xy_stats(values))
    return pd.DataFrame(rows)


def hierarchical_decomposition(frame):
    """Use pair-weighted sums of squares within roofs, between roofs and for the pooled mean."""
    local = []
    for (experiment, building), group in frame.groupby(["experiment", "building_id"], sort=True):
        stats = discrepancy_statistics(group)
        n, d, s = (stats[key] for key in ("n_pairs", "mean_shift_m", "dispersion_m"))
        local.append(dict(experiment=experiment, building_id=building, n_pairs=n, n_vertices=n,
                          mean_x_m=stats["mean_x_m"], mean_y_m=stats["mean_y_m"], mean_shift_m=d, dispersion_m=s,
                          ss_shift_m2=n*d*d, ss_shape_m2=n*s*s, ss_observed_m2=stats["sum_xy2_m2"]))
    local = pd.DataFrame(local, columns=["experiment", "building_id", "n_pairs", "n_vertices", "mean_x_m", "mean_y_m",
                                                "mean_shift_m", "dispersion_m", "ss_shift_m2", "ss_shape_m2", "ss_observed_m2"])
    summary = []
    for level in ("global", "experiment", "building_id"):
        grouping = [(None, local)] if level == "global" else local.groupby(level, sort=True)
        for identifier, group in grouping:
            n = int(group.n_pairs.sum())
            ss = group[["ss_shift_m2", "ss_shape_m2", "ss_observed_m2"]].sum()
            shift, shape, total = (float(x) for x in ss)
            mean = np.average(group[["mean_x_m", "mean_y_m"]], axis=0, weights=group.n_pairs) if n else np.array([np.nan]*2)
            between = float(np.sum(group.n_pairs * np.square(group[["mean_x_m", "mean_y_m"]]-mean).sum(axis=1)))
            within = n * np.sum(mean**2) if n else np.nan
            np.testing.assert_allclose(shift + shape, total, atol=TOLERANCES["identity"], rtol=TOLERANCES["identity"])
            if n:
                np.testing.assert_allclose(within + between, shift, atol=TOLERANCES["identity"], rtol=TOLERANCES["identity"])
            fractions = safe_divide([shift, shape], total)
            if total:
                np.testing.assert_allclose(fractions.sum(), 1., atol=TOLERANCES["identity"], rtol=0)
            part = frame.loc[frame[level].eq(identifier)] if level != "global" else frame
            summary.append(dict(
                scope=level, group=identifier, n_pairs=n, n_contours=len(group), n_vertices=part[VERTEX_KEY].drop_duplicates().shape[0],
                n_buildings=part.building_id.nunique(), sum_squared_shift_m2=shift, sum_squared_shape_m2=shape,
                sum_squared_discrepancies_m2=total, sum_squared_pooled_mean_m2=within, sum_squared_between_roofs_m2=between if n else np.nan,
                mse_m2=float(safe_divide(total, n)), rmse_m=np.sqrt(float(safe_divide(total, n))),
                shift_fraction=fractions[0], shape_fraction=fractions[1], pooled_shift_m=float(np.linalg.norm(mean)),
                rms_within_roof_shape_m=np.sqrt(float(safe_divide(shape, n))),
            ))
    local["shift_fraction"] = safe_divide(local.ss_shift_m2, local.ss_observed_m2)
    local["shape_fraction"] = safe_divide(local.ss_shape_m2, local.ss_observed_m2)
    return pd.DataFrame(summary), local


def contour_summary(a, pairs):
    valid = a.loc[a.polygon_comparable]
    fields = ["delta_area_m2", "delta_area_pct", "delta_perimeter_m", "delta_perimeter_pct", "iou", "iou_translated", "shape_rmse_m"]
    groups = []
    for (strategy, building), group in valid.groupby(["strategy", "building_id"], sort=False):
        sample = pairs.merge(group[ROOF_KEY], on=ROOF_KEY, validate="many_to_one")
        stats = discrepancy_statistics(sample)
        shape = group.shape_rmse_m
        groups.append(dict(strategy=strategy, building_id=building, sample="valid_complete_contours",
                           n_contours=len(group), n_pairs=len(sample), n_vertices=stats["n_vertices"], n_buildings=1,
                           rmse_xy_m=stats["rmse_xy_m"], pooled_mean_shift_m=stats["mean_shift_m"],
                           median_contour_shift_m=group.mean_shift_m.median(), median_shape_rmse_m=shape.median(),
                           smallest_shape_rmse_configuration=group.loc[shape.idxmin(), "experiment"],
                           largest_shape_rmse_configuration=group.loc[shape.idxmax(), "experiment"]) |
                      {f"{name}_median": group[name].median() for name in fields} |
                      {f"abs_{name}_median": group[name].abs().median() for name in fields[:4]})
    return pd.DataFrame(groups)


def _relief_stats(frame):
    valid = frame.loc[frame.model_eligible]
    record = magnitude_metrics(valid)
    return {field: record[field] for field in RELIEF_FIELDS}


def relief_summary(inputs):
    data = inputs.tables["relief"]
    metrics = data["metricas_deslocamento"]
    scopes = ("global", "configuration", "building", "configuration_building")
    fields = ["strategy", "scope", "sample", "experiment", "building_id", "n_planned", "n_planimetric_eligible",
              "n_valid_geometry", "n_ambiguous", "n_individual_incompatible", *RELIEF_FIELDS]
    relief = metrics.loc[metrics.scope.isin(scopes), fields].copy()
    relief["unit"] = "m for displacement, m² for MSE, degrees for directions"
    relief["weighting"] = "per_pair"
    global_sum = relief.loc[relief.scope.eq("global")].set_index(["strategy", "sample"])
    sums = relief.res_mse_xy_m2 * relief.n_used
    denominators = [global_sum.loc[(st, sa), "res_mse_xy_m2"] * global_sum.loc[(st, sa), "n_used"]
                    for st, sa in zip(relief.strategy, relief["sample"], strict=True)]
    relief["residual_sum_squares_m2"] = sums
    relief["residual_share_of_strategy"] = safe_divide(sums, denominators)
    return relief


def building_sensitivity(planimetric, model, complete_contours):
    """Evaluate all leave-one-building-out sets while retaining the integral sample."""
    primary = planimetric.loc[planimetric.strategy.eq(MAIN) & planimetric[COMMON]]
    model = model.loc[model.strategy.eq(MAIN) & model[COMMON]]
    buildings = sorted(primary.building_id.unique())
    exclusions = [(), *((name,) for name in buildings)]
    if {"E02", "E04"} <= set(buildings):
        exclusions.append(("E02", "E04"))
    rows = []
    for excluded in exclusions:
        block = primary.loc[~primary.building_id.isin(excluded)]
        matched = model.loc[~model.building_id.isin(excluded)]
        roof = complete_contours.loc[~complete_contours.building_id.isin(excluded)]
        hierarchical, _ = hierarchical_decomposition(roof)
        result = _xy_stats(block)
        model_stats = _relief_stats(matched)
        contour = hierarchical.loc[hierarchical.scope.eq("global")].iloc[0]
        rows.append(dict(
            subset="all" if not excluded else "without_" + "_".join(excluded), excluded_buildings=json.dumps(excluded),
            strategy=MAIN, sample=COMMON, weighting="per_pair", primary=not excluded, vertex_keys=key_list(block),
            relief_modeled_pairs=model_stats["n_used"], relief_observed_rmse_m=model_stats["obs_rmse_xy_m"],
            relief_predicted_rmse_m=model_stats["pred_rmse_xy_m"], relief_residual_rmse_m=model_stats["res_rmse_xy_m"],
            relief_mse_gain_pct=model_stats["mse_gain_pct"], relief_rmse_gain_pct=model_stats["rmse_gain_pct"],
            contour_strategy=EXTENDED, contour_sample="valid_complete_contours", contour_pairs=int(contour.n_pairs),
            n_contours=int(contour.n_contours), contour_shift_fraction=contour.shift_fraction,
        ) | result)
    return pd.DataFrame(rows)


def other_sensitivity(planimetric, modeled):
    """Preserve origin and reference validity while recomputing effects for explicit subsets."""
    groups = []
    for strategy, frame in planimetric.groupby("strategy", sort=False):
        for sample in SAMPLES:
            groups.append(("reference_strategy", strategy, sample, frame.loc[frame[sample]]))
    main = planimetric.loc[planimetric.strategy.eq(MAIN) & planimetric[COMMON]]
    extended = planimetric.loc[planimetric.strategy.eq(EXTENDED) & planimetric[COMMON]]
    for family, frame, field in (("digitization_origin", main, "digitization_status"),
                                  ("stochastic_status", main, "stochastic_test_status"),
                                  ("reference_rays", extended, "n_reference_rays")):
        for label, group in frame.groupby(field, dropna=False, sort=True):
            groups.append((family, str(label), COMMON, group))
    all_rows = []
    for family, label, sample, group in groups:
        joined = modeled.merge(group[KEY], on=KEY, validate="one_to_one")
        record = _xy_stats(group)
        res = _relief_stats(joined)
        n = record["n_pairs"]
        all_rows.append(dict(
            family=family, group=label, strategy=group.strategy.iloc[0] if n else label, sample=sample, unit="m",
            weighting="per_pair and equal_building", n_modeled=res["n_used"],
            modeling_available_fraction=float(safe_divide(res["n_used"], n)),
            modeled_obs_rmse_m=res["obs_rmse_xy_m"], res_rmse_xy_m=res["res_rmse_xy_m"], mse_gain_pct=res["mse_gain_pct"],
            res_median_m=joined.loc[joined.model_eligible, "res_magnitude_m"].median(),
            n_ref_rmse_px=group.rmse_2d_px.count(), reference_median_rmse_px=group.rmse_2d_px.median(),
            n_ref_prior_sigma=group.prior_sigma_horizontal_m.count(),
            reference_median_prior_sigma_xy_m=group.prior_sigma_horizontal_m.median(),
            n_ref_posterior_sigma=group.posterior_sigma_horizontal_m.count(),
            reference_median_posterior_sigma_xy_m=group.posterior_sigma_horizontal_m.median(),
        ) | record)
    return pd.DataFrame(all_rows)


def availability_summary(individual, native_edges):
    """Count coverage by origin, roof, orthophoto and incident radiometric transitions."""
    building_edges = native_edges.loc[native_edges.radiometric_transitions.gt(0)]
    incident = pd.concat([building_edges[["experiment", "building_id", f"{side}_vertex_id"]].rename(
        columns={f"{side}_vertex_id": "vertex_id"}) for side in ("start", "end")]).drop_duplicates()
    joined = individual.merge(incident.assign(incident_transition=True), on=CASE_KEY, how="left", validate="many_to_one")
    joined["incident_transition"] = joined["incident_transition"].eq(True)
    rows = []
    for scope, keys in (("global", []), ("configuration", ["experiment"]), ("building", ["building_id"]),
                        ("origin", ["digitization_status"]), ("near_seam", ["near_seamline"]),
                        ("incident_transition", ["incident_transition"]), ("model_state", ["model_state"])):
        for identifier, block in joined.groupby(["strategy", *keys], sort=False, dropna=False):
            identifier = identifier if isinstance(identifier, tuple) else (identifier,)
            tags = dict(zip(["strategy", *keys], identifier, strict=True))
            for sample in (SAMPLES[0], *MODEL_SAMPLES):
                group = block.loc[block[sample]]
                for available, part in group.groupby("model_eligible", dropna=False):
                    stats = _xy_stats(part)
                    rows.append(tags | dict(scope=scope, sample=sample, model_eligible=bool(available),
                                            n_cases_in_group=len(group), other_source_count=int(part.only_incompatible_individual.sum()),
                                            n_near_seam=int(part.near_seamline.eq(True).sum()),
                                            n_incident_transitions=int(part.incident_transition.sum()),
                                            n_manual=int(part.digitization_status.eq("manually_digitized").sum()),
                                            median_seam_distance_m=part.seam_distance_m.median(), unit="m") | stats)
    return pd.DataFrame(rows)


def control_sensitivity(control, inspected, model):
    """Reuse all persisted control positions and attach existing same-image predictions only."""
    require_keys(control, CASE_KEY, "controle 11C")
    require_keys(inspected, CASE_KEY, "casos de controle inspecionados")
    audit_key = inspected[CASE_KEY].copy()
    audit_key["review_order"] = range(1, len(inspected)+1)
    audit_key["inspection_case"] = True
    current = control.merge(audit_key, on=CASE_KEY, how="left", validate="one_to_one")
    if current.inspection_case.eq(True).sum() != len(inspected):
        raise ValueError("Um caso inspecionado não pertence mais à amostra de controle.")
    rows = current.loc[current.pair_valid].copy()
    observed = rows[["manual_x_m", "manual_y_m"]].to_numpy() - rows[["final_x_m", "final_y_m"]].to_numpy()
    np.testing.assert_allclose(observed, rows[VECTOR], atol=TOLERANCES["coordinates_m"], rtol=0)
    np.testing.assert_allclose(np.linalg.norm(observed, axis=1), rows.distance_m, atol=TOLERANCES["coordinates_m"], rtol=0)
    chosen = model.loc[model.strategy.eq(EXTENDED) & model.model_eligible,
                       CASE_KEY + ["orthophoto_id", "mdt_id", "radiometric_image", *POINT_T]]
    chosen = chosen.rename(columns={"radiometric_image": "predicted_radiometric_image"})
    current = current.merge(chosen, on=CASE_KEY + ["orthophoto_id", "mdt_id"], how="left", validate="one_to_one")
    current["same_image_prediction_eligible"] = (current.pair_valid & current.x_t_m.notna()
                                                  & current.manual_radiometric_image.eq(current.predicted_radiometric_image))
    use = current.same_image_prediction_eligible
    current["prediction_to_control_m"] = np.where(use, np.hypot(current.x_t_m-current.manual_x_m, current.y_t_m-current.manual_y_m), np.nan)
    current["prediction_to_final_m"] = np.where(use, np.hypot(current.x_t_m-current.final_x_m, current.y_t_m-current.final_y_m), np.nan)
    current["control_all_squared_fraction"] = safe_divide(current.distance_m.pow(2), rows.distance_m.pow(2).sum())
    full = current.loc[current.pair_valid]
    parts = [("all", full), ("without_first_reviewed", full.loc[~full.review_order.eq(1)]),
             ("without_all_reviewed", full.loc[full.review_order.isna()])]
    summary = []
    for name, group in parts:
        metrics = _xy_stats(group)
        pixels = group.assign(delta_x_m=group.delta_x_px, delta_y_m=group.delta_y_px)
        pix = _xy_stats(pixels)
        paired = group.loc[group.same_image_prediction_eligible]
        summary.append(dict(
            subset=name, primary=name == "all", criterion="all valid control pairs" if name == "all" else "post-inspection sensitivity",
            n_control_records=len(current), n_prediction_control_pairs=len(paired),
            prediction_to_control_rmse_m=describe(paired.prediction_to_control_m)["rmse"],
            prediction_to_final_rmse_m=describe(paired.prediction_to_final_m)["rmse"],
            excluded_sum_squares_fraction=float(safe_divide(full.distance_m.pow(2).sum()-group.distance_m.pow(2).sum(),
                                                          full.distance_m.pow(2).sum())),
            prediction_case_keys=json.dumps(list(paired[CASE_KEY].itertuples(index=False, name=None))),
            rmse_x_px=pix["rmse_x_m"], rmse_y_px=pix["rmse_y_m"], rmse_xy_px=pix["rmse_xy_m"],
            median_distance_px=pix["median_distance_m"], mean_distance_px=pix["mean_distance_m"], max_distance_px=pix["max_distance_m"],
            sign="control minus definitive orthophoto",
        ) | metrics)
    return pd.DataFrame(summary), current


def seam_summary(inputs):
    a, b, d = (inputs.tables[k] for k in ("comparison", "relief", "digitization"))
    edges = b["diagnosticos_arestas"].loc[lambda f: f.strategy.eq(EXTENDED)]
    contours = a["metricas_contornos"].loc[lambda f: f.strategy.eq(EXTENDED)].merge(
        b["diagnosticos_contornos"][ROOF_KEY + ["n_used", "partial_modeled_vertices", "pred_dispersion_m", "res_dispersion_m"]],
        on=ROOF_KEY, validate="one_to_one")
    if (len(edges) != len(d["arestas"]) or edges.crossings.gt(0).sum() != d["arestas"].crossings.gt(0).sum()
            or edges.radiometric_transitions.sum() != d["arestas"].radiometric_transitions.sum()):
        raise ValueError("Os indicadores radiométricos da síntese divergem da consolidação 11C.")
    rows = []
    for has_seams, group in edges.groupby(edges.crossings.gt(0), sort=True):
        eligible = group.loc[group.prediction_endpoints_available]
        rows.append(dict(scope="edges", strategy=EXTENDED, crosses_or_has_interior_seam=bool(has_seams),
                         n_cases=len(group), n_buildings=group.building_id.nunique(), n_modeled=len(eligible),
                         radiometric_transitions=int(group.radiometric_transitions.sum()),
                         median_abs_observed_length_difference_m=group.delta_length_obs_m.abs().median(),
                         median_abs_paired_observed_length_difference_m=eligible.delta_length_obs_m.abs().median(),
                         median_prediction_differential_m=eligible.delta_delta_pred_m.median(),
                         median_abs_residual_length_m=eligible.delta_length_res_m.abs().median()))
    for scope, key, group in (
        *(("contours", has_seams, group) for has_seams, group in contours.groupby("interior_has_seam", sort=True)),
        *(("E01", exp, group) for exp, group in contours.loc[contours.building_id.eq("E01")].groupby("experiment")),
    ):
        rows.append(dict(scope=scope, strategy=EXTENDED, configuration=key if scope == "E01" else None,
                         crosses_or_has_interior_seam=bool(group.interior_has_seam.iloc[0]), n_cases=len(group),
                         n_buildings=group.building_id.nunique(), n_modeled_vertices=int(group.n_used.sum()),
                         n_partial_contours=int(group.partial_modeled_vertices.sum()),
                         n_crossing_edges=int(group.edges_crossing_seams.sum()),
                         rmse_observed_m=np.sqrt(np.average(group.rmse_xy_m.pow(2), weights=group.n_vertices_compared)),
                         median_shape_m=group.shape_rmse_m.median(), median_predicted_shape_m=group.pred_dispersion_m.median(),
                         median_residual_shape_m=group.res_dispersion_m.median(), median_delta_area_pct=group.delta_area_pct.median(),
                         median_delta_perimeter_pct=group.delta_perimeter_pct.median(),
                         median_iou=group.iou.median(), median_translated_iou=group.iou_translated.median()))
    return pd.DataFrame(rows)


def mdt_summary(relief):
    raw = relief["deslocamento_relevo"]
    use = raw.loc[raw.strategy.eq(EXTENDED) & raw.building_id.eq("E04") & raw.model_eligible].copy()
    use["abs_h_i_tan_theta_m"] = use.h_i_m.abs() * use.ray_tan_theta
    use["abs_h_t_tan_theta_m"] = use.h_t_m.abs() * use.ray_tan_theta
    np.testing.assert_allclose(use.abs_h_t_tan_theta_m, use.pred_magnitude_m, atol=1e-7, rtol=0)
    columns = ["abs_h_i_tan_theta_m", "abs_h_t_tan_theta_m", "ray_tan_theta"]
    compared = use.groupby("experiment")[columns].median().add_suffix("_median").reset_index()
    return relief["diagnostico_e04"].merge(compared, on="experiment", validate="one_to_one")


def independent_checks(inputs):
    """Report each dimensional check in its original sign and count physical points explicitly."""
    early, site = (inputs.tables[k] for k in ("intersection", "cloud"))
    d07 = early["external_discrepancies"]
    surveyed = d07[["point_id", "ref_x_m", "ref_y_m", "ref_z_m"]]
    a = d07.rename(columns={k: v for k, v in zip(
        ("adjusted_x_m","adjusted_y_m","adjusted_z_m","adjusted_delta_x_m","adjusted_delta_y_m","adjusted_delta_z_m",
         "adjusted_horizontal_m","adjusted_spatial_m","photo_count","adjusted_external_valid"),
        ("x_m","y_m","z_m","delta_x_m","delta_y_m","delta_z_m","distance_xy_m","distance_xyz_m","photo_count","observed"),
        strict=True)}).assign(stage="07B", dimension="XYZ", sign="intersection minus check coordinate", inside_context=True)
    b = site["external_09"].rename(columns={"bilinear_z_m":"z_m", "reference_minus_raster_m":"delta_z_m",
                                           "compatibility":"status", "raster_valid":"observed"}).merge(
        surveyed, on="point_id", validate="many_to_one").assign(stage="09C", dimension="Z", sign="check coordinate minus raster terrain")
    b[["x_m","y_m"]] = np.nan
    c = early["external_10"].rename(columns={"distance_m":"distance_xy_m"}).merge(surveyed, on="point_id", validate="many_to_one")
    c = c.assign(stage="10B", dimension="XY", sign="check coordinate minus orthophoto", observed=c.status.eq("measured"))
    wanted = ["stage", "dimension", "sign", "experiment", "point_id", "status", "observed", "inside_context", "photo_count",
              "x_m","y_m","z_m","ref_x_m","ref_y_m","ref_z_m","delta_x_m","delta_y_m","delta_z_m","distance_xy_m","distance_xyz_m"]
    details = pd.concat([a.reindex(columns=wanted), b.reindex(columns=wanted), c.reindex(columns=wanted)], ignore_index=True)
    detail_rows = details.assign(scope="point")
    rows = []
    for stage, group in details.groupby("stage", sort=False):
        values = group.loc[group.observed]
        results = {f"rmse_{name}_m": describe(values[field])["rmse"] for name, field in (
            ("x","delta_x_m"), ("y","delta_y_m"), ("z","delta_z_m"), ("xy","distance_xy_m"), ("xyz","distance_xyz_m"))}
        rows.append(dict(stage=stage, scope="summary", dimension=group.dimension.iloc[0], sign=group.sign.iloc[0],
                         n_cases=len(group), n_observed=len(values), n_physical_points=values.point_id.nunique(),
                         observed_point_ids=json.dumps(sorted(values.point_id.unique().astype(int).tolist())),
                         min_xy_m=values.distance_xy_m.min(), max_xy_m=values.distance_xy_m.max()) | results)
    return pd.concat([detail_rows, pd.DataFrame(rows)], ignore_index=True)


def assignment_audit(inputs, tables):
    """Record the assignment evidence and leave the manuscript and submission as separate outcomes."""
    d, a, b = (inputs.tables[key] for key in ("digitization", "comparison", "intersection"))
    plan = tables["configuracoes_experimentais"]
    fits = tables["sintese_intersecao"]
    verified = tables["verificacao_independente"]
    c = _check_reference(inputs.paths, inputs.sources["manuscript_at_audit"]["content.tex"])
    template = r"\lipsum" in c.read_text(encoding="utf-8")
    nominate = b["adjustment_parameters"]["sigma_px"]
    cam = b["camera"]
    cross = tables["sintese_comparacao_planimetrica"]
    global_a = cross.loc[cross.strategy.eq(MAIN) & cross.scope.eq("global") & cross["sample"].eq(COMMON)]
    points_ok = set(verified.loc[verified.scope.eq("point"), "point_id"].dropna()) == {33,35,36}
    yes, limited, partial, pending, unverified = (
        "Atendido", "Atendido com limitações documentadas", "Parcialmente atendido", "Pendente",
        "Não verificável com os produtos disponíveis",
    )
    cases = [
        ("a", "Ortofotos convencionais, MDTs e nuvens com 2 a 6 fotografias", "08–10",
         "configuracoes_experimentais.csv", limited if plan.n_photos.min() == 2 and plan.n_photos.max() == 6 else partial,
         "Coberturas e limitações por configuração no catálogo."),
        ("b", "Interseções de 2 a 8 raios", "07C–07E", "sintese_intersecao.csv",
         yes if set(fits.n_rays) == set(range(2,9)) and fits.n_valid.gt(0).all() else partial, ""),
        ("c", "Comparações entre procedimentos e recobrimentos", "12A–12C",
         "sintese_comparacao_planimetrica.csv; metodos_referencia_fixa.csv; contrastes_configuracoes.csv",
         yes if len(cross) and len(tables["metodos_referencia_fixa"]) else partial, ""),
        ("d", "Cinco edificações nos produtos das oito configurações", "06, 10, 11C",
         "configuracoes_experimentais.csv; 11C/contornos.csv",
         limited if d["contornos"].building_id.nunique() >= 5 and len(plan) == 8
         and d["contornos"].groupby("experiment").building_id.nunique().ge(5).all() else partial,
         "A disponibilidade das observações por fotografia varia entre os vértices."),
        ("e", "Precisão nominal de meio pixel e correções sistemáticas", "02, 03, 07D–07F",
         "07d_reconstruction_config.json; 07E precisão e resíduos; 08B modelo de Brown",
         limited if nominate == .5 else partial, "Explicitar a calibração, os resíduos e as rejeições estocásticas na redação."),
        ("f", "POEs fixos, sem estimação livre", "07D, 08B–08G, 10",
         "08b_camera_manifest.json; 12B/manifest.json",
         yes if cam["eop_fixed"] else partial, ""),
        ("g", "Ordem de rotações R(kappa) R(phi) R(omega)", "03, 07, 08B",
         "fotogrametria.rotation_matrix; 08b_camera_manifest.json",
         yes if cam["rotation_order"] == "R(kappa) @ R(phi) @ R(omega)" else partial, ""),
        ("h", "Resíduos e precisões para os casos experimentados", "07D–07F",
         "sintese_intersecao.csv; 07d_residuals; 07E; 07F",
         limited if int(fits.n_planned.sum()) == len(b["solutions"]) else partial,
         "O inventário preserva soluções sem ajuste e rejeições do teste global."),
        ("i", "EMQs em relação à interseção fotogramétrica", "12A–12C",
         "sintese_comparacao_planimetrica.csv",
         yes if len(global_a) == 1 and global_a.rmse_xy_m.notna().all() else partial, ""),
        ("j", "Uso dos pontos de verificação para avaliação externa", "07B, 09C, 10B",
         "verificacao_independente.csv",
         limited if points_ok else partial, "A 09C e a 10B têm apenas um ponto físico verificável dentro do domínio."),
        ("k", "Artigo científico completo", "13", "paper/content.tex; paper/abstract.tex",
         pending if template else partial, "Redigir, organizar os resultados, compilar e verificar o artigo."),
        ("l", "Prazo e entrega", "Trabalho prático", "Enunciado, item l",
         unverified, "Confirmar calendário e registrar comprovante de entrega."),
    ]
    return pd.DataFrame(cases, columns=["item", "requirement", "stage", "evidence", "status", "pending_work"])


def evidence_matrix(tables):
    """Link numerical results, qualitative evidence and admissible interpretations."""
    a, b = tables["sintese_comparacao_planimetrica"], tables["sintese_deslocamento_relevo"]
    photo = a.loc[a.strategy.eq(MAIN) & a["sample"].eq(COMMON) & a.scope.eq("photo_count")].sort_values("n_photos")
    cfg = a.loc[a.strategy.eq(MAIN) & a["sample"].eq(COMMON) & a.scope.eq("configuration")].set_index("experiment")
    local = tables["decomposicao_hierarquica"].loc[lambda f: f.scope.eq("global")].iloc[0]
    main = b.loc[b.strategy.eq(MAIN) & b["sample"].eq(COMMON)]
    relief = main.loc[main.scope.eq("global")].iloc[0]
    e02 = main.loc[main.scope.eq("building") & main.building_id.eq("E02")].iloc[0]
    control = tables["sensibilidade_controle"].set_index("subset")
    cross = tables["sintese_costuras"].loc[lambda f: f.scope.eq("edges") & f.crosses_or_has_interior_seam].iloc[0]
    ortho = tables["verificacao_independente"].loc[lambda f: f.stage.eq("10B") & f.scope.eq("summary")].iloc[0]
    shape = tables["sintese_contornos"].loc[lambda f: f.strategy.eq(EXTENDED)]
    questions = [
        ("Quantidade de fotografias e discrepâncias",
         f"EMQ por quantidade {', '.join(f'{r.n_photos:.0f} fotos {r.rmse_xy_m:.3f} m' for r in photo.itertuples())}.",
         "Os experimentos também variam em composição, MDT e origem radiométrica.", "A · comum", "sintese_comparacao_planimetrica.csv",
         "Associação descritiva no bloco.", "Efeito causal isolado da quantidade.", "associacao_descritiva"),
        ("Composição fotográfica",
         f"C05 e C06 têm quatro fotos e EMQs {cfg.loc['C05','rmse_xy_m']:.3f} e {cfg.loc['C06','rmse_xy_m']:.3f} m.",
         "Incluem perspectivas distintas e têm trajetórias de composição próprias.", "A · comum", "contrastes_configuracoes.csv",
         "Há variação entre composições de igual tamanho.", "Identificação de foto causal isolada.", "resultado_direto"),
        ("Preservação da forma",
         f"IoU transladada mediana por telhado de {shape.iou_translated_median.min():.3f} a {shape.iou_translated_median.max():.3f}.",
         "A remoção da translação é diagnóstica e preserva a geometria.", "B · contornos válidos", "sintese_contornos.csv",
         "As formas apresentam concordância variável.", "Exatidão da posição após translação.", "resultado_direto"),
        ("Predomínio das translações",
         f"{100*local.shift_fraction:.2f}% do MSE associado às translações de {local.n_contours} contornos.",
         "As somas de quadrados são ponderadas por vértice.", "B · contornos válidos", "decomposicao_hierarquica.csv",
         "A translação por contorno domina a decomposição matemática.", "Causa física identificada pela decomposição.", "resultado_direto"),
        ("Deslocamento de relevo",
         f"{relief.n_used} casos, redução do MSE de {relief.mse_gain_pct:.2f}%.",
         "A previsão usa POEs, MDTs e a fotografia contribuinte observada.", "A · 12A comum, modelados", "sintese_deslocamento_relevo.csv",
         "Elevada concordância geométrica no subconjunto.", "Fração causal ou validação independente.", "compatibilidade_geometrica"),
        ("Costuras radiométricas",
         f"{cross.n_cases} arestas com cruzamento e {cross.n_modeled} modeladas nos dois extremos.",
         "A E01 em C03, C05 e C06 tem diagnóstico parcial.", "B · arestas homólogas", "sintese_costuras.csv",
         "Mudanças de perspectiva coincidem com diferenças de forma em casos ilustrativos.", "Causalidade exclusiva da costura.", "compatibilidade_geometrica"),
        ("Superfícies elevadas na E04",
         f"{int(tables['sintese_mdt'].prior_elevated_surface_alert.sum())} configurações com alerta herdado.",
         "Ângulo do raio e separação vertical variam simultaneamente.", "B · E04", "sintese_mdt.csv",
         "Separações menores são geometricamente compatíveis com uma superfície elevada.", "Qualidade altimétrica inferida da concordância XY.", "hipotese_condicionada"),
        ("Dificuldade na E02",
         f"{100*e02.residual_share_of_strategy:.2f}% da soma dos quadrados residuais da estratégia A.",
         "A inspeção do controle C08/E02/V06 indica feições possivelmente distintas.", "A · 12A comum, modelados", "sintese_deslocamento_relevo.csv",
         "A E02 concentra diferenças residuais e merece discussão específica.", "Erro de identificação comprovado para todos os casos.", "resultado_direto_e_hipotese"),
        ("Assistência e amostra de controle",
         f"EMQs {control.loc['all','rmse_xy_m']:.3f} m integral e "
         f"{control.loc['without_all_reviewed','rmse_xy_m']:.3f} m na sensibilidade de dez casos.",
         "Mesmo pesquisador e informação compartilhada, com inspeção posterior.", "11C · controle integral e sensibilidade", "sensibilidade_controle.csv",
         "A concordância é sensível a dois casos.", "Validação independente ou superioridade do procedimento.", "resultado_direto"),
        ("Limites da verificação independente",
         f"10B tem {int(ortho.n_observed)} medições de {int(ortho.n_physical_points)} ponto físico.",
         "A 07B é XYZ, a 09C verifica Z e a 10B verifica XY.", "Pontos do enunciado conforme domínio", "verificacao_independente.csv",
         "Os resultados mostram o desempenho local das verificações.", "Generalização para os telhados ou para toda a área.", "resultado_direto"),
    ]
    return pd.DataFrame(questions, columns=["question", "quantitative_evidence", "qualitative_evidence", "sample", "table",
                                           "admissible_interpretation", "unsupported_interpretation", "strength"])


def _build(inputs, work):
    d, a, b = (inputs.tables[key] for key in ("digitization", "comparison", "relief"))
    pairs, relief = a["discrepancias_vertices"], b["deslocamento_relevo"]
    audit = audit_individual(inputs)
    complete = a["metricas_contornos"].loc[lambda f: f.strategy.eq(EXTENDED) & f.polygon_comparable, ROOF_KEY]
    extended = pairs.merge(complete, on=ROOF_KEY, validate="many_to_one")
    hier, local = hierarchical_decomposition(extended)
    hier = pd.concat([hier, local.assign(scope="contour")], ignore_index=True).assign(
        strategy=EXTENDED, sample="valid_complete_contours", weighting="per_vertex", unit="m; squared sums in m²")
    sensitivity, control = control_sensitivity(d["controle"], inputs.tables["control_cases"], relief)
    contrasts = a["comparacoes_pareadas"].loc[lambda f: f["sample"].eq(STRICT) & (
        f.same_photo_count | f.official_transition | f.extreme_photo_counts)]
    inputs_ready = verify_synthesis_sources(inputs.paths, inputs.sources)
    outputs = dict(
        auditoria_individuais=audit, configuracoes_experimentais=configuration_summary(inputs),
        sintese_intersecao=photogrammetric_summary(inputs), sintese_comparacao_planimetrica=planimetric_summary(pairs),
        metodos_referencia_fixa=reference_method_comparison(pairs), contrastes_configuracoes=contrasts,
        decomposicao_hierarquica=hier, sintese_contornos=contour_summary(a["metricas_contornos"], pairs),
        sintese_deslocamento_relevo=relief_summary(inputs),
        comparacao_modelos=b["comparacao_modelos"].loc[lambda f: f.scope.isin(("global","configuration"))],
        analises_sensibilidade=other_sensitivity(pairs, relief), sensibilidade_edificacoes=building_sensitivity(pairs, relief, extended),
        sensibilidade_controle=sensitivity, controle_individual=control, disponibilidade_modelagem=availability_summary(relief, d["arestas"]),
        sintese_costuras=seam_summary(inputs), sintese_mdt=mdt_summary(b), verificacao_independente=independent_checks(inputs),
    )
    support = b["resumo_observacoes_originais"].loc[lambda f: f["sample"].eq(COMMON)]
    relationship = b["correlacoes_descritivas"].loc[lambda f: f.scope.eq("original_observations"),
                                                       ["group","pearson","spearman","n_paired"]]
    relation = support.merge(relationship, left_on="origin", right_on="group", how="left", validate="many_to_one")
    relation.loc[~relation.strategy.eq(MAIN), ["pearson", "spearman", "n_paired"]] = np.nan
    outputs["dependencia_assistencia"] = relation.drop(columns="group")
    outputs["atendimento_enunciado"] = assignment_audit(inputs, outputs)
    outputs["matriz_evidencias"] = evidence_matrix(outputs)
    authors = inputs.versions
    lineage = {
        "sintese_intersecao": ("reconstruction", "precision", "observation_review_07f"),
        "configuracoes_experimentais": ("plan", "sfm_08g", "filtering_08h", "mdt_report_09c", "ortho_report_10", "digitization"),
        "sensibilidade_controle": ("digitization", "control_review", "relief_12b"),
        "controle_individual": ("digitization", "control_review", "relief_12b"),
        "verificacao_independente": ("reconstruction", "mdt_report_09c", "comparison_12a"),
    }
    for name, frame in outputs.items():
        keys = lineage.get(name, ("comparison_12a", "relief_12b"))
        frame.assign(source_versions=json.dumps({key: authors[key] for key in keys}, sort_keys=True)).to_csv(
            work / PRODUCTS_12C[name], index=False,
        )
    checks = dict(
        inputs_verified=inputs_ready, source_versions_verified=inputs_ready, individual_metrics_verified=bool(audit.verified.all()),
        photogrammetric_summary_completed=outputs["sintese_intersecao"].n_planned.sum() == len(inputs.tables["intersection"]["solutions"]),
        sfm_mdt_summary_completed=len(outputs["configuracoes_experimentais"]) == len(a["configuracoes"]),
        orthophoto_summary_completed=bool(outputs["configuracoes_experimentais"].orthophoto_main_coverage_fraction.notna().all()),
        digitization_summary_completed=int(outputs["configuracoes_experimentais"].digitized_vertices.sum()) == int(d["vertices"].digitized.sum()),
        planimetric_summary_completed=bool(audit.loc[audit.stage.eq("12A")].verified.all()),
        hierarchical_decomposition_verified=int(hier.loc[hier.scope.eq("global"), "n_pairs"].iloc[0]) == len(extended),
        relief_summary_completed=bool(audit.loc[audit.stage.eq("12B")].verified.all()),
        building_sensitivity_completed=int(outputs["sensibilidade_edificacoes"].primary.sum()) == 1,
        building_weighting_completed=outputs["sensibilidade_edificacoes"].equal_building_rmse_xy_m.notna().all(),
        reference_sensitivity_completed=outputs["analises_sensibilidade"].loc[lambda f: f.family.eq("reference_strategy")].strategy.nunique() == len(STRATEGIES),
        modeling_availability_analyzed=outputs["disponibilidade_modelagem"].model_eligible.nunique() > 0,
        control_sensitivity_completed=int(sensitivity.loc[sensitivity.primary, "n_pairs"].iloc[0]) == int(d["controle"].pair_valid.sum()),
        independent_verification_consolidated=set(outputs["verificacao_independente"].stage) == {"07B", "09C", "10B"},
        assignment_requirements_audited=set(outputs["atendimento_enunciado"].item) == set("abcdefghijkl"),
        scientific_evidence_matrix_completed=len(outputs["matriz_evidencias"]) == 10,
        source_products_preserved=inputs_ready,
    )
    checks["scientific_processing_completed"] = all(checks.values()) and set(outputs) == set(TABLES)
    checks["inputs_ready_for_13"] = bool(checks["scientific_processing_completed"] and
                                         outputs["atendimento_enunciado"].status.notna().all())
    return dict(readiness=checks, rows={name: len(frame) for name, frame in outputs.items()},
                digitization=inputs.catalogs["digitization"], planimetric=inputs.catalogs["comparison"], relief=inputs.catalogs["relief"])


def run_synthesis(inputs, *, rerun=False, refresh_catalog=True):
    """Publish an immutable synthesis exclusively from the already computed inputs."""
    paths = inputs.paths
    base = paths.processed / STAGE
    recipe = dict(
        stage=RUN_STAGE, sources=inputs.sources, versions=inputs.versions, strategies=list(STRATEGIES), samples=list(ALL_SAMPLES),
        eligibility=dict(planar="12A published flags", relief="12B eligible mosaic root", contour="valid complete polygons from 12A",
                         control="11C valid pair; inspected exclusions only in labeled subsets"),
        weights="per pair, equal building based on mean of building MSEs, and pair-weighted within and between roofs",
        signs="I minus O, I minus T, T minus O; control and independent checks retain source conventions",
        sensitivities="complete subsets, all leave-one-building-out subsets, joint E02/E04 exclusion, source/reference/model availability",
        limitations=["shared observations and fixed EOPs", "predictions conditioned on contributing photograph",
                     "one physical external check point for 09C and 10B inside their domains", "editorial synthesis separate from submission"],
        tolerances=TOLERANCES,
        code={name: _reference(paths, paths.path(module_path(name))) for name in (
            "auditoria_sintese", "sintese_resultados", "metricas_comparacao", "metricas_relevo",
        )},
        dependencies=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__),
    )
    if rerun:
        recipe["attempt"] = uuid4().hex

    def build(work, _):
        start = perf_counter()
        return _build(inputs, work) | {"processing_seconds": perf_counter() - start}

    with locked_update(paths, base / ".update") as update:
        verify_synthesis_sources(paths, inputs.sources)
        run = _publish_artifact(base, recipe, build)
        verify_synthesis_sources(paths, inputs.sources)
        if run.manifest["result"]["readiness"]["inputs_ready_for_13"]:
            _write_pointer(update, base / "current.json", _reference(paths, run.path))
    if refresh_catalog:
        ProductCatalog(paths.root).refresh(synthesis_only=True)
    return run


def verify_synthesis(paths, run):
    """Require a current, complete scientific synthesis before external use."""
    artifact = _artifact(run.directory)
    if (artifact.directory.parent != paths.processed / STAGE or run.manifest != artifact.manifest
            or artifact.manifest["request"]["stage"] != RUN_STAGE
            or not artifact.manifest["result"]["readiness"]["inputs_ready_for_13"]):
        raise ValueError("A síntese 12C não é uma execução científica completa e verificada.")
    verify_synthesis_sources(paths, artifact.manifest["request"]["sources"])
    return artifact


def synthesis_catalog_entry(paths, *, strict=False):
    pointer = paths.processed / STAGE / "current.json"
    if not pointer.is_file():
        return None
    try:
        run = verify_synthesis(paths, _artifact(_check_reference(paths, read_json(pointer)).parent, verify=False))
    except (OSError, ValueError, TypeError, KeyError):
        if strict:
            raise
        return None
    return dict(execution_id=run.id, versions=run.manifest["request"]["versions"], readiness=run.manifest["result"]["readiness"],
                products={key: _reference(paths, run.directory / name) for key, name in PRODUCTS_12C.items()})


def load_current_synthesis(root=None):
    """Resolve the current synthesis for writing and review in stage 13."""
    catalog = ProductCatalog(root)
    return _artifact(catalog.resolve_synthesis("manifest", physical=True).parent)


def synthesis_table(run, name):
    """Read a synthesis table without rounding or reinterpreting recorded coordinates."""
    return pd.read_csv(run.directory / PRODUCTS_12C[name], float_precision="round_trip")
