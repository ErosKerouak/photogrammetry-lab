"""Summarize relief vectors, homologous geometry and the original experimental samples."""

import numpy as np
import pandas as pd

from .analise_precisao import describe, relative_gain, safe_divide
from .geometria_digitalizacao import outline_geometry
from .metricas_comparacao import (
    CASE_KEY, POINT_I, POINT_O, SAMPLES, STRATEGIES, TOLERANCES, VECTOR, VERTEX_KEY,
    discrepancy_statistics, key_list, polygon_overlap,
)
from .reconstrucao_telhados import require_keys

KEY = ["strategy", *CASE_KEY]
ROOF_KEY = KEY[:-1]
POINT_T = ["x_t_m", "y_t_m", "z_t_m"]
POINT_PLANE = ["x_plane_m", "y_plane_m"]
VECTORS = {name: [f"{name}_dx_m", f"{name}_dy_m"] for name in ("obs", "pred", "res")}
MODEL_SAMPLES = ("modeled_common_configurations", "modeled_strict_strategies")
ALL_SAMPLES = (*SAMPLES, *MODEL_SAMPLES)
VECTOR_ZERO_M = 1e-9
ANGLE_AGREEMENT_DEG = 30.
SCOPES = {
    "global": [], "configuration": ["experiment"], "building": ["building_id"],
    "configuration_building": ["experiment", "building_id"], "photo_count": ["n_photos"],
    "radiometric_image": ["radiometric_image"], "digitization_origin": ["digitization_status"],
}


def vector_components(reference, observed, predicted):
    """Return signed vectors in metres and verify the chain O → T → I."""
    reference, observed, predicted = (np.asarray(values, dtype=np.float64).reshape(-1, 2)
                                      for values in (reference, observed, predicted))
    obs, pred, res = reference - observed, reference - predicted, predicted - observed
    np.testing.assert_allclose(obs, pred + res, rtol=0, atol=TOLERANCES["coordinates_m"], equal_nan=False)
    return obs, pred, res


def directional_metrics(observed, predicted, residual):
    """Keep angles undefined when either vector is negligible."""
    observed, predicted, residual = (np.asarray(values, dtype=np.float64).reshape(-1, 2)
                                      for values in (observed, predicted, residual))
    no, npred = np.linalg.norm(observed, axis=1), np.linalg.norm(predicted, axis=1)
    directions = (no > VECTOR_ZERO_M) & (npred > VECTOR_ZERO_M)
    cosines = safe_divide(np.sum(observed * predicted, axis=1), np.where(directions, no * npred, 0.))
    axis = np.divide(predicted, npred[:, None], out=np.full_like(predicted, np.nan),
                     where=npred[:, None] > VECTOR_ZERO_M)
    perpendicular = np.column_stack((-axis[:, 1], axis[:, 0]))
    return dict(
        direction_comparable=directions, direction_cosine=np.clip(cosines, -1., 1.),
        direction_difference_deg=np.degrees(np.arccos(np.clip(cosines, -1., 1.))),
        residual_parallel_m=np.sum(residual * axis, axis=1), residual_transverse_m=np.sum(residual * perpendicular, axis=1),
    )


def add_vector_diagnostics(frame):
    """Attach the exact and plane vector results without modifying either input position."""
    result = frame.copy()
    obs = result[POINT_I[:2]].to_numpy() - result[POINT_O].to_numpy()
    np.testing.assert_allclose(obs, result[VECTOR], rtol=0, atol=TOLERANCES["coordinates_m"])
    result[VECTORS["obs"]] = obs
    result["obs_magnitude_m"] = np.linalg.norm(obs, axis=1)
    for flag, columns, suffix in (("model_eligible", POINT_T[:2], ""), ("plane_available", POINT_PLANE, "_plane")):
        take = result.loc[result[flag]]
        vectors = vector_components(take[POINT_I[:2]], take[POINT_O], take[columns])
        for name, vector in zip(("pred", "res"), vectors[1:], strict=True):
            fields = [f"{name}{suffix}_{component}" for component in ("dx_m", "dy_m")]
            result[fields] = np.nan
            result.loc[take.index, fields] = vector
            result.loc[take.index, f"{name}{suffix}_magnitude_m"] = np.linalg.norm(vector, axis=1)
        for name, values in directional_metrics(*vectors).items():
            if name == "direction_comparable":
                result[f"{name}{suffix}"] = False
            else:
                result[f"{name}{suffix}"] = np.nan
            result.loc[take.index, f"{name}{suffix}"] = values
    result["pred_model_separation_m"] = np.linalg.norm(result[POINT_T[:2]].to_numpy() - result[POINT_PLANE].to_numpy(), axis=1)
    bilinear, plane = (result[p].to_numpy() for p in (VECTORS["pred"], ["pred_plane_dx_m", "pred_plane_dy_m"]))
    result["model_direction_difference_deg"] = directional_metrics(bilinear, plane, bilinear - plane)["direction_difference_deg"]
    return result


def attach_model_samples(inventory, individual):
    """Derive further common sets without changing the flags inherited from 12A."""
    require_keys(inventory, KEY, "inventário 12A")
    require_keys(individual, KEY, "previsões 12B")
    original = inventory.loc[inventory.eligible, KEY + list(SAMPLES)].set_index(KEY).sort_index()
    current = individual.set_index(KEY).sort_index()
    pd.testing.assert_frame_equal(original, current[list(SAMPLES)], check_dtype=False)
    result = individual.copy()
    n_configurations = inventory.experiment.nunique()
    common_keys = {}
    for strategy, group in result.loc[result.model_eligible & result.common_configurations].groupby("strategy"):
        counts = group.groupby(VERTEX_KEY).experiment.nunique()
        common_keys[strategy] = set(counts[counts.eq(n_configurations)].index)
    keys = [common_keys.get(strategy, set()) for strategy in STRATEGIES]
    strict = set.intersection(*keys)
    result[MODEL_SAMPLES[0]] = [
        (b, v) in common_keys.get(strategy, ()) for strategy, b, v in result[["strategy", *VERTEX_KEY]].itertuples(index=False, name=None)
    ]
    result[MODEL_SAMPLES[1]] = result.strict_common_strategies & pd.MultiIndex.from_frame(result[VERTEX_KEY]).isin(strict)
    if (result[list(MODEL_SAMPLES)].any(axis=1) & ~result.model_eligible).any():
        raise ValueError("A amostra comum modelada contém casos sem previsão elegível.")
    return result


_KEEP_STATS = (
    "mean_x_m", "mean_y_m", "rmse_x_m", "rmse_y_m", "rmse_xy_m", "mean_distance_m", "median_distance_m",
    "sd_distance_m", "min_distance_m", "max_distance_m", "q25_distance_m", "q75_distance_m", "iqr_distance_m",
    "q95_distance_m", "mad_distance_m", "mean_shift_m", "dispersion_m", "mse_xy_m2",
)


def magnitude_metrics(frame, *, suffix=""):
    """Describe three vectors on the same rows and preserve the quadratic cross term."""
    vectors = {name: frame[cols if not suffix or name == "obs" else
                          [f"{name}{suffix}_{axis}" for axis in ("dx_m", "dy_m")]].to_numpy(dtype=float)
               for name, cols in VECTORS.items()}
    values = {}
    for name, xy in vectors.items():
        data = frame[CASE_KEY].assign(delta_x_m=xy[:, 0], delta_y_m=xy[:, 1])
        s = discrepancy_statistics(data)
        values.update({f"{name}_{key}": s[key] for key in _KEEP_STATS})
    obs, pred, res = vectors.values()
    n = len(frame)
    cross = float(2 * np.einsum("ij,ij->i", pred, res).mean()) if n else np.nan
    if n:
        np.testing.assert_allclose(obs, pred + res, atol=TOLERANCES["coordinates_m"], rtol=0)
        np.testing.assert_allclose(values["obs_mse_xy_m2"], values["pred_mse_xy_m2"] + values["res_mse_xy_m2"] + cross,
                                   atol=TOLERANCES["identity"], rtol=TOLERANCES["identity"])
    diagnostics = directional_metrics(obs, pred, res)
    angles = diagnostics["direction_difference_deg"]
    finite = angles[np.isfinite(angles)]
    return values | dict(
        n_used=n, n_vertices=frame[VERTEX_KEY].drop_duplicates().shape[0], n_buildings=frame.building_id.nunique(),
        n_configurations=frame.experiment.nunique(), n_directional=len(finite), n_residual_components=int(
            np.isfinite(diagnostics["residual_parallel_m"]).sum()),
        cross_term_m2=cross, quadratic_identity_verified=bool(n),
        rmse_gain_pct=float(relative_gain(values["obs_rmse_xy_m"], values["res_rmse_xy_m"])),
        mse_gain_pct=float(relative_gain(values["obs_mse_xy_m2"], values["res_mse_xy_m2"])),
        direction_agrees_pct=float(safe_divide(100 * np.count_nonzero(finite <= ANGLE_AGREEMENT_DEG), len(finite))),
        direction_opposite_hemisphere_pct=float(safe_divide(100 * np.count_nonzero(finite > 90), len(finite))),
        direction_opposite_pct=float(safe_divide(100 * np.count_nonzero(finite >= 180 - ANGLE_AGREEMENT_DEG), len(finite))),
    ) | {f"{key}_{stat}": value for key in ("direction_difference_deg", "residual_parallel_m", "residual_transverse_m")
         for stat, value in describe(diagnostics[key]).items()}


def _counts(group):
    geom = int(group.valid_geometric_prediction.eq(True).sum())
    used = int(group.model_eligible.eq(True).sum())
    return dict(n_inventory_rows=len(group), n_planimetric_eligible=int(group.eligible.sum()), n_valid_geometry=geom,
                n_mosaic_compatible=int(group.has_compatible_root.eq(True).sum()),
                n_ambiguous=int(group.ambiguous_prediction.eq(True).sum()), n_available_prediction=used,
                n_individual_incompatible=int(group.only_incompatible_individual.eq(True).sum()),
                n_unavailable_prediction=int(group.eligible.sum()) - used)


def aggregate_metrics(inventory, individual):
    """Track model coverage separately from the original population and comparison sample."""
    fields = [col for vector in VECTORS.values() for col in vector]
    rows, models = [], []
    joined = inventory.merge(
        individual[KEY + fields + ["pred_plane_dx_m", "pred_plane_dy_m", "res_plane_dx_m", "res_plane_dy_m",
                                  "pred_model_separation_m", "model_direction_difference_deg"]],
        on=KEY, how="left", validate="one_to_one",
    )
    for scope, cols in SCOPES.items():
        for values, group in joined.groupby(["strategy", *cols], sort=False, dropna=False):
            if not isinstance(values, tuple):
                values = (values,)
            ids = dict(zip(["strategy", *cols], values, strict=True))
            for sample in ALL_SAMPLES:
                sample_flags = group[sample].eq(True)
                subset = group.loc[sample_flags]
                eligible = subset.loc[subset.model_eligible.eq(True)]
                keys = ids | dict(scope=scope, sample=sample, n_planned=len(group))
                rows.append(keys | _counts(subset) | magnitude_metrics(eligible) | {"used_vertex_keys": key_list(eligible)})
                if scope in ("global", "configuration", "building"):
                    both = eligible.loc[eligible.plane_available.eq(True)]
                    metrics = magnitude_metrics(both)
                    horizontal = magnitude_metrics(both, suffix="_plane")
                    delta = np.hypot(both.res_dx_m, both.res_dy_m) - np.hypot(both.res_plane_dx_m, both.res_plane_dy_m)
                    models.append(keys | dict(
                        n_paired=len(both), n_plane_available=int(subset.plane_available.eq(True).sum()),
                        n_bilinear_available=len(eligible), paired_vertex_keys=key_list(both),
                        obs_rmse_xy_m=metrics["obs_rmse_xy_m"],
                        bilinear_pred_rmse_xy_m=metrics["pred_rmse_xy_m"], horizontal_pred_rmse_xy_m=horizontal["pred_rmse_xy_m"],
                        bilinear_res_rmse_xy_m=metrics["res_rmse_xy_m"], horizontal_res_rmse_xy_m=horizontal["res_rmse_xy_m"],
                        bilinear_res_median_m=metrics["res_median_distance_m"], horizontal_res_median_m=horizontal["res_median_distance_m"],
                        bilinear_rmse_gain_pct=metrics["rmse_gain_pct"], horizontal_rmse_gain_pct=horizontal["rmse_gain_pct"],
                        med_bilinear_minus_horizontal_res_m=delta.median(),
                        med_model_separation_m=both.pred_model_separation_m.median(),
                        med_model_direction_difference_deg=both.model_direction_difference_deg.median(),
                        n_bilinear_smaller=int(delta.lt(-VECTOR_ZERO_M).sum()),
                        n_horizontal_smaller=int(delta.gt(VECTOR_ZERO_M).sum()),
                        n_equal_residual=int(delta.abs().le(VECTOR_ZERO_M).sum()),
                        bilinear_smaller_pct=float(safe_divide(100 * delta.lt(-VECTOR_ZERO_M).sum(), len(both))),
                    ))
    return pd.DataFrame(rows), pd.DataFrame(models)


def edge_displacement(row):
    """Use the two original endpoints, preserving the observed minus reference sign."""
    coords = lambda method: np.array([[row[f"{end}_{axis}_m_{method}"] for axis in ("x", "y")] for end in ("start", "end")],
                                     dtype=np.float64)
    i, o, t = (coords(method) for method in ("i", "o", "t"))
    e_i, e_o, e_t = (xy[1] - xy[0] for xy in (i, o, t))
    li, lo, lt = (float(np.linalg.norm(vector)) for vector in (e_i, e_o, e_t))
    available = bool(row["edge_comparable"] and np.isfinite(t).all())
    difference = (i[1] - t[1]) - (i[0] - t[0]) if available else [np.nan] * 2
    observed = lo - li if row["edge_comparable"] else np.nan
    return dict(
        prediction_endpoints_available=available, predicted_zero_length=available and lt == 0,
        length_t_m=lt if available else np.nan, delta_length_obs_m=observed,
        delta_length_pred_m=lt - li if available else np.nan, delta_length_res_m=lo - lt if available else np.nan,
        delta_delta_pred_x_m=difference[0], delta_delta_pred_y_m=difference[1],
        delta_delta_pred_m=np.hypot(*difference), endpoints_different_images=(
            row.get("start_image") != row.get("end_image") if pd.notna(row.get("start_image")) and pd.notna(row.get("end_image"))
            else None
        ),
    ) | {f"e_{method}_{axis}_m": vec[j] for method, vec in (("i", e_i), ("o", e_o), ("t", e_t))
         for j, axis in enumerate(("x", "y"))}


def contour_displacement(group):
    """Build diagnostic polygons only from all original homologous vertices."""
    order = group.sort_values("vertex_order", kind="stable")
    rows = order[["vertex_id", "vertex_order", "radiometric_image"]]
    source = dict(i=POINT_I[:2], o=POINT_O, t=POINT_T[:2])
    info, polygons, lines = {}, {}, {}
    for method, fields in source.items():
        xy = order[fields].set_axis(["x_m", "y_m"], axis=1)
        state, _, polygons[method], lines[method] = outline_geometry(rows.join(xy).to_dict("records"))
        info |= {f"{k}_{method}": v for k, v in state.items()}
    valid = order.loc[order.model_eligible.eq(True)]
    summary = magnitude_metrics(valid)
    subset = {key: value for key, value in summary.items() if key == "n_used" or key.endswith((
        "_rmse_xy_m", "_mean_x_m", "_mean_y_m", "_mean_shift_m", "_dispersion_m", "_mse_xy_m2",
        "_gain_pct",
    ))}
    for m0, m1 in (("i", "o"), ("i", "t"), ("t", "o")):
        both = polygons[m0] is not None and polygons[m1] is not None
        info[f"iou_{m0}_{m1}"] = polygon_overlap(polygons[m0], polygons[m1])["iou"] if both else np.nan
        for field in ("area_m2", "perimeter_m"):
            info[f"delta_{field}_{m1}_minus_{m0}"] = info[f"{field}_{m1}"] - info[f"{field}_{m0}"] if both else np.nan
    return info | subset | dict(full_modeled_vertices=len(valid) == len(order), partial_modeled_vertices=0 < len(valid) < len(order),
                                 all_polygons_valid=all(poly is not None for poly in polygons.values())), polygons, lines
