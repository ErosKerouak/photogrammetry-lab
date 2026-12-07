"""External check-point diagnostics for fixed-orientation intersections."""

import json

import numpy as np
import pandas as pd

from .intersecao_fotogrametrica import (
    APPLY_DISTORTION,
    DEFAULT_SIGMA_PX,
    PROJECTION_MODE,
    build_rays,
    compute_residuals,
    intersect_point,
    predict_observations,
    reprojection_metrics,
)
from .reconstrucao_telhados import AXES, PIXELS

PAIR_KEYS = ["point_id", "image"]
RESIDUAL_COMPONENTS = ("col", "row")
RESIDUAL_METRICS = ["rmse_col_px", "rmse_row_px", "rmse_2d_px"]
STAGE04_RESIDUAL_COLUMNS = ["delta_col_px", "delta_row_px", "error_2d_px"]
ADJUSTED_RESIDUAL_COLUMNS = [
    "adjusted_delta_col_px", "adjusted_delta_row_px", "adjusted_magnitude_2d_px"
]


def reconstruct_point(exterior, group, options):
    """Intersect a check point and record expected numerical failures."""
    images = group["image"].tolist()
    if len(images) < 2:
        return dict(
            status="insufficient_observations",
            converged=False,
            message=f"Há {len(images)} fotografia(s) medida(s). São necessárias pelo menos duas.",
        )
    try:
        return intersect_point(
            exterior, images, group[PIXELS].to_numpy(dtype=float), **options
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(status="intersection_error", converged=False, message=str(error))


def point_geometry(result, stage):
    """Get the available geometry diagnostics for one solution stage."""
    return (result.get("ray_diagnostics") or {}).get(stage)


def all_rays_valid(result, stage):
    """Require a valid physical intersection for each ray."""
    geometry = point_geometry(result, stage)
    return geometry is not None and bool(geometry["valid_geometry"].all())


def point_coordinates(result, field):
    """Return the solution coordinates or a missing XYZ triplet."""
    xyz = result.get(field)
    return np.full(3, np.nan) if xyz is None else xyz


def ray_angles_deg(exterior, group):
    """Compute the acute ray angles for the same observations."""
    if len(group) < 2:
        return np.full(3, np.nan)
    try:
        _, directions = build_rays(
            exterior, group["image"].tolist(), group[PIXELS].to_numpy()
        )
    except (ValueError, FloatingPointError):
        return np.full(3, np.nan)
    cosines = np.abs((directions @ directions.T)[np.triu_indices(len(directions), 1)])
    angles = np.degrees(np.arccos(np.clip(cosines, 0, 1)))
    return np.array([angles.min(), np.median(angles), angles.max()])


def solution_record(point_id, group, result, *, eop):
    """Collect the geometry and coordinates of the check-point solutions."""
    initial = point_coordinates(result, "point_initial")
    adjusted = point_coordinates(result, "point_adjusted")
    history = result.get("iteration_history")
    first = history.iloc[0] if history is not None else {}
    last = history.iloc[-1] if history is not None else {}
    start_objective = first.get("objective", np.nan)
    end_objective = last.get("objective", np.nan)
    linear = result.get("linear_diagnostics") or {}
    angles = ray_angles_deg(eop, group)
    record = dict(
        point_id=point_id,
        photo_count=len(group),
        images=" ".join(group["image"]),
        status=result["status"],
        reason=result["message"],
        converged=result["converged"],
        initial_valid=all_rays_valid(result, "initial"),
        adjusted_valid=result["converged"] and all_rays_valid(result, "adjusted"),
        linear_rank=linear.get("rank"),
        linear_condition=linear.get("condition_number"),
        final_jacobian_rank=last.get("jacobian_rank"),
        final_jacobian_condition=last.get("jacobian_condition"),
        accepted_updates=last.get("iteration"),
        initial_objective=start_objective,
        final_objective=end_objective,
        relative_objective_reduction=(
            1 - end_objective / start_objective if start_objective > 0 else np.nan
        ),
        shift_3d_m=np.linalg.norm(adjusted - initial),
        min_ray_angle_deg=angles[0],
        median_ray_angle_deg=angles[1],
        max_ray_angle_deg=angles[2],
    )
    for stage, xyz in (("initial", initial), ("adjusted", adjusted)):
        geometry = point_geometry(result, stage)
        record.update({f"{stage}_{axis}_m": value for axis, value in zip(AXES, xyz)})
        record[f"{stage}_front_count"] = (
            None if geometry is None else int(geometry["in_front"].sum())
        )
        record[f"{stage}_valid_ray_count"] = (
            None if geometry is None else int(geometry["valid_geometry"].sum())
        )
        record[f"{stage}_ray_distance_rms_m"] = (
            None if geometry is None else np.sqrt(np.mean(geometry["distances_m"] ** 2))
        )
        record[f"{stage}_in_frame_count"] = (result.get(f"metrics_{stage}") or {}).get(
            "in_frame_count"
        )
    return record


def observation_diagnostics(point_id, group, result, *, eop, solutions):
    """Compute observation diagnostics for each solution and photograph."""
    table = group.assign(status=result["status"])
    normalized = result.get("normalized_residuals")
    normalizable = result.get("normalizable")
    for index, component in enumerate(RESIDUAL_COMPONENTS):
        table[f"normalized_{component}"] = (
            np.nan if normalized is None else normalized[index::2]
        )
        table[f"normalizable_{component}"] = (
            pd.NA if normalizable is None else normalizable[index::2]
        )

    for stage in ("initial", "adjusted"):
        predicted, residuals, in_frame = (None,) * 3
        if stage == "initial" and result.get("metrics_initial") is not None:
            vector, _, in_frame = predict_observations(
                result["point_initial"], eop, group["image"]
            )
            predicted = vector.reshape(-1, 2)
            residuals = compute_residuals(group[PIXELS].to_numpy().ravel(), vector)
        if stage == "adjusted" and result["converged"]:
            predicted, residuals, in_frame = (
                result["predicted_pixels"],
                result["residuals_px"],
                result["in_frame"],
            )
        for index, component in enumerate(RESIDUAL_COMPONENTS):
            table[f"{stage}_{component}_reproj_px"] = (
                np.nan if predicted is None else predicted[:, index]
            )
            table[f"{stage}_delta_{component}_px"] = (
                np.nan if residuals is None else residuals[index::2]
            )
        table[f"{stage}_magnitude_2d_px"] = np.hypot(
            table[f"{stage}_delta_col_px"], table[f"{stage}_delta_row_px"]
        )
        geometry = point_geometry(result, stage)
        for field in (
            "camera_z_m",
            "in_front",
            "positive_t",
            "valid_geometry",
            "distances_m",
        ):
            table[f"{stage}_{field}"] = pd.NA if geometry is None else geometry[field]
        table[f"{stage}_in_frame"] = pd.NA if in_frame is None else in_frame
        table[f"{stage}_used"] = (
            bool(solutions.loc[point_id, f"{stage}_valid"]) and residuals is not None
        )
    return table


def reprojection_record(table, stage, scope, point_id=None):
    """Summarize the residual components for one solution and scope."""
    columns = [f"{stage}_delta_{component}_px" for component in RESIDUAL_COMPONENTS]
    metrics = (
        reprojection_metrics(table[columns].to_numpy().ravel(), DEFAULT_SIGMA_PX)
        if len(table)
        else {}
    )
    return dict(
        solution=stage,
        scope=scope,
        point_id=point_id,
        observation_count=len(table),
        **{name: metrics.get(name, np.nan) for name in RESIDUAL_METRICS},
    )


def compare_to_reference(estimated, reference):
    """Compare the estimated coordinates against external check points."""
    refs = reference.rename(
        columns={"id": "point_id", **{axis.upper(): f"ref_{axis}_m" for axis in AXES}}
    )
    ref_columns = [f"ref_{axis}_m" for axis in AXES]
    table = estimated.join(
        refs.set_index("point_id")[ref_columns], how="left", validate="one_to_one"
    )
    ref_xyz = table[ref_columns].to_numpy(dtype=float)
    reference_valid = np.isfinite(ref_xyz).all(axis=1)
    table["reference_available"] = reference_valid
    for stage in ("initial", "adjusted"):
        estimate = table[[f"{stage}_{axis}_m" for axis in AXES]].to_numpy(dtype=float)
        valid = (
            table[f"{stage}_valid"]
            & reference_valid
            & np.isfinite(estimate).all(axis=1)
        )
        table[f"{stage}_external_valid"] = valid
        delta = np.where(valid.to_numpy()[:, None], estimate - ref_xyz, np.nan)
        for axis, values in zip(AXES, delta.T):
            table[f"{stage}_delta_{axis}_m"] = values
        table[f"{stage}_horizontal_m"] = np.linalg.norm(delta[:, :2], axis=1)
        table[f"{stage}_spatial_m"] = np.linalg.norm(delta, axis=1)
    table["in_spatial_rmse"] = (
        table["initial_external_valid"] & table["adjusted_external_valid"]
    )
    return table


def summarize_accuracy(table):
    """Summarize the external discrepancies for the paired valid sample."""
    paired = table.loc[table["in_spatial_rmse"]]
    n_valid = len(paired)
    status = (
        "complete"
        if n_valid == len(table) and n_valid
        else "partial" if n_valid else "unavailable"
    )
    records = []
    for stage in ("initial", "adjusted"):
        record = dict(
            solution=stage,
            point_count=n_valid,
            total_point_count=len(table),
            status=status,
        )
        for axis in AXES:
            component = paired[f"{stage}_delta_{axis}_m"]
            magnitude = component.abs()
            record.update(
                {
                    f"rmse_{axis}_m": np.sqrt(component.pow(2).mean()),
                    f"mean_delta_{axis}_m": component.mean(),
                    f"mean_abs_delta_{axis}_m": magnitude.mean(),
                    f"max_abs_delta_{axis}_m": magnitude.max(),
                    f"max_abs_delta_{axis}_id": (
                        int(magnitude.idxmax()) if n_valid else None
                    ),
                }
            )
        for label, axes in (("horizontal", AXES[:2]), ("spatial", AXES)):
            magnitude = paired[f"{stage}_{label}_m"]
            record[f"rmse_{label}_m"] = np.linalg.norm(
                [record[f"rmse_{axis}_m"] for axis in axes]
            )
            record[f"max_{label}_discrepancy_m"] = magnitude.max()
            record[f"max_{label}_discrepancy_id"] = (
                int(magnitude.idxmax()) if n_valid else None
            )
        records.append(record)
    return pd.DataFrame(records).set_index("solution")


def mahalanobis_squared(delta, covariance, *, sigma_floor_m):
    """Compute a squared Mahalanobis distance with a covariance floor."""
    if (
        covariance is None
        or not np.isfinite(delta).all()
        or not np.isfinite(covariance).all()
    ):
        return np.nan
    scale = np.abs(covariance).max()
    tolerance = 100 * np.finfo(float).eps * scale
    if not np.allclose(covariance, covariance.T, rtol=0, atol=tolerance):
        return np.nan
    try:
        if np.linalg.eigvalsh(covariance)[0] <= max(sigma_floor_m**2, tolerance):
            return np.nan
        transformed = np.linalg.solve(np.linalg.cholesky(covariance), delta)
    except np.linalg.LinAlgError:
        return np.nan
    return float(transformed @ transformed)


def compare_stage04(
    residuals,
    reference_snapshot,
    eop,
    *,
    config_path,
    residuals_path,
    observation_source,
):
    """Check whether the stage 04 reprojections describe the same observations."""
    old_metrics = STAGE04_RESIDUAL_COLUMNS
    adjusted_metrics = ADJUSTED_RESIDUAL_COLUMNS
    prior_comparison_columns = [
        *PAIR_KEYS,
        *PIXELS,
        *(f"stage04_{name}" for name in old_metrics),
        *adjusted_metrics,
        "presence",
        "observations_equivalent",
        "sign_equivalent",
        "magnitude_equivalent",
        "projection_equivalent",
        "comparable",
    ]
    empty = pd.DataFrame(columns=prior_comparison_columns)
    expected = dict(
        primary_mode=PROJECTION_MODE,
        lens_correction=APPLY_DISTORTION,
        eop_fixed=True,
        image_pixel_origin="zero_based",
        observation_source=observation_source,
    )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        previous = pd.read_csv(residuals_path, float_precision="round_trip")
    except (OSError, ValueError) as error:
        return empty, {
            "status": "unavailable",
            "reason": str(error),
            "matched_pair_count": 0,
        }
    if not isinstance(config, dict) or any(
        config.get(k) != v for k, v in expected.items()
    ):
        return empty, {"status": "incompatible_config", "matched_pair_count": 0}
    previous_columns = [*PAIR_KEYS, *PIXELS, "col_pred", "row_pred", *old_metrics]
    if not {*previous_columns, "mode"}.issubset(previous):
        return empty, {"status": "incompatible_columns", "matched_pair_count": 0}
    previous = previous.loc[previous["mode"] == PROJECTION_MODE, previous_columns]
    if previous.duplicated(PAIR_KEYS).any():
        return empty, {"status": "duplicate_pairs", "matched_pair_count": 0}
    numeric_columns = [*PIXELS, "point_id", "col_pred", "row_pred", *old_metrics]
    try:
        previous = previous.astype({name: float for name in numeric_columns})
    except (TypeError, ValueError):
        return empty, {"status": "invalid_numeric_data", "matched_pair_count": 0}
    if not np.isfinite(previous[numeric_columns].to_numpy()).all():
        return empty, {"status": "invalid_numeric_data", "matched_pair_count": 0}

    joined = residuals[[*PAIR_KEYS, *PIXELS, *adjusted_metrics, "adjusted_used"]].merge(
        previous.rename(
            columns={name: f"stage04_{name}" for name in [*PIXELS, *old_metrics]}
        ),
        on=PAIR_KEYS,
        how="outer",
        indicator="presence",
        validate="one_to_one",
    )
    shared = joined["presence"].eq("both")
    joined["observations_equivalent"] = (
        shared
        & joined["col_obs"].eq(joined["stage04_col_obs"])
        & joined["row_obs"].eq(joined["stage04_row_obs"])
    )
    projected = joined[["col_pred", "row_pred"]].to_numpy()
    expected_residual = (
        joined[[f"stage04_{name}" for name in PIXELS]].to_numpy() - projected
    )
    stored_residual = joined[[f"stage04_{name}" for name in old_metrics[:2]]].to_numpy()
    joined["sign_equivalent"] = np.isclose(
        expected_residual, stored_residual, rtol=0, atol=1e-10
    ).all(axis=1)
    joined["magnitude_equivalent"] = np.isclose(
        np.linalg.norm(expected_residual, axis=1),
        joined["stage04_error_2d_px"],
        rtol=0,
        atol=1e-10,
    )
    joined["projection_equivalent"] = False
    refs = reference_snapshot.set_index("id")[["X", "Y", "Z"]]
    for point_id, group in joined.loc[shared].groupby("point_id"):
        try:
            expected_pixels, _, _ = predict_observations(
                refs.loc[point_id].to_numpy(), eop, group["image"]
            )
        except (KeyError, ValueError):
            continue
        joined.loc[group.index, "projection_equivalent"] = np.isclose(
            expected_pixels.reshape(-1, 2),
            group[["col_pred", "row_pred"]],
            rtol=0,
            atol=1e-8,
        ).all(axis=1)
    checks = [
        "observations_equivalent",
        "sign_equivalent",
        "magnitude_equivalent",
        "projection_equivalent",
    ]
    compatible = joined[checks].all(axis=1)
    joined["comparable"] = compatible & joined["adjusted_used"].eq(True)
    status = dict(
        status="matched" if compatible.all() else "partial_or_outdated",
        stage04_pair_count=len(previous),
        current_pair_count=len(residuals),
        shared_pair_count=int(shared.sum()),
        matched_pair_count=int(joined["comparable"].sum()),
        changed_observations=int((shared & ~joined["observations_equivalent"]).sum()),
        sign_mismatches=int((shared & ~joined["sign_equivalent"]).sum()),
        magnitude_mismatches=int((shared & ~joined["magnitude_equivalent"]).sum()),
        projection_mismatches=int((shared & ~joined["projection_equivalent"]).sum()),
    )
    return joined[prior_comparison_columns], status
