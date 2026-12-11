"""Planar comparison, balanced samples and homologous roof geometry."""

from itertools import combinations
import json

import numpy as np
import pandas as pd
from shapely.affinity import translate

from .analise_precisao import describe, relative_gain, safe_divide
from .geometria_digitalizacao import outline_geometry
from .reconstrucao_telhados import require_keys

VERTEX_KEY = ["building_id", "vertex_id"]
CASE_KEY = ["experiment", *VERTEX_KEY]
STRATEGIES = ("fixed_eight_ray_reference", "fixed_available_ray_reference", "same_image_configuration")
SAMPLES = ("available", "common_configurations", "strict_common_strategies")
VECTOR = ["delta_x_m", "delta_y_m"]
POINT_I = ["x_i_m", "y_i_m", "z_i_m"]
POINT_O = ["x_o_m", "y_o_m"]
EDGE_KEY = ["experiment", "building_id", "start_vertex_id", "end_vertex_id"]
GROUPS = {
    "metricas_globais": [], "metricas_configuracoes": ["experiment"],
    "metricas_edificacoes": ["building_id"],
    "metricas_configuracoes_edificacoes": ["experiment", "building_id"],
    "metricas_numero_fotos": ["n_photos"], "metricas_vertices": VERTEX_KEY,
}
TOLERANCES = dict(identity=1e-12, coordinates_m=1e-9, polygons=1e-10, paired_change_m=1e-10)


def _keys(frame, columns):
    return set(frame[columns].itertuples(index=False, name=None))


def _same_values(frame, columns, label):
    for name in columns:
        if not frame[f"{name}_input"].eq(frame[name]).all():
            raise ValueError(f"{label} incompatível com o plano em {name}.")


def comparison_inventory(active, configurations, digitizations, references, same_configuration):
    """Keep every planned key through validated joins and derive sample membership."""
    require_keys(active, VERTEX_KEY, "vértices ativos")
    require_keys(configurations, ["experiment"], "configurações")
    require_keys(configurations, ["ortho_configuration_id"], "configurações de interseção compartilhadas")
    require_keys(references, VERTEX_KEY, "referências oficiais")
    require_keys(digitizations, CASE_KEY, "digitalizações")
    require_keys(same_configuration, CASE_KEY, "soluções de mesma configuração")
    plan = configurations.merge(active, how="cross")
    planned_keys = _keys(plan, CASE_KEY)
    if (not _keys(digitizations, CASE_KEY) <= planned_keys or not _keys(same_configuration, CASE_KEY) <= planned_keys
            or not _keys(references, VERTEX_KEY) <= _keys(active, VERTEX_KEY)):
        raise ValueError("Há casos fora do inventário de vértices ativos e configurações.")

    shared_fields = [name for name in plan if name in digitizations and name not in CASE_KEY]
    measured = digitizations.merge(plan[CASE_KEY + shared_fields],
                                   on=CASE_KEY, validate="one_to_one", suffixes=("_input", ""))
    _same_values(measured, shared_fields, "Digitalização")
    shared = same_configuration.merge(plan[CASE_KEY + ["vertex_order", "ortho_configuration_id", "official_images"]],
                                      on=CASE_KEY, validate="one_to_one", suffixes=("_input", ""))
    _same_values(shared, ["vertex_order"], "Interseção")
    if (not shared.reference_configuration_id.eq(shared.ortho_configuration_id).all()
            or any(frozenset(actual.split()) != frozenset(json.loads(expected))
                   for actual, expected in zip(shared.reference_images, shared.official_images, strict=True))):
        raise ValueError("A comparação pela mesma configuração exige o identificador e o conjunto exato de fotografias.")
    fixed = references.merge(active, on=VERTEX_KEY, validate="one_to_one", suffixes=("_input", ""))
    _same_values(fixed, ["vertex_order"], "Referência oficial")

    planned = plan.merge(digitizations.drop(columns=shared_fields),
                         on=CASE_KEY, how="left", validate="one_to_one")
    present = planned.digitized.eq(True)
    finite_xy = np.isfinite(planned[POINT_O]).all(axis=1)
    if not present.eq(finite_xy).all():
        raise ValueError("Disponibilidade da digitalização incompatível com suas coordenadas XY.")
    planned["digitization_available"] = present
    blocks = []
    for strategy, source, key in (
        (STRATEGIES[0], references.loc[references.reference_type.eq("eight_rays")], VERTEX_KEY),
        (STRATEGIES[1], references, VERTEX_KEY),
        (STRATEGIES[2], same_configuration, CASE_KEY),
    ):
        frame = planned.merge(source.drop(columns="vertex_order"), on=key, how="left",
                              validate="many_to_one" if key == VERTEX_KEY else "one_to_one", indicator=True)
        frame["strategy"] = strategy
        frame["reference_solution_recorded"] = frame.pop("_merge").eq("both")
        frame["reference_available"] = np.isfinite(frame[POINT_I]).all(axis=1)
        declared_valid = frame["reference_valid"].eq(True)
        if (declared_valid & ~frame.reference_available).any():
            raise ValueError(f"Referência declarada válida sem coordenadas XYZ finitas em {strategy}.")
        frame["reference_valid"] = declared_valid
        frame["eligible"] = frame.digitization_available & declared_valid
        absent = "eight_ray_reference_unavailable" if strategy == STRATEGIES[0] else "reference_record_unavailable"
        frame["reference_reason"] = frame.reference_execution_status.fillna("reference_invalid")
        frame.loc[~frame.reference_solution_recorded, "reference_reason"] = absent
        frame.loc[declared_valid, "reference_reason"] = None
        frame["digitization_reason"] = frame.digitization_status.fillna("digitization_record_unavailable")
        frame.loc[frame.digitization_available, "digitization_reason"] = None
        frame["ineligibility_reason"] = (
            frame[["digitization_reason", "reference_reason"]].fillna("").agg(" | ".join, axis=1)
            .str.strip(" |").replace("", None)
        )
        frame["available"] = frame.eligible
        eligible = frame.loc[frame.eligible]
        common = eligible.groupby(VERTEX_KEY).experiment.nunique()
        common_keys = set(common[common.eq(len(configurations))].index)
        frame["common_configurations"] = pd.MultiIndex.from_frame(frame[VERTEX_KEY]).isin(common_keys)
        blocks.append(frame)
    strict = set.intersection(*(_keys(f.loc[f.common_configurations], VERTEX_KEY) for f in blocks))
    result = pd.concat(blocks, ignore_index=True)
    result["strict_common_strategies"] = pd.MultiIndex.from_frame(result[VERTEX_KEY]).isin(strict)
    require_keys(result, ["strategy", *CASE_KEY], "inventário da comparação")
    if any((result[sample] & ~result.eligible).any() for sample in SAMPLES):
        raise ValueError("A amostra contém um par sem comparação disponível.")
    return result


def vertex_discrepancies(inventory):
    """Represent Δ as intersection minus orthophoto, with the auxiliary MDT height separate."""
    pairs = inventory.loc[inventory.eligible].copy()
    pairs[VECTOR] = pairs[POINT_I[:2]].to_numpy() - pairs[POINT_O].to_numpy()
    pairs["distance_m"] = np.hypot(pairs.delta_x_m, pairs.delta_y_m)
    pairs["distance_px"] = safe_divide(pairs.distance_m, pairs.resolution_m)
    return pairs


def key_list(frame):
    return json.dumps(sorted(_keys(frame, VERTEX_KEY)), ensure_ascii=False)


def sample_inventory(inventory):
    records = []
    for strategy, frame in inventory.groupby("strategy", sort=False):
        for sample in SAMPLES:
            selected = frame.loc[frame[sample]]
            records.append(dict(strategy=strategy, sample=sample, planned_pairs=len(frame),
                                n_configurations_planned=frame.experiment.nunique(), n_pairs=len(selected),
                                n_vertices=len(_keys(selected, VERTEX_KEY)), n_buildings=selected.building_id.nunique(),
                                n_configurations=selected.experiment.nunique(), vertex_keys=key_list(selected)))
    return pd.DataFrame(records)


def discrepancy_statistics(frame):
    """Use pair-weighted moments and the separate equal-building mean of MSEs."""
    xy = frame[VECTOR].to_numpy(dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError("As estatísticas requerem pares válidos com componentes finitas.")
    n = len(xy)
    d = pd.Series(np.hypot(xy[:, 0], xy[:, 1]))
    group = dict(n_pairs=n, n_vertices=len(_keys(frame, VERTEX_KEY)),
                 n_buildings=frame.building_id.nunique(), n_configurations=frame.experiment.nunique())
    for field, values in (("x", xy[:, 0]), ("y", xy[:, 1]), ("distance", d)):
        desc = describe(values)
        group |= {f"{key}_{field}_m": desc[key] for key in ("mean", "median", "sd", "min", "max", "q25", "q75", "iqr", "q95")}
        group[f"mad_{field}_m"] = np.median(np.abs(np.asarray(values) - desc["median"])) if n else np.nan
    missing = np.array([np.nan, np.nan])
    mean = xy.mean(axis=0) if n else missing
    centered = xy - mean
    squares = xy ** 2
    components = squares.mean(axis=0) if n else missing
    variances = (centered ** 2).mean(axis=0) if n else missing
    building_mse = (pd.DataFrame(squares).groupby(frame.building_id.to_numpy()).mean().to_numpy()
                    if n else np.empty((0, 2)))
    balanced = building_mse.mean(axis=0) if n else missing
    d_mean_squared = float(np.sum(mean ** 2))
    spread_squared = float(np.sum(variances))
    mse_xy = float(d.pow(2).mean())
    if n:
        np.testing.assert_allclose([components.sum(), d_mean_squared + spread_squared], mse_xy,
                                   atol=TOLERANCES["identity"], rtol=TOLERANCES["identity"])
    f_shift, f_spread = safe_divide([d_mean_squared, spread_squared], mse_xy)
    if mse_xy > 0:
        np.testing.assert_allclose(f_shift + f_spread, 1, atol=TOLERANCES["identity"], rtol=0)
    return group | dict(
        sum_x2_m2=float(squares[:, 0].sum()), sum_y2_m2=float(squares[:, 1].sum()), sum_xy2_m2=float(d.pow(2).sum()),
        mse_xy_m2=mse_xy, rmse_x_m=np.sqrt(components[0]), rmse_y_m=np.sqrt(components[1]), rmse_xy_m=np.sqrt(mse_xy),
        sd_population_x_m=np.sqrt(variances[0]), sd_population_y_m=np.sqrt(variances[1]),
        mean_shift_m=np.sqrt(d_mean_squared), dispersion_m=np.sqrt(spread_squared),
        mse_shift_fraction=f_shift, mse_dispersion_fraction=f_spread,
        equal_building_rmse_x_m=np.sqrt(balanced[0]), equal_building_rmse_y_m=np.sqrt(balanced[1]),
        equal_building_rmse_xy_m=np.sqrt(balanced.sum()),
        sum_building_mse_xy_m2=float(building_mse.sum()),
        component_identity_verified=bool(n), decomposition_verified=bool(n),
    )


def grouped_discrepancies(inventory, pairs):
    """Retain empty planned groups while summarizing each actual sample."""
    result = {}
    joined = inventory.merge(pairs[["strategy", *CASE_KEY, *VECTOR]], on=["strategy", *CASE_KEY],
                             how="left", validate="one_to_one")
    for name, fields in GROUPS.items():
        rows = []
        for index, group in joined.groupby(["strategy", *fields], sort=False, dropna=False):
            values = index if isinstance(index, tuple) else (index,)
            ids = dict(zip(["strategy", *fields], values, strict=True))
            for sample in SAMPLES:
                rows.append(ids | dict(sample=sample, planned_pairs=len(group),
                                       configuration_members=json.dumps(sorted(group.experiment.unique()))) |
                            discrepancy_statistics(group.loc[group[sample]]))
        result[name] = pd.DataFrame(rows)
    return result


def pair_definitions(configurations, official):
    """Enumerate experiment pairs with exact set membership and official sequence links."""
    sorted_configs = configurations.sort_values(["n_photos", "experiment"]).to_dict("records")
    low, high = min(r["n_photos"] for r in sorted_configs), max(r["n_photos"] for r in sorted_configs)
    sequence = {(r.before, r.after): r for r in official.itertuples(index=False) if r.pair_type == "nested"}
    result = []
    for before, after in combinations(sorted_configs, 2):
        first, second = before["experiment"], after["experiment"]
        a, b = (set(json.loads(r["official_images"])) for r in (before, after))
        recorded = sequence.get((before["ortho_configuration_id"], after["ortho_configuration_id"]))
        if recorded and (not a < b or b - a != {recorded.added_image}):
            raise ValueError(f"Transição oficial incompatível com as fotografias de {first}/{second}.")
        result.append(dict(
            before=first, after=second, before_configuration_id=before["ortho_configuration_id"],
            after_configuration_id=after["ortho_configuration_id"], n_before=len(a), n_after=len(b),
            same_photo_count=len(a) == len(b), nested=a < b, extreme_photo_counts=len(a) == low < high == len(b),
            official_transition=recorded is not None, sequence=recorded.sequence if recorded else None,
            official_pair_id=recorded.pair_id if recorded else None,
            added_images=" ".join(sorted(b - a)), removed_images=" ".join(sorted(a - b)),
        ))
    return result


def paired_comparisons(pairs, definitions):
    """Compare magnitudes over the exact intersection of homologous keys in each pair."""
    result = []
    for strategy in STRATEGIES:
        block = pairs.loc[pairs.strategy.eq(strategy)]
        for sample in SAMPLES:
            groups = {key: group[VERTEX_KEY + ["distance_m"]] for key, group in block.loc[block[sample]].groupby("experiment")}
            empty = block.iloc[:0][VERTEX_KEY + ["distance_m"]]
            for pair in definitions:
                before, after = (groups.get(pair[k], empty) for k in ("before", "after"))
                match = before.merge(after, on=VERTEX_KEY, suffixes=("_before", "_after"), validate="one_to_one")
                d0, d1 = match.distance_m_before, match.distance_m_after
                change = d1 - d0
                n = len(match)
                rmse0, rmse1 = np.sqrt(d0.pow(2).mean()), np.sqrt(d1.pow(2).mean())
                tol = TOLERANCES["paired_change_m"]
                reduced, increased = int(change.lt(-tol).sum()), int(change.gt(tol).sum())
                equal = n - reduced - increased
                result.append(pair | dict(
                    strategy=strategy, sample=sample, eligible_before=len(before), eligible_after=len(after),
                    n_vertices=n, n_buildings=match.building_id.nunique(), vertex_keys=key_list(match),
                    sum_d2_before_m2=d0.pow(2).sum(), sum_d2_after_m2=d1.pow(2).sum(),
                    rmse_before_m=rmse0, rmse_after_m=rmse1, rmse_change_m=rmse1-rmse0,
                    rmse_abs_change_m=abs(rmse1-rmse0), rmse_reduction_pct=float(relative_gain(rmse0, rmse1)),
                    median_change_m=change.median(), n_reduced=reduced, n_increased=increased, n_unchanged=equal,
                    reduced_pct=float(safe_divide(100 * reduced, n)), increased_pct=float(safe_divide(100 * increased, n)),
                    unchanged_pct=float(safe_divide(100 * equal, n)),
                ))
    return pd.DataFrame(result)


def polygon_overlap(first, second):
    """Measure area overlap for already validated polygons."""
    if not (first.is_valid and second.is_valid and first.area > 0 and second.area > 0):
        raise ValueError("A IoU exige dois polígonos completos e válidos.")
    intersection = first.intersection(second).area
    union = first.union(second).area
    symmetric = first.symmetric_difference(second).area
    ratio = intersection / union
    limit = TOLERANCES["polygons"]
    if ratio < -limit or ratio > 1 + limit:
        raise ValueError("IoU fora do intervalo [0, 1].")
    np.testing.assert_allclose([union, symmetric], [first.area + second.area - intersection, union - intersection],
                               atol=limit, rtol=limit)
    return dict(intersection_area_m2=intersection, union_area_m2=union,
                symmetric_difference_area_m2=symmetric, iou=float(np.clip(ratio, 0, 1)))


def compare_outline(group):
    """Use the original homologous order for both geometries and a temporary diagnostic shift."""
    order = group.sort_values("vertex_order", kind="stable")
    rows = order[["vertex_id", "vertex_order", "radiometric_image"]]
    ref_xy = order[POINT_I[:2]].where(order.reference_valid, axis=0)
    ortho_xy = order[POINT_O].where(order.digitization_available, axis=0)
    ref, edges_i, polygon_i, track_i = outline_geometry(rows.join(ref_xy.set_axis(["x_m", "y_m"], axis=1)).to_dict("records"))
    ortho, edges_o, polygon_o, track_o = outline_geometry(rows.join(ortho_xy.set_axis(["x_m", "y_m"], axis=1)).to_dict("records"))
    available = order.loc[order.eligible].copy()
    available[VECTOR] = available[POINT_I[:2]].to_numpy() - available[POINT_O].to_numpy()
    metrics = discrepancy_statistics(available)
    data = {f"{key}_{method}": value for method, outline in (("i", ref), ("o", ortho)) for key, value in outline.items()}
    data |= dict(n_vertices_compared=len(available), rmse_xy_m=metrics["rmse_xy_m"], shape_rmse_m=metrics["dispersion_m"],
                 mean_delta_x_m=metrics["mean_x_m"], mean_delta_y_m=metrics["mean_y_m"], mean_shift_m=metrics["mean_shift_m"],
                 mse_shift_fraction=metrics["mse_shift_fraction"], mse_dispersion_fraction=metrics["mse_dispersion_fraction"],
                 polygon_comparable=polygon_i is not None and polygon_o is not None)
    for key in ("intersection_area_m2", "union_area_m2", "symmetric_difference_area_m2", "iou", "iou_translated"):
        data[key] = np.nan
    for key, unit in (("area", "m2"), ("perimeter", "m")):
        diff = data[f"{key}_{unit}_o"] - data[f"{key}_{unit}_i"] if data["polygon_comparable"] else np.nan
        relative = float(safe_divide(100 * diff, data[f"{key}_{unit}_i"]))
        data |= {f"delta_{key}_{unit}": diff, f"delta_{key}_pct": relative,
                 f"abs_delta_{key}_{unit}": abs(diff), f"abs_delta_{key}_pct": abs(relative)}
    if data["polygon_comparable"]:
        if len(available) != len(rows):
            raise ValueError("A comparação poligonal exige todos os vértices homólogos.")
        shifted = translate(polygon_o, data["mean_delta_x_m"], data["mean_delta_y_m"])
        limit = TOLERANCES["polygons"]
        np.testing.assert_allclose([shifted.area, shifted.length], [polygon_o.area, polygon_o.length],
                                   rtol=limit, atol=limit)
        data |= polygon_overlap(polygon_i, polygon_o)
        data["iou_translated"] = polygon_overlap(polygon_i, shifted)["iou"]
    return data, edges_i, edges_o, (polygon_i, polygon_o, track_i, track_o)


def edge_metrics(first, second):
    """Wrap directional azimuth differences and retain degenerate edge diagnostics."""
    id_fields = ("edge_order", "start_vertex_id", "end_vertex_id", "start_vertex_order", "end_vertex_order", "closure")
    if any(first[k] != second[k] for k in id_fields):
        raise ValueError("Arestas não homólogas.")
    a, b = first["length_m"], second["length_m"]
    available = first["available"] and second["available"]
    comparable = bool(available and a > 0 and b > 0)
    delta = b - a if comparable else np.nan
    pct = float(safe_divide(100 * delta, a))
    angle = (second["azimuth_deg"] - first["azimuth_deg"] + 180) % 360 - 180 if comparable else np.nan
    coordinates = ("start_x_m", "start_y_m", "end_x_m", "end_y_m")
    return {k: first[k] for k in id_fields} | {
        f"{k}_{method}": row[k] for method, row in (("i", first), ("o", second)) for k in coordinates
    } | dict(available_i=first["available"], available_o=second["available"], edge_vertices_available=available,
             zero_length_i=a == 0, zero_length_o=b == 0, edge_comparable=comparable,
             length_i_m=a, length_o_m=b, azimuth_i_deg=first["azimuth_deg"], azimuth_o_deg=second["azimuth_deg"],
             delta_length_m=delta, delta_length_pct=pct, abs_delta_length_m=abs(delta),
             delta_azimuth_deg=angle, abs_delta_azimuth_deg=abs(angle))


def compare_geometry(inventory, native_contours, native_edges):
    """Cross-check the consolidated contour/edge contracts and preserve seam evidence."""
    contour_key = ["experiment", "building_id"]
    require_keys(native_contours, contour_key, "contornos 11C")
    require_keys(native_edges, EDGE_KEY, "arestas 11C")
    native = native_contours.set_index(contour_key).to_dict("index")
    seam_edges = native_edges.set_index(EDGE_KEY).to_dict("index")
    contours, edges, geometries = [], [], {}
    for (strategy, experiment, building), group in inventory.groupby(["strategy", *contour_key], sort=False):
        geometry, ref_edges, ortho_edges, features = compare_outline(group)
        key = dict(strategy=strategy, experiment=experiment, building_id=building)
        descriptor = native[(experiment, building)]
        if (descriptor["valid"] != geometry["valid_o"] or descriptor["complete"] != geometry["complete_o"]
                or descriptor["expected_vertices"] != geometry["expected_vertices_o"]):
            raise ValueError(f"Estado geométrico incompatível com os contornos 11C em {experiment}/{building}.")
        if descriptor["valid"]:
            np.testing.assert_allclose([geometry["area_m2_o"], geometry["perimeter_m_o"]],
                                       [descriptor["area_m2"], descriptor["perimeter_m"]],
                                       atol=TOLERANCES["polygons"], rtol=TOLERANCES["polygons"])
        count = 0
        for ref, ortho in zip(ref_edges, ortho_edges, strict=True):
            edge = edge_metrics(ref, ortho)
            source = seam_edges[(experiment, building, edge["start_vertex_id"], edge["end_vertex_id"])]
            if any(source[k] != ortho[k] for k in ("edge_order", "closure", "available")):
                raise ValueError(f"Aresta digitalizada incompatível com a 11C em {experiment}/{building}.")
            if ortho["available"]:
                np.testing.assert_allclose(
                    [source[k] for k in ("start_x_m", "start_y_m", "end_x_m", "end_y_m", "length_m")],
                    [ortho[k] for k in ("start_x_m", "start_y_m", "end_x_m", "end_y_m", "length_m")],
                    atol=TOLERANCES["coordinates_m"], rtol=0,
                )
            edges.append(key | edge | {k: source[k] for k in (
                "start_image", "end_image", "seam_relation", "crossings", "radiometric_transitions", "invalid_length_m",
                "no_terrain_support_length_m", "source_images",
            )})
            count += edge["edge_comparable"]
        contours.append(key | geometry | dict(n_edges_compared=count, edge_comparison_available=bool(count),
                                             vertex_comparison_available=bool(geometry["n_vertices_compared"])) |
                        {k: descriptor[k] for k in ("configuration_id", "n_photos", "orthophoto_id", "mdt_id",
                                                   "edges_crossing_seams", "radiometric_transitions", "interior_has_seam",
                                                   "interior_seam_length_m", "mdt_elevated_surface_alert",
                                                   "building_limitation", "mdt_limitation")})
        geometries[strategy, experiment, building] = features
    return pd.DataFrame(contours), pd.DataFrame(edges), geometries


def summarize_contours(contours):
    """Describe eligible areas, perimeters and overlap, with distinct denominators."""
    rows = []
    measures = ["delta_area_m2", "delta_area_pct", "delta_perimeter_m", "delta_perimeter_pct",
                "iou", "iou_translated", "shape_rmse_m"]
    for fields in (["strategy"], ["strategy", "experiment"], ["strategy", "building_id"]):
        for values, frame in contours.groupby(fields, sort=False):
            keys = dict(zip(fields, values, strict=True))
            present = frame.loc[frame.polygon_comparable]
            for item in measures:
                stats = describe(present[item])
                rows.append(keys | dict(planned_contours=len(frame), comparable_contours=len(present), metric=item) | stats)
    return pd.DataFrame(rows)
