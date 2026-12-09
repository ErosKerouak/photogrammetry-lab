"""Estatísticas e associações da 07E sobre produtos publicados, sem executar ajustes."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .paths import module_path
from .proveniencia_armazenamento import source_matches
from .reconstrucao_telhados import (
    COVARIANCES, FIT_KEY, KEY, SIGMAS, STAGE, VERTEX_KEY, XYZ, file_hash,
    identity, labels, load_experiment_plan, require_keys, verify_input_hashes,
)

COMPONENTS = ("x", "y", "z", "horizontal", "3d")
DELTAS = [f"delta_{axis}_m" for axis in COMPONENTS]
QUANTILES = (.05, .25, .5, .75, .95)
D_LABELS = dict(
    solutions="vertex_solutions", residuals="observation_residuals", covariance="coordinate_covariance",
    stochastic="stochastic_tests", execution="execution_inventory", failures="failed_intersections",
    history="adjustment_iterations", roof_vertices="roof_vertices", contours="roof_contours",
    completeness="roof_completeness", references="reference_solutions", selected="selected_configuration_results",
    review="observation_review_priority", processing="processing_summary",
)
RESULTS = {"roof_vertices", "contours", "completeness", "references", "selected", "review", "processing"}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_analysis_inputs(root):
    """Valida a entrada pelo manifesto 07D e pelo contrato 07C reutilizado."""
    root = Path(root).resolve()
    plan = load_experiment_plan(root)
    processed = root / "data" / "processed" / STAGE
    results = root / "data" / "results" / STAGE
    manifest_path = processed / "07d_reconstruction_config.json"
    state_path = processed / "07d_execution_state.json"
    manifest, state = _json(manifest_path), _json(state_path)
    params = manifest["parameters"]
    if (not all(item.get("execution_status") == "finished" and item.get("products_current") is True
                for item in (manifest, state))
            or state.get("execution_id") != manifest.get("execution_id")
            or manifest["execution_id"] != identity(params)
            or manifest["plan_version"] != plan["manifest"]["plan_version"]
            or params["planning_hashes"] != plan["planning_hashes"]
            or params["source_inputs"] != plan["manifest"]["inputs"]
            or state["expected"] != state["committed"]):
        raise ValueError("Publicação 07D incompleta ou incompatível com o planejamento atual.")
    reconstruction_source = module_path("reconstrucao_telhados")
    if (not source_matches(reconstruction_source, params["reconstruction_module_sha256"],
                           file_hash(root / reconstruction_source))
            or manifest["residual_sign"] != "observed minus reprojected"
            or params["adjustment"]["sigma_px"] != plan["manifest"]["method"]["sigma_px"]):
        raise ValueError("Versão ou convenções da reconstrução divergentes.")

    external_path = processed / "07b_validation_config.json"
    external = _json(external_path)
    conventions = ("projection_mode", "distortion_enabled", "rotation_order", "eop_fixed", "iop_fixed")
    if (external["execution_status"] != "finished" or not external["products_current"]
            or external["adjustment"]["sigma_px"] != params["adjustment"]["sigma_px"]
            or external["residual_sign"] != manifest["residual_sign"]
            or not external["native_pixels_zero_based"]
            or any(external[key] != plan["manifest"]["method"][key] for key in conventions)):
        raise ValueError("A avaliação externa 07B está incompleta ou usa convenções incompatíveis.")
    if external["adjustment"].get("optimality_tolerance_px") != params["adjustment"]["optimality_tolerance_px"]:
        raise ValueError("As tolerâncias de estacionariedade da 07B e da 07D divergem.")

    hashes = {entry["path"]: entry["sha256"] for entry in params["source_inputs"].values()} | plan["planning_hashes"]

    def read(path, expected=None):
        relative = path.relative_to(root).as_posix()
        digest = file_hash(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Produto divergente do hash publicado: {relative}.")
        hashes[relative] = digest
        return pd.read_csv(path, float_precision="round_trip")

    tables = {}
    for key, name in D_LABELS.items():
        path = (results if key in RESULTS else processed) / f"07d_{name}.csv"
        relative = path.relative_to(root).as_posix()
        table = read(path, manifest["products"][relative]["sha256"])
        contract = manifest["table_contracts"][relative]
        require_keys(table, contract["primary_key"], name)
        if len(table) != contract["rows"] or list(table) != contract["columns"]:
            raise ValueError(f"Contrato da 07D violado em {name}.")
        tables[key] = table

    for key, directory, suffix in [
        ("geometry", results, "configuration_summary"), ("nested", results, "nested_sequences"),
        ("pending", results, "pending_observation_priority"),
        ("building_plan", results, "building_completeness"),
        ("overlap", processed, "configuration_overlap"),
    ]:
        path = directory / f"07c_{suffix}.csv"
        tables[key] = read(path, hashes.get(path.relative_to(root).as_posix()))
    predicted = processed / "07c_predicted_geometry_precision.csv"
    if predicted.is_file() and predicted.relative_to(root).as_posix() in plan["manifest"]["products"]:
        tables["predicted"] = read(predicted)
        require_keys(tables["predicted"], FIT_KEY, "precisão prevista")
        if labels(tables["predicted"], FIT_KEY) != labels(plan["inventory"], FIT_KEY):
            raise ValueError("A precisão prevista não cobre o inventário 07C.")
    verify_input_hashes(plan)

    for item in external["sources"].values():
        path = root / item["path"]
        if not source_matches(item["path"], item["sha256"], file_hash(path)):
            raise ValueError(f"Fonte do 07B divergente: {path.name}.")
        hashes[item["path"]] = item["sha256"]
    for key, directory, suffix in [
        ("external_accuracy", results, "accuracy_summary"), ("external_precision", results, "precision_summary"),
        ("external_stochastic", results, "stochastic_tests"), ("external_residuals", processed, "check_point_residuals"),
        ("external_solutions", processed, "check_point_solutions"),
        ("external_discrepancies", results, "check_point_discrepancies"),
    ]:
        path = directory / f"07b_{suffix}.csv"
        if path.relative_to(root).as_posix() not in external["products"]:
            raise ValueError(f"Produto 07B ausente da publicação: {path.name}.")
        tables[key] = read(path)

    for key in ("external_solutions", "external_precision", "external_stochastic", "external_discrepancies"):
        require_keys(tables[key], ["point_id"], key)
    require_keys(tables["external_residuals"], ["point_id", "image"], "resíduos 07B")
    for path in (manifest_path, state_path, external_path):
        hashes[path.relative_to(root).as_posix()] = file_hash(path)
    hashes[reconstruction_source] = params["reconstruction_module_sha256"]
    for relative, expected in manifest.get("publication_module_hashes", {}).items():
        if not source_matches(relative, expected, file_hash(root / relative)):
            raise ValueError(f"Módulo de publicação da 07D divergente: {relative}.")
        hashes[relative] = expected
    for module in ("plotting", "latex_utils", "build_variables_tex"):
        relative = module_path(module)
        if relative not in hashes:
            hashes[relative] = file_hash(root / relative)
    validate_associations(plan, tables)
    return plan, manifest, external, tables, hashes


def validate_associations(plan, tables):
    solutions = tables["solutions"]
    inventory = plan["inventory"]
    columns = [*FIT_KEY, "vertex_order", "n_images", "images_required", "planning_status",
               "in_common_sample", "in_extended_sample", "experiment_id", "shared_with_sfm"]
    def ordered(table):
        return table.set_index(FIT_KEY).sort_index()
    pd.testing.assert_frame_equal(ordered(solutions[columns]), ordered(inventory[columns]), check_dtype=False)
    assert labels(tables["execution"], FIT_KEY) == labels(inventory, FIT_KEY)
    pd.testing.assert_frame_equal(ordered(tables["roof_vertices"][columns + ["valid_solution", *XYZ]]),
                                  ordered(solutions[columns + ["valid_solution", *XYZ]]), check_dtype=False)
    valid = solutions.loc[solutions.valid_solution]
    for key in ("covariance", "stochastic"):
        if labels(tables[key], FIT_KEY) != labels(valid, FIT_KEY):
            raise ValueError(f"Chaves de {key} incompatíveis com as soluções válidas.")
    residual = tables["residuals"]
    photos = residual.sort_values("image_order").groupby(FIT_KEY).image.agg(" ".join)
    pd.testing.assert_series_equal(photos, ordered(solutions.loc[solutions.executed]).images_required,
                                   check_names=False)
    observed = residual.merge(plan["observations"][KEY + ["col_obs", "row_obs"]], on=KEY,
                              how="left", validate="many_to_one", suffixes=("", "_source"))
    for col in ("col_obs", "row_obs"):
        np.testing.assert_array_equal(observed[col], observed[f"{col}_source"])
    ref = tables["references"].set_index(VERTEX_KEY).sort_index()
    expected = plan["references"].set_index(VERTEX_KEY).sort_index()
    ref_cols = ["reference_configuration_id", "reference_type", "reference_images", "n_reference_images"]
    pd.testing.assert_frame_equal(ref[ref_cols], expected[ref_cols], check_dtype=False)
    resolved = ref.reset_index().merge(
        solutions[FIT_KEY + ["valid_solution", *XYZ]].rename(columns={"configuration_id":"reference_configuration_id"}),
        on=VERTEX_KEY + ["reference_configuration_id"], how="left", validate="one_to_one", suffixes=("", "_solution"))
    assert resolved.reference_valid.eq(resolved.valid_solution.eq(True)).all()
    for col in XYZ:
        np.testing.assert_array_equal(resolved[col], resolved[f"{col}_solution"])
    selected_cols = ["experiment_id", "configuration_id", "images", "n_images", "sequence", "predecessor",
                     "selection_status", "shared_with_sfm"]
    pd.testing.assert_frame_equal(tables["selected"][selected_cols].sort_values("experiment_id").reset_index(drop=True),
                                  plan["selected"][selected_cols].reset_index(drop=True), check_dtype=False)
    require_keys(tables["geometry"], ["configuration_id"], "geometria 07C")
    require_keys(tables["nested"], ["experiment_id"], "sequências 07C")
    pd.testing.assert_series_equal(tables["geometry"].set_index("configuration_id").n_images.sort_index(),
                                   plan["catalog"].set_index("configuration_id").n_images.sort_index())


def counts(frame):
    return dict(n_vertices=len(frame[VERTEX_KEY].drop_duplicates()), n_buildings=frame.building_id.nunique(),
                n_configurations=frame.configuration_id.nunique(), n_intersections=len(frame[FIT_KEY].drop_duplicates()))


def describe(values):
    values = pd.Series(values).dropna()
    q05, q25, med, q75, q95 = values.quantile(QUANTILES).to_numpy()
    return dict(n_values=len(values), mean=values.mean(), median=med, sd=values.std(ddof=1),
                q05=q05,q25=q25,q75=q75,q95=q95,iqr=q75-q25,min=values.min(),max=values.max(),
                rmse=np.sqrt(values.pow(2).mean()), mean_abs=values.abs().mean())


def summarize(frame, groups, metrics, *, scope, aggregation="intersection", reference="none"):
    """Resume as métricas com pesos por interseção, vértice ou edificação."""
    rows = []
    for index, group in frame.groupby(groups, dropna=False, sort=True):
        ids = index if isinstance(index, tuple) else (index,)
        values = group
        if aggregation != "intersection":
            values = group.groupby(VERTEX_KEY)[metrics].median()
            if aggregation == "building":
                values = values.groupby(level="building_id").median()
        rows.extend(dict(zip(groups, ids)) | counts(group) |
                    dict(sample=scope, aggregation=aggregation, reference=reference, metric=metric) |
                    describe(values[metric]) for metric in metrics)
    return pd.DataFrame(rows)


def make_samples(universe, catalog):
    valid = universe.loc[universe.valid_solution].copy()
    common = valid.loc[valid.in_common_sample]
    all_catalog_size = len(catalog)
    balanced = common.groupby(VERTEX_KEY).configuration_id.transform("nunique").eq(all_catalog_size)
    fixed_k = common.groupby(VERTEX_KEY + ["n_images"]).configuration_id.transform("nunique")
    expected = common.n_images.map(catalog.n_images.value_counts())
    return {"common": common, "extended": valid, "selected": valid.loc[valid.experiment_id.notna()],
            "balanced": common.loc[balanced], "balanced_by_count": common.loc[fixed_k.eq(expected)]}


def covariance_metrics(valid, covariance):
    joined = valid[FIT_KEY + ["variance_factor", *SIGMAS]].merge(
        covariance, on=FIT_KEY, how="left", validate="one_to_one")
    result = joined[FIT_KEY].copy()
    matrices = {}
    for kind in ("prior", "posterior"):
        terms = joined[[f"{kind}_{p}_m2" for p in ("xx","yy","zz","xy","xz","yz")]].to_numpy()
        matrix = terms[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
        eigen, vectors = np.linalg.eigh(matrix)
        tol = 1e-12 * np.max(np.abs(eigen), axis=1)
        if (eigen[:, 0] < -tol).any() or (kind == "prior" and (eigen[:, 0] <= 0).any()):
            raise ValueError("Covariância não semidefinida positiva.")
        semiaxes = np.sqrt(np.maximum(eigen, 0))
        for i, label in enumerate(("minor","middle","major")):
            result[f"{kind}_{label}_semiaxis_m"] = semiaxes[:, i]
            result[f"{kind}_eigenvalue_{label}_m2"] = eigen[:, i]
        result[f"{kind}_major_minor_ratio"] = safe_divide(semiaxes[:, 2], semiaxes[:, 0])
        # Keep a reproducible sign, and omit an indistinguishable major direction.
        direction = vectors[:, :, -1]
        pivot = direction[np.arange(len(direction)), np.abs(direction).argmax(axis=1)]
        direction = direction * np.sign(pivot[:, None])
        direction[eigen[:, 2]-eigen[:, 1] <= tol] = np.nan
        sigma = np.sqrt(np.diagonal(matrix, axis1=1, axis2=2))
        horizontal = np.linalg.norm(sigma[:, :2], axis=1)
        spatial = np.linalg.norm(sigma, axis=1)
        np.testing.assert_allclose(np.column_stack((sigma,horizontal,spatial)),
                                   joined[[f"{kind}_sigma_{a}_m" for a in COMPONENTS]], rtol=1e-11)
        result[f"{kind}_vertical_horizontal_ratio"] = safe_divide(sigma[:, 2], horizontal)
        for axis, values in zip("xyz", direction.T):
            result[f"{kind}_major_direction_{axis}"] = values
        for a,b in ((0,1),(0,2),(1,2)):
            result[f"{kind}_rho_{'xyz'[a]}{'xyz'[b]}"] = safe_divide(matrix[:,a,b], sigma[:,a]*sigma[:,b])
        matrices[kind] = matrix
    np.testing.assert_allclose(matrices["posterior"], matrices["prior"] * joined.variance_factor.to_numpy()[:,None,None],
                               rtol=1e-11, atol=1e-15)
    return result


def safe_divide(top, bottom):
    top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    return np.divide(top, bottom, out=np.full(np.broadcast_shapes(top.shape, bottom.shape), np.nan),
                     where=np.isfinite(top) & np.isfinite(bottom) & (bottom > 0))


def relative_gain(before, after):
    return 100 * (1 - safe_divide(after, before))


def coordinate_discrepancies(after, before):
    delta = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    return np.column_stack((delta, np.linalg.norm(delta[:, :2], axis=1), np.linalg.norm(delta, axis=1)))


def internal_discrepancies(universe, references):
    names = ["reference_configuration_id", "reference_valid", "reference_type", "n_reference_images"]
    ref = references[VERTEX_KEY + names + XYZ].rename(columns={col: f"ref_{col}" for col in XYZ})
    table = universe[FIT_KEY + ["n_images","valid_solution","in_common_sample",*XYZ]].merge(
        ref,on=VERTEX_KEY, validate="many_to_one")
    table["self_comparison"] = table.reference_valid & table.valid_solution & table.configuration_id.eq(
        table.reference_configuration_id)
    table["comparable"] = table.reference_valid & table.valid_solution & ~table.self_comparison
    value_mask = table.reference_valid & table.valid_solution
    table[DELTAS] = coordinate_discrepancies(table[XYZ], table[[f"ref_{col}" for col in XYZ]])
    table.loc[~value_mask, DELTAS] = np.nan
    np.testing.assert_array_equal(table.loc[table.self_comparison, DELTAS], 0.)
    return table.drop(columns=XYZ + [f"ref_{col}" for col in XYZ])


def rmse_summary(frame, groups, equal_vertices):
    rows = []
    for index, group in frame.groupby(groups, sort=True, dropna=False):
        ids = index if isinstance(index, tuple) else (index,)
        squares = group[DELTAS].pow(2)
        if equal_vertices:
            squares = squares.join(group[VERTEX_KEY]).groupby(VERTEX_KEY)[DELTAS].mean()
        rms = np.sqrt(squares.mean()).to_numpy()
        np.testing.assert_allclose(rms[3:]**2, [sum(rms[:2]**2),sum(rms[:3]**2)])
        summary = {f"rmse_{axis}_m": value for axis, value in zip(COMPONENTS,rms)}
        for axis, col in zip(COMPONENTS, DELTAS):
            for stat, value in describe(group[col]).items():
                if stat in ("mean","mean_abs","median","q05","q95","max","min"):
                    summary[f"distribution_{stat}_{axis}_m"] = value
        rows.append(dict(zip(groups,ids)) | counts(group) | summary |
                    {"aggregation": "equal_vertex_mse" if equal_vertices else "one_per_configuration_vertex",
                     "distribution_aggregation":"individual_discrepancies"})
    return pd.DataFrame(rows)


PAIR_METRICS = [*XYZ, *SIGMAS, "rmse_2d_px", "variance_factor", "max_acute_angle_deg",
                "jacobian_condition", "geometric_condition", "adequate_pair_count"]


def match_paired_solutions(frame, before, after, metrics=PAIR_METRICS):
    left = frame.loc[frame.configuration_id.eq(before)]
    right = frame.loc[frame.configuration_id.eq(after)]
    suffixes = ("_before", "_after")
    table = left.loc[left.valid_solution, VERTEX_KEY + metrics].merge(
        right.loc[right.valid_solution, VERTEX_KEY + metrics], on=VERTEX_KEY,
        suffixes=suffixes, validate="one_to_one")
    info = dict(planned_before=len(left), planned_after=len(right),
                valid_before=int(left.valid_solution.sum()), valid_after=int(right.valid_solution.sum()),
                paired_vertices=len(table), paired_buildings=table.building_id.nunique())
    info["lost_from_planned"] = len(pd.concat([left[VERTEX_KEY],right[VERTEX_KEY]]).drop_duplicates()) - len(table)
    return table, info


def compare_pairs(universe, pairs):
    """Computa mudanças por vértice e balanço por par, usando a mesma interseção de chaves."""
    details, summaries = [], []
    for pair in pairs:
        a, b = pair["before"], pair["after"]
        subset = universe.loc[universe.in_common_sample] if pair["sample"] == "common" else universe
        match, info = match_paired_solutions(subset, a, b)
        match[DELTAS] = coordinate_discrepancies(match[[f"{c}_after" for c in XYZ]], match[[f"{c}_before" for c in XYZ]])
        changed = {}
        for col in SIGMAS:
            changed[f"gain_{col.removesuffix('_m')}_pct"] = relative_gain(match[f"{col}_before"], match[f"{col}_after"])
        for col in ("rmse_2d_px", "variance_factor", "max_acute_angle_deg"):
            changed[f"change_{col}"] = match[f"{col}_after"] - match[f"{col}_before"]
        match = pd.concat([match, pd.DataFrame(changed, index=match.index)], axis=1).assign(**pair)
        row = pair | info | dict(n_vertices=len(match), n_buildings=match.building_id.nunique(),
                                  n_intersections=2*len(match), n_configurations=2, aggregation="paired_equal_vertex",
                                  reference="before")
        for col in [*DELTAS, *changed, *[f"{m}_{s}" for m in PAIR_METRICS if m not in XYZ for s in ("before","after")]]:
            row[f"median_{col}"] = match[col].median()
        for col in [*DELTAS, *changed]:
            row[f"q05_{col}"], row[f"q95_{col}"] = match[col].quantile([.05,.95])
        row["rmse_3d_m"] = np.sqrt(match.delta_3d_m.pow(2).mean())
        details.append(match)
        summaries.append(row)
    return pd.concat(details, ignore_index=True), pd.DataFrame(summaries)


def pair_definitions(plan, selected, nested):
    configs = plan["compositions"]
    lookup = selected.set_index("experiment_id")
    pairs = []
    def add(a, b, kind, label, **metadata):
        pairs.append(dict(before=a, after=b, pair_type=kind, pair_id=label, sample="common",
                          n_before=len(configs[a]), n_after=len(configs[b]), **metadata))
    for row in nested.dropna(subset=["predecessor"]).itertuples():
        before = lookup.loc[row.predecessor,"configuration_id"]
        after = row.configuration_id
        a, b = set(configs[before]), set(configs[after])
        if not a < b or b-a != {row.added_image}:
            raise ValueError(f"Transição incoerente: {row.experiment_id}.")
        add(before, after, "nested", f"{row.predecessor}-{row.experiment_id}",
            sequence=row.sequence, added_image=row.added_image)
    for n, rows in selected.groupby("n_images"):
        if set(rows.sequence) == {"A","B"}:
            a,b = rows.set_index("sequence").loc[["A","B"]].configuration_id
            add(a,b,"fixed_count_ab",f"A-B-{n}", sequence="A-B")
    full = next(cid for cid, images in configs.items() if tuple(images) == tuple(plan["images"]))
    for cid, images in configs.items():
        omitted = set(configs[full]) - set(images)
        if len(images) == len(configs[full])-1 and len(omitted) == 1 and set(images) < set(configs[full]):
            add(full,cid,"leave_one_out",f"without-{next(iter(omitted))}", omitted_image=next(iter(omitted)))
    return full, pairs


def edge_lengths(plan, valid, contours):
    """Mede apenas arestas originais que têm ambos os extremos válidos."""
    edges = []
    for bid, group in plan["vertices"].groupby("building_id"):
        ids = group.sort_values("ordem").vertex_id.tolist()
        forward = list(zip(ids, ids[1:]))
        if len(ids) >= 3 and group.contorno_concluido.all():
            forward.append((ids[-1],ids[0]))
        edges.extend((bid,i,a,b) for i,(a,b) in enumerate(forward,1))
    edges = pd.DataFrame(edges, columns=["building_id","edge_order","from_vertex","to_vertex"])
    cols = [*FIT_KEY,*XYZ]
    head = valid[cols].rename(columns={"vertex_id":"from_vertex"})
    tail = valid[cols].rename(columns={"vertex_id":"to_vertex"})
    measured = edges.merge(head,on=["building_id","from_vertex"],validate="one_to_many").merge(
        tail,on=["building_id","configuration_id","to_vertex"],validate="many_to_one",suffixes=("_from","_to"))
    coords_from = measured[[f"{col}_from" for col in XYZ]].to_numpy()
    coords_to = measured[[f"{col}_to" for col in XYZ]].to_numpy()
    measured["edge_length_3d_m"] = np.linalg.norm(coords_to-coords_from, axis=1)
    measured = measured[["building_id","configuration_id","edge_order","from_vertex","to_vertex","edge_length_3d_m"]]
    n = measured.groupby(["building_id","configuration_id"]).size()
    expected = contours.set_index(["building_id","configuration_id"]).segment_count
    pd.testing.assert_series_equal(n.reindex(expected.index,fill_value=0), expected,check_names=False)
    return measured


def compare_roofs(contours, edges, full, pairs):
    numeric = ["horizontal_perimeter_m","edge_length_3d_m","projected_area_m2","z_mean_m","z_range_m"]
    complete = contours.loc[contours.closed_contour & contours.valid_polygon_xy.eq(True)
                            & contours.simple_xy.eq(True) & contours.zero_length_edges_xy.eq(0)]
    strategies = [("eight_rays",full,c) for c in contours.configuration_id.unique() if c != full]
    strategies += [(p["pair_id"], p["before"], p["after"]) for p in pairs if p["pair_type"] != "leave_one_out"]
    outlines, segments = [], []
    edge_keys = ["building_id","edge_order","from_vertex","to_vertex"]
    def sub(frame, cid, cols):
        return frame.loc[frame.configuration_id.eq(cid), cols]

    for strategy, a, b in strategies:
        joined = sub(complete,a,["building_id","expected_vertices",*numeric]).merge(
            sub(complete,b,["building_id","expected_vertices",*numeric]), on="building_id",
            suffixes=("_before","_after"),validate="one_to_one")
        if not joined.expected_vertices_before.eq(joined.expected_vertices_after).all():
            raise ValueError("As bordas comparadas usam universos de vértices diferentes.")
        for col in numeric:
            diff = joined[f"{col}_after"] - joined[f"{col}_before"]
            joined[f"delta_{col}"] = diff
            joined[f"relative_{col}_pct"] = 100*safe_divide(diff,joined[f"{col}_before"].abs())
        outlines.append(joined.assign(reference=strategy,before=a,after=b))
        segment = sub(edges,a,edge_keys+["edge_length_3d_m"]).merge(
            sub(edges,b,edge_keys+["edge_length_3d_m"]),on=edge_keys,suffixes=("_before","_after"),validate="one_to_one")
        segment["delta_edge_length_3d_m"] = segment.edge_length_3d_m_after-segment.edge_length_3d_m_before
        segments.append(segment.assign(reference=strategy,before=a,after=b))
    return pd.concat(outlines,ignore_index=True),pd.concat(segments,ignore_index=True)


def comparison_row(
    label, kind, ref_count, res_count, rmse, sigma, emp, *, buildings, configs, range_k
):
    """Package matched intersection and reprojection statistics for publication."""
    return dict(
        sample=label,
        reference=kind,
        n_vertices=ref_count,
        n_buildings=buildings,
        n_configurations=configs,
        n_intersections=ref_count,
        n_residuals=res_count,
        minimum_rays=range_k[0],
        maximum_rays=range_k[1],
        aggregation="pooled_residual_rmse_and_median_formal_sigma",
        rmse_2d_px=rmse,
        median_prior_sigma_z_m=sigma,
        pooled_empirical_sigma_px=emp,
    )


def stochastic_macros(prefix, rows, measurements, *, write_metric):
    """Write the pooled stochastic statistics for one analysis sample."""
    total = int(rows.tests.sum())
    if not total:
        return
    rejected = int((rows.rejected_low + rows.rejected_high).sum())
    for key, value in dict(
        tests=total,
        rejected_percent=100 * rejected / total,
        not_rejected_percent=100 * (total - rejected) / total,
        median_variance_factor=measurements.variance_factor.median(),
        median_empirical_sigma_px=measurements.empirical_sigma_px.median(),
        reprojection_rmse_px=np.sqrt(
            measurements.ssr_px2.sum() / measurements.n_images.sum()
        ),
    ).items():
        write_metric(f"{prefix}_{key}", value)
