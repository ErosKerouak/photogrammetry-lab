"""Diagnóstico fotogramétrico da 07F sobre as soluções publicadas."""
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .paths import module_path
from .proveniencia_armazenamento import source_matches
from .analise_precisao import validate_analysis_inputs
from .dados_selecao import KEY
from .fotogrametria import ground_to_pixels
from .intersecao_fotogrametrica import compute_jacobian
from .reconstrucao_telhados import FIT_KEY, PIXELS, SIGMAS, STAGE, VERTEX_KEY, XYZ, file_hash, identity, require_keys

REVIEW_STAGE = "07_revisao_observacoes"
REVIEW_DATA = Path("data/processed") / REVIEW_STAGE
REVIEW_RESULTS = Path("data/results") / REVIEW_STAGE
P07 = Path("data/processed") / STAGE
R07 = Path("data/results") / STAGE
MANIFEST_E = P07 / "07e_analysis_config.json"
TABLES_E = {
    "diagnostics": P07 / "07e_observation_diagnostics.csv",
    "review_priority": R07 / "07e_observation_review_priority.csv",
    "pending_diagnostics": P07 / "07e_pending_observation_diagnostics.csv",
    "leave_one_out": P07 / "07e_leave_one_image_out.csv",
    "leave_summary": R07 / "07e_leave_one_image_out_summary.csv",
    "discrepancies": P07 / "07e_internal_coordinate_discrepancies.csv",
    "analysis_summary": R07 / "07e_analysis_summary.csv",
}
CHANGE_FILES = tuple(Path("data") / directory / "06_selecao_edificacoes" / name for directory, names in (
    ("processed", ("vertices_referencia.csv", "historico_revisao.json", "plano_medicoes_vertices.csv",
                   "observacoes_confirmadas.csv")),
    ("results", ("prontidao_intersecao.csv", "resumo_selecao.csv", "edificacoes_aprovadas.csv")),
) for name in names)
OBS_FILE = CHANGE_FILES[3]


class StaleReviewError(ValueError):
    """A revisão não corresponde aos produtos atuais."""


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def checked_hashes(root, hashes):
    return [str(name) for name, digest in hashes.items()
            if not (root / name).is_file() or not source_matches(name, digest, file_hash(root / name))]


def source_hash(root, relative):
    cells = read_json(root / relative)["cells"]
    return identity([(cell["cell_type"], cell["source"]) for cell in cells])


def validate_review_inputs(root):
    """Verifica a cadeia 07C–E antes de ler qualquer resultado como atual."""
    root = Path(root).resolve()
    try:
        report = read_json(root / MANIFEST_E)
        if report.get("execution_status") != "finished" or report.get("products_current") is not True:
            raise StaleReviewError("A publicação da 07E ainda não está concluída.")
        diffs = checked_hashes(root, report["input_hashes"])
        if diffs:
            raise StaleReviewError("Aguardando reprocessamento. Entradas alteradas: " + ", ".join(diffs))
        source = module_path("analise_precisao")
        code_hash = report["analysis_code_sha256"]
        if (not source_matches(source, code_hash, file_hash(root / source))
                or source_hash(root, report["notebook"]) != report["notebook_source_sha256"]
                or report["analysis_id"] != identity(dict(reconstruction=report["reconstruction_execution_id"],
                    inputs=report["input_hashes"], analysis_code=code_hash, notebook_source=report["notebook_source_sha256"]))):
            raise StaleReviewError("A identidade da análise 07E diverge dos resultados publicados.")
        plan, reconstruction, external, tables, input_hashes = validate_analysis_inputs(root)
        if (report["plan_version"] != plan["manifest"]["plan_version"]
                or report["reconstruction_execution_id"] != reconstruction["execution_id"]
                or report["input_hashes"] != input_hashes):
            raise StaleReviewError("A 07E pertence a outra versão da 07C ou da 07D.")
        stages = {path.as_posix(): report["products"][path.as_posix()]["sha256"] for path in TABLES_E.values()}
        bad = checked_hashes(root, stages)
        if bad:
            raise StaleReviewError("Produtos diagnósticos da 07E alterados: " + ", ".join(bad))
        analysis = {key: pd.read_csv(root / file, float_precision="round_trip") for key, file in TABLES_E.items()}
        for key in ("diagnostics", "pending_diagnostics"):
            require_keys(analysis[key], KEY, f"07E {key}")
        require_keys(tables["pending"], KEY, "07C pendências")
        if set(map(tuple, analysis["diagnostics"][KEY].to_numpy())) != set(map(tuple, plan["observations"][KEY].to_numpy())):
            raise StaleReviewError("As chaves de diagnóstico e as medições confirmadas divergem.")
        if set(map(tuple, analysis["pending_diagnostics"][KEY].to_numpy())) != set(map(tuple, tables["pending"][KEY].to_numpy())):
            raise StaleReviewError("As pendências da 07C e da 07E divergem.")
        source = {path.as_posix(): file_hash(root / path) for path in CHANGE_FILES}
        source.update(input_hashes | stages | {MANIFEST_E.as_posix(): file_hash(root / MANIFEST_E)})
        return dict(root=root, plan=plan, reconstruction=reconstruction, external=external, tables=tables,
                    analysis=analysis, report=report, hashes=source)
    except (FileNotFoundError, KeyError, AssertionError) as error:
        raise StaleReviewError(f"Entradas incompletas ou incompatíveis com a publicação 07E: {error}") from error


@dataclass(frozen=True)
class ReviewThresholds:
    residual_px: float = 3.
    normalized: float = 3.
    severe_px: float = 12.
    severe_mahalanobis: float = 6.
    swap_gain_pct: float = 75.
    swap_cross_px: float = 5.
    swap_max_remaining_rmse_px: float = 4.
    max_tasks_per_vertex: int = 1
    numerical_examples_per_size: int = 3

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("Use limiares de triagem finitos e positivos.")
        if self.swap_gain_pct >= 100 or self.severe_px < self.residual_px:
            raise ValueError("Ganho de troca ou limite de incompatibilidade inválido.")
        if any(not isinstance(value, int) for value in (self.max_tasks_per_vertex, self.numerical_examples_per_size)):
            raise ValueError("Os limites de tarefas e casos numéricos devem ser inteiros.")


def propagate_prediction_covariance(jacobian, prior, sigma_px, residual=None):
    """Retorna covariâncias nominais e a distância quadrática usando uma resolução linear."""
    jacobian, prior = np.asarray(jacobian, float), np.asarray(prior, float)
    if (jacobian.shape != (2, 3) or prior.shape != (3, 3)
            or not np.isfinite(jacobian).all() or not np.isfinite(prior).all()
            or not np.allclose(prior, prior.T) or not np.isfinite(sigma_px) or sigma_px <= 0):
        raise ValueError("Jacobian, covariância ou escala nominal inválida.")
    eigenvalues = np.linalg.eigvalsh(prior)
    if eigenvalues[0] < -1e-12 * max(abs(eigenvalues)):
        raise ValueError("A covariância da interseção não é semidefinida positiva.")
    prediction = jacobian @ prior @ jacobian.T
    prediction = (prediction + prediction.T) / 2
    innovation = prediction + sigma_px**2 * np.eye(2)
    mahal = float(residual @ np.linalg.solve(innovation, residual)) if residual is not None else np.nan
    return prediction, innovation, mahal


def _predict(exterior, opts, image, solution, observed):
    xyz = np.array([solution[k] for k in XYZ])
    result = {"prediction_status": "invalid_projection", "prediction_valid": False,
              "covariance_status": "unavailable"}
    try:
        pixels, visible = ground_to_pixels(exterior, image, xyz, mode="direct", lens=True)
        if not np.isfinite(pixels).all():
            return result
        col, row = pixels[0]
        result.update(predicted_col_px=col, predicted_row_px=row)
        if not visible[0]:
            return result | {"prediction_status": "behind_camera_or_outside_sensor"}
    except (ValueError, FloatingPointError):
        return result
    result.update(prediction_status="valid", prediction_valid=True)
    error = None
    if observed is not None:
        error = np.asarray(observed) - [col, row]
        result.update(error_col_px=error[0], error_row_px=error[1], prediction_error_px=np.linalg.norm(error))
    try:
        xx, yy, zz, xy, xz, yz = (solution[f"prior_{key}_m2"] for key in ("xx", "yy", "zz", "xy", "xz", "yz"))
        prior = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
        jac = compute_jacobian(xyz, exterior, (image,), step_m=opts["finite_difference_step_m"])
        prediction, innovation, mahal = propagate_prediction_covariance(jac, prior, opts["sigma_px"], error)
        for name, matrix in (("prediction", prediction), ("innovation", innovation)):
            for label, i, j in (("cc", 0, 0), ("cl", 0, 1), ("ll", 1, 1)):
                result[f"{name}_{label}_px2"] = matrix[i, j]
        result.update(mahalanobis_sq=mahal, covariance_status="nominal_prior")
    except (ValueError, np.linalg.LinAlgError, KeyError):
        pass
    return result


def compute_predictions(inputs):
    """Associa a composição exata e reprojeta nas fotos excluídas e pendentes."""
    plan, tables = inputs["plan"], inputs["tables"]
    opts = inputs["reconstruction"]["parameters"]["adjustment"]
    fits = tables["solutions"].merge(tables["covariance"], on=FIT_KEY, how="left", validate="one_to_one")
    fits = fits.merge(tables["stochastic"][FIT_KEY + ["test_status"]], on=FIT_KEY, how="left", validate="one_to_one")
    solutions = fits.set_index(FIT_KEY).to_dict("index")
    catalog = {tuple(photos): cid for cid, photos in plan["compositions"].items()}
    confirmed = plan["observations"].set_index(KEY).sort_index()
    available = {key: set(frame.image) for key, frame in plan["observations"].groupby(VERTEX_KEY)}
    reference = tables["references"].set_index(VERTEX_KEY)
    residual = tables["residuals"].set_index(FIT_KEY + ["image"])
    rows = []
    for pending, keys in ((False, confirmed.index), (True, pd.MultiIndex.from_frame(tables["pending"][KEY]))):
        for bid, vid, image in keys:
            vertex = (bid, vid)
            key = (*vertex, image)
            used = available.get(vertex, set()) - {image}
            photos = tuple(candidate for candidate in plan["images"] if candidate in used)
            cid = catalog.get(photos)
            ref = reference.loc[vertex]
            all_id = ref.reference_configuration_id
            row = dict(zip(KEY, key)) | dict(pending=pending, fit_configuration_id=cid,
                fit_images=" ".join(photos), fit_rays=len(photos), reference_configuration_id=all_id,
                reference_valid=bool(ref.reference_valid), prediction_valid=False, covariance_status="unavailable",
                prediction_status="insufficient_rays" if len(photos) < 2 else "fit_unavailable")
            if pending:
                if image in available.get(vertex, ()) or (pd.notna(all_id) and cid != all_id):
                    raise ValueError(f"Pendência/Referência inconsistente: {key}.")
                observed = None
            else:
                record = confirmed.loc[key]
                observed = record[PIXELS].to_numpy(float)
                row.update(dict(zip(PIXELS, observed)), origin=record.origem, measurement_status=record.status)
                rkey = (*vertex, all_id, image)
                if ref.reference_valid and rkey in residual.index:
                    r = residual.loc[rkey]
                    row.update(reference_delta_col_px=r.delta_col_px, reference_delta_row_px=r.delta_row_px,
                               reference_residual_px=r.magnitude_2d_px,
                               reference_max_abs_normalized=max(abs(r.normalized_col), abs(r.normalized_row)))
            solution = solutions.get((*vertex, cid))
            if solution is not None:
                if tuple(solution["images_required"].split()) != photos or image in photos:
                    raise ValueError(f"A composição recuperada inclui a fotografia investigada: {key}.")
                metrics = [*XYZ, *SIGMAS, "rmse_2d_px", "variance_factor", "linear_rank", "linear_condition",
                           "jacobian_rank", "jacobian_condition", "test_status", "execution_status", "converged",
                           "max_acute_angle_deg", "final_all_in_front", "final_all_in_frame", "final_all_rays_valid"]
                row.update({f"fit_{k}": solution[k] for k in metrics})
                valid = (solution["valid_solution"] and solution["converged"] and solution["linear_rank"] == 3
                         and solution["jacobian_rank"] == 3 and solution["final_all_in_front"]
                         and solution["final_all_in_frame"] and solution["final_all_rays_valid"]
                         and solution["linear_condition"] <= opts["normal_condition_limit"]
                         and solution["jacobian_condition"] <= opts["condition_limit"])
                if valid:
                    row.update(_predict(plan["exterior"], opts, image, solution, observed))
                    if ref.reference_valid and not pending:
                        delta = [solution[k] - ref[k] for k in XYZ]
                        row.update(dict(zip(("delta_x_m", "delta_y_m", "delta_z_m"), delta)),
                                   influence_3d_m=np.linalg.norm(delta),
                                   delta_rmse_px=solution["rmse_2d_px"] - ref.rmse_2d_px,
                                   delta_variance_factor=solution["variance_factor"] - ref.variance_factor)
                else:
                    row["prediction_status"] = "fit_invalid"
            rows.append(row)
    result = pd.DataFrame(rows)
    optional = ["predicted_col_px", "predicted_row_px", "prediction_error_px", "mahalanobis_sq", "influence_3d_m",
                "reference_residual_px", "reference_max_abs_normalized", "fit_rmse_2d_px", "prediction_cc_px2",
                "prediction_cl_px2", "prediction_ll_px2"]
    result = result.reindex(columns=[*result, *(c for c in optional if c not in result)])
    require_keys(result, KEY, "previsões 07F")
    return result.loc[~result.pending].copy(), result.loc[result.pending].copy()


SWAP_COLUMNS = [*KEY, "other_vertex_id", "original_cost_px2", "swap_cost_px2", "gain_pct",
                "original_a_px", "original_b_px", "cross_a_px", "cross_b_px",
                "fit_rmse_a_px", "fit_rmse_b_px"]
QUEUE_COLUMNS = ["task_id", *KEY, "other_vertex_id", "category", "reason", "prediction_error_px",
                 "mahalanobis_sq", "reference_residual_px", "influence_3d_m", "remaining_rmse_px",
                 "vertex_ssr_fraction", "shared_impact", "unlocks_contours", "unlocks_eight", "unlocks_intersections"]


def detect_vertex_swaps(held_out, thresholds):
    """Hipóteses de troca mútua, com ambas as previsões independentes da foto."""
    usable = held_out.loc[held_out.prediction_valid &
                          held_out.fit_rmse_2d_px.le(thresholds.swap_max_remaining_rmse_px)]
    rows = []
    for (bid, image), group in usable.groupby(["building_id", "image"]):
        group = group.sort_values("vertex_id")
        measured = group[PIXELS].to_numpy()
        predicted = group[["predicted_col_px", "predicted_row_px"]].to_numpy()
        distances = np.linalg.norm(measured[:, None] - predicted[None, :], axis=2)
        records = list(group.itertuples())
        for i, j in combinations(range(len(records)), 2):
            a, b = distances[i, i], distances[j, j]
            ab, ba = distances[i, j], distances[j, i]
            if min(a, b) < thresholds.severe_px or max(ab, ba) > thresholds.swap_cross_px or ab >= a or ba >= b:
                continue
            before, after = a**2 + b**2, ab**2 + ba**2
            gain = 100 * (1 - after / before)
            if gain >= thresholds.swap_gain_pct:
                rows.append((bid, records[i].vertex_id, image, records[j].vertex_id, before, after, gain,
                             a, b, ab, ba, records[i].fit_rmse_2d_px, records[j].fit_rmse_2d_px))
    return pd.DataFrame(rows, columns=SWAP_COLUMNS).sort_values("gain_pct", ascending=False, ignore_index=True)


def build_reference_diagnostics(inputs):
    tables = inputs["tables"]
    columns = [*FIT_KEY, "ssr_px2", "max_residual_image", "max_acute_angle_deg", "jacobian_condition",
               "observations_available"]
    reference = tables["references"].merge(
        tables["solutions"][columns].rename(columns={"configuration_id": "reference_configuration_id"}),
        on=VERTEX_KEY+["reference_configuration_id"], how="left", validate="one_to_one")
    reference = reference.merge(tables["stochastic"][FIT_KEY + ["test_status"]].rename(
        columns={"configuration_id": "reference_configuration_id"}),
        on=VERTEX_KEY+["reference_configuration_id"], how="left", validate="one_to_one")
    ssr = reference.ssr_px2.where(reference.reference_valid)
    reference["ssr_px2"] = ssr
    reference["ssr_fraction"] = ssr / ssr.sum() if ssr.sum() > 0 else np.nan
    return reference.sort_values("ssr_fraction", ascending=False)


def build_review_queue(held_out, pending, swaps, reference, priorities, thresholds):
    held_out = held_out.merge(reference[VERTEX_KEY+["ssr_fraction"]], on=VERTEX_KEY, validate="many_to_one")
    ctx = priorities[[*KEY, "redundant_flagged_count", "shared_configurations_using_observation",
                     "complete_selected_contours_using_observation"]]
    held_out = held_out.merge(ctx, on=KEY, validate="one_to_one")
    valid = held_out.prediction_valid
    predictive = held_out.prediction_error_px.ge(thresholds.residual_px)
    remaining = held_out.fit_rmse_2d_px.le(thresholds.swap_max_remaining_rmse_px)
    severe = (valid & remaining & held_out.fit_rays.ge(3)
              & held_out.prediction_error_px.ge(thresholds.severe_px)
              & (held_out.mahalanobis_sq.ge(thresholds.severe_mahalanobis**2) | held_out.mahalanobis_sq.isna()))
    flagged = (held_out.reference_residual_px.ge(thresholds.residual_px)
               | held_out.reference_max_abs_normalized.ge(thresholds.normalized))
    held_out["category"] = np.select(
        [severe, valid & predictive & flagged & held_out.redundant_flagged_count.ge(2),
         (~valid & flagged) | (valid & predictive & ~remaining)],
        ["severe", "persistent", "inconclusive"], default="monitor")
    reasons = dict(severe="Discrepância excluída elevada com redundância e RMSE remanescente baixo.",
                   persistent="Indícios na referência e em configurações redundantes, com discrepância excluída.",
                   inconclusive="Previsão excluída indisponível ou resíduos elevados nas fotos remanescentes.")
    rank = dict(swap=0, severe=1, pending_shared=2, persistent=3, pending=4, inconclusive=5, monitor=6)
    sched = held_out.assign(category_rank=held_out.category.map(rank)).sort_values(
        ["category_rank","prediction_error_px","reference_residual_px","influence_3d_m","ssr_fraction",
         "complete_selected_contours_using_observation",*KEY], ascending=[True,False,False,False,False,False,True,True,True])
    used = set()
    items = []
    for row in swaps.to_dict("records"):
        keys = {(row["building_id"], row[x], row["image"]) for x in ("vertex_id","other_vertex_id")}
        if keys & used:
            continue
        used.update(keys)
        items.append(row | dict(category="swap", reason="Associação cruzada consistente nas duas previsões excluídas.",
                                prediction_error_px=max(row["original_a_px"], row["original_b_px"]),
                                remaining_rmse_px=max(row["fit_rmse_a_px"], row["fit_rmse_b_px"])))
    swap_vertices = {key[:2] for key in used}
    sched = sched.loc[sched.category.ne("monitor") & ~pd.MultiIndex.from_frame(sched[VERTEX_KEY]).isin(swap_vertices)]
    sched = sched.groupby(VERTEX_KEY, sort=False).head(thresholds.max_tasks_per_vertex)
    items.extend(sched.assign(reason=sched.category.map(reasons),
        vertex_ssr_fraction=sched.ssr_fraction, remaining_rmse_px=sched.fit_rmse_2d_px,
        shared_impact=sched.shared_configurations_using_observation).to_dict("records"))
    pdg = pending.copy()
    pdg["category"] = np.where(pdg.required_for_shared_completion, "pending_shared", "pending")
    pdg["reason"] = np.where(pdg.required_for_shared_completion, "Medição necessária a uma configuração compartilhada.",
                            "Medição pendente no plano. Inspeção visual necessária para confirmar disponibilidade.")
    pdg = pdg.sort_values(["unlocks_shared_building_target", "unlocks_shared_building_contours",
        "unlocks_eight_ray_reference", "unlocks_intersections", "shared_configurations_affected", *KEY],
        ascending=[False,False,False,False,False,True,True,True], kind="stable")
    items.extend(pdg.assign(shared_impact=pdg.shared_configurations_affected,
        unlocks_contours=pdg.unlocks_shared_building_contours,
        unlocks_eight=pdg.unlocks_eight_ray_reference).to_dict("records"))
    for row in items:
        row["task_id"] = ":".join([*(str(row[k]) for k in KEY), str(row.get("other_vertex_id",""))]).rstrip(":")
    queue = pd.DataFrame(items, columns=QUEUE_COLUMNS)
    queue = queue.sort_values("category", key=lambda k: k.map(rank), kind="stable").reset_index(drop=True)
    queue.insert(0, "priority", np.arange(1, len(queue)+1))
    require_keys(queue, KEY, "fila de revisão")
    return held_out, queue


def numerical_failures(inputs, thresholds):
    tables = inputs["tables"]
    failed = tables["solutions"].loc[lambda t:t.executed & ~t.valid_solution].copy()
    fields = [*FIT_KEY, "iteration", "objective", "state", "optimality_px", "next_proposal_norm_m",
              "trial_objective_relative_change", "correction_norm_m", "jacobian_rank", "jacobian_condition"]
    history = tables["history"][fields].sort_values("iteration").groupby(FIT_KEY).tail(1)
    failed = failed.merge(history.rename(columns={c:"last_"+c for c in fields if c not in FIT_KEY}),
                          on=FIT_KEY, how="left", validate="one_to_one")
    limits = inputs["reconstruction"]["parameters"]["adjustment"]
    optimality_tolerance_px = limits["optimality_tolerance_px"]
    failed["optimality_tolerance_px"] = optimality_tolerance_px
    near = (failed.last_next_proposal_norm_m.le(10 * limits["parameter_tolerance_m"])
            | failed.last_optimality_px.le(10 * optimality_tolerance_px))
    failed["diagnostic"] = np.select([
        failed.execution_status.eq("invalid_final_geometry"),
        failed.last_jacobian_condition.gt(limits["condition_limit"]),
        failed.execution_status.eq("line_search_failed") & near,
        failed.execution_status.eq("line_search_failed")],
        ["invalid_geometry","ill_conditioned","line_search_near_stationarity_candidate","line_search_inconclusive"],
        default="inspect_numerical_failure")
    failed["representative_history"] = False
    for _, g in failed.groupby(["n_images","execution_status"]):
        sorted_g = g.sort_values("last_optimality_px")
        i = np.unique(np.linspace(0,len(g)-1,thresholds.numerical_examples_per_size,dtype=int))
        failed.loc[sorted_g.index[i], "representative_history"] = True
    return failed


def build_review_diagnostics(inputs, thresholds=None):
    t = inputs["tables"]
    thresholds = thresholds or ReviewThresholds(
        residual_px=inputs["reconstruction"]["review_thresholds"]["magnitude_px"],
        normalized=inputs["reconstruction"]["review_thresholds"]["absolute_normalized"])
    references = build_reference_diagnostics(inputs)
    held, pending = compute_predictions(inputs)
    pending = pending.merge(t["pending"], on=KEY, validate="one_to_one", suffixes=("", "_planning"))
    swaps = detect_vertex_swaps(held, thresholds)
    diagnostic, queue = build_review_queue(held, pending, swaps, references, inputs["analysis"]["diagnostics"], thresholds)
    solutions = t["solutions"]
    tests = t["stochastic"].test_status
    contours = t["contours"]
    selected = t["selected"]
    sfm = selected.loc[selected.shared_with_sfm].copy()
    valid_ref = references.loc[references.reference_valid]
    n_exec = int(solutions.executed.sum())
    n_converged = int(solutions.converged.sum())
    quality = dict(
        buildings=solutions.building_id.nunique(), vertices=len(references), confirmed=len(held), pending=len(pending),
        executed=n_exec, converged=n_converged, failed=int((solutions.executed & ~solutions.valid_solution).sum()),
        convergence_rate=n_converged/n_exec if n_exec else np.nan, tests=int(tests.isin(["rejeitado","nao_rejeitado"]).sum()),
        rejected=int(tests.eq("rejeitado").sum()), contours_closed=int(contours.closed_contour.sum()),
        contours_planned=len(contours), configurations_complete=int(contours.groupby("configuration_id").closed_contour.all().sum()),
        shared_complete=int(sfm.complete_buildings.eq(sfm.expected_buildings).sum()), shared_configurations=len(sfm),
        eight_ray_vertices=int((valid_ref.reference_type=="eight_rays").sum()),
        reference_rmse_px=np.sqrt(valid_ref.ssr_px2.sum()/valid_ref.n_reference_images.sum()) if len(valid_ref) else np.nan,
        median_vertex_rmse_px=valid_ref.rmse_2d_px.median(),
        median_variance_factor=valid_ref.variance_factor.median(),
        held_out_valid=int(held.prediction_valid.sum()), pending_predictions_valid=int(pending.prediction_valid.sum()),
        swap_hypotheses=len(swaps), severe=int(diagnostic.category.eq("severe").sum()), queued=len(queue),
        geometry_blocked=int((~solutions.executed & solutions.planning_status.ne("missing_observations")).sum()),
        unassessed=int((~held.prediction_valid).sum()), pending_shared=int(pending.required_for_shared_completion.sum()),
    )
    status = pd.DataFrame([
        dict(dimension="observations",status="review_recommended" if len(queue) else "ready_for_researcher_approval",
             count=len(queue)),
        dict(dimension="experimental_completeness",status="experimental_completeness_pending"
             if quality["shared_complete"] < len(sfm) else "ready_for_researcher_approval",
             count=len(sfm)-quality["shared_complete"]),
        dict(dimension="numerical",status="numerical_investigation_required" if quality["failed"] else "ready_for_researcher_approval",
             count=quality["failed"]),
    ])
    return dict(thresholds=asdict(thresholds), reference=references, held=held, pending=pending,
                swaps=swaps, diagnostic=diagnostic, queue=queue, failures=numerical_failures(inputs, thresholds),
                quality=pd.DataFrame([quality]), remaining=status, readiness=sfm)


def compare_failed_solver(inputs, key):
    """Compara localmente uma falha oficial com SciPy, mantendo observações, pesos e projeção."""
    from scipy.optimize import least_squares
    from .intersecao_fotogrametrica import predict_observations

    fits = inputs["tables"]["solutions"]
    record = fits.set_index(FIT_KEY).loc[key]
    if not record.executed or record.valid_solution:
        raise ValueError("Selecione uma interseção executada que tenha falhado.")
    history = inputs["tables"]["history"].set_index(FIT_KEY)
    if key not in history.index:
        raise ValueError("A falha não possui iterações com XYZ disponível para a comparação.")
    last = history.loc[[key]].sort_values("iteration").iloc[-1]
    xyz = last[["X_m","Y_m","Z_m"]].to_numpy(float)
    if not np.isfinite(xyz).all():
        raise ValueError("XYZ finito indisponível no histórico da falha.")
    plan = inputs["plan"]
    images = plan["compositions"][key[2]]
    pixels = plan["observations"].set_index(KEY).loc[[(*key[:2],im) for im in images],PIXELS].to_numpy(float).ravel()
    exterior = plan["exterior"]
    options = inputs["reconstruction"]["parameters"]["adjustment"]
    sigma,step = options["sigma_px"],options["finite_difference_step_m"]

    def function(point):
        projected,_,_ = predict_observations(point,exterior,images)
        return (pixels-projected)/sigma

    def jacobian(point):
        return -compute_jacobian(point,exterior,images,step)/sigma

    trial = least_squares(function,xyz,jac=jacobian,method="trf",max_nfev=100)
    _,depth,frame = predict_observations(trial.x,exterior,images)
    residual = sigma * trial.fun
    condition = float(np.linalg.cond(trial.jac))
    return pd.DataFrame([dict(zip(FIT_KEY,key)) | dict(
        result_kind="auxiliary_numerical_comparison",official_status=record.execution_status,
        official_last_objective=last.objective,official_optimality_px=last.optimality_px,
        scipy_objective=float(trial.fun @ trial.fun),scipy_optimality=trial.optimality,
        scipy_rmse_2d_px=np.sqrt(np.dot(residual,residual)/len(images)),
        scipy_condition=condition,scipy_in_frame=bool(frame.all()),scipy_in_front=bool((depth<0).all()),
        scipy_success=trial.success,scipy_message=trial.message,n_evaluations=trial.nfev,
        shift_from_last_official_m=np.linalg.norm(trial.x-xyz))])
