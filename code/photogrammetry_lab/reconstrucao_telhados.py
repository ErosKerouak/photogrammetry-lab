"""Carregamento, execução e topologia dos contornos da etapa 07D."""

from contextlib import closing
from hashlib import sha256
from itertools import batched, product
import json
from pathlib import Path
import sqlite3
from time import perf_counter
import zlib

import numpy as np
import pandas as pd
from shapely import to_wkt
from shapely.geometry import LineString, MultiLineString, Polygon

from .paths import module_path
from .proveniencia_armazenamento import checkpoint_source_hash, source_matches
from .dados_selecao import CONFIRMED, KEY, PLAN_COLUMNS, VERTEX_COLUMNS, load_vertices, read_csv, save_json, sensor_point
from .fotogrametria import IMAGE_IDS, load_eop
from .intersecao_fotogrametrica import (
    APPLY_DISTORTION,
    DEFAULT_DIFFERENCE_STEP_M,
    DEFAULT_OPTIMALITY_TOLERANCE_PX,
    DEFAULT_SIGMA_PX,
    MAX_JACOBIAN_CONDITION_NUMBER,
    MAX_NORMAL_CONDITION_NUMBER,
    PROJECTION_MODE,
    global_variance_test,
    intersect_point,
)

VERTEX_KEY = KEY[:2]
FIT_KEY = [*VERTEX_KEY, "configuration_id"]
CONTOUR_KEY = ["building_id", "configuration_id"]
PIXELS = ["col_obs", "row_obs"]
AXES = ("x", "y", "z")
XYZ = [f"adjusted_{axis}_m" for axis in AXES]
SIGMAS = [f"{kind}_sigma_{axis}_m" for kind in ("prior", "posterior")
          for axis in (*AXES, "horizontal", "3d")]
COVARIANCES = [f"{kind}_{pair}_m2" for kind in ("prior", "posterior")
               for pair in ("xx", "yy", "zz", "xy", "xz", "yz")]
READY = "ready_for_adjustment"
MISSING = "missing_observations"
GEOMETRY_STATES = {"rank_deficient", "ill_conditioned", "invalid_ray_geometry", "geometry_not_evaluated"}
RUN_OPTIONS = dict(
    sigma_px=DEFAULT_SIGMA_PX,
    finite_difference_step_m=DEFAULT_DIFFERENCE_STEP_M,
    parameter_tolerance_m=1e-6,
    objective_relative_tolerance=1e-10,
    optimality_tolerance_px=DEFAULT_OPTIMALITY_TOLERANCE_PX,
    max_iterations=30,
    max_backtracks=12,
    condition_limit=MAX_JACOBIAN_CONDITION_NUMBER,
    normal_condition_limit=MAX_NORMAL_CONDITION_NUMBER,
)
GLOBAL_SIGNIFICANCE = 0.05
STAGE = "07_intersecao_fotogrametrica"

SOLUTIONS = [
    "executed", "adjustment_status", "converged", "valid_solution", "execution_status", "message",
    "failure_stage", "error_type", "elapsed_s", *[f"initial_{axis}_m" for axis in AXES], *XYZ,
    *[f"correction_{axis}_m" for axis in AXES], "correction_horizontal_m", "correction_3d_m",
    "linear_rank", "linear_condition", "initial_all_in_front", "initial_all_rays_valid",
    "final_all_in_front", "final_all_in_frame", "final_all_rays_valid", "final_in_frame_count",
    "accepted_updates", "initial_objective", "final_objective", "relative_objective_reduction",
    "last_correction_norm_m", "next_proposal_norm_m", "optimality_px", "jacobian_rank", "jacobian_condition",
    "ssr_px2", "rmse_col_px", "rmse_row_px", "rmse_2d_px", "max_residual_px", "max_residual_image",
    "degrees_of_freedom", "variance_factor", "empirical_sigma_px", *SIGMAS,
]
RESIDUALS = [
    "image", "image_order", "n_images", *PIXELS, "origin", "measurement_status",
    "adjustment_status", "valid_solution", "col_reprojected_px", "row_reprojected_px", "delta_col_px", "delta_row_px",
    "magnitude_2d_px", "variance_col_px2", "variance_row_px2", "normalized_col", "normalized_row",
    "normalizable_col", "normalizable_row", "camera_z_m", "positive_t", "in_front", "in_frame", "valid_ray_geometry",
]
ITERATIONS = [
    "iteration", "X_m", "Y_m", "Z_m", "ssr_px2", "objective", "rmse_col_px", "rmse_row_px", "rmse_2d_px",
    "in_frame_count", "state", "jacobian_rank", "jacobian_condition", "gradient_norm_inv_m", "optimality_px",
    "next_proposal_norm_m", "proposed_dX_m", "proposed_dY_m", "proposed_dZ_m", "applied_dX_m", "applied_dY_m",
    "applied_dZ_m", "correction_norm_m", "alpha", "objective_relative_decrease", "detail",
    "trial_objective_relative_change",
]
STOCHASTIC = ["degrees_of_freedom", "variance_factor", "empirical_sigma_px", "statistic",
              "lower", "upper", "significance", "p_value", "test_status"]
RESULT_COLUMNS = {
    "solutions": SOLUTIONS, "residuals": RESIDUALS, "covariances": COVARIANCES,
    "iterations": ITERATIONS, "stochastic": STOCHASTIC,
}


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read_table(path, columns, *, measurement=False):
    header = pd.read_csv(path, nrows=0)
    missing = set(columns).difference(header)
    if missing:
        raise ValueError(f"Colunas ausentes em {path.name}: {sorted(missing)}.")
    if measurement:
        return read_csv(path, columns)
    return pd.read_csv(path, float_precision="round_trip")


def require_keys(frame, key, label):
    if frame[key].isna().any().any() or frame.duplicated(key).any():
        raise ValueError(f"Chave ausente ou duplicada em {label}: {key}.")


def labels(frame, key):
    return set(frame[key].itertuples(index=False, name=None))


def text(value):
    return "" if pd.isna(value) else str(value)


def index_observations(observations):
    require_keys(observations, KEY, "medições confirmadas")
    return {key: group.set_index("image") for key, group in observations.groupby(VERTEX_KEY, sort=False)}


def _validate_manifest(root, manifest):
    if manifest.get("execution_status") != "finished" or manifest.get("products_current") is not True:
        raise ValueError("A publicação da 07C está incompleta. Conclua a 07C antes de executar a 07D.")
    material = {name: manifest[name] for name in ("inputs", "method", "notebook_source_sha256")}
    if identity(material) != manifest.get("plan_version"):
        raise ValueError("A identificação da versão da 07C diverge do manifesto. Reexecute a 07C.")
    expected = {
        "eop": "data/raw/Pa_exte_trabalho.txt",
        "confirmed": "data/processed/06_selecao_edificacoes/observacoes_confirmadas.csv",
        "vertices": "data/processed/06_selecao_edificacoes/vertices_referencia.csv",
        "measurement_plan": "data/processed/06_selecao_edificacoes/plano_medicoes_vertices.csv",
        "buildings": "data/processed/06_selecao_edificacoes/edificacoes_candidatas.csv",
        "approved": "data/results/06_selecao_edificacoes/edificacoes_aprovadas.csv",
        "intersecao_fotogrametrica": module_path("intersecao_fotogrametrica"),
        "fotogrametria": module_path("fotogrametria"),
        "dados_selecao": module_path("dados_selecao"),
        "prontidao_intersecao": module_path("prontidao_intersecao"),
        "configuracoes_experimentais": module_path("configuracoes_experimentais"),
    }
    for role, path in expected.items():
        if manifest["inputs"].get(role, {}).get("path") != path:
            raise ValueError(f"Fonte divergente para {role}. Reexecute a 07C.")
    for info in manifest["inputs"].values():
        relative = Path(info["path"])
        current = (root / relative).resolve()
        if relative.is_absolute() or not current.is_relative_to(root):
            raise ValueError(f"Caminho de entrada inválido no manifesto da 07C: {relative}.")
        if not current.is_file() or not source_matches(relative, info["sha256"], file_hash(current)):
            raise ValueError(f"Entrada alterada ou ausente desde a 07C: {relative}. Reexecute a 07C.")

    notebook = root / "code/07c-configuracoes_imagens.ipynb"
    source = [(c["cell_type"], c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]]
    source_digest = sha256(json.dumps(source, ensure_ascii=False).encode()).hexdigest()
    if source_digest != manifest["notebook_source_sha256"]:
        raise ValueError("O código do notebook 07C diverge do manifesto. Reexecute a 07C.")
    method = manifest["method"]
    conventions = dict(
        projection_mode=PROJECTION_MODE, distortion_enabled=APPLY_DISTORTION,
        eop_fixed=True, iop_fixed=True, rotation_order="R(kappa) @ R(phi) @ R(omega)",
        sigma_px=DEFAULT_SIGMA_PX, finite_difference_step_m=DEFAULT_DIFFERENCE_STEP_M,
        normal_condition_limit=MAX_NORMAL_CONDITION_NUMBER,
        jacobian_condition_limit=MAX_JACOBIAN_CONDITION_NUMBER,
    )
    if any(method.get(k) != v for k, v in conventions.items()):
        raise ValueError("As convenções geométricas ou os parâmetros da 07C divergem da 07A.")


def _load_measurements(root, manifest):
    inputs = {name: root / record["path"] for name, record in manifest["inputs"].items()}
    eop_path = inputs["eop"]
    if sorted(eop_path.parent.glob("Pa_exte_trabalho*.txt"))[0] != eop_path:
        raise ValueError(f"A ordem dos arquivos faria load_eop() ler outra orientação em {eop_path.parent}.")
    exterior = load_eop(eop_path.parent)
    images = tuple(manifest["method"]["canonical_images"])
    if images != tuple(exterior.index) or images != IMAGE_IDS or not np.isfinite(exterior.to_numpy(float)).all():
        raise ValueError("Ordem ou valores dos POEs incompatíveis com a 07C.")

    read_table(inputs["vertices"], VERTEX_COLUMNS, measurement=True)
    all_vertices = load_vertices(inputs["vertices"])
    all_active = all_vertices.loc[all_vertices.ativo]
    candidates = read_table(inputs["buildings"], ["building_id"])
    approved = read_table(inputs["approved"], ["building_id", "approved", "contorno_concluido", "vertex_count"])
    for table, label in ((approved, "edificações aprovadas"), (candidates, "edificações candidatas")):
        require_keys(table, ["building_id"], label)
    if (not approved.approved.eq(True).all() or not all_vertices.building_id.isin(candidates.building_id).all()
            or not approved.building_id.isin(candidates.building_id).all()):
        raise ValueError("Edificação ausente ou em estado incompatível com o planejamento.")
    vertices = all_active.loc[all_active.building_id.isin(approved.building_id)].reset_index(drop=True)
    active_now = {(r.building_id, r.vertex_id, int(r.ordem)) for r in vertices.itertuples()}
    active_planned = {(r["building_id"], r["vertex_id"], r["order"]) for r in manifest["active_vertices"]}
    if active_now != active_planned or set(approved.building_id) != set(manifest["building_ids"]):
        raise ValueError("Os vértices ativos ou sua ordem divergem da 07C.")
    if len(vertices) == 0 or not all(sensor_point(*xy) for xy in vertices[PIXELS].to_numpy(float)):
        raise ValueError("Os vértices ativos estão ausentes ou fora do sensor.")

    measurements = read_table(inputs["measurement_plan"], PLAN_COLUMNS, measurement=True)
    observations = read_table(inputs["confirmed"], PLAN_COLUMNS, measurement=True)
    for frame, label in ((measurements, "plano de medições"), (observations, "observações confirmadas")):
        require_keys(frame, KEY, label)
    expected = {(*vertex, image) for vertex in labels(all_active, VERTEX_KEY) for image in images}
    if labels(measurements, KEY) != expected or not observations.status.isin(CONFIRMED).all():
        raise ValueError("As medições exportadas pela 06H têm chaves ou estados incompatíveis.")
    measured = measurements.loc[measurements.status.isin(CONFIRMED)]
    cols = [*KEY, *PIXELS, "status", "origem"]
    if not observations[cols].sort_values(KEY).reset_index(drop=True).equals(
        measured[cols].sort_values(KEY).reset_index(drop=True)
    ):
        raise ValueError("As medições confirmadas divergem do plano da 06H.")
    if not all(sensor_point(*xy) for xy in observations[PIXELS].to_numpy(float)):
        raise ValueError("Coordenada observada não finita ou fora do sensor.")
    observations = observations.loc[observations.building_id.isin(approved.building_id)].reset_index(drop=True)
    # The height and central location of each roof candidate do not enter the adjustment.
    approved = approved.sort_values("building_id", ignore_index=True)
    if any(r.vertex_count != vertices.building_id.eq(r.building_id).sum()
           for r in approved.itertuples()):
        raise ValueError("As contagens de vértices diferem do resumo da 06H.")
    return exterior, images, approved, vertices, observations


def _configuration_membership(catalog, relations, images, counts):
    require_keys(catalog, ["configuration_id"], "catálogo 07C")
    require_keys(relations, ["configuration_id", "image"], "relação configuração–foto")
    if (set(relations.configuration_id) != set(catalog.configuration_id)
            or not relations.image.isin(images).all() or len(catalog) != counts["configuration_count"]):
        raise ValueError("Identidades inconsistentes entre o catálogo e a relação configuração–foto.")
    slots = {image: i for i, image in enumerate(images)}
    groups = {cid: group.sort_values("image_order") for cid, group in relations.groupby("configuration_id")}
    compositions = {}
    ordered = []
    for row in catalog.itertuples():
        group = groups[row.configuration_id]
        photos = tuple(group.image)
        flags = tuple(getattr(row, image) for image in images)
        if (not 2 <= len(photos) <= len(images) or row.n_images != len(photos)
                or not np.array_equal(group.image_order, np.arange(1, len(photos) + 1))
                or tuple(row.images.split()) != photos
                or tuple(int(image in photos) for image in images) != flags
                or list(photos) != sorted(photos, key=slots.__getitem__)):
            raise ValueError(f"Composição incompatível com o catálogo em {row.configuration_id}.")
        compositions[row.configuration_id] = photos
        ordered.append((len(photos), tuple(slots[p] for p in photos), row.configuration_id))
    if len(set(compositions.values())) != len(compositions):
        raise ValueError("O catálogo contém configurações duplicadas.")
    seen = {}
    for n, _, cid in sorted(ordered):
        seen[n] = seen.get(n, 0) + 1
        if cid != f"K{n:02d}_{seen[n]:03d}":
            raise ValueError(f"O identificador {cid} diverge da ordem canônica publicada pela 07C.")
    return compositions


def _validate_plan(inventory, plan, catalog, compositions, approved, vertices, observation_index, selected, manifest):
    require_keys(inventory, FIT_KEY, "inventário 07C")
    require_keys(plan, FIT_KEY, "plano 07C")
    expected = {(*vertex, cid) for vertex, cid in product(labels(vertices, VERTEX_KEY), catalog.configuration_id)}
    if labels(inventory, FIT_KEY) != expected:
        raise ValueError("O inventário da 07C não cobre o produto vértice–configuração.")
    order = vertices.set_index(VERTEX_KEY).ordem.to_dict()
    selected_ids = selected.set_index("configuration_id")
    experiment = selected_ids.experiment_id.to_dict()
    shared = selected_ids.shared_with_sfm.to_dict()
    observed = {key: set(group.index) for key, group in observation_index.items()}
    n_cameras = len(manifest["method"]["canonical_images"])
    for row in inventory.itertuples():
        vertex = (row.building_id, row.vertex_id)
        cid = row.configuration_id
        photos = compositions[cid]
        known = observed.get(vertex, set())
        present = tuple(image for image in photos if image in known)
        missing = tuple(image for image in photos if image not in known)
        complete = not missing
        expected_status = row.geometry_status if complete else MISSING
        if (
            tuple(row.images_required.split()) != photos or row.n_images != len(photos)
            or row.vertex_order != order[vertex] or row.observations_required != len(photos)
            or tuple(text(row.confirmed_images).split()) != present or row.observations_available != len(present)
            or tuple(text(row.missing_images).split()) != missing or row.missing_observation_count != len(missing)
            or row.complete_availability != complete or row.in_extended_sample != complete
            or row.in_common_sample != (len(known) == n_cameras)
            or row.planning_status != expected_status or text(row.experiment_id) != experiment.get(cid, "")
            or row.shared_with_sfm != shared.get(cid, False)
            or (not complete and row.geometry_status != "geometry_not_evaluated")
            or (complete and row.geometry_status not in GEOMETRY_STATES | {READY})
        ):
            raise ValueError(f"Linha 07C incompatível com as medições ou o catálogo: {(*vertex, cid)}.")
        if row.planning_status == READY and (
            row.geometric_rank != 3 or not 1 <= row.geometric_condition <= MAX_NORMAL_CONDITION_NUMBER
            or not row.adequate_pair_count >= 1 or row.front_ray_count != len(photos)
            or not manifest["method"]["minimum_acute_pair_angle_deg"] <= row.max_acute_angle_deg <= 90
        ):
            raise ValueError(f"Aptidão geométrica contraditória em {(*vertex, cid)}.")

    ordered = inventory.sort_values(["building_id", "vertex_order", "n_images", "configuration_id"], ignore_index=True)
    latest = ordered.loc[ordered.complete_availability]
    if set(plan.columns) != set(inventory.columns):
        raise ValueError("O plano e o inventário 07C têm colunas incompatíveis.")
    try:
        pd.testing.assert_frame_equal(
            plan.sort_values(FIT_KEY).reset_index(drop=True).reindex(columns=latest.columns),
            latest.sort_values(FIT_KEY).reset_index(drop=True), check_dtype=False, check_exact=True,
        )
    except AssertionError as error:
        raise ValueError("O plano 07C diverge das linhas disponíveis no inventário.") from error
    counts = manifest["counts"]
    actual = {
        "building_count": len(approved), "active_vertex_count": len(vertices),
        "photograph_count": n_cameras, "theoretical_intersection_count": len(ordered),
        "extended_sample_intersection_count": len(latest),
        "common_sample_intersection_count": int(latest.in_common_sample.sum()),
        "ready_intersection_count": int(ordered.planning_status.eq(READY).sum()),
        "missing_observation_intersection_count": int(ordered.planning_status.eq(MISSING).sum()),
    }
    if any(counts.get(name) != count for name, count in actual.items()):
        raise ValueError("O inventário 07C diverge das contagens publicadas no manifesto.")
    return ordered


def _validate_selected(selected, nested, compositions, manifest):
    require_keys(selected, ["configuration_id"], "configurações selecionadas")
    require_keys(selected, ["experiment_id"], "configurações selecionadas")
    require_keys(nested, ["experiment_id"], "sequências da 07C")
    known = {item["experiment_id"]: item for item in manifest["selected_configurations"]}
    if set(selected.experiment_id) != set(known) or set(nested.experiment_id) != set(known):
        raise ValueError("As configurações selecionadas divergem do manifesto.")
    nesting = nested.set_index("experiment_id")
    for row in selected.itertuples():
        item = known[row.experiment_id]
        photos = compositions.get(row.configuration_id, ())
        current = nesting.loc[row.experiment_id]
        parent = text(row.predecessor)
        if (
            not photos or row.configuration_id != item["configuration_id"]
            or photos != tuple(item["images"]) or photos != tuple(row.images.split()) or len(photos) != row.n_images
            or row.selection_status != item["status"] or row.shared_with_sfm != item["shared_with_sfm"]
            or row.sequence != item["sequence"] or current.sequence != row.sequence
            or current.configuration_id != row.configuration_id or text(current.predecessor) != parent
            or parent != (item["predecessor"] or "") or text(current.added_image) != text(row.added_image)
        ):
            raise ValueError(f"Seleção 07C incompatível em {row.experiment_id}.")
        if parent:
            predecessor = known[parent]
            if (predecessor["sequence"] != row.sequence or predecessor["configuration_id"] != row.predecessor_configuration_id
                    or not set(predecessor["images"]) < set(photos) or set(photos) - set(predecessor["images"]) != {row.added_image}):
                raise ValueError(f"Aninhamento inválido em {row.experiment_id}.")


def _validate_references(references, vertices, compositions, images, observation_index, inventory):
    require_keys(references, VERTEX_KEY, "referências da 07C")
    if labels(references, VERTEX_KEY) != labels(vertices, VERTEX_KEY):
        raise ValueError("As referências não cobrem os mesmos vértices ativos.")
    states = inventory.set_index(FIT_KEY).planning_status.to_dict()
    orders = vertices.set_index(VERTEX_KEY).ordem.to_dict()
    for row in references.itertuples():
        vertex = (row.building_id, row.vertex_id)
        group = observation_index.get(vertex)
        known = set(group.index) if group is not None else set()
        photos = tuple(image for image in images if image in known)
        cid = text(row.reference_configuration_id)
        kind = "eight_rays" if len(photos) == len(images) else "all_available_rays" if len(photos) >= 2 else "unavailable"
        state = states.get((*vertex, cid)) if cid else "insufficient_rays"
        if (
            row.vertex_order != orders[vertex] or row.reference_type != kind or row.reference_planning_status != state
            or tuple(text(row.reference_images).split()) != photos or row.n_reference_images != len(photos)
            or row.in_common_sample != (kind == "eight_rays")
            or (len(photos) >= 2 and compositions.get(cid) != photos) or (len(photos) < 2 and cid)
        ):
            raise ValueError(f"Referência 07C incompatível em {vertex}.")


def load_experiment_plan(root):
    """Confere a versão 07C e cruza seus contratos antes de permitir ajustes."""
    root = Path(root).resolve()
    processed, results = (root / "data" / name / STAGE for name in ("processed", "results"))
    manifest_path = processed / "07c_experiment_config.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest(root, manifest)
    exterior, images, approved, vertices, observations = _load_measurements(root, manifest)
    observation_index = index_observations(observations)
    paths = {
        "catalog": processed / "07c_image_configurations.csv",
        "configuration_images": processed / "07c_configuration_images.csv",
        "inventory": processed / "07c_vertex_configuration_inventory.csv",
        "intersection_plan": processed / "07c_intersection_plan.csv",
        "references": processed / "07c_vertex_reference_plan.csv",
        "configuration_summary": results / "07c_configuration_summary.csv",
        "selected": results / "07c_selected_configurations.csv",
        "nested": results / "07c_nested_sequences.csv",
        "completeness": results / "07c_building_completeness.csv",
        "pending": results / "07c_pending_observation_priority.csv",
    }
    for path in paths.values():
        if path.relative_to(root).as_posix() not in manifest["products"] or not path.is_file():
            raise ValueError(f"Produto 07C ausente ou não publicado: {path.name}. Reexecute a 07C.")
    digests = {path.relative_to(root).as_posix(): file_hash(path) for path in (*paths.values(), manifest_path)}
    catalog = read_table(paths["catalog"], ["configuration_id", "n_images", "images", *images])
    relations = read_table(paths["configuration_images"], ["configuration_id", "image", "image_order"])
    compositions = _configuration_membership(catalog, relations, images, manifest["counts"])
    inventory_columns = [
        *FIT_KEY, "vertex_order", "n_images", "images_required", "confirmed_images", "missing_images",
        "observations_required", "observations_available", "missing_observation_count", "complete_availability",
        "in_common_sample", "in_extended_sample", "experiment_id", "shared_with_sfm", "geometric_rank",
        "geometric_condition", "adequate_pair_count", "front_ray_count", "max_acute_angle_deg", "geometry_status",
        "impediment", "planning_status",
    ]
    inventory = read_table(paths["inventory"], inventory_columns)
    plan = read_table(paths["intersection_plan"], inventory_columns)
    selected = read_table(paths["selected"], [
        "experiment_id", "configuration_id", "images", "n_images", "selection_status", "shared_with_sfm",
        "sequence", "predecessor", "predecessor_configuration_id", "added_image", "sfm_verification_pending",
    ])
    nested = read_table(paths["nested"], [
        "experiment_id", "configuration_id", "sequence", "predecessor", "added_image",
    ])
    _validate_selected(selected, nested, compositions, manifest)
    inventory = _validate_plan(inventory, plan, catalog, compositions, approved, vertices,
                               observation_index, selected, manifest)
    references = read_table(paths["references"], [
        *VERTEX_KEY, "reference_configuration_id", "vertex_order", "n_reference_images", "reference_images",
        "reference_type", "reference_planning_status", "in_common_sample",
    ])
    _validate_references(references, vertices, compositions, images, observation_index, inventory)
    _validate_planning_summaries(paths, catalog, approved, inventory, observations, vertices, images)
    return dict(
        root=root, manifest=manifest, planning_hashes=digests,
        exterior=exterior, images=images, approved=approved, vertices=vertices, observations=observations,
        observation_index=observation_index, catalog=catalog, compositions=compositions, inventory=inventory,
        selected=selected.sort_values("experiment_id"), references=references,
    )


def _validate_planning_summaries(paths, catalog, approved, inventory, observations, vertices, images):
    for name, key, expected in (
        ("configuration_summary", ["configuration_id"], labels(catalog, ["configuration_id"])),
        ("completeness", CONTOUR_KEY, labels(inventory, CONTOUR_KEY)),
    ):
        table = read_table(paths[name], [*key, "available_vertices", "n_images"])
        require_keys(table, key, name)
        if labels(table, key) != expected:
            raise ValueError(f"Chaves divergentes no resumo 07C {name}.")
        grouped = inventory.groupby(key)
        planned_counts = grouped.complete_availability.sum()
        planned_images = grouped.n_images.first()
        ordered = table.set_index(key).reindex(planned_counts.index)
        if not (ordered.available_vertices.eq(planned_counts) & ordered.n_images.eq(planned_images)).all():
            raise ValueError(f"Disponibilidade divergente no resumo 07C {name}.")
        if not table.get("building_id", approved.building_id).isin(approved.building_id).all():
            raise ValueError(f"Edificação desconhecida no resumo 07C {name}.")
    pending = read_table(paths["pending"], KEY)
    require_keys(pending, KEY, "pendências da 07C")
    expected_missing = {(*key, image) for key, image in product(labels(vertices, VERTEX_KEY), images)}
    if labels(pending, KEY) != expected_missing.difference(labels(observations, KEY)):
        raise ValueError("A lista de pendências diverge da disponibilidade atual das medições.")


def verify_input_hashes(plan):
    hashes = {v["path"]: v["sha256"] for v in plan["manifest"]["inputs"].values()} | plan["planning_hashes"]
    for path, digest in hashes.items():
        resolved = plan["root"] / path
        if not resolved.is_file() or not source_matches(path, digest, file_hash(resolved)):
            raise RuntimeError(f"Entrada alterada durante a 07D: {path}. Revise a versão do planejamento.")


def collect_vertex_observations(observation_index, vertex, photos):
    """Seleciona medições exatamente na ordem da composição autorizada."""
    if len(set(photos)) != len(photos):
        raise ValueError("A configuração de entrada contém fotografias duplicadas.")
    group = observation_index.get(vertex)
    if group is None or not set(photos).issubset(group.index):
        return None
    return group.loc[list(photos), [*PIXELS, "status", "origem"]]


def process_intersection(exterior, photos, observations, options=RUN_OPTIONS, significance=GLOBAL_SIGNIFICANCE):
    """Executa uma configuração isolada e extrai somente seus registros tabulares."""
    start = perf_counter()
    solution = dict(executed=observations is not None, converged=False, valid_solution=False)
    rows = dict(solutions=[solution], residuals=[], covariances=[], iterations=[], stochastic=[])
    if observations is None:
        solution.update(execution_status=MISSING, failure_stage="observation_lookup",
                        message="Falta pelo menos uma das fotografias requeridas.")
        return rows
    if tuple(observations.index) != tuple(photos):
        raise ValueError("As observações recuperadas divergem da ordem canônica.")

    try:
        fit = intersect_point(exterior, photos, observations[PIXELS].to_numpy(float), **options)
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        fit = dict(status="numerical_exception", message=str(error), converged=False)
        solution["error_type"] = type(error).__name__
    status = fit["status"]
    if tuple(fit.get("image_ids", photos)) != tuple(photos):
        raise RuntimeError("O motor retornou uma composição diferente da entrada.")

    rays = fit.get("ray_diagnostics") or {}
    initial_geometry = rays.get("initial")
    final_geometry = rays.get("adjusted")
    if initial_geometry is not None:
        solution.update(initial_all_in_front=bool(initial_geometry["in_front"].all()),
                        initial_all_rays_valid=bool(initial_geometry["valid_geometry"].all()))
    if final_geometry is not None:
        framed = fit["in_frame"]
        solution.update(final_all_in_front=bool(final_geometry["in_front"].all()),
                        final_all_rays_valid=bool(final_geometry["valid_geometry"].all()),
                        final_all_in_frame=bool(framed.all()), final_in_frame_count=int(framed.sum()))
    valid = bool(fit["converged"] and solution.get("final_all_rays_valid", False))
    if fit["converged"] and (fit.get("point_adjusted") is None or not np.isfinite(fit["point_adjusted"]).all()):
        raise RuntimeError("Contrato inválido do motor para uma coordenada ajustada.")

    solution.update(adjustment_status=status, converged=bool(fit["converged"]), valid_solution=valid,
                    execution_status="invalid_final_geometry" if fit["converged"] and not valid else status,
                    message=fit["message"])
    if not valid:
        if fit["converged"]:
            solution.update(failure_stage="final_geometry", message="O XYZ final viola o sentido físico de algum raio.")
        else:
            stages = {"linear_failure": "linear_initialization", "invalid_covariance": "covariance",
                      "numerical_exception": "intersection"}
            solution["failure_stage"] = stages.get(status, "nonlinear_adjustment")

    linear = fit.get("linear_diagnostics")
    if linear is not None:
        solution.update(linear_rank=linear["rank"], linear_condition=linear["condition_number"])
    initial = fit.get("point_initial")
    if initial is not None:
        solution.update({f"initial_{axis}_m": value for axis, value in zip(AXES, initial)})

    history = fit.get("iteration_history")
    if history is not None:
        rows["iterations"] = history.to_dict("records")
        first, last = rows["iterations"][0], rows["iterations"][-1]
        start_objective = first.get("objective")
        end_objective = last.get("objective")
        solution.update(
            accepted_updates=last["iteration"], initial_objective=start_objective, final_objective=end_objective,
            last_correction_norm_m=last.get("correction_norm_m"),
            next_proposal_norm_m=last.get("next_proposal_norm_m"), optimality_px=last.get("optimality_px"),
            jacobian_rank=last.get("jacobian_rank"), jacobian_condition=last.get("jacobian_condition"),
        )
        if start_objective is not None and start_objective > 0:
            solution["relative_objective_reduction"] = (start_objective - end_objective) / start_objective

    if valid:
        coordinates = fit["point_adjusted"]
        correction = coordinates - initial
        errors = fit["residuals_px"].reshape(-1, 2)
        magnitude = np.linalg.norm(errors, axis=1)
        largest = int(magnitude.argmax())
        dof, factor = fit["degrees_of_freedom"], fit["variance_factor"]
        empirical = options["sigma_px"] * np.sqrt(factor)
        solution.update(dict(zip(XYZ, coordinates)))
        solution.update({f"correction_{axis}_m": value for axis, value in zip(AXES, correction)})
        solution.update(correction_horizontal_m=np.linalg.norm(correction[:2]), correction_3d_m=np.linalg.norm(correction),
                        max_residual_px=magnitude[largest], max_residual_image=photos[largest],
                        degrees_of_freedom=dof, variance_factor=factor, empirical_sigma_px=empirical)
        solution.update({k: fit["metrics_adjusted"][k] for k in ("ssr_px2", "rmse_col_px", "rmse_row_px", "rmse_2d_px")})
        solution.update(dict(zip(SIGMAS, np.concatenate((fit["precision_prior"], fit["precision_posterior"])))))
        independent = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        values = [fit[f"covariance_{kind}"][i, j] for kind in ("prior", "posterior") for i, j in independent]
        rows["covariances"] = [dict(zip(COVARIANCES, values))]
        statistic = fit["metrics_adjusted"]["objective"]
        test = global_variance_test(statistic, dof, significance)
        stochastic = dict(degrees_of_freedom=dof, variance_factor=factor, empirical_sigma_px=empirical,
                          statistic=statistic, significance=significance, test_status="scipy_unavailable")
        if test is not None:
            stochastic.update(lower=test["lower"], upper=test["upper"], p_value=test["p_value"],
                              test_status=test["status"])
        rows["stochastic"] = [stochastic]
        diagonal = np.diag(fit["residual_covariance"]).reshape(-1, 2)
        normalized = fit["normalized_residuals"].reshape(-1, 2)
        normalizable = fit["normalizable"].reshape(-1, 2)

    for i, (image, observation) in enumerate(observations.iterrows()):
        record = dict(image=image, image_order=i + 1, n_images=len(photos),
                      col_obs=observation.col_obs, row_obs=observation.row_obs,
                      origin=observation.origem, measurement_status=observation.status,
                      adjustment_status=status, valid_solution=valid)
        if final_geometry is not None:
            record.update(camera_z_m=final_geometry["camera_z_m"][i], positive_t=final_geometry["positive_t"][i],
                          in_front=final_geometry["in_front"][i], in_frame=fit["in_frame"][i],
                          valid_ray_geometry=final_geometry["valid_geometry"][i])
        if valid:
            record.update(dict(zip(("col_reprojected_px", "row_reprojected_px"), fit["predicted_pixels"][i])))
            record.update(dict(zip(("delta_col_px", "delta_row_px"), errors[i])))
            record.update(magnitude_2d_px=magnitude[i], variance_col_px2=diagonal[i, 0], variance_row_px2=diagonal[i, 1],
                          normalized_col=normalized[i, 0], normalized_row=normalized[i, 1],
                          normalizable_col=normalizable[i, 0], normalizable_row=normalizable[i, 1])
        rows["residuals"].append(record)
    solution["elapsed_s"] = perf_counter() - start
    return rows


def _json_data(value):
    if isinstance(value, np.generic):
        return _json_data(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_data(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_data(v) for v in value]
    if value is pd.NA:
        return None
    return value


def execution_parameters(plan, options=RUN_OPTIONS, significance=GLOBAL_SIGNIFICANCE):
    adjustment = dict(options)
    adjustment.setdefault("optimality_tolerance_px", DEFAULT_OPTIMALITY_TOLERANCE_PX)
    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    return dict(
        checkpoint_schema=1, plan_version=plan["manifest"]["plan_version"],
        planning_hashes=plan["planning_hashes"], source_inputs=plan["manifest"]["inputs"],
        reconstruction_module_sha256=checkpoint_source_hash(module_path("reconstrucao_telhados"), file_hash(Path(__file__))),
        adjustment=adjustment, significance=significance,
        software=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy_version,
                      sqlite=sqlite3.sqlite_version),
    )


def _initialize_checkpoint(connection, parameters):
    stored = json.dumps(parameters, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("CREATE TABLE IF NOT EXISTS metadata (version INTEGER PRIMARY KEY, parameters TEXT NOT NULL)")
        connection.execute("""CREATE TABLE IF NOT EXISTS outcomes (
            building_id TEXT NOT NULL, vertex_id TEXT NOT NULL, configuration_id TEXT NOT NULL,
            payload BLOB NOT NULL, PRIMARY KEY (building_id, vertex_id, configuration_id)
        )""")
        row = connection.execute("SELECT parameters FROM metadata WHERE version = 1").fetchone()
        if row is None:
            connection.execute("INSERT INTO metadata VALUES (1, ?)", (stored,))
        elif row[0] != stored:
            raise ValueError("Checkpoint incompatível com os hashes, parâmetros ou versão do plano.")


def run_intersection_batch(plan, path, *, options=RUN_OPTIONS, significance=GLOBAL_SIGNIFICANCE,
                           keys=None, batch_size=128, progress=None):
    """Executa as chaves aptas ainda ausentes e confirma um lote à vez no SQLite."""
    parameters = execution_parameters(plan, options, significance)
    ready = list(plan["inventory"].loc[plan["inventory"].planning_status.eq(READY), FIT_KEY]
                 .itertuples(index=False, name=None))
    allowed = set(ready)
    requested = ready if keys is None else list(keys)
    if len(set(requested)) != len(requested) or not set(requested) <= allowed:
        raise ValueError("O lote contém chave duplicada ou fora do conjunto apto da 07C.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    newly_processed = 0
    with closing(sqlite3.connect(path, timeout=60)) as connection:
        _initialize_checkpoint(connection, parameters)
        completed = set(connection.execute("SELECT building_id, vertex_id, configuration_id FROM outcomes"))
        if not completed <= allowed:
            raise ValueError("O checkpoint contém chaves fora do plano apto.")
        for chunk in batched((key for key in requested if key not in completed), batch_size):
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                for key in chunk:
                    assert len(key) == 3
                    if connection.execute("SELECT 1 FROM outcomes WHERE building_id=? AND vertex_id=? AND configuration_id=?", key).fetchone():
                        completed.add(key)
                        continue
                    photos = plan["compositions"][key[-1]]
                    observations = collect_vertex_observations(plan["observation_index"], key[:2], photos)
                    result = process_intersection(plan["exterior"], photos, observations,
                                                  parameters["adjustment"], significance)
                    blob = zlib.compress(json.dumps(_json_data(result), ensure_ascii=False, allow_nan=False).encode())
                    connection.execute("INSERT INTO outcomes VALUES (?, ?, ?, ?)", (*key, blob))
                    newly_processed += 1
                    completed.add(key)
            if progress is not None:
                progress(len(completed), len(ready))
    return dict(newly_processed=newly_processed, committed=len(completed), expected=len(ready))


def read_checkpoint(path, parameters, keys=None):
    """Recupera registros de um checkpoint compatível, com precisão de ponto flutuante completa."""
    rows = {table: [] for table in RESULT_COLUMNS}
    wanted = None if keys is None else set(keys)
    with closing(sqlite3.connect(path, timeout=60)) as connection:
        _initialize_checkpoint(connection, parameters)
        for *key, blob in connection.execute("SELECT * FROM outcomes ORDER BY building_id, vertex_id, configuration_id"):
            if wanted is not None and tuple(key) not in wanted:
                continue
            result = json.loads(zlib.decompress(blob))
            fields = dict(zip(FIT_KEY, key))
            for table, records in result.items():
                rows[table].extend(fields | row for row in records)
    return {table: pd.DataFrame(records, columns=[*FIT_KEY, *RESULT_COLUMNS[table]]) for table, records in rows.items()}


def experimental_keys(plan):
    ready = plan["inventory"].loc[plan["inventory"].planning_status.eq(READY)]
    widest_count = max(map(len, plan["compositions"].values()))
    experimental = ready.loc[ready.building_id.eq("E01") & ready.vertex_id.eq("V01")]
    first = experimental.loc[experimental.n_images.eq(widest_count)]
    cases = [first, ready.loc[ready.n_images.eq(2)], ready.loc[ready.n_images.eq(widest_count // 2)],
             ready.loc[~ready.in_common_sample].sort_values("n_images", ascending=False, kind="stable")]
    return list(dict.fromkeys(tuple(dataset.iloc[0][FIT_KEY]) for dataset in cases if not dataset.empty))


def compare_experimental_07a(plan, tables, options=RUN_OPTIONS):
    """Verifica o vértice de prova quando seus pixels e parâmetros coincidem com os da 07A."""
    directory = plan["root"] / "data" / "processed" / STAGE
    paths = {name: directory / f"07a_experimental_{name}.{suffix}" for name, suffix in (
        ("config", "json"), ("residuals", "csv"), ("iterations", "csv"),
        ("solution_comparison", "csv"), ("covariance", "csv"),
    )}
    if not all(p.is_file() for p in paths.values()):
        return {"status": "unavailable", "reason": "Os produtos experimentais da 07A estão ausentes."}
    historical = json.loads(paths["config"].read_text(encoding="utf-8"))
    vertex = historical["building_id"], historical["vertex_id"]
    images = tuple(historical["image_ids"])
    cid = next((key for key, value in plan["compositions"].items() if value == images), None)
    current = tables["solutions"].set_index(FIT_KEY)
    key = (*vertex, cid)
    if key not in current.index or any(options.get(k) != v for k, v in historical["adjustment"].items()):
        return {"status": "not_comparable", "reason": "Configuração, vértice ou parâmetros diferentes da 07A."}
    observed = collect_vertex_observations(plan["observation_index"], vertex, images)
    previous_residuals = read_table(paths["residuals"], ["image", *PIXELS, "delta_col_px", "delta_row_px"])
    previous_residuals = previous_residuals.set_index("image").loc[list(images)]
    if observed is None or not np.array_equal(observed[PIXELS], previous_residuals[PIXELS]):
        return {"status": "not_comparable", "reason": "As medições do vértice experimental mudaram."}

    estimate = current.loc[key]
    if not estimate.valid_solution or estimate.adjustment_status != historical["convergence_status"]:
        raise AssertionError(f"O ajuste experimental de {key} diverge do estado registrado na 07A.")
    comparison = read_table(paths["solution_comparison"], ["metric", "inicial", "ajustada"]).set_index("metric")
    axes = ["X_m", "Y_m", "Z_m"]
    for side, column in (("initial", "inicial"), ("adjusted", "ajustada")):
        np.testing.assert_allclose(estimate[[f"{side}_{a}_m" for a in AXES]].to_numpy(float),
                                   comparison.loc[axes, column], rtol=0, atol=1e-6)
    history = read_table(paths["iterations"], ["iteration", "objective"]).sort_values("iteration")
    np.testing.assert_allclose([estimate.initial_objective, estimate.final_objective],
                               history.objective.iloc[[0, -1]], rtol=1e-9, atol=1e-9)
    current_residuals = tables["residuals"].set_index([*FIT_KEY, "image"])
    index = [(*key, image) for image in images]
    deltas = ["delta_col_px", "delta_row_px"]
    np.testing.assert_allclose(current_residuals.loc[index, deltas], previous_residuals[deltas], rtol=0, atol=1e-8)

    covariances = tables["covariances"].set_index(FIT_KEY).loc[key]
    previous = read_table(paths["covariance"], ["parameter_row", "parameter_col", "prior_m2", "posterior_m2"])
    previous = previous.set_index(["parameter_row", "parameter_col"])
    for column, current_value in covariances.items():
        kind, pair, _ = column.split("_")
        np.testing.assert_allclose(current_value, previous.loc[tuple(pair.upper()), f"{kind}_m2"],
                                   rtol=1e-7, atol=1e-12)
    return {
        "status": "verified", "building_id": vertex[0], "vertex_id": vertex[1], "configuration_id": cid,
        "tolerances": {"xyz_abs_m": 1e-6, "objective_rel": 1e-9, "residual_abs_px": 1e-8,
                       "covariance_rel": 1e-7, "covariance_abs_m2": 1e-12},
        "sources": {path.relative_to(plan["root"]).as_posix(): file_hash(path) for path in paths.values()},
    }


def assemble_execution(inventory, outcomes):
    """Preserva as linhas planejadas e associa o estado de execução pela chave."""
    solutions = outcomes["solutions"]
    require_keys(solutions, FIT_KEY, "soluções da 07D")
    ready = inventory.planning_status.eq(READY)
    if labels(inventory.loc[ready], FIT_KEY) != labels(solutions, FIT_KEY):
        raise ValueError("O lote ainda não cobre exatamente as chaves aptas do plano.")
    full = inventory.merge(solutions, on=FIT_KEY, how="left", sort=False, validate="one_to_one")
    for name in ("executed", "converged", "valid_solution"):
        full[name] = full[name].eq(True)
    full["execution_status"] = full.execution_status.fillna(full.planning_status)
    full["message"] = full.message.fillna(full.impediment)
    return full


def build_roof_contour(xyz, valid, closed):
    """Usa apenas adjacências originais e mantém Z integralmente em WKT."""
    xyz = np.asarray(xyz, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if xyz.shape != (len(valid), 3) or not np.isfinite(xyz[valid]).all():
        raise ValueError("Coordenadas válidas do contorno precisam ser XYZ finitos e ordenados.")
    n = len(xyz)
    complete = bool(closed and n >= 3 and valid.all())
    edges = [(i, i + 1) for i in range(n - 1)]
    if closed and n >= 3:
        edges.append((n - 1, 0))
    edges = [(i, j) for i, j in edges if valid[i] and valid[j]]
    if complete:
        geometry = LineString(np.vstack((xyz, xyz[0])))
    elif edges:
        geometry = MultiLineString([xyz[[i, j]] for i, j in edges])
    else:
        geometry = None
    n_valid = int(valid.sum())
    connected = {i for edge in edges for i in edge}
    stats = dict(
        contour_status="complete" if complete else "incomplete" if n_valid else "unavailable",
        closed_contour=complete, segment_count=len(edges), isolated_vertex_count=n_valid - len(connected),
        geometry_wkt=to_wkt(geometry, rounding_precision=-1, output_dimension=3) if geometry is not None else None,
        simple_xy=bool(geometry.is_simple) if geometry is not None else None,
    )
    if n_valid:
        used = xyz[valid]
        span = np.ptp(used, axis=0)
        stats.update(extent_x_m=span[0], extent_y_m=span[1], z_range_m=span[2],
                     z_min_m=used[:, 2].min(), z_max_m=used[:, 2].max(), z_mean_m=used[:, 2].mean())
    if edges:
        a, b = np.asarray(edges).T
        delta = xyz[b] - xyz[a]
        lengths_xy = np.linalg.norm(delta[:, :2], axis=1)
        lengths_3d = np.linalg.norm(delta, axis=1)
        tolerance = 32 * np.finfo(float).eps * max(1.0, float(np.abs(xyz[valid]).max()))
        stats.update(zero_length_edges_3d=int((lengths_3d <= tolerance).sum()),
                     zero_length_edges_xy=int((lengths_xy <= tolerance).sum()))
        if complete:
            polygon = Polygon(xyz[:, :2])
            stats.update(horizontal_perimeter_m=lengths_xy.sum(), edge_length_3d_m=lengths_3d.sum(),
                         valid_polygon_xy=bool(polygon.is_valid),
                         projected_area_m2=polygon.area if polygon.is_valid else np.nan)
    return stats


def build_roof_contours(execution, vertices, approved):
    """Agrupa por edificação e configuração e conserva o inventário de vértices."""
    closed = approved.set_index("building_id").contorno_concluido.to_dict()
    order = {bid: tuple(group.sort_values("ordem").vertex_id) for bid, group in vertices.groupby("building_id")}
    ordered = execution.sort_values(["building_id", "configuration_id", "vertex_order"])
    vertex_columns = [
        *FIT_KEY, "vertex_order", "n_images", "experiment_id", "images_required", "in_common_sample",
        "in_extended_sample", "shared_with_sfm", "planning_status", "execution_status",
        "complete_availability", "executed", "converged", "valid_solution", *XYZ,
    ]
    all_roof_vertices = ordered[vertex_columns].reset_index(drop=True)
    contour_rows = []
    for (bid, cid), group in all_roof_vertices.groupby(CONTOUR_KEY, sort=False):
        if tuple(group.vertex_id) != order[bid]:
            raise ValueError(f"A ordem ou o inventário dos vértices diverge em {(bid, cid)}.")
        first = group.iloc[0]
        valid = group.valid_solution.to_numpy(bool)
        is_closed = bool(closed[bid] and vertices.loc[vertices.building_id.eq(bid), "contorno_concluido"].all())
        stats = build_roof_contour(group[XYZ].to_numpy(float), valid, is_closed)
        record = dict(
            building_id=bid, configuration_id=cid, experiment_id=first.experiment_id, n_images=first.n_images,
            images_required=first.images_required, source_contour_closed=is_closed,
            expected_vertices=len(group), available_vertices=int(group.complete_availability.sum()),
            executed_vertices=int(group.executed.sum()), converged_vertices=int(group.converged.sum()),
            valid_vertices=int(valid.sum()), failed_vertices=int((group.executed & ~group.valid_solution).sum()),
            reconstructed_vertex_fraction=float(valid.mean()),
            absent_vertices=" ".join(group.loc[~group.complete_availability, "vertex_id"]),
            invalid_vertices=" ".join(group.loc[group.complete_availability & ~group.valid_solution, "vertex_id"]),
        ) | stats
        contour_rows.append(record)
    return all_roof_vertices, pd.DataFrame(contour_rows)


def build_reference_solutions(references, execution, covariance):
    """Recupera somente as referências autorizadas pela 07C, sem substituições."""
    fields = [*FIT_KEY, "execution_status", "adjustment_status", "valid_solution", *XYZ, *SIGMAS,
              "rmse_2d_px", "max_residual_px", "degrees_of_freedom", "variance_factor"]
    estimates = execution[fields].merge(covariance, on=FIT_KEY, how="left", validate="one_to_one")
    estimates = estimates.rename(columns={"configuration_id": "reference_configuration_id"})
    keys = [*VERTEX_KEY, "reference_configuration_id"]
    table = references.merge(estimates, on=keys, how="left", validate="one_to_one")
    table["reference_valid"] = table.valid_solution.eq(True)
    table["reference_status"] = table.execution_status.fillna("insufficient_rays")
    return table.drop(columns=["valid_solution", "execution_status"]).sort_values(
        ["building_id", "vertex_order"], ignore_index=True,
    )


def mark_execution(state_path, metadata, status, committed, current=False, **details):
    """Publish the state of a 07D execution or checkpoint."""
    save_json(
        dict(
            execution_status=status,
            products_current=current,
            committed=committed,
            **metadata,
            **details,
        ),
        state_path,
    )


def on_progress(committed, expected, *, state_path, metadata, progress_display):
    """Update the checkpoint progress record and the notebook display."""
    from IPython.display import Markdown

    mark_execution(state_path, metadata, "processing", committed)
    progress_display.update(
        Markdown(f"**Lote 07D** · {committed:,} / {expected:,} chaves no checkpoint.")
    )


def operation_counts(data):
    """Summarize planned, executed and valid intersections."""
    planned = len(data)
    executed = int(data.executed.sum())
    converged = int(data.converged.sum())
    valid = int(data.valid_solution.sum())
    return dict(
        configuration_count=data.configuration_id.nunique(),
        planned_intersections=planned,
        available_intersections=int(data.complete_availability.sum()),
        eligible_intersections=int(data.planning_status.eq(READY).sum()),
        missing_observation_intersections=int(data.planning_status.eq(MISSING).sum()),
        geometry_blocked_intersections=int(
            (data.complete_availability & data.planning_status.ne(READY)).sum()
        ),
        executed_intersections=executed,
        converged_intersections=converged,
        valid_intersections=valid,
        failed_intersections=int((data.executed & ~data.valid_solution).sum()),
        convergence_rate=converged / executed if executed else np.nan,
        valid_solution_rate=valid / planned if planned else np.nan,
        fit_elapsed_s=data.loc[data.executed, "elapsed_s"].sum(),
        mean_elapsed_s=data.loc[data.executed, "elapsed_s"].mean(),
    )
