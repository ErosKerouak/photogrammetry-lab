"""Model the displacement along a roof reference ray using its approved terrain and mosaic."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import rasterio
import shapely
from shapely import LineString, Point

from .armazenamento import locked_update, read_json
from .catalogo_produtos import MDT_LINKS, ProductCatalog, _check_reference
from .comparacao_planimetrica import comparison_table, load_current_comparison, planimetric_catalog_entry
from .consolidacao_digitalizacao import load_current_consolidation, scientific_table, verify_consolidation
from .etapa_09a import _write_pointer
from .filtragem_nuvens import _artifact, _publish_artifact
from .fotogrametria import CAM, ground_to_pixels, load_eop, orientation
from .interpolacao_terreno import bilinear_at_centers
from .intersecao_raio_mdt import BilinearTerrain, TOLERANCES as RAY_TOLERANCES, validate_intersection
from .metricas_comparacao import CASE_KEY, POINT_I, POINT_O, SAMPLES, STRATEGIES, TOLERANCES, VERTEX_KEY
from .metricas_relevo import (
    ALL_SAMPLES, ANGLE_AGREEMENT_DEG, KEY, MODEL_SAMPLES, POINT_PLANE, POINT_T, ROOF_KEY, VECTOR_ZERO_M,
    add_vector_diagnostics, aggregate_metrics, attach_model_samples, contour_displacement, edge_displacement,
)
from .mosaicos import HORIZON_TOLERANCE_METRES, LocalGrid
from .ortorretificacao import PRODUCTS, read_terrain
from .paths import ProjectPaths, module_path
from .propostas_digitalizacao import MosaicAudit, ProposalSettings, REPROJECTION_ATOL_PX, _load_selection, _terrain_evidence
from .proveniencia_armazenamento import source_matches
from .reconstrucao_telhados import require_keys
from .revisao_classificacao import _reference
from .vetores_digitalizacao import export_geopackage, ogr_version

STAGE = Path("12_comparacao/relief")
RUN_STAGE = "12b_relief_displacement"
NOTEBOOK = "code/12b-analise_deslocamento_relevo.ipynb"
GPKG = "deslocamento_relevo.gpkg"
TABLES = (
    "inventario_modelagem", "intersecoes_previstas", "deslocamento_relevo", "metricas_deslocamento",
    "comparacao_modelos", "diagnosticos_arestas", "diagnosticos_contornos", "diagnosticos_observacoes_originais",
    "diagnostico_e04", "resumo_costuras", "correlacoes_descritivas", "resumo_observacoes_originais",
)
PRODUCTS_12B = {name: f"{name}.csv" for name in TABLES} | {"geopackage": GPKG, "manifest": "manifest.json"}
MAIN, EXTENDED, _ = STRATEGIES
BEFORE, AT_REFERENCE, AFTER = "before_reference", "at_reference", "after_reference"
SUPPORT = ("support_distance_m", "support_max_edge_m", "support_triangle_area_m2")
TERRAIN_FIELDS = ("mdt_z_m", "mdt_valid", "mdt_native_valid", "mdt_hull", "mdt_direct", "mdt_main", "mdt_context", *SUPPORT)
ROOT_FIELDS = ("mosaic_image", "mosaic_valid", "individual_valid", "compatible", "coverage_state", "seam_distance_m",
               "near_seamline", "near_invalid_coverage", "mosaic_view_angle_deg")
STATE_FIELDS = (
    "model_state", "ray_state", "ray_traced", "forward_root_count", "backward_root_count", "compatible_root_count",
    "incompatible_root_count", "individual_root_count", "valid_geometric_prediction", "has_compatible_root",
    "only_incompatible_individual", "ambiguous_prediction", "model_eligible", "plane_available",
)
NUMERICS = dict(ray=RAY_TOLERANCES, component_m=TOLERANCES["coordinates_m"], quadratic=TOLERANCES["identity"],
                horizon_m=HORIZON_TOLERANCE_METRES, source_reprojection_px=REPROJECTION_ATOL_PX,
                zero_vector_m=VECTOR_ZERO_M, direction_agreement_deg=ANGLE_AGREEMENT_DEG)


@dataclass(frozen=True)
class ReliefInputs:
    paths: ProjectPaths
    comparison: object
    sources: dict
    versions: dict
    tables: dict
    orthophotos: dict
    exterior: pd.DataFrame
    settings: ProposalSettings


def _read_csv(paths, ref):
    return pd.read_csv(_check_reference(paths, ref), float_precision="round_trip")


def _frame_matches(a, b, keys, fields):
    pd.testing.assert_frame_equal(a.set_index(keys)[fields].sort_index(), b.set_index(keys)[fields].sort_index(),
                                  check_dtype=False, check_exact=True)


def _grid(spec):
    grid = LocalGrid(tuple(spec["bounds"]), spec["resolution_metres"], tuple(spec["origin"]))
    if grid.record() != spec:
        raise ValueError("O contrato da grade diverge do produto publicado.")
    return grid


def validate_configuration(row, binding, ortho, authority, exterior):
    """Bind the original camera and the exact 09C and 10 raster lineage to one 12A configuration."""
    request = ortho.manifest["request"]
    method = request["method"]
    images = json.loads(row["official_images"])
    original_eops = exterior.loc[images].to_dict("index")
    if (request["experiment_id"] != row["experiment"] or request["source"] != binding["mdt"]
            or request["authority"] != authority or request["fixed_eops"] != original_eops or method["camera"] != asdict(CAM)
            or ortho.id != row["orthophoto_id"] or Path(binding["mdt"]["mdt_manifest"]["path"]).parent.name != row["mdt_id"]
            or row["ortho_configuration_id"] != binding["configuration"]["configuration_id"]
            or len(images) != row["n_photos"] or images != binding["configuration"]["images"]
            or set(images) != set(request["photographs"]) or set(images) != set(binding["photographs"])
            or method["grid"]["resolution_metres"] != row["resolution_m"]):
        raise ValueError(f"MDT, ortofoto, composição ou POE incompatível em {row['experiment']}.")
    return _grid(method["grid"])


def load_relief_inputs(root=None):
    """Audit the verified 12A rows, approved raster sets and 11A observation lineage."""
    paths = ProjectPaths(root)
    comparison = load_current_comparison(paths.root)
    consolidation = load_current_consolidation(paths.root)
    if comparison.manifest["request"]["sources"]["digitization"] != _reference(paths, consolidation.path):
        raise ValueError("A 12A não pertence à consolidação vigente.")
    verify_consolidation(paths.root, consolidation, rasters=True)
    lineage = consolidation.manifest["request"]["sources"]
    files = dict(lineage["authority"])
    ortho_catalog, rasters = {}, {}
    exterior = load_eop(_check_reference(paths, files["eop"]).parent)
    calibration = read_json(_check_reference(paths, files["camera_08b"]))
    if (calibration["original_calibration"] != asdict(CAM) or calibration["projection_mode"] != "direct"
            or not calibration["eop_fixed"] or not calibration["iop_fixed"]):
        raise ValueError("As autoridades do projeto divergem da calibração ou dos POEs da modelagem.")
    configs = comparison_table(comparison, "configuracoes")
    require_keys(configs, ["experiment"], "configurações 12A")
    if set(configs.experiment) != set(lineage["configurations"]):
        raise ValueError("As configurações da 11C e da 12A divergem.")
    for row in configs.to_dict("records"):
        name = row["experiment"]
        binding = lineage["configurations"][name]
        ortho = _artifact(_check_reference(paths, binding["orthophoto"]).parent, verify=False)
        grid = validate_configuration(row, binding, ortho, lineage["authority"], exterior)
        for module in ("fotogrametria", "interpolacao_terreno", "mosaicos"):
            path = module_path(module)
            current = _reference(paths, paths.path(path, strict=True))["sha256"]
            if not source_matches(path, ortho.manifest["request"]["method"]["code"][f"{module}.py"], current):
                raise ValueError(f"A geometria da ortorretificação e o código de {module} divergem.")
        inputs = binding["orthophoto_products"]
        needed = {*PRODUCTS.values(), *(f"{image}/ortoimagem.tif" for image in binding["photographs"])}
        expected = ortho.manifest["products"]
        if not needed <= inputs.keys() or any(
            {k: inputs[file][k] for k in ("bytes", "sha256")} != expected[file]
            or inputs[file]["path"] != paths.relative(ortho.directory / file) for file in needed
        ):
            raise ValueError(f"Contrato dos rasters de ortorretificação incompatível em {name}.")
        ortho_catalog[name] = (ortho, grid, binding["mdt"])
        rasters.update({ref["path"]: ref for ref in (*inputs.values(), *(binding["mdt"][k] for k in MDT_LINKS))})

    proposal = lineage["proposals"]
    batch = _artifact(_check_reference(paths, proposal["manifest"]).parent)
    request = batch.manifest["request"]
    original_settings = request["settings"]
    settings = ProposalSettings(**original_settings)
    if request["geometry"]["camera"] != asdict(CAM) or request["geometry"]["authority"] != lineage["authority"]:
        raise ValueError("As propostas 11A usam outras autoridades fotogramétricas.")
    for ref in proposal["cases"].values():
        case = read_json(_check_reference(paths, ref))["request"]
        binding = lineage["configurations"][case["experiment"]]
        if case["orthophoto"] != binding["orthophoto"] or case["terrain"] != binding["mdt"]:
            raise ValueError(f"A proposta e a ortofoto vigente divergem em {case['experiment']}/{case['building_id']}.")

    _, observations, _, selection = _load_selection(paths, tuple(exterior.index))
    if selection != lineage["selection"]:
        raise ValueError("As observações originais divergem das revisadas na 11C.")
    photos = pd.DataFrame([row for group in observations.values() for row in group])
    require_keys(photos, [*VERTEX_KEY, "image"], "observações originais")
    files.update(confirmed=selection["confirmed"], proposals=proposal["manifest"],
                 candidates=proposal["tables"]["candidatos.csv"], offered=proposal["tables"]["propostas.csv"],
                 building_terrain=lineage["approvals"]["mdt"]["building_metrics"],
                 building_ortho=lineage["approvals"]["ortho"]["coverage"])
    tables = {key: comparison_table(comparison, key) for key in (
        "inventario_comparacoes", "discrepancias_vertices", "metricas_contornos", "discrepancias_arestas",
    )}
    final = scientific_table(consolidation, "vertices")
    require_keys(final, CASE_KEY, "digitalizações definitivas")
    rows = tables["discrepancias_vertices"]
    definitive = final.rename(columns={"x_m": "x_o_m", "y_m": "y_o_m", "status": "digitization_status"})
    unique_fields = [*POINT_O, "radiometric_image", "orthophoto_id", "mdt_id", "mdt_z_aux_m", "vertex_order", "digitization_status"]
    unique = rows[CASE_KEY + unique_fields].drop_duplicates()
    _frame_matches(unique, definitive.merge(unique[CASE_KEY], on=CASE_KEY, validate="one_to_one"), CASE_KEY, unique_fields)
    candidates, offered = (_read_csv(paths, files[k]) for k in ("candidates", "offered"))
    require_keys(candidates, ["candidate_id"], "candidatos 11A")
    require_keys(offered, CASE_KEY, "propostas 11A")
    tables.update(configurations=configs, final=definitive, observations=photos, candidates=candidates, offered=offered,
                  edges_11c=scientific_table(consolidation, "arestas"),
                  terrain_context=_read_csv(paths, files["building_terrain"]), ortho_context=_read_csv(paths, files["building_ortho"]))
    sources = dict(comparison=_reference(paths, comparison.path), digitization=_reference(paths, consolidation.path),
                   files=files, rasters=rasters,
                   configurations={name: dict(orthophoto=spec["orthophoto"], mdt=spec["mdt"]["mdt_manifest"])
                                   for name, spec in lineage["configurations"].items()})
    versions = comparison.manifest["request"]["versions"] | dict(comparison_12a=comparison.id, proposals_11a=batch.id)
    return ReliefInputs(paths, comparison, sources, versions, tables, ortho_catalog, exterior, settings)


def horizontal_prediction(reference, direction, ground_z):
    """Project onto the local horizontal plane, preserving signed height and direction."""
    reference, direction = np.asarray(reference, dtype=np.float64), np.asarray(direction, dtype=np.float64)
    if not np.isfinite(ground_z) or direction[2] >= 0:
        return None
    height = reference[2] - ground_z
    position = reference[:2] - height / direction[2] * direction[:2]
    length = float(np.linalg.norm(reference[:2] - position))
    tangent = float(np.linalg.norm(direction[:2]) / -direction[2])
    np.testing.assert_allclose(length, abs(height) * tangent, atol=TOLERANCES["coordinates_m"], rtol=0)
    return position


def trace_ray(terrain, center, direction):
    """Preserve backward intersections separately when the elevation bounds allow them."""
    forward = terrain.intersect(center, direction)
    below_camera = terrain.elevations is None or (direction[2] < 0 and center[2] > terrain.elevations[1])
    return forward, None if below_camera else terrain.intersect(center, -direction)


def select_prediction(roots, ray_state):
    """Select the sole forward mosaic-compatible root without consulting the digitization."""
    compatible = [row for row in roots if row["forward"] and row["compatible"]]
    if ray_state == "coincident" or len(compatible) > 1:
        return None, "ambiguous"
    if len(compatible) == 1:
        return compatible[0]["root_id"], "selected"
    if any(row["forward"] for row in roots):
        individual = [row for row in roots if row["forward"] and row["individual_valid"]]
        state = "radiometric_mismatch" if any(row["mosaic_valid"] for row in individual) else "invalid_mosaic_coverage"
        return None, state if individual else "invalid_individual_coverage"
    if any(not row["forward"] for row in roots):
        return None, "behind_camera_only"
    return None, ray_state


def _terrain_at(terrain, flags, support, xy, *, z=None):
    if z is None:
        z = float(bilinear_at_centers(terrain.values, terrain.grid, np.asarray(xy).reshape(1, 2))[0])
    try:
        row, col = terrain.grid.pixel(*xy)
    except ValueError:
        return dict.fromkeys(TERRAIN_FIELDS)
    return _terrain_evidence(terrain, flags, support, *xy) | dict(
        mdt_z_m=z if np.isfinite(z) else None, mdt_valid=bool(np.isfinite(z)),
        mdt_native_valid=bool(flags["valid"][row, col]), mdt_main=bool(flags["main"][row, col]),
    )


def _prefixed(prefix, fields):
    return {f"{prefix}_{key}": value for key, value in fields.items()}


def _ray_from_reference(reference, exterior, image):
    center, rotation = orientation(exterior, image)
    delta = reference - center
    t_i = float(np.linalg.norm(delta))
    if not np.isfinite(t_i) or t_i <= HORIZON_TOLERANCE_METRES:
        return center, None, t_i, None, "undefined_direction"
    direction = delta / t_i
    if (rotation @ delta)[2] >= -HORIZON_TOLERANCE_METRES:
        return center, direction, t_i, None, "reference_behind_sensor"
    reprojection, visible = ground_to_pixels(exterior, image, reference, mode="direct", lens=True)
    if not visible[0]:
        return center, direction, t_i, reprojection[0], "reference_outside_photo"
    return center, direction, t_i, reprojection[0], "ready" if direction[2] < 0 else "non_descending_ray"


def _geometric_roots(image, reference, center, direction, t_i, reprojection, runtime, exterior):
    terrain, flags, support, audit = runtime
    forward, backward = trace_ray(terrain, center, direction)
    roots = []
    for is_forward, solution in ((True, forward), (False, backward)):
        if solution is None:
            continue
        for index, hit in enumerate(solution.hits, 1):
            t = hit.distance_m if is_forward else -hit.distance_m
            x, y, z = hit.xyz
            h_t = reference[2] - z
            length = float(np.linalg.norm(reference[:2] - [x, y]))
            tangent = float(np.linalg.norm(direction[:2]) / -direction[2])
            np.testing.assert_allclose(length, abs(h_t) * tangent, atol=RAY_TOLERANCES["duplicate_distance_m"], rtol=0)
            diff = t - t_i
            relative = (AT_REFERENCE if abs(diff) <= RAY_TOLERANCES["duplicate_distance_m"]
                        else AFTER if diff > 0 else BEFORE)
            sample = audit.sample(image, x, y)
            reprojection_error = np.nan
            if is_forward:
                pixels, visible = ground_to_pixels(exterior, image, hit.xyz, mode="direct", lens=True)
                reprojection_error = float(np.linalg.norm(pixels[0] - reprojection))
                if not visible[0] or reprojection_error > REPROJECTION_ATOL_PX:
                    raise ValueError("A interseção diverge do pixel de referência reprojetado na fotografia.")
            roots.append(dict(
                root_id=f"{'forward' if is_forward else 'backward'}_{index}", forward=is_forward, t_m=t,
                t_i_m=t_i, relative_to_reference=relative, t_minus_t_i_m=diff,
                x_t_m=x, y_t_m=y, z_t_m=z, h_t_m=h_t, predicted_magnitude_m=length,
                ray_terrain_z_m=hit.terrain_z_m, vertical_residual_m=hit.vertical_residual_m,
                reprojection_consistency_px=reprojection_error,
            ) | {key: sample.get(key) for key in ROOT_FIELDS} |
                _prefixed("t", _terrain_at(terrain, flags, support, (x, y), z=hit.terrain_z_m)))
    details = dict(ray_state=forward.state, valid_intervals=forward.valid_intervals,
                   nodata_intervals=forward.nodata_intervals, coincident_intervals=json.dumps(forward.coincident_intervals),
                   backward_state=backward.state if backward is not None else "outside_elevation_range",
                   backward_nodata_intervals=backward.nodata_intervals if backward is not None else 0,
                   backward_coincident_intervals=json.dumps([[-hi, -lo] for lo, hi in backward.coincident_intervals]
                                                            if backward is not None else []))
    return details, roots


def model_reference(reference, image, runtime, exterior):
    """Model an XYZ reference for one source photograph, independent of its digitized XY."""
    terrain, flags, support, audit = runtime
    center, direction, t_i, reprojection, state = _ray_from_reference(reference, exterior, image)
    terrain_i = _terrain_at(terrain, flags, support, reference[:2])
    z_i = terrain_i["mdt_z_m"]
    h_i = reference[2] - z_i if z_i is not None else np.nan
    pixels = reprojection if reprojection is not None else [np.nan] * 2
    camera_fields = dict(zip(("camera_x_m", "camera_y_m", "camera_z_m"), center, strict=True))
    ray_fields = dict(zip(("ray_vx", "ray_vy", "ray_vz"), direction if direction is not None else [np.nan]*3, strict=True))
    data = camera_fields | ray_fields | _prefixed("i", terrain_i) | dict(
        t_i_m=t_i, reference_projection_state=state, reference_col_px=pixels[0], reference_row_px=pixels[1], h_i_m=h_i,
        ray_tan_theta=np.nan, ray_theta_deg=np.nan, ray_traced=state == "ready", x_plane_m=np.nan, y_plane_m=np.nan,
        plane_available=False, plane_mosaic_compatible=False, plane_mosaic_image=None, plane_coverage_state=None,
        plane_magnitude_m=np.nan, ray_state=state, valid_intervals=0, nodata_intervals=0, coincident_intervals="[]",
        backward_state="not_traced", backward_nodata_intervals=0, backward_coincident_intervals="[]",
    )
    roots = []
    if state == "ready":
        theta = float(np.arctan2(np.linalg.norm(direction[:2]), -direction[2]))
        data.update(ray_tan_theta=np.tan(theta), ray_theta_deg=np.degrees(theta))
        if z_i is not None:
            xy = horizontal_prediction(reference, direction, z_i)
            sample = audit.sample(image, *xy)
            data.update(x_plane_m=xy[0], y_plane_m=xy[1], plane_available=True,
                        plane_mosaic_compatible=sample["compatible"], plane_mosaic_image=sample.get("mosaic_image"),
                        plane_coverage_state=sample["coverage_state"], plane_magnitude_m=float(np.linalg.norm(reference[:2]-xy)))
        solutions, roots = _geometric_roots(image, reference, center, direction, t_i, reprojection, runtime, exterior)
        data |= solutions
    selected, state = select_prediction(roots, data["ray_state"])
    forward = [root for root in roots if root["forward"]]
    compatible = [root for root in forward if root["compatible"]]
    incompatible = [root for root in forward if root["individual_valid"] and root["coverage_state"] == "source_mismatch"]
    data |= dict(
        forward_root_count=len(forward), backward_root_count=len(roots) - len(forward), selected_root_id=selected,
        compatible_root_count=len(compatible), incompatible_root_count=len(incompatible),
        individual_root_count=sum(root["individual_valid"] for root in forward),
        valid_geometric_prediction=bool(forward) or data["ray_state"] == "coincident",
        has_compatible_root=bool(compatible), ambiguous_prediction=state == "ambiguous", model_state=state,
        only_incompatible_individual=bool(incompatible) and not compatible, model_eligible=selected is not None,
        **dict.fromkeys([*POINT_T, "h_t_m", "t_m", "t_minus_t_i_m", "relative_to_reference", "predicted_magnitude_m"]),
    ) | dict.fromkeys(f"t_{key}" for key in (*TERRAIN_FIELDS, *ROOT_FIELDS))
    for root in roots:
        root.update(is_selected=root["root_id"] == selected, ambiguous_prediction=state == "ambiguous",
                    forward_ray_state=data["ray_state"])
        if root["is_selected"]:
            data.update({key: root[key] for key in (*POINT_T, "h_t_m", "t_m", "t_minus_t_i_m", "relative_to_reference",
                         "predicted_magnitude_m", *(f"t_{key}" for key in TERRAIN_FIELDS))})
            data.update(_prefixed("t", {key: root[key] for key in ROOT_FIELDS}))
    return data, roots


def _observation_diagnostic(row, observation, candidate, link):
    """Relate observed, reprojected, proposed and definitive coordinates on the same photograph."""
    result = {k: row[k] for k in [*KEY, "radiometric_image", "digitization_status", "model_state", "model_eligible",
                                 "reference_col_px", "reference_row_px", *POINT_I, *POINT_O, *POINT_T, "rmse_2d_px",
                                 "stochastic_test_status"]}
    result.update(confirmed_original=observation is not None, observation_id=None, observation_origin=None,
                  observation_status=None, original_col_px=np.nan, original_row_px=np.nan, reprojection_dx_px=np.nan,
                  reprojection_dy_px=np.nan, reprojection_magnitude_px=np.nan, matching_proposal_id=None, proposal_link=link,
                  x_a_m=np.nan, y_a_m=np.nan, proposal_to_prediction_x_m=np.nan, proposal_to_prediction_y_m=np.nan,
                  proposal_to_prediction_m=np.nan, digitization_to_proposal_x_m=np.nan, digitization_to_proposal_y_m=np.nan,
                  digitization_to_proposal_m=np.nan, proposal_identity_verified=False)
    if observation is not None:
        dx, dy = (row["reference_col_px"] - observation["col_obs"], row["reference_row_px"] - observation["row_obs"])
        result.update(observation_id=observation["observation_id"], observation_origin=observation["origem"],
                      observation_status=observation["status"], original_col_px=observation["col_obs"],
                      original_row_px=observation["row_obs"], reprojection_dx_px=dx, reprojection_dy_px=dy,
                      reprojection_magnitude_px=np.hypot(dx, dy))
    if candidate:
        xa, ya = candidate["x_ortho_m"], candidate["y_ortho_m"]
        dx, dy = xa - row["x_o_m"], ya - row["y_o_m"]
        result.update(matching_proposal_id=candidate["candidate_id"], x_a_m=xa, y_a_m=ya,
                      digitization_to_proposal_x_m=dx, digitization_to_proposal_y_m=dy, digitization_to_proposal_m=np.hypot(dx, dy))
        if row["model_eligible"]:
            drx, dry = row["x_t_m"] - xa, row["y_t_m"] - ya
            np.testing.assert_allclose([drx+dx, dry+dy], [row["x_t_m"]-row["x_o_m"], row["y_t_m"]-row["y_o_m"]],
                                       atol=TOLERANCES["coordinates_m"], rtol=0)
            result.update(proposal_to_prediction_x_m=drx, proposal_to_prediction_y_m=dry,
                          proposal_to_prediction_m=np.hypot(drx, dry), proposal_identity_verified=True)
    result["orthophoto_residual_m"] = (np.hypot(row["x_t_m"]-row["x_o_m"], row["y_t_m"]-row["y_o_m"])
                                         if row["model_eligible"] else np.nan)
    return result


def _proposal_for(row, candidate_lookup, offered, observation):
    """Use the candidate recorded in the decision, or the original principal for that source image."""
    if observation is None:
        return None, "original_observation_unavailable"
    key = tuple(row[field] for field in CASE_KEY)
    for source, cid in (("selected_11b", row["candidate_id"]), ("principal_11a", offered[key]["main_candidate_id"])):
        if pd.isna(cid):
            continue
        match = candidate_lookup[cid]
        if tuple(match[field] for field in CASE_KEY) != key:
            raise ValueError(f"Proposta de outra chave de vértice em {key}.")
        if match["image"] != row["radiometric_image"]:
            continue
        if (match["observation_id"] != observation["observation_id"] or not match["compatible"]
                or match["orthophoto_id"] != row["orthophoto_id"] or match["mdt_id"] != row["mdt_id"]):
            raise ValueError(f"Proposta incompatível com a versão ou a observação original em {key}.")
        return match | {"candidate_id": cid}, source
    return None, "matching_proposal_unavailable"


def _not_traced(reason):
    """Keep absent result fields explicit when the source pixel cannot be verified."""
    fields = [*POINT_T, *POINT_PLANE, "h_t_m", "h_i_m", "reference_col_px", "reference_row_px",
              "ray_theta_deg", "ray_tan_theta", "relative_to_reference", "t_minus_t_i_m",
              *(f"{where}_{key}" for where in ("i", "t") for key in TERRAIN_FIELDS),
              *(f"t_{key}" for key in ROOT_FIELDS)]
    return dict.fromkeys(fields, np.nan) | dict(
        model_state=reason, ray_state="not_traced", ray_traced=False, plane_available=False,
        forward_root_count=0, backward_root_count=0, compatible_root_count=0, incompatible_root_count=0,
        individual_root_count=0, valid_geometric_prediction=False, has_compatible_root=False,
        only_incompatible_individual=False, ambiguous_prediction=False, model_eligible=False,
    )


def _process_predictions(inputs):
    """Read one terrain and raster set at a time, caching only identical model rays."""
    paths, tables = inputs.paths, inputs.tables
    observations = tables["observations"].set_index([*VERTEX_KEY, "image"]).to_dict("index")
    candidates = tables["candidates"].set_index("candidate_id").to_dict("index")
    offered = tables["offered"].set_index(CASE_KEY).to_dict("index")
    rows, roots, originals, unique_rays = [], [], [], 0
    for name, group in tables["discrepancias_vertices"].groupby("experiment", sort=False):
        ortho, grid, source = inputs.orthophotos[name]
        terrain_grid, values, flags = read_terrain(paths, source, grid.origin)
        if terrain_grid != _grid(ortho.manifest["request"]["method"]["terrain_grid"]):
            raise ValueError(f"Grade do MDT distinta da usada na ortorretificação em {name}.")
        terrain = BilinearTerrain(terrain_grid, values)
        evidence, cached = {}, {}
        with ExitStack() as stack:
            support = stack.enter_context(rasterio.open(_check_reference(paths, source["mdt_support"])))
            if LocalGrid.from_dataset(support, terrain_grid.origin) != terrain_grid or support.count != len(SUPPORT):
                raise ValueError(f"Grade das bandas de suporte incompatível em {name}.")
            audit = MosaicAudit(stack, ortho, grid, inputs.settings)
            for row in group.to_dict("records"):
                i = np.array([row[k] for k in POINT_I], dtype=np.float64)
                observed = [row[k] for k in POINT_O]
                image = row["radiometric_image"]
                sampling_key = (image, *observed)
                association = {k: row[k] for k in KEY} | dict(radiometric_image=image)
                if sampling_key not in evidence:
                    sample = audit.sample(image, *observed) if image in audit.code_by_image else {}
                    measured = _terrain_at(terrain, flags, support, observed)
                    evidence[sampling_key] = sample, measured
                sample, measured = evidence[sampling_key]
                radiometry_ok = bool(sample.get("compatible"))
                if radiometry_ok:
                    np.testing.assert_allclose(sample["mosaic_view_angle_deg"], row["view_angle_deg"], rtol=0, atol=1e-6)
                    z = measured["mdt_z_m"] if measured["mdt_z_m"] is not None else np.nan
                    np.testing.assert_allclose(z, row["mdt_z_aux_m"], rtol=0, atol=TOLERANCES["coordinates_m"], equal_nan=True)
                    ray_key = (image, *i)
                    if ray_key not in cached:
                        cached[ray_key] = model_reference(i, image, (terrain, flags, support, audit), inputs.exterior)
                    model, hits = cached[ray_key]
                    roots.extend(association | hit for hit in hits)
                else:
                    model = _not_traced("observed_provenance_mismatch")
                h_o = i[2] - measured["mdt_z_m"] if measured["mdt_z_m"] is not None else np.nan
                output = row | model | _prefixed("o", measured) | dict(
                    observed_source_verified=radiometry_ok, observed_mosaic_image=sample.get("mosaic_image"), h_o_m=h_o,
                )
                rows.append(output)
                original = observations.get((row["building_id"], row["vertex_id"], image))
                candidate, link = _proposal_for(row, candidates, offered, original)
                originals.append(_observation_diagnostic(output, original, candidate, link))
        unique_rays += sum(model["ray_traced"] for model, _ in cached.values())
    columns = [*KEY, "radiometric_image", "root_id", "forward", "t_m", "t_i_m", "relative_to_reference", "t_minus_t_i_m",
               *POINT_T, "h_t_m", "predicted_magnitude_m", "ray_terrain_z_m", "vertical_residual_m", "reprojection_consistency_px",
               *ROOT_FIELDS, *(f"t_{key}" for key in TERRAIN_FIELDS), "is_selected", "ambiguous_prediction", "forward_ray_state"]
    return pd.DataFrame(rows), pd.DataFrame(roots, columns=columns), pd.DataFrame(originals), unique_rays


def _inventory(tables, individual):
    source = tables["inventario_comparacoes"]
    final = tables["final"]
    context = final[CASE_KEY + ["radiometric_image", "x_o_m", "y_o_m"]]
    cases = source.merge(context, on=CASE_KEY, how="left", validate="many_to_one")
    cols = [*KEY, *STATE_FIELDS, "observed_source_verified", *MODEL_SAMPLES, "selected_root_id", "coincident_intervals",
            "backward_state", "backward_coincident_intervals", "valid_intervals", "nodata_intervals"]
    for key in cols:
        if key not in individual:
            individual[key] = np.nan
    merged = cases.merge(individual[cols], on=KEY, how="left", validate="one_to_one")
    merged.loc[~merged.eligible, "model_state"] = "12a_ineligible"
    for key in (*MODEL_SAMPLES, "observed_source_verified", "ray_traced", "valid_geometric_prediction", "has_compatible_root",
                "only_incompatible_individual", "ambiguous_prediction", "model_eligible", "plane_available"):
        merged[key] = merged[key].eq(True)
    require_keys(merged, KEY, "inventário da modelagem")
    return merged


def _roof_diagnostics(tables, inventory, individual):
    geometry = {}
    source_i = tables["metricas_contornos"].set_index(ROOF_KEY, verify_integrity=True)
    geometry_columns = [*KEY, *POINT_I, *POINT_T, "obs_dx_m", "obs_dy_m", "pred_dx_m", "pred_dy_m",
                        "res_dx_m", "res_dy_m"]
    vertices = inventory.merge(individual[geometry_columns], on=KEY, how="left", validate="one_to_one")
    contours = []
    for key, group in vertices.groupby(ROOF_KEY, sort=False):
        data, polygons, tracks = contour_displacement(group)
        source = source_i.loc[key]
        if (data["valid_o"] != source["valid_o"] or data["valid_i"] != source["valid_i"]
                or data["expected_vertices_o"] != source["expected_vertices_o"]):
            raise ValueError(f"A geometria original diverge da etapa 12A em {key}.")
        if data["valid_i"] and data["valid_o"]:
            np.testing.assert_allclose(data["iou_i_o"], source["iou"], atol=TOLERANCES["polygons"], rtol=0)
        contours.append(dict(zip(ROOF_KEY, key, strict=True)) | data | {k: source[k] for k in (
            "orthophoto_id", "mdt_id", "n_photos", "edges_crossing_seams", "interior_has_seam",
            "radiometric_transitions", "interior_seam_length_m", "building_limitation", "mdt_elevated_surface_alert",
        )})
        geometry[key] = (polygons, tracks)
    return pd.DataFrame(contours), geometry


def _edge_diagnostics(tables, individual):
    edges = tables["discrepancias_arestas"]
    official = tables["edges_11c"]
    keys = ["experiment", "building_id", "edge_order", "start_vertex_id", "end_vertex_id"]
    require_keys(official, keys, "arestas 11C")
    fields = ["seam_overlap_m", "seam_contacts", "radiometric_segments", "coverage_boundary_length_m"]
    edges = edges.merge(official[keys + fields], on=keys, how="left", validate="many_to_one")
    model = individual[KEY + POINT_T[:2] + ["t_mosaic_image", "model_state"]]
    for end in ("start", "end"):
        compatible = model.rename(columns={"vertex_id": f"{end}_vertex_id", "x_t_m": f"{end}_x_m_t",
                                           "y_t_m": f"{end}_y_m_t", "t_mosaic_image": f"{end}_predicted_image",
                                           "model_state": f"{end}_model_state"})
        edges = edges.merge(compatible, on=ROOF_KEY + [f"{end}_vertex_id"], how="left", validate="many_to_one")
    return pd.DataFrame([row | edge_displacement(row) for row in edges.to_dict("records")])


def _e04_diagnostics(inputs, frame):
    source_columns = ["z_i_m", "i_mdt_z_m", "o_mdt_z_m", "z_t_m", "h_i_m", "h_t_m", "h_o_m", "ray_theta_deg",
                      "view_angle_deg", "obs_magnitude_m", "pred_magnitude_m", "res_magnitude_m",
                      *(f"{suffix}_{name}" for suffix in ("i", "t", "o") for name in SUPPORT)]
    data = frame.loc[frame.strategy.eq(EXTENDED) & frame.building_id.eq("E04")]
    grouped = data.groupby("experiment", sort=True)
    result = grouped[source_columns].median().add_suffix("_median").reset_index()
    counts = grouped.agg(n_pairs=("model_eligible", "size"), n_modeled=("model_eligible", "sum"),
                         prior_elevated_surface_alert=("mdt_elevated_surface_alert", "any"),
                         inherited_limitation=("building_limitation", "first")).reset_index()
    result = result.merge(counts, on="experiment", validate="one_to_one")
    for label, table, cols in (
        ("09c", inputs.tables["terrain_context"], ["candidate", "coverage_pct", "limited_gap_area_m2", "distance_valid_p95",
                                                  "max_edge_valid_p95", "triangle_area_valid_p95"]),
        ("10", inputs.tables["ortho_context"], ["mdt_direct_fraction", "mdt_median_m", "mdt_ring_median_m",
                                               "mdt_median_minus_ring_m", "mdt_distance_p95_m", "mdt_max_edge_p95_m",
                                               "mdt_triangle_area_p95_m2"]),
    ):
        selected = table.loc[table.region.eq("E04"), ["experiment", *cols]].rename(columns={key: f"stage_{label}_{key}" for key in cols})
        if set(selected.experiment) != set(result.experiment):
            raise ValueError(f"Diagnóstico anterior da E04 não cobre as configurações da etapa {label}.")
        result = result.merge(selected, on="experiment", validate="one_to_one")
    return result


def _seam_summary(edges, contours):
    ext = edges.loc[edges.strategy.eq(EXTENDED)].assign(crosses=lambda f: f.crossings.gt(0))
    rows = []
    for inputs, title, key in ((ext, "all_edges", []), (ext, "seam_presence", ["crosses"]),
                               (ext.loc[ext.building_id.eq("E01")], "E01", ["experiment"])):
        groups = inputs.groupby(key[0], sort=True) if key else [(None, inputs)]
        for label, group in groups:
            eligible = group.loc[group.prediction_endpoints_available]
            joint = contours.loc[contours.strategy.eq(EXTENDED) & contours.interior_has_seam]
            if title == "E01":
                joint = joint.loc[joint.experiment.eq(label) & joint.building_id.eq("E01")]
            qa = {key[0]: label} if key else {}
            rows.append(dict(scope=title, n_edges=len(group), n_crossed_edges=int(group.crosses.sum()),
                             n_crossed_same_endpoint_photo=int((group.crosses & group.endpoints_different_images.eq(False)).sum()),
                             n_radiometric_transitions=int(group.radiometric_transitions.sum()), n_modeled_edges=len(eligible),
                             n_contours_with_interior_seam=len(joint) if title != "seam_presence" else np.nan,
                             median_obs_length_difference_m=eligible.delta_length_obs_m.median(),
                             median_pred_length_difference_m=eligible.delta_length_pred_m.median(),
                             median_abs_length_residual_m=eligible.delta_length_res_m.abs().median(),
                             median_differential_pred_m=eligible.delta_delta_pred_m.median()) | qa)
    return pd.DataFrame(rows)


def _correlations(frame, observations):
    principal = frame.loc[frame.strategy.eq(MAIN) & frame.common_configurations & frame.model_eligible]
    variables = ("ray_theta_deg", "ray_tan_theta", "view_angle_deg", "h_i_m", "h_t_m", "h_o_m",
                 *(f"{where}_{name}" for where in ("i", "t", "o") for name in SUPPORT),
                 "i_mdt_direct", "t_mdt_direct", "o_mdt_direct", "mdt_elevated_surface_alert", "seam_distance_m")
    pairs = [(name, outcome) for name in variables for outcome in ("obs_magnitude_m", "pred_magnitude_m", "res_magnitude_m")]
    origins = observations.loc[observations.strategy.eq(MAIN)].merge(
        principal[KEY], on=KEY, validate="one_to_one",
    )
    rows = []
    for scope, data, fields in (
        ("global", principal, pairs),
        ("original_observations", origins, [("reprojection_magnitude_px", "orthophoto_residual_m")]),
    ):
        groups = [("all", data), *data.groupby("building_id" if scope == "global" else "digitization_status", sort=True)]
        for group, rows_in in groups:
            for a, b in fields:
                eligible = rows_in[[a, b]].dropna().astype(float)
                r = s = np.nan
                if len(eligible) > 1 and eligible.nunique().gt(1).all():
                    r = eligible[a].corr(eligible[b])
                    s = eligible[a].rank().corr(eligible[b].rank())
                rows.append(dict(scope=scope, group=group, strategy=MAIN, sample=SAMPLES[1], variable=a, outcome=b,
                                 n_paired=len(eligible), pearson=r, spearman=s))
    return pd.DataFrame(rows)


def _observation_summary(observations, individual):
    joined = observations.merge(individual[KEY + list(ALL_SAMPLES)], on=KEY, validate="one_to_one")
    rows = []
    for (strategy, origin), frame in joined.groupby(["strategy", "digitization_status"], sort=False):
        for sample in ALL_SAMPLES:
            group = frame.loc[frame[sample]]
            paired = group.loc[group.confirmed_original & group.model_eligible]
            rows.append(dict(strategy=strategy, origin=origin, sample=sample, n_pairs=len(group),
                             n_original_observations=int(group.confirmed_original.sum()),
                             n_modeled=int(group.model_eligible.sum()), n_reprojected_and_modeled=len(paired),
                             n_matching_proposals=int(group.matching_proposal_id.notna().sum()),
                             n_decomposed_proposal=int(group.proposal_identity_verified.sum()),
                             median_reprojection_px=paired.reprojection_magnitude_px.median(),
                             median_orthophoto_residual_m=paired.orthophoto_residual_m.median(),
                             median_proposal_to_prediction_m=group.proposal_to_prediction_m.median(),
                             median_digitization_to_proposal_m=group.digitization_to_proposal_m.median()))
    return pd.DataFrame(rows)


_GPKG_FIELDS = dict(
    text=(*KEY, "radiometric_image", "model_state"), integer=("vertex_order",),
    boolean=("model_eligible",), real=("obs_magnitude_m", "pred_magnitude_m", "res_magnitude_m"),
)
_POINT_LAYERS = dict(vertices_referencia=POINT_I[:2], vertices_previstos=POINT_T[:2], vertices_digitalizados=POINT_O)
_LINE_LAYERS = dict(vetores_observados=(POINT_O, POINT_I[:2]), vetores_previstos=(POINT_T[:2], POINT_I[:2]),
                    vetores_residuais=(POINT_O, POINT_T[:2]))


def export_relief_vectors(path, frame, contours, geometry):
    """Export exact local XY and directed vector endpoints without introducing an EPSG code."""
    layers, schema = {}, {}
    for name, cols in _POINT_LAYERS.items():
        layers[name] = [(r, Point(*(r[k] for k in cols))) for r in frame.loc[frame[cols].notna().all(axis=1)].to_dict("records")]
        schema[name] = "POINT", _GPKG_FIELDS
    for name, (start, end) in _LINE_LAYERS.items():
        features = []
        for row in frame.loc[frame[start + end].notna().all(axis=1)].to_dict("records"):
            a, b = (tuple(row[k] for k in cols) for cols in (start, end))
            features.append((row, LineString([a, b]) if a != b else None))
        layers[name], schema[name] = features, ("LINESTRING", _GPKG_FIELDS)
    layers["contornos_previstos"] = []
    schema["contornos_previstos"] = "POLYGON", dict(text=tuple(ROOF_KEY), integer=("n_used",),
                                                     real=("area_m2_t", "perimeter_m_t", "iou_t_o", "res_dispersion_m"))
    for row in contours.to_dict("records"):
        polygon = geometry[tuple(row[k] for k in ROOF_KEY)][0]["t"]
        if polygon is not None:
            layers["contornos_previstos"].append((row, polygon))
    return export_geopackage(path, layers, layer_types=schema)


def verify_relief_sources(paths, sources, *, rasters=True):
    """Reject superseded 12A products or changes to any input used by the model."""
    current = planimetric_catalog_entry(paths, strict=True)
    if current is None or current["products"]["manifest"] != sources["comparison"]:
        raise ValueError("A modelagem pertence a outra execução da 12A.")
    _check_reference(paths, sources["digitization"])
    for ref in sources["files"].values():
        _check_reference(paths, ref)
    for config in sources["configurations"].values():
        for ref in config.values():
            _check_reference(paths, ref)
    if rasters:
        for ref in sources["rasters"].values():
            _check_reference(paths, ref)
    return True


def _build(inputs, work):
    intersection_check = validate_intersection()
    table, roots, originals, unique_rays = _process_predictions(inputs)
    source = inputs.tables["inventario_comparacoes"]
    individual = attach_model_samples(source, add_vector_diagnostics(table))
    inventory = _inventory(inputs.tables, individual)
    require_keys(roots, [*KEY, "root_id"], "interseções previstas")
    contours, shapes = _roof_diagnostics(inputs.tables, inventory, individual)
    edges = _edge_diagnostics(inputs.tables, individual)
    metrics, models = aggregate_metrics(inventory, individual)
    selected = roots.loc[roots.is_selected.eq(True)]
    modeled = individual.loc[individual.model_eligible]
    _frame_matches(modeled, selected, KEY, POINT_T)
    outputs = dict(zip(TABLES, (
        inventory, roots, individual, metrics, models, edges, contours, originals, _e04_diagnostics(inputs, individual),
        _seam_summary(edges, contours), _correlations(individual, originals), _observation_summary(originals, individual),
    ), strict=True))
    for name, frame in outputs.items():
        frame.to_csv(work / PRODUCTS_12B[name], index=False)
    vectors = export_relief_vectors(work / GPKG, individual, contours, shapes)
    sources_ok = verify_relief_sources(inputs.paths, inputs.sources)
    all_metrics = metrics.loc[metrics.n_used.gt(0)]
    readiness = dict(
        inputs_12a_valid=sources_ok, source_versions_verified=sources_ok, ray_mdt_intersection_validated=intersection_check,
        expected_comparisons=int(source.eligible.sum()), processed_comparisons=len(individual),
        expected_planned_cases=len(source), unique_rays_traced=unique_rays, traced_comparisons=int(individual.ray_traced.sum()),
        valid_geometric_predictions=int(individual.valid_geometric_prediction.sum()), forward_roots=int(roots.forward.sum()),
        backward_roots=int((~roots.forward.astype(bool)).sum()), multiple_intersections=int(individual.forward_root_count.gt(1).sum()),
        mosaic_compatible_predictions=len(modeled), predictions_with_compatible_root=int(individual.has_compatible_root.sum()),
        incompatible_individual_predictions=int(individual.only_incompatible_individual.sum()),
        incompatible_roots=int(individual.incompatible_root_count.sum()), ambiguous_predictions=int(individual.ambiguous_prediction.sum()),
        unavailable_predictions=len(individual) - len(modeled),
        vector_decomposition_verified=bool(len(modeled) and len(selected) == len(modeled)),
        quadratic_decomposition_verified=bool(len(all_metrics) and all_metrics.quadratic_identity_verified.all()),
        common_samples_verified=len(inventory) == len(source),
        horizontal_model_evaluated=bool(individual.plane_available.any()), bilinear_model_evaluated=bool(individual.ray_traced.any()),
        directional_analysis_completed=bool(len(metrics) and "n_directional" in metrics),
        original_observation_diagnostics_completed=len(originals) == len(individual),
        e04_diagnostics_completed=len(outputs["diagnostico_e04"]) == inputs.tables["configurations"].experiment.nunique(),
        seamline_analysis_completed=len(edges) == len(inputs.tables["discrepancias_arestas"]),
        contour_diagnostics_completed=len(contours) == len(inputs.tables["metricas_contornos"]),
        vector_products_exported=(work/GPKG).is_file(), vector_products_verified=len(vectors["layers"]) == 7,
        source_products_preserved=sources_ok,
    )
    readiness["inputs_ready_for_12c"] = (
        readiness["expected_comparisons"] == readiness["processed_comparisons"]
        and all(readiness[name] for name in ("inputs_12a_valid", "ray_mdt_intersection_validated", "common_samples_verified",
            "quadratic_decomposition_verified", "vector_decomposition_verified", "contour_diagnostics_completed",
            "seamline_analysis_completed", "original_observation_diagnostics_completed", "e04_diagnostics_completed"))
        and all((work/PRODUCTS_12B[name]).is_file() for name in TABLES)
    )
    return dict(readiness=readiness, rows={name: len(frame) for name, frame in outputs.items()}, vector_verification=vectors,
                model_state_counts=individual.model_state.value_counts().to_dict())


def run_relief(inputs, *, rerun=False, refresh_catalog=True):
    """Publish a new immutable scientific snapshot or reuse the identical verified one."""
    paths = inputs.paths
    base = paths.processed / STAGE
    request = dict(
        stage=RUN_STAGE, sources=inputs.sources, versions=inputs.versions, strategies=list(STRATEGIES), samples=list(ALL_SAMPLES),
        camera=asdict(CAM), radiometry=dict(source_neighborhood_pixels=inputs.settings.source_neighborhood_pixels,
                                         seam_search_m=inputs.settings.seam_search_m),
        tolerances=NUMERICS,
        convention=dict(observed="intersection minus orthophoto", predicted="intersection minus terrain hit",
                        residual="terrain hit minus orthophoto", units="local metres, angles in degrees",
                        root_selection="only forward mosaic-compatible root and no coincident forward interval",
                        conditioned_on="radiometric image at the definitive digitization; no coordinate used for root choice",
                        plane="bilinear terrain elevation at reference XY; horizontal diagnostic on paired geometry"),
        code={name: _reference(paths, paths.path(module_path(name))) for name in (
            "deslocamento_relevo", "metricas_relevo", "metricas_comparacao", "intersecao_raio_mdt",
            "interpolacao_terreno", "fotogrametria", "mosaicos", "propostas_digitalizacao",
            "geometria_digitalizacao", "vetores_digitalizacao",
        )},
        dependencies=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                          shapely=shapely.__version__, geos=shapely.geos_version_string, rasterio=rasterio.__version__,
                          ogr=ogr_version()),
    )
    if rerun:
        request["attempt"] = uuid4().hex

    def build(work, _):
        start = perf_counter()
        return _build(inputs, work) | {"processing_seconds": perf_counter() - start}

    with locked_update(paths, base / ".update") as update:
        verify_relief_sources(paths, inputs.sources)
        run = _publish_artifact(base, request, build)
        verify_relief_sources(paths, inputs.sources)
        if run.manifest["result"]["readiness"]["inputs_ready_for_12c"]:
            _write_pointer(update, base / "current.json", _reference(paths, run.path))
    if refresh_catalog:
        ProductCatalog(paths.root).refresh(relief_only=True)
    return run


def verify_relief(paths, run):
    """Verify the science and its upstream compatibility before use."""
    artifact = _artifact(run.directory)
    if (artifact.directory.parent != paths.processed / STAGE or artifact.manifest != run.manifest
            or artifact.manifest["request"]["stage"] != RUN_STAGE
            or not artifact.manifest["result"]["readiness"]["inputs_ready_for_12c"]):
        raise ValueError("Execução 12B incompatível ou incompleta.")
    verify_relief_sources(paths, artifact.manifest["request"]["sources"])
    return artifact


def relief_catalog_entry(paths, *, strict=False):
    pointer = paths.processed / STAGE / "current.json"
    if not pointer.is_file():
        return None
    try:
        run = verify_relief(paths, _artifact(_check_reference(paths, read_json(pointer)).parent, verify=False))
    except (OSError, ValueError, TypeError, KeyError):
        if strict:
            raise
        return None
    return dict(execution_id=run.id, versions=run.manifest["request"]["versions"], readiness=run.manifest["result"]["readiness"],
                products={key: _reference(paths, run.directory / name) for key, name in PRODUCTS_12B.items()})


def load_current_relief(root=None):
    """Resolve the current provenance-checked relief displacement products."""
    catalog = ProductCatalog(root)
    return _artifact(catalog.resolve_relief("manifest", physical=True).parent)


def relief_table(run, name):
    """Read a versioned 12B table at its original IEEE-754 precision."""
    return pd.read_csv(run.directory / PRODUCTS_12B[name], float_precision="round_trip")
