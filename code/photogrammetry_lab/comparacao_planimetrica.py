"""Verify, compute and publish versioned 12A scientific products to the catalog."""

from dataclasses import dataclass
import json
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import rasterio
import shapely
from shapely import LineString, MultiLineString, Point

from .armazenamento import locked_update, read_json
from .catalogo_produtos import ProductCatalog, _check_reference
from .consolidacao_digitalizacao import digitization_catalog_entry, load_current_consolidation, scientific_table
from .etapa_09a import _write_pointer
from .filtragem_nuvens import _artifact, _publish_artifact
from .metricas_comparacao import (
    CASE_KEY, GROUPS, POINT_I, POINT_O, SAMPLES, STRATEGIES, TOLERANCES, VERTEX_KEY,
    compare_geometry, comparison_inventory, grouped_discrepancies, pair_definitions,
    paired_comparisons, sample_inventory, summarize_contours, vertex_discrepancies,
)
from .paths import ProjectPaths, module_path
from .proveniencia_armazenamento import source_matches
from .reconstrucao_telhados import COVARIANCES, FIT_KEY, SIGMAS, XYZ, require_keys
from .revisao_classificacao import _reference, _read_decision
from .revisao_observacoes import P07, validate_review_inputs
from .vetores_digitalizacao import export_geopackage, ogr_version

STAGE = Path("12_comparacao/planimetric")
RUN_STAGE = "12a_planimetric_comparison"
GPKG = "comparacao_metodos.gpkg"
COMPARISON_TABLES = (
    "configuracoes", "inventario_comparacoes", "inventario_amostras", "discrepancias_vertices",
    *GROUPS, "comparacoes_pareadas", "metricas_contornos", "discrepancias_arestas", "resumo_contornos",
    "residuos_07_vinculados", "contexto_verificacao", "controle_11c",
)
PRODUCT_FILES = {name: f"{name}.csv" for name in COMPARISON_TABLES} | {"geopackage": GPKG, "manifest": "manifest.json"}
CONVENTIONS = dict(
    coordinates="intersection minus definitive orthophoto",
    area_perimeter_length="orthophoto minus intersection",
    azimuth="orthophoto minus intersection, directional, [-180, 180) degrees clockwise from local north",
    translated_polygon="diagnostic orthophoto polygon plus the mean homologous displacement",
    weighting="pooled one per valid configuration/vertex across groups; complementary equal-building mean MSE",
    crs="local Cartesian, metre, no EPSG",
    vertical="Z of intersection retained for 12B; auxiliary terrain elevation is not a roof measurement",
)
FIT_DIAGNOSTICS = [
    *SIGMAS, *COVARIANCES, "rmse_col_px", "rmse_row_px", "rmse_2d_px", "max_residual_px", "max_residual_image",
    "degrees_of_freedom", "variance_factor", "empirical_sigma_px", "optimality_px",
    "jacobian_condition", "geometric_condition", "min_acute_angle_deg", "max_acute_angle_deg", "adequate_pair_count",
    "rms_ray_distance_m", "geometry_status", "impediment", "missing_images", "executed",
    "adjustment_status", "selection_status",
    "stochastic_test_status", "stochastic_p_value", "stochastic_significance",
    "contour_status", "closed_contour", "simple_xy", "valid_polygon_xy",
]
DIGITIZATION_FIELDS = [
    *CASE_KEY, "vertex_order", "configuration_id", "x_m", "y_m", "digitized", "status", "acquisition",
    "orthophoto_id", "mdt_id", "radiometric_image", "view_angle_deg", "mdt_z_aux_m", "seam_distance_m",
    "near_seamline", "near_invalid_coverage", "mdt_direct", "mdt_valid", "mdt_native_valid", "mdt_hull", "mdt_main",
    "support_distance_m", "support_max_edge_m", "support_triangle_area_m2", "mdt_elevated_surface_alert",
    "mdt_limitation", "building_limitation", "contour_geometry_status", "review_event_id", "candidate_id",
    "original_observation_id", "valid_raster_pixel",
]


@dataclass(frozen=True)
class ComparisonInputs:
    paths: ProjectPaths
    sources: dict
    versions: dict
    active: pd.DataFrame
    configurations: pd.DataFrame
    digitized: pd.DataFrame
    references: pd.DataFrame
    same: pd.DataFrame
    nested: pd.DataFrame
    contours: pd.DataFrame
    edges: pd.DataFrame
    control: pd.DataFrame
    residuals: pd.DataFrame
    checks: pd.DataFrame


def _read_analysis_table(paths, manifest, name, recorded):
    relative = (P07 / f"07e_{name}.csv").as_posix()
    path = paths.path(relative, strict=True)
    contract = manifest["products"][relative]
    reference = _reference(paths, path)
    if reference["sha256"] != contract["sha256"]:
        raise ValueError(f"Hash divergente no produto 07E {relative}.")
    frame = pd.read_csv(path, float_precision="round_trip")
    require_keys(frame, contract["primary_key"], relative)
    if len(frame) != contract["rows"] or frame.columns.tolist() != contract["columns"]:
        raise ValueError(f"Contrato 07E incompatível em {relative}.")
    recorded[relative] = reference
    return frame


def _assert_table(first, second, keys, fields):
    """Require identical values, including missing values, in the published projections."""
    cols = list(dict.fromkeys([*keys, *fields]))
    left = first[cols].set_index(keys).sort_index()
    right = second[cols].set_index(keys).sort_index()
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)


def _official_configurations(plan, analysis, consolidation, configurations):
    selected = plan["selected"].loc[plan["selected"].shared_with_sfm].copy()
    require_keys(selected, ["experiment_id"], "configurações 07C compartilhadas")
    require_keys(configurations, ["experiment"], "configurações 11C")
    if set(selected.experiment_id) != set(configurations.experiment):
        raise ValueError("As configurações compartilhadas na 07C divergem do conjunto 11C.")
    merged = configurations.merge(selected, left_on="experiment", right_on="experiment_id",
                                  validate="one_to_one", suffixes=("", "_07c"))
    source = consolidation.manifest["request"]["sources"]["configurations"]
    for row in merged.itertuples(index=False):
        exact_photos = set(plan["compositions"][row.configuration_id])
        binding = source[row.experiment]
        if (row.configuration_id != row.configuration_id_07c
                or row.configuration_id != analysis["selected_configurations"][row.experiment]
                or row.n_photos != row.n_images or row.n_images != len(exact_photos)
                or set(row.images.split()) != exact_photos or set(_read_images(row.official_images)) != exact_photos
                or set(binding["configuration"]["images"]) != exact_photos
                or set(binding["photographs"]) != exact_photos
                or tuple(binding["configuration"]["images"]) != tuple(binding["mdt"]["configuration"]["images"])
                or Path(binding["orthophoto"]["path"]).parent.name != row.orthophoto_id
                or Path(binding["mdt"]["mdt_manifest"]["path"]).parent.name != row.mdt_id
                or binding["resolution_m"] != row.resolution_m):
            raise ValueError(f"Vínculo incompatível da configuração {row.experiment} entre a 07 e a 11C.")
    extra = ["experiment", "configuration_id", "orthophoto_id", "mdt_id", "n_photos", "official_images", "resolution_m",
             "sequence", "predecessor"]
    return merged[extra].rename(columns={"configuration_id": "ortho_configuration_id"})


def _read_images(value):
    """Decode the explicit 11C list with one entry per photograph."""
    images = json.loads(value)
    if not isinstance(images, list) or len(images) != len(set(images)):
        raise ValueError("Lista oficial de fotografias inválida na 11C.")
    return images


def _actual_references(previous, comparison):
    """Bind the shared 07E table and the designated 07D references to their exact fits."""
    tables, plan = previous["tables"], previous["plan"]
    solutions = tables["solutions"]
    published = solutions.loc[solutions.shared_with_sfm]
    fields = ["experiment_id", "vertex_order", "images_required", "n_images", "planning_status", "execution_status",
              "selection_status", "converged", "valid_solution", *XYZ, *SIGMAS]
    _assert_table(comparison, published, FIT_KEY, fields)
    refs = tables["references"]
    ref_fields = ["vertex_order", "reference_configuration_id", "reference_type", "reference_valid", "reference_status",
                  "n_reference_images", "reference_images"]
    renamed_xyz = {name: f"reference_{name}" for name in XYZ}
    _assert_table(comparison[[*VERTEX_KEY, *ref_fields, *renamed_xyz.values()]].drop_duplicates(),
                  refs.rename(columns=renamed_xyz), VERTEX_KEY, ref_fields + list(renamed_xyz.values()))
    full = set(plan["images"])
    for row in refs.loc[refs.reference_configuration_id.notna()].itertuples(index=False):
        images = set(row.reference_images.split())
        if (images != set(plan["compositions"][row.reference_configuration_id])
                or len(images) != row.n_reference_images or (row.reference_type == "eight_rays") != (images == full)):
            raise ValueError("A referência fixa 07D diverge da composição oficial 07C.")

    stochastic_columns = {"test_status": "stochastic_test_status", "p_value": "stochastic_p_value",
                          "significance": "stochastic_significance"}
    stochastic = tables["stochastic"][FIT_KEY + list(stochastic_columns)].rename(columns=stochastic_columns)
    contour = tables["contours"][["building_id", "configuration_id", "contour_status", "closed_contour",
                                  "simple_xy", "valid_polygon_xy"]]
    details = solutions.merge(stochastic, on=FIT_KEY, how="left", validate="one_to_one").merge(
        contour, on=["building_id", "configuration_id"], how="left", validate="many_to_one",
    )
    details = details.merge(tables["covariance"], on=FIT_KEY, how="left", validate="one_to_one")
    field_map = {"configuration_id": "reference_configuration_id", "converged": "reference_converged",
                 "execution_status": "reference_execution_status", "planning_status": "reference_planning_status",
                 "images_required": "reference_images", "n_images": "n_reference_rays", "valid_solution": "reference_valid",
                 "contour_status": "reference_contour_status_07d", "closed_contour": "reference_closed_contour_07d",
                 "simple_xy": "reference_simple_xy_07d", "valid_polygon_xy": "reference_valid_polygon_07d",
                 **dict(zip(XYZ, POINT_I, strict=True))}
    fitted = details[[*FIT_KEY, "vertex_order", *FIT_DIAGNOSTICS, *[k for k in field_map if k not in (*FIT_KEY, *FIT_DIAGNOSTICS)]]]
    ref = refs[[*VERTEX_KEY, "reference_configuration_id", "reference_type", "vertex_order"]].merge(
        fitted.rename(columns=field_map), on=VERTEX_KEY + ["reference_configuration_id"], how="left", validate="one_to_one",
        suffixes=("", "_fit"),
    )
    matched = ref.loc[ref.vertex_order_fit.notna()]
    if not matched.vertex_order_fit.eq(matched.vertex_order).all():
        raise ValueError("A ordem oficial dos vértices diverge do ajustamento usado como referência.")
    ref = ref.drop(columns="vertex_order_fit")
    same = comparison[[*FIT_KEY, "experiment_id"]].merge(fitted, on=FIT_KEY, validate="one_to_one").rename(
        columns=field_map | {"experiment_id": "experiment"},
    ).assign(reference_type="same_image_configuration")
    return ref, same


def _verification_context(paths, recorded, previous, consolidation):
    """Read the three independent checks as context, retaining their published signs."""
    prior = previous["tables"]["external_discrepancies"]
    intersection = prior.rename(columns={"adjusted_delta_x_m": "delta_x_m", "adjusted_delta_y_m": "delta_y_m",
                                        "adjusted_delta_z_m": "delta_z_m", "adjusted_spatial_m": "distance_m"})
    parts = [intersection[["point_id", "status", "delta_x_m", "delta_y_m", "delta_z_m", "distance_m"]].assign(
        stage="07B", dimension="XYZ", sign="intersection minus check coordinate", observed=prior.adjusted_external_valid,
    )]
    source = consolidation.manifest["request"]["sources"]
    review_path = _check_reference(paths, source["approvals"]["mdt"]["manifest"])
    review = read_json(review_path)
    mdt_path = _check_reference(paths, review["report"])
    mdt = _artifact(mdt_path.parent)
    table = mdt.table("tables/verificacao-independente")
    mdt_runs = mdt.manifest["request"]["runs"]
    if (mdt_runs != review["runs"]
            or {key.partition("/")[0]: value for key, value in mdt_runs.items()}
            != {key: item["mdt"]["mdt_manifest"] for key, item in source["configurations"].items()}):
        raise ValueError("O contexto altimétrico não pertence aos MDTs da consolidação vigente.")
    parts.append(table.rename(columns={"compatibility": "status", "reference_minus_raster_m": "delta_z_m"})[
        ["experiment", "point_id", "status", "delta_z_m"]
    ].assign(stage="09C", dimension="Z", sign="check coordinate minus terrain", observed=table.raster_valid))
    recorded[paths.relative(mdt.path)] = _reference(paths, mdt.path)
    check_file = mdt.directory / "tables" / "verificacao-independente.csv"
    recorded[paths.relative(check_file)] = _reference(paths, check_file)

    base = paths.diagnostics / "10_ortofotos" / "check_points"
    runs = {name: spec["orthophoto"] for name, spec in source["configurations"].items()}
    decisions = {}
    for name, run in runs.items():
        for point in prior.point_id:
            directory = base / name / Path(run["path"]).parent.name / f"P{point}"
            pointer = directory / "current.json"
            observation = _read_decision(paths, pointer, directory)
            if observation is None:
                continue
            record, path = observation
            if (record["stage"] != "10_independent_planimetric_check" or record["orthophoto"] != run
                    or record["experiment"] != name or record["point_id"] != point):
                raise ValueError(f"Verificação 10B incompatível em {name}/P{point}.")
            decisions[f"{name}/P{point}"] = _reference(paths, path)
            recorded[paths.relative(pointer)] = _reference(paths, pointer)
            recorded[paths.relative(path)] = _reference(paths, path)
    matches = []
    for path in sorted((base / "summaries").glob("*/manifest.json")):
        request = read_json(path)["request"]
        if request["runs"] == runs and request["observations"] == decisions:
            matches.append(_artifact(path.parent))
    if not matches or len({m.manifest["products"]["tables/pontos-verificacao.csv"]["sha256"] for m in matches}) != 1:
        raise ValueError("O resumo 10B precisa corresponder às ortofotos e às decisões vigentes.")
    summary = matches[0]
    check = summary.table("tables/pontos-verificacao")
    parts.append(check[["experiment", "point_id", "status", "delta_x_m", "delta_y_m", "distance_m"]].assign(
        stage="10B", dimension="XY", sign="check coordinate minus orthophoto", observed=check.status.eq("measured"),
    ))
    for path in (summary.path, summary.directory / "tables" / "pontos-verificacao.csv"):
        recorded[paths.relative(path)] = _reference(paths, path)
    return pd.concat(parts, ignore_index=True)


def load_comparison_inputs(root=None):
    """Audit current authority, compositions, original order and reserved checks."""
    paths = ProjectPaths(root)
    previous = validate_review_inputs(paths.root)
    recorded = {}
    for name, digest in previous["hashes"].items():
        reference = _reference(paths, paths.path(name, strict=True))
        if not source_matches(name, digest, reference["sha256"]):
            raise ValueError(f"A entrada mudou durante a auditoria: {name}.")
        recorded[name] = reference
    analysis = previous["report"]
    comparison = _read_analysis_table(paths, analysis, "photogrammetric_comparison_reference", recorded)
    nested = _read_analysis_table(paths, analysis, "nested_sequence_transitions", recorded)
    pairs = nested[["before", "after", "pair_type", "pair_id", "sequence", "added_image"]].drop_duplicates()
    require_keys(pairs, ["pair_id"], "pares oficiais 07E")
    refs, same = _actual_references(previous, comparison)
    digitization = load_current_consolidation(paths.root)
    vertices = scientific_table(digitization, "vertices")
    configurations = _official_configurations(previous["plan"], analysis, digitization,
                                              scientific_table(digitization, "configuracoes"))
    active = previous["plan"]["vertices"][[*VERTEX_KEY, "ordem"]].rename(columns={"ordem": "vertex_order"})
    require_keys(active, ["building_id", "vertex_order"], "ordem 06")
    control = scientific_table(digitization, "controle")
    require_keys(control, CASE_KEY, "controle preservado da 11C")
    checks = _verification_context(paths, recorded, previous, digitization)
    versions = dict(plan=analysis["plan_version"], reconstruction=analysis["reconstruction_execution_id"],
                    precision=analysis["analysis_id"], digitization=digitization.id,
                    review_snapshot=digitization.manifest["request"]["sources"]["review"]["snapshot_id"])
    sources = dict(files=recorded, digitization=_reference(paths, digitization.path))
    digitized = vertices[DIGITIZATION_FIELDS].rename(columns={
        "configuration_id": "ortho_configuration_id", "x_m": "x_o_m", "y_m": "y_o_m", "status": "digitization_status",
    })
    fixed_keys = {tuple(row) for row in active[VERTEX_KEY].itertuples(index=False, name=None)}
    if fixed_keys != set(refs[VERTEX_KEY].itertuples(index=False, name=None)):
        raise ValueError("O inventário de referências oficiais diverge dos vértices ativos da 06.")
    return ComparisonInputs(paths, sources, versions, active, configurations, digitized, refs, same, pairs,
                            scientific_table(digitization, "contornos"), scientific_table(digitization, "arestas"),
                            control, previous["tables"]["residuals"], checks)


def verify_sources(paths, sources):
    """Reject superseded inputs before exposing an immutable comparison."""
    for reference in sources["files"].values():
        _check_reference(paths, reference)
    digitization = digitization_catalog_entry(paths, strict=True)
    if digitization is None or digitization["manifest"] != sources["digitization"]:
        raise ValueError("A comparação pertence a outra consolidação das digitalizações.")
    return True


BASE_FIELDS = ("strategy", "experiment", "building_id")
_LAYER_FIELDS = {
    "vertices_intersecao": ("POINT", dict(text=(*BASE_FIELDS, "vertex_id", "reference_configuration_id", "reference_type"),
                                          integer=("n_reference_rays", "vertex_order"), real=("z_i_m", "distance_m"))),
    "vertices_ortofotos": ("POINT", dict(text=(*BASE_FIELDS, "vertex_id", "radiometric_image", "orthophoto_id"),
                                         integer=("vertex_order",), real=("mdt_z_aux_m", "distance_m"))),
    "vetores_discrepancias": ("LINESTRING", dict(text=(*BASE_FIELDS, "vertex_id", "reference_configuration_id"),
                                                real=("delta_x_m", "delta_y_m", "distance_m"), boolean=SAMPLES)),
    "contornos_intersecao": ("POLYGON", dict(text=BASE_FIELDS, real=("area_m2_i", "perimeter_m_i", "iou"))),
    "contornos_ortofotos": ("POLYGON", dict(text=BASE_FIELDS, real=("area_m2_o", "perimeter_m_o", "iou"))),
    "arestas_homologas": ("MULTILINESTRING", dict(text=(*BASE_FIELDS, "start_vertex_id", "end_vertex_id"),
                                                 real=("length_i_m", "length_o_m", "delta_length_m", "delta_azimuth_deg"),
                                                 integer=("crossings", "radiometric_transitions"))),
    "contornos_invalidos": ("MULTILINESTRING", dict(text=(*BASE_FIELDS, "method", "status", "reason"))),
}


def _export_vectors(path, inventory, pairs, contours, edges, geometry):
    data = inventory.merge(pairs[["strategy", *CASE_KEY, "distance_m"]], on=["strategy", *CASE_KEY],
                           how="left", validate="one_to_one")
    layers = {name: [] for name in _LAYER_FIELDS}
    for row in data.to_dict("records"):
        if row["reference_valid"]:
            layers["vertices_intersecao"].append((row, Point(row["x_i_m"], row["y_i_m"])))
        if row["digitization_available"]:
            layers["vertices_ortofotos"].append((row, Point(row["x_o_m"], row["y_o_m"])))
    for row in pairs.to_dict("records"):
        points = [(row["x_o_m"], row["y_o_m"]), (row["x_i_m"], row["y_i_m"])]
        vector = LineString(points) if row["distance_m"] > 0 else None
        layers["vetores_discrepancias"].append((row, vector))
    for row in contours.to_dict("records"):
        lookup = tuple(row[k] for k in BASE_FIELDS)
        ref, ortho, ref_track, ortho_track = geometry[lookup]
        for method, suffix, polygon, track in (("intersecao", "i", ref, ref_track), ("ortofotos", "o", ortho, ortho_track)):
            if polygon is not None:
                layers[f"contornos_{method}"].append((row, polygon))
            elif track is not None:
                attrs = dict(method=method, status=row[f"geometry_status_{suffix}"], reason=row[f"geometry_reason_{suffix}"])
                layers["contornos_invalidos"].append((row | attrs, track))
    for row in edges.loc[edges.edge_comparable].to_dict("records"):
        endpoints = [[(row[f"{side}_x_m_{m}"], row[f"{side}_y_m_{m}"]) for side in ("start", "end")] for m in ("i", "o")]
        layers["arestas_homologas"].append((row, MultiLineString(endpoints)))
    return export_geopackage(path, layers, layer_types=_LAYER_FIELDS)


def _build(inputs, work):
    inventory = comparison_inventory(inputs.active, inputs.configurations, inputs.digitized, inputs.references, inputs.same)
    pairs = vertex_discrepancies(inventory)
    aggregates = grouped_discrepancies(inventory, pairs)
    contours, edges, geometry = compare_geometry(inventory, inputs.contours, inputs.edges)
    definitions = pair_definitions(inputs.configurations, inputs.nested)
    pair_table = paired_comparisons(pairs, definitions)
    samples = sample_inventory(inventory)
    pair_counts = pairs.groupby("strategy").size().reindex(STRATEGIES, fill_value=0)
    fitted = pairs[VERTEX_KEY + ["reference_configuration_id"]].drop_duplicates().rename(
        columns={"reference_configuration_id": "configuration_id"})
    residuals = inputs.residuals.merge(fitted, on=FIT_KEY, validate="many_to_one")
    # Retain membership as flags on the individual comparison rows.
    fields = ["strategy", *CASE_KEY, "vertex_order", "n_photos", "ortho_configuration_id",
              "digitization_available", "digitization_status", "reference_solution_recorded", "reference_available",
              "reference_valid", "reference_converged", "reference_type", "reference_configuration_id", "n_reference_rays",
              "reference_images", "reference_execution_status", "missing_images", "impediment",
              "eligible", "digitization_reason", "reference_reason", "ineligibility_reason", *SAMPLES]
    science = dict(configuracoes=inputs.configurations, inventario_comparacoes=inventory[fields],
                   inventario_amostras=samples, discrepancias_vertices=pairs, comparacoes_pareadas=pair_table,
                   metricas_contornos=contours, discrepancias_arestas=edges, resumo_contornos=summarize_contours(contours),
                   residuos_07_vinculados=residuals, contexto_verificacao=inputs.checks, **aggregates)
    for name, frame in science.items():
        frame.to_csv(work / f"{name}.csv", index=False)
    control = _check_reference(inputs.paths, inputs.sources["digitization"]).parent / "controle.csv"
    copyfile(control, work / "controle_11c.csv")
    vectors = _export_vectors(work / GPKG, inventory, pairs, contours, edges, geometry)
    preserved = verify_sources(inputs.paths, inputs.sources)
    groups_with_pairs = pd.concat(aggregates.values(), ignore_index=True).loc[lambda df: df.n_pairs.gt(0)]
    total = len(inputs.active) * len(inputs.configurations)
    sample_complete = len(samples) == len(STRATEGIES) * len(SAMPLES)
    inventory_complete = len(inventory) == len(STRATEGIES) * total
    counts_refs = inputs.references.loc[inputs.references.reference_valid].reference_type.value_counts()
    readiness = dict(
        inputs_07_valid=preserved, inputs_11c_valid=preserved, reference_versions_verified=preserved,
        digitization_version_verified=preserved, expected_configurations=len(inputs.configurations),
        expected_buildings=inputs.active.building_id.nunique(), expected_active_vertices=len(inputs.active),
        eight_ray_reference_vertices=int(counts_refs.get("eight_rays", 0)),
        complementary_reference_vertices=int(counts_refs.get("all_available_rays", 0)),
        fixed_eight_ray_comparisons=int(pair_counts.loc[STRATEGIES[0]]),
        fixed_available_ray_comparisons=int(pair_counts.loc[STRATEGIES[1]]),
        same_configuration_comparisons=int(pair_counts.loc[STRATEGIES[2]]),
        common_samples_verified=sample_complete, comparison_inventory_complete=inventory_complete,
        discrepancies_calculated=len(pairs) == int(inventory.eligible.sum()) and np.isfinite(pairs.distance_m).all(),
        rmse_identities_verified=bool(len(groups_with_pairs) and groups_with_pairs.component_identity_verified.all()),
        rmse_decomposition_verified=bool(len(groups_with_pairs) and groups_with_pairs.decomposition_verified.all()),
        contour_comparisons_completed=len(contours) == len(STRATEGIES) * len(inputs.configurations) * inputs.active.building_id.nunique(),
        edge_comparisons_completed=len(edges) == len(inventory),
        paired_configuration_comparisons_completed=len(pair_table) == len(definitions) * len(STRATEGIES) * len(SAMPLES),
        vector_products_exported=(work / GPKG).is_file(), vector_products_verified=bool(vectors["layers"]),
        source_products_preserved=preserved,
    )
    readiness["inputs_ready_for_12b"] = all(readiness[k] for k in (
        "inputs_07_valid", "inputs_11c_valid", "common_samples_verified", "comparison_inventory_complete",
        "discrepancies_calculated", "rmse_identities_verified", "rmse_decomposition_verified",
        "contour_comparisons_completed", "edge_comparisons_completed", "paired_configuration_comparisons_completed",
    )) and all((work / PRODUCT_FILES[name]).is_file() for name in COMPARISON_TABLES)
    return dict(rows={name: len(table) for name, table in science.items()} | {"controle_11c": len(inputs.control)},
                digitization_origin=inputs.digitized.digitization_status.value_counts().to_dict(),
                readiness=readiness, vector_verification=vectors)


def run_comparison(inputs, *, rerun=False, refresh_catalog=True):
    """Reuse verified work for an identical source snapshot and scientific recipe."""
    paths = inputs.paths
    base = paths.processed / STAGE
    request = dict(stage=RUN_STAGE, sources=inputs.sources, versions=inputs.versions,
                   strategies=list(STRATEGIES), samples=list(SAMPLES), conventions=CONVENTIONS,
                   eligibility=dict(vertices="measured XY and valid XYZ solution", polygon="complete and valid homologous rings",
                                    edges="two available homologous nonzero segments"),
                   configurations=inputs.configurations.fillna("").to_dict("records"), tolerances=TOLERANCES,
                   code={name: _reference(paths, paths.path(module_path(name))) for name in (
                       "comparacao_planimetrica", "metricas_comparacao", "geometria_digitalizacao", "vetores_digitalizacao",
                   )},
                   dependencies=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                                     shapely=shapely.__version__, geos=shapely.geos_version_string,
                                     rasterio=rasterio.__version__, ogr=ogr_version()))
    if rerun:
        request["attempt"] = uuid4().hex

    def build(work, _):
        start = perf_counter()
        result = _build(inputs, work)
        return result | {"processing_seconds": perf_counter() - start}

    with locked_update(paths, base / ".update") as update:
        verify_sources(paths, inputs.sources)
        run = _publish_artifact(base, request, build)
        verify_sources(paths, inputs.sources)
        if run.manifest["result"]["readiness"]["inputs_ready_for_12b"]:
            _write_pointer(update, base / "current.json", _reference(paths, run.path))
    if refresh_catalog:
        ProductCatalog(paths.root).refresh(planimetric_only=True)
    return run


def verify_comparison(paths, run):
    """Verify the product manifest and its authoritative inputs."""
    verified = _artifact(run.directory)
    if (verified.directory.parent != paths.processed / STAGE or run.manifest != verified.manifest
            or verified.manifest["request"]["stage"] != RUN_STAGE
            or not verified.manifest["result"]["readiness"]["inputs_ready_for_12b"]):
        raise ValueError("Execução 12A incompleta ou incompatível.")
    verify_sources(paths, verified.manifest["request"]["sources"])
    return verified


def planimetric_catalog_entry(paths, *, strict=False):
    pointer = paths.processed / STAGE / "current.json"
    if not pointer.is_file():
        return None
    try:
        run = _artifact(_check_reference(paths, read_json(pointer)).parent, verify=False)
        verify_comparison(paths, run)
    except (OSError, KeyError, TypeError, ValueError):
        if strict:
            raise
        return None
    return dict(execution_id=run.id, versions=run.manifest["request"]["versions"],
                readiness=run.manifest["result"]["readiness"],
                products={name: _reference(paths, run.directory / file) for name, file in PRODUCT_FILES.items()})


def load_current_comparison(root=None):
    """Resolve the science inputs for 12B through the verified catalog."""
    catalog = ProductCatalog(root)
    return _artifact(catalog.resolve_planimetric("manifest", physical=True).parent)


def comparison_table(run, name):
    """Read a scientific comparison CSV with lossless floating-point roundtrips."""
    return pd.read_csv(run.directory / PRODUCT_FILES[name], float_precision="round_trip")
