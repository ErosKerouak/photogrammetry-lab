"""Build immutable, unconfirmed roof digitization proposals from stage 06 and stage 10."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, bounds as window_bounds
from shapely import LineString, Polygon, intersects, linestrings
from shapely.validation import explain_validity

from . import intersecao_raio_mdt
from .armazenamento import file_record, locked_update, read_json
from .catalogo_produtos import ORTHOPHOTO_PRODUCTS, ProductCatalog, _check_reference
from .dados_selecao import CONFIRMED, KEY, PLAN_COLUMNS, VERTEX_COLUMNS, ReviewLog, load_vertices, sensor_point
from .etapa_09a import _write_pointer
from .filtragem_nuvens import _artifact, _publish_artifact
from .fotogrametria import CAM, orientation, pixel_rays
from .intersecao_raio_mdt import BilinearTerrain, TOLERANCES, validate_intersection
from .mosaicos import LocalGrid, project_observed, seam_segments
from .ortorretificacao import PILOT_EXPERIMENT, PRODUCTS, plan_orthophotos, read_terrain
from .reconstrucao_telhados import identity, read_table, require_keys
from .revisao_classificacao import _reference
from .revisao_ortofotos import _current_review, run_references
from .verificacao_ortofotos import approved_check_point_runs

STAGE = "11_digitalizacao"
PILOT_CASES = (("C01", "E01"), ("C06", "E05"))
SELECTION = Path("data/processed/06_selecao_edificacoes")
REPROJECTION_ATOL_PX = 1e-5
VERTEX_KEY = ("experiment", "building_id", "vertex_id")
TASK_KEY = VERTEX_KEY[:2]
CANDIDATE_FIELDS = (
    *VERTEX_KEY, "image", "candidate_id", "observation_id", "observation_origin", "observation_status",
    "history_action", "history_event_id", "col_obs", "row_obs", "root_index", "roots_on_ray", "distance_m",
    "x_ortho_m", "y_ortho_m", "terrain_z_m", "z_ray_m", "vertical_residual_m",
    "col_reprojected", "row_reprojected", "reprojection_error_px", "ray_view_angle_deg",
    "col_ortho", "row_ortho", "individual_valid", "mosaic_valid", "mosaic_image", "mosaic_view_angle_deg",
    "eligible_photos", "compatible", "coverage_state", "seam_distance_m", "seam_search_m", "near_seamline",
    "near_invalid_coverage", "local_photo_count", "local_source_fraction", "local_invalid_fraction",
    "mdt_valid", "mdt_hull", "mdt_direct", "mdt_context", "support_distance_m", "support_max_edge_m", "support_triangle_area_m2",
    "mdt_id", "orthophoto_id", "outside_review_extent",
)
RAY_FIELDS = (
    *VERTEX_KEY, "image", "observation_id", "intersection_state", "root_count", "valid_intervals", "nodata_intervals",
    "coincident_intervals", "camera_x_m", "camera_y_m", "camera_z_m", "ray_vx", "ray_vy", "ray_vz", "ray_view_angle_deg",
    "processing_seconds",
)
_ERRORS = (OSError, KeyError, TypeError, ValueError, RuntimeError)


@dataclass(frozen=True)
class ProposalSettings:
    source_neighborhood_pixels: int = 2
    seam_search_m: float = 2.0
    recognition_radius_m: float = 15.0
    review_margin_m: float = 3.0
    max_review_offset_m: float = 45.0
    control_sample_size: int = 12
    control_seed: int = 11

    def __post_init__(self):
        distances = (self.seam_search_m, self.recognition_radius_m, self.review_margin_m, self.max_review_offset_m)
        if (type(self.source_neighborhood_pixels) is not int or self.source_neighborhood_pixels < 1
                or type(self.control_sample_size) is not int or self.control_sample_size < 0
                or type(self.control_seed) is not int or not np.isfinite(distances).all() or min(distances) <= 0
                or self.recognition_radius_m > self.max_review_offset_m):
            raise ValueError("Parâmetros de vizinhança, enquadramento ou amostragem inválidos.")


@dataclass(frozen=True)
class ProposalPlan:
    ortho: object
    runs: dict
    vertices: dict
    observations: dict
    centers: dict
    sources: dict
    geometry: dict
    review: dict
    settings: ProposalSettings
    intersection_validated: bool

    @property
    def paths(self):
        return self.ortho.paths

    @property
    def base(self):
        return self.paths.processed / STAGE / "proposals"

    @property
    def tasks(self):
        return tuple((name, building) for name in self.runs for building in self.vertices)

    def inventory(self):
        return [
            dict(experiment=experiment, building_id=building, vertices=len(self.vertices[building]),
                 images=" ".join(self.images(experiment)), observations=len(self.observations_for(experiment, building)),
                 mdt_id=Path(self.ortho.sources[experiment]["mdt_manifest"]["path"]).parent.name,
                 orthophoto_id=self.runs[experiment].id)
            for experiment, building in self.tasks
        ]

    def images(self, experiment):
        return tuple(self.runs[experiment].manifest["request"]["photographs"])

    def observations_for(self, experiment, building):
        images = self.images(experiment)
        return [row for row in self.observations[building] if row["image"] in images]


def _load_selection(paths, image_ids):
    inputs = {name: paths.path(SELECTION / filename, strict=True) for name, filename in {
        "vertices": "vertices_referencia.csv", "confirmed": "observacoes_confirmadas.csv",
        "measurements": "plano_medicoes_vertices.csv", "history": "historico_revisao.json",
        "recognition": "edificacoes_candidatas.csv",
    }.items()}
    inputs["approved"] = paths.path(paths.results / SELECTION.name / "edificacoes_aprovadas.csv", strict=True)
    sources = {name: _reference(paths, path) for name, path in inputs.items()}
    read_table(inputs["vertices"], VERTEX_COLUMNS, measurement=True)
    vertices = load_vertices(inputs["vertices"])
    vertices = vertices.loc[vertices.ativo]
    approved = read_table(inputs["approved"], ["building_id", "approved", "contorno_concluido", "vertex_count"])
    recognition = read_table(inputs["recognition"], ["building_id", "x_aprox_m", "y_aprox_m"])
    for table, label in ((approved, "edificações aprovadas"), (recognition, "reconhecimento")):
        require_keys(table, ["building_id"], label)
    if (not approved.approved.eq(True).all() or not approved.contorno_concluido.eq(True).all()
            or not set(approved.building_id) <= set(recognition.building_id) or vertices.empty):
        raise ValueError("As edificações aprovadas precisam de contornos concluídos e centros aproximados.")
    active = vertices.loc[vertices.building_id.isin(approved.building_id)]
    if (not active.contorno_concluido.all() or not all(
            row.vertex_count == active.building_id.eq(row.building_id).sum() >= 3 for row in approved.itertuples())):
        raise ValueError("A contagem dos vértices ativos diverge da aprovação da seleção.")
    planned = read_table(inputs["measurements"], PLAN_COLUMNS, measurement=True)
    confirmed = read_table(inputs["confirmed"], PLAN_COLUMNS, measurement=True)
    require_keys(planned, KEY, "plano de medições")
    require_keys(confirmed, KEY, "observações confirmadas")
    measured = planned.loc[planned.status.isin(CONFIRMED)]
    compare = [*KEY, "status", "origem", "col_obs", "row_obs"]
    active_keys = set(vertices[KEY[:2]].itertuples(index=False, name=None))
    if (not confirmed.status.isin(CONFIRMED).all() or not confirmed.image.isin(image_ids).all()
            or set(confirmed[KEY[:2]].itertuples(index=False, name=None)) - active_keys
            or not confirmed[compare].sort_values(KEY).reset_index(drop=True).equals(
                measured[compare].sort_values(KEY).reset_index(drop=True))
            or not all(sensor_point(c, r) for c, r in confirmed[["col_obs", "row_obs"]].to_numpy(float))):
        raise ValueError("Os pixels confirmados divergem das medições vigentes ou do sensor original.")

    history = ReviewLog.current(ReviewLog(inputs["history"]).load())
    orders = {name: group[["vertex_id", "ordem"]].rename(columns={"ordem": "vertex_order"}).to_dict("records")
              for name, group in active.groupby("building_id", sort=False)}
    selected = {name: [] for name in orders}
    for obs in confirmed.sort_values(KEY).to_dict("records"):
        building = obs["building_id"]
        if building not in selected:
            continue
        key = tuple(obs[field] for field in KEY)
        event = history.get(key)
        revision = (event.get("revisao_07f") or {}) if event else {}
        if event is not None and (
            event.get("status") != obs["status"] or event.get("origem") != obs["origem"]
            or not np.allclose([event.get("col_obs"), event.get("row_obs")], [obs["col_obs"], obs["row_obs"]],
                               atol=1e-8, rtol=0)
        ):
            raise ValueError(f"O histórico da observação {key} diverge dos pixels confirmados.")
        evidence = {field: obs[field] for field in compare}
        evidence.update(history_action=event.get("acao") if event else (
                            "reference_contour" if obs["origem"] == "referencia" else None),
                        history_event_id=revision.get("event_id") or (identity(evidence | {"action": event.get("acao")})
                                                                       if event else None))
        selected[building].append(evidence | {"observation_id": identity(evidence)})
    centers = {
        name: tuple(map(float, recognition.set_index("building_id").loc[name, ["x_aprox_m", "y_aprox_m"]]))
        for name in orders
    }
    if not np.isfinite(list(centers.values())).all():
        raise ValueError("Os centros do reconhecimento precisam conter coordenadas locais finitas.")
    for reference in sources.values():
        _check_reference(paths, reference)
    return orders, selected, centers, sources


def plan_proposals(root=None, settings=ProposalSettings()):
    """Audit approved products and read only original confirmed observations as geometric inputs."""
    ortho = plan_orthophotos(root)
    runs = approved_check_point_runs(ortho)
    paths = ortho.paths
    catalog = ProductCatalog(paths.root)
    stage_review = _current_review(paths)
    record, review_path, _, _ = stage_review
    references = run_references(paths, runs)
    if record["runs"] != references:
        raise ValueError("A revisão 10 mudou durante a auditoria.")
    for experiment, run in runs.items():
        products = catalog.list_products(experiment)
        for key in ORTHOPHOTO_PRODUCTS:
            if not products[key]["available"] or products[key]["manifest"] != references[experiment]:
                raise ValueError(f"Produto da ortofoto indisponível ou divergente em {experiment}/{key}.")
        # collect_runs has already verified every physical file in the orthophoto manifest.
        if run.manifest["request"]["source"] != ortho.sources[experiment]:
            raise ValueError(f"A ortofoto e o MDT aprovado de {experiment} divergem.")
    inputs = _load_selection(paths, tuple(ortho.exterior.index))
    geometry = dict(
        authority=ortho.authority, camera=asdict(CAM), mode="direct", lens=True, fixed_eops=True,
        rotation_order="R(kappa) @ R(phi) @ R(omega)", unit="metre",
        versions=ortho.dependencies, numerics=TOLERANCES | {"reprojection_atol_px": REPROJECTION_ATOL_PX},
        science_code={path.name: file_record(path)["sha256"] for path in (
            Path(__file__), Path(intersecao_raio_mdt.__file__),
        )},
    )
    review = dict(manifest=_reference(paths, review_path), current=_reference(paths, review_path.parent / "current.json"),
                  catalog=_reference(paths, paths.catalog), policy_current=record["policy_current"], report=record["report"])
    return ProposalPlan(ortho, runs, *inputs, geometry, review, settings, validate_intersection())


class MosaicAudit:
    """Read radiometry and seam edges through bounded windows on the approved grid."""

    def __init__(self, stack, run, grid, settings):
        self.grid, self.settings = grid, settings
        self.codes = {photo["code"]: name for name, photo in run.manifest["request"]["photographs"].items()}
        self.code_by_image = {image: code for code, image in self.codes.items()}
        self.mosaic, self.source, self.validity, self.angle, self.views = (
            stack.enter_context(rasterio.open(run.directory / PRODUCTS[name])) for name in (
                "orthophoto", "orthophoto_source", "orthophoto_validity", "orthophoto_angle", "orthophoto_view_count",
            )
        )
        self.individual = {image: stack.enter_context(rasterio.open(run.directory / image / "ortoimagem.tif"))
                           for image in self.codes.values()}
        for raster in (self.mosaic, self.source, self.validity, self.angle, self.views, *self.individual.values()):
            if LocalGrid.from_dataset(raster, grid.origin) != grid:
                raise ValueError("Os rasters de proveniência e as ortoimagens precisam da mesma grade.")
        self.valid_band = self.validity.descriptions.index("valid") + 1
        self.radius_px = settings.source_neighborhood_pixels
        self.search_m = max(settings.seam_search_m, self.radius_px * grid.resolution)

    def source_window(self, window):
        source = self.source.read(1, window=window)
        valid = self.validity.read(self.valid_band, window=window) > 0
        if (not np.array_equal(valid, source > 0)
                or not np.array_equal(valid, self.mosaic.dataset_mask(window=window) > 0)
                or set(np.unique(source)) - {0, *self.codes}):
            raise ValueError("Códigos radiométricos incompatíveis com as máscaras da ortofoto.")
        subgrid = LocalGrid(tuple(window_bounds(window, self.mosaic.transform)), self.grid.resolution, self.grid.origin)
        return source, seam_segments(subgrid, source)

    def sample(self, image, x, y):
        col, row = ~self.mosaic.transform @ (x, y)
        i, j = int(np.floor(row)), int(np.floor(col))
        result = dict(col_ortho=col - .5, row_ortho=row - .5, individual_valid=False, mosaic_valid=False,
                      compatible=False, coverage_state="invalid_coverage", seam_search_m=self.search_m,
                      near_seamline=False, near_invalid_coverage=True)
        height, width = self.grid.shape
        if not (0 <= i < height and 0 <= j < width):
            return result

        radius = max(self.radius_px, int(np.ceil(self.search_m / self.grid.resolution))) + 1
        top, left = max(i - radius, 0), max(j - radius, 0)
        bottom, right = min(i + radius + 1, height), min(j + radius + 1, width)
        window = Window(left, top, right - left, bottom - top)
        source, seams = self.source_window(window)
        code = int(source[i - top, j - left])
        if len(seams):
            nearest = np.clip([x, y], seams.min(axis=1), seams.max(axis=1))
            distance = float(np.linalg.norm(nearest - [x, y], axis=1).min())
            distance = distance if distance <= self.search_m else None
        else:
            distance = None

        offsets = np.arange(-self.radius_px, self.radius_px + 1)
        cc, rr = np.meshgrid(j + offsets, i + offsets)
        neighborhood = np.hypot(cc + .5 - col, rr + .5 - row) <= self.radius_px
        inside = neighborhood & (rr >= top) & (rr < bottom) & (cc >= left) & (cc < right)
        local_codes = source[rr[inside] - top, cc[inside] - left]
        valid_count = int(np.count_nonzero(local_codes))
        size = int(neighborhood.sum())
        individual_valid = bool(self.individual[image].dataset_mask(window=Window(j, i, 1, 1))[0, 0])
        point_window = Window(j, i, 1, 1)
        angle = float(self.angle.read(1, window=point_window)[0, 0]) if code else None
        views = int(self.views.read(1, window=point_window)[0, 0])
        if (bool(views) != bool(code) or views > len(self.codes)
                or (code and (not np.isfinite(angle) or not 0 <= angle <= 90))):
            raise ValueError("Ângulo ou quantidade de fotografias incompatíveis com a proveniência.")
        compatible = individual_valid and self.codes.get(code) == image
        coverage = "compatible" if compatible else "source_mismatch" if individual_valid and code else "invalid_coverage"
        return result | dict(
            individual_valid=individual_valid, mosaic_valid=bool(code), mosaic_image=self.codes.get(code),
            mosaic_view_angle_deg=angle, eligible_photos=views, compatible=compatible, coverage_state=coverage,
            seam_distance_m=distance, near_seamline=distance is not None and distance <= self.radius_px * self.grid.resolution,
            near_invalid_coverage=valid_count < size, local_photo_count=int(len(set(local_codes) - {0})),
            local_source_fraction=float(np.count_nonzero(local_codes == self.code_by_image[image]) / size),
            local_invalid_fraction=(size - valid_count) / size,
        )


def _ray_vectors(plan, observations):
    rays = {}
    for image, group in pd.DataFrame(observations).groupby("image", sort=False):
        center, _ = orientation(plan.ortho.exterior, image)
        directions = pixel_rays(plan.ortho.exterior, image, group.col_obs.to_numpy(float), group.row_obs.to_numpy(float),
                                mode="direct", lens=True)
        if not np.allclose(np.linalg.norm(directions, axis=1), 1, rtol=0, atol=TOLERANCES["unit_direction_atol"]):
            raise ValueError(f"Os raios de {image} precisam ser unitários.")
        rays.update({obs: (center, direction) for obs, direction in zip(group.observation_id, directions, strict=True)})
    return rays


def _terrain_evidence(terrain, flags, support, x, y):
    i, j = terrain.grid.pixel(x, y)
    values = support.read(window=Window(j, i, 1, 1), masked=True)[:, 0, 0].astype(float).filled(np.nan)
    return dict(
        mdt_valid=True, mdt_hull=bool(flags["hull"][i, j]), mdt_direct=bool(flags["direct"][i, j]),
        mdt_context=bool(flags["context"][i, j]),
    ) | {key: float(value) if np.isfinite(value) else None for key, value in zip(
        ("support_distance_m", "support_max_edge_m", "support_triangle_area_m2"), values, strict=True,
    )}


def _candidates_for_ray(plan, experiment, obs, center, direction, terrain, flags, support, mosaic, execution_id):
    start = perf_counter()
    building, vertex, image = (obs[k] for k in KEY)
    keys = dict(experiment=experiment, building_id=building, vertex_id=vertex, image=image,
                observation_id=obs["observation_id"])
    intersections = terrain.intersect(center, direction)
    angle = float(np.degrees(np.arctan2(np.linalg.norm(direction[:2]), -direction[2])))
    candidates = []
    if intersections.hits:
        xyz = np.asarray([hit.xyz for hit in intersections.hits])
        mapped, _, _, _ = project_observed(plan.ortho.exterior, image, xyz)
        reprojection = np.linalg.norm(mapped.observed - [obs["col_obs"], obs["row_obs"]], axis=1)
        if len(reprojection) != len(xyz) or not np.isfinite(reprojection).all() or (reprojection > REPROJECTION_ATOL_PX).any():
            raise ValueError(f"A reprojeção numérica do raio de {building}/{vertex}/{image} divergiu da observação.")
        for i, hit in enumerate(intersections.hits):
            x, y, z_ray = hit.xyz
            candidate_id = identity({"execution_id": execution_id, "observation_id": obs["observation_id"], "root": i + 1})
            outside = np.linalg.norm(np.array([x, y]) - plan.centers[building]) > plan.settings.max_review_offset_m
            candidates.append(keys | dict(
                candidate_id=candidate_id, observation_origin=obs["origem"], observation_status=obs["status"],
                history_action=obs["history_action"], history_event_id=obs["history_event_id"],
                col_obs=obs["col_obs"], row_obs=obs["row_obs"], root_index=i + 1, roots_on_ray=len(xyz),
                distance_m=hit.distance_m, x_ortho_m=x, y_ortho_m=y, terrain_z_m=hit.terrain_z_m, z_ray_m=z_ray,
                vertical_residual_m=hit.vertical_residual_m, col_reprojected=float(mapped.observed[i, 0]),
                row_reprojected=float(mapped.observed[i, 1]), reprojection_error_px=float(reprojection[i]),
                ray_view_angle_deg=angle, outside_review_extent=bool(outside),
                mdt_id=Path(plan.ortho.sources[experiment]["mdt_manifest"]["path"]).parent.name,
                orthophoto_id=plan.runs[experiment].id,
            ) | mosaic.sample(image, x, y) | _terrain_evidence(terrain, flags, support, x, y))
    ray = keys | dict(
        intersection_state=intersections.state, root_count=len(candidates),
        valid_intervals=intersections.valid_intervals, nodata_intervals=intersections.nodata_intervals,
        coincident_intervals=_list_json(intersections.coincident_intervals),
        camera_x_m=center[0], camera_y_m=center[1], camera_z_m=center[2],
        ray_vx=direction[0], ray_vy=direction[1], ray_vz=direction[2], ray_view_angle_deg=angle,
        processing_seconds=perf_counter() - start,
    )
    return candidates, ray


def _vertex_proposal(vertex, candidates, rays):
    compatible = [candidate for candidate in candidates if candidate["compatible"]]
    near = any(c["near_seamline"] for c in compatible)
    across_cell = any(r["intersection_state"] in {"multiple", "coincident"} for r in rays)
    ambiguous = len(compatible) > 1 or across_cell
    primary = compatible[0] if len(compatible) == 1 and not ambiguous else None
    if not rays:
        state = "no_observation"
    elif len(compatible) > 1:
        state = "multiple_candidates"
    elif compatible:
        state = "ray_ambiguity_review" if ambiguous else "seamline_review" if near else "unique_candidate"
    elif any(c["coverage_state"] == "source_mismatch" for c in candidates):
        state = "source_mismatch"
    elif candidates:
        state = "invalid_coverage"
    else:
        state = "no_intersection"
    return vertex | dict(
        observation_count=len(rays), intersection_count=len(candidates), compatible_count=len(compatible),
        candidate_ids=_list_json(c["candidate_id"] for c in candidates),
        compatible_ids=_list_json(c["candidate_id"] for c in compatible),
        main_candidate_id=primary["candidate_id"] if primary else None,
        proposed_x_m=primary["x_ortho_m"] if primary else None, proposed_y_m=primary["y_ortho_m"] if primary else None,
        proposed_col=primary["col_ortho"] if primary else None, proposed_row=primary["row_ortho"] if primary else None,
        proposed_image=primary["image"] if primary else None, geometric_state=state, ambiguous=ambiguous,
        multiple_intersections=across_cell, near_seamline=near,
        near_invalid_coverage=any(c["near_invalid_coverage"] for c in compatible),
        manual_required=not compatible, review_required=True, review_status="pending",
        view_angle_deg=float(np.median([r["ray_view_angle_deg"] for r in rays])) if rays else None,
    )


def _list_json(values):
    return json.dumps(list(values), ensure_ascii=False, allow_nan=False)


def _review_window(center, candidates, grid, settings):
    center = np.array(center)
    usable = np.asarray([[c["x_ortho_m"], c["y_ortho_m"]] for c in candidates if not c["outside_review_extent"]])
    lo = center - settings.recognition_radius_m
    hi = center + settings.recognition_radius_m
    if usable.size:
        lo = np.minimum(lo, usable.min(axis=0) - settings.review_margin_m)
        hi = np.maximum(hi, usable.max(axis=0) + settings.review_margin_m)
    return grid.window_for((*lo, *hi))


def proposal_edges(proposals):
    """Return only edges whose adjacent active vertices have a principal proposal."""
    vertices = [(row["vertex_id"], (row["proposed_x_m"], row["proposed_y_m"])) for row in proposals]
    return [(ka, kb, a, b) for (ka, a), (kb, b) in zip(vertices, vertices[1:] + vertices[:1], strict=True)
            if np.isfinite(np.array([a, b], dtype=float)).all()]


def _contour_diagnostics(proposals, seams):
    edges = proposal_edges(proposals)
    lines = [(ka, kb, LineString([a, b])) for ka, kb, a, b in edges]
    lengths = [line.length for _, _, line in lines]
    zero_edges = sum(length <= TOLERANCES["duplicate_distance_m"] for length in lengths)
    coordinates = np.array([(r["proposed_x_m"], r["proposed_y_m"]) for r in proposals], dtype=float)
    present = coordinates[np.isfinite(coordinates).all(axis=1)]
    paired = np.linalg.norm(present[:, None] - present[None, :], axis=-1)
    duplicates = int(np.triu(paired <= TOLERANCES["duplicate_distance_m"], 1).sum())
    crossings = sum(
        a.intersects(b) for i, (ka, kb, a) in enumerate(lines) for kc, kd, b in lines[i + 1:]
        if not {ka, kb} & {kc, kd}
    )
    seam_segments_hit = sum(bool(intersects(seams, line).any()) for _, _, line in lines) if len(seams) else 0
    complete = len(present) == len(proposals) >= 3
    polygon = Polygon(coordinates) if complete else None
    valid = bool(complete and polygon.is_valid and polygon.area > 0 and not duplicates and not zero_edges)
    return dict(
        contour_complete=complete, contour_diagnostically_valid=valid, suggested_edges=len(edges),
        zero_length_edges=zero_edges, duplicate_vertex_pairs=duplicates, self_intersections=crossings,
        edges_crossing_seams=seam_segments_hit, suggested_edge_length_m=sum(lengths),
        area_m2=polygon.area if complete else None, perimeter_m=polygon.length if complete else None,
        contour_diagnostic=explain_validity(polygon) if complete else "Contorno incompleto",
    )


def _case_request(plan, experiment, building):
    return dict(
        stage="11a_proposal_case", experiment=experiment, building_id=building, geometry=plan.geometry,
        orthophoto=_reference(plan.paths, plan.runs[experiment].path),
        terrain=plan.ortho.sources[experiment],
        vertices=plan.vertices[building], observations=plan.observations_for(experiment, building),
        recognition_center=plan.centers[building],
        parameters={key: value for key, value in asdict(plan.settings).items() if not key.startswith("control_")},
    )


def _build_case(plan, request, execution_id, runtime, work):
    start = perf_counter()
    experiment, building = request["experiment"], request["building_id"]
    terrain, flags, support, mosaic, vectors = runtime
    by_vertex = {row["vertex_id"]: ([], []) for row in request["vertices"]}
    for obs in request["observations"]:
        center, direction = vectors[obs["observation_id"]]
        solutions, ray = _candidates_for_ray(
            plan, experiment, obs, center, direction, terrain, flags, support, mosaic, execution_id,
        )
        candidates, rays = by_vertex[obs["vertex_id"]]
        candidates.extend(solutions)
        rays.append(ray)
    keys = dict(experiment=experiment, building_id=building)
    proposals = [_vertex_proposal(keys | vertex, *by_vertex[vertex["vertex_id"]]) for vertex in request["vertices"]]
    candidates = [row for group, _ in by_vertex.values() for row in group]
    rays = [row for _, group in by_vertex.values() for row in group]
    window = _review_window(plan.centers[building], candidates, mosaic.grid, plan.settings)
    source, seams = mosaic.source_window(window)
    queue = keys | dict(
        ordered_vertex_ids=_list_json(r["vertex_id"] for r in proposals), expected_vertices=len(proposals),
        vertices_with_compatible=sum(bool(r["compatible_count"]) for r in proposals),
        ambiguous_vertices=sum(r["ambiguous"] for r in proposals), manual_vertices=sum(r["manual_required"] for r in proposals),
        seamline_vertices=sum(r["near_seamline"] for r in proposals), review_status="pending",
        images=_list_json(plan.images(experiment)),
        contributing_images=_list_json(mosaic.codes[int(code)] for code in np.unique(source) if code),
        compatible_ids=_list_json(c["candidate_id"] for c in candidates if c["compatible"]),
        extreme_candidate_ids=_list_json(c["candidate_id"] for c in candidates if c["outside_review_extent"]),
        review_bounds=_list_json(window_bounds(window, mosaic.mosaic.transform)),
        orthophoto_id=plan.runs[experiment].id, proposal_case_id=execution_id,
    )
    contour = keys | _contour_diagnostics(proposals, linestrings(seams))
    for name, table in (
        ("candidatos", pd.DataFrame(candidates, columns=CANDIDATE_FIELDS)), ("raios", pd.DataFrame(rays, columns=RAY_FIELDS)),
        ("propostas", pd.DataFrame(proposals)), ("fila_revisao", pd.DataFrame([queue])), ("contornos", pd.DataFrame([contour])),
    ):
        table.to_csv(work / f"{name}.csv", index=False)
    return dict(vertices=len(proposals), observations=len(rays), candidates=len(candidates), processing_seconds=perf_counter() - start)


def select_control_sample(proposals, count, seed):
    """Balance configuration, roof, view angle and seam proximity without reference errors."""
    fields = [*VERTEX_KEY, "view_angle_deg", "near_seamline"]
    rows = proposals.loc[:, fields].to_dict("records")
    median = proposals.view_angle_deg.median()
    for row in rows:
        angle = row["view_angle_deg"]
        row["view_class"] = "unknown" if pd.isna(angle) else "lower" if angle <= median else "higher"
        row["show_proposals"] = False
        row["control_seed"] = seed
    strata = ("experiment", "building_id", "near_seamline", "view_class")
    tally = Counter()
    selected = []
    for _ in range(min(count, len(rows))):
        row = min(rows, key=lambda item: (
            tally["experiment", item["experiment"]],
            sum(tally[field, item[field]] for field in strata[1:]),
            identity([seed, *(item[field] for field in VERTEX_KEY)]),
        ))
        rows.remove(row)
        tally.update((field, row[field]) for field in strata)
        selected.append(row)
    return pd.DataFrame(selected, columns=[*fields, "view_class", "show_proposals", "control_seed"])


def _build_batch(plan, tasks, kind, work, execution_id):
    tables = {}
    for name in ("candidatos", "raios", "propostas", "fila_revisao", "contornos"):
        tables[name] = pd.concat([artifact.table(name) for artifact in tasks.values()], ignore_index=True)
    candidates, rays, proposals, queue, contours = (tables[name] for name in (
        "candidatos", "raios", "propostas", "fila_revisao", "contornos",
    ))
    require_keys(candidates, ["candidate_id"], "candidatos")
    require_keys(rays, [*VERTEX_KEY, "image"], "raios")
    require_keys(proposals, list(VERTEX_KEY), "propostas")
    require_keys(queue, list(TASK_KEY), "fila de revisão")
    require_keys(contours, list(TASK_KEY), "contornos")
    planned = [(name, building, r["vertex_id"], r["vertex_order"]) for name, building in tasks
               for r in plan.vertices[building]]
    if list(proposals[[*VERTEX_KEY, "vertex_order"]].itertuples(index=False, name=None)) != planned:
        raise ValueError("A ordem ou a composição das propostas diverge da fila planejada.")
    compatible_ids = set(candidates.loc[candidates.compatible.eq(True), "candidate_id"])
    if (len(queue) != len(tasks) or not set(proposals.main_candidate_id.dropna()) <= compatible_ids
            or not proposals.review_status.eq("pending").all() or not queue.review_status.eq("pending").all()):
        raise ValueError("A fila contém propostas incompletas, incompatíveis ou em revisão.")
    queue["proposal_run_id"] = execution_id
    tables["amostra_controle"] = select_control_sample(
        proposals, plan.settings.control_sample_size if kind == "production" else 0, plan.settings.control_seed,
    )
    for name, table in tables.items():
        table.to_csv(work / f"{name}.csv", index=False)
    max_reprojection = candidates.reprojection_error_px.max()
    max_vertical = candidates.vertical_residual_m.abs().max()
    return dict(
        processed_digitization_cases=len(proposals), generated_review_tasks=len(queue),
        candidates=len(candidates), compatible_candidates=len(compatible_ids),
        cases_with_compatible_candidates=int(proposals.compatible_count.gt(0).sum()),
        cases_with_unique_candidate=int(proposals.compatible_count.eq(1).sum()),
        cases_with_principal_suggestion=int(proposals.main_candidate_id.notna().sum()),
        cases_with_multiple_candidates=int(proposals.compatible_count.gt(1).sum()),
        cases_with_ambiguity=int(proposals.ambiguous.sum()), cases_near_seamlines=int(proposals.near_seamline.sum()),
        cases_without_candidates=int(proposals.manual_required.sum()),
        max_reprojection_px=None if pd.isna(max_reprojection) else float(max_reprojection),
        max_vertical_residual_m=None if pd.isna(max_vertical) else float(max_vertical),
        orthorectification_consistency_verified=bool(plan.ortho.pipeline_validated
            and (pd.isna(max_reprojection) or max_reprojection <= REPROJECTION_ATOL_PX)
            and (pd.isna(max_vertical) or max_vertical <= TOLERANCES["vertical_residual_atol_m"])),
        human_confirmed_measurements=int(proposals.review_status.eq("confirmed").sum()),
        science_seconds=sum(task.manifest["result"]["processing_seconds"] for task in tasks.values()),
    )


def _tasks_for(plan, mode, experiments, buildings, pilots):
    if mode == "pilot":
        tasks = tuple(dict.fromkeys(tuple(pair) for pair in pilots))
        if not tasks or not set(tasks) <= set(plan.tasks) or experiments is not None or buildings is not None:
            raise ValueError("Selecione os pilotos por pares vigentes de configuração e edificação.")
        return tasks
    if mode != "production":
        raise ValueError("O processamento admite os modos pilot e production.")
    names = set(plan.runs if experiments is None else experiments)
    roofs = set(plan.vertices if buildings is None else buildings)
    if not names or not roofs or not names <= plan.runs.keys() or not roofs <= plan.vertices.keys():
        raise ValueError("Selecione configurações e edificações vigentes.")
    return tuple(task for task in plan.tasks if task[0] in names and task[1] in roofs)


def _check_source_snapshot(plan):
    for reference in (*plan.sources.values(), plan.review["current"], plan.review["catalog"],
                      plan.review["policy_current"], plan.ortho.authority["eop"]):
        _check_reference(plan.paths, reference)
    for experiment, run in plan.runs.items():
        if experiment != PILOT_EXPERIMENT:
            pointer = run.directory.parent / "current.json"
            if read_json(pointer) != _reference(plan.paths, run.path):
                raise ValueError(f"A ortofoto de {experiment} mudou desde a auditoria.")


def run_proposals(plan, mode, *, experiments=None, buildings=None, pilot_cases=PILOT_CASES,
                  rerun=False, continue_on_error=True, progress=print):
    """Process each roof independently and publish only complete selected batches."""
    _check_source_snapshot(plan)
    started = perf_counter()
    tasks = _tasks_for(plan, mode, experiments, buildings, pilot_cases)
    requests = {task: _case_request(plan, *task) for task in tasks}
    observations = {obs["observation_id"]: obs for request in requests.values() for obs in request["observations"]}
    vectors = _ray_vectors(plan, list(observations.values())) if observations else {}
    completed, failures = {}, {}
    for experiment in dict.fromkeys(name for name, _ in tasks):
        with ExitStack() as stack:
            runtime = None
            for task in (pair for pair in tasks if pair[0] == experiment):
                _, building = task
                request = requests[task]
                base = plan.base / "cases" / experiment / building

                def build(work, execution_id):
                    nonlocal runtime
                    if runtime is None:
                        source = plan.ortho.sources[experiment]
                        grid, values, flags = read_terrain(plan.paths, source, plan.ortho.settings.origin)
                        support = stack.enter_context(rasterio.open(_check_reference(plan.paths, source["mdt_support"])))
                        mosaic = MosaicAudit(stack, plan.runs[experiment], plan.ortho.grid, plan.settings)
                        runtime = BilinearTerrain(grid, values), flags, support, mosaic, vectors
                    return _build_case(plan, request, execution_id, runtime, work)

                try:
                    if progress:
                        progress(f"{experiment}/{building}")
                    with locked_update(plan.paths, base / ".update"):
                        completed[task] = _publish_artifact(base, request | ({"attempt": uuid4().hex} if rerun else {}), build)
                except _ERRORS as error:
                    failures["/".join(task)] = str(error)
                    if not continue_on_error:
                        raise
    if failures:
        return None, failures

    request = dict(
        stage="11a_proposal_batch", kind=mode, source_tables=plan.sources, review=plan.review["manifest"],
        cases={"/".join(task): _reference(plan.paths, completed[task].path) for task in tasks},
        case_order=["/".join(task) for task in tasks], settings=asdict(plan.settings),
        geometry=plan.geometry, reference_xyz_used=False,
    )
    ordered = {task: completed[task] for task in tasks}
    with locked_update(plan.paths, plan.base / ".update") as update:
        _check_source_snapshot(plan)
        batch = _publish_artifact(plan.base, request, lambda work, eid: _build_batch(plan, ordered, mode, work, eid))
        if mode == "pilot" or tasks == plan.tasks:
            _write_pointer(update, plan.base / f"{mode}_current.json", _reference(plan.paths, batch.path))
    if progress:
        progress(f"{mode} · {len(tasks)} tarefas · {perf_counter() - started:.2f} s")
    return batch, failures


def load_proposals(plan, kind):
    """Return the digest-verified current batch and verify its dependencies."""
    if kind not in {"pilot", "production"}:
        raise ValueError("Consulte os produtos pilot ou production.")
    pointer = plan.base / f"{kind}_current.json"
    if not pointer.is_file():
        return None
    path = _check_reference(plan.paths, read_json(pointer))
    if path.parent.parent != plan.base:
        raise ValueError("O registro aponta para fora dos produtos de propostas.")
    artifact = _artifact(path.parent)
    request = artifact.manifest["request"]
    tasks = tuple(tuple(key.split("/")) for key in request["case_order"])
    if (request["stage"] != "11a_proposal_batch" or request["kind"] != kind or request["source_tables"] != plan.sources
            or request["review"] != plan.review["manifest"] or request["settings"] != asdict(plan.settings)
            or request["geometry"] != plan.geometry or set(tasks) - set(plan.tasks)
            or (kind == "production" and tasks != plan.tasks)):
        return None
    for experiment, building in tasks:
        ref = request["cases"][f"{experiment}/{building}"]
        child = _artifact(_check_reference(plan.paths, ref).parent)
        old = {key: value for key, value in child.manifest["request"].items() if key != "attempt"}
        if identity(old) != identity(_case_request(plan, experiment, building)):
            return None
    return artifact


def proposal_status(plan, *, production=None, pilot=None):
    """Derive review readiness from verified results and complete queue coverage."""
    latest = production or pilot
    result = latest.manifest["result"] if latest else {}
    cases = set(production.manifest["request"]["case_order"]) if production else set()
    pilot_cases = set(pilot.manifest["request"]["case_order"]) if pilot else set()
    vertices = sum(map(len, plan.vertices.values()))
    expected = len(plan.runs) * vertices
    status = dict(
        inputs_10_valid=bool(plan.runs and plan.ortho.ready),
        all_orthophotos_approved=bool(plan.runs), all_mdts_approved=plan.ortho.inputs_valid,
        confirmed_observations_available=any(plan.observations.values()),
        ray_mdt_intersection_validated=plan.intersection_validated,
        orthorectification_consistency_verified=result.get("orthorectification_consistency_verified", False),
        reference_xyz_used=False, pilot_simple_completed="/".join(PILOT_CASES[0]) in pilot_cases,
        pilot_complex_completed="/".join(PILOT_CASES[1]) in pilot_cases,
        expected_experiments=len(plan.runs), expected_buildings=len(plan.vertices), expected_active_vertices=vertices,
        expected_digitization_cases=expected, expected_review_tasks=len(plan.tasks),
        all_experiments_independent=len({entry["mdt_manifest"]["sha256"] for entry in plan.ortho.sources.values()}) == len(plan.runs),
        source_products_preserved=bool(plan.runs and plan.ortho.inputs_valid),
        proposal_provenance_available=bool(latest and latest.manifest["request"]["cases"]),
    )
    status.update({key: result.get(key, 0) for key in (
        "processed_digitization_cases", "cases_with_compatible_candidates", "cases_with_unique_candidate",
        "cases_with_multiple_candidates", "cases_with_ambiguity", "cases_near_seamlines", "cases_without_candidates",
        "generated_review_tasks", "human_confirmed_measurements",
    )})
    status["inputs_ready_for_11b"] = bool(
        status["inputs_10_valid"] and status["ray_mdt_intersection_validated"]
        and status["orthorectification_consistency_verified"] and status["all_experiments_independent"]
        and status["proposal_provenance_available"] and cases == {"/".join(pair) for pair in plan.tasks}
        and status["processed_digitization_cases"] == expected and status["generated_review_tasks"] == len(plan.tasks)
    )
    return status
