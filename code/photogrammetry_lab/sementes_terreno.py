"""Propose vertical populations and record independent human ground reviews."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.ndimage import label
from scipy.spatial import cKDTree

from .armazenamento import file_record, json_text, locked_update, read_json
from .catalogo_produtos import ProductCatalog, _check_reference, _status
from .caracterizacao_terreno import open_vertices
from .etapa_09a import (
    EXPERIMENTS,
    PILOT_EXPERIMENTS,
    STAGE,
    _catalog_source,
    _write_pointer,
    analysis_reference,
    cell_references,
    input_cloud,
    load_analysis,
    load_arrays,
)
from .filtragem_nuvens import _artifact, _publish_artifact
from .reconstrucao_telhados import identity
from .revisao_sfm import APPROVED

DECISIONS = ("pending", "confirmed_ground", "non_ground", "ambiguous", "unobserved", "deferred")
PURPOSES = ("initial_surface", "validation", "additional_review")
POPULATION_METHOD = "dominant_contiguous_occupied_bins_v1"


@dataclass(frozen=True)
class SeedCriteria:
    minimum_points: int
    iqr_max_metres: float
    relief_max_metres: float
    neighbors: int = 3
    minimum_band_fraction: float = 0.70

    def __post_init__(self):
        if type(self.minimum_points) is not int or self.minimum_points < 2 or not 1 <= self.neighbors <= 8:
            raise ValueError("Suporte inteiro inválido para as propostas.")
        if (
            any(not np.isfinite(v) or v <= 0 for v in (self.iqr_max_metres, self.relief_max_metres))
            or not 0.5 < self.minimum_band_fraction <= 1
        ):
            raise ValueError("Limites da proposta inválidos.")


EXPLORATORY_CRITERIA = {
    "restrito": SeedCriteria(20, 0.15, 0.25),
    "intermediario": SeedCriteria(10, 0.30, 0.50),
    "amplo": SeedCriteria(5, 0.50, 1.00),
}


def propose(arrays, criteria):
    """Flag a dominant supported population for review, without assigning class labels."""
    mass = np.nan_to_num(arrays["dominant_fraction"]) * arrays["count"]
    return (
        (arrays["count"] >= criteria.minimum_points)
        & (mass >= criteria.minimum_points - 1e-8)
        & (arrays["z_iqr"] <= criteria.iqr_max_metres)
        & (arrays["local3_neighbors"] >= criteria.neighbors)
        & (arrays["local3_relief_residual"] <= criteria.relief_max_metres)
        & (arrays["dominant_fraction"] >= criteria.minimum_band_fraction)
        & (arrays["lower_separated_points"] == 0)
        & (arrays["vertical_peaks"] == 1)
    )


def _proposal_id(analysis, arrays, criteria, proposed):
    bands = np.column_stack((arrays["band_z_min"][proposed], arrays["band_z_max"][proposed])).astype("<f8")
    return identity(
        dict(
            analysis_id=analysis.id,
            criteria=asdict(criteria),
            method=POPULATION_METHOD,
            cells_sha256=sha256(np.packbits(proposed).tobytes()).hexdigest(),
            bands_sha256=sha256(bands.tobytes()).hexdigest(),
        )
    )


def sensitivity(analysis, arrays, criteria=EXPLORATORY_CRITERIA):
    rows = []
    for name, rule in criteria.items():
        mask = propose(arrays, rule)
        rows.append(
            dict(
                combination=name,
                proposal_id=_proposal_id(analysis, arrays, rule, mask),
                **asdict(rule),
                proposed_cells=int(mask.sum()),
                proposed_main_cells=int((mask & (arrays["main_count"] > 0)).sum()),
                assessed_cells=int((arrays["count"] > 0).sum()),
                separated_lower_cells=int((arrays["lower_separated_points"] > 0).sum()),
            )
        )
    return pd.DataFrame(rows)


def _required_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Informe {label}.")
    return value.strip()


def select_seed_policy(
    plan, *, combination, pilot_analyses, reviewer, notes, distance_metres, minimum_main_fraction
):
    """Bind one explicitly selected methodology and support criterion to all pilots."""
    plan.require_ready()
    reviewer, notes = _required_text(reviewer, "o revisor"), _required_text(
        notes, "a justificativa dos pilotos"
    )
    if (
        combination not in EXPLORATORY_CRITERIA
        or not np.isfinite(distance_metres)
        or distance_metres <= 0
        or not 0 < minimum_main_fraction <= 1
    ):
        raise ValueError(
            "Selecione a combinação e os critérios de distância e cobertura para a área principal."
        )
    pilot_refs, proposals = {}, {}
    rule = EXPLORATORY_CRITERIA[combination]
    for name in PILOT_EXPERIMENTS:
        run = load_analysis(plan, name)
        if run is None or pilot_analyses.get(name) != run.id:
            raise ValueError(f"Informe o ID vigente do piloto revisado de {name}.")
        arrays = load_arrays(run)
        pilot_refs[name] = analysis_reference(plan, run)
        proposals[name] = _proposal_id(run, arrays, rule, propose(arrays, rule))
    record = dict(
        schema=1,
        upstream=plan.upstream,
        grid=plan.grid_record(),
        combination=combination,
        criteria=asdict(rule),
        method=POPULATION_METHOD,
        pilot_analyses=pilot_refs,
        pilot_proposals=proposals,
        reviewer=reviewer,
        notes=notes,
        distance_metres=float(distance_metres),
        minimum_main_fraction=float(minimum_main_fraction),
    )
    policy = identity(record)
    with locked_update(plan.paths, plan.data / ".policy-update") as update:
        path = plan.data / "policies" / f"{policy}.json"
        _write_pointer(update, path, record)
        _write_pointer(update, plan.data / "policy_current.json", _reference(plan.paths, path))
    return record | {"policy_id": policy}


def _reference(paths, path):
    return dict(path=paths.relative(path), **file_record(path))


def load_seed_policy(plan):
    path = plan.data / "policy_current.json"
    if not path.is_file():
        return None
    if not plan.ready:
        raise ValueError("As entradas 08H precisam estar vigentes para utilizar a política 09A.")
    policy = _check_reference(plan.paths, read_json(path))
    if policy.parent != plan.data / "policies":
        raise ValueError("Caminho de política 09A incompatível.")
    record = read_json(policy)
    if (
        identity(record) != policy.stem
        or record["upstream"] != plan.upstream
        or record["grid"] != plan.grid_record()
        or record["method"] != POPULATION_METHOD
    ):
        raise ValueError("A política 09A é incompatível com as entradas ou o método vigentes.")
    rule = SeedCriteria(**record["criteria"])
    for name in PILOT_EXPERIMENTS:
        run = load_analysis(plan, name)
        if run is None or analysis_reference(plan, run) != record["pilot_analyses"][name]:
            raise ValueError(f"O piloto revisado de {name} mudou. Revise a política 09A.")
        arrays = load_arrays(run)
        if _proposal_id(run, arrays, rule, propose(arrays, rule)) != record["pilot_proposals"][name]:
            raise ValueError(f"As propostas inspecionadas de {name} mudaram.")
    return record | {"policy_id": policy.stem}


def _region(geometry, grid):
    if isinstance(geometry, (tuple, list)) and len(geometry) == 2:
        i, j = geometry
        if type(i) is not int or type(j) is not int:
            raise ValueError("Informe os índices inteiros i, j da célula.")
        x, y = grid.origin[0] + i * grid.cell, grid.origin[1] + j * grid.cell
        geometry = shapely.box(x, y, x + grid.cell, y + grid.cell)
    elif isinstance(geometry, str):
        geometry = shapely.from_wkt(geometry)
    if (
        geometry is None
        or geometry.geom_type not in {"Polygon", "MultiPolygon"}
        or not geometry.is_valid
        or geometry.area <= 0
        or not shapely.is_valid(shapely.intersection(geometry, grid.context))
    ):
        raise ValueError("Selecione uma região poligonal válida.")
    return shapely.normalize(geometry)


class SeedReview:
    """Work with review units tied to one verified analysis and one policy."""

    def __init__(self, plan, analysis, *, policy=None, criteria=None):
        self.plan, self.analysis, self.policy = plan, analysis, policy
        self.name = analysis.manifest["request"]["experiment_id"]
        self.arrays = load_arrays(analysis)
        self.criteria = (
            SeedCriteria(**policy["criteria"])
            if policy
            else criteria or EXPLORATORY_CRITERIA["intermediario"]
        )
        self.proposed = propose(self.arrays, self.criteria)
        self.proposal_id = _proposal_id(analysis, self.arrays, self.criteria, self.proposed)
        self.binding = dict(
            experiment_id=self.name,
            analysis_id=analysis.id,
            analysis=analysis_reference(plan, analysis),
            proposal_id=self.proposal_id,
            policy_id=policy["policy_id"] if policy else None,
            source_cloud_sha256=plan.sources[self.name]["dense"]["sha256"],
            source_mask_sha256=plan.sources[self.name]["mask"]["sha256"],
        )
        self.review_dir = plan.paths.reviews(STAGE) / self.name / analysis.id
        if self.policy:
            self.review_dir = self.review_dir / self.policy["policy_id"]

    def _check_current(self):
        if not self.policy:
            raise ValueError("Selecione a política comum revisada antes de registrar decisões.")
        active_policy = _check_reference(self.plan.paths, read_json(self.plan.data / "policy_current.json"))
        if (
            active_policy.stem != self.policy["policy_id"]
            or read_json(active_policy) | {"policy_id": active_policy.stem} != self.policy
        ):
            raise ValueError("A política de proposição mudou desde a abertura da revisão.")
        for name, reference in self.policy["pilot_analyses"].items():
            if read_json(self.plan.data / name / "current.json") != reference:
                raise ValueError(f"O piloto revisado de {name} mudou.")
        if read_json(self.plan.data / self.name / "current.json") != self.binding["analysis"]:
            raise ValueError("A caracterização mudou desde a abertura da revisão.")
        _check_reference(self.plan.paths, self.binding["analysis"])
        input_cloud(self.plan, self.name)

    def select(self, geometry, *, proposed_only=False, intersects=False):
        polygon = _region(geometry, self.plan.grid)
        if intersects:
            eligible = self.plan.grid.areas(polygon) > 0
        else:
            _, _, x, y = self.plan.grid.cells()
            eligible = shapely.intersects_xy(polygon, x, y)
        eligible &= self.arrays["context_area"] > 0
        return polygon, np.flatnonzero(eligible & self.proposed if proposed_only else eligible)

    def decisions(self):
        records = []
        for path in sorted(self.review_dir.glob("*.json")):
            if path.is_symlink():
                raise ValueError(f"Decisão 09A precisa ser um arquivo físico: {path}")
            entry = read_json(path)
            if identity(entry) != path.stem or any(entry[k] != v for k, v in self.binding.items()):
                raise ValueError(f"Decisão de revisão incompatível com {self.name} e sua análise.")
            records.append((entry["recorded_at_utc"], path.stem, entry))
        return [(review_id, entry) for _, review_id, entry in sorted(records)]

    def record(
        self,
        geometry,
        *,
        decision,
        reviewer,
        notes,
        purpose="initial_surface",
        proposed_only=True,
        z_bounds=None,
    ):
        if decision not in DECISIONS or purpose not in PURPOSES:
            raise ValueError("Estado ou finalidade de revisão inválidos.")
        reviewer, notes = _required_text(reviewer, "o revisor"), _required_text(notes, "a justificativa")
        if z_bounds is not None:
            if len(z_bounds) != 2 or not np.isfinite(z_bounds).all() or z_bounds[0] >= z_bounds[1]:
                raise ValueError("Informe um intervalo finito e crescente de cotas.")
            z_bounds = list(map(float, z_bounds))
        if purpose != "initial_surface" and z_bounds is not None:
            raise ValueError("O intervalo de cotas é usado nas populações da superfície inicial.")
        polygon, keys = self.select(
            geometry,
            proposed_only=proposed_only and purpose == "initial_surface" and decision != "unobserved",
            intersects=purpose == "validation",
        )
        occupied = self.arrays["count"][keys] > 0
        if decision == "confirmed_ground":
            if purpose == "initial_surface" and not proposed_only and z_bounds is None:
                raise ValueError("A inclusão manual de terreno exige um intervalo de cotas explícito.")
            keys = keys[occupied]
        elif decision == "unobserved":
            keys = keys[~occupied]
        if not len(keys):
            raise ValueError("A região não contém células compatíveis com a decisão.")
        if purpose == "validation":
            # Exclude all intersecting cells, including currently empty ones.
            _, keys = self.select(polygon, intersects=True)
        wkt = polygon.wkt
        record = self.binding | dict(
            schema=1,
            region_id=identity(wkt),
            geometry_wkt=wkt,
            cells=keys.tolist(),
            origin=(
                "automatic_proposal" if proposed_only and purpose == "initial_surface" else "manual_region"
            ),
            population=dict(
                bounds=z_bounds,
                convention="z_min <= z < z_max",
                method=POPULATION_METHOD if z_bounds is None else "visual_interval",
            ),
            purpose=purpose,
            decision=decision,
            reviewer=reviewer,
            notes=notes,
        )
        with locked_update(self.plan.paths, self.review_dir / ".update") as update:
            self._check_current()
            prior = self.decisions()
            if prior and {k: v for k, v in prior[-1][1].items() if k != "recorded_at_utc"} == record:
                return prior[-1][0]
            record["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
            review_id = identity(record)
            _write_pointer(update, self.review_dir / f"{review_id}.json", record)
        return review_id

    def selections(self, decisions):
        verified, held_out = {}, np.zeros(self.plan.grid.size, dtype=bool)
        for review_id, decision in decisions:
            keys = decision["cells"]
            if decision["purpose"] == "validation":
                held_out[keys] = True
                continue
            for key in keys:
                if decision["decision"] == "confirmed_ground" and decision["purpose"] == "initial_surface":
                    verified[key] = (review_id, decision)
                else:
                    verified.pop(key, None)
        return {key: review for key, review in verified.items() if not held_out[key]}, held_out

    def histogram(self, keys):
        hist = load_arrays(self.analysis, "vertical_histograms.npz")
        starts = hist["starts"]
        widths = starts[keys + 1] - starts[keys]
        owner = np.repeat(starts[keys], widths)
        spans = np.arange(widths.sum()) - np.repeat(np.cumsum(widths) - widths, widths)
        rows = owner + spans
        bins, inverse = np.unique(hist["bins"][rows], return_inverse=True)
        count = np.zeros(len(bins), dtype=np.int64)
        np.add.at(count, inverse, hist["frequencies"][rows])
        return bins * self.plan.settings.vertical_bin_metres, count


def _read_vertices(reader, refs, keep):
    original = refs[:, 0].astype(np.int64)
    if np.any(original >= len(keep)) or not keep[original].all():
        raise ValueError("Índice de célula contém um ponto não retido pela máscara 08H.")
    return reader.read(original, refs[:, 1].astype(np.int64))


def _seed_rows(review, selections):
    rows, unsupported = [], []
    refs, starts = cell_references(review.analysis, review.arrays)
    path, source, keep = input_cloud(review.plan, review.name)
    with open_vertices(path, source) as reader:
        for key, (review_id, decision) in sorted(selections.items()):
            group = _read_vertices(reader, refs[starts[key] : starts[key + 1]], keep)
            xyz = group.xyz
            bounds = decision["population"]["bounds"]
            method = decision["population"]["method"]
            if bounds is None:
                bounds = [review.arrays[col][key] for col in ("band_z_min", "band_z_max")]
            accepted = (xyz[:, 2] >= bounds[0]) & (xyz[:, 2] < bounds[1])
            if accepted.sum() < review.criteria.minimum_points:
                unsupported.append(key)
                continue
            points = xyz[accepted].astype(float)
            median = np.median(points, axis=0)
            i, j, _, _ = review.plan.grid.cells(np.array([key]))
            support = np.sort(group.indices[accepted]).astype("<u8")
            seed_id = identity([review.binding, key, review_id, list(bounds)])
            q25, q75 = np.percentile(points[:, 2], [25, 75])
            rows.append(
                dict(
                    experiment_id=review.name,
                    seed_id=seed_id,
                    region_id=decision["region_id"],
                    cell_id=f"{i[0]},{j[0]}",
                    cell_key=key,
                    i=int(i[0]),
                    j=int(j[0]),
                    x=float(median[0]),
                    y=float(median[1]),
                    z=float(median[2]),
                    n_support=len(points),
                    z_median=float(median[2]),
                    z_mad=float(np.median(np.abs(points[:, 2] - median[2]))),
                    z_iqr=float(q75 - q25),
                    z_min_inclusive=bounds[0],
                    z_max_exclusive=bounds[1],
                    selection_method=method,
                    review_status="confirmed_ground",
                    review_id=review_id,
                    analysis_id=review.analysis.id,
                    source_cloud_sha256=source["sha256"],
                    source_mask_sha256=review.binding["source_mask_sha256"],
                    indices_sha256=sha256(support.tobytes()).hexdigest(),
                )
            )
    return rows, unsupported


def seed_coverage(review, rows, held_out):
    grid = review.plan.grid
    _, _, x, y = grid.cells()
    area = review.arrays["main_area"]
    main = (review.arrays["main_count"] > 0) & ~held_out
    distance = np.full(grid.size, np.nan)
    threshold = review.policy["distance_metres"]
    context = review.arrays["context_area"] > 0
    points = np.array([(row["x"], row["y"]) for row in rows], dtype=float).reshape(-1, 2)
    if len(points):
        distance[context], _ = cKDTree(points).query(
            np.column_stack((x[context], y[context])), workers=review.plan.settings.max_threads
        )
    gaps = main & (~np.isfinite(distance) | (distance > threshold))
    components, count = label(gaps.reshape(grid.shape))
    group_area = np.bincount(components.ravel(), weights=area)
    fraction = float(area[main & ~gaps].sum() / area[main].sum()) if main.any() else 0.0
    hull = float(shapely.multipoints(points).convex_hull.area) if len(points) else 0.0
    distances = distance[main & np.isfinite(distance)]
    eligible = hull > 0 and fraction >= review.policy["minimum_main_fraction"] and bool(main.any())
    result = dict(
        seed_count=len(rows),
        support_points=sum(row["n_support"] for row in rows),
        represented_cells=len({row["cell_key"] for row in rows}),
        eligible_main_area_m2=float(area[main].sum()),
        seed_density_main_per_m2=float(
            shapely.intersects_xy(grid.main, points[:, 0], points[:, 1]).sum() / grid.main.area
        ),
        hull_area_m2=hull,
        seed_extent_m=points.min(axis=0).tolist() + points.max(axis=0).tolist() if len(points) else None,
        seed_elevations_m=(
            np.percentile([row["z"] for row in rows], [0, 25, 50, 75, 100]).tolist() if rows else None
        ),
        supported_main_fraction=fraction,
        distance_m_p50_p90_max=np.percentile(distances, [50, 90, 100]).tolist() if len(distances) else None,
        unsupported_patches=count,
        largest_gap_m2=float(group_area[1:].max(initial=0)),
        validation_cells=int(held_out.sum()),
        spatially_sufficient=eligible,
        unsupported_main_area_m2=float(area[gaps].sum()),
    )
    return result, dict(distance=distance, uncovered_main=gaps, held_out=held_out)


def _watch_reviews(review):
    return sorted(path.name for path in review.review_dir.glob("*.json"))


def finalize_seeds(review, *, reviewer, notes, status, refresh_catalog=True):
    """Publish one explicitly closed review and index the approved populations."""
    if status not in APPROVED:
        raise ValueError("A finalização exige uma decisão explícita de aprovação.")
    reviewer, notes = _required_text(reviewer, "o revisor"), _required_text(
        notes, "a justificativa da suficiência espacial"
    )
    plan = review.plan
    with locked_update(plan.paths, review.review_dir / ".update"):
        review._check_current()
        decisions = review.decisions()
        selected_cells, held_out = review.selections(decisions)
        if not selected_cells:
            raise ValueError(
                "A revisão não contém células de terreno confirmadas para a superfície inicial."
            )
        with locked_update(plan.paths, plan.data / review.name / ".seeds-update") as update:
            current_policy = plan.data / "policy_current.json"
            current_analysis = plan.data / review.name / "current.json"
            evidence = review.binding | dict(
                stage="09a_ground_seeds",
                reviewer=reviewer,
                notes=notes,
                approval=status,
                grid=plan.grid_record(),
                source=plan.sources[review.name],
                review_dir=plan.paths.relative(review.review_dir),
                decisions=_watch_reviews(review),
                current_policy=_reference(plan.paths, current_policy),
                current_analysis=_reference(plan.paths, current_analysis),
                policy_record=read_json(current_policy),
                pilot_pointers={
                    name: _reference(plan.paths, plan.data / name / "current.json")
                    for name in PILOT_EXPERIMENTS
                },
            )

            def build(work, _):
                rows, unsupported = _seed_rows(review, selected_cells)
                measures, spatial = seed_coverage(review, rows, held_out)
                if not measures["spatially_sufficient"]:
                    raise ValueError(
                        "As populações confirmadas ainda não atendem à cobertura espacial da política. "
                        f"Células sem suporte na faixa: {len(unsupported)}. "
                        f"Área principal sustentada: {measures['supported_main_fraction']:.1%}."
                    )
                pd.DataFrame(rows).to_csv(work / "ground_seeds.csv", index=False)
                (work / "ground_seed_regions.json").write_text(
                    _regions_text(review, decisions, unsupported), encoding="utf-8"
                )
                np.savez_compressed(work / "ground_seed_support.npz", **spatial)
                return measures | {"insufficient_population_cells": len(unsupported)}

            run = _publish_artifact(plan.data / review.name / "seeds", evidence, build)
            _write_pointer(
                update, plan.data / review.name / "seeds_current.json", analysis_reference(plan, run)
            )
    if refresh_catalog:
        ProductCatalog(plan.paths.root).refresh()
    return run


def _regions_text(review, decisions, unsupported):
    return json_text(
        dict(
            binding=review.binding,
            grid=review.plan.grid_record(),
            decisions=[{"review_id": review_id, **entry} for review_id, entry in decisions],
            insufficient_population_cells=unsupported,
        )
    )


def _approved_run(paths, name, expected_source):
    base = paths.processed / STAGE / name
    pointer = base / "seeds_current.json"
    if not pointer.is_file():
        return None
    path = _check_reference(paths, read_json(pointer))
    if path.parent.parent != base / "seeds":
        raise ValueError(f"Publicação de sementes fora da configuração {name}.")
    run = _artifact(path.parent, verify=False)
    request = run.manifest["request"]
    if (
        request["stage"] != "09a_ground_seeds"
        or request["experiment_id"] != name
        or request["approval"] not in APPROVED
        or not run.manifest["result"]["spatially_sufficient"]
    ):
        raise ValueError(f"Manifesto de sementes inelegível para {name}.")
    if request["source"] != expected_source:
        return None
    pointers = [request["current_policy"], request["current_analysis"], *request["pilot_pointers"].values()]
    for ref in pointers:
        target = paths.path(ref["path"])
        if not target.is_file() or _reference(paths, target) != ref:
            return None
    policy = read_json(_check_reference(paths, request["policy_record"]))
    if identity(policy) != request["policy_id"] or any(
        read_json(paths.path(reference["path"])) != policy["pilot_analyses"][pilot]
        for pilot, reference in request["pilot_pointers"].items()
    ):
        return None
    _check_reference(paths, request["analysis"])
    reviews = paths.path(request["review_dir"])
    if sorted(item.name for item in reviews.glob("*.json")) != request["decisions"]:
        return None
    for filename in request["decisions"]:
        decision = paths.path(reviews / filename, strict=True)
        if decision.is_symlink() or identity(read_json(decision)) != decision.stem:
            raise ValueError(f"Decisão de sementes alterada: {decision}")
    return _artifact(run.directory)


def add_ground_products(paths, catalog):
    """Add approved 09A seeds to the existing derived catalog and its aliases."""
    if catalog["filtering"].get("readiness", {}).get("inputs_ready_for_09") is not True:
        return
    for name, entry in catalog["experiments"].items():
        run = _approved_run(paths, name, _catalog_source(entry))
        if run is None:
            continue
        request = run.manifest["request"]
        evidence = _reference(paths, run.path)
        for product, filename in (
            ("ground_seeds", "ground_seeds.csv"),
            ("ground_seed_regions", "ground_seed_regions.json"),
            ("ground_seed_support", "ground_seed_support.npz"),
        ):
            home = paths.experiments / name / filename
            access = {} if product == "ground_seed_support" else {"stable_path": paths.relative(home)}
            entry["products"][product] = _status(
                "technically_valid",
                request["approval"],
                stage="09A",
                kind="file",
                path=paths.relative(run.directory / filename),
                manifest=evidence,
                **access,
                **run.manifest["products"][filename],
                analysis_id=request["analysis_id"],
                policy_id=request["policy_id"],
                limitations=[request["notes"]],
            )
        entry["dependencies"].update(
            terrain_publication=evidence,
            terrain_policy=request["current_policy"],
            terrain_analysis=request["current_analysis"],
            terrain_policy_record=request["policy_record"],
            terrain_characterization=request["analysis"],
        )
        entry["dependencies"].update(
            {f"terrain_pilot_{name}": reference for name, reference in request["pilot_pointers"].items()}
        )
        entry["decisions"][request["review_dir"]] = request["decisions"]
        for filename in request["decisions"]:
            ref = _reference(paths, paths.path(request["review_dir"]) / filename)
            entry["dependencies"][f"terrain_decision_{Path(filename).stem}"] = ref


def stage_status(plan):
    rows, policy, blocked = [], None, list(plan.blockers)
    if plan.ready:
        try:
            policy = load_seed_policy(plan)
        except (ValueError, OSError, KeyError) as failure:
            blocked.append(str(failure))
    for name in EXPERIMENTS:
        row = dict(experiment_id=name, characterized=False, approved_seeds=False, state="pending")
        if plan.ready:
            try:
                analysis = load_analysis(plan, name)
                if analysis:
                    row.update(characterized=True, analysis_id=analysis.id, state="awaiting_review")
                run = _approved_run(plan.paths, name, plan.sources[name]) if policy and analysis else None
                if run and run.manifest["request"]["analysis_id"] == analysis.id:
                    row.update(approved_seeds=True, state="reviewed", **run.manifest["result"])
                if not analysis:
                    logs = plan.diagnostics / "logs" / name
                    records = [read_json(path) for path in logs.glob("*.json")]
                    if records:
                        last = max(records, key=lambda item: item["recorded_at_utc"])
                        if last["state"] == "failed":
                            row.update(state="failed", issue=last["message"])
            except (ValueError, OSError, KeyError) as failure:
                row.update(state="invalid", issue=str(failure))
        rows.append(row)
    complete = sum(row["characterized"] for row in rows)
    reviewed = sum(row["approved_seeds"] for row in rows)
    failed = sum(row["state"] in {"failed", "invalid"} for row in rows)
    independent = plan.ready and len({row["dense"]["sha256"] for row in plan.sources.values()}) == len(
        EXPERIMENTS
    )
    grid_verified = plan.ready and complete == len(EXPERIMENTS)
    seed_ready = bool(grid_verified and independent and reviewed == len(EXPERIMENTS) and not failed and not blocked)
    summary = dict(
        inputs_08h_valid=plan.ready,
        expected_experiments=len(EXPERIMENTS),
        characterized_experiments=complete,
        failed_experiments=failed,
        pending_experiments=sum(row["state"] == "pending" for row in rows),
        common_grid_verified=grid_verified,
        pilot_analysis_completed=all(
            row["characterized"] for row in rows if row["experiment_id"] in PILOT_EXPERIMENTS
        ),
        seed_policy_selected=policy is not None,
        reviewed_experiments=reviewed,
        seed_reviews_completed=reviewed == len(EXPERIMENTS),
        source_clouds_preserved=plan.ready,
        source_masks_preserved=plan.ready,
        all_experiments_independent=independent,
        inputs_ready_for_09b=seed_ready,
        inputs_ready_for_09b_seed_based=seed_ready,
        inputs_ready_for_09b_automatic=bool(grid_verified and independent),
    )
    return pd.DataFrame(rows), summary, blocked
