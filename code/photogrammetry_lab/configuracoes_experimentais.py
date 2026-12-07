"""Plan and compare the experimental photo configurations of stage 07C."""

from itertools import combinations

import numpy as np
import pandas as pd

from .dados_selecao import KEY, read_csv, sensor_point
from .intersecao_fotogrametrica import (
    MAX_NORMAL_CONDITION_NUMBER,
    build_normal_system,
    ray_distances,
    solve_normal_system,
)


def read_required(path, columns, *, measurement=False):
    """Read the required columns using the original measurement or planning schema."""
    header = pd.read_csv(path, nrows=0)
    missing = set(columns) - set(header)
    if missing:
        raise ValueError(f"Colunas ausentes em {path.name}: {sorted(missing)}")
    if measurement:
        return read_csv(path, columns)
    return pd.read_csv(path, float_precision="round_trip")[columns]


def checked_index(table, columns, title):
    """Set a unique index after checking completeness of its keys."""
    if table[columns].isna().any().any() or table.duplicated(columns).any():
        raise ValueError(f"Chaves incompletas ou duplicadas em {title}: {columns}.")
    return table.set_index(columns)


def check_sensor(table, label, *, pixels):
    """Reject missing or out-of-frame pixel coordinates."""
    xy = table[pixels].to_numpy(dtype=float)
    if not np.isfinite(xy).all() or not all(sensor_point(*pair) for pair in xy):
        raise ValueError(f"Pixels fora do domínio ou não finitos em {label}.")


def read_boolean(series):
    """Read the strict Boolean representation of the selection tables."""
    values = series.astype("string").str.lower().map({"true": True, "false": False})
    if values.isna().any():
        raise ValueError(f"Valores lógicos inválidos em {series.name}.")
    return values.astype(bool)


def generate_configurations(images, canonical_order, *, min_rays):
    """Enumerate and label subsets in canonical image order."""
    image_set = set(images)
    canonical = tuple(image for image in canonical_order if image in image_set)
    if len(canonical) != len(images) or len(image_set) != len(images):
        raise ValueError("Fotos repetidas ou ausentes da ordem canônica.")
    return {
        f"K{k:02d}_{i:03d}": members
        for k in range(min_rays, len(canonical) + 1)
        for i, members in enumerate(combinations(canonical, k), 1)
    }


def build_observation_availability(observations, ordered_vertices, images):
    """Build the vertex-by-image confirmation matrix."""
    counts = observations.groupby(KEY, sort=False).size().unstack("image")
    return counts.reindex(index=ordered_vertices, columns=images).fillna(0).astype(bool)


def evaluate_configuration_availability(availability, membership):
    """Count confirmed observations against each configuration."""
    counts = availability.to_numpy(dtype=int) @ membership.to_numpy(dtype=int).T
    return counts, counts == membership.sum(axis=1).to_numpy()


def building_availability(available, vertex_buildings, building_ids):
    """Group vertex availability by building."""
    totals = []
    counts = []
    for bid in building_ids:
        mask = vertex_buildings == bid
        totals.append(int(mask.sum()))
        counts.append(available[mask].sum(axis=0))
    totals = np.array(totals)
    counts = np.stack(counts, axis=1)
    return totals, counts, (counts == totals) & (totals > 0)


def polygon_matches(first, second, *, relative_tolerance):
    """Compare two geometries by relative symmetric difference."""
    return (
        first is not None
        and first.is_valid
        and first.symmetric_difference(second).area
        <= relative_tolerance * max(1.0, second.area)
    )


def graph_components(adjacency):
    """Count connected components of an adjacency matrix."""
    pending = set(range(len(adjacency)))
    components = 0
    while pending:
        stack = [pending.pop()]
        components += 1
        while stack:
            linked = pending.intersection(np.flatnonzero(adjacency[stack.pop()]))
            pending.difference_update(linked)
            stack.extend(linked)
    return components


def overlap_graph(matrix, slots, threshold):
    """Count components and edges for the selected cameras."""
    ratios = matrix[np.ix_(slots, slots)]
    edges = (ratios > 0) & (ratios >= threshold)
    np.fill_diagonal(edges, False)
    return graph_components(edges), int(np.triu(edges, k=1).sum())


def evaluate_ray_geometry(
    centers, directions, projectors, rotations, acute_angles, adequate
):
    """Diagnose the structure and physical validity of a candidate intersection."""
    matrix, rhs = build_normal_system(projectors, centers)
    rank = int(np.linalg.matrix_rank(matrix))
    eigenvalues = np.linalg.eigvalsh(matrix)
    condition = float(np.linalg.cond(matrix))
    stats = dict(
        geometric_rank=rank,
        geometric_condition=condition,
        geometric_eigenvalue_min=eigenvalues[0],
        geometric_eigenvalue_mid=eigenvalues[1],
        geometric_eigenvalue_max=eigenvalues[2],
        min_acute_angle_deg=np.min(acute_angles),
        max_acute_angle_deg=np.max(acute_angles),
        mean_acute_angle_deg=np.mean(acute_angles),
        median_acute_angle_deg=np.median(acute_angles),
        ray_pair_count=len(acute_angles),
        adequate_pair_count=int(adequate.sum()),
        rms_ray_distance_m=np.nan,
        front_ray_count=np.nan,
        geometry_status="ready_for_adjustment",
        impediment="",
    )
    if rank < 3:
        return stats | dict(
            geometry_status="rank_deficient",
            impediment="Sistema geométrico sem posto pleno.",
        )
    if not np.isfinite(condition) or condition > MAX_NORMAL_CONDITION_NUMBER:
        return stats | dict(
            geometry_status="ill_conditioned",
            impediment="Condição da matriz geométrica excede o limite.",
        )
    try:
        linear_point = solve_normal_system(matrix, rhs)
        distances = ray_distances(linear_point, centers, directions, rotations)
    except (ValueError, np.linalg.LinAlgError) as error:
        return stats | dict(
            geometry_status="invalid_ray_geometry", impediment=str(error)
        )
    stats["front_ray_count"] = int(distances["in_front"].sum())
    stats["rms_ray_distance_m"] = np.sqrt(np.mean(distances["distances_m"] ** 2))
    if not distances["valid_geometry"].all():
        return stats | dict(
            geometry_status="invalid_ray_geometry",
            impediment="Aproximação linear fora do sentido físico de algum raio.",
        )
    if not adequate.any():
        return stats | dict(
            geometry_status="invalid_ray_geometry",
            impediment="Nenhum par atende à abertura e ao sentido da 06H.",
        )
    return stats


def select_nested_configurations(
    compositions,
    metrics,
    building_flags,
    required_count,
    *,
    selection_columns,
    selection_priorities,
    max_shared_images,
    angle_tie_deg,
):
    """Rank the two cumulative paths using the stage 07C criteria."""
    ids = sorted(compositions)
    table = metrics.loc[ids, selection_columns]
    building = {
        name: flags.loc[ids].to_numpy(bool) for name, flags in building_flags.items()
    }
    photos = [frozenset(compositions[cid]) for cid in ids]

    successors = {
        c: [
            j
            for j, other in enumerate(photos)
            if len(other) == len(current) + 1 and current < other
        ]
        for c, current in enumerate(photos)
    }
    paths = [(i,) for i, members in enumerate(photos) if len(members) == 2]
    for length in range(3, max_shared_images + 1):
        paths = [
            (*path, next_config)
            for path in paths
            for next_config in successors[path[-1]]
        ]
        if length == 4:
            short = np.asarray(paths, dtype=int)

    def path_metrics(indices):
        losses = table.geometry_blocked_intersections.to_numpy()[indices]
        available = table.available_vertices.to_numpy()[indices]
        seed_angle = table.representative_acute_angle_deg.to_numpy()[indices[:, 0]]
        return dict(
            seed_valid=(losses[:, 0] == 0)
            & (available[:, 0] > 0)
            & np.isfinite(seed_angle),
            seed_angle=seed_angle,
            losses=losses.sum(axis=1),
            available=available.sum(axis=1),
            connected=table.connected.to_numpy()[indices].sum(axis=1),
            footprint=building["footprint"][indices].sum(axis=2).min(axis=1),
            documented=building["documented"][indices].all(axis=1),
            potential=building["potential"][indices].all(axis=1),
            measured=building["measured"][indices].all(axis=1),
            measured_total=building["measured"][indices].sum(axis=(1, 2)),
            eligible=building["eligible"][indices].all(axis=1),
        )

    long = np.asarray(paths, dtype=int)
    short_m, long_m = path_metrics(short), path_metrics(long)
    best_score = None
    path_pair_count = 0
    feasible_pair_count = 0
    valid_contrast_count = 0
    for i, long_path in enumerate(long):
        legal = np.flatnonzero(np.all(short != long_path[:3], axis=1))
        common_eligible = (short_m["eligible"] & long_m["eligible"][i]).sum(axis=1)
        gap = np.abs(short_m["seed_angle"] - long_m["seed_angle"][i])
        contrast = (
            short_m["seed_valid"] & long_m["seed_valid"][i] & (gap > angle_tie_deg)
        )
        strict = (common_eligible >= required_count) & contrast
        path_pair_count += len(legal)
        feasible_pair_count += int(strict[legal].sum())
        valid_contrast_count += int(contrast[legal].sum())
        if not len(legal):
            continue
        score = (
            strict,
            contrast,
            np.minimum(short_m["footprint"], long_m["footprint"][i]),
            short_m["connected"] + long_m["connected"][i],
            (short_m["documented"] & long_m["documented"][i]).sum(axis=1),
            (short_m["potential"] & long_m["potential"][i]).sum(axis=1),
            (short_m["measured"] & long_m["measured"][i]).sum(axis=1),
            short_m["measured_total"] + long_m["measured_total"][i],
            short_m["available"] + long_m["available"][i],
            -short_m["losses"] - long_m["losses"][i],
            np.nan_to_num(gap, nan=-1),
        )
        for criterion in score:
            if len(legal) == 1:
                break
            legal = legal[criterion[legal] == criterion[legal].max()]
        j = legal[0]
        rank = tuple(criterion[j].item() for criterion in score)
        if best_score is None or rank > best_score:
            best_score = rank
            best_long, best_short = long_path, short[j]
            best_long_index, best_short_index = i, j

    if best_score is None:
        raise ValueError(
            "O catálogo atual não admite dois caminhos cumulativos distintos."
        )
    long_path = tuple(ids[i] for i in best_long)
    short_path = tuple(ids[i] for i in best_short)
    long_seed = long_m["seed_angle"][best_long_index]
    short_seed = short_m["seed_angle"][best_short_index]
    angle_order = lambda angle, path: (
        float(angle) if np.isfinite(angle) else float("inf"),
        path[0],
    )
    long_is_a = angle_order(long_seed, long_path) < angle_order(short_seed, short_path)
    complete = (
        long_m["eligible"][best_long_index] & short_m["eligible"][best_short_index]
    )
    info = dict(
        short_path_count=len(short),
        long_path_count=len(long),
        distinct_path_pairs=path_pair_count,
        valid_contrast_pairs=valid_contrast_count,
        strict_path_pairs=feasible_pair_count,
        strict_feasible=bool(best_score[0]),
        continuation="A" if long_is_a else "B",
        common_eligible_buildings=building_flags["eligible"].columns[complete].tolist(),
        rank=dict(zip(selection_priorities, best_score)),
    )
    return ((long_path, short_path) if long_is_a else (short_path, long_path)), info


def missing_observation_impact(required_configurations, n_missing):
    """Identify where a measurement is required and completes availability."""
    required_configurations = np.asarray(required_configurations, dtype=bool)
    return required_configurations, required_configurations & (n_missing == 1)
