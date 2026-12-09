"""Exact, blockwise Euclidean neighborhoods and outlier rules for stage 08H."""

from dataclasses import asdict, dataclass
import math
from numbers import Real
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .reconstrucao_telhados import identity

MAD_NORMAL_SCALE = 1.4826
MAD_RELATIVE_TOLERANCE = 1e-12
METHODS = ("ror", "sor", "robust_sor", "union", "intersection")


@dataclass(frozen=True)
class NeighborSpec:
    ranks: tuple = (3, 5, 10)
    means: tuple = (16, 32)

    def __post_init__(self):
        for name in ("ranks", "means"):
            values = tuple(getattr(self, name))
            if any(type(k) is not int or k < 1 for k in values):
                raise ValueError("As ordens de vizinhança devem ser inteiros positivos.")
            object.__setattr__(self, name, tuple(sorted(set(values))))
        if not self.ranks and not self.means:
            raise ValueError("Selecione ao menos uma estatística de vizinhança.")

    @property
    def columns(self):
        return {f"distance_neighbor_{k:02}": k for k in self.ranks} | {
            f"mean_distance_{k:02}": k for k in self.means
        }


@dataclass(frozen=True)
class FilterRule:
    method: str
    radius_metres: float | None = None
    min_neighbors: int | None = None
    k_neighbors: int | None = None
    multiplier: float | None = None

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError("Método de filtragem desconhecido.")
        radial = self.method in ("ror", "union", "intersection")
        statistical = self.method != "ror"
        for enabled, name, label in (
            (radial, "radius_metres", "raio em metros"), (statistical, "multiplier", "multiplicador"),
        ):
            value = getattr(self, name)
            if enabled and (not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"Parâmetro incompatível com o método: {label}.")
            if not enabled and value is not None:
                raise ValueError(f"Parâmetro incompatível com o método: {label}.")
            if enabled:
                object.__setattr__(self, name, float(value))
        for enabled, value in ((radial, self.min_neighbors), (statistical, self.k_neighbors)):
            if enabled and (type(value) is not int or value < 1) or not enabled and value is not None:
                raise ValueError("Quantidade de vizinhos incompatível com o método.")

    @property
    def candidate_id(self):
        return identity(asdict(self))


def candidate_rules(
    radii=(.25, .50, 1.), minima=(3, 5, 10), k_values=(16, 32),
    std_multipliers=(2., 3., 5.), mad_multipliers=(3., 5., 7.), combinations=(),
):
    radial = [FilterRule("ror", radius, minimum) for radius in radii for minimum in minima]
    conventional = [FilterRule("sor", k_neighbors=k, multiplier=a) for k in k_values for a in std_multipliers]
    robust = [FilterRule("robust_sor", k_neighbors=k, multiplier=a) for k in k_values for a in mad_multipliers]
    if not radial or not conventional or not robust or any(
        not isinstance(rule, FilterRule) or rule.method not in ("union", "intersection") for rule in combinations
    ):
        raise ValueError("O piloto requer ROR, SOR convencional e SOR robusto. Informe combinações explícitas.")
    return tuple(dict.fromkeys((*radial, *conventional, *robust, *combinations)))


def spec_for_rules(rules):
    default = NeighborSpec()
    return NeighborSpec(
        default.ranks + tuple(rule.min_neighbors for rule in rules if rule.min_neighbors is not None),
        default.means + tuple(rule.k_neighbors for rule in rules if rule.k_neighbors is not None),
    )


def neighbor_statistics(xyz, spec=NeighborSpec(), *, block_size=100_000, workers=8, directory=None):
    """Compute requested columns in float64. A column is unavailable when N <= k."""
    if type(block_size) is not int or block_size < 1 or type(workers) is not int or workers < 1:
        raise ValueError("Informe tamanhos positivos de bloco e de equipe.")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("As consultas requerem uma matriz XYZ finita.")
    columns = {name: k for name, k in spec.columns.items() if k < len(xyz)}
    statistics = {
        name: (np.empty(len(xyz), dtype=np.float64) if directory is None else
               np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+", dtype="<f8", shape=(len(xyz),)))
        for name in columns
    }
    if not columns:
        return statistics, {"build_seconds": 0., "query_seconds": 0.}
    start = perf_counter()
    tree = cKDTree(xyz)
    build_seconds = perf_counter() - start
    k_max = max(columns.values())
    start = perf_counter()
    for first in range(0, len(xyz), block_size):
        stop = min(first + block_size, len(xyz))
        distances, indices = tree.query(xyz[first:stop], k=k_max + 1, p=2, eps=0, workers=workers)
        self_returned = np.any(indices == np.arange(first, stop)[:, None], axis=1)
        # The query's own record has distance zero. All preceding tied records
        # also have distance zero, so removing any one zero gives the same
        # sorted distances as removing that particular record. When its ID is
        # absent from a tie, retain the first k other records.
        distances[~self_returned, 1:] = distances[~self_returned, :-1]
        others = distances[:, 1:]
        for name, k in columns.items():
            statistics[name][first:stop] = others[:, k - 1] if name.startswith("distance_") else others[:, :k].mean(axis=1)
    query_seconds = perf_counter() - start
    for values in statistics.values():
        if isinstance(values, np.memmap):
            values.flush()
    return statistics, {"build_seconds": build_seconds, "query_seconds": query_seconds}


def distance_summary(values):
    median = float(np.median(values))
    return dict(mean_m=float(values.mean()), std_m=float(values.std(ddof=0)), median_m=median,
                mad_m=float(np.median(np.abs(values - median))), min_m=float(values.min()),
                max_m=float(values.max()))


def evaluate_rule(statistics, rule, summaries=None, *, near_fraction=.05):
    """Return keep mask, a diagnostic band around the tested limits, and thresholds."""
    if not math.isfinite(near_fraction) or near_fraction < 0:
        raise ValueError("Faixa diagnóstica de limiar inválida.")
    radial = rule.min_neighbors is not None
    statistical = rule.k_neighbors is not None
    rank_column = f"distance_neighbor_{rule.min_neighbors or 0:02}"
    mean_column = f"mean_distance_{rule.k_neighbors or 0:02}"
    if (radial and rank_column not in statistics) or (statistical and mean_column not in statistics):
        return None, None, {"status": "insufficient_neighbors"}

    thresholds = {"status": "evaluated", "radius_threshold_m": rule.radius_metres, "sor_threshold_m": None}
    if radial:
        rank = statistics[rank_column]
        ror_reject = rank > rule.radius_metres
        near = np.abs(rank - rule.radius_metres) <= near_fraction * rule.radius_metres
    if statistical:
        values = statistics[mean_column]
        summary = distance_summary(values) if summaries is None else summaries[mean_column]
        if rule.method == "sor":
            center, spread = summary["mean_m"], summary["std_m"]
        else:
            center, mad = summary["median_m"], summary["mad_m"]
            if mad <= MAD_RELATIVE_TOLERANCE * max(1., abs(center)):
                return None, None, thresholds | {"status": "mad_degenerate"}
            spread = MAD_NORMAL_SCALE * mad
        threshold = center + rule.multiplier * spread
        thresholds["sor_threshold_m"] = threshold
        sor_reject = values > threshold
        near_sor = np.abs(values - threshold) <= near_fraction * threshold
    if not statistical:
        return ~ror_reject, near, thresholds
    if not radial:
        return ~sor_reject, near_sor, thresholds
    remove = (ror_reject | sor_reject) if rule.method == "union" else (ror_reject & sor_reject)
    return ~remove, near | near_sor, thresholds
