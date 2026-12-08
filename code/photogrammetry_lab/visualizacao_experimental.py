"""Consolidated experimental figures with fixed spatial bounds and color scales."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from .analise_densa import building_outlines
from .plotting import save_figure_pair
from .visualizacao_densa import _boundaries


def _save(fig, directory, name):
    save_figure_pair(fig, directory, "08g-" + name)
    plt.close(fig)


def _panels():
    figure, axes = plt.subplots(2, 4, figsize=(13, 7), squeeze=False, layout="constrained")
    return figure, axes.ravel()


def _bounds(ax, bounds):
    ax.set(xlim=(bounds[0], bounds[2]), ylim=(bounds[1], bounds[3]), aspect="equal",
           xlabel="X local (m)", ylabel="Y local (m)")
    ax.tick_params(labelsize=7)


def _footprints(directory, batch):
    middle = (batch.preparation.settings.z_min_m + batch.preparation.settings.z_max_m) / 2
    rows = batch.footprints.assign(delta=(batch.footprints.z_m - middle).abs())
    rows = rows.sort_values(["experiment_id", "delta", "z_m"]).drop_duplicates("experiment_id").set_index("experiment_id")
    nominal = {name: shapely.from_wkt(row.common_wkt) for name, row in rows.iterrows()}
    bounds = shapely.union_all([*nominal.values(), batch.preparation.context]).bounds
    figure, axes = _panels()
    for ax, name in zip(axes, batch.configurations.experiment_id, strict=True):
        _boundaries(ax, [(nominal[name], "#216774"), (batch.preparation.region, ".3")], {})
        ax.set_title(f"{name} · z = {rows.at[name, 'z_m']:g} m")
        _bounds(ax, bounds)
    figure.suptitle("Recobrimento nominal da 07C e região principal comum")
    _save(figure, directory, "recobrimentos")


def _clouds(directory, batch, completed, previews, dense):
    if not completed:
        return
    figure, axes = _panels()
    bounds = batch.preparation.context.bounds
    quantiles = dense.loc[dense.experiment_id.isin(completed), ["z_p05_m", "z_p95_m"]]
    low, high = float(quantiles.z_p05_m.min()), float(quantiles.z_p95_m.max())
    if not np.isfinite([low, high]).all() or low >= high:
        low, high = 0., 1.
    scale = Normalize(low, high)
    outlines = building_outlines(batch.preparation)
    for ax, name in zip(axes, batch.configurations.experiment_id, strict=True):
        if name in completed and name in previews:
            points = np.load(previews[name], allow_pickle=False)
            ax.scatter(points[:, 0], points[:, 1], c=points[:, 2], s=1, cmap="terrain", norm=scale, rasterized=True)
            ax.set_title(f"{name} · n = {len(points):,}")
        else:
            ax.set_title(f"{name} · pendente")
        _boundaries(ax, [(batch.preparation.region, ".35")], outlines)
        _bounds(ax, bounds)
    figure.colorbar(ScalarMappable(norm=scale, cmap="terrain"), ax=list(axes), shrink=.78,
                    label="Cota local (m), escala comum P5–P95")
    _save(figure, directory, "nuvens-planta")


def _overview(directory, names, tables):
    sparse, dense, coverage, resource = (tables[key].set_index("experiment_id") for key in
                                         ("sparse_summary", "dense_summary", "coverage_summary", "resource_summary"))
    coverage = coverage.loc[coverage.region.eq("main")]
    columns = (
        (sparse, "points", "Pontos esparsos", 1.),
        (dense, "dense_points", "Pontos densos (milhões)", 1e6),
        (sparse, "rmse_px", "RMSE de reprojeção (px)", 1.),
        (coverage, "density_per_m2", "Densidade na região principal (pontos/m²)", 1.),
        (coverage, "cell_occupancy_fraction", "Ocupação na região principal (%)", .01),
        (resource, "dense_seconds", "Tempo denso (s)", 1.),
        (resource, "dense_peak_rss_bytes", "Pico de RSS do OpenMVS (GiB)", 1024**3),
        (resource, "native_bytes", "Produtos nativos (GiB)", 1024**3),
    )
    figure, axes = plt.subplots(2, 4, figsize=(13, 6.7), layout="constrained")
    for ax, (data, column, label, unit) in zip(axes.ravel(), columns, strict=True):
        values = data[column].reindex(names) / unit
        ax.bar(names, values, color="#297082", width=.7)
        ax.set(ylabel=label)
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    _save(figure, directory, "resultados-recursos")


def _distributions(directory, names, tables):
    figure, (first, second) = plt.subplots(1, 2, figsize=(10.4, 3.8), layout="constrained")
    for ax, key, column, label in (
        (first, "track_lengths", "track_length", "Observações por track esparso"),
        (second, "view_support", "distinct_views", "Vistas distintas por ponto denso"),
    ):
        data = tables[key].pivot(index="experiment_id", columns=column, values="points").reindex(names).fillna(0)
        data = data.reindex(columns=range(2, 7), fill_value=0)
        fractions = data.div(data.sum(axis=1).where(lambda n: n > 0), axis=0).fillna(0)
        fractions.plot.bar(ax=ax, stacked=True, width=.8, colormap="viridis")
        ax.set(xlabel="", ylabel="Fração dos pontos", ylim=(0, 1))
        ax.legend(title=label, ncol=3, fontsize=7, title_fontsize=8)
    _save(figure, directory, "suporte-e-tracks")


def _buildings_and_heights(directory, names, tables):
    figure, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained")
    coverage = tables["building_coverage"].pivot(index="region", columns="experiment_id", values="cell_occupancy_fraction")
    coverage = coverage.reindex(columns=names)
    handle = a.imshow(coverage.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    a.set(xticks=range(len(names)), xticklabels=names, yticks=range(len(coverage)), yticklabels=coverage.index,
          title="Ocupação nas projeções das edificações")
    figure.colorbar(handle, ax=a, shrink=.8, label="Fração das células ocupadas")
    dense = tables["dense_summary"].set_index("experiment_id")
    for i, name in enumerate(names):
        if name in dense.index:
            row = dense.loc[name]
            b.vlines(i, row.z_p01_m, row.z_p99_m, color="#297082", linewidth=1.)
            b.vlines(i, row.z_p25_m, row.z_p75_m, color="#297082", linewidth=6.)
            b.scatter(i, row.z_p50_m, facecolor="white", edgecolor="#297082", linewidth=.8, zorder=3)
    b.set(xticks=range(len(names)), xticklabels=names, ylabel="Cota local (m)",
          title="Distribuição integral de cotas · P1–P99")
    _save(figure, directory, "edificacoes-e-cotas")


def _extreme_map(directory, batch, names, tables):
    figure, axes = _panels()
    grid = tables["height_extreme_grid"]
    bounds = batch.preparation.context.bounds
    for ax, name in zip(axes, names, strict=True):
        subset = grid.loc[grid.experiment_id.eq(name)]
        for side, color in (("below_p01", "#336dac"), ("above_p99", "#bf413b")):
            points = subset.loc[subset["tail"].eq(side)]
            ax.scatter((points.i + .5) * points.cell_metres, (points.j + .5) * points.cell_metres,
                       s=2 + 2 * np.log1p(points.points), c=color, alpha=.65, rasterized=True)
        _boundaries(ax, [(batch.preparation.region, ".35")], {})
        ax.set_title(name)
        _bounds(ax, bounds)
    figure.suptitle("Células com cotas abaixo de P1 (azul) ou acima de P99 (vermelho) no contexto")
    _save(figure, directory, "caudas-espaciais")


def write_comparison_figures(directory, batch, tables, completed, previews):
    """Use only approved experimental results in the figures eligible for the article."""
    directory.mkdir()
    _footprints(directory, batch)
    if not completed:
        return
    names = list(batch.configurations.experiment_id)
    approved = {key: table.loc[table.experiment_id.isin(completed)] if not table.empty else table
                for key, table in tables.items()}
    _clouds(directory, batch, completed, previews, approved["dense_summary"])
    _overview(directory, names, approved)
    _distributions(directory, names, approved)
    _buildings_and_heights(directory, names, approved)
    if not approved["height_extreme_grid"].empty:
        _extreme_map(directory, batch, names, approved)
