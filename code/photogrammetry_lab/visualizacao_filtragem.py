"""Scientific figures drawn from measured summaries and deterministic point samples."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from .plotting import save_figure_pair
from .visualizacao_densa import _boundaries
from .visualizacao_experimental import _bounds

KEPT, REJECTED = "#24758a", "#ad4038"


def _save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    try:
        save_figure_pair(fig, directory, "08h-" + name)
    finally:
        plt.close(fig)


def _candidate_rows(tables):
    coverage = tables["coverage"]
    main = coverage.loc[coverage.region.eq("main"), ["experiment_id", "candidate_id", "occupancy_before", "occupancy_after"]]
    full = coverage.loc[coverage.region.eq("integral"), ["experiment_id", "candidate_id", "fraction_removed"]]
    return tables["filter_candidates"].merge(full, on=["experiment_id", "candidate_id"]).merge(
        main, on=["experiment_id", "candidate_id"],
    )


def _sensitivity(directory, tables):
    data = _candidate_rows(tables)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    for ax, method, x, secondary in (
        (axes[0, 0], "ror", "radius_metres", "min_neighbors"),
        (axes[0, 1], "sor", "multiplier", "k_neighbors"),
        (axes[1, 0], "robust_sor", "multiplier", "k_neighbors"),
    ):
        part = data.loc[data.method.eq(method)]
        for (experiment, k), group in part.groupby(["experiment_id", secondary]):
            group = group.sort_values(x)
            ax.plot(group[x], 100 * group.fraction_removed, ".-", ms=4, lw=.85, label=f"{experiment} · {int(k)}")
        ax.set(title={"ror": "ROR", "sor": "SOR convencional", "robust_sor": "SOR robusto"}[method],
               xlabel="Raio (m)" if method == "ror" else "Multiplicador", ylabel="Pontos removidos (%)")
        if len(part):
            ax.legend(title="Configuração · mínimo/k", ncol=3, fontsize=7)
    ax = axes[1, 1]
    for method, group in data.groupby("method"):
        ax.scatter(100 * group.fraction_removed, 100 * (group.occupancy_before - group.occupancy_after),
                   label=method, s=17, alpha=.65)
    ax.set(xlabel="Pontos removidos na nuvem integral (%)", ylabel="Perda de ocupação principal (p.p.)")
    if len(data):
        ax.legend(fontsize=7)
    _save(fig, directory, "piloto-sensibilidade")
    if (radial := data.loc[data.method.eq("ror")]).empty:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4), layout="constrained")
    for (name, radius), group in radial.groupby(["experiment_id", "radius_metres"]):
        group = group.sort_values("min_neighbors")
        ax.plot(group.min_neighbors, 100 * group.fraction_removed, ".-", lw=.85, label=f"{name} · {radius:g} m")
    ax.set(xlabel="Vizinhos mínimos", ylabel="Pontos removidos (%)", title="Sensibilidade ao mínimo de vizinhos · ROR")
    ax.legend(ncol=3, fontsize=7)
    _save(fig, directory, "piloto-vizinhos-minimos")


def _neighbor_distributions(directory, tables, runs):
    summary = tables["neighbor_summary"]
    columns = list(dict.fromkeys(summary.statistic))
    if not columns:
        return
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7), layout="constrained")
    histograms = {name: run.table("neighbor_histogram") for name, run in runs.items()}
    # The default five statistics fit together. Additional tested orders remain
    # available in the tables and histograms of each configuration.
    for ax, statistic in zip(axes.ravel(), columns[:5]):
        for name, table in histograms.items():
            selected = table.loc[table.statistic.eq(statistic)]
            total = selected.points.sum()
            if total:
                ax.step(selected.right, selected.points / total, where="post", label=name)
        ax.set(title=statistic.replace("_", " "), xlabel="Distância (m)", ylabel="Fração por classe")
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(columns[:5]):5]:
        ax.set_axis_off()
    ax = axes.ravel()[-1]
    labels = ("mean_m", "median_m", "std_m", "mad_m")
    last = summary.loc[summary.statistic.eq(columns[-1])].set_index("experiment_id")
    last.loc[:, list(labels)].rename(columns=dict(zip(labels, ("Média", "Mediana", "DP", "MAD")))).plot.bar(
        ax=ax, width=.76, rot=0, fontsize=8,
    )
    ax.set(title=columns[-1].replace("_", " "), ylabel="Distância (m)", xlabel="")
    fig.suptitle("Histogramas da parte até P99 de cada distribuição e momentos integrais")
    _save(fig, directory, "piloto-distribuicoes")


def _tail_map(ax, table, column, cell):
    for tail, color in (("below_raw_p001", KEPT), ("above_raw_p999", REJECTED)):
        rows = table.loc[table["tail"].eq(tail) & table[column].gt(0)]
        ax.scatter((rows.i + .5) * cell, (rows.j + .5) * cell, s=2 + 2 * np.log1p(rows[column]),
                   c=color, alpha=.65, rasterized=True)


def _raw_heights(directory, plan, tables, runs):
    fig, axes = plt.subplots(1, 1 + len(runs), figsize=(4.1 * (1 + len(runs)), 4.1), layout="constrained")
    height = tables["height_statistics"].loc[
        lambda table: table.candidate_id.eq("raw") & table.region.eq("integral") & table.status.eq("original")
    ]
    for row in height.itertuples():
        axes[0].plot([.1, 1, 5, 25, 50, 75, 95, 99, 99.9],
                     [row.p001, row.p01, row.p05, row.p25, row.median, row.p75, row.p95, row.p99, row.p999],
                     ".-", label=row.experiment_id)
    axes[0].set(xlabel="Percentil", ylabel="Cota local (m)", title="Cotas da nuvem bruta")
    axes[0].legend()
    for ax, (name, run) in zip(axes[1:], runs.items(), strict=True):
        tails = pd.read_csv(run.directory / "height_tails.csv.gz")
        _tail_map(ax, tails.loc[tails.candidate_id.eq("raw")], "original", plan.cell_metres)
        _boundaries(ax, [(plan.region, ".35")], plan.outlines)
        _bounds(ax, plan.context.bounds)
        ax.set_title(name)
    fig.suptitle("Caudas das cotas brutas no contexto · abaixo de P0,1 em azul e acima de P99,9 em vermelho")
    _save(fig, directory, "piloto-cotas-e-extremos")


def write_pilot_figures(directory, plan, tables, runs):
    _neighbor_distributions(directory, tables, runs)
    _sensitivity(directory, tables)
    _raw_heights(directory, plan, tables, runs)


def _point_map(ax, points, *, norm=None, color=None):
    if norm is None:
        return ax.scatter(points[:, 0], points[:, 1], color=color, s=2, alpha=.7, rasterized=True)
    return ax.scatter(points[:, 0], points[:, 1], c=points[:, 2], norm=norm, cmap="terrain", s=2, rasterized=True)


def _z_scale(plan, height):
    low = min(source.get("z_p05_m", height.p05) for source in plan.sources.values())
    high = max(source.get("z_p95_m", height.p95) for source in plan.sources.values())
    return Normalize(low, high if high > low else low + 1.)


def _plan_views(directory, plan, name, samples, grid, height):
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8), layout="constrained")
    a, b, c, d = axes.ravel()
    kept, removed = samples["integral_kept"], samples["integral_rejected"]
    z_scale = _z_scale(plan, height)
    colors = _point_map(a, np.concatenate((kept, removed)), norm=z_scale)
    _point_map(b, kept, norm=z_scale)
    _point_map(c, removed, color=REJECTED)
    grid = grid.loc[grid.region.eq("context")]
    cell = plan.cell_metres
    loss = d.scatter((grid.i + .5) * cell, (grid.j + .5) * cell, c=grid.rejected / grid.original,
                     vmin=0, vmax=1, cmap="OrRd", marker="s", s=9, rasterized=True)
    for ax, label in zip(axes.ravel(), ("Bruta · amostra por classe", "Mantidos", "Rejeitados",
                                       "Fração removida por célula"), strict=True):
        _boundaries(ax, [(plan.region, ".35")], plan.outlines)
        _bounds(ax, plan.context.bounds)
        ax.set_title(label)
    fig.colorbar(colors, ax=[a, b], shrink=.76, label="Cota (m) · P5–P95 brutos, escala comum")
    fig.colorbar(loss, ax=d, shrink=.76, label="Fração removida")
    _save(fig, directory, f"{name.lower()}-nuvens-planta")


def _building_views(directory, plan, name, samples):
    fig, axes = plt.subplots(2, len(plan.outlines), figsize=(3.05 * len(plan.outlines), 6), layout="constrained",
                             squeeze=False)
    for i, (building, polygon) in enumerate(plan.outlines.items()):
        a, b = axes[:, i]
        for label, color in (("kept", KEPT), ("rejected", REJECTED)):
            points = samples[f"{building}_edge_{label}"]
            _point_map(a, points, color=color)
            if len(points):
                b.scatter(points[:, 0], points[:, 2], s=3, color=color, alpha=.64, rasterized=True)
        _boundaries(a, [], {building: polygon})
        _bounds(a, polygon.buffer(1.5).bounds)
        a.set_title(building)
        b.set(xlabel="X local (m)", ylabel="Cota (m)")
    fig.suptitle("Faixa de 1 m junto aos contornos · planta e projeção vertical XZ · mantidos em azul, rejeitados em vermelho")
    _save(fig, directory, f"{name.lower()}-bordas-e-perfis")


def _filtered_tails(directory, plan, name, tails):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), layout="constrained")
    cell = plan.cell_metres
    for ax, column, title in zip(axes, ("original", "kept"), ("Caudas brutas", "Caudas mantidas"), strict=True):
        _tail_map(ax, tails, column, cell)
        _boundaries(ax, [(plan.region, ".35")], plan.outlines)
        _bounds(ax, plan.context.bounds)
        ax.set_title(f"{title} · {int(tails[column].sum()):,} pontos na nuvem integral")
    fig.suptitle("Células de cauda no contexto · limites fixados pelos percentis brutos P0,1 e P99,9")
    _save(fig, directory, f"{name.lower()}-caudas")


def write_spatial_figures(directory, plan, source, candidate_id, experiment):
    grids = pd.read_csv(source / "removal_grid.csv.gz")
    tails = pd.read_csv(source / "height_tails.csv.gz")
    heights = pd.read_csv(source / "height_statistics.csv")
    height = heights.loc[heights.candidate_id.eq(candidate_id) & heights.region.eq("integral")
                         & heights.status.eq("original")].iloc[0]
    with np.load(source / f"samples-{candidate_id}.npz", allow_pickle=False) as samples:
        _plan_views(directory, plan, experiment, samples, grids.loc[grids.candidate_id.eq(candidate_id)], height)
        _building_views(directory, plan, experiment, samples)
    _filtered_tails(directory, plan, experiment, tails.loc[tails.candidate_id.eq(candidate_id)])


def write_comparison_figures(directory, tables, *, complete):
    summary = tables["filtering_summary"]
    main = summary.loc[summary.region.eq("main")].set_index("experiment_id")
    integral = summary.loc[summary.region.eq("integral")].set_index("experiment_id")
    resources = tables["resource_summary"].set_index("experiment_id")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.1), layout="constrained")
    ax = axes.ravel()
    (100 * integral.fraction_removed).plot.bar(ax=ax[0], color=REJECTED, rot=0)
    main[["density_before", "density_after"]].rename(columns=lambda key: "Bruta" if key.endswith("before") else "Mantida").plot.bar(
        ax=ax[1], rot=0, color=[".6", KEPT],
    )
    (100 * main[["occupancy_before", "occupancy_after"]]).rename(
        columns=lambda key: "Bruta" if key.endswith("before") else "Mantida",
    ).plot.bar(ax=ax[2], rot=0, color=[".6", KEPT])
    resources[["build_seconds", "query_seconds", "analysis_seconds", "figure_seconds"]].rename(
        columns=dict(build_seconds="Árvore", query_seconds="Consultas", analysis_seconds="Análise", figure_seconds="Figuras"),
    ).plot.bar(ax=ax[3], stacked=True, rot=0)
    (resources[["neighbor_peak_rss_bytes", "analysis_peak_rss_bytes"]] / 2**30).rename(
        columns=dict(neighbor_peak_rss_bytes="Vizinhança", analysis_peak_rss_bytes="Análise"),
    ).plot.bar(ax=ax[4], rot=0)
    for panel, label in zip(ax[:5], ("Removidos (%)", "Densidade principal (pontos/m²)", "Ocupação principal (%)",
                                       "Tempo medido (s)", "Pico amostrado de RSS (GiB)"), strict=True):
        panel.set(xlabel="", ylabel=label)
    delta = tables["building_coverage"].loc[lambda rows: ~rows.region.str.endswith("_edge")].copy()
    delta["loss"] = 100 * (delta.occupancy_before - delta.occupancy_after)
    frame = delta.pivot(index="region", columns="experiment_id", values="loss")
    image = ax[5].imshow(frame, cmap="OrRd", vmin=0, aspect="auto")
    ax[5].set(xticks=range(len(frame.columns)), xticklabels=frame.columns, yticks=range(len(frame)),
              yticklabels=frame.index, title="Perda por edificação (p.p.)")
    fig.colorbar(image, ax=ax[5], shrink=.8)
    fig.suptitle("Filtragem revisada" if complete else "Inspeção parcial · revisões pendentes")
    _save(fig, directory, "comparacao-cobertura-e-recursos")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    heights = tables["height_statistics"].loc[lambda rows: rows.region.eq("integral")]
    for i, name in enumerate(integral.index):
        for offset, (status, color) in zip((-.12, .12), (("original", ".55"), ("kept", KEPT)), strict=True):
            row = heights.loc[heights.experiment_id.eq(name) & heights.status.eq(status)].iloc[0]
            axes[0].vlines(i + offset, row.p001, row.p999, color=color)
            axes[0].vlines(i + offset, row.p25, row.p75, color=color, linewidth=4)
            axes[0].scatter(i + offset, row["median"], color=color, s=13)
    axes[0].set(xticks=range(len(integral)), xticklabels=integral.index, ylabel="Cota (m)",
                title="P0,1–P99,9 · bruta em cinza, mantida em azul")
    support = tables["view_support"].loc[lambda rows: rows.region.eq("integral") & rows.distinct_views.ge(2)]
    for ax, outcome, label in zip(axes[1:], ("kept", "rejected"), ("Mantidos", "Rejeitados"), strict=True):
        frame = support.loc[support.status.eq(outcome)].pivot(index="experiment_id", columns="distinct_views", values="fraction")
        frame.fillna(0).reindex(columns=range(2, 7), fill_value=0).plot.bar(
            stacked=True, ax=ax, colormap="viridis", rot=0,
        )
        ax.set(title=label, xlabel="", ylabel="Fração dos pontos", ylim=(0, 1))
        ax.legend(title="Vistas", fontsize=7)
    _save(fig, directory, "comparacao-cotas-e-vistas")
