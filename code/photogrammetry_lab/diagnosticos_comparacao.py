"""Generate scientific diagnostics and publish verified 12A manuscript products."""

from contextlib import redirect_stdout
from io import StringIO
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import bounds as window_bounds

from .armazenamento import locked_update
from .build_variables_tex import consolidated_tex
from .catalogo_produtos import _check_reference
from .comparacao_planimetrica import (
    COMPARISON_TABLES, STAGE, comparison_table, verify_comparison,
)
from .diagnosticos_digitalizacao import _markdown_table, _rgba
from .diagnosticos_ortofotos import _map, _save
from .filtragem_nuvens import _artifact, _publish_artifact
from .latex_utils import save_variable_as_tex
from .metricas_comparacao import POINT_I, POINT_O, SAMPLES, STRATEGIES
from .mosaicos import LocalGrid
from .ortorretificacao import PRODUCTS
from .paths import ProjectPaths, module_path
from .publicacao import ArticlePublisher, article_files, published_matches
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference
from .revisao_observacoes import P07

MAIN = STRATEGIES[0]
EXTENDED = STRATEGIES[1]
COMMON = SAMPLES[1]
STRICT = SAMPLES[2]
MACROS = "12a_comparacao.tex"
REPORT_STAGE = "12a_planimetric_report"
NOTEBOOK = "code/12a-comparacao_planimetrica.ipynb"
TESTS = "tests/test_comparacao_planimetrica.py"
REF_COLOR = "#68f1e1"
ORTHO_COLOR = "#ffc66a"
BUILDING_COLORS = ("#285e93", "#bb6134", "#4d7952", "#a03c73", "#7467af")
STRATEGY_LABELS = dict(zip(STRATEGIES, ("A · oito raios", "B · raios disponíveis", "C · mesmas fotografias"), strict=True))
COMPONENTS = dict(rmse_x_m="EMQ X", rmse_y_m="EMQ Y", rmse_xy_m="EMQ XY")
WORD = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
FIGURES = (
    "12a-emq-configuracoes", "12a-emq-estrategias", "12a-distribuicoes", "12a-emq-edificacoes",
    "12a-vetores-xy", "12a-decomposicao", "12a-area-perimetro", "12a-sobreposicao",
)


def _sample(table, strategy=MAIN, sample=COMMON):
    return table.loc[table.strategy.eq(strategy) & table["sample"].eq(sample)]


def _setup_categories(ax, labels):
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-.5, len(labels) - .5)


def _rmse_figures(tables, labels, directory):
    grouped = tables["metricas_configuracoes"].sort_values("experiment")
    main = _sample(grouped)
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for field, color, side in zip(COMPONENTS, ("#a35b38", "#509285", "#24588e"), (-.24, 0, .24), strict=True):
        ax.bar(np.arange(len(labels)) + side, main[field], width=.23, color=color, label=COMPONENTS[field])
    ax.set(ylabel="EMQ (m)", title=f"Referência fixa de oito raios · {main.n_vertices.min()} vértices comuns")
    ax.legend(loc="upper center", ncols=3, frameon=False)
    ax.margins(y=.24)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    _setup_categories(ax, labels)
    _save(fig, directory, FIGURES[0])

    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for strategy, color, marker, style, width in zip(
        STRATEGIES, ("#24588e", "#a35b38", "#509285"), ("o", None, "^"), ("-", "--", ":"), (2.5, 1.1, 1.4), strict=True,
    ):
        data = _sample(grouped, strategy, STRICT)
        ax.plot(range(len(labels)), data.rmse_xy_m, color=color, marker=marker, ls=style,
                label=STRATEGY_LABELS[strategy], lw=width, ms=5)
    ax.set(ylabel="EMQ XY (m)", title=f"Amostra estrita entre estratégias · {data.n_vertices.min()} vértices por configuração")
    ax.margins(y=.32)
    ax.legend(loc="upper center", ncols=3, frameon=False)
    ax.grid(axis="y", alpha=.22)
    _setup_categories(ax, labels)
    _save(fig, directory, FIGURES[1])


def _distribution_and_heatmap(tables, labels, directory):
    pairs = tables["discrepancias_vertices"]
    pairs = pairs.loc[pairs.strategy.eq(MAIN) & pairs[COMMON]]
    groups = [part.distance_m.to_numpy() for _, part in pairs.groupby("experiment", sort=True)]
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    box = ax.boxplot(groups, positions=range(len(groups)), widths=.55, patch_artist=True,
                     showfliers=True, medianprops=dict(color="#244361"),
                     flierprops=dict(marker="o", markersize=4, markeredgecolor="#43596b", alpha=.8))
    for patch in box["boxes"]:
        patch.set(facecolor="#c3d7e6", edgecolor="#587c95")
    ax.scatter(range(len(groups)), [np.sqrt(np.mean(group**2)) for group in groups],
               marker="D", s=20, color="#bd652f", label="EMQ XY", zorder=3)
    ax.legend(frameon=False)
    ax.set(ylabel="Magnitude da discrepância (m)", title="Referência fixa de oito raios · amostra comum")
    ax.grid(axis="y", alpha=.22)
    _setup_categories(ax, labels)
    _save(fig, directory, FIGURES[2])

    matrix = _sample(tables["metricas_configuracoes_edificacoes"]).pivot(
        index="building_id", columns="experiment", values="rmse_xy_m").sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(8, 3.35), layout="constrained")
    colourmap = plt.get_cmap("cividis").with_extremes(bad="#e8e8e8")
    values = np.ma.masked_invalid(matrix.to_numpy())
    vmax = max(float(values.max()), 1e-12)
    image = ax.imshow(values, cmap=colourmap, aspect="auto", vmin=0, vmax=vmax)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "—", ha="center", va="center",
                color="white" if np.isfinite(value) and value < .54 * vmax else "#171b22", fontsize=9)
    ax.set_yticks(range(len(matrix)), matrix.index)
    _setup_categories(ax, labels)
    ax.set(title="EMQ XY por edificação · referência fixa de oito raios")
    fig.colorbar(image, ax=ax, label="EMQ XY (m)", shrink=.88)
    _save(fig, directory, FIGURES[3])


def _vectors_figure(tables, labels, directory):
    pairs = tables["discrepancias_vertices"]
    pairs = pairs.loc[pairs.strategy.eq(MAIN) & pairs[COMMON]]
    bound = 1.10 * max(1e-6, pairs[["delta_x_m", "delta_y_m"]].abs().to_numpy().max())
    buildings = sorted(pairs.building_id.unique())
    colors = dict(zip(buildings, BUILDING_COLORS, strict=True))
    fig, axes = plt.subplots(2, 4, figsize=(9.0, 5.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.98, top=.86, bottom=.12, hspace=.30, wspace=.20)
    for (_, group), label, ax in zip(pairs.groupby("experiment", sort=True), labels, axes.flat, strict=True):
        for building, points in group.groupby("building_id"):
            ax.scatter(points.delta_x_m, points.delta_y_m, s=13, facecolors="none", edgecolors=colors[building],
                       lw=.8, alpha=.83)
        ax.axhline(0, color="#bfc6cd", lw=.8, zorder=0)
        ax.axvline(0, color="#bfc6cd", lw=.8, zorder=0)
        ax.scatter([0], [0], c="#273234", marker="+", s=24, zorder=4)
        ax.quiver(0, 0, group.delta_x_m.mean(), group.delta_y_m.mean(),
                  angles="xy", scale_units="xy", scale=1, color="#171b22", width=.012, zorder=5)
        ax.set(xlim=(-bound, bound), ylim=(-bound, bound), aspect="equal",
               title=label.replace("\n", " · "))
        ax.locator_params(nbins=4)
        ax.tick_params(labelsize=8)
    handles = [Line2D([], [], ls="none", marker="o", mfc="none", mec=c, label=b) for b, c in colors.items()]
    handles.append(Line2D([], [], color="#171b22", marker=">", label="Vetor médio"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .97), ncols=len(handles), frameon=False)
    fig.supxlabel("ΔX (m) · interseção menos ortofoto")
    fig.supylabel("ΔY (m)")
    _save(fig, directory, FIGURES[4])


def _roof_axes(ax, raster_path, envelope, title, *, scale):
    with rasterio.open(raster_path) as raster:
        grid = LocalGrid.from_dataset(raster)
        window = grid.window_for(envelope)
        left, bottom, right, top = window_bounds(window, raster.transform)
        _map(ax, _rgba(raster, window), (left, right, bottom, top), title, scale=scale)
    ax.set(xlim=(envelope[0], envelope[2]), ylim=(envelope[1], envelope[3]))
    ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
    ax.ticklabel_format(useOffset=False, style="plain")


def _draw_comparison(ax, vertices, edges):
    for suffix, color in (("i", REF_COLOR), ("o", ORTHO_COLOR)):
        for row in edges.loc[edges[f"available_{suffix}"]].to_dict("records"):
            x = [row[f"{p}_x_m_{suffix}"] for p in ("start", "end")]
            y = [row[f"{p}_y_m_{suffix}"] for p in ("start", "end")]
            ax.plot(x, y, color="#17262b", lw=2.1)
            ax.plot(x, y, color=color, lw=1.05)
    subset = vertices.loc[vertices.eligible]
    if len(subset):
        x, y = subset[POINT_O].to_numpy().T
        ax.quiver(x, y, subset.x_i_m - x, subset.y_i_m - y, angles="xy", scale_units="xy", scale=1,
                  color="#fbfbff", edgecolor="#182126", linewidth=.26, width=.006, zorder=5)


def _roof_figures(paths, consolidation, tables, directory):
    sources = consolidation["request"]["sources"]["configurations"]
    rasters = {experiment: _check_reference(paths, spec["orthophoto_products"][PRODUCTS["orthophoto"]])
               for experiment, spec in sources.items()}
    pairs = tables["discrepancias_vertices"]
    pairs = pairs.loc[pairs.strategy.eq(EXTENDED)]
    edges = tables["discrepancias_arestas"]
    edges = edges.loc[edges.strategy.eq(EXTENDED)]
    outlines = tables["metricas_contornos"]
    outlines = outlines.loc[outlines.strategy.eq(EXTENDED)].set_index(["experiment", "building_id"])
    for building, roof in edges.groupby("building_id", sort=True):
        vertices = pairs.loc[pairs.building_id.eq(building)]
        xy = roof[[f"{position}_{axis}_m_{suffix}" for suffix in ("i", "o") for position in ("start", "end")
                   for axis in ("x", "y")]].to_numpy().reshape(-1, 2)
        lo, hi = np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)
        margin = max(1.5, np.max(hi - lo) * .07)
        envelope = [*(lo - margin), *(hi + margin)]
        ncols = min(4, len(rasters))
        nrows = (len(rasters) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.50 * ncols, 2.5 * nrows + .64), squeeze=False,
                                 sharex=True, sharey=True)
        fig.subplots_adjust(left=.075, right=.985, top=.83, bottom=.115, hspace=.21, wspace=.13)
        fig.suptitle(f"{building} · referência fixa com os raios disponíveis", y=.98)
        for i, (experiment, raster) in enumerate(sorted(rasters.items())):
            ax = axes.flat[i]
            subset = vertices.loc[vertices.experiment.eq(experiment)]
            geom = outlines.loc[(experiment, building)]
            note = "" if geom.polygon_comparable else " · contorno indisponível"
            _roof_axes(ax, raster, envelope, f"{experiment} · {geom.n_photos} fotos{note}", scale=i == 0)
            _draw_comparison(ax, subset, roof.loc[roof.experiment.eq(experiment)])
            ax.label_outer()
        for ax in list(axes.flat)[len(rasters):]:
            ax.set_axis_off()
        handles = [Line2D([], [], color=c, lw=3, label=label) for c, label in (
            ("#278278", "Interseção"), ("#ad6624", "Digitalização"), ("#27333d", "Vetor ortofoto → interseção"),
        )]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .938), frameon=False, ncols=3)
        _save(fig, directory, f"12a-{building.lower()}-contornos")


def _decomposition(tables, labels, directory):
    data = _sample(tables["metricas_configuracoes"].sort_values("experiment"))
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.0), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": (1.25, 1)})
    for name, label, color, marker in (("rmse_xy_m", "EMQ XY", "#24588e", "o"),
                                       ("mean_shift_m", "Deslocamento médio D", "#a35b38", "s"),
                                       ("dispersion_m", "Dispersão S", "#509285", "^")):
        axes[0].plot(range(len(labels)), data[name], label=label, color=color, marker=marker, lw=1.3, ms=4)
    axes[0].set(ylabel="Magnitude (m)", title="Decomposição do EMQ · referência fixa de oito raios")
    axes[0].legend(frameon=False, ncols=3, loc="upper center")
    axes[0].margins(y=.28)
    shift = 100 * data.mse_shift_fraction
    axes[1].bar(range(len(labels)), shift, color="#a35b38", width=.57, label="D²")
    axes[1].bar(range(len(labels)), 100 * data.mse_dispersion_fraction, bottom=shift,
                color="#509285", width=.57, label="S²")
    axes[1].set(ylabel="Participação no MSE (%)", ylim=(0, 100))
    for i, (d, s) in enumerate(zip(shift, 100 * data.mse_dispersion_fraction, strict=True)):
        for value, bottom in ((d, 0), (s, d)):
            if pd.notna(value) and value >= 10:
                axes[1].text(i, bottom + value / 2, f"{value:.0f}", color="white", ha="center", va="center", fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    _setup_categories(axes[1], labels)
    _save(fig, directory, FIGURES[5])


def _geometry_figures(tables, labels, directory):
    contours = tables["metricas_contornos"]
    contours = contours.loc[contours.strategy.eq(EXTENDED)].sort_values("experiment")
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, layout="constrained")
    fig.suptitle("Dimensões dos contornos · referência fixa com os raios disponíveis")
    for (b, group), color in zip(contours.groupby("building_id"), BUILDING_COLORS, strict=True):
        for ax, col in zip(axes, ("delta_area_pct", "delta_perimeter_pct"), strict=True):
            ax.plot(range(len(labels)), group[col], color=color, marker="o", ms=3.6, lw=1.1, label=b)
    for ax, y in zip(axes, ("Diferença de área (%)", "Diferença de perímetro (%)"), strict=True):
        ax.axhline(0, color="#252b36", lw=.7, zorder=0)
        ax.set(ylabel=y)
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(BUILDING_COLORS), frameon=False)
    _setup_categories(axes[1], labels)
    _save(fig, directory, FIGURES[6])

    valid = contours.loc[contours.polygon_comparable]
    fig, ax = plt.subplots(figsize=(6.1, 4.7), layout="constrained")
    ax.plot([0, 1], [0, 1], ls="--", lw=.9, color="#92979f", zorder=0)
    for (building, group), color in zip(valid.groupby("building_id"), BUILDING_COLORS, strict=True):
        ax.scatter(group.iou, group.iou_translated, s=27, facecolors="none", edgecolors=color, label=building)
    left = max(0, min(valid[["iou", "iou_translated"]].min()) - .06)
    ax.set(xlabel="IoU original", ylabel="IoU após remover a translação média", xlim=(left, 1.025), ylim=(left, 1.025),
           title="Sobreposição dos contornos · estratégia B", aspect="equal")
    ax.legend(loc="lower right", frameon=False, ncols=2)
    _save(fig, directory, FIGURES[7])


def _spelled(number):
    return "_".join(WORD[int(digit)].lower() for digit in str(int(number)))


def write_macros(run, tables, target):
    """Use the standard LaTeX writer and embed explicit sample and weighting names."""
    ready = run.manifest["result"]["readiness"]
    names = ("eight_rays", "available_rays", "same_photos")
    values = dict(planimetric_eight_ray_reference_vertices=ready["eight_ray_reference_vertices"],
                  planimetric_complementary_reference_vertices=ready["complementary_reference_vertices"])
    for strategy, name in zip(STRATEGIES, names, strict=True):
        for sample, key in zip(SAMPLES, ("available", "common_configurations", "strict_strategies"), strict=True):
            row = _sample(tables["metricas_globais"], strategy, sample).iloc[0]
            prefix = f"planimetric_{name}_{key}"
            values[f"{prefix}_pairs"] = int(row.n_pairs)
            values[f"{prefix}_vertices"] = int(row.n_vertices)
            if sample == STRICT or (strategy == MAIN and sample == COMMON):
                for field, label in dict(
                    rmse_x_m="rmse_x", rmse_y_m="rmse_y", rmse_xy_m="rmse_xy",
                    median_distance_m="median_distance", max_distance_m="maximum_distance",
                    mean_shift_m="mean_shift", dispersion_m="dispersion",
                ).items():
                    values[f"{prefix}_per_pair_{label}_metres"] = row[field]
                values[f"{prefix}_equal_building_rmse_xy_metres"] = row.equal_building_rmse_xy_m
    for (table, key), group in ((("metricas_configuracoes", "experiment"), "configuration"),
                                (("metricas_edificacoes", "building_id"), "building")):
        for row in _sample(tables[table]).itertuples(index=False):
            suffix = _spelled(getattr(row, key)[1:])
            values[f"planimetric_eight_rays_common_configurations_{group}_{suffix}_per_pair_rmse_xy_metres"] = row.rmse_xy_m
    contours = tables["metricas_contornos"].loc[lambda df: df.polygon_comparable]
    for strategy, name in zip(STRATEGIES, names, strict=True):
        values[f"planimetric_{name}_complete_homologous_contours"] = int(contours.strategy.eq(strategy).sum())
    expanded = contours.loc[contours.strategy.eq(EXTENDED)]
    for field, label in dict(delta_area_m2="area_difference_square_metres", delta_area_pct="area_difference_percent",
                             delta_perimeter_m="perimeter_difference_metres", delta_perimeter_pct="perimeter_difference_percent",
                             iou="iou_fraction", iou_translated="translated_iou_fraction", shape_rmse_m="shape_rmse_metres").items():
        values[f"planimetric_available_rays_complete_contours_median_{label}"] = expanded[field].median()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder, redirect_stdout(StringIO()):
        piece = Path(folder) / "macro.tex"
        definitions = []
        for name, value in values.items():
            save_variable_as_tex(name, value if pd.notna(value) else r"\textemdash{}", piece, precision=4, rebuild=False)
            definitions.append(piece.read_text(encoding="utf-8"))
    target.write_text("% Stage 12A. Original scientific precision is retained in the CSV files.\n" + "".join(definitions),
                      encoding="utf-8")


METRIC_LABELS = dict(n_pairs="Pares", rmse_x_m="EMQ X (m)", rmse_y_m="EMQ Y (m)", rmse_xy_m="EMQ XY (m)",
                     mean_distance_m="Média (m)", median_distance_m="Mediana (m)", sd_distance_m="DP (m)",
                     mean_shift_m="D (m)", dispersion_m="S (m)", shift_pct="D²/MSE (%)",
                     equal_building_rmse_xy_m="EMQ por edificação (m)")
GEOMETRY_LABELS = dict(delta_area_m2="Δ área (m²)", delta_area_pct="Δ área (%)",
                       delta_perimeter_m="Δ perímetro (m)", delta_perimeter_pct="Δ perímetro (%)",
                       iou="IoU original", iou_translated="IoU transladada", shape_rmse_m="EMQ de forma (m)")


def _main_metrics(frame):
    return _sample(frame).assign(shift_pct=lambda df: 100 * df.mse_shift_fraction)


def _diagnostic_tables(tables, work):
    folder = work / "tables"
    folder.mkdir()
    counts = tables["inventario_comparacoes"].pivot_table(index="experiment", columns="strategy", values="eligible", aggfunc="sum")
    configurations = tables["configuracoes"].set_index("experiment")
    availability = configurations[["n_photos"]].join(counts).reset_index()
    availability.to_csv(folder / "disponibilidade.csv", index=False)
    primary = _main_metrics(tables["metricas_configuracoes"]).sort_values("experiment")[["experiment", *METRIC_LABELS]]
    primary.to_csv(folder / "comparacao-principal.csv", index=False)
    return availability, primary


def _report_text(run, tables, report_id, folder, figures, availability, primary, elapsed):
    ready, versions = run.manifest["result"]["readiness"], run.manifest["request"]["versions"]
    inventory = tables["inventario_comparacoes"]
    fixed = inventory.loc[inventory.strategy.eq(EXTENDED) & inventory.reference_type.eq("all_available_rays")]
    complement = fixed.drop_duplicates(["building_id", "vertex_id"]).sort_values(["building_id", "vertex_id"])
    absent = inventory.loc[inventory.strategy.eq(STRATEGIES[2]) & ~inventory.eligible]
    samples = tables["inventario_amostras"].assign(label=lambda df: df.strategy.map(STRATEGY_LABELS))
    summaries = tables["metricas_globais"].loc[lambda df: df["sample"].isin((COMMON, STRICT))]
    summaries = summaries.assign(label=summaries.strategy.map(STRATEGY_LABELS), shift_pct=100 * summaries.mse_shift_fraction)
    contours = tables["metricas_contornos"]
    valid = contours.loc[contours.polygon_comparable]
    expanded = valid.loc[valid.strategy.eq(EXTENDED)]
    shape = expanded.groupby("building_id")[list(GEOMETRY_LABELS)].median().reset_index()
    ranges = expanded[list(GEOMETRY_LABELS)].agg(["min", "median", "max"]).reset_index(names="statistic")
    edge_table = tables["discrepancias_arestas"]
    b_edges = edge_table.loc[edge_table.strategy.eq(EXTENDED) & edge_table.edge_comparable]
    edge_stats = b_edges[["delta_length_m", "abs_delta_length_m", "delta_azimuth_deg", "abs_delta_azimuth_deg"]].agg(
        ["min", "median", "max"],
    ).reset_index(names="statistic")
    buildings = _main_metrics(tables["metricas_edificacoes"])
    photos = _main_metrics(tables["metricas_numero_fotos"])
    pair_comparisons = _sample(tables["comparacoes_pareadas"])
    transitions = pair_comparisons.loc[pair_comparisons.official_transition | pair_comparisons.extreme_photo_counts]
    context = tables["contexto_verificacao"].groupby(["stage", "dimension"])["observed"].agg(["size", "sum"]).reset_index()
    origins = run.manifest["result"]["digitization_origin"]
    lines = [
        "# 12A — Comparação planimétrica entre os métodos fotogramétricos", "",
        f"Execução científica `{run.id}` · relatório `{report_id}`.",
        f"A execução científica levou {run.manifest['result']['processing_seconds']:.2f} s e a geração dos diagnósticos {elapsed:.2f} s.",
        "", "## Entradas, referências e amostras", "",
        f"Foram associados {ready['expected_active_vertices']} vértices ativos em {ready['expected_buildings']} edificações "
        f"e {ready['expected_configurations']} ortofotos. A análise usou as soluções da 07D, verificadas com os produtos da 07E, "
        "e as digitalizações definitivas da 11C.",
        "", *[f"- {stage} `{versions[key]}`" for stage, key in (
            ("Plano 07C", "plan"), ("Reconstrução 07D", "reconstruction"), ("Análise de precisão 07E", "precision"),
            ("Consolidação 11C", "digitization"), ("Revisão 11B", "review_snapshot"),
        )],
        "", f"A estratégia A tem {ready['eight_ray_reference_vertices']} referências de oito raios. Na estratégia B, "
        f"{ready['complementary_reference_vertices']} referências oficiais complementam essas soluções. Na estratégia C "
        "cada solução usa o identificador e o conjunto exato de fotografias da configuração da ortofoto.",
        "", _markdown_table(complement, dict(building_id="Edificação", vertex_id="Vértice", n_reference_rays="Raios",
                                               reference_configuration_id="Configuração de referência", reference_images="Fotografias")),
        "", _markdown_table(availability, dict(experiment="Configuração", n_photos="Fotos") | STRATEGY_LABELS),
        "", _markdown_table(samples, dict(label="Estratégia", sample="Amostra", n_pairs="Pares", n_vertices="Vértices distintos",
                                           n_buildings="Edificações", n_configurations="Configurações")),
        "", "A amostra disponível considera todos os pares elegíveis. A amostra comum de cada estratégia retém os vértices "
        "presentes nas oito configurações. A amostra estrita usa a interseção dessas três listas.",
        "", "Os casos sem oito raios são preservados no inventário da estratégia A. As ausências da estratégia C estão abaixo.",
        "", _markdown_table(absent, dict(experiment="Configuração", building_id="Edificação", vertex_id="Vértice",
                                          reference_reason="Motivo registrado", missing_images="Observações ausentes")),
        "", "## Discrepâncias por configuração, edificação e quantidade de fotografias", "",
        "As componentes são interseção menos ortofoto no referencial local em metros. O DP resume as magnitudes individuais "
        "com divisor n−1. Os EMQs e a dispersão vetorial usam divisor n. A ponderação complementar "
        "calcula a média dos MSEs por edificação e extrai a raiz.",
        "", _markdown_table(primary, dict(experiment="Configuração") | METRIC_LABELS),
        "", _markdown_table(buildings, dict(building_id="Edificação") | METRIC_LABELS),
        "", _markdown_table(photos, dict(n_photos="Fotos") | METRIC_LABELS),
        "", "Os três quadros anteriores representam a estratégia A na amostra comum.",
        "", _markdown_table(summaries, dict(label="Estratégia", sample="Amostra") | METRIC_LABELS),
        "", "O quadrado do EMQ horizontal é D² + S². D é a magnitude da média dos vetores e S é a raiz da média dos "
        "quadrados após subtrair essa média. A participação de S² no MSE é o complemento da fração de D². "
        "O MSE nulo torna as participações indefinidas.",
        "", "## Comparações pareadas", "",
        "Cada linha usa as mesmas chaves antes e depois. O ganho usa a razão dos dois EMQs e fica vazio quando o "
        "EMQ inicial é zero. A tabela integral inclui as composições com a mesma quantidade de fotografias. "
        "Abaixo estão as transições oficiais compartilhadas e o contraste extremo na análise principal.",
        "", _markdown_table(transitions, dict(before="Antes", after="Depois", official_transition="Transição 07E",
                                              n_vertices="Vértices", rmse_before_m="EMQ antes (m)", rmse_after_m="EMQ depois (m)",
                                              rmse_change_m="Δ EMQ (m)", rmse_reduction_pct="Redução (%)",
                                              reduced_pct="Reduzidos (%)", increased_pct="Aumentados (%)")),
        "", "## Contornos e arestas", "",
        *[f"- {STRATEGY_LABELS[strategy]}. {int(valid.strategy.eq(strategy).sum())} de "
          f"{int(contours.strategy.eq(strategy).sum())} contornos comparáveis." for strategy in STRATEGIES],
        "", "As diferenças dimensionais seguem ortofoto menos referência. A IoU divide a área comum pela área da união. "
        "A IoU transladada usa o contorno da ortofoto temporariamente deslocado pela média dos vetores homólogos. "
        "O EMQ de forma corresponde a S em cada contorno. O procedimento preserva ângulos, dimensões e as coordenadas originais.",
        "", "Medianas por edificação e amplitude global na estratégia B.",
        "", _markdown_table(shape, dict(building_id="Edificação") | GEOMETRY_LABELS),
        "", _markdown_table(ranges, dict(statistic="Estatística") | GEOMETRY_LABELS),
        "", f"A estratégia B tem {len(b_edges)} arestas homólogas comparáveis. Os azimutes são direcionais, no sentido horário "
        "a partir do norte local. As diferenças foram reduzidas ao intervalo [−180°, 180°).",
        "", _markdown_table(edge_stats, dict(statistic="Estatística", delta_length_m="Δ comprimento (m)",
                                             abs_delta_length_m="Magnitude Δ comprimento (m)", delta_azimuth_deg="Δ azimute (°)",
                                             abs_delta_azimuth_deg="Magnitude Δ azimute (°)")),
        "", "## Contexto e limites da comparação", "",
        f"As digitalizações incluem {origins.get('confirmed_proposal', 0) + origins.get('confirmed_alternative', 0)} "
        f"propostas confirmadas e {origins.get('manually_digitized', 0) + origins.get('manually_corrected', 0)} "
        f"intervenções manuais. Os {len(tables['controle_11c'])} registros da amostra de controle foram preservados integralmente. "
        "A E04, as discrepâncias extremas e as soluções 07D utilizáveis com ressalvas participam conforme a disponibilidade registrada.",
        "", "As referências têm incertezas formais, resíduos de reprojeção e dependência da orientação e da calibração. "
        "A digitalização assistida reutiliza observações da interseção, e os vértices e configurações também compartilham insumos. "
        "Os EMQs descrevem a concordância entre os métodos. A interpretação por quantidade de fotografias considera as mudanças "
        "simultâneas de composição, MDT e seleção radiométrica. A etapa 12B tratará a origem física do deslocamento.",
        "", "Os pontos de verificação foram mantidos como contexto independente. A 10B tem leituras em várias ortofotos "
        "de um único ponto físico identificado, P33. Cada etapa conserva sua dimensão e sua convenção de sinal.",
        "", _markdown_table(context, dict(stage="Etapa", dimension="Dimensão", size="Casos", sum="Observados")),
        "", "## Produtos verificados", "",
        f"[Manifesto da execução]({relpath(run.path, folder)}) · [Manifesto do relatório](manifest.json) "
        "· [Lista do ZIP](arquivos-revisao.txt).", "",
        *[f"- [{Path(name).name}]({relpath(run.directory / name, folder)})" for name in sorted(run.manifest["products"])],
        "", f"A prontidão científica para a 12B está registrada como `{str(ready['inputs_ready_for_12b']).lower()}`. "
        "O GeoPackage foi relido com checagem de atributos, coordenadas, tipos e contagens.",
        "", "## Figuras e macros", "",
        *[f"- [{path.stem} PDF](figures/{path.name}) · [PNG](figures/{path.stem}.png)" for path in figures],
        "", f"[Macros LaTeX](variables/{MACROS}) · [Disponibilidade por configuração](tables/disponibilidade.csv) "
        "· [Resumo da comparação principal](tables/comparacao-principal.csv).", "",
    ]
    return "\n".join(lines)


def _archive_files(paths, run, work, report_dir):
    modules = ("comparacao_planimetrica", "metricas_comparacao", "diagnosticos_comparacao",
               "vetores_digitalizacao", "catalogo_produtos", "publicacao")
    entries = [NOTEBOOK, TESTS, "README.md", "REPRODUCING.md", "code/README.md", "data/results/README.md",
               "diagnostics/README.md", "tests/README.md", *map(module_path, modules), paths.relative(run.path)]
    entries.extend(paths.relative(run.directory / name) for name in run.manifest["products"])
    entries.extend(paths.relative(report_dir / p.relative_to(work)) for p in work.rglob("*") if p.is_file())
    entries.extend(paths.relative(report_dir / part) for part in ("manifest.json", "arquivos-revisao.txt"))
    sources = run.manifest["request"]["sources"]
    entries.append(sources["digitization"]["path"])
    entries.extend(name for name in sources["files"] if Path(name).name.endswith("manifest.json")
                   or (Path(name).parent == P07 and Path(name).suffix == ".json"))
    return sorted(set(entries))


def comparison_report(root, run):
    """Build diagnostics independently of the published scientific tables."""
    paths = ProjectPaths(root)
    verify_comparison(paths, run)
    base = paths.diagnostic_stage(STAGE) / "reports"
    request = dict(stage=REPORT_STAGE, comparison=_reference(paths, run.path),
                   code={name: _reference(paths, paths.path(module_path(name))) for name in (
                       "diagnosticos_comparacao", "diagnosticos_ortofotos", "diagnosticos_digitalizacao", "latex_utils",
                   )}, matplotlib=plt.matplotlib.__version__)
    report_dir = base / identity(request)

    def build(work, report_id):
        start = perf_counter()
        tables = {name: comparison_table(run, name) for name in COMPARISON_TABLES}
        configurations = tables["configuracoes"].sort_values("experiment")
        labels = [f"{r.experiment}\n{r.n_photos} fotos" for r in configurations.itertuples(index=False)]
        consolidation = _artifact(_check_reference(paths, run.manifest["request"]["sources"]["digitization"]).parent)
        figures = work / "figures"
        with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False}):
            _rmse_figures(tables, labels, figures)
            _distribution_and_heatmap(tables, labels, figures)
            _vectors_figure(tables, labels, figures)
            _roof_figures(paths, consolidation.manifest, tables, figures)
            _decomposition(tables, labels, figures)
            _geometry_figures(tables, labels, figures)
        write_macros(run, tables, work / "variables" / MACROS)
        availability, primary = _diagnostic_tables(tables, work)
        elapsed = perf_counter() - start
        pdfs = sorted(figures.glob("*.pdf"))
        (work / "relatorio.md").write_text(
            _report_text(run, tables, report_id, report_dir, pdfs, availability, primary, elapsed), encoding="utf-8",
        )
        (work / "arquivos-revisao.txt").write_text(
            "\n".join(_archive_files(paths, run, work, report_dir)) + "\n", encoding="utf-8",
        )
        return dict(figures=len(pdfs), processing_seconds=elapsed)

    with locked_update(paths, base / ".update"):
        return _publish_artifact(base, request, build)


def publish_comparison(root, run, report, *, prepare=True, publish=True):
    """Publish complete diagnostics with authoritative inputs and checked LaTeX snippets."""
    paths = ProjectPaths(root)
    publisher = ArticlePublisher(paths.root)
    files = article_files(report.manifest["products"])

    def gate():
        verify_comparison(paths, run)
        current = _artifact(report.directory)
        request = current.manifest["request"]
        pdfs = {Path(name).stem for name in files if name.endswith(".pdf")}
        pngs = {Path(name).stem for name in files if name.endswith(".png")}
        if (current.manifest != report.manifest or request["stage"] != REPORT_STAGE
                or request["comparison"] != _reference(paths, run.path) or pdfs != pngs
                or len(pdfs) != len(FIGURES) + run.manifest["result"]["readiness"]["expected_buildings"]
                or f"variables/{MACROS}" not in files):
            raise ValueError("O relatório 12A precisa corresponder aos produtos verificados da comparação.")
        return "approved_with_limitations"

    def matches():
        receipt = publisher.current("12a")
        if (not receipt or receipt["origin"] != _reference(paths, report.path) or receipt["files"] != files
                or not published_matches(paths, report.manifest["products"]) or not paths.paper_variables_all.is_file()):
            return False
        snippets = {p.name: p.read_text(encoding="utf-8") for p in paths.paper_variables.glob("*.tex") if p.is_file()}
        return paths.paper_variables_all.read_text(encoding="utf-8") == consolidated_tex(snippets)

    gate()
    if matches():
        return dict(article_products_prepared=True, article_products_published=True, article_files=len(files))
    if not (prepare or publish):
        return dict(article_products_prepared=False, article_products_published=False, article_files=0)
    candidate = publisher.prepare("12a", report.directory, files, manifest=report.path)
    if publish:
        previous = publisher.current("12a")
        retire = previous["files"].keys() - files.keys() if previous else ()
        publisher.publish(candidate, approval_check=gate, retire=retire)
        if not matches():
            raise ValueError("A publicação 12A diverge do relatório ou do agregado LaTeX verificado.")
    return dict(article_products_prepared=True, article_products_published=publish, article_files=len(files) if publish else 0)
