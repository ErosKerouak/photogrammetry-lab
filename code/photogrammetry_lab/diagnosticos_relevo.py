"""Plot and publish the verified geometric relief analysis for the manuscript."""

from contextlib import ExitStack, redirect_stdout
from io import StringIO
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from rasterio.windows import bounds as window_bounds

from .armazenamento import locked_update, read_json
from .build_variables_tex import consolidated_tex
from .catalogo_produtos import _check_reference
from .deslocamento_relevo import EXTENDED, MAIN, NOTEBOOK, STAGE, TABLES, relief_table, verify_relief
from .diagnosticos_comparacao import BUILDING_COLORS, STRATEGY_LABELS, _spelled, publish_comparison
from .diagnosticos_digitalizacao import _markdown_table, _rgba
from .diagnosticos_ortofotos import _map, _save
from .filtragem_nuvens import _artifact, _publish_artifact
from .latex_utils import save_variable_as_tex
from .metricas_comparacao import SAMPLES, STRATEGIES
from .metricas_relevo import MODEL_SAMPLES
from .paths import ProjectPaths, module_path
from .propostas_digitalizacao import MosaicAudit
from .publicacao import ArticlePublisher, article_files, published_matches, select_publication
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference

STAGE_ID = "12b"
REPORT_STAGE = "12b_relief_report"
MACROS = "12b_deslocamento_relevo.tex"
COMMON = SAMPLES[1]
FIGURES = (
    "12b-emqs", "12b-magnitudes", "12b-concordancia-vetorial", "12b-geometria-visada",
    "12b-modelos", "12b-e04", "12b-e01-costuras", "12b-observacoes-originais",
)
OBS, PRED, RES, PLANE = "#24588e", "#a65930", "#3f806b", "#7467af"
VECTOR_COLORS = dict(obs=OBS, pred=PRED, res=RES)
VECTOR_LABELS = dict(obs="Observada · O → I", pred="Prevista · T → I", res="Residual · O → T")


def _metrics(table, scope="global", *, strategy=MAIN, sample=COMMON):
    return table.loc[table.strategy.eq(strategy) & table.scope.eq(scope) & table["sample"].eq(sample)]


def _main(tables, *, modeled=True):
    frame = tables["deslocamento_relevo"]
    use = frame.strategy.eq(MAIN) & frame[COMMON]
    return frame.loc[use & frame.model_eligible if modeled else use]


def _config_labels(data, count):
    return [f"{name}\n{n} pares" for name, n in zip(data.experiment, data[count], strict=True)]


def _emqs_and_models(tables, directory):
    group = _metrics(tables["metricas_deslocamento"], "configuration").sort_values("experiment")
    fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
    x = np.arange(len(group))
    for (kind, color), offset in zip(VECTOR_COLORS.items(), (-.23, 0., .23), strict=True):
        ax.bar(x + offset, group[f"{kind}_rmse_xy_m"], width=.21, label=VECTOR_LABELS[kind].split(" · ")[0], color=color)
    ax.set(ylabel="EMQ XY (m)", title="Estratégia A · mesmos vértices nas três métricas de cada configuração")
    ax.set_xticks(x, _config_labels(group, "n_used"))
    ax.legend(loc="upper center", ncols=3, frameon=False)
    ax.margins(y=.25)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    _save(fig, directory, FIGURES[0])

    pair = _metrics(tables["comparacao_modelos"], "configuration").sort_values("experiment")
    fig, ax = plt.subplots(figsize=(8.2, 3.7), layout="constrained")
    x = np.arange(len(pair))
    for key, name, color, offset in (("horizontal", "Plano horizontal local", PLANE, -.17),
                                      ("bilinear", "MDT bilinear", PRED, .17)):
        ax.bar(x + offset, pair[f"{key}_res_rmse_xy_m"], width=.30, color=color, label=name)
    ax.set(ylabel="EMQ residual (m)", title="Previsões pareadas · referência fixa de oito raios")
    ax.set_xticks(x, _config_labels(pair, "n_paired"))
    ax.legend(loc="upper center", ncols=2, frameon=False)
    ax.margins(y=.27)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    _save(fig, directory, FIGURES[4])


def _magnitudes(tables, directory):
    frame = _main(tables)
    fig, ax = plt.subplots(figsize=(6.2, 5.3), layout="constrained")
    bound = 1.06 * frame[["pred_magnitude_m", "obs_magnitude_m"]].max().max()
    ax.plot([0, bound], [0, bound], lw=1, ls="--", color="#89929b", zorder=0)
    for (building, data), color in zip(frame.groupby("building_id"), BUILDING_COLORS):
        ax.scatter(data.pred_magnitude_m, data.obs_magnitude_m, s=20, facecolors="none", edgecolors=color,
                   alpha=.8, linewidths=.85, label=building)
    alert = frame.loc[frame.mdt_elevated_surface_alert.eq(True)]
    ax.scatter(alert.pred_magnitude_m, alert.obs_magnitude_m, marker="s", s=38, facecolors="none", edgecolors="#1a2228",
               linewidths=.6, label="Superfície elevada · alerta")
    ax.set(xlabel="Magnitude prevista (m)", ylabel="Magnitude observada (m)", xlim=(0, bound), ylim=(0, bound),
           aspect="equal", title="Concordância das magnitudes · estratégia A")
    ax.legend(loc="upper left", frameon=False, ncols=2, fontsize=8)
    _save(fig, directory, FIGURES[1])


def _vector_examples(tables, directory):
    data = _main(tables)
    e04 = data.loc[data.building_id.eq("E04") & data.mdt_elevated_surface_alert.eq(True)]
    e01 = data.loc[data.building_id.eq("E01") & data.experiment.isin(("C03", "C05", "C06"))]
    examples = [group.sort_values("res_magnitude_m").iloc[0] for group in (e01, e04) if not group.empty]
    examples.append(data.loc[data.res_magnitude_m.idxmax()])
    positions = np.array([[r.obs_dx_m, r.obs_dy_m, r.res_dx_m, r.res_dy_m] for r in examples])
    limit = max(np.max(np.abs(positions)) * 1.20, .1)
    fig, panels = plt.subplots(1, len(examples), figsize=(8.9, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, row in zip(np.atleast_1d(panels), examples, strict=True):
        o, t, i = (0, 0), (row.res_dx_m, row.res_dy_m), (row.obs_dx_m, row.obs_dy_m)
        for key, start, end in (("obs", o, i), ("pred", t, i), ("res", o, t)):
            ax.annotate("", end, start, arrowprops=dict(arrowstyle="->", color=VECTOR_COLORS[key],
                                                       lw=2, shrinkA=0, shrinkB=0))
        for label, xy, displacement in (("O", o, (-9, -11)), ("T", t, (4, -8)), ("I", i, (5, 3))):
            ax.scatter(*xy, s=12, color="#232e36", zorder=3)
            ax.annotate(label, xy, xytext=displacement, textcoords="offset points", fontsize=8)
        ax.axhline(0, color="#ccd0d4", lw=.6, zorder=0)
        ax.axvline(0, color="#ccd0d4", lw=.6, zorder=0)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
               title=f"{row.experiment} · {row.building_id}/{row.vertex_id}")
        ax.locator_params(nbins=4)
    handles = [Line2D([], [], color=c, lw=2, label=VECTOR_LABELS[k]) for k, c in VECTOR_COLORS.items()]
    fig.legend(handles=handles, loc="outside upper center", frameon=False, ncols=3)
    fig.supxlabel("X relativo a O (m)")
    fig.supylabel("Y relativo a O (m)")
    _save(fig, directory, FIGURES[2])


def _viewing_geometry(tables, directory):
    frame = _main(tables)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    for key, color in VECTOR_COLORS.items():
        for ax, x in zip(axes, ("ray_theta_deg", "h_i_m"), strict=True):
            ax.scatter(frame[x], frame[f"{key}_magnitude_m"], s=13, color=color, alpha=.58,
                       linewidths=0, label=VECTOR_LABELS[key].split(" · ")[0])
    axes[0].set(xlabel="Ângulo de visada do raio (°)", ylabel="Magnitude (m)")
    axes[1].set(xlabel="Separação vertical no XY de referência, hᵢ (m)", ylabel="Magnitude (m)")
    axes[1].axvline(0, color="#929aa0", lw=.7, zorder=0)
    axes[0].legend(frameon=False, ncols=3, loc="upper left", fontsize=8)
    for ax in axes:
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle("Geometria de visada e diferença vertical · estratégia A")
    _save(fig, directory, FIGURES[3])


def _e04_figure(tables, directory):
    e04 = tables["diagnostico_e04"].sort_values("experiment")
    scoped = _metrics(tables["metricas_deslocamento"], "configuration_building", strategy=EXTENDED)
    scoped = scoped.loc[scoped.building_id.eq("E04")].set_index("experiment").loc[e04.experiment]
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.3), sharex=True, layout="constrained")
    x = np.arange(len(e04))
    for ax in axes:
        for idx in x[e04.prior_elevated_surface_alert.to_numpy(dtype=bool)]:
            ax.axvspan(idx-.48, idx+.48, color="#f4e6cd", alpha=.74, zorder=0)
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
    for field, color, label in (("h_i_m_median", OBS, "Na referência"), ("h_t_m_median", PRED, "Na interseção prevista"),
                                ("h_o_m_median", RES, "Na digitalização")):
        axes[0].plot(x, e04[field], color=color, label=label, marker="o", ms=4)
    axes[0].axhline(0, color="#606b72", linewidth=.65)
    axes[0].set(ylabel="Separação vertical (m)")
    axes[0].legend(ncols=3, frameon=False, loc="upper center", fontsize=8)
    axes[0].margins(y=.28)
    axes[1].bar(x, e04.stage_10_mdt_median_minus_ring_m, width=.5, color=PLANE)
    axes[1].axhline(0, color="#606b72", linewidth=.65)
    axes[1].set(ylabel="MDT interior − entorno (m)")
    for kind, color in VECTOR_COLORS.items():
        axes[2].plot(x, scoped[f"{kind}_rmse_xy_m"], color=color, label=VECTOR_LABELS[kind].split(" · ")[0], marker="o", ms=4)
    axes[2].set(ylabel="EMQ XY (m)")
    axes[2].legend(ncols=3, frameon=False, loc="upper center", fontsize=8)
    axes[2].margins(y=.30)
    axes[2].set_xticks(x, e04.experiment)
    fig.suptitle("E04 · fundo ocre indica alerta de superfície elevada herdado das etapas 09C e 10")
    _save(fig, directory, FIGURES[5])


def _seam_figure(inputs, tables, directory):
    edges = tables["diagnosticos_arestas"]
    roof = edges.loc[edges.strategy.eq(EXTENDED) & edges.building_id.eq("E01")]
    contours = tables["diagnosticos_contornos"]
    cases = contours.loc[contours.strategy.eq(EXTENDED) & contours.building_id.eq("E01")]
    cases = cases.loc[cases.edges_crossing_seams.gt(0)].sort_values("experiment")
    caption = "E01 · borda digitalizada e segmentos previstos nas ortofotos com costura"
    if cases.empty:
        cases = contours.loc[contours.strategy.eq(EXTENDED) & contours.building_id.eq("E01")].head(1)
    selected = roof.loc[roof.experiment.isin(cases.experiment)]
    fields = [f"{end}_{axis}_m_{method}" for method in ("i", "o", "t") for end in ("start", "end") for axis in ("x", "y")]
    points = selected[fields].to_numpy().reshape(-1, 2)
    envelope = [*(np.nanmin(points, axis=0)-1.5), *(np.nanmax(points, axis=0)+1.5)]
    n = len(cases)
    fig, axes = plt.subplots(1, n, figsize=(3.05*n, 4.15), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.08, right=.985, top=.78, bottom=.13, wspace=.19)
    figure_styles = dict(i=("#77d4ff", "Interseção", "-"), o=("#ffcd6a", "Digitalização", "-"),
                         t=("#c4faa2", "Segmentos previstos", "--"))
    seam_color = "#f58adb"
    for idx, (row, ax) in enumerate(zip(cases.itertuples(index=False), axes.flat, strict=True)):
        run, grid, _ = inputs.orthophotos[row.experiment]
        with ExitStack() as stack:
            audit = MosaicAudit(stack, run, grid, inputs.settings)
            window = grid.window_for(envelope)
            left, bottom, right, top = window_bounds(window, audit.mosaic.transform)
            _, seams = audit.source_window(window)
            _map(ax, _rgba(audit.mosaic, window), (left, right, bottom, top),
                 f"{row.experiment} · {row.n_used}/{row.expected_vertices_o} vértices previstos",
                 seams=seams, scale=idx == 0)
            if len(seams):
                ax.collections[-1].set_colors(seam_color)
        part = selected.loc[selected.experiment.eq(row.experiment)]
        for edge in part.to_dict("records"):
            for method, (color, _, style) in figure_styles.items():
                if method == "t" and not edge["prediction_endpoints_available"]:
                    continue
                segment = [[edge[f"{end}_{axis}_m_{method}"] for axis in ("x", "y")] for end in ("start", "end")]
                if np.isfinite(segment).all():
                    ax.plot(*np.asarray(segment).T, lw=2.4, color="#1b252a", zorder=2)
                    ax.plot(*np.asarray(segment).T, lw=1.15, color=color, ls=style, zorder=3)
        ax.locator_params(nbins=4)
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.label_outer()
    handles = [Line2D([], [], color=c, ls=ls, lw=2.5, label=label) for c, label, ls in figure_styles.values()]
    handles.append(Line2D([], [], color=seam_color, label="Costura radiométrica"))
    fig.legend(handles=handles, frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(.5, .93), fontsize=8)
    fig.suptitle(caption, y=.99)
    _save(fig, directory, FIGURES[6])


def _observation_figure(tables, directory):
    core = _main(tables)
    fields = ["experiment", "building_id", "vertex_id", "strategy"]
    data = tables["diagnosticos_observacoes_originais"].merge(core[fields], on=fields, validate="one_to_one")
    data = data.loc[data.confirmed_original & data.reprojection_magnitude_px.notna()]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    direct = data.digitization_status.isin(("confirmed_proposal", "confirmed_alternative"))
    for part, color, marker, label in ((data.loc[direct], OBS, "o", "Propostas confirmadas"),
                                       (data.loc[~direct], PRED, "^", "Digitalização manual")):
        ax.scatter(part.reprojection_magnitude_px, part.orthophoto_residual_m, color=color, marker=marker, s=26,
                   alpha=.68, linewidths=0, label=f"{label} · {len(part)} pares")
    ax.set(xlabel="Magnitude da reprojeção menos observação original (px)",
           ylabel="Magnitude residual na ortofoto (m)", title="Observações fotográficas e diferenças na ortofoto · estratégia A")
    ax.set_xscale("symlog", linthresh=1)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=.16)
    _save(fig, directory, FIGURES[7])


def write_relief_macros(run, tables, path):
    """Define deterministic numbers with explicit model, sample and unit names."""
    result = run.manifest["result"]["readiness"]
    values = dict(relief_all_strategies_traced_cases=result["traced_comparisons"],
                  relief_all_strategies_distinct_rays=result["unique_rays_traced"],
                  relief_all_strategies_compatible_cases=result["mosaic_compatible_predictions"],
                  relief_all_strategies_ambiguous_cases=result["ambiguous_predictions"])
    metric = tables["metricas_deslocamento"]
    labels = ("eight_rays", "available_rays", "same_photos")
    fields = dict(obs_rmse_xy_m="observed_rmse_metres", pred_rmse_xy_m="predicted_rmse_metres",
                  res_rmse_xy_m="residual_rmse_metres", rmse_gain_pct="rmse_gain_percent",
                  mse_gain_pct="mse_gain_percent", direction_difference_deg_median="direction_median_degrees",
                  cross_term_m2="quadratic_cross_square_metres")
    for strategy, label in zip(STRATEGIES, labels, strict=True):
        for sample, name in ((COMMON, "common_configurations"), (MODEL_SAMPLES[0], "modeled_common_configurations")):
            row = _metrics(metric, strategy=strategy, sample=sample).iloc[0]
            prefix = f"relief_{label}_{name}"
            values[prefix+"_modeled_pairs"] = int(row.n_used)
            values[prefix+"_modeled_percent"] = 100 * row.n_used / row.n_planimetric_eligible if row.n_planimetric_eligible else np.nan
            values.update({prefix+"_bilinear_"+key: row[field] for field, key in fields.items()})
    for row in _metrics(metric, "configuration").itertuples(index=False):
        prefix = f"relief_eight_rays_common_configurations_{_spelled(row.experiment[1:])}_bilinear"
        values[prefix+"_modeled_pairs"] = int(row.n_used)
        for key, name in fields.items():
            if key in ("obs_rmse_xy_m", "pred_rmse_xy_m", "res_rmse_xy_m"):
                values[f"{prefix}_{name}"] = getattr(row, key)
    pair = _metrics(tables["comparacao_modelos"]).iloc[0]
    for key in ("bilinear", "horizontal"):
        values[f"relief_eight_rays_common_configurations_paired_{key}_residual_rmse_metres"] = pair[f"{key}_res_rmse_xy_m"]
    values["relief_eight_rays_common_configurations_paired_bilinear_smaller_percent"] = pair.bilinear_smaller_pct
    e04 = _metrics(metric, "building").set_index("building_id").loc["E04"]
    for field, name in fields.items():
        if field.endswith("_rmse_xy_m"):
            values[f"relief_eight_rays_common_configurations_building_four_bilinear_{name}"] = e04[field]
    seams = tables["resumo_costuras"]
    crossed = seams.loc[seams.scope.eq("seam_presence") & seams.crosses.eq(True)]
    if len(crossed):
        row = crossed.iloc[0]
        values |= dict(relief_available_rays_crossed_seam_edges=int(row.n_crossed_edges),
                       relief_available_rays_crossed_seam_modeled_edges=int(row.n_modeled_edges),
                       relief_available_rays_crossed_seam_median_length_residual_metres=row.median_abs_length_residual_m)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder, redirect_stdout(StringIO()):
        target = Path(folder) / "macro.tex"
        definitions = []
        for name, number in values.items():
            save_variable_as_tex(name, number if pd.notna(number) else r"\textemdash{}", target, precision=4, rebuild=False)
            definitions.append(target.read_text(encoding="utf-8"))
    path.write_text("% Stage 12B. Geometric comparisons in the original local frame.\n" + "".join(definitions), encoding="utf-8")


METRIC_HEADER = dict(n_used="Pares modelados", obs_rmse_xy_m="EMQ observado (m)", pred_rmse_xy_m="EMQ previsto (m)",
                     res_rmse_xy_m="EMQ residual (m)", rmse_gain_pct="Redução EMQ (%)", mse_gain_pct="Redução MSE (%)",
                     cross_term_m2="Termo cruzado (m²)", direction_difference_deg_median="Ângulo mediano (°)",
                     residual_parallel_m_median="Paralela mediana (m)", residual_transverse_m_median="Transversal mediana (m)")


def _num(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",") if pd.notna(value) else "—"


def _report_text(run, tables, report_dir, elapsed):
    scientific = run.manifest["result"]
    ready = scientific["readiness"]
    individual = tables["deslocamento_relevo"]
    metrics = tables["metricas_deslocamento"]
    report_id = report_dir.name
    primary = _metrics(metrics).iloc[0]
    common = _metrics(metrics, sample=MODEL_SAMPLES[0]).iloc[0]
    strategies = metrics.loc[metrics.scope.eq("global") & metrics["sample"].isin((SAMPLES[0], COMMON, MODEL_SAMPLES[1]))]
    strategies = strategies.assign(label=strategies.strategy.map(STRATEGY_LABELS))
    cfg = _metrics(metrics, "configuration").sort_values("experiment")
    buildings = _metrics(metrics, "building").sort_values("building_id")
    pair = _metrics(tables["comparacao_modelos"]).iloc[0]
    available = individual.groupby(["experiment","strategy"]).model_eligible.agg(["size", "sum"]).reset_index()
    available["label"] = available.strategy.map(STRATEGY_LABELS)
    unavailable = individual.loc[~individual.model_eligible]
    status = unavailable.groupby(["strategy", "model_state"], dropna=False).size().reset_index(name="cases")
    e04 = tables["diagnostico_e04"]
    flagged = e04.loc[e04.prior_elevated_surface_alert.eq(True)]
    ordinary = e04.loc[~e04.prior_elevated_surface_alert.eq(True)]
    e04_med = _num(flagged.h_i_m_median.median(), 2)
    ordinary_med = _num(ordinary.h_i_m_median.median(), 2)
    verts = tables["diagnosticos_contornos"]
    ex = verts.loc[verts.strategy.eq(EXTENDED)]
    e01 = ex.loc[ex.building_id.eq("E01") & ex.edges_crossing_seams.gt(0)]
    seams = tables["resumo_costuras"].set_index("scope")
    seam_all = seams.loc["all_edges"]
    corr = tables["correlacoes_descritivas"]
    geom_corr = corr.loc[corr.scope.eq("global") & corr.group.eq("all") & corr.variable.isin(
        ("ray_theta_deg", "h_i_m", "h_t_m", "i_support_distance_m", "t_support_max_edge_m", "o_support_triangle_area_m2")
    )]
    photo_corr = corr.loc[corr.scope.eq("original_observations")]
    observation_summary = tables["resumo_observacoes_originais"]
    observation_summary = observation_summary.loc[observation_summary.strategy.eq(MAIN) & observation_summary["sample"].eq(COMMON)]
    roots = tables["intersecoes_previstas"]
    positions = roots.loc[roots.forward].groupby("relative_to_reference").size().reset_index(name="count")
    lines = [
        "# 12B — Modelagem e análise do deslocamento de relevo", "",
        f"Execução científica `{run.id}` · relatório `{report_id}`.",
        f"O processamento científico levou {_num(scientific['processing_seconds'], 2)} s e os diagnósticos {_num(elapsed, 2)} s.",
        "", "## Autoridades, raio e compatibilidade", "",
        *[f"- {label} `{run.manifest['request']['versions'][key]}`" for label, key in
          (("Comparação 12A", "comparison_12a"), ("Reconstrução 07D", "reconstruction"), ("Análise 07E", "precision"),
           ("Propostas 11A", "proposals_11a"), ("Consolidação 11C", "digitization"))],
        "", "O raio liga o centro perspectivo fixo à coordenada XYZ de referência. A fotografia é identificada no pixel "
        "da digitalização e a previsão fica condicionada a essa origem radiométrica. A superfície é o MDT aprovado e "
        "amostrado por interpolação bilinear nos centros dos pixels, com as máscaras da ortorretificação.",
        "", "O traçador preserva raízes distintas e intervalos coincidentes. A análise principal exige uma única raiz "
        "compatível com a fotografia contribuinte e a ausência de intervalo coincidente à frente da câmera. A posição "
        "digitalizada identifica a fotografia e entra no cálculo das discrepâncias após a seleção geométrica.",
        "", f"O inventário tem {ready['expected_planned_cases']} casos planejados e {ready['processed_comparisons']} "
        f"comparações 12A processadas. O traçador calculou {ready['unique_rays_traced']} raios distintos. As associações "
        f"produziram {ready['forward_roots']} raízes à frente da câmera e {ready['backward_roots']} atrás dela. "
        f"Houve {ready['multiple_intersections']} comparações com raízes múltiplas, {ready['ambiguous_predictions']} "
        f"previsões ambíguas, {ready['mosaic_compatible_predictions']} previsões elegíveis e "
        f"{ready['unavailable_predictions']} indisponíveis para a decomposição. A tabela de raízes mantém todas as "
        "posições geometricamente recuperadas.",
        "", _markdown_table(positions, dict(relative_to_reference="Posição da raiz em relação à feição", count="Raízes")),
        "", _markdown_table(status, dict(strategy="Estratégia", model_state="Impedimento", cases="Casos")),
        "", _markdown_table(available, dict(experiment="Configuração", label="Estratégia", size="Pares 12A", sum="Modelados")),
        "", "## Concordância vetorial e amostras", "",
        "As discrepâncias seguem O → I no observado, T → I no previsto e O → T no residual. O EMQ observado é "
        "recalculado sobre os mesmos pares usados no previsto e no residual. A identidade quadrática inclui o dobro "
        "da média do produto escalar entre o previsto e o residual.",
        "", f"Na estratégia A, {int(primary.n_used)} de {int(primary.n_planimetric_eligible)} pares da amostra comum da "
        f"12A foram modelados. A amostra adicional comum da modelagem retém {int(common.n_vertices)} vértices nas oito "
        f"configurações e {int(common.n_used)} pares. A mediana angular na amostra principal é "
        f"{_num(primary.direction_difference_deg_median, 2)}°. "
        f"{_num(primary.direction_agrees_pct, 2)}% dos vetores direcionais ficam até 30° de distância e "
        f"{_num(primary.direction_opposite_pct, 2)}% ficam nos 30° em torno do sentido oposto.",
        "", _markdown_table(cfg, dict(experiment="Configuração") | METRIC_HEADER),
        "", _markdown_table(buildings, dict(building_id="Edificação") | METRIC_HEADER),
        "", _markdown_table(strategies, dict(label="Estratégia", sample="Amostra", n_planimetric_eligible="Antes da modelagem") | METRIC_HEADER),
        "", "## Superfície horizontal e MDT bilinear", "",
        f"Em {int(pair.n_paired)} pares da análise principal, o EMQ residual foi "
        f"{_num(pair.horizontal_res_rmse_xy_m)} m no plano e {_num(pair.bilinear_res_rmse_xy_m)} m no MDT bilinear. "
        f"O MDT teve residual menor em {int(pair.n_bilinear_smaller)} pares ({_num(pair.bilinear_smaller_pct, 2)}%). "
        f"A mediana da distância entre as duas posições previstas foi {_num(pair.med_model_separation_m)} m.",
        "", "A cota do MDT em I define a separação vertical hᵢ e o modelo plano. A separação hₜ usa a interseção "
        "prevista, enquanto hₒ usa a cota em O. A identidade com a tangente do ângulo ao longo do raio decorre da "
        "geometria. As tabelas mantêm indicadores de suporte amostrados nas três posições.",
        "", _markdown_table(geom_corr, dict(variable="Variável", outcome="Magnitude", n_paired="Pares", pearson="Pearson", spearman="Spearman")),
        "", "## E04 e superfície de ortorretificação", "",
        f"A mediana das separações locais por configuração foi {e04_med} m no grupo com alerta herdado "
        f"e {ordinary_med} m nas demais configurações. As separações e os ângulos variam conjuntamente. A tabela "
        "permite examinar o caso da E04 sem atribuir a diferença exclusivamente à superfície elevada.",
        "", _markdown_table(e04, dict(
            experiment="Configuração", prior_elevated_surface_alert="Alerta", z_i_m_median="Z I (m)",
            i_mdt_z_m_median="MDT em I (m)", h_i_m_median="hᵢ (m)", h_t_m_median="hₜ (m)",
            ray_theta_deg_median="Ângulo (°)", stage_10_mdt_median_minus_ring_m="MDT interior − entorno (m)",
            obs_magnitude_m_median="Observado (m)", pred_magnitude_m_median="Previsto (m)", res_magnitude_m_median="Residual (m)",
        )),
        "", "## Costuras, arestas e contornos previstos", "",
        f"Na estratégia B, são {int(seam_all.n_crossed_edges)} arestas com cruzamento, "
        f"{int(seam_all.n_radiometric_transitions)} transições radiométricas e "
        f"{int(seam_all.n_contours_with_interior_seam)} contornos com costura interna. "
        f"As previsões cobriram ambos os extremos de {int(seam_all.n_modeled_edges)} arestas. "
        f"Há {int(ex.all_polygons_valid.sum())} trios válidos de contorno na estratégia B. "
        "Os segmentos unem vértices homólogos. O histórico radiométrico ao longo da aresta permanece nas tabelas da 11C "
        "e foi associado ao diagnóstico.",
        "", "Na E01, as configurações com costuras apresentam decomposições sobre os vértices disponíveis descritos abaixo.",
        "", _markdown_table(e01, dict(
            experiment="Configuração", edges_crossing_seams="Arestas com cruzamento", n_used="Vértices modelados",
            partial_modeled_vertices="Amostra parcial", obs_dispersion_m="S observado (m)", pred_dispersion_m="S previsto (m)",
            res_dispersion_m="S residual (m)",
        )),
        "", "## Observações originais e dependência", "",
        "A reprojeção com o modelo de Brown usa a mesma geometria fotogramétrica da reconstrução. Quando a observação "
        "e a proposta correspondem à fotografia contribuinte, a diferença residual também é decomposta entre previsão, "
        "proposta 11A e posição definitiva.",
        "", _markdown_table(observation_summary, dict(
            origin="Origem", n_pairs="Pares 12A", n_reprojected_and_modeled="Reprojetados e modelados",
            n_decomposed_proposal="Propostas decompostas", median_reprojection_px="Mediana fotográfica (px)",
            median_orthophoto_residual_m="Mediana do residual (m)",
        )),
        "", _markdown_table(photo_corr, dict(group="Origem", n_paired="Pares", pearson="Pearson", spearman="Spearman")),
        "", "A interseção e as propostas confirmadas compartilham medições, orientações e calibração. As digitalizações "
        "manuais correspondem a casos mais difíceis e a comparação por origem é descritiva. A redução do MSE quantifica "
        "a concordância nesta amostra condicionada. Os coeficientes de associação usam observações repetidas de "
        "vértices, edificações e fotografias.",
        "", "## Produtos e integridade", "",
        f"[Manifesto científico]({relpath(run.path, report_dir)}) · [Manifesto do relatório](manifest.json) "
        "· [Lista do ZIP](arquivos-revisao.txt).", "",
        *[f"- [{name}]({relpath(run.directory / name, report_dir)})" for name in sorted(run.manifest["products"])],
        "", *[f"- [{stem} PDF](figures/{stem}.pdf) · [PNG](figures/{stem}.png)" for stem in FIGURES],
        "", f"[Macros LaTeX](variables/{MACROS}) · [Tabela por configuração](tables/configuracoes.csv) "
        "· [Tabela por edificação](tables/edificacoes.csv).",
        "", f"A prontidão científica para a 12C está registrada como `{str(ready['inputs_ready_for_12c']).lower()}`.",
    ]
    return "\n".join(lines) + "\n"


def _archive_list(paths, run, work, report_dir):
    sources = run.manifest["request"]["sources"]
    code = tuple(module_path(name) for name in (
        "deslocamento_relevo", "metricas_relevo", "diagnosticos_relevo", "catalogo_produtos", "publicacao",
    ))
    entries = [NOTEBOOK, "tests/test_deslocamento_relevo.py", "README.md", "REPRODUCING.md", "code/README.md",
               "data/results/README.md", "diagnostics/README.md", "tests/README.md", *code, paths.relative(run.path)]
    entries.extend(paths.relative(run.directory / name) for name in run.manifest["products"])
    entries.extend(paths.relative(report_dir / p.relative_to(work)) for p in work.rglob("*") if p.is_file())
    entries.extend(paths.relative(report_dir / name) for name in ("manifest.json", "arquivos-revisao.txt"))
    entries.extend((sources["comparison"]["path"], sources["digitization"]["path"], sources["files"]["proposals"]["path"]))
    entries.extend(ref["path"] for spec in sources["configurations"].values() for ref in spec.values())
    return sorted(set(entries))


def relief_report(inputs, run):
    """Generate the eight figures and the verified relief report without changing science."""
    paths = inputs.paths
    verify_relief(paths, run)
    if run.manifest["request"]["sources"] != inputs.sources:
        raise ValueError("As entradas diagnósticas divergem da execução científica.")
    base = paths.diagnostic_stage(STAGE) / "reports"
    request = dict(stage=REPORT_STAGE, relief=_reference(paths, run.path),
                   code={name: _reference(paths, paths.path(module_path(name))) for name in (
                       "diagnosticos_relevo", "diagnosticos_ortofotos", "diagnosticos_digitalizacao", "latex_utils",
                   )}, matplotlib=plt.matplotlib.__version__)
    report_dir = base / identity(request)

    def build(work, _):
        start = perf_counter()
        tables = {name: relief_table(run, name) for name in TABLES}
        figures = work / "figures"
        with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False}):
            _emqs_and_models(tables, figures)
            _magnitudes(tables, figures)
            _vector_examples(tables, figures)
            _viewing_geometry(tables, figures)
            _e04_figure(tables, figures)
            _seam_figure(inputs, tables, figures)
            _observation_figure(tables, figures)
        write_relief_macros(run, tables, work / "variables" / MACROS)
        folder = work / "tables"
        folder.mkdir()
        for scope, name in (("configuration", "configuracoes"), ("building", "edificacoes")):
            key = "experiment" if scope == "configuration" else "building_id"
            _metrics(tables["metricas_deslocamento"], scope)[[key, *METRIC_HEADER]].to_csv(folder / f"{name}.csv", index=False)
        elapsed = perf_counter() - start
        (work / "relatorio.md").write_text(_report_text(run, tables, report_dir, elapsed), encoding="utf-8")
        (work / "arquivos-revisao.txt").write_text("\n".join(_archive_list(paths, run, work, report_dir)) + "\n", encoding="utf-8")
        return dict(figures=len(list(figures.glob("*.pdf"))), processing_seconds=elapsed)

    with locked_update(paths, base / ".update"):
        return _publish_artifact(base, request, build)


def _verified_article(paths, publisher, stage, report, files):
    receipt = publisher.current(stage)
    if (not receipt or receipt["origin"] != _reference(paths, report.path) or receipt["files"] != files
            or not published_matches(paths, report.manifest["products"]) or not paths.paper_variables_all.is_file()):
        return False
    snippets = {p.name: p.read_text(encoding="utf-8") for p in paths.paper_variables.glob("*.tex") if p.is_file()}
    return paths.paper_variables_all.read_text(encoding="utf-8") == consolidated_tex(snippets)


def check_planimetric_publication(paths, comparison, *, publish):
    """Check 12A and reuse an already prepared report when it matches the current science."""
    publisher = ArticlePublisher(paths.root)
    expected = _reference(paths, comparison.path)
    base = paths.publication("12_comparacao/planimetric") / "current"
    candidates = {}
    for path in sorted(base.glob("*.json")):
        record = read_json(path)
        origin = record.get("origin")
        if record.get("stage") != "12a" or not origin:
            continue
        try:
            report = _artifact(_check_reference(paths, origin).parent)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if (report.manifest["request"].get("comparison") == expected
                and record["files"] == article_files(report.manifest["products"])):
            if _verified_article(paths, publisher, "12a", report, record["files"]):
                return dict(planimetric_article_prepared=True, planimetric_article_published=True)
            candidates[report.path] = report.manifest["products"]
    if candidates and publish:
        selected = select_publication(paths.root, "12a", candidates)
        outcome = publish_comparison(paths.root, comparison, _artifact(selected.parent))
        return dict(planimetric_article_prepared=True, planimetric_article_published=outcome["article_products_published"])
    return dict(planimetric_article_prepared=bool(candidates), planimetric_article_published=False)


def publish_relief(root, run, report, *, prepare=True, publish=True):
    """Prepare and verify an atomic article publication including the aggregate macros."""
    paths = ProjectPaths(root)
    publisher = ArticlePublisher(paths.root)
    files = article_files(report.manifest["products"])

    def gate():
        verify_relief(paths, run)
        current = _artifact(report.directory)
        request = current.manifest["request"]
        required = {f"figures/{stem}.{ext}" for stem in FIGURES for ext in ("png", "pdf")} | {f"variables/{MACROS}"}
        if (current.manifest != report.manifest or request["stage"] != REPORT_STAGE
                or request["relief"] != _reference(paths, run.path) or files.keys() != required):
            raise ValueError("O manifesto do relatório de relevo é incompatível com a execução.")
        return "approved_with_limitations"

    gate()
    if _verified_article(paths, publisher, STAGE_ID, report, files):
        return dict(article_products_prepared=True, article_products_published=True, article_files=len(files))
    if not (prepare or publish):
        return dict(article_products_prepared=False, article_products_published=False, article_files=0)
    candidate = publisher.prepare(STAGE_ID, report.directory, files, manifest=report.path)
    if publish:
        prior = publisher.current(STAGE_ID)
        publisher.publish(candidate, approval_check=gate, retire=prior["files"].keys() - files.keys() if prior else ())
        if not _verified_article(paths, publisher, STAGE_ID, report, files):
            raise ValueError("As figuras ou o agregado LaTeX divergem do relatório de relevo verificado.")
    return dict(article_products_prepared=True, article_products_published=publish, article_files=len(files) if publish else 0)
