"""Build the 11C diagnostics and publish verified products for the manuscript."""

from contextlib import ExitStack, redirect_stdout
from io import StringIO
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import bounds as window_bounds

from .armazenamento import file_record, locked_update
from .build_variables_tex import consolidated_tex
from .consolidacao_digitalizacao import (
    CONSOLIDATION, LIMITATIONS, SCIENCE_TABLES, scientific_table, verify_consolidation,
)
from .diagnosticos_digitalizacao import _markdown_table, _rgba
from .diagnosticos_ortofotos import SEAM_COLOUR, _map, _save, _sources_style
from .filtragem_nuvens import _artifact, _publish_artifact
from .latex_utils import save_variable_as_tex
from .ortorretificacao import PRODUCTS
from .paths import ProjectPaths, module_path
from .propostas_digitalizacao import MosaicAudit, TASK_KEY, VERTEX_KEY
from .publicacao import ArticlePublisher, article_files, published_matches
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference
from .vetores_digitalizacao import GPKG

STAGE = "11c"
CONTROL_LABELS = {
    "confirmed_proposal": "Principal confirmada", "confirmed_alternative": "Alternativa confirmada",
    "manually_corrected": "Correção assistida", "manually_digitized": "Digitalização manual",
    "not_identifiable": "Não identificável",
}
COLORS = dict(zip(CONTROL_LABELS, ("#24588e", "#5996bf", "#368074", "#b66430", "#7b7e84"), strict=True))
LINE_COLOURS = {"valid": "#65ecdd", "invalid": "#ffb664", "incomplete": "#ffb664"}


def _roof_subset(table, experiment, building):
    return table.loc[table.experiment.eq(experiment) & table.building_id.eq(building)]


def _roof_window(grid, vertices, fallback):
    valid = vertices.loc[vertices.digitized, ["x_m", "y_m"]]
    if valid.empty:
        return grid.window_for(fallback)
    lo, hi = valid.min().array - 2, valid.max().array + 2
    return grid.window_for((*lo, *hi))


def _draw_outline(ax, vertices, edges, status, *, white=False):
    usable = edges.loc[edges.available]
    color = "#f7f7f7" if white else LINE_COLOURS[status]
    for r in usable.itertuples(index=False):
        ax.plot([r.start_x_m, r.end_x_m], [r.start_y_m, r.end_y_m], color="#14222a", lw=2.5)
        ax.plot([r.start_x_m, r.end_x_m], [r.start_y_m, r.end_y_m], color=color, lw=1.25,
                ls="-" if status == "valid" else "--")
    available = vertices.loc[vertices.digitized]
    ax.scatter(available.x_m, available.y_m, s=9, facecolors=color, edgecolors="#172c30", linewidths=.4, zorder=3)


def _building_panels(plan, tables, directory):
    vertices, contours, edges = (tables[name] for name in ("vertices", "contornos", "arestas"))
    names = list(plan.runs)
    cols = min(4, len(names))
    nrows = (len(names) + cols - 1) // cols
    for building, rows in vertices.groupby("building_id", sort=True):
        window = _roof_window(plan.ortho.grid, rows, (plan.centers[building][0] - 5, plan.centers[building][1] - 5,
                                                      plan.centers[building][0] + 5, plan.centers[building][1] + 5))
        left, bottom, right, top = window_bounds(window, plan.ortho.grid.transform)
        fig, axes = plt.subplots(nrows, cols, figsize=(2.5 * cols, 2.5 * nrows + .45), squeeze=False,
                                 sharex=True, sharey=True, layout="constrained")
        fig.suptitle(f"{building} · contorno digitalizado")
        for idx, (name, ax) in enumerate(zip(names, axes.flat)):
            geometry = _roof_subset(contours, name, building).iloc[0]["geometry_status"]
            state = {"valid": "", "invalid": " · inválido", "incomplete": " · incompleto"}[geometry]
            with rasterio.open(plan.runs[name].directory / PRODUCTS["orthophoto"]) as raster:
                _map(ax, _rgba(raster, window), (left, right, bottom, top), name + state, scale=idx == 0)
            _draw_outline(ax, _roof_subset(rows, name, building), _roof_subset(edges, name, building), geometry)
            ax.label_outer()
        for ax in list(axes.flat)[len(names):]:
            ax.set_axis_off()
        _save(fig, directory, f"11c-{building.lower()}-contornos")


def _assistance_figure(assistance, directory):
    frame = assistance.loc[assistance.scope.eq("experiment")]
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    accumulated = np.zeros(len(frame))
    for state, label in CONTROL_LABELS.items():
        counts = frame[state].to_numpy()
        container = ax.bar(frame.experiment, counts, bottom=accumulated, label=label, color=COLORS[state], width=.67)
        ax.bar_label(container, labels=[str(n) if n else "" for n in counts], label_type="center",
                     color="white", fontsize=8)
        accumulated += counts
    ax.set(ylabel="Vértices", ylim=(0, accumulated.max() * 1.08))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3, frameon=False, fontsize=8)
    _save(fig, directory, "11c-assistencia")


def _control_figures(control, statistics, directory):
    frame = control.loc[control.pair_valid].copy()
    fig, ax = plt.subplots(figsize=(8, max(3, .36 * len(frame) + 1.3)), layout="constrained")
    vector_fig, vector_ax = plt.subplots(figsize=(6, 5), layout="constrained")
    if frame.empty:
        for axis in (ax, vector_ax):
            axis.text(.5, .5, "Sem pares válidos", ha="center", va="center", transform=axis.transAxes)
    else:
        frame["case"] = frame[list(VERTEX_KEY)].agg("/".join, axis=1)
        colours = frame.final_status.map(COLORS)
        positions = np.arange(len(frame))
        distances = 100 * frame.distance_m
        pixels = 100 * frame.resolution_m
        ax.hlines(positions, 0, distances, color=colours, lw=1.6)
        ax.scatter(distances, positions, color=colours, s=24, zorder=3)
        if pixels.nunique() == 1:
            ax.axvline(pixels.iloc[0], color="#444", ls="--", lw=1, label=f"1 pixel ({pixels.iloc[0]:g} cm)")
        else:
            ax.scatter(pixels, positions, color="#444", marker="|", label="1 pixel da ortofoto")
        if distances.max() > 10 * pixels.median():
            ax.set_xscale("symlog", linthresh=2 * pixels.median())
            ax.set_xlabel("Discrepância planimétrica (cm, escala simétrica logarítmica)")
        else:
            ax.set_xlabel("Discrepância planimétrica (cm)")
        ax.set_yticks(positions, frame.case)
        ax.set_xlim(left=0)
        ax.invert_yaxis()
        handles, _ = ax.get_legend_handles_labels()
        handles += [Line2D([], [], marker="o", ls="", color=COLORS[s], label=CONTROL_LABELS[s])
                    for s in CONTROL_LABELS if s in set(frame.final_status)]
        ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8)
        ax.grid(axis="x", alpha=.22)
        components = 100 * frame[["delta_x_m", "delta_y_m"]].to_numpy()
        reference = statistics.loc[statistics.group.eq("all_final")].iloc[0]
        mean = 100 * reference[["mean_delta_x_m", "mean_delta_y_m"]].to_numpy(dtype=float)
        for size in sorted(set(pixels)):
            vector_ax.add_patch(Circle((0, 0), size, fc="none", ec="#777", ls="--", lw=.8))
        vector_ax.quiver(np.zeros(len(frame)), np.zeros(len(frame)), *components.T,
                         angles="xy", scale_units="xy", scale=1, color=colours)
        vector_ax.quiver(0, 0, *mean, angles="xy", scale_units="xy", scale=1, color="#231e24", zorder=4, width=.007,
                         label="Vetor médio")
        vector_ax.scatter(*components.T, s=13, c=colours)
        largest = int(np.argmax(distances.to_numpy()))
        vector_ax.annotate(frame.case.iloc[largest], components[largest], xytext=(5, 5),
                           textcoords="offset points", fontsize=8)
        vector_ax.axhline(0, color=".62", lw=.6)
        vector_ax.axvline(0, color=".62", lw=.6)
        limit = max(np.abs(components).max(), pixels.max()) * 1.17
        vector_ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="ΔX (cm)", ylabel="ΔY (cm)", aspect="equal")
        vector_ax.legend(frameon=False, loc="upper left")
        vector_ax.set_title("Controle manual − digitalização definitiva")
        zoom = max(pixels.max() * 2, np.median(np.abs(components).max(axis=1)) * 2.5)
        if limit > 4 * zoom:
            inset = vector_ax.inset_axes([.56, .55, .42, .42])
            inner = np.abs(components).max(axis=1) <= zoom
            inset.quiver(np.zeros(inner.sum()), np.zeros(inner.sum()), *components[inner].T,
                         angles="xy", scale_units="xy", scale=1, color=colours.loc[inner])
            for size in sorted(set(pixels)):
                inset.add_patch(Circle((0, 0), size, fc="none", ec="#777", ls="--", lw=.8))
            inset.axhline(0, color=".72", lw=.5)
            inset.axvline(0, color=".72", lw=.5)
            inset.set(xlim=(-zoom, zoom), ylim=(-zoom, zoom), aspect="equal", title="Detalhe central (cm)")
            inset.tick_params(labelsize=6)
    _save(fig, directory, "11c-controle-discrepancias")
    _save(vector_fig, directory, "11c-controle-vetores")


def _seam_examples(contours):
    affected = contours.loc[contours.affected_by_seams]
    return affected.sort_values(
        ["radiometric_transitions", "edges_crossing_seams", "interior_seam_length_m", *TASK_KEY],
        ascending=[False, False, False, True, True], kind="stable",
    ).drop_duplicates("building_id").head(3)


def _seam_figure(plan, tables, directory):
    examples = _seam_examples(tables["contornos"])
    if examples.empty:
        fig, ax = plt.subplots(figsize=(7, 2.5), layout="constrained")
        ax.text(.5, .5, "Sem cruzamento de arestas ou costuras no interior", ha="center", va="center")
        ax.set_axis_off()
    else:
        fig, axes = plt.subplots(len(examples), 2, figsize=(9, 3.1 * len(examples)), squeeze=False, layout="constrained")
        cmap, norm = _sources_style()
        for row, (rgb_ax, source_ax) in zip(examples.itertuples(index=False), axes, strict=True):
            name, building = row.experiment, row.building_id
            vertex = _roof_subset(tables["vertices"], name, building)
            edges = _roof_subset(tables["arestas"], name, building)
            contacts = _roof_subset(tables["costuras"], name, building)
            points = contacts.loc[contacts.kind.eq("crossing")]
            with ExitStack() as stack:
                audit = MosaicAudit(stack, plan.runs[name], plan.ortho.grid, plan.settings)
                window = _roof_window(audit.grid, vertex, (0, 0, 0, 0))
                left, bottom, right, top = window_bounds(window, audit.mosaic.transform)
                extent = (left, right, bottom, top)
                source, seams = audit.source_window(window)
                _map(rgb_ax, _rgba(audit.mosaic, window), extent, f"{name}/{building} · ortofoto", seams=seams, scale=True)
                _map(source_ax, source, extent, f"{row.radiometric_transitions} transições · fotografias de origem",
                     seams=seams, cmap=cmap, norm=norm)
                legend = [Line2D([], [], marker="s", ls="", color=cmap(norm(code)), label=audit.codes[code])
                          for code in np.unique(source) if code]
            for ax in (rgb_ax, source_ax):
                _draw_outline(ax, vertex, edges, row.geometry_status, white=ax is source_ax)
                ax.scatter(points.x_m, points.y_m, marker="x", c="#832650", linewidths=1.45, s=38, zorder=5)
            source_ax.legend(handles=legend, loc="upper right", ncols=2, fontsize=7, framealpha=.92)
        fig.legend(handles=[
            Line2D([], [], color=SEAM_COLOUR, lw=1.5, label="Costura"),
            Line2D([], [], marker="x", ls="", color="#832650", label="Cruzamento de aresta"),
        ], loc="outside lower center", ncols=2, frameon=False)
    _save(fig, directory, "11c-costuras")


def _geometry_figure(contours, directory):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    valid = contours.loc[contours.valid]
    for ax, field, label in zip(axes, ("area_m2", "perimeter_m"), ("Área aparente (m²)", "Perímetro aparente (m)"), strict=True):
        for building, frame in valid.groupby("building_id", sort=True):
            ax.scatter(frame.experiment, frame[field], label=building, s=23)
        ax.set(ylabel=label)
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=.2)
    if not valid.empty:
        axes[-1].legend(frameon=False, ncols=1, fontsize=8)
    _save(fig, directory, "11c-geometria-aparente")


def write_macros(run, tables, target):
    """Use one stable definition per metric and the manuscript's numeric format."""
    readiness = run.manifest["result"]["readiness"]
    assistance = tables["assistencia"].loc[tables["assistencia"].scope.eq("global")].iloc[0]
    control = tables["controle-estatisticas"].set_index("group").loc["all_final"]
    contours = tables["contornos"]
    values = dict(
        planned_vertices=readiness["expected_vertices"], digitized_vertices=readiness["digitized_vertices"],
        complete_contours=readiness["complete_contours"], valid_contours=readiness["valid_contours"],
        invalid_contours=readiness["invalid_contours"], confirmed_proposals=readiness["confirmed_proposals"],
        confirmed_alternatives=readiness["confirmed_alternatives"], manually_digitized=readiness["manually_digitized"],
        manually_corrected=readiness["manually_corrected"], not_identifiable=readiness["not_identifiable_vertices"],
        assistance_available_percent=assistance.assistance_pct, direct_confirmations_percent=assistance.direct_confirmation_pct,
        main_proposal_uptake_percent=assistance.principal_uptake_pct,
        control_measurements=readiness["control_measured"], control_valid_pairs=readiness["control_valid_pairs"],
        control_rmse_x_metres=control.rmse_x_m, control_rmse_y_metres=control.rmse_y_m,
        control_rmse_xy_metres=control.rmse_xy_m, control_mean_metres=control.mean_m,
        control_median_metres=control.median_m, control_max_metres=control.maximum_m,
        edges_crossing_seams=int(contours.edges_crossing_seams.sum()), affected_contours=int(contours.affected_by_seams.sum()),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary, redirect_stdout(StringIO()):
        piece = Path(temporary) / "macro.tex"
        definitions = []
        for field, value in values.items():
            save_variable_as_tex(f"digitization_{field}", value if pd.notna(value) else r"\textemdash{}",
                                 piece, precision=4, rebuild=False)
            definitions.append(piece.read_text(encoding="utf-8"))
    target.write_text("% Stage 11C. Bi-dimensional measurements use metres.\n" + "".join(definitions), encoding="utf-8")


def _report_text(inputs, run, tables, report_id, target, figures, seconds):
    ready = run.manifest["result"]["readiness"]
    manual = run.manifest["result"]["manual"]
    assistance, contours, control, stats = (tables[k] for k in ("assistencia", "contornos", "controle", "controle-estatisticas"))
    global_a = assistance.loc[assistance.scope.eq("global")].iloc[0]
    statistic = stats.set_index("group").loc["all_final"]
    largest = control.loc[control.pair_valid.eq(True)].sort_values("distance_m", ascending=False).head(3)
    manual_table = tables["manuais"]
    proof = run.manifest["result"]["vector_verification"]
    case_fields = dict(experiment="Configuração", building_id="Edificação", vertex_id="Vértice")
    methods = {
        "all_final": "Todos os pares finais", "assisted_final": "Posição final assistida",
        "manual_final": "Dois cliques manuais", "raw_main": "Sugestão principal bruta",
    }
    pairs = stats.loc[stats.group.isin(methods)].assign(group=lambda t: t.group.map(methods))
    cases = control.assign(delta_x_cm=control.delta_x_m * 100, delta_y_cm=control.delta_y_m * 100,
                           distance_cm=control.distance_m * 100, final_status=control.final_status.map(CONTROL_LABELS))
    general = f"""{ready['digitized_vertices']} posições planimétricas medidas em {ready['expected_vertices']} casos
planejados, com {ready['not_identifiable_vertices']} feições não identificáveis e {ready['pending_vertices']} pendências.
Foram verificadas as chaves ativas, a ordem original, as versões dos produtos, as quatro projeções do
histórico e {run.manifest['result']['review_events']} eventos da revisão. A tolerância absoluta de
persistência em XY foi de {run.manifest['request']['parameters']['tolerances']['persisted_xy_atol_m']:.0e} m.
A tolerância em coordenadas fracionárias foi de {run.manifest['request']['parameters']['tolerances']['persisted_pixel_atol']:.0e} pixel."""
    summary = f"""A assistência estava disponível em {global_a.compatible_cases}/{global_a.planned} casos
({global_a.assistance_pct:.2f}%). Houve confirmação direta em {global_a.direct_confirmations}/{global_a.planned}
({global_a.direct_confirmation_pct:.2f}%). Das {global_a.principal_available} sugestões principais,
{global_a.confirmed_proposal} foram confirmadas sem alteração.
Os casos planejados sem candidato compatível ou com ambiguidade sem sugestão principal foram
{manual['expected_without_compatible']} e {manual['expected_ambiguous_with_compatible']}, respectivamente.
A correspondência exata dessas chaves com os cliques definitivos foi {('confirmada' if manual['keys_match'] else 'divergente')}.
A tabela indica também as chaves sem correspondência, quando presentes."""
    scientific = [f"- [{name}.csv]({relpath(run.directory / (name + '.csv'), target)})" for name in SCIENCE_TABLES]
    content = [
        "# 11C — Consolidação das digitalizações nas ortofotos",
        f"Consolidação **{run.id}**  \nRelatório **{report_id}**  \n"
        f"Propostas **{inputs.review.batch.id}**  \nRevisão **{inputs.sources['review']['snapshot_id']}**",
        "## Auditoria das observações", general,
        "## Assistência geométrica", summary,
        _markdown_table(assistance.loc[assistance.scope.isin(["experiment", "building"])], dict(
            experiment="Configuração", building_id="Edificação", planned="Planejados", compatible_cases="Compatíveis",
            confirmed_proposal="Principais confirmadas", confirmed_alternative="Alternativas",
            manually_corrected="Correções", manually_digitized="Manuais", not_identifiable="Não identificáveis",
            principal_available="Principais oferecidas")),
        _markdown_table(manual_table, case_fields | dict(geometric_state="Estado 11A", candidates_11a="Candidatos",
            compatible_candidates_11a="Compatíveis", status="Decisão", radiometric_image="Fotografia", view_angle_deg="Ângulo (°)",
            seam_distance_m="Distância à costura (m)")),
        "## Amostra de controle",
        f"As diferenças seguem ΔX = X manual − X final e ΔY = Y manual − Y final. Das {ready['control_expected']} chaves "
        f"selecionadas na 11A, {ready['control_measured']} tiveram posição de controle e {ready['control_valid_pairs']} formaram pares válidos. "
        f"A planilha preserva as declarações de exposição ({int(control.prior_exposure_declared.eq(True).sum())} positivas) "
        f"e a primeira apresentação registrada ({int(control.first_assistance_at.notna().sum())} casos). "
        f"A medição de controle precedeu ou coincidiu com o registro da posição definitiva em "
        f"{int(control.control_at_or_before_final.eq(True).sum())} casos.",
        _markdown_table(cases, case_fields | dict(final_status="Origem final", delta_x_cm="ΔX (cm)", delta_y_cm="ΔY (cm)",
            distance_cm="dXY (cm)", distance_px="dXY (px)", manual_radiometric_image="Foto controle", final_radiometric_image="Foto final")),
        _markdown_table(pairs, dict(group="Comparação", valid_pairs="Pares", mean_delta_x_m="ΔX médio (m)",
            mean_delta_y_m="ΔY médio (m)", rmse_x_m="EMQ X (m)", rmse_y_m="EMQ Y (m)", rmse_xy_m="EMQ XY (m)",
            median_m="Mediana (m)", mean_m="Média (m)", maximum_m="Máximo (m)")),
        (f"O vetor médio tem magnitude {statistic.mean_vector_m:.4f} m. "
         f"{statistic.within_one_pixel_count} pares ficaram a até um pixel e {statistic.within_two_pixel_count} a até dois pixels."
         if ready["control_valid_pairs"] else "As estatísticas dependem de posições disponíveis em ambas as fases."),
        "### Maiores discrepâncias observadas",
        _markdown_table(largest, case_fields | dict(distance_m="dXY (m)", distance_px="dXY (px)", above_two_pixels="Acima de 2 px")),
        "## Contornos aparentes e costuras",
        f"Há {ready['complete_contours']} contornos completos, {ready['valid_contours']} válidos, "
        f"{ready['invalid_contours']} inválidos e {ready['incomplete_contours']} incompletos. Foram usadas as adjacências "
        f"dos vértices ativos na ordem da 06. As trajetórias originais documentam os contornos problemáticos.\n\n"
        f"A 11A registrou {contours.proposed_edges_crossing_seams_11a.sum()} arestas propostas com interseções. "
        f"Nas posições definitivas, {contours.edges_crossing_seams.sum()} arestas cruzam costuras em "
        f"{int(contours.edges_crossing_seams.gt(0).sum())} contornos, com {contours.radiometric_transitions.sum()} transições. "
        f"Em {int(contours.interior_has_seam.eq(True).sum())} contornos há costuras no interior. "
        "Um cruzamento exige uma mudança entre duas fontes válidas em um contato interior da aresta. "
        "Os contatos nos extremos, as tangências, as sobreposições e os trechos sem cobertura têm registros próprios. "
        "A distância à costura é contínua em metros e fica vazia quando o raster inteiro carece de costuras. "
        "A proximidade considera dois pixels na configuração vigente.",
        _markdown_table(contours, dict(experiment="Configuração", building_id="Edificação", geometry_status="Estado",
            geometry_reason="Motivo", area_m2="Área (m²)", perimeter_m="Perímetro (m)", trajectory_m="Trajetória (m)",
            edges_crossing_seams="Arestas cruzando", interior_seam_length_m="Costura interior (m)")),
        "A E04 integra a consolidação. Os diagnósticos vinculam as limitações aprovadas às posições e aos contornos.",
        _markdown_table(contours.loc[contours.mdt_elevated_surface_alert], dict(experiment="Configuração",
            building_id="Edificação", mdt_median_minus_ring_m="MDT, interior − entorno (m)", mdt_direct_fraction="Fração observada",
            mdt_distance_p95_m="P95 da distância ao suporte (m)")),
        "## Limitações metodológicas", "\n".join(f"- {note}" for note in LIMITATIONS),
        "## Produtos e recuperação",
        f"Referencial vetorial **{proof['spatial_reference']}**, em metros. A releitura verificou tipos, geometrias, "
        "atributos e contagens das seis camadas.",
        "\n".join([*scientific,
            f"- [GeoPackage]({relpath(run.directory / GPKG, target)})",
            f"- [Manifesto científico]({relpath(run.path, target)})",
            "- [Manifesto do relatório](manifest.json)",
            "- [Lista para revisão externa](arquivos-revisao.txt)",
            "- [Macros LaTeX](variables/11c_digitization.tex)"]),
        "### Figuras", "\n".join(f"- [{p.stem} PDF](figures/{p.name}) · [PNG](figures/{p.stem}.png)" for p in figures),
        f"Prontidão científica para a etapa 12 **{ready['inputs_ready_for_12']}**. "
        "O catálogo verifica o estado da revisão e os arquivos consolidados ao resolver os produtos vigentes. "
        "A publicação no artigo usa o relatório verificado e o consolidador central de macros.",
        f"A auditoria de entradas da execução registrada levou {run.manifest['result']['audit_seconds']:.2f} s. "
        f"A consolidação científica e a verificação vetorial levaram {run.manifest['result']['processing_seconds']:.2f} s. "
        f"As figuras e macros foram geradas em {seconds:.2f} s.",
    ]
    return "\n\n".join(content) + "\n"


def _archive_files(inputs, run, report_dir, work):
    paths, sources = inputs.paths, inputs.sources
    code = [module_path(name) for name in (
        "auditoria_digitalizacao", "consolidacao_digitalizacao", "geometria_digitalizacao",
        "relatorio_digitalizacao", "revisao_digitalizacao", "vetores_digitalizacao", "catalogo_produtos", "publicacao",
    )]
    entries = ["code/11c-consolidacao_digitalizacao.ipynb", "tests/test_consolidacao_digitalizacao.py",
               "data/results/README.md", *code, paths.relative(run.path)]
    entries.extend(paths.relative(run.directory / name) for name in run.manifest["products"])
    entries.extend(paths.relative(report_dir / p.relative_to(work)) for p in work.rglob("*") if p.is_file())
    entries.extend(paths.relative(report_dir / name) for name in ("manifest.json", "arquivos-revisao.txt"))
    for references in (sources["selection"].values(), sources["proposals"]["tables"].values(),
                       sources["proposals"]["cases"].values(), sources["review"]["events"]):
        entries.extend(ref["path"] for ref in references)
    entries.extend(sources["authority"][name]["path"] for name in ("configuration_07c", "selection_07c"))
    entries.append(sources["proposals"]["manifest"]["path"])
    for key in ("mdt", "ortho"):
        entries.extend(ref["path"] for name, ref in sources["approvals"][key].items() if name != "current")
    for config in sources["configurations"].values():
        entries.extend((config["orthophoto"]["path"], config["mdt"]["mdt_manifest"]["path"]))
    return sorted(set(entries))


def consolidation_report(inputs, run):
    """Generate a report independently of the completed scientific products."""
    paths = inputs.paths
    verify_consolidation(paths.root, run)
    base = paths.diagnostic_stage(CONSOLIDATION) / "reports"
    request = dict(stage="11c_digitization_report", consolidation=_reference(paths, run.path),
                   report_code=file_record(Path(__file__))["sha256"], matplotlib=plt.matplotlib.__version__)
    report_dir = base / identity(request)

    def build(work, eid):
        start = perf_counter()
        tables = {name: scientific_table(run, name) for name in SCIENCE_TABLES}
        figures = work / "figures"
        with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False}):
            _building_panels(inputs.review.plan, tables, figures)
            _assistance_figure(tables["assistencia"], figures)
            _control_figures(tables["controle"], tables["controle-estatisticas"], figures)
            _seam_figure(inputs.review.plan, tables, figures)
            _geometry_figure(tables["contornos"], figures)
        write_macros(run, tables, work / "variables" / "11c_digitization.tex")
        seconds = perf_counter() - start
        (work / "relatorio.md").write_text(_report_text(
            inputs, run, tables, eid, report_dir, sorted(figures.glob("*.pdf")), seconds,
        ), encoding="utf-8")
        (work / "arquivos-revisao.txt").write_text("\n".join(_archive_files(inputs, run, report_dir, work)) + "\n", encoding="utf-8")
        return dict(figures=len(list(figures.glob("*.pdf"))), processing_seconds=seconds)

    with locked_update(paths, base / ".update"):
        return _publish_artifact(base, request, build)


def publish_consolidation(root, run, report, *, prepare=True, publish=True):
    """Reuse the transactional manuscript publisher and verify the aggregate macros."""
    paths = ProjectPaths(root)
    publisher = ArticlePublisher(paths.root)
    files = article_files(report.manifest["products"])

    def gate():
        verify_consolidation(paths.root, run)
        verified = _artifact(report.directory)
        if verified.manifest != report.manifest or verified.manifest["request"]["consolidation"] != _reference(paths, run.path):
            raise ValueError("Relatório incompatível com a consolidação vigente.")
        return "approved_with_limitations"

    def matches():
        receipt = publisher.current(STAGE)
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
    candidate = publisher.prepare(STAGE, report.directory, files, manifest=report.path)
    if publish:
        previous = publisher.current(STAGE)
        retire = previous["files"].keys() - files.keys() if previous else ()
        publisher.publish(candidate, approval_check=gate, retire=retire)
        if not matches():
            raise ValueError("A cópia publicada ou o consolidado LaTeX divergem do relatório verificado.")
    return dict(article_products_prepared=True, article_products_published=publish, article_files=len(files) if publish else 0)
