"""Compile 11A tables and windowed figures separately from the science cache."""

from contextlib import ExitStack
import json
from os.path import relpath
from pathlib import Path
from textwrap import fill
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import bounds as window_bounds

from .armazenamento import file_record, locked_update
from .catalogo_produtos import _check_reference
from .filtragem_nuvens import _artifact, _publish_artifact
from .ortorretificacao import PRODUCTS
from .plotting import save_figure_pair
from .preparacao_imagens import _open_image
from .propostas_digitalizacao import MosaicAudit, STAGE, proposal_edges, proposal_status
from .revisao_classificacao import _reference
from .revisao_ortofotos import run_references

COLORS = {"observation": "#1679d8", "compatible": "#48ec7d", "priority": "#ffcf45", "incompatible": "#ff6362"}
SOURCE_COLORS = ("#f5f5f5", "#49619e", "#d99b51", "#64a468", "#4da3b0", "#a074c1", "#b95f68", "#929850", "#65707b")
LEGEND = (
    ("observation", "Observação original", "+"), ("compatible", "Compatível", "o"),
    ("priority", "Ambiguidade ou costura", "D"), ("incompatible", "Incompatível com o mosaico", "x"),
)


def _table_set(batch):
    return {name: batch.table(name) for name in ("candidatos", "raios", "propostas", "fila_revisao", "contornos")}


def _slice(table, **where):
    for key, value in where.items():
        table = table.loc[table[key] == value]
    return table


def summarize_proposals(tables, columns):
    rows = []
    groups = tables["propostas"][columns].drop_duplicates()
    for key in groups.to_dict("records"):
        proposals = _slice(tables["propostas"], **key)
        candidates = _slice(tables["candidatos"], **key)
        rays = _slice(tables["raios"], **key)
        contours = _slice(tables["contornos"], **key)
        compatible = int(candidates.compatible.eq(True).sum())
        available = int(proposals.compatible_count.gt(0).sum())
        unique = int(proposals.compatible_count.eq(1).sum())
        rows.append(key | dict(
            expected_vertices=len(proposals), original_observations=int(proposals.observation_count.sum()),
            rays=len(rays), valid_intersections=len(candidates), rays_without_roots=int(rays.root_count.eq(0).sum()),
            rays_with_multiple_roots=int(rays.root_count.gt(1).sum()),
            rays_with_nodata=int((rays.nodata_intervals.gt(0) | rays.intersection_state.eq("nodata")).sum()),
            coincident_rays=int(rays.intersection_state.eq("coincident").sum()),
            compatible_candidates=compatible, incompatible_candidates=len(candidates) - compatible,
            source_mismatches=int(candidates.coverage_state.eq("source_mismatch").sum()),
            invalid_coverage=int(candidates.coverage_state.eq("invalid_coverage").sum()),
            assisted_vertices=available, unique_vertices=unique,
            multiple_vertices=int(proposals.compatible_count.gt(1).sum()),
            principal_suggestions=int(proposals.main_candidate_id.notna().sum()),
            ambiguous_vertices=int(proposals.ambiguous.sum()), manual_vertices=int(proposals.manual_required.sum()),
            seamline_vertices=int(proposals.near_seamline.sum()),
            extreme_candidates=int(candidates.outside_review_extent.eq(True).sum()),
            complete_contours=int(contours.contour_complete.sum()), valid_contours=int(contours.contour_diagnostically_valid.sum()),
            edges_crossing_seams=int(contours.edges_crossing_seams.sum()),
            assistance_pct=100 * available / len(proposals), unique_pct=100 * unique / len(proposals),
            max_reprojection_px=candidates.reprojection_error_px.max(),
            max_vertical_residual_m=candidates.vertical_residual_m.abs().max(), ray_seconds=float(rays.processing_seconds.sum()),
        ))
    return pd.DataFrame(rows)


def _inherited_diagnostics(plan):
    report_ref = plan.review["report"]
    origin = _check_reference(plan.paths, report_ref)
    report = _artifact(origin.parent, verify=False)
    if report.manifest["request"]["runs"] != run_references(plan.paths, plan.runs):
        raise ValueError("O relatório de origem precisa cobrir as ortofotos vigentes.")
    relative = "tables/cobertura.csv"
    path = _check_reference(plan.paths, dict(path=plan.paths.relative(report.directory / relative),
                                             **report.manifest["products"][relative]))
    wanted = ["experiment", "region", "seam_length_m", "mdt_median_minus_ring_m", "mdt_direct_fraction",
              "mdt_distance_p95_m", "mdt_max_edge_p95_m", "mdt_triangle_area_p95_m2"]
    overview = pd.read_csv(path, usecols=wanted)
    seams = overview.loc[overview.region.isin(plan.vertices) & overview.seam_length_m.gt(0),
                         ["experiment", "region", "seam_length_m"]].rename(columns={"region": "building_id"})
    elevations = overview.loc[overview.region.eq("E04"), [col for col in wanted if col.startswith("mdt_") or col == "experiment"]].copy()
    decision = pd.Series(_read_limitations(plan), name="approved_limitation")
    elevations["approved_limitation"] = elevations.experiment.map(decision)
    return seams, elevations


def _read_limitations(plan):
    path = _check_reference(plan.paths, plan.review["manifest"])
    return json.loads(path.read_text(encoding="utf-8"))["limitations"]


def _rgba(raster, window):
    rgb = np.moveaxis(raster.read(window=window), 0, -1)
    return np.dstack((rgb, raster.dataset_mask(window=window)))


def _map(axis, pixels, extent, title):
    axis.imshow(pixels, extent=extent, interpolation="nearest")
    axis.set(title=title, aspect="equal", xlim=extent[:2], ylim=extent[2:])
    axis.set_axis_off()


def _state(candidate, proposals):
    if not candidate.compatible:
        return "incompatible"
    return "priority" if candidate.near_seamline or candidate.vertex_id in proposals else "compatible"


def _mark_candidates(axis, candidates, proposals, *, labels):
    ambiguous = set(proposals.loc[proposals.ambiguous, "vertex_id"])
    on_screen = candidates.loc[~candidates.outside_review_extent.eq(True)]
    labelled = set()
    kept = on_screen.sort_values("compatible", ascending=False, kind="stable")
    for row in kept.itertuples(index=False):
        state = _state(row, ambiguous)
        marker = "x" if state == "incompatible" else "D" if state == "priority" else "o"
        axis.plot(row.x_ortho_m, row.y_ortho_m, linestyle="", marker=marker, color=COLORS[state],
                  markersize=5 if state != "incompatible" else 4, alpha=.9, zorder=4, clip_on=True)
        if labels and row.vertex_id not in labelled and row.compatible:
            axis.annotate(row.vertex_id, (row.x_ortho_m, row.y_ortho_m), textcoords="offset points",
                          xytext=(3, 3), fontsize=6, color="white", path_effects=[withStroke(linewidth=1.8, foreground="black")])
            labelled.add(row.vertex_id)


def _draw_edges(axis, proposals):
    segments = [(a, b) for _, _, a, b in proposal_edges(proposals.to_dict("records"))]
    if segments:
        axis.add_collection(LineCollection(segments, colors="white", linewidths=.8, alpha=.9, zorder=2))


def _draw_seams(axis, seams):
    if len(seams):
        axis.add_collection(LineCollection(seams, colors="#ffcf45", linewidths=.7, alpha=.85, zorder=3))


def _legend(fig, *, pilot=False):
    handles = [Line2D([], [], color=COLORS[state], label=label, marker=marker, linestyle="")
               for state, label, marker in LEGEND if pilot or state != "observation"]
    handles.append(Line2D([], [], color="#e8aa18", label="Costura", linewidth=1))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=8, frameon=False)


def _save(fig, figures, name):
    try:
        save_figure_pair(fig, figures, name)
    finally:
        plt.close(fig)


def _original_panel(plan, axis, name, image, observations):
    file = plan.runs[name].manifest["request"]["photographs"][image]["file"]
    with _open_image(_check_reference(plan.paths, file)) as original:
        left = max(0, int(observations.col_obs.min()) - 85)
        top = max(0, int(observations.row_obs.min()) - 85)
        right = min(original.width, int(np.ceil(observations.col_obs.max())) + 86)
        bottom = min(original.height, int(np.ceil(observations.row_obs.max())) + 86)
        crop = np.asarray(original.crop((left, top, right, bottom)).convert("RGB"))
    _map(axis, crop, (left - .5, right - .5, bottom - .5, top - .5), f"Fotografia original · {image}")
    axis.scatter(observations.col_obs, observations.row_obs, marker="+", color=COLORS["observation"], s=35, linewidth=1.5)
    for row in observations.itertuples(index=False):
        axis.annotate(row.vertex_id, (row.col_obs, row.row_obs), textcoords="offset points", xytext=(4, 3),
                      fontsize=7, color="white", path_effects=[withStroke(linewidth=1.7, foreground="black")])


def _case_maps(plan, name, bounds, *, image=None):
    window = plan.ortho.grid.window_for(bounds)
    with ExitStack() as stack:
        audit = MosaicAudit(stack, plan.runs[name], plan.ortho.grid, plan.settings)
        left, bottom, right, top = window_bounds(window, audit.mosaic.transform)
        source, seams = audit.source_window(window)
        individual = _rgba(audit.individual[image], window) if image else None
        return _rgba(audit.mosaic, window), (left, right, bottom, top), source, seams, audit.codes, individual


def _photo_for_panel(confirmed, candidates):
    available = candidates.loc[candidates.compatible.eq(True)].groupby("image").size()
    return max(set(confirmed.image), key=lambda image: (
        available.get(image, 0), confirmed.image.eq(image).sum(), image,
    )) if not confirmed.empty else None


def _pilot_figure(plan, task, tables, figures):
    key = dict(experiment=task.experiment, building_id=task.building_id)
    candidates, proposals = (_slice(tables[table], **key) for table in ("candidatos", "propostas"))
    confirmed = pd.DataFrame(plan.observations_for(task.experiment, task.building_id))
    image = _photo_for_panel(confirmed, candidates)
    rgb, extent, codes, seams, sources, individual = _case_maps(
        plan, task.experiment, json.loads(task.review_bounds), image=image,
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2), layout="constrained")
    original, ortho, clean, proposed, provenance, alerts = axes.ravel()
    if image:
        _original_panel(plan, original, task.experiment, image, confirmed.loc[confirmed.image == image])
        _map(ortho, individual, extent, f"Ortoimagem individual · {image}")
        _mark_candidates(ortho, candidates.loc[candidates.image == image], proposals, labels=True)
    else:
        original.text(.5, .5, "Sem observação original na configuração", ha="center", va="center")
        original.set_axis_off()
        ortho.set_axis_off()
    _map(clean, rgb, extent, "Mosaico")
    _map(proposed, rgb, extent, "Mosaico com propostas")
    _draw_edges(proposed, proposals)
    _draw_seams(proposed, seams)
    _mark_candidates(proposed, candidates, proposals, labels=True)
    cmap = ListedColormap(SOURCE_COLORS)
    norm = BoundaryNorm(np.arange(-.5, len(SOURCE_COLORS) + .5), cmap.N)
    provenance.imshow(codes, extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
    provenance.set_title("Fotografias de origem e costuras")
    provenance.set_axis_off()
    _draw_seams(provenance, seams)
    handles = [Line2D([], [], color=cmap(norm(code)), marker="s", linestyle="", label=label)
               for code, label in sources.items() if np.any(codes == code)]
    if handles:
        provenance.legend(handles=handles, loc="lower left", fontsize=7, framealpha=.9, ncols=2)
    alerts.set_axis_off()
    alerts.set_title("Prioridade de revisão")
    lines = [
        ("Ambíguos", proposals.ambiguous), ("Digitalização manual", proposals.manual_required),
        ("Próximos de costura", proposals.near_seamline),
    ]
    message = "\n\n".join(f"{label}\n" + fill(", ".join(proposals.loc[mask, "vertex_id"]) or "—", width=33)
                          for label, mask in lines)
    contour = _slice(tables["contornos"], **key).iloc[0]
    message += f'\n\nArestas que cruzam costuras\n{int(contour["edges_crossing_seams"])}'
    alerts.text(.06, .94, message, va="top", transform=alerts.transAxes, fontsize=10)
    _legend(fig, pilot=True)
    fig.suptitle(f"Piloto {task.experiment} · {task.building_id} · propostas em revisão")
    _save(fig, figures, f"11a-piloto-{task.experiment.lower()}-{task.building_id.lower()}")


def _overview(plan, building, tables, figures):
    tasks = _slice(tables["fila_revisao"], building_id=building)
    width = min(4, len(tasks))
    fig, axes = plt.subplots(int(np.ceil(len(tasks) / width)), width, squeeze=False,
                            figsize=(3.6 * width, 3.7 * np.ceil(len(tasks) / width)), layout="constrained")
    for axis, task in zip(axes.ravel(), tasks.itertuples(index=False)):
        key = dict(experiment=task.experiment, building_id=building)
        rgb, extent, _, seams, _, _ = _case_maps(plan, task.experiment, json.loads(task.review_bounds))
        candidates, proposals = (_slice(tables[table], **key) for table in ("candidatos", "propostas"))
        _map(axis, rgb, extent, f"{task.experiment} · {task.vertices_with_compatible}/{task.expected_vertices} assistidos")
        _draw_edges(axis, proposals)
        _draw_seams(axis, seams)
        _mark_candidates(axis, candidates, proposals, labels=True)
    for axis in axes.ravel()[len(tasks):]:
        axis.set_visible(False)
    fig.suptitle(f"Edificação {building} · posições aparentes por configuração")
    _legend(fig)
    _save(fig, figures, f"11a-propostas-{building.lower()}")


def _markdown_table(table, columns):
    header = "| " + " | ".join(columns.values()) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for entry in table[list(columns)].itertuples(index=False, name=None):
        values = ["—" if pd.isna(value) else f"{value:.2f}".replace(".", ",") if isinstance(value, float) else str(value)
                  for value in entry]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, divider, *rows])


def _write_report(plan, batch, pilot, report_dir, work, summaries, inherited, status, elapsed):
    result = batch.manifest["result"]
    settings = batch.manifest["request"]["settings"]
    geometry = batch.manifest["request"]["geometry"]
    kind = batch.manifest["request"]["kind"]
    heading = "Pilotos C01/E01 e C06/E05" if kind == "pilot" else "Produção das propostas de digitalização"
    lines = [
        f"# 11A — {heading}",
        f"Versão das propostas `{batch.id}`.",
        f"A fila reúne **{result['generated_review_tasks']} tarefas** e **{result['processed_digitization_cases']} combinações "
        f"de vértice e ortofoto**. Há **{result['compatible_candidates']} candidatos compatíveis** em "
        f"**{result['cases_with_compatible_candidates']} casos**. A revisão inclui "
        f"**{result['cases_with_ambiguity']} casos ambíguos** e **{result['cases_without_candidates']} casos para digitalização manual**.",
        "## Método e critérios",
        "Cada observação confirmada gera um raio unitário com a geometria direta e a correção Brown do projeto. "
        "A busca intersecta a semirreta com os limites dos centros amostrais e a faixa de cotas válidas do próprio MDT. "
        "As transições entre células fracionam a busca. Três amostras internas da interpolação bilinear determinam o "
        "polinômio quadrático de cada intervalo válido. A solução inclui raízes tangenciais e testa também as fronteiras. "
        "Segmentos coincidentes são sinalizados para revisão.",
        "A cota de cada solução é verificada com o interpolador da etapa 10. Contribuições NoData de peso positivo "
        "invalidam o intervalo, enquanto pesos nulos admitem fronteiras com suporte. A reprojeção na fotografia mede a "
        "consistência numérica interna do raio. A avaliação da feição na ortofoto cabe à revisão visual.",
        "A transformação afim do GeoTIFF fornece coordenadas subpixel com origem nos centros. A consulta categórica "
        "usa o pixel que contém a posição. A compatibilidade exige suporte individual e do mosaico e a mesma "
        "fotografia de origem. Distâncias diferentes entre perspectivas são conservadas. Ambiguidades retêm todos "
        "os candidatos e ficam sem sugestão principal.",
        f"A vizinhança de proveniência usa {settings['source_neighborhood_pixels']} pixels de raio. A distância contínua "
        f"à costura usa as arestas entre pixels válidos de fontes distintas, pesquisadas até {settings['seam_search_m']:g} m. "
        "Uma distância vazia indica que nenhuma costura foi localizada nessa busca. As lacunas de cobertura têm indicador próprio.",
        f"O enquadramento usa o centro aproximado do reconhecimento e os candidatos. A janela inicial tem raio "
        f"{settings['recognition_radius_m']:g} m, margem de {settings['review_margin_m']:g} m ao redor dos candidatos e "
        f"limite de {settings['max_review_offset_m']:g} m para incluir um candidato no enquadramento. Os candidatos extremos "
        "continuam nas tabelas. Nos contornos incompletos, só aparecem arestas entre vértices originalmente adjacentes com sugestão principal.",
        "### Tolerâncias numéricas",
        "\n".join(f"- `{key}` de {value:g}" for key, value in geometry["numerics"].items()),
        "## Resultados",
        "A disponibilidade de assistência é a fração de casos com pelo menos um candidato compatível. A proporção "
        "de candidato único contabiliza exatamente um candidato compatível. Uma ambiguidade geométrica pode impedir a "
        "sugestão principal mesmo nesse caso. As propostas e a interseção multirraio compartilham as observações originais.",
    ]
    result_columns = {
        "expected_vertices": "Casos", "rays": "Raios", "valid_intersections": "Raízes", "compatible_candidates": "Compatíveis",
        "unique_vertices": "Únicos", "ambiguous_vertices": "Ambíguos", "manual_vertices": "Manuais",
        "seamline_vertices": "Perto de costura", "assistance_pct": "Assistência (%)",
    }
    for key, label, identifier in (
        ("configurations", "Por configuração", "experiment"), ("buildings", "Por edificação", "building_id"),
    ):
        lines += [f"### {label}", _markdown_table(summaries[key], {identifier: label.split()[-1].capitalize()} | result_columns)]
    if pilot:
        lines += ["### Pilotos", _markdown_table(summaries["pilots"],
                   {"experiment": "Configuração", "building_id": "Edificação"} | result_columns)]
    lines += [
        "### Costuras e suporte herdados",
        "O relatório de aprovação da etapa 10 registra as costuras abaixo em seus contornos diagnósticos. "
        "A tabela é contextual. Os recortes, candidatos, costuras locais e contornos da 11A usam os insumos "
        "do reconhecimento, as propostas e a proveniência dos GeoTIFFs.",
        _markdown_table(inherited[0], {"experiment": "Configuração", "building_id": "Edificação", "seam_length_m": "Costura (m)"}),
        "A diferença entre a mediana do MDT no interior da E04 e no entorno foi registrada na etapa 10. "
        "A revisão destaca a possível incorporação da cobertura em C01, C03, C05 e C06. O apoio altimétrico "
        "por candidato permanece associado ao MDT de origem.",
        _markdown_table(inherited[1], {"experiment": "Configuração", "mdt_median_minus_ring_m": "Mediana interior − entorno (m)",
                                        "mdt_direct_fraction": "Fração com suporte direto"}),
        "### Contornos e consistência",
        f"Foram formados {int(summaries['configurations'].complete_contours.sum())} contornos completos e "
        f"{int(summaries['configurations'].valid_contours.sum())} diagnosticamente válidos. "
        f"{int(summaries['configurations'].edges_crossing_seams.sum())} arestas propostas interceptam costuras.",
        f"O tempo acumulado de processamento das tarefas foi {result['science_seconds']:.2f} s. "
        f"A montagem deste diagnóstico, com figuras, levou {elapsed:.2f} s.",
        "## Prontidão e revisão",
        "```json\n" + json.dumps(status, ensure_ascii=False, indent=2) + "\n```",
        "A amostra de controle reproduzível distribui casos por configuração, edificação, ângulo de visada e costura. "
        "Sua tabela marca os casos destinados à digitalização sem propostas na revisão posterior.",
        "## Produtos",
    ]
    for name, label in (
        ("candidatos.csv", "Candidatos geométricos"), ("raios.csv", "Raios e intervalos"),
        ("propostas.csv", "Casos de vértice"), ("fila_revisao.csv", "Fila de contornos"),
        ("contornos.csv", "Geometria dos contornos"), ("amostra_controle.csv", "Amostra de controle"),
        ("manifest.json", "Manifesto das propostas"),
    ):
        lines.append(f"- [{label}]({relpath(batch.directory / name, report_dir)})")
    lines += [f"- [{path.stem}](tables/{path.name})" for path in sorted((work / "tables").glob("*.csv"))]
    lines += [f"- [{path.stem}](figures/{path.name})" for path in sorted((work / "figures").glob("*.pdf"))]
    lines += [
        "Para compactar os produtos de revisão a partir da raiz do repositório, use",
        f"```bash\ntar -czf 11a-revisao.tar.gz -T {plan.paths.relative(report_dir)}/arquivos-revisao.txt\n```",
    ]
    (work / "relatorio.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def _archive_entries(plan, report_dir, batches):
    paths = {plan.paths.relative(report_dir)}
    for batch in batches:
        paths.add(plan.paths.relative(batch.directory))
        paths.update(plan.paths.relative(plan.paths.path(ref["path"]).parent)
                     for ref in batch.manifest["request"]["cases"].values())
    return "\n".join(sorted(paths)) + "\n"


def _build_report(plan, batch, pilot, report_dir, work):
    started = perf_counter()
    figures, directory = work / "figures", work / "tables"
    figures.mkdir()
    directory.mkdir()
    tables = _table_set(batch)
    kind = batch.manifest["request"]["kind"]
    pilot_tables = tables if pilot and batch.id == pilot.id else _table_set(pilot) if pilot else None
    if pilot_tables is not None:
        for task in pilot_tables["fila_revisao"].itertuples(index=False):
            _pilot_figure(plan, task, pilot_tables, figures)
    if kind == "production":
        for building in tables["fila_revisao"].building_id.unique():
            _overview(plan, building, tables, figures)
    summaries = dict(
        configurations=summarize_proposals(tables, ["experiment"]),
        buildings=summarize_proposals(tables, ["building_id"]),
        contours=summarize_proposals(tables, ["experiment", "building_id"]),
    )
    if pilot_tables is not None:
        summaries["pilots"] = summarize_proposals(pilot_tables, ["experiment", "building_id"])
    inherited = _inherited_diagnostics(plan)
    for table, name in (
        (summaries["configurations"], "por_configuracao"), (summaries["buildings"], "por_edificacao"),
        (summaries["contours"], "por_contorno"), (inherited[0], "costuras_herdadas_10"),
        (inherited[1], "suporte_E04_herdado_10"),
        (tables["propostas"].groupby(["experiment", "building_id", "geometric_state"]).size()
         .reset_index(name="vertices"), "estados"),
    ):
        table.to_csv(directory / f"{name}.csv", index=False)
    if "pilots" in summaries:
        summaries["pilots"].to_csv(directory / "pilotos.csv", index=False)
    status = proposal_status(plan, production=batch if kind == "production" else None, pilot=pilot)
    elapsed = perf_counter() - started
    _write_report(plan, batch, pilot, report_dir, work, summaries, inherited, status, elapsed)
    (work / "arquivos-revisao.txt").write_text(_archive_entries(plan, report_dir, [batch, pilot] if pilot else [batch]),
                                              encoding="utf-8")
    return status | dict(report_seconds=perf_counter() - started)


def digitization_report(plan, batch, *, pilot=None):
    """Create visual and quantitative diagnostics linked to the immutable proposal batches."""
    if batch.manifest["request"]["kind"] == "pilot":
        pilot = batch
    base = plan.paths.diagnostic_stage(STAGE) / "reports"
    request = dict(
        stage="11a_proposal_report", proposals=_reference(plan.paths, batch.path),
        pilot=_reference(plan.paths, pilot.path) if pilot else None,
        inherited_report=plan.review["report"], diagnostic_code=file_record(Path(__file__))["sha256"],
    )
    with locked_update(plan.paths, base / ".update"):
        return _publish_artifact(base, request, lambda work, eid: _build_report(plan, batch, pilot, base / eid, work))
