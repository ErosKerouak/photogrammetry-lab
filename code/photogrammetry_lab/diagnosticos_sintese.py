"""Build an editorial inventory and a verified, concise scientific report for stage 13."""

from contextlib import redirect_stdout
from io import StringIO
from os.path import relpath
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .armazenamento import file_record, locked_update, read_json
from .build_variables_tex import consolidated_tex, macro_names
from .catalogo_produtos import _check_reference
from .diagnosticos_digitalizacao import _markdown_table
from .diagnosticos_ortofotos import _save
from .filtragem_nuvens import _artifact, _publish_artifact
from .latex_utils import save_variable_as_tex
from .metricas_comparacao import SAMPLES
from .metricas_relevo import MODEL_SAMPLES
from .paths import ProjectPaths, module_path
from .publicacao import ARTICLE_STAGES, ArticlePublisher, article_files, published_matches
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference
from .sintese_resultados import COMMON, EXTENDED, MAIN, NOTEBOOK, STAGE, TABLES, synthesis_table, verify_synthesis

REPORT_STAGE = "12c_final_scientific_report"
MACROS = "12c_sintese.tex"
FIGURES = (
    "12c-intersecoes", "12c-comparacao", "12c-decomposicao", "12c-sensibilidade-edificacoes",
    "12c-controle", "12c-verificacao",
)
OBS, MED, SHAPE, RES = "#24588e", "#a65930", "#48836c", "#7c62a0"
REUSED = {
    "12a-sobreposicao": ("12A", "Sobreposição e forma antes e após translação", "Resultados · geometria", "Essencial"),
    "12b-emqs": ("12B", "EMQs sobre os mesmos pares", "Resultados · deslocamento", "Essencial"),
    "12b-e01-costuras": ("12B", "E01 nas configurações C03, C05 e C06", "Discussão · costuras", "Complementar"),
    "12a-e02-contornos": ("12A", "Complexidade geométrica da E02", "Discussão · sensibilidade", "Complementar"),
    "12b-e04": ("12B", "Separação vertical, visada e alerta na E04", "Discussão · MDT", "Complementar"),
    "12b-observacoes-originais": ("12B", "Reprojeção e residual na ortofoto", "Discussão · dependência", "Complementar"),
}
NEW = dict(zip(FIGURES, (
    ("Precisão formal e estabilidade interna", "Resultados · interseção"),
    ("EMQ e mediana da discrepância principal", "Resultados · comparação"),
    ("Translação e dispersão por contorno", "Resultados · geometria"),
    ("Sensibilidade à exclusão de edificações", "Discussão · sensibilidade"),
    ("Sensibilidade da amostra de controle", "Discussão · assistência"),
    ("Verificações por dimensão e procedimento", "Resultados · verificação"),
), strict=True))
DUPLICATES = {
    "12a-emq-configuracoes": FIGURES[1], "12a-decomposicao": None,
    "12a-vetores-xy": None, "12b-modelos": None,
}


def _main(frame, scope):
    return frame.loc[frame.strategy.eq(MAIN) & frame["sample"].eq(COMMON) & frame.scope.eq(scope)]


def _diagnostic_panels(tables, directory):
    fit = tables["sintese_intersecao"]
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.9), layout="constrained")
    for field, label, color in (
        ("prior_sigma_horizontal_m_median", "A priori · horizontal", OBS),
        ("prior_sigma_z_m_median", "A priori · vertical", MED),
        ("posterior_sigma_horizontal_m_median", "A posteriori · horizontal", RES),
    ):
        axes[0].plot(fit.n_rays, 100*fit[field], marker="o", ms=4, label=label, color=color)
    axes[0].set(ylabel="Mediana da precisão formal (cm)", title="Precisão formal")
    axes[0].legend(frameon=False, fontsize=8)
    for field, label, color in (("internal_rmse_xy_m", "EMQ XY", OBS), ("internal_rmse_xyz_m", "EMQ XYZ", MED)):
        axes[1].plot(fit.n_rays, fit[field], marker="o", ms=4, color=color, label=label)
    axes[1].set(ylabel="EMQ de discrepâncias internas (m)", title="Estabilidade em relação à referência de oito raios")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set(xlabel="Raios", xticks=fit.n_rays)
        ax.grid(alpha=.18)
    _save(fig, directory, FIGURES[0])

    planar = _main(tables["sintese_comparacao_planimetrica"], "configuration").sort_values("experiment")
    configs = tables["configuracoes_experimentais"].set_index("experiment").loc[planar.experiment]
    x = np.arange(len(planar))
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    ax.bar(x-.17, planar.rmse_xy_m, width=.30, label="EMQ XY", color=OBS)
    ax.bar(x+.17, planar.median_distance_m, width=.30, label="Mediana de d", color=MED)
    ax.set(ylabel="Magnitude (m)", title=f"Referência fixa de oito raios · {planar.n_vertices.min()} vértices por configuração")
    ax.set_xticks(x, [f"{cfg}\n{n} fotos" for cfg, n in zip(planar.experiment, configs.n_photos, strict=True)])
    ax.margins(y=.24)
    ax.grid(axis="y", alpha=.20)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=2, loc="upper center")
    _save(fig, directory, FIGURES[1])

    roof = tables["decomposicao_hierarquica"]
    block = roof.loc[roof.scope.eq("experiment")].sort_values("group")
    total = roof.loc[roof.scope.eq("global")].assign(group="Global")
    rows = pd.concat([block, total], ignore_index=True)
    fig, ax = plt.subplots(figsize=(8.3, 3.65), layout="constrained")
    x = np.arange(len(rows))
    shift, shape = (100*rows[key] for key in ("shift_fraction", "shape_fraction"))
    ax.bar(x, shift, color=OBS, label="Translações dos contornos", width=.59)
    ax.bar(x, shape, bottom=shift, color=SHAPE, label="Dispersão interna", width=.59)
    for i, (d, s) in enumerate(zip(shift, shape, strict=True)):
        for value, bottom in ((d, 0), (s, d)):
            if value >= 8:
                ax.text(i, bottom+value/2, f"{value:.1f}".replace(".", ","), ha="center", va="center", color="white", fontsize=8)
    ax.set(ylabel="Participação no MSE (%)", ylim=(0, 112), title="Decomposição quadrática · estratégia B")
    ax.set_xticks(x, [f"{k}\n{int(n)} pares" for k, n in zip(rows.group, rows.n_pairs, strict=True)])
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.5, 1.02))
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    _save(fig, directory, FIGURES[2])


def _sensitivity_panels(tables, directory):
    data = tables["sensibilidade_edificacoes"]
    labels = ["Integral" if row.primary else "Sem " + " e ".join(row.subset.split("_")[1:]) for row in data.itertuples()]
    fig, ax = plt.subplots(figsize=(8.15, 4.6), layout="constrained")
    y = np.arange(len(data))
    ax.scatter(data.rmse_xy_m, y-.15, color=OBS, s=30, label="12A · todos os pares")
    ax.plot(np.stack([data.relief_residual_rmse_m, data.relief_observed_rmse_m]), np.stack([y+.13, y+.13]),
            color="#9ba3ad", lw=1, zorder=0)
    ax.scatter(data.relief_observed_rmse_m, y+.13, color=MED, s=21, marker="D", label="12B · observado nos pares modelados")
    ax.scatter(data.relief_residual_rmse_m, y+.13, color=RES, s=30, marker="s", label="12B · residual nos mesmos pares")
    ax.set_yticks(y, [f"{name} · {n}/{m}" for name, n, m in zip(labels, data.n_pairs, data.relief_modeled_pairs, strict=True)])
    ax.set(xlabel="EMQ XY (m)", title="Sensibilidade por edificação · n pares da 12A / n modelados")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.16), ncols=2)
    _save(fig, directory, FIGURES[3])

    control = tables["sensibilidade_controle"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    x = np.arange(len(control))
    bars = ax.bar(x-.15, 100*control.rmse_xy_m, label="EMQ XY", color=OBS, width=.28)
    median = ax.bar(x+.15, 100*control.median_distance_m, label="Mediana", color=MED, width=.28)
    for item in (bars, median):
        ax.bar_label(item, labels=[f"{value:.2f}".replace(".", ",") for value in item.datavalues], padding=2, fontsize=8)
    ax.set_xticks(x, [f"{name}\n{n} pares" for name, n in zip(
        ("Integral", "Sem C08/E02/V06", "Sem os dois casos"), control.n_pairs, strict=True)])
    ax.set(ylabel="Discrepância (cm)", title="Controle 11C · sensibilidade após inspeção dos casos")
    ax.margins(y=.25)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    _save(fig, directory, FIGURES[4])


def _independent_panel(tables, directory):
    data = tables["verificacao_independente"]
    obs = data.loc[data.scope.eq("point") & data.observed.eq(True)]
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.8), layout="constrained")
    first = obs.loc[obs.stage.eq("07B")]
    x = np.arange(len(first))
    for label, color, offset in (("x", OBS, -.2), ("y", MED, 0), ("z", SHAPE, .2)):
        axes[0].bar(x+offset, 100*first[f"delta_{label}_m"], width=.18, color=color, label=label.upper())
    axes[0].set(xticks=x, xticklabels=[f"P{n:.0f}" for n in first.point_id], title="07B · três pontos", ylabel="Componentes XYZ (cm)")
    axes[0].legend(frameon=False, ncols=3, fontsize=7)
    for ax, stage, field, label in ((axes[1], "09C", "delta_z_m", "Discrepância Z (cm)"),
                                    (axes[2], "10B", "distance_xy_m", "Magnitude XY (cm)")):
        part = obs.loc[obs.stage.eq(stage)].sort_values("experiment")
        ax.scatter(range(len(part)), 100*part[field], s=24, color=OBS)
        ax.set(xticks=range(len(part)), xticklabels=part.experiment, title=f"{stage} · P33", ylabel=label)
        ax.tick_params(axis="x", rotation=45)
    for ax in axes:
        ax.axhline(0, color="#87919a", lw=.7, zorder=0)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Verificação externa · dimensões e conjuntos de pontos por procedimento")
    _save(fig, directory, FIGURES[5])


def inspect_article(paths):
    """Follow active LaTeX inputs and report assets, table references and missing labels."""
    pending = [paths.paper / name for name in ("article.tex", "preprint.tex", "manuscript.tex")]
    seen, citations, labels, references = set(), [], set(), []
    while pending:
        file = pending.pop()
        if file in seen or not file.is_file() or file.name == "variables_all.tex":
            continue
        seen.add(file)
        content = re.sub(r"(?<!\\)%[^\n]*", "", file.read_text(encoding="utf-8"))
        for name in re.findall(r"\\(?:input|include)\{([^{}\\]+)\}", content):
            relative = Path(name)
            if not relative.suffix:
                relative = relative.with_suffix(".tex")
            path = paths.path(paths.paper / relative)
            if not path.is_file():
                citations.append(dict(citing_file=paths.relative(file), reference=name, kind="input", exists=False))
            if path.is_relative_to(paths.paper) and path.is_file():
                pending.append(path)
        for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}", content):
            path = paths.path(paths.paper / name)
            exists = path.is_file() or (not path.suffix and any(path.with_suffix(ext).is_file() for ext in (".pdf", ".png")))
            citations.append(dict(citing_file=paths.relative(file), reference=name, kind="figure", exists=exists))
        labels.update(re.findall(r"\\label\{([^{}]+)\}", content))
        references.extend((file, name) for name in re.findall(r"\\(?:ref|autoref|cref)\{([^{}]+)\}", content))
    citations.extend(dict(citing_file=paths.relative(file), reference=label, kind="label", exists=label in labels) for file, label in references)
    return pd.DataFrame(citations, columns=["citing_file","reference","kind","exists"])


def _publication_assets(paths, run):
    """Resolve recorded article assets and flag stale 12A/12B origins."""
    pub = ArticlePublisher(paths.root)
    result = {}
    for stage, folder in ARTICLE_STAGES.items():
        if stage == "12c":
            continue
        for path in sorted(paths.publication(folder).glob("*/published.json")):
            slot = path.parent.name
            receipt = pub.current(stage, slot=slot)
            origin = receipt["origin"]
            if origin:
                try:
                    origin_path = _check_reference(paths, origin)
                    manifest = read_json(origin_path)
                except (OSError, ValueError):
                    manifest = {}
                version = manifest.get("execution_id") or manifest.get("run_id") or Path(origin["path"]).parent.name
                version_ok = bool(manifest)
                source = {"12a": ("comparison", "comparison"), "12b": ("relief", "relief")}.get(stage)
                if source:
                    version_ok &= manifest.get("request", {}).get(source[0]) == run.manifest["request"]["sources"][source[1]]
            else:
                version, version_ok = None, True
            for name, record in receipt["files"].items():
                physical = paths.paper / name
                same = physical.is_file() and file_record(physical) == record
                state = "Publicado e verificado" if same and version_ok else "Publicado com divergência"
                if not physical.is_file():
                    state = "Arquivo publicado ausente"
                result[name] = (stage.upper(), version, state, paths.relative(path), name, record)
    return result


def editorial_inventory(paths, run, tables):
    """Inventory present and referenced assets using their receipts where available."""
    receipts = _publication_assets(paths, run)
    refs = inspect_article(paths)
    local = tables["decomposicao_hierarquica"].loc[lambda f: f.scope.eq("contour")]
    best = local.loc[local.shift_fraction.idxmax()]
    case = f"12a-{best.building_id.lower()}-contornos"
    illustrative = (f"Translação predominante em {best.experiment}/{best.building_id}",
                    "Discussão · translação", "Complementar")
    recommendations = REUSED | {case: ("12A", *illustrative)}
    available = {p.relative_to(paths.paper).as_posix() for folder in (paths.paper_figures, paths.paper/"tables")
                 for p in folder.glob("*") if p.is_file() and not p.name.startswith("12c-")}
    listed = available | {name for name in receipts if name.startswith(("figures/", "tables/"))}
    rows = []
    for name in sorted(listed):
        file = Path(name)
        known = receipts.get(name)
        stage, version, status, receipt, _, _ = known or (None, None, "Arquivo local sem recibo", None, name, None)
        recommendation = recommendations.get(file.stem)
        if recommendation:
            _, content, section, priority = recommendation
        elif file.stem in DUPLICATES:
            content, section, priority = file.stem, "Resultados", "Redundante em relação a outro produto"
        else:
            content = file.stem
            section, priority = "Material suplementar", "Material suplementar ou diagnóstico"
        if not stage:
            prefix = re.match(r"(\d{2}[a-z]?)", file.name)
            stage = prefix.group(1).upper() if prefix else None
        cited = refs.kind.eq("figure") & refs.reference.map(lambda val: Path(val).stem).eq(file.stem)
        rows.append(dict(file=paths.relative(paths.paper / name), origin_stage=stage, scientific_id=version,
                         content=content, intended_section=section, argument_role=content, state_at_inventory=status,
                         priority=priority, actively_referenced=bool(cited.any()), receipt=receipt,
                         overlaps_product=DUPLICATES.get(file.stem)))
    for stem, (content, section) in NEW.items():
        for suffix in ("pdf", "png"):
            rows.append(dict(file=paths.relative(paths.paper_figures/f"{stem}.{suffix}"), origin_stage="12C", scientific_id=run.id,
                             content=content, intended_section=section, argument_role=content,
                             state_at_inventory="Preparado na síntese", priority="Essencial", actively_referenced=False))
    essential = {"sintese_intersecao", "configuracoes_experimentais", "sintese_comparacao_planimetrica", "sintese_contornos",
                 "decomposicao_hierarquica", "sintese_deslocamento_relevo", "sensibilidade_edificacoes",
                 "sensibilidade_controle", "verificacao_independente"}
    for name in TABLES:
        rows.append(dict(file=paths.relative(run.directory/f"{name}.csv"), origin_stage="12C", scientific_id=run.id,
                         content=name.replace("_", " "), intended_section="Resultados" if name in essential else "Material suplementar",
                         argument_role="Tabela científica documentada", state_at_inventory="Catálogo científico",
                         priority="Essencial" if name in essential else "Material suplementar ou diagnóstico", actively_referenced=False))
    return pd.DataFrame(rows), refs, recommendations


def synthesis_macro_values(tables):
    """Return article values that add new synthesis results to the existing macro set."""
    data = tables["decomposicao_hierarquica"].loc[lambda f: f.scope.eq("global")].iloc[0]
    science = tables["sensibilidade_edificacoes"].set_index("subset")
    baseline = science.loc["all"]
    control = tables["sensibilidade_controle"].set_index("subset")
    ext = tables["verificacao_independente"].loc[lambda f: f.scope.eq("summary")].set_index("stage")
    relief = _main(tables["sintese_deslocamento_relevo"], "building").set_index("building_id")
    values = dict(
        synthesis_available_rays_contour_shift_mse_percent=100*data.shift_fraction,
        synthesis_available_rays_contour_internal_mse_percent=100*data.shape_fraction,
        synthesis_available_rays_contour_shape_pooled_rmse_metres=data.rms_within_roof_shape_m,
        synthesis_eight_rays_common_equal_building_minus_per_pair_rmse_metres=baseline.equal_building_rmse_xy_m-baseline.rmse_xy_m,
        synthesis_control_without_first_reviewed_rmse_xy_metres=control.loc["without_first_reviewed", "rmse_xy_m"],
        synthesis_control_without_both_reviewed_rmse_xy_metres=control.loc["without_all_reviewed", "rmse_xy_m"],
        synthesis_control_without_first_reviewed_pairs=int(control.loc["without_first_reviewed", "n_pairs"]),
        synthesis_control_without_both_reviewed_pairs=int(control.loc["without_all_reviewed", "n_pairs"]),
        synthesis_control_first_reviewed_mse_percent=100*control.loc["without_first_reviewed", "excluded_sum_squares_fraction"],
        synthesis_control_reviewed_pair_mse_percent=100*control.loc["without_all_reviewed", "excluded_sum_squares_fraction"],
        synthesis_external_mdt_pooled_rmse_z_metres=ext.loc["09C", "rmse_z_m"],
        synthesis_external_orthophoto_pooled_rmse_xy_metres=ext.loc["10B", "rmse_xy_m"],
        synthesis_external_orthophoto_min_xy_metres=ext.loc["10B", "min_xy_m"],
        synthesis_external_orthophoto_max_xy_metres=ext.loc["10B", "max_xy_m"],
        synthesis_external_orthophoto_repeated_measurements=int(ext.loc["10B", "n_observed"]),
        synthesis_external_orthophoto_physical_points=int(ext.loc["10B", "n_physical_points"]),
    )
    names = {"E01": "one", "E02": "two", "E03": "three", "E04": "four", "E05": "five"}
    for building, group in relief.iterrows():
        suffix = names[building]
        values[f"synthesis_eight_rays_common_building_{suffix}_residual_squares_percent"] = 100*group.residual_share_of_strategy
    for key, suffix in (("without_E02", "without_building_two"), ("without_E04", "without_building_four"),
                        ("without_E02_E04", "without_buildings_two_four")):
        if key in science.index:
            values[f"synthesis_eight_rays_common_{suffix}_rmse_xy_metres"] = science.loc[key, "rmse_xy_m"]
            values[f"synthesis_eight_rays_common_{suffix}_residual_rmse_metres"] = science.loc[key, "relief_residual_rmse_m"]
            values[f"synthesis_eight_rays_common_{suffix}_equal_building_rmse_metres"] = science.loc[key, "equal_building_rmse_xy_m"]
    assistance = tables["dependencia_assistencia"].loc[lambda f: f.strategy.eq(MAIN)].set_index("origin")
    for status, suffix in (("confirmed_proposal", "confirmed_proposals"), ("manually_digitized", "manual_digitizations")):
        if status in assistance.index:
            result = assistance.loc[status]
            values[f"synthesis_eight_rays_common_{suffix}_pairs"] = int(result.n_pairs)
            values[f"synthesis_eight_rays_common_{suffix}_modeled_pairs"] = int(result.n_modeled)
    return values


def write_synthesis_macros(values, path):
    """Use the shared numeric macros and fail if any generated definition is repeated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp, redirect_stdout(StringIO()):
        piece = Path(tmp)/"macro.tex"
        definitions = []
        for name, value in values.items():
            save_variable_as_tex(name, value if pd.notna(value) else r"\textemdash{}", piece, precision=4, rebuild=False)
            definitions.append(piece.read_text(encoding="utf-8"))
    content = "% Stage 12C. Verified synthesis and sensitivity values.\n" + "".join(definitions)
    if len(set(macro_names(content))) != len(values):
        raise ValueError("Os nomes das macros da síntese precisam ser distintos.")
    path.write_text(content, encoding="utf-8")


def _n(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",") if pd.notna(value) else "—"


def _report_text(inputs, run, tables, report_dir, recommendations, citations, elapsed):
    a, b, d = (inputs.tables[key] for key in ("comparison", "relief", "digitization"))
    pv = tables["sintese_comparacao_planimetrica"]
    primary = _main(pv, "global").iloc[0]
    configurations = _main(pv, "configuration").merge(tables["configuracoes_experimentais"][["experiment","n_photos"]],
                                                       on="experiment", suffixes=("_scope", ""), validate="one_to_one")
    grouped = _main(pv, "photo_count")
    shapes = tables["sintese_contornos"].loc[lambda f: f.strategy.eq(EXTENDED)]
    raw_contours = a["metricas_contornos"].loc[lambda f: f.strategy.eq(EXTENDED) & f.polygon_comparable]
    hierarchy = tables["decomposicao_hierarquica"].loc[lambda f: f.scope.eq("global")].iloc[0]
    rr = tables["sintese_deslocamento_relevo"]
    relief = _main(rr, "global").iloc[0]
    strict = rr.loc[rr.scope.eq("global") & rr.strategy.eq(MAIN) & rr["sample"].eq(MODEL_SAMPLES[1])].iloc[0]
    buildings = _main(rr, "building")
    models = _main(tables["comparacao_modelos"], "global").iloc[0]
    controls = tables["sensibilidade_controle"]
    failed = tables["atendimento_enunciado"].loc[lambda f: f.item.isin(("k","l"))]
    ext = tables["verificacao_independente"].loc[lambda f: f.scope.eq("summary")]
    source = inputs.versions
    e04 = tables["sintese_mdt"]
    e04_alert = e04.loc[e04.prior_elevated_surface_alert]
    case = inputs.sources["control_review"]
    control_doc = inputs.paths.root / Path(case["path"]).parent / "relatorio.md"
    ext_ortho = ext.loc[ext.stage.eq("10B")].iloc[0]
    versions = [f"- {label} `{source[key]}`" for key, label in (
        ("precision","07E"), ("observation_review_07f","07F"), ("sfm_08g","08G"),
        ("mdt_report_09c","09C"), ("ortho_report_10","10"), ("digitization","11C"),
        ("comparison_12a","12A"), ("relief_12b","12B"),
    )]

    def table_link(name):
        return f"[{name}.csv]({relpath(run.directory/f'{name}.csv', report_dir)})"

    config_cols = dict(experiment="Configuração", n_photos="Fotos", n_pairs="Pares", rmse_x_m="EMQ X (m)",
                       rmse_y_m="EMQ Y (m)", rmse_xy_m="EMQ XY (m)", median_distance_m="Mediana (m)")
    model_cols = dict(n_used="Pares", obs_rmse_xy_m="EMQ observado (m)", pred_rmse_xy_m="EMQ previsto (m)",
                      res_rmse_xy_m="EMQ residual (m)", mse_gain_pct="Redução MSE (%)", cross_term_m2="Termo cruzado (m²)")
    mandatory = tables["atendimento_enunciado"]
    lines = [
        "# 12C — Síntese científica e análises de sensibilidade", "",
        f"Execução `{run.id}` · relatório `{report_dir.name}`.",
        f"Tempo da síntese {_n(run.manifest['result']['processing_seconds'],2)} s. Tempo dos diagnósticos {_n(elapsed,2)} s.",
        "", "## 1. Objetivo do trabalho", "",
        "Comparar a extração das bordas dos telhados por interseção fotogramétrica e digitalização em ortofotos convencionais "
        "com composições distintas. A interpretação reúne precisão e verificação externa, configurações, discrepâncias "
        "planimétricas, forma dos contornos, deslocamento de relevo e sensibilidade.",
        "", "## 2. Delineamento experimental", "",
        f"Os produtos compartilham {len(configurations)} configurações com duas a seis fotografias e cinco edificações. "
        "A reconstrução usou poses conhecidas e fixas, triangulação e MVS. A composição, o recobrimento, "
        "a distribuição das perspectivas e a geometria dos raios são descritores distintos.",
        "", table_link("configuracoes_experimentais"),
        "", "## 3. Disponibilidade e integridade", "",
        f"Foram conferidas as chaves e coordenadas dos {len(a['discrepancias_vertices'])} pares da 12A e as "
        f"{len(b['intersecoes_previstas'])} raízes registradas no 12B. As identidades e os EMQs agregados das duas etapas "
        "foram recalculados a partir das respectivas tabelas individuais.",
        "", *versions, "", table_link("auditoria_individuais"),
        "", "## 4. Ajustamento fotogramétrico", "",
        f"A 07D planejou {int(tables['sintese_intersecao'].n_planned.sum())} soluções e registrou "
        f"{int(tables['sintese_intersecao'].n_valid.sum())} válidas. A precisão nominal de "
        f"{_n(inputs.tables['intersection']['adjustment_parameters']['sigma_px'],1)} px caracteriza o peso adotado para as medições. "
        "A projeção aplica a calibração de Brown com as componentes radial e descentrada. "
        "As incertezas formais vêm da propagação do modelo e os resíduos descrevem a consistência do ajustamento. "
        "As rejeições do teste global foram preservadas entre as soluções válidas, e a exatidão externa usa pontos reservados. "
        "As discrepâncias internas excluem as autocomparações da referência de oito raios.",
        "", _markdown_table(tables["sintese_intersecao"], dict(
            n_rays="Raios", n_planned="Planejadas", n_valid="Válidas", n_test_rejected="Rejeições",
            n_contours_valid_xy="Contornos válidos", n_internal_pairs="Pares internos", internal_rmse_xy_m="EMQ interno XY (m)",
        )), "", table_link("sintese_intersecao"),
        "", "## 5. Reconstruções e modelos do terreno", "",
        "As tabelas vinculam os pontos esparsos, densos, retidos e classificados à configuração exata. O suporte, "
        "a cobertura e a validação cruzada espacial dos MDTs são preservados por configuração. "
        "A validação cruzada usa amostras classificadas como terreno.",
        "", _markdown_table(tables["configuracoes_experimentais"], dict(
            experiment="Configuração", n_photos="Fotos", sparse_points="Esparsos", dense_points="Densos",
            kept_points="Retidos", terrain_classified_points="Terreno", mdt_main_coverage_pct="Cobertura MDT (%)",
            mdt_resolution_m="Pixel MDT (m)", orthophoto_main_coverage_fraction="Cobertura ortofoto (fração)",
            resolution_m="Pixel ortofoto (m)", spatial_cv_rmse_m="EMQ de validação cruzada Z (m)",
        )),
        "", "## 6. Digitalização assistida", "",
        f"A 11C consolidou {int(d['vertices'].digitized.sum())} posições XY e {int(d['contornos'].valid.sum())} contornos válidos. "
        f"As origens incluem {int(d['vertices'].status.eq('confirmed_proposal').sum())} propostas confirmadas sem alteração e "
        f"{int(d['vertices'].status.eq('manually_digitized').sum())} digitalizações manuais.",
        "", _markdown_table(controls, dict(
            subset="Amostra", n_pairs="Pares", rmse_x_m="EMQ X (m)", rmse_y_m="EMQ Y (m)", rmse_xy_m="EMQ XY (m)",
            median_distance_m="Mediana (m)", rmse_xy_px="EMQ XY (px)", excluded_sum_squares_fraction="Fração da soma excluída",
        )), "",
        f"Os {int(controls.iloc[0].n_pairs)} pares constituem a amostra principal. C08/E02/V06 apresenta uma provável "
        "identificação de outra feição. C05/E04/V01 apresenta possível ambiguidade de borda. "
        "As exclusões são análises posteriores à inspeção. Nos pares de controle com origem igual à previsão 12B, "
        "as diferenças T−controle e T−definitiva foram calculadas mantendo a condição radiométrica da respectiva previsão.",
        "", f"{table_link('controle_individual')} · [Diagnóstico visual original]({relpath(control_doc,report_dir)})",
        "", "## 7. Comparação planimétrica", "",
        f"A análise principal usa {int(primary.n_vertices)} vértices comuns e {int(primary.n_pairs)} pares da estratégia A. "
        "Os sinais são interseção menos ortofoto. Os métodos compartilham parte da informação geométrica.",
        "", _markdown_table(configurations, config_cols), "",
        f"{table_link('sintese_comparacao_planimetrica')} · {table_link('metodos_referencia_fixa')}",
        "", "## 8. Influência das configurações", "",
        "As soluções experimentais e as ortofotos foram comparadas a uma referência fixa comum usando chaves homólogas. "
        "As transições aninhadas e as comparações entre composições de igual tamanho têm denominadores explícitos.",
        "", _markdown_table(grouped, dict(n_photos="Fotos", n_pairs="Pares", rmse_xy_m="EMQ (m)", median_distance_m="Mediana (m)")),
        "", table_link("contrastes_configuracoes"),
        "", "## 9. Forma dos telhados e decomposição hierárquica", "",
        f"Em {int(hierarchy.n_contours)} contornos completos da estratégia B, com {int(hierarchy.n_pairs)} pares, "
        f"as translações individuais responderam por {_n(100*hierarchy.shift_fraction,2)}% da soma dos quadrados. "
        f"A dispersão interna respondeu por {_n(100*hierarchy.shape_fraction,2)}%. A tabela também distingue "
        "o deslocamento médio agregado da variação entre as médias dos contornos.",
        "", f"A IoU mediana passou de {_n(raw_contours.iou.median(),3)} a {_n(raw_contours.iou_translated.median(),3)} "
        "após a remoção diagnóstica da translação. As diferenças dimensionais são ortofoto menos interseção.",
        "", _markdown_table(shapes, dict(
            building_id="Edificação", n_contours="Contornos", rmse_xy_m="EMQ (m)", median_contour_shift_m="Mediana D (m)",
            median_shape_rmse_m="Mediana S (m)", delta_area_pct_median="Área (%)", abs_delta_area_pct_median="Área absoluta (%)",
            delta_perimeter_pct_median="Perímetro (%)", abs_delta_perimeter_pct_median="Perímetro absoluto (%)",
            iou_median="IoU", iou_translated_median="IoU transladada")),
        "", f"{table_link('sintese_contornos')} · {table_link('decomposicao_hierarquica')}",
        "", "## 10. Deslocamento de relevo", "",
        f"Em A, {int(relief.n_used)} de {int(relief.n_planimetric_eligible)} pares da amostra 12A comum tiveram previsão compatível. "
        f"A redução do MSE foi {_n(relief.mse_gain_pct,2)}% nesses pares e {_n(strict.mse_gain_pct,2)}% na amostra "
        f"estrita modelada de {int(strict.n_used)} pares. A mediana angular foi {_n(relief.direction_difference_deg_median,2)}°. "
        f"O modelo horizontal obteve EMQ residual de {_n(models.horizontal_res_rmse_xy_m)} m e o bilinear "
        f"{_n(models.bilinear_res_rmse_xy_m)} m sobre {int(models.n_paired)} pares.",
        "", _markdown_table(buildings, dict(building_id="Edificação") | model_cols),
        "", f"{table_link('sintese_deslocamento_relevo')} · {table_link('comparacao_modelos')}",
        "", "## 11. Linhas de costura", "",
        "As diferenças de comprimento são examinadas nos segmentos homólogos. Os diagnósticos distinguem as arestas "
        "com previsão nos dois extremos dos casos parciais da E01 em C03, C05 e C06.",
        "", table_link("sintese_costuras"),
        "", "## 12. Limitações dos MDTs", "",
        f"A E04 tem {len(e04_alert)} configurações com alerta herdado de superfície elevada. A posição aparente "
        "depende simultaneamente da separação vertical e da tangente do ângulo da visada. Uma superfície elevada "
        "pode reduzir a separação em alguns vértices e, com isso, a discrepância planimétrica. A qualidade altimétrica "
        "requer evidência própria.",
        "", table_link("sintese_mdt"),
        "", "## 13. Sensibilidade", "",
        "Mantém-se a amostra integral em destaque. A ponderação alternativa extrai a raiz da média dos MSEs "
        "das edificações. Os resíduos modelados usam somente as comparações com previsão elegível.",
        "", _markdown_table(tables["sensibilidade_edificacoes"], dict(
            subset="Subconjunto", n_buildings="Edificações", n_pairs="Pares 12A", rmse_xy_m="EMQ XY (m)",
            equal_building_rmse_xy_m="EMQ com peso igual por edificação (m)",
            relief_modeled_pairs="Pares 12B", relief_residual_rmse_m="EMQ residual (m)", relief_mse_gain_pct="Redução MSE (%)")),
        "", f"{table_link('analises_sensibilidade')} · {table_link('sensibilidade_edificacoes')} · {table_link('disponibilidade_modelagem')}",
        "", "## 14. Verificação independente", "",
        f"A 10B tem {int(ext_ortho.n_observed)} medições de {int(ext_ortho.n_physical_points)} ponto físico. Sua magnitude "
        f"variou de {_n(100*ext_ortho.min_xy_m,2)} a {_n(100*ext_ortho.max_xy_m,2)} cm. "
        "P35 e P36 ficam fora do domínio dos produtos 09C e 10B. Dimensões, amostras e sinais originais foram preservados.",
        "", _markdown_table(ext, dict(stage="Etapa", dimension="Dimensão", n_physical_points="Pontos físicos",
                                       n_observed="Verificações", rmse_xy_m="EMQ XY (m)", rmse_z_m="EMQ Z (m)", rmse_xyz_m="EMQ XYZ (m)")),
        "", table_link("verificacao_independente"),
        "", "## 15. Limitações metodológicas", "",
        "As propostas, as referências e o modelo compartilham observações, calibração, poses e superfícies. "
        "A previsão também é condicionada à origem radiométrica observada. A disponibilidade da modelagem varia "
        "com a origem da digitalização e o desempenho do subconjunto modelado descreve concordância geométrica.",
        "", _markdown_table(tables["dependencia_assistencia"].loc[lambda f: f.strategy.eq(MAIN)], dict(
            origin="Origem", n_pairs="Pares 12A", n_modeled="Modelados", n_paired="Correlação, pares",
            pearson="Pearson", spearman="Spearman", median_orthophoto_residual_m="Residual mediano (m)")),
        "", f"{table_link('dependencia_assistencia')} · {table_link('matriz_evidencias')}",
        "", "## 16. Atendimento ao enunciado", "",
        _markdown_table(mandatory, dict(item="Item", requirement="Exigência", stage="Etapa", evidence="Evidência",
                                        status="Estado", pending_work="Pendência ou limitação")),
        "", "## 17. Produtos recomendados para o artigo", "",
        *[f"- {name} · {content}. [PDF](figures/{name}.pdf) · [PNG](figures/{name}.png)" for name, (content, _) in NEW.items()],
        *[f"- {text} · {priority}. [PDF publicado]({relpath(inputs.paths.paper_figures/f'{stem}.pdf', report_dir)})"
          for stem, (_, text, _, priority) in recommendations.items()],
        "", f"[Inventário editorial](inventario_editorial.csv) · [Referências ativas do manuscrito](referencias_manuscrito.csv) "
        f"· [Macros](variables/{MACROS}) · [Manifesto científico]({relpath(run.path,report_dir)}) · [Manifesto do relatório](manifest.json)",
        "", "## 18. Pendências para conclusão", "",
        *[f"- Item {row.item} · {row.pending_work}" for row in failed.itertuples(index=False)],
        f"- A auditoria encontrou {int((~citations.exists.astype(bool)).sum())} referências LaTeX ativas ausentes.",
        "- Redigir a interpretação com atenção à dependência das observações, às restrições de disponibilidade "
        "e à escala local da verificação externa.",
        "", "[Lista de arquivos da revisão](arquivos-revisao.txt)",
    ]
    return "\n".join(lines) + "\n"


def test_report_path(paths, run):
    """Locate the separate execution record for the test suite."""
    return paths.diagnostic_stage(STAGE) / "verification" / run.id / "testes.md"


def _archive_list(inputs, run, work, report_dir, reuse):
    paths = inputs.paths
    modules = ("auditoria_sintese", "sintese_resultados", "diagnosticos_sintese", "catalogo_produtos", "publicacao")
    paths_in = [NOTEBOOK, "tests/test_sintese_resultados.py", "tests/test_deslocamento_relevo.py", "README.md",
                "REPRODUCING.md", "code/README.md", "data/results/README.md", "diagnostics/README.md", "tests/README.md",
                *map(module_path, modules), paths.relative(run.path), paths.relative(test_report_path(paths, run))]
    paths_in.extend(paths.relative(run.directory/name) for name in run.manifest["products"])
    paths_in.extend(paths.relative(report_dir/p.relative_to(work)) for p in work.rglob("*") if p.is_file())
    paths_in.extend(paths.relative(report_dir/name) for name in ("manifest.json", "arquivos-revisao.txt"))
    for stage in ("comparison", "relief", "consolidation"):
        ref = inputs.sources[stage]
        path = paths.path(ref["path"], strict=True)
        archive = read_json(path)
        paths_in.append(ref["path"])
        paths_in.extend(paths.relative(path.parent/name) for name in archive["products"] if Path(name).suffix == ".csv")
        if stage == "comparison":
            observed = archive["request"]["sources"]["files"]
            for relative in sorted(observed):
                filename = Path(relative).name
                if filename.startswith(("07b_check_point_discrepancies", "07d_vertex_sol", "07d_stochastic",
                                        "07d_roof_contour", "07d_reconstruction_config", "07e_analysis_config")):
                    paths_in.append(relative)
    paths_in.extend(ref["path"] for ref in inputs.sources["files"].values()
                    if ref["path"].endswith((".csv",".json","trabalho_pratico_aquisicao_2026.md")) or
                    "/control_review/" in ref["path"])
    for name in reuse:
        paths_in.extend(paths.relative(paths.paper_figures/f"{name}.{ext}") for ext in ("pdf","png")
                        if (paths.paper_figures/f"{name}.{ext}").is_file())
    return sorted(set(paths_in))


def synthesis_report(inputs, run):
    """Generate only the new synthesis panels and link the verified prior figures."""
    paths = inputs.paths
    verify_synthesis(paths, run)
    if run.manifest["request"]["sources"] != inputs.sources:
        raise ValueError("A versão do relatório precisa corresponder à execução científica.")
    tables = {name: synthesis_table(run, name) for name in TABLES}
    inventory, citations, reuse = editorial_inventory(paths, run, tables)
    base = paths.diagnostic_stage(STAGE)/"reports"
    request = dict(stage=REPORT_STAGE, synthesis=_reference(paths, run.path),
                   editorial_snapshot=identity(inventory.fillna("").to_dict("records")),
                   citations=identity(citations.to_dict("records")),
                   code={name:_reference(paths,paths.path(module_path(name))) for name in (
                       "diagnosticos_sintese", "diagnosticos_ortofotos", "diagnosticos_digitalizacao", "latex_utils",
                   )}, matplotlib=plt.matplotlib.__version__)
    report_dir = base/identity(request)

    def build(work, _):
        start = perf_counter()
        with plt.rc_context({"font.size":9, "axes.titlesize":10, "axes.spines.top":False, "axes.spines.right":False}):
            _diagnostic_panels(tables, work/"figures")
            _sensitivity_panels(tables, work/"figures")
            _independent_panel(tables, work/"figures")
        macros = synthesis_macro_values(tables)
        write_synthesis_macros(macros, work/"variables"/MACROS)
        inventory.to_csv(work/"inventario_editorial.csv", index=False)
        citations.to_csv(work/"referencias_manuscrito.csv", index=False)
        elapsed = perf_counter()-start
        (work/"relatorio.md").write_text(_report_text(inputs, run, tables, report_dir, reuse, citations, elapsed), encoding="utf-8")
        archive = _archive_list(inputs, run, work, report_dir, reuse)
        (work/"arquivos-revisao.txt").write_text("\n".join(archive)+"\n", encoding="utf-8")
        reused = inventory.loc[inventory.file.map(lambda p: Path(p).stem).isin(reuse)]
        return dict(figures=len(list((work/"figures").glob("*.pdf"))), editorial_rows=len(inventory),
                    missing_active_references=int((~citations.exists.astype(bool)).sum()), reused_figures=len(reuse),
                    reused_pdf_verified=int(reused.loc[reused.file.str.endswith(".pdf")].state_at_inventory.eq("Publicado e verificado").sum()),
                    macro_count=len(macros), processing_seconds=elapsed)

    with locked_update(paths, base/".update"):
        return _publish_artifact(base, request, build)


def publish_synthesis(root, run, report, *, prepare=True, publish=True):
    """Publish a verified bundle and confirm the central aggregate contains no duplicate definitions."""
    paths = ProjectPaths(root)
    publisher = ArticlePublisher(paths.root)
    files = article_files(report.manifest["products"])

    def gate():
        verify_synthesis(paths, run)
        verified = _artifact(report.directory)
        request = verified.manifest["request"]
        required = {f"figures/{stem}.{ext}" for stem in FIGURES for ext in ("png","pdf")} | {f"variables/{MACROS}"}
        if (verified.manifest != report.manifest or request["stage"] != REPORT_STAGE
                or request["synthesis"] != _reference(paths, run.path) or files.keys() != required):
            raise ValueError("Os diagnósticos e a síntese não pertencem à mesma execução.")
        return "approved_with_limitations"

    def matches():
        receipt = publisher.current("12c")
        if (not receipt or receipt["origin"] != _reference(paths, report.path) or receipt["files"] != files
                or not published_matches(paths, report.manifest["products"]) or not paths.paper_variables_all.is_file()):
            return False
        texts = {file.name:file.read_text(encoding="utf-8") for file in paths.paper_variables.glob("*.tex") if file.is_file()}
        return texts[MACROS] == (report.directory/"variables"/MACROS).read_text(encoding="utf-8") and (
            paths.paper_variables_all.read_text(encoding="utf-8") == consolidated_tex(texts))

    gate()
    if matches():
        return dict(article_products_prepared=True, article_products_published=True, latex_macros_verified=True, article_files=len(files))
    if not (prepare or publish):
        return dict(article_products_prepared=False, article_products_published=False, latex_macros_verified=False, article_files=0)
    candidate = publisher.prepare("12c", report.directory, files, manifest=report.path)
    if publish:
        publisher.publish(candidate, approval_check=gate)
        if not matches():
            raise ValueError("O artigo ou o LaTeX consolidado diverge do relatório da síntese.")
    return dict(article_products_prepared=True, article_products_published=publish, latex_macros_verified=publish,
                article_files=len(files) if publish else 0)
