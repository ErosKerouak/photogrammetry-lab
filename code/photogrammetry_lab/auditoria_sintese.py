"""Bind final synthesis inputs to the current scientific and review authorities."""

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd

from .armazenamento import read_json
from .catalogo_produtos import ProductCatalog, _check_reference
from .comparacao_planimetrica import comparison_table, load_current_comparison
from .consolidacao_digitalizacao import load_current_consolidation, scientific_table
from .deslocamento_relevo import load_current_relief, relief_catalog_entry, relief_table
from .filtragem_nuvens import _artifact
from .paths import ProjectPaths, module_path
from .reconstrucao_telhados import require_keys
from .revisao_classificacao import _reference
from .revisao_observacoes import REVIEW_DATA, REVIEW_RESULTS, validate_review_inputs

ASSIGNMENT = "docs/trabalho_pratico_aquisicao_2026.md"
LEGACY_ASSIGNMENT = "chatgpt_sources/trabalho_pratico_aquisicao_2026.md"


@dataclass(frozen=True)
class SynthesisInputs:
    paths: ProjectPaths
    versions: dict
    sources: dict
    tables: dict
    catalogs: dict


def _read_certain(paths, directory, manifest, table, sources):
    """Require the exact CSV bytes declared by an existing artifact."""
    recorded = manifest["products"][table]
    file = directory / table
    ref = _reference(paths, file)
    if recorded["sha256"] != ref["sha256"] or ("bytes" in recorded and ref["bytes"] != recorded["bytes"]):
        raise ValueError(f"Tabela incompatível com seu manifesto: {table}.")
    sources[ref["path"]] = ref
    frame = pd.read_csv(file, float_precision="round_trip")
    if ("rows" in recorded and len(frame) != recorded["rows"]
            or "columns" in recorded and frame.columns.tolist() != recorded["columns"]):
        raise ValueError(f"Contrato da tabela de entrada divergente: {table}.")
    return frame


def _use(paths, ref, sources):
    path = _check_reference(paths, ref)
    sources[ref["path"]] = ref
    return path


def _artifact_from_ref(paths, ref, sources):
    return _artifact(_use(paths, ref, sources).parent)


def _control_review(paths, run, sources):
    authority = _reference(paths, paths.path(module_path("diagnostico_controle_digitalizacao"), strict=True))
    current = _reference(paths, run.path)
    folder = paths.diagnostics / "11_digitalizacao" / "consolidation" / "control_review"
    matches = []
    for file in sorted(folder.glob("*/manifest.json")):
        request = read_json(file)["request"]
        if request["consolidation"] == current and request["script"] == authority:
            matches.append(_artifact(file.parent))
    if len(matches) != 1:
        raise ValueError("O diagnóstico de controle vigente precisa corresponder à consolidação e ao código da inspeção.")
    view, = matches
    rows = _read_certain(paths, view.directory, view.manifest, "comparacao.csv", sources)
    require_keys(rows, ["experiment", "building_id", "vertex_id"], "casos inspecionados no controle")
    for part in [view.path, view.directory / "relatorio.md", *(view.directory / name for name in view.manifest["products"]
                                                           if name.endswith("diagnostico.pdf"))]:
        ref = _reference(paths, part)
        sources[ref["path"]] = ref
    return view, rows


def _upstream_tables(paths, catalog, sources, digitization, selected):
    """Read the approved 08–10 tables, linking each terrain to its ground classification."""
    stage08_path = _use(paths, catalog["reconstruction"]["manifest"], sources)
    stage08 = read_json(stage08_path)
    policy_08h = _use(paths, catalog["filtering"]["policy"], sources)
    runs = digitization.manifest["request"]["sources"]
    mdt_report = _artifact_from_ref(paths, runs["approvals"]["mdt"]["report"], sources)
    ortho_report = _artifact_from_ref(paths, runs["approvals"]["ortho"]["report"], sources)
    values = []
    for r in selected.itertuples(index=False):
        key = r.experiment
        entry = catalog["experiments"][key]
        official = runs["configurations"][key]
        products = entry["products"]
        relevant = {name: products[name] for name in ("sparse", "dense", "filter_mask", "ground_classification", "mdt", "orthophoto")}
        if (entry["configuration"] != official["configuration"] or len(entry["configuration"]["images"]) != r.n_photos
                or entry["configuration"]["images"] != json.loads(r.official_images)
                or not all(item["available"] for item in relevant.values())
                or relevant["mdt"]["manifest"] != official["mdt"]["mdt_manifest"]
                or relevant["orthophoto"]["manifest"] != official["orthophoto"]):
            raise ValueError(f"Produto vigente sem vínculo com a configuração {key}.")
        manifests = {name: read_json(_use(paths, item["manifest"], sources)) for name, item in relevant.items()}
        classification = manifests["ground_classification"]
        terrain = manifests["mdt"]
        if (terrain["request"]["source"]["classification_manifest"] != relevant["ground_classification"]["manifest"]
                or relevant["filter_mask"]["dense_sha256"] != relevant["dense"]["sha256"]):
            raise ValueError(f"A linhagem da filtragem ou do MDT diverge em {key}.")
        values.append(dict(
            experiment=key, sparse_points=relevant["sparse"]["point_count"], dense_points=relevant["dense"]["point_count"],
            kept_points=relevant["filter_mask"]["kept"], terrain_classified_points=classification["result"]["counts"].get("2", 0),
            mdt_resolution_m=terrain["request"]["grid"]["resolution_metres"],
            mdt_approval=relevant["mdt"]["approval_state"], orthophoto_approval=relevant["orthophoto"]["approval_state"],
            mdt_limitations=" ".join(relevant["mdt"]["limitations"]), ortho_limitations=" ".join(relevant["orthophoto"]["limitations"]),
            sparse_id=relevant["sparse"]["execution_id"], dense_id=relevant["dense"]["execution_id"],
            filter_id=relevant["filter_mask"]["execution_id"], classification_id=classification["execution_id"],
        ))
    tables = dict(product_configs=pd.DataFrame(values),
                  mdt_cv=_read_certain(paths, mdt_report.directory, mdt_report.manifest, "tables/cv.csv", sources),
                  support_regions=_read_certain(paths, mdt_report.directory, mdt_report.manifest, "tables/suporte-regioes.csv", sources),
                  ortho_coverage=_read_certain(paths, ortho_report.directory, ortho_report.manifest, "tables/cobertura.csv", sources),
                  external_09=_read_certain(paths, mdt_report.directory, mdt_report.manifest, "tables/verificacao-independente.csv", sources))
    versions = dict(sfm_08g=stage08_path.parent.name, filtering_08h=policy_08h.stem, mdt_report_09c=mdt_report.id, ortho_report_10=ortho_report.id)
    return tables, versions


def load_synthesis_inputs(root=None):
    """Recover the project authorities and explicit versions before summarizing anything."""
    paths = ProjectPaths(root)
    catalog = ProductCatalog(paths.root).status()
    consolidation = load_current_consolidation(paths.root)
    comparison = load_current_comparison(paths.root)
    relief = load_current_relief(paths.root)
    a = comparison.manifest["request"]
    b = relief.manifest["request"]
    c_ref, a_ref, b_ref = (_reference(paths, run.path) for run in (consolidation, comparison, relief))
    if (a["sources"]["digitization"] != c_ref or b["sources"]["digitization"] != c_ref or b["sources"]["comparison"] != a_ref):
        raise ValueError("As etapas 11C, 12A e 12B pertencem a versões incompatíveis.")
    upstream = validate_review_inputs(paths.root)
    plan, report = upstream["plan"], upstream["report"]
    if (a["versions"]["precision"] != report["analysis_id"] or a["versions"]["plan"] != report["plan_version"]
            or a["versions"]["reconstruction"] != report["reconstruction_execution_id"]):
        raise ValueError("A análise 07E vigente diverge da reconstrução usada na 12A.")
    files = {}
    assignment = paths.path(ASSIGNMENT, strict=True)
    files[ASSIGNMENT] = _reference(paths, assignment)
    manuscript = {name: _reference(paths, paths.paper/name) for name in ("article.tex", "content.tex", "abstract.tex")}
    assignment_text = assignment.read_text(encoding="utf-8")
    if not all(f"**{letter})**" in assignment_text for letter in "abcdefghijkl"):
        raise ValueError("O enunciado precisa conter os itens a–l.")
    path07f = paths.path(REVIEW_DATA / "07f_review_config.json", strict=True)
    review07f = read_json(path07f)
    state07f = paths.path(REVIEW_DATA / "07f_review_state.json", strict=True)
    if (review07f["analysis_id"] != report["analysis_id"] or read_json(state07f)["analysis_id"] != report["analysis_id"]
            or review07f["execution_status"] != "finished" or not review07f["products_current"]):
        raise ValueError("A revisão 07F não corresponde ao diagnóstico da análise 07E vigente.")
    for file in (path07f, state07f):
        files[paths.relative(file)] = _reference(paths, file)
    earlier = {name: _read_certain(paths, paths.root, review07f, (REVIEW_RESULTS / f"07f_{name}.csv").as_posix(), files)
               for name in ("quality_summary", "remaining_issues")}
    internal_name = next(k for k in report["products"] if k.endswith("07e_internal_coordinate_discrepancies.csv"))
    earlier["internal"] = _read_certain(paths, paths.root, report, internal_name, files)
    earlier |= {name: upstream["tables"][name] for name in ("solutions", "stochastic", "contours", "external_discrepancies",
                                                               "residuals", "references", "overlap", "geometry")}
    earlier["selected"] = plan["selected"].loc[plan["selected"].shared_with_sfm].copy()
    earlier["active"] = plan["vertices"]
    earlier["confirmed"] = plan["observations"]
    earlier["adjustment_parameters"] = upstream["reconstruction"]["parameters"]["adjustment"]
    earlier["camera"] = read_json(_use(paths, b["sources"]["files"]["camera_08b"], files))
    stage10b_path, = (path for path in a["sources"]["files"] if path.endswith("/tables/pontos-verificacao.csv"))
    earlier["external_10"] = pd.read_csv(_use(paths, a["sources"]["files"][stage10b_path], files), float_precision="round_trip")
    names_11 = ("vertices", "contornos", "arestas", "controle", "assistencia")
    digitized = {name: scientific_table(consolidation, name) for name in names_11}
    names_12a = ("configuracoes", "inventario_comparacoes", "discrepancias_vertices", "metricas_globais", "metricas_configuracoes",
                 "metricas_contornos", "discrepancias_arestas", "comparacoes_pareadas")
    planimetric = {name: comparison_table(comparison, name) for name in names_12a}
    names_12b = ("inventario_modelagem", "intersecoes_previstas", "deslocamento_relevo", "metricas_deslocamento", "comparacao_modelos",
                 "diagnosticos_arestas", "diagnosticos_contornos", "diagnosticos_observacoes_originais", "diagnostico_e04",
                 "resumo_observacoes_originais", "correlacoes_descritivas")
    model = {name: relief_table(relief, name) for name in names_12b}
    check, cases = _control_review(paths, consolidation, files)
    clouds, cloud_versions = _upstream_tables(paths, catalog, files, consolidation, planimetric["configuracoes"])
    versions = b["versions"] | cloud_versions | dict(relief_12b=relief.id, control_review=check.id, observation_review_07f=review07f["round_id"])
    sources = dict(consolidation=c_ref, comparison=a_ref, relief=b_ref, files=files, manuscript_at_audit=manuscript,
                   control_review=_reference(paths, check.path),
                   reconstruction=catalog["reconstruction"]["manifest"], filtering=catalog["filtering"]["policy"])
    tables = dict(intersection=earlier, digitization=digitized, comparison=planimetric, relief=model, cloud=clouds, control_cases=cases)
    catalog_data = dict(readiness=catalog["filtering"]["readiness"], digitization=consolidation.manifest["result"]["readiness"],
                        comparison=comparison.manifest["result"]["readiness"], relief=relief.manifest["result"]["readiness"])
    return SynthesisInputs(paths, versions, sources, tables, catalog_data)


def verify_synthesis_sources(paths, sources):
    """Require current scientific choices and check all additional source hashes."""
    current = relief_catalog_entry(paths, strict=True)
    if current is None or current["products"]["manifest"] != sources["relief"]:
        raise ValueError("A síntese pertence a outra execução da etapa 12B.")
    catalog = ProductCatalog(paths.root).status()
    if (catalog["reconstruction"]["manifest"] != sources["reconstruction"]
            or catalog["filtering"]["policy"] != sources["filtering"]):
        raise ValueError("As versões de reconstrução ou filtragem foram substituídas.")
    for ref in [sources["consolidation"], sources["comparison"], sources["control_review"], *sources["files"].values()]:
        try:
            _check_reference(paths, ref)
        except FileNotFoundError:
            if ref["path"] != LEGACY_ASSIGNMENT:
                raise
            _check_reference(paths, ref | {"path": ASSIGNMENT})
    return True
