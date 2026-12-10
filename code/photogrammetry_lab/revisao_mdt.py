"""Bind 09C policy, review and catalog publication to the evaluated products."""

import re

from .armazenamento import read_json
from .catalogo_produtos import EXPERIMENTS, ProductCatalog, _check_reference, _status
from .etapa_09a import PILOT_EXPERIMENTS
from .filtragem_nuvens import _artifact
from .modelos_digitais_terreno import CANDIDATES, PRODUCTS, STAGE, load_mdt, mdt_request, source_record
from .publicacao import ArticlePublisher, article_files
from .reconstrucao_telhados import identity
from .revisao_classificacao import _read_decision, _reference, _save_decision, _text
from .revisao_sfm import APPROVED


def run_references(paths, runs):
    return {f"{name}/{candidate}": _reference(paths, run.path)
            for (name, candidate), run in sorted(runs.items())}


def _policy_pointer(paths):
    return paths.processed / STAGE / "policy_current.json"


def _policy_record(paths):
    pointer = _policy_pointer(paths)
    return _read_decision(paths, pointer, pointer.parent / "policies")


def load_policy(plan):
    """Read the explicit choice and revalidate the three pinned pilot products."""
    stored = _policy_record(plan.paths)
    if stored is None:
        return None
    record, _ = stored
    plan.require_ready()
    candidate = record["candidate"]
    if (record["stage"] != "09c_policy" or candidate not in CANDIDATES
            or set(record["selected_pilots"]) != set(PILOT_EXPERIMENTS)):
        raise ValueError("A política 09C diverge dos candidatos previstos.")
    _check_reference(plan.paths, record["report"])
    for name, reference in record["selected_pilots"].items():
        load_mdt(plan, name, candidate, reference=reference)
    return record


def collect_runs(plan, kind):
    """Read only designated pilot products or the artifacts of the selected policy."""
    pinned = {}
    if kind == "pilot":
        names, candidates = PILOT_EXPERIMENTS, CANDIDATES
    elif kind == "production":
        policy = load_policy(plan)
        if policy is None:
            return {}, {}
        names, candidates, pinned = EXPERIMENTS, (policy["candidate"],), policy["selected_pilots"]
    else:
        raise ValueError("Consulte produtos pilot ou production.")
    runs, failures = {}, {}
    for name in names:
        for candidate in candidates:
            try:
                run = load_mdt(plan, name, candidate, reference=pinned.get(name))
                if run is not None:
                    runs[name, candidate] = run
                else:
                    scientific_id = identity(mdt_request(plan, name, candidate))
                    log = plan.diagnostics / "logs" / name / candidate / f"{scientific_id}.json"
                    if log.is_file():
                        failures[name, candidate] = read_json(log)["failure"]
            except (OSError, ValueError, KeyError, TypeError) as error:
                failures[name, candidate] = str(error)
    return runs, failures


def _report_at(plan, kind, report_id, runs):
    if not isinstance(report_id, str) or not re.fullmatch(r"[0-9a-f]{64}", report_id):
        raise ValueError("Informe o ID completo do relatório revisado.")
    report = _artifact(plan.diagnostics / "reports" / kind / report_id)
    request = report.manifest["request"]
    if (request["stage"] != "09c_interpolation_report" or request["kind"] != kind
            or request["runs"] != run_references(plan.paths, runs) or request["grid"] != plan.raster.record()):
        raise ValueError("O relatório revisado diverge dos produtos e da grade vigentes.")
    return report


def _scientific_products_verified(runs):
    return all(
        run.manifest["result"]["geotiff_verified"]
        and run.manifest["result"]["native_indices_verified"]
        and run.manifest["result"]["cross_validation"]["completed"]
        for run in runs.values()
    )


def select_policy(plan, *, candidate, report_id, reviewer, notes):
    """Record an explicit common policy after comparison of all six pilots."""
    plan.require_ready()
    runs, failures = collect_runs(plan, "pilot")
    if (candidate not in CANDIDATES or len(runs) != len(PILOT_EXPERIMENTS) * len(CANDIDATES)
            or failures or not _scientific_products_verified(runs)):
        raise ValueError("A escolha exige os dois candidatos avaliados nas três configurações piloto.")
    report = _report_at(plan, "pilot", report_id, runs)
    if not report.manifest["result"]["building_regions_evaluated"]:
        raise ValueError("O relatório piloto precisa incluir as cinco edificações.")
    record = dict(
        stage="09c_policy", candidate=candidate, report=_reference(plan.paths, report.path),
        selected_pilots={name: _reference(plan.paths, runs[name, candidate].path) for name in PILOT_EXPERIMENTS},
        reviewer=_text(reviewer, "o revisor"), notes=_text(notes, "a justificativa da política"),
    )
    return _save_decision(plan.paths, plan.data / "policies", _policy_pointer(plan.paths), record)


def record_review(plan, *, report_id, reviewed_runs, decisions, reviewer, notes, limitations=None,
                  refresh_catalog=True):
    """Record one explicit assessment of all eight definitive surfaces."""
    plan.require_ready()
    policy = load_policy(plan)
    runs, failures = collect_runs(plan, "production")
    limitations = limitations or {}
    if (policy is None or failures or len(runs) != len(EXPERIMENTS)
            or set(reviewed_runs) != set(EXPERIMENTS) or set(decisions) != set(EXPERIMENTS)
            or not set(limitations) <= set(EXPERIMENTS) or not _scientific_products_verified(runs)):
        raise ValueError("A revisão exige os oito MDTs avaliados da política vigente.")
    report = _report_at(plan, "production", report_id, runs)
    result = report.manifest["result"]
    if (report.manifest["request"]["policy_id"] != identity(policy)
            or not result["building_regions_evaluated"] or not result["independent_check_points_evaluated"]):
        raise ValueError("Confira a política, o suporte sob edificações e a verificação independente.")
    _check_reference(plan.paths, report.manifest["request"]["check_points"])
    limitations = {name: _text(value, "a limitação ou a causa da rejeição") for name, value in limitations.items()}
    candidate = policy["candidate"]
    for name in EXPERIMENTS:
        status = decisions[name]
        if status not in {*APPROVED, "rejected"} or reviewed_runs[name] != runs[name, candidate].id:
            raise ValueError(f"Informe o ID vigente e uma decisão explícita de {name}.")
        if status in {"approved_with_limitations", "rejected"} and name not in limitations:
            raise ValueError(f"Descreva a limitação ou rejeição de {name}.")
    record = dict(
        stage="09c_consolidated_review", policy_id=identity(policy),
        policy_current=_reference(plan.paths, _policy_pointer(plan.paths)),
        report=_reference(plan.paths, report.path), runs=run_references(plan.paths, runs),
        reviewer=_text(reviewer, "o revisor"), notes=_text(notes, "a justificativa consolidada"),
        decisions=decisions, limitations=limitations,
    )
    directory = plan.paths.reviews(STAGE)
    output = _save_decision(plan.paths, directory, directory / "current.json", record)
    if refresh_catalog:
        ProductCatalog(plan.paths.root).refresh()
    return output


def _current_review(paths):
    directory = paths.reviews(STAGE)
    stored = _read_decision(paths, directory / "current.json", directory)
    if stored is None or not _policy_pointer(paths).is_file():
        return None
    record, path = stored
    if (record["stage"] != "09c_consolidated_review"
            or record["policy_current"] != _reference(paths, _policy_pointer(paths))):
        return None
    policy, policy_path = _policy_record(paths)
    if record["policy_id"] != identity(policy):
        return None
    return record, path, policy, policy_path


def add_mdt_products(paths, catalog):
    """Materialize only MDTs in the current review, bound to the cataloged 09B sources."""
    context = _current_review(paths)
    if context is None:
        return
    record, decision, policy, policy_path = context
    report_path = _check_reference(paths, record["report"])
    report = _artifact(report_path.parent)
    request = report.manifest["request"]
    if (request["kind"] != "production" or request["policy_id"] != record["policy_id"]
            or request["runs"] != record["runs"] or set(record["decisions"]) != set(EXPERIMENTS)):
        raise ValueError("A revisão dos MDTs diverge da avaliação consolidada.")
    _check_reference(paths, request["check_points"])
    candidate = policy["candidate"]
    products = {}
    for name in EXPERIMENTS:
        entry = catalog["experiments"][name]
        ground = entry["products"].get("ground_classification")
        if not ground or not ground["available"]:
            return
        manifest = record["runs"][f"{name}/{candidate}"]
        path = _check_reference(paths, manifest)
        base = paths.processed / STAGE / name / candidate
        pinned = name in policy["selected_pilots"]
        pointer = base / "current.json"
        current = policy["selected_pilots"][name] if pinned else (
            read_json(pointer) if pointer.is_file() else None
        )
        if path.parent.parent != base or manifest != current:
            return
        run = _artifact(path.parent)
        evidence = run.manifest["request"]
        characterization = entry["dependencies"]["classification_characterization_manifest"]
        if (evidence["stage"] != "09c_terrain_interpolation" or evidence["candidate"] != candidate
                or evidence["experiment_id"] != name or evidence["grid"] != request["grid"]
                or evidence["source"] != source_record(entry, characterization)):
            return
        products[name] = run, manifest, None if pinned else pointer
    if not _scientific_products_verified({name: item[0] for name, item in products.items()}):
        raise ValueError("A revisão referencia MDTs com verificações pendentes.")
    for name, (run, manifest, pointer) in products.items():
        approval = record["decisions"][name]
        if approval not in APPROVED:
            continue
        entry = catalog["experiments"][name]
        entry["dependencies"].update(
            mdt_manifest=manifest, mdt_report=record["report"], mdt_review=_reference(paths, decision),
            mdt_review_current=_reference(paths, decision.parent / "current.json"),
            mdt_policy=_reference(paths, policy_path), mdt_policy_current=record["policy_current"],
            mdt_check_points=request["check_points"],
        )
        if pointer is not None:
            entry["dependencies"]["mdt_run_current"] = _reference(paths, pointer)
        for product, filename in PRODUCTS.items():
            entry["products"][product] = _status(
                "technically_valid", approval, stage="09C", kind="file",
                manifest=manifest, decision=_reference(paths, decision), policy_id=record["policy_id"],
                path=paths.relative(run.directory / filename), **run.manifest["products"][filename],
                stable_path=paths.relative(paths.experiments / name / filename),
                limitations=[record["limitations"][name]] if name in record["limitations"] else [],
            )


def mdt_status(plan):
    """Report scientific readiness separately from execution and explicit approval."""
    from .diagnosticos_mdt import current_report

    issues = list(plan.issues)
    policy, production, pilots, failures = None, {}, {}, {}
    pilot_report, report, review, published = None, None, None, set()
    if plan.ready:
        pilots, pilot_failures = collect_runs(plan, "pilot")
        try:
            pilot_report = current_report(plan, "pilot", pilots)
            policy = load_policy(plan)
            production, failures = collect_runs(plan, "production") if policy else ({}, pilot_failures)
            report = current_report(plan, "production", production) if production else None
            context = _current_review(plan.paths)
            if context and context[0]["runs"] == run_references(plan.paths, production):
                review = context[0]
                catalog = ProductCatalog(plan.paths.root)
                for name, decision in review["decisions"].items():
                    if decision in APPROVED:
                        for product in PRODUCTS:
                            catalog.resolve(name, product)
                        published.add(name)
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(str(error))
    all_produced = len(production) == len(EXPERIMENTS)
    reviewed = review["decisions"] if review else {}
    approved = {name for name, decision in reviewed.items() if decision in APPROVED}
    present = production or pilots
    evaluated = report.manifest["result"] if report else {}
    support = bool(present and all(set(PRODUCTS.values()) <= run.manifest["products"].keys()
                                   for run in present.values()))
    grid = bool(present and all(run.manifest["result"]["geotiff_verified"]
                               and run.manifest["request"]["grid"] == plan.raster.record()
                               for run in present.values()))
    cv = bool(present and all(run.manifest["result"]["cross_validation"]["completed"] for run in present.values()))
    independent = plan.inputs_valid and len({item["cloud"]["sha256"] for item in plan.sources.values()}) == len(EXPERIMENTS)
    readiness = dict(
        inputs_09b_valid=plan.inputs_valid, all_ground_classifications_approved=plan.inputs_valid,
        interpolation_dependencies_available="rasterio" in plan.dependencies,
        interpolation_pipeline_validated=plan.pipeline_validated,
        pilot_analysis_completed=(len(pilots) == len(PILOT_EXPERIMENTS) * len(CANDIDATES)
                                  and _scientific_products_verified(pilots)),
        mdt_policy_selected=policy is not None, expected_experiments=len(EXPERIMENTS),
        generated_pilots=len(pilots), generated_mdts=len(production), approved_mdts=len(approved),
        published_mdts=len(published), failed_experiments=len({name for name, _ in failures}),
        common_grid_verified=grid, source_clouds_preserved=plan.terrain.ready,
        ground_classifications_preserved=plan.inputs_valid, all_experiments_independent=independent,
        spatial_cross_validation_completed=cv,
        independent_check_points_evaluated=bool(evaluated.get("independent_check_points_evaluated")),
        building_regions_evaluated=bool(evaluated.get("building_regions_evaluated") or (
            policy is None and pilot_report and pilot_report.manifest["result"]["building_regions_evaluated"]
        )),
        support_products_available=support,
    )
    readiness["inputs_ready_for_10"] = bool(
        all_produced and grid and cv and support and independent and len(published) == len(EXPERIMENTS)
        and readiness["independent_check_points_evaluated"] and readiness["building_regions_evaluated"]
        and not failures and not issues
    )
    return readiness, failures, issues


def publish_article(plan, *, publish=False):
    """Prepare or publish the reviewed production figures and LaTeX variables."""
    readiness, _, _ = mdt_status(plan)
    if not readiness["inputs_ready_for_10"]:
        raise ValueError("A publicação do artigo exige os oito MDTs avaliados e aprovados.")
    record, path, _, _ = _current_review(plan.paths)
    report = _artifact(_check_reference(plan.paths, record["report"]).parent)
    publisher = ArticlePublisher(plan.paths.root)
    candidate = publisher.prepare("09c", report.directory, article_files(report.manifest["products"]), manifest=report.path)
    if publish:
        def approval():
            current = _current_review(plan.paths)
            if current is None or current[:2] != (record, path) or not mdt_status(plan)[0]["inputs_ready_for_10"]:
                return "rejected"
            return "approved_with_limitations" if "approved_with_limitations" in record["decisions"].values() else "approved"

        publisher.publish(candidate, approval_check=approval)
    return candidate
