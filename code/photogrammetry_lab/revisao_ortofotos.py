"""Record the pilot and production reviews and expose only the approved orthophotos."""

import re

from .armazenamento import read_json
from .catalogo_produtos import EXPERIMENTS, ORTHOPHOTO_PRODUCTS, ProductCatalog, _check_reference, _status
from .filtragem_nuvens import _artifact
from .ortorretificacao import (
    PILOT_EXPERIMENT, PRODUCTS, STAGE, _verify_inputs, load_orthophoto, ortho_request, policy_parameters, terrain_source,
)
from .publicacao import ArticlePublisher, article_files
from .reconstrucao_telhados import identity
from .revisao_classificacao import _read_decision, _reference, _save_decision, _text
from .revisao_sfm import APPROVED

DECISIONS = {*APPROVED, "rejected"}


def run_references(paths, runs):
    return {name: _reference(paths, run.path) for name, run in sorted(runs.items())}


def _policy_pointer(paths):
    return paths.processed / STAGE / "policy_current.json"


def _policy_record(paths):
    pointer = _policy_pointer(paths)
    return _read_decision(paths, pointer, pointer.parent / "policies")


def load_policy(plan):
    """Read and verify the explicitly approved policy and pinned C01 product."""
    stored = _policy_record(plan.paths)
    if stored is None:
        return None
    policy, _ = stored
    if policy["stage"] != "10_pilot_review" or policy["decision"] not in DECISIONS:
        raise ValueError("O registro de revisão do piloto 10 é incompatível.")
    if policy["decision"] not in APPROVED:
        return None
    plan.require_ready()
    if policy["parameters"] != policy_parameters(plan):
        raise ValueError("Os parâmetros atuais divergem dos avaliados no piloto.")
    _check_reference(plan.paths, policy["report"])
    load_orthophoto(plan, PILOT_EXPERIMENT, reference=policy["pilot"])
    return policy


def collect_runs(plan, kind):
    if kind == "pilot":
        names, policy = (PILOT_EXPERIMENT,), None
    elif kind == "production":
        policy = load_policy(plan)
        if policy is None:
            return {}, {}
        names = EXPERIMENTS
    else:
        raise ValueError("Consulte ortofotos pilot ou production.")
    runs, failures = {}, {}
    for name in names:
        try:
            ref = policy["pilot"] if policy and name == PILOT_EXPERIMENT else None
            run = load_orthophoto(plan, name, reference=ref)
            if run is not None:
                runs[name] = run
            else:
                request_id = identity(ortho_request(plan, name))
                log = plan.diagnostics / "logs" / name / f"{request_id}.json"
                if log.is_file():
                    failures[name] = read_json(log)["failure"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures[name] = str(error)
    return runs, failures


def _report_at(plan, kind, report_id, runs):
    if not isinstance(report_id, str) or not re.fullmatch(r"[0-9a-f]{64}", report_id):
        raise ValueError("Informe o ID completo do relatório de revisão.")
    report = _artifact(plan.diagnostics / "reports" / kind / report_id)
    request, result = report.manifest["request"], report.manifest["result"]
    if (request["stage"] != "10_orthophoto_report" or request["kind"] != kind
            or request["grid"] != plan.grid.record() or request["runs"] != run_references(plan.paths, runs)
            or not result["seamline_diagnostics_available"] or not result["building_regions_evaluated"]):
        raise ValueError("O relatório revisado precisa reunir os produtos vigentes, edificações e costuras.")
    return report


def _products_verified(runs):
    return all(run.manifest["result"]["geotiffs_verified"] and run.manifest["result"]["grid_verified"]
               and set(PRODUCTS.values()) <= run.manifest["products"].keys() for run in runs.values())


def select_policy(plan, *, report_id, decision, reviewer, notes):
    """Persist the researcher's decision on the actual C01 pilot."""
    plan.require_ready()
    runs, failures = collect_runs(plan, "pilot")
    if decision not in DECISIONS or failures or len(runs) != 1 or not _products_verified(runs):
        raise ValueError("A revisão exige uma decisão explícita com o piloto C01 verificado.")
    report = _report_at(plan, "pilot", report_id, runs)
    _verify_inputs(plan, PILOT_EXPERIMENT)
    record = dict(
        stage="10_pilot_review", decision=decision, reviewer=_text(reviewer, "o revisor"),
        notes=_text(notes, "a fundamentação da decisão"), parameters=policy_parameters(plan),
        pilot=_reference(plan.paths, runs[PILOT_EXPERIMENT].path), report=_reference(plan.paths, report.path),
    )
    directory = plan.data / "policies"
    return _save_decision(plan.paths, directory, _policy_pointer(plan.paths), record)


def record_review(plan, *, report_id, reviewed_runs, decisions, reviewer, notes, limitations=None, refresh_catalog=True):
    """Persist the eight experimental decisions while keeping independent measurements separate."""
    plan.require_ready()
    policy = load_policy(plan)
    runs, failures = collect_runs(plan, "production")
    limitations = limitations or {}
    if (policy is None or failures or set(runs) != set(EXPERIMENTS)
            or set(reviewed_runs) != set(EXPERIMENTS) or set(decisions) != set(EXPERIMENTS)
            or not set(limitations) <= set(EXPERIMENTS) or not _products_verified(runs)):
        raise ValueError("A revisão exige as oito ortofotos da política vigente.")
    report = _report_at(plan, "production", report_id, runs)
    if report.manifest["request"]["policy_id"] != identity(policy):
        raise ValueError("O relatório de produção diverge da política vigente.")
    limitations = {name: _text(value, "a limitação ou motivo da rejeição") for name, value in limitations.items()}
    for name, run in runs.items():
        if reviewed_runs[name] != run.id or decisions[name] not in DECISIONS:
            raise ValueError(f"Informe o ID vigente e a decisão explícita de {name}.")
        if decisions[name] in {"approved_with_limitations", "rejected"} and name not in limitations:
            raise ValueError(f"Descreva a limitação ou rejeição de {name}.")
        _verify_inputs(plan, name)
    record = dict(
        stage="10_consolidated_review", policy_id=identity(policy),
        policy_current=_reference(plan.paths, _policy_pointer(plan.paths)),
        report=_reference(plan.paths, report.path), runs=run_references(plan.paths, runs),
        reviewer=_text(reviewer, "o revisor"), notes=_text(notes, "a justificativa consolidada"),
        decisions=decisions, limitations=limitations,
    )
    directory = plan.paths.reviews(STAGE)
    decision = _save_decision(plan.paths, directory, directory / "current.json", record)
    if refresh_catalog:
        ProductCatalog(plan.paths.root).refresh()
    return decision


def _current_review(paths):
    directory = paths.reviews(STAGE)
    loaded = _read_decision(paths, directory / "current.json", directory)
    policy_entry = _policy_record(paths)
    if loaded is None or policy_entry is None:
        return None
    record, path = loaded
    policy, policy_path = policy_entry
    if (record["stage"] != "10_consolidated_review" or policy["decision"] not in APPROVED
            or record["policy_current"] != _reference(paths, _policy_pointer(paths))
            or record["policy_id"] != identity(policy)):
        return None
    return record, path, policy, policy_path


def add_orthophoto_products(paths, catalog):
    """Add approved orthophotos only for the current reviewed orthophoto and MDT sets."""
    reviewed = _current_review(paths)
    if reviewed is None:
        return
    record, decision, policy, policy_path = reviewed
    report = _artifact(_check_reference(paths, record["report"]).parent)
    request = report.manifest["request"]
    if (request["stage"] != "10_orthophoto_report" or request["kind"] != "production"
            or request["runs"] != record["runs"] or request["policy_id"] != record["policy_id"]
            or set(record["decisions"]) != set(EXPERIMENTS)):
        raise ValueError("A revisão da etapa 10 diverge do relatório consolidado.")
    validated = {}
    for name in EXPERIMENTS:
        entry = catalog["experiments"][name]
        if not all(entry["products"].get(key, {}).get("available") for key in ("mdt", "mdt_validity", "mdt_support")):
            return
        reference = record["runs"][name]
        manifest = _check_reference(paths, reference)
        base = paths.processed / STAGE / name
        pointer = base / "current.json"
        current = (policy["pilot"] if name == PILOT_EXPERIMENT else
                   read_json(pointer) if pointer.is_file() else None)
        if manifest.parent.parent != base or reference != current:
            return
        run = _artifact(manifest.parent)
        scientific = run.manifest["request"]
        if (scientific["stage"] != "10_conventional_orthophoto" or scientific["experiment_id"] != name
                or scientific["method"] != policy["parameters"] or scientific["source"] != terrain_source(entry)):
            return
        validated[name] = run
    if not _products_verified(validated):
        raise ValueError("A revisão referencia GeoTIFFs pendentes de verificação.")
    for name, run in validated.items():
        approval = record["decisions"][name]
        if approval not in APPROVED:
            continue
        entry = catalog["experiments"][name]
        science = run.manifest["request"]
        manifest = record["runs"][name]
        for ref in (*science["authority"].values(), *(photo["file"] for photo in science["photographs"].values())):
            _check_reference(paths, ref)
        entry["dependencies"].update(
            ortho_manifest=manifest, ortho_report=record["report"], ortho_policy=_reference(paths, policy_path),
            ortho_policy_current=record["policy_current"], ortho_review=_reference(paths, decision),
            ortho_review_current=_reference(paths, decision.parent / "current.json"), ortho_eop=science["authority"]["eop"],
            **{f"ortho_image_{image}": photo["file"] for image, photo in science["photographs"].items()},
        )
        if name != PILOT_EXPERIMENT:
            entry["dependencies"]["ortho_current"] = _reference(paths, paths.processed / STAGE / name / "current.json")
        common = dict(stage="10", manifest=manifest, decision=_reference(paths, decision),
                      policy_id=record["policy_id"],
                      limitations=[record["limitations"][name]] if name in record["limitations"] else [])
        for product, filename in PRODUCTS.items():
            entry["products"][product] = _status(
                "technically_valid", approval, kind="file", path=paths.relative(run.directory / filename),
                stable_path=paths.relative(paths.experiments / name / filename), **run.manifest["products"][filename], **common,
            )
        individual_files = {f"{image}/ortoimagem.tif": run.manifest["products"][f"{image}/ortoimagem.tif"]
                            for image in science["photographs"]}
        entry["products"]["orthophoto_individuals"] = _status(
            "technically_valid", approval, kind="directory", path=paths.relative(run.directory),
            files=individual_files, **common,
        )


def orthophoto_status(plan):
    """Derive production readiness, leaving verification observations as their own state."""
    from .diagnosticos_ortofotos import current_report
    from .verificacao_ortofotos import check_point_progress, expected_check_point_count, point_inventory

    issues = list(plan.issues)
    policy, reviewed, report = None, None, None
    pilots, production, failures, published, observations = {}, {}, {}, set(), []
    if plan.ready:
        try:
            pilots, failures = collect_runs(plan, "pilot")
            policy = load_policy(plan)
            if policy:
                production, failures = collect_runs(plan, "production")
            visible = production or pilots
            if visible:
                report = current_report(plan, "production" if production else "pilot", visible)
                observations = point_inventory(plan, visible)
            reviewed = _current_review(plan.paths)
            if reviewed and reviewed[0]["runs"] != run_references(plan.paths, production):
                reviewed = None
            if reviewed:
                catalog = ProductCatalog(plan.paths.root)
                for name, approval in reviewed[0]["decisions"].items():
                    if approval in APPROVED:
                        for product in ORTHOPHOTO_PRODUCTS:
                            catalog.resolve(name, product)
                        published.add(name)
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(str(error))
    visible = production or pilots
    evaluated = report.manifest["result"] if report else {}
    decisions = reviewed[0]["decisions"] if reviewed else {}
    approved = sum(value in APPROVED for value in decisions.values())
    grids = bool(visible and _products_verified(visible) and all(
        run.manifest["request"]["method"]["grid"] == plan.grid.record() for run in visible.values()
    ))
    sources_verified = plan.inputs_valid and len({item["mdt_manifest"]["sha256"]
                                                  for item in plan.sources.values()}) == len(EXPERIMENTS)
    independent = sources_verified and all(run.manifest["request"]["source"] == plan.sources[name]
                                           for name, run in visible.items())
    status = dict(
        inputs_09c_valid=plan.inputs_valid, all_mdts_approved=plan.inputs_valid,
        source_images_valid=set(plan.photos) == set(plan.exterior.index) if plan.exterior is not None else False,
        fixed_camera_geometry_preserved=plan.exterior is not None,
        orthorectification_pipeline_validated=plan.pipeline_validated, pilot_completed=bool(pilots and _products_verified(pilots)),
        orthorectification_policy_selected=policy is not None, expected_experiments=len(EXPERIMENTS),
        generated_orthophotos=len(visible), generated_production=len(production), approved_orthophotos=approved,
        published_orthophotos=len(published), failed_experiments=len(failures), common_grid_verified=grids,
        source_mdts_preserved=sources_verified, all_experiments_independent=independent,
        radiometric_provenance_available=bool(visible and all(
            PRODUCTS["orthophoto_source"] in run.manifest["products"] for run in visible.values())),
        seamline_diagnostics_available=bool(evaluated.get("seamline_diagnostics_available")),
        building_regions_evaluated=bool(evaluated.get("building_regions_evaluated")),
        independent_check_points_available=any(row["status"] != "outside_domain" for row in observations),
        independent_check_points_measured=any(row["status"] == "measured" for row in observations),
    )
    status.update(check_point_progress(observations, expected=expected_check_point_count(plan, len(EXPERIMENTS))))
    status["inputs_ready_for_11"] = bool(
        len(production) == len(published) == len(EXPERIMENTS) and grids and independent
        and status["seamline_diagnostics_available"] and status["building_regions_evaluated"] and not failures and not issues
    )
    return status, failures, issues


def publish_article(plan, *, publish=False, require_reviewed_checks=False):
    """Use the central publisher after all eight orthophotos have been approved."""
    from .diagnosticos_ortofotos import orthophoto_report
    from .verificacao_ortofotos import check_point_references, point_inventory

    status, _, _ = orthophoto_status(plan)
    if not status["inputs_ready_for_11"]:
        raise ValueError("A publicação requer a revisão e liberação das oito ortofotos.")
    if require_reviewed_checks and not status["all_check_points_reviewed"]:
        raise ValueError("Conclua a revisão dos pontos de verificação antes de publicar seus resultados.")
    review = _current_review(plan.paths)
    report = orthophoto_report(plan, "production")
    if require_reviewed_checks and not report.manifest["result"]["all_check_points_reviewed"]:
        raise ValueError("O relatório de verificação possui casos pendentes.")
    publisher = ArticlePublisher(plan.paths.root)
    bundle = publisher.prepare("10", report.directory, article_files(report.manifest["products"]), manifest=report.path)
    if publish:
        def approval():
            if _current_review(plan.paths) != review or not orthophoto_status(plan)[0]["inputs_ready_for_11"]:
                return "rejected"
            if require_reviewed_checks:
                runs, failures = collect_runs(plan, "production")
                if (failures or run_references(plan.paths, runs) != report.manifest["request"]["runs"]
                        or check_point_references(plan, point_inventory(plan, runs))
                        != report.manifest["request"]["check_measurements"]):
                    raise ValueError("Os registros de verificação mudaram durante a publicação. Consolide novamente.")
            return "approved_with_limitations" if "approved_with_limitations" in review[0]["decisions"].values() else "approved"

        retired = ()
        if require_reviewed_checks and (previous := publisher.current("10")):
            retired = tuple(name for name in previous["files"].keys() - bundle.files.keys() if re.fullmatch(
                r"variables/10_orthoConfiguration[A-Za-z]+Point[A-Za-z]+(?:Delta[XY]|Distance)Metres\.tex", name,
            ))
        publisher.publish(bundle, approval_check=approval, retire=retired)
    return bundle
