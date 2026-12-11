"""Locate and verify the scientific products published for C01–C08."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import filtragem_nuvens as filtering
from . import produtos_filtragem as masks
from . import reconstrucoes_experimentais as experiments
from .armazenamento import file_record, json_text, locked_update, read_json
from .paths import ProjectPaths
from .publicacao import AmbiguousPublication, published_matches
from .revisao_sfm import APPROVED

STAGE = Path("08_sfm")
MDT_LINKS = {"mdt": "mdt.tif", "mdt_support": "mdt_support.tif", "mdt_validity": "mdt_validity.tif"}
ORTHOPHOTO_LINKS = {
    "orthophoto": "ortofoto.tif", "orthophoto_source": "ortofoto_source.tif",
    "orthophoto_angle": "ortofoto_angle.tif", "orthophoto_validity": "ortofoto_validity.tif",
    "orthophoto_view_count": "ortofoto_view_count.tif",
}
ORTHOPHOTO_PRODUCTS = set(ORTHOPHOTO_LINKS) | {"orthophoto_individuals"}
LINKS = {"sparse": "sparse.ply", "dense": "dense.ply", "keep": "keep.bits", "ground_seeds": "ground_seeds.csv",
         "ground_seed_regions": "ground_seed_regions.json", "ground_classification": "ground_classification.npy",
         **MDT_LINKS, **ORTHOPHOTO_LINKS}
EXPERIMENTS = filtering.EXPECTED
SCHEMA = 1
GROUND_PRODUCTS = {"ground_seeds", "ground_seed_regions", "ground_seed_support"}
CLASSIFICATION_PRODUCTS = {"ground_classification", "ground_classification_support"}
GROUND_REVIEWS = Path("diagnostics/09_mdt/characterization/reviews")


def _status(technical, approval, **fields):
    return dict(technical_state=technical, approval_state=approval,
                available=approval in APPROVED and technical == "technically_valid", **fields)


def _check_reference(paths, entry):
    path = paths.path(entry["path"], strict=True)
    if (Path(entry["path"]).is_absolute() or path.is_symlink() or not path.is_file()
            or file_record(path) != {key: entry[key] for key in ("bytes", "sha256")}):
        raise ValueError(f"Produto ausente, alterado ou fora da publicação: {path}")
    return path


def _decision_watch(paths, references):
    folders = {paths.path(ref["path"]).parent for ref in references}
    return {paths.relative(directory): sorted(path.name for path in directory.glob("*.json"))
            for directory in sorted(folders)}


def _verify_workspace(paths, directory, entries):
    for name, reference in entries.items():
        link = paths.path(directory / name, strict=True)
        source = paths.path(reference["path"], strict=True)
        if not link.is_symlink() or link.readlink().is_absolute() or link.resolve() != source.resolve():
            raise ValueError(f"Entrada OpenMVS incompatível: {link}")


def _workspace(paths, directory, native_inputs, manifest_products, scene_table):
    if not scene_table:
        return {}
    table = _check_reference(paths, scene_table)
    with table.open(newline="", encoding="utf-8") as stream:
        rows = tuple(csv.DictReader(stream))
    names = {row["path"] for row in rows}
    if not names or names != {name for name in native_inputs if name.startswith("workspace/images/")}:
        raise ValueError(f"O arquivo OpenMVS referencia outra seleção de imagens: {table}")
    entries = {name: dict(path=ref["source"], bytes=ref["bytes"], sha256=ref["sha256"])
               for name, ref in native_inputs.items() if name.startswith("workspace/")}
    _verify_workspace(paths, directory, entries)
    for ref in entries.values():
        key = ref["path"]
        if manifest_products.get(key) != {k: ref[k] for k in ("bytes", "sha256")}:
            raise ValueError(f"Entrada de cena divergente da publicação 08C: {key}")
    return entries


def _catalog_data(paths, *, include_ground_seeds=True):
    """Derive metadata and expose only the contents of verified scientific records."""
    root = paths.root
    publication = experiments.select_consolidation(root)
    record = dict(schema=SCHEMA, reconstruction={"state": "not_produced"}, filtering={"state": "not_produced"},
                  experiments={}, diagnostics={})
    if include_ground_seeds:
        _add_digitization(paths, record)
        _add_planimetric(paths, record)
        _add_relief(paths, record)
        _add_synthesis(paths, record)
    if publication is None:
        return record | {"experiments": {name: {"products": {}, "state": "not_produced"} for name in EXPERIMENTS},
                         "diagnostics": _diagnostics(paths)}

    manifest = publication.manifest
    request, readiness = manifest["request"], manifest["readiness"]
    verified = {name: _check_reference(paths, ref) for name, ref in
                (request["planning_sources"] | request["policy_sources"]).items()}
    g_reference = experiments._reference(root, publication.directory / experiments.MANIFEST)
    record["reconstruction"] = dict(
        state="approved" if readiness["inputs_ready_for_08h"] else "produced",
        manifest=g_reference, readiness=readiness, article_published=published_matches(paths, manifest["products"]),
        historical=[dict(execution_id=path.parent.name, path=paths.relative(path), state="historical",
                         completed_experiments=read_json(path)["readiness"]["completed_experiments"])
                    for path in experiments.consolidation_paths(root) if path.parent != publication.directory],
    )
    plan = None
    policy = inspection = None
    filter_rows = {}
    runs, decisions = {}, {}
    prepared = verified["08c_preparation_manifest.json"]
    if readiness["inputs_ready_for_08h"]:
        plan = filtering.plan_filtering(root, execution_08g=publication.directory.name, cell_metres=request["cell_metres"])
        policy, inspection = _filtering_selection(plan)
        pilot = filtering._load_reference(plan, policy["pilot"]) if policy else None
        states, runs, decisions, failures = filtering._production_states(
            plan, policy, inspection=inspection, strict=True,
        )
        filter_rows = {row["experiment_id"]: row for row in states.to_dict("records")}
        current_inspection = (inspection if inspection and filtering._inspection_matches(
            plan, inspection, runs, decisions
        ) else None)
        record["filtering"] = dict(
            state="produced" if policy else "not_produced",
            policy=experiments._reference(root, plan.base / "policies" / f"{policy['policy_id']}.json") if policy else None,
            policy_id=policy["policy_id"] if policy else None, rule=policy["rule"] if policy else None,
            inspection=filtering._artifact_reference(plan, current_inspection) if current_inspection else None,
            readiness=filtering._readiness(plan, policy, states, pilot), failures=failures,
            article_published=bool(current_inspection and published_matches(paths, current_inspection.manifest["products"])),
            historical=[dict(execution_id=path.parent.name, path=paths.relative(path), state="historical")
                        for path in filtering.inspection_paths(plan)
                        if not current_inspection or path != current_inspection.path],
        )
        if record["filtering"]["readiness"]["inputs_ready_for_09"]:
            record["filtering"]["state"] = "approved"

    figures = _diagnostics(paths, publication=publication, prepared=prepared, inspection=inspection,
                          plan=plan, policy=policy)
    status = {row["experiment_id"]: row for row in request["status"]}
    inventory = publication.table("experiment_inventory")
    if set(inventory.experiment_id) != set(status) or set(status) != set(EXPERIMENTS):
        raise ValueError("O inventário 08G deve enumerar C01–C08.")
    for row in inventory.sort_values("experiment_id").itertuples():
        name = row.experiment_id
        configuration = dict(configuration_id=row.configuration_id, images=row.images.split(),
                             selection_status=row.selection_status)
        refs = request["publications"].get(name, {})
        dense_source = plan.sources[name] if plan else None
        if plan is None and status[name]["experiment_completed"]:
            dense_source = filtering._source_08g(
                root, row, status[name], refs, request["policy_sources"],
                manifest["resolution_policy"]["policy_id"], publication.table("product_inventory"),
            )
        products, authority, watch = _reconstructions(paths, status[name], refs, dense_source, prepared)
        run, decision = runs.get(name), decisions.get(name)
        products.update(_filtered_products(paths, plan, policy, filter_rows.get(name, {}), run, decision, dense_source))
        if run:
            authority["filtering_run"] = filtering._artifact_reference(plan, run)
        if decision:
            authority["filtering_decision"] = decision["reference"]
            watch.update(_decision_watch(paths, [decision["reference"]]))
        _experiment_diagnostics(paths, figures, name, refs, run, decision)
        record["experiments"][name] = dict(
            state=status[name].get("state", "completed" if dense_source else "pending"),
            configuration=configuration, products=products,
            dependencies=(dict(reconstruction=g_reference) | request["planning_sources"] | request["policy_sources"]
                          | authority | ({"filtering_policy": record["filtering"]["policy"]} if run else {})),
            decisions=watch,
            diagnostics=[name_ for name_ in sorted(figures) if name in Path(name_).parts or Path(name_).stem == name],
            historical=_historical_runs(paths, name, authority, run, policy),
        )
    record["diagnostics"] = dict(sorted(figures.items()))
    if include_ground_seeds and (paths.processed / "09_mdt/characterization").is_dir():
        from .sementes_terreno import add_ground_products

        add_ground_products(paths, record)
    if include_ground_seeds and (paths.processed / "09_mdt/classification").is_dir():
        from .revisao_classificacao import add_classification_products

        add_classification_products(paths, record)
    if include_ground_seeds and (paths.reviews("09_mdt/interpolation") / "current.json").is_file():
        from .revisao_mdt import add_mdt_products

        add_mdt_products(paths, record)
    if include_ground_seeds and (paths.reviews("10_ortofotos") / "current.json").is_file():
        from .revisao_ortofotos import add_orthophoto_products

        add_orthophoto_products(paths, record)
    return record


def _filtering_selection(plan):
    inspection = filtering.select_inspection(plan)
    if inspection:
        return filtering.load_policy(plan, inspection.manifest["request"]["policy_id"]), inspection
    candidates = [path for path in sorted((plan.base / "policies").glob("*.json"))
                  if read_json(path)["publication"] == plan.publication]
    if len(candidates) > 1:
        raise AmbiguousPublication("Políticas 08H aprovadas sem inspeção que determine a vigente: "
                                   + ", ".join(path.stem for path in candidates))
    return (filtering.load_policy(plan, candidates[0].stem), None) if candidates else (None, None)


def _reconstructions(paths, state, refs, dense_source, preparation_path):
    products, authority, watch = {}, {}, {}
    name = state["experiment_id"]
    for key, approved in (("sparse", state.get("sparse_approved", dense_source is not None)),
                          ("dense", dense_source is not None)):
        technical = state.get(f"{key}_valid", approved)
        phase = state.get("state", "pending")
        unavailable = ("technically_valid" if technical else "running" if phase == f"{key}_running"
                       else "invalid" if phase == "failed" else "produced" if key in refs else "not_produced")
        products[key] = _status(unavailable, "rejected" if state.get(f"{key}_visual_status") == "rejected"
                                else "awaiting_review" if technical else "not_reviewed")
        if not approved:
            continue
        entry = refs["sparse"] if key == "sparse" else refs["native"]
        manifest_path = _check_reference(paths, entry)
        manifest = read_json(manifest_path)
        approval = refs.get(f"{key}_visual")
        if key == "sparse":
            if approval:
                status = filtering._current_approval(
                    {"sparse": manifest_path, "sparse_visual": _check_reference(paths, approval)},
                    {"sparse": manifest}, "sparse",
                )
            elif manifest.get("visual_approval_recorded") and manifest.get("inputs_ready_for_08e"):
                status = "approved"
            else:
                raise ValueError(f"Reconstrução esparsa sem aprovação vinculada: {name}")
            path = "pointcloud/sparse.ply"
            limitations = ["Exportação float32 para visualização. O modelo COLMAP mantém a geometria original."]
        else:
            status, path = dense_source["dense_visual_status"], Path(dense_source["path"]).name
            limitations = ["Nuvem OpenMVS original, com a ordem e os atributos do PLY."]
        if approval:
            notes = read_json(_check_reference(paths, approval)).get("notes")
            if notes:
                limitations.append(notes)
            authority[f"{key}_decision"] = approval
            watch.update(_decision_watch(paths, [approval]))
        if key == "dense" and dense_source["adopted_08f"]:
            frozen = manifest_path.parent / "analysis" / dense_source["dense_analysis_id"] / "review/production"
            if frozen.is_dir():
                watch[paths.relative(frozen)] = sorted(path.name for path in frozen.glob("*.json"))
        authority[key] = entry
        expected = manifest.get("products", {}).get(path)
        if expected is not None:
            product = _check_reference(paths, {"path": paths.relative(manifest_path.parent / path)} | expected)
            stable = paths.experiments / name / LINKS[key]
            products[key] = _status(
                "technically_valid", status, stage="08D" if key == "sparse" else "08G", kind="file",
                path=paths.relative(product), stable_path=paths.relative(stable), **expected,
                execution_id=manifest["execution_id"], analysis_id=dense_source["dense_analysis_id"] if key == "dense" else None,
                policy_id=dense_source["reconstruction_policy_id"] if dense_source else None,
                review_id=dense_source["dense_review_id"] if key == "dense" else manifest["review_id"],
                limitations=limitations, point_count=(dense_source["point_count"] if key == "dense"
                                                       else manifest.get("statistics", {}).get("points")),
                decision=approval, manifest=entry,
            )
    if products["sparse"]["available"]:
        _models(paths, refs, preparation_path, products, authority, dense_source)
    return products, authority, watch


def _models(paths, refs, preparation_path, products, authority, dense_source):
    sparse_path = paths.path(refs["sparse"]["path"], strict=True)
    sparse = read_json(sparse_path)
    preparation = read_json(preparation_path)
    status = products["sparse"]["approval_state"]

    def collection(key, stage, directory, records, *, approval=status, files=None):
        if not records:
            return
        for name, reference in records.items():
            _check_reference(paths, dict(path=paths.relative(directory / name), **reference))
        products[key] = _status("technically_valid", approval, stage=stage, kind="directory",
                                path=paths.relative(directory), files=records, bytes=sum(r["bytes"] for r in records.values()),
                                **(files or {}))

    for key, subdir in (("colmap_model", "sparse_model"), ("known_cameras", "known_model")):
        prefix = subdir + "/"
        entries = {n.removeprefix(prefix): r for n, r in sparse["products"].items() if n.startswith(prefix)}
        collection(key, "08D", sparse_path.parent / subdir, entries, files={"manifest": refs["sparse"]})
    workspace_entries = {}
    for key, folder, photo_key in (("prepared_images", "images", "image_path"), ("image_masks", "masks", "mask_path")):
        directory = preparation_path.parent / folder
        entries = {}
        for photo in sparse.get("photos", []):
            physical = paths.path(photo[photo_key], strict=True)
            relative = physical.relative_to(preparation_path.parent).as_posix()
            expected = preparation["products"][relative]
            if photo[photo_key.replace("_path", "_sha256")] != expected["sha256"] or physical.parent != directory:
                raise ValueError(f"Entrada de imagem COLMAP divergente da 08C: {physical}")
            entries[physical.name] = expected
            workspace_entries[paths.relative(physical)] = expected
        collection(key, "08C", directory, entries)
    if dense_source is None:
        return
    dense_status = dense_source["dense_visual_status"]
    dense_ref = refs["dense"]
    authority.update({key: refs[key] for key in ("conversion", "dense", "native")})
    native_path = paths.path(refs["native"]["path"], strict=True)
    native = read_json(native_path)
    for key, manifest_stage, artifact_name, table_name, table_ref in (
        ("openmvs_scene", "conversion", "scene.mvs", "validation/scene/scene_images.csv", refs["conversion"]),
        ("openmvs_dense_scene", "native", "scene_dense.mvs", "scene_readback/scene_images.csv", dense_ref),
    ):
        manifest_path = paths.path(refs[manifest_stage]["path"], strict=True)
        data = read_json(manifest_path)
        if artifact_name not in data.get("products", {}):
            continue
        tables = paths.path(table_ref["path"], strict=True).parent
        table = read_json(paths.path(table_ref["path"], strict=True))["products"].get(table_name)
        verified = _workspace(paths, manifest_path.parent, native["inputs"], workspace_entries,
                              dict(path=paths.relative(tables / table_name), **table) if table else None)
        expected = data["products"][artifact_name]
        path = _check_reference(paths, dict(path=paths.relative(manifest_path.parent / artifact_name), **expected))
        products[key] = _status("technically_valid", dense_status, stage="08E" if manifest_stage == "conversion" else "08F",
                                kind="file", path=paths.relative(path), work_directory=paths.relative(path.parent),
                                workspace=verified, manifest=refs[manifest_stage], **expected)
    depth = {n: r for n, r in native["products"].items() if n.startswith("depth") and n.endswith(".dmap")}
    collection("depth_maps", "08F", native_path.parent, depth, approval=dense_status, files={"manifest": refs["native"]})


def _filtered_products(paths, plan, policy, state, run, decision, source):
    status = state.get("filtering_visual_status", "pending")
    technical = ("technically_valid" if state.get("filter_mask_valid") else "invalid" if state.get("state") == "failed"
                 else "running" if state.get("state") == "running" else "not_produced")
    approval = status if status != "pending" else "awaiting_review" if run else "not_reviewed"
    record = _status(technical, approval, stage="08H")
    result = {key: dict(record) for key in ("keep", "filter_mask", "filtered")}
    result["filtered_ply"] = _status("not_produced", "not_reviewed", stage="08H", kind="file")
    if not record["available"]:
        if run:
            for product in result.values():
                product.update(execution_id=run.id, review_id=run.review_id, manifest=filtering._artifact_reference(plan, run))
        return result
    mask = run.manifest["result"]["mask"]
    home = paths.experiments / source["experiment_id"]
    evidence = dict(
        execution_id=run.id, review_id=run.review_id, policy_id=policy["policy_id"], analysis_id=run.id,
        manifest=filtering._artifact_reference(plan, run), decision=decision["reference"], limitations=[decision["notes"]],
        dense_sha256=source["sha256"], point_count=mask["point_count"], kept=mask["kept"],
    )
    result["keep"] = record | evidence | dict(
        kind="file", path=paths.relative(run.directory / masks.MASK_NAME), stable_path=paths.relative(home / "keep.bits"),
        bytes=mask["bytes"], sha256=mask["sha256"],
    )
    result["filter_mask"] = record | evidence | dict(
        kind="metadata", stable_path=paths.relative(home / "filter_mask.json"), mask=mask,
    )
    result["filtered"] = record | evidence | dict(kind="logical", inputs=["dense", "filter_mask", "keep"])
    exports = []
    base = plan.base / "exports" / source["experiment_id"]
    for path in sorted(base.glob(f"*/{filtering.MANIFEST}")):
        manifest = read_json(path)
        if manifest["request"] == dict(stage="export", run=evidence["manifest"], selection="kept.ply"):
            exports.append(filtering._artifact(path.parent))
    if len(exports) > 1:
        raise AmbiguousPublication(f"Exportações filtradas concorrentes: {source['experiment_id']}")
    if exports:
        export = exports[0]
        product = export.directory / "kept.ply"
        result["filtered_ply"] = record | evidence | dict(kind="file", path=paths.relative(product),
                                                         **export.manifest["products"]["kept.ply"])
    return result


def _historical_runs(paths, name, authority, run, policy):
    bases = ((paths.processed / STAGE / "sparse" / name, experiments.d.MANIFEST, "sparse"),
             (paths.processed / STAGE / "openmvs" / name, experiments.e.MANIFEST, "conversion"),
             (paths.processed / STAGE / "dense" / name, experiments.f.PROCESS_MANIFEST, "native"))
    history = []
    for base, manifest, key in bases:
        for file in sorted(base.glob(f"*/{manifest}")):
            path = paths.relative(file)
            if path != authority.get(key, {}).get("path"):
                history.append(dict(state="historical", kind=key, execution_id=file.parent.name, path=path))
    if policy:
        base = paths.processed / STAGE / "filtering/production" / policy["policy_id"] / name
        for file in sorted(base.glob(f"*/{filtering.MANIFEST}")):
            if not run or file != run.path:
                history.append(dict(state="historical", kind="filtering", execution_id=file.parent.name,
                                    path=paths.relative(file)))
    return history


def _diagnostic_link(paths, links, target, source):
    target = paths.diagnostics / target
    if source.exists() and source != target:
        links[target.relative_to(paths.root).as_posix()] = paths.relative(paths.path(source, strict=True))


def _diagnostics(paths, *, publication=None, prepared=None, inspection=None, plan=None, policy=None):
    links = {}
    camera = paths.processed / STAGE / "camera"
    camera_manifest = camera / "08b_camera_manifest.json"
    camera_products = read_json(camera_manifest)["products"] if camera_manifest.is_file() else {}
    environment = paths.diagnostic_stage(STAGE / "environment") / "audit"
    if not (environment / "08a_environment_manifest.json").is_file():
        environment = paths.processed / STAGE / "environment"
    for stage, groups in {
        "environment": {"tables": ("08a_hardware_inventory.csv", "08a_software_inventory.csv"),
                        "logs": ("08a_backend_diagnostics.json", "08a_densifypointcloud_help.txt",
                                 "08a_interfacecolmap_help.txt")},
        "camera": {"tables": ("08b_validation_checks.csv", "08b_projection_summary.csv", "08b_interoperability_diagnostics.json"),
                   "logs": ("08b_pycolmap_api_diagnostics.csv",)},
    }.items():
        for group, names in groups.items():
            for name in names:
                if stage == "camera":
                    candidates = [path for path in camera_products if Path(path).name == name]
                    if len(candidates) != 1:
                        continue
                    source = paths.path(candidates[0], strict=True)
                    if file_record(source)["sha256"] != camera_products[candidates[0]]:
                        raise ValueError(f"Diagnóstico 08B alterado: {source}")
                else:
                    source = environment / name
                _diagnostic_link(paths, links, STAGE / stage / group / name, source)
    reviews = Path("07_revisao_observacoes")
    for suffix in ("review_queue.csv", "observation_diagnostics.csv", "reference_vertex_diagnostics.csv",
                   "numerical_failures_diagnostics.csv", "held_out_predictions.csv"):
        file = "07f_" + suffix
        _diagnostic_link(paths, links, reviews / "tables" / file, paths.observation_reviews / file)
    for suffix in ("review_config.json", "review_history.json", "review_state.json"):
        file = "07f_" + suffix
        _diagnostic_link(paths, links, reviews / "reviews" / file, paths.observation_reviews / file)
    if prepared:
        _diagnostic_link(paths, links, STAGE / "preparation/figures", prepared.parent / "figures")
        for name in ("08c_projection_diagnostics.csv", "08c_coverage_diagnostics.csv", "08c_mask_diagnostics.csv"):
            _diagnostic_link(paths, links, STAGE / "preparation/tables" / name, prepared.parent / name)
    if publication:
        _diagnostic_link(paths, links, STAGE / "experiments/figures", publication.directory / "figures")
        for name in ("execution_status", "sparse_summary", "dense_summary", "coverage_summary", "failures", "resource_summary"):
            file = f"08g_{name}.csv"
            _diagnostic_link(paths, links, STAGE / "experiments/tables" / file, publication.directory / file)
    if inspection:
        _diagnostic_link(paths, links, STAGE / "filtering/figures/summary", inspection.directory / "figures")
        for name in ("execution_status", "filtering_summary", "building_coverage", "resource_summary", "failures"):
            _diagnostic_link(paths, links, STAGE / "filtering/tables" / f"{name}.csv", inspection.directory / f"{name}.csv")
    if policy:
        pilot = filtering._load_reference(plan, policy["pilot"])
        review = filtering._load_reference(plan, policy["review"])
        _diagnostic_link(paths, links, STAGE / "filtering/figures/sensitivity", pilot.directory / "figures")
        _diagnostic_link(paths, links, STAGE / "filtering/figures/pilot_review", review.directory / "figures")
        _diagnostic_link(paths, links, STAGE / "filtering/tables/pilot_candidates.csv", pilot.directory / "filter_candidates.csv")
    return links


def _experiment_diagnostics(paths, links, name, refs, run, decision):
    for stage, key in (("sparse", "sparse"), ("openmvs", "conversion"), ("dense", "dense")):
        if key not in refs:
            continue
        directory = paths.path(refs[key]["path"]).parent
        for folder, destination in (("figures", "figures"), ("diagnostics", "tables"), ("logs", "logs")):
            _diagnostic_link(paths, links, STAGE / stage / name / destination, directory / folder)
    if run:
        base = STAGE / "filtering"
        _diagnostic_link(paths, links, base / "figures" / name, run.directory / "figures")
        _diagnostic_link(paths, links, base / "tables" / name / "coverage.csv", run.directory / "coverage.csv")
    if decision:
        _diagnostic_link(paths, links, STAGE / "filtering/reviews" / f"{name}.json", paths.path(decision["reference"]["path"]))


def _add_digitization(paths, record):
    from .consolidacao_digitalizacao import digitization_catalog_entry

    entry = digitization_catalog_entry(paths)
    if entry is None:
        record.pop("digitization", None)
    else:
        record["digitization"] = entry


def _digitization_links(paths, record):
    folder = paths.results / "11_digitalizacao"
    return {paths.relative(folder / Path(ref["path"]).name): ref["path"]
            for ref in record.get("digitization", {}).get("products", {}).values()}


def _add_planimetric(paths, record):
    from .comparacao_planimetrica import planimetric_catalog_entry

    entry = planimetric_catalog_entry(paths)
    if entry is None:
        record.pop("planimetric_comparison", None)
    else:
        record["planimetric_comparison"] = entry


def _planimetric_links(paths, record):
    folder = paths.results / "12_comparacao"
    return {paths.relative(folder / Path(ref["path"]).name): ref["path"]
            for ref in record.get("planimetric_comparison", {}).get("products", {}).values()}


def _add_relief(paths, record):
    from .deslocamento_relevo import relief_catalog_entry

    entry = relief_catalog_entry(paths)
    if entry is None:
        record.pop("relief_displacement", None)
    else:
        record["relief_displacement"] = entry


def _relief_links(paths, record):
    folder = paths.results / "12_comparacao" / "relief"
    return {paths.relative(folder / Path(ref["path"]).name): ref["path"]
            for ref in record.get("relief_displacement", {}).get("products", {}).values()}


def _add_synthesis(paths, record):
    from .sintese_resultados import synthesis_catalog_entry

    entry = synthesis_catalog_entry(paths)
    if entry is None:
        record.pop("scientific_synthesis", None)
    else:
        record["scientific_synthesis"] = entry


def _synthesis_links(paths, record):
    folder = paths.results / "12_comparacao" / "synthesis"
    return {paths.relative(folder / Path(ref["path"]).name): ref["path"]
            for ref in record.get("scientific_synthesis", {}).get("products", {}).values()}


def _catalog_entries(paths, record):
    links = dict(record["diagnostics"])
    if any(not (paths.root / name).is_relative_to(paths.diagnostics) for name in links):
        raise ValueError("O catálogo contém um destino de diagnóstico inválido.")
    links.update(_digitization_links(paths, record))
    links.update(_planimetric_links(paths, record))
    links.update(_relief_links(paths, record))
    links.update(_synthesis_links(paths, record))
    snippets = {}
    for name, experiment in record["experiments"].items():
        if name not in EXPERIMENTS:
            raise ValueError(f"Configuração do catálogo inválida: {name}")
        directory = paths.experiments / name
        available = {key: entry for key, entry in experiment["products"].items() if entry["available"]}
        for key in LINKS.keys() & available.keys():
            entry = available[key]
            stable = paths.relative(directory / LINKS[key])
            if entry["stable_path"] != stable:
                raise ValueError(f"Destino de produto inválido: {entry['stable_path']}")
            links[stable] = entry["path"]
        if available:
            snippets[paths.relative(directory / "manifest.json")] = experiment
        if "filter_mask" in available:
            entry = available["filter_mask"]
            stable = paths.relative(directory / "filter_mask.json")
            if entry["stable_path"] != stable:
                raise ValueError(f"Destino de máscara inválido: {entry['stable_path']}")
            snippets[stable] = entry["mask"]
    return dict(sorted(links.items())), dict(sorted(snippets.items()))


def _upstream_experiment(experiment):
    downstream = GROUND_PRODUCTS | CLASSIFICATION_PRODUCTS | MDT_LINKS.keys() | ORTHOPHOTO_PRODUCTS
    upstream = experiment | {"products": {key: value for key, value in experiment["products"].items()
                                          if key not in downstream}}
    if "dependencies" in experiment:
        upstream["dependencies"] = {key: ref for key, ref in experiment["dependencies"].items()
                                    if not key.startswith(("terrain_", "classification_", "mdt_", "ortho_"))}
    if "decisions" in experiment:
        upstream["decisions"] = {key: ref for key, ref in experiment["decisions"].items()
                                 if not Path(key).is_relative_to(GROUND_REVIEWS)}
    return upstream


class ProductCatalog:
    """Read the derived inventory and resolve products or their native workspaces."""

    def __init__(self, root=None):
        self.paths = ProjectPaths(root)

    def status(self):
        path = self.paths.path(self.paths.catalog, strict=True)
        if path.is_symlink():
            raise ValueError(f"O catálogo precisa ser um arquivo físico: {path}")
        record = read_json(path)
        if record.get("schema") != SCHEMA:
            raise ValueError(f"Versão do catálogo incompatível: {path}")
        return record

    def list_products(self, experiment):
        return self.status()["experiments"][experiment]["products"]

    def resolve(self, experiment, product, *, physical=False):
        entry = self.status()["experiments"][experiment]
        item = entry["products"].get(product)
        if not item or not item["available"]:
            raise FileNotFoundError(f"Produto vigente indisponível: {experiment}/{product}.")
        orthophoto_product = product in ORTHOPHOTO_PRODUCTS
        terrain_product = product in MDT_LINKS or orthophoto_product
        classified_product = product in CLASSIFICATION_PRODUCTS or terrain_product
        filtering_product = classified_product or product in {"keep", "filter_mask", "filtered", "filtered_ply"} | GROUND_PRODUCTS
        for key, reference in entry["dependencies"].items():
            if key.startswith("terrain_") and product not in GROUND_PRODUCTS:
                continue
            if key.startswith("classification_") and not classified_product:
                continue
            if key.startswith("mdt_") and not terrain_product:
                continue
            if key.startswith("ortho_") and not orthophoto_product:
                continue
            if not filtering_product and key.startswith("filtering_"):
                continue
            _check_reference(self.paths, reference)
        for name, expected in entry["decisions"].items():
            if product not in GROUND_PRODUCTS and Path(name).is_relative_to(GROUND_REVIEWS):
                continue
            if not filtering_product and Path(name).is_relative_to(filtering.FILTERING):
                continue
            directory = self.paths.path(name, strict=True)
            if sorted(path.name for path in directory.glob("*.json")) != expected:
                raise ValueError(f"As decisões de {experiment} mudaram. Atualize o catálogo.")
        if item["kind"] == "logical":
            raise ValueError("Use iter_filtered_points() para ler os pontos da seleção lógica.")
        if item["kind"] == "metadata":
            path = self.paths.path(item["stable_path"], strict=True)
            if path.is_symlink() or read_json(path) != item["mask"]:
                raise ValueError(f"Metadados da máscara divergentes: {path}")
            _check_reference(self.paths, entry["products"]["keep"])
            return path
        path = self.paths.path(item["path"], strict=True)
        if item["kind"] == "directory":
            for name, ref in item["files"].items():
                _check_reference(self.paths, dict(path=self.paths.relative(path / name), **ref))
        else:
            _check_reference(self.paths, item)
            _verify_workspace(self.paths, path.parent, item.get("workspace", {}))
        if "stable_path" in item:
            stable = self._verify_link(item["stable_path"], item["path"])
            return path if physical else stable
        return path

    def iter_filtered_points(self, experiment, *, kept=True, bounds=None):
        path = self.resolve(experiment, "dense", physical=True)
        mask = read_json(self.resolve(experiment, "filter_mask"))
        keep_path = self.resolve(experiment, "keep", physical=True)
        source = self.list_products(experiment)["dense"]
        count, fields = masks.ply_layout(path)
        source = source | dict(fields=fields, n_images=len(self.status()["experiments"][experiment]["configuration"]["images"]))
        if count != source["point_count"]:
            raise ValueError(f"Contagem divergente no PLY {experiment}.")
        keep = masks.read_keep_mask(keep_path.parent, mask, source=source,
                                    policy_id=mask["policy_id"], execution_id=mask["execution_id"])
        return masks.iter_selected_points(path, source, keep, kept=kept, bounds=bounds)

    def resolve_digitization(self, product, *, physical=False):
        """Open a consolidated 11C product only while its review is current."""
        from .consolidacao_digitalizacao import digitization_catalog_entry

        entry = digitization_catalog_entry(self.paths, strict=True)
        if entry is None or entry != self.status().get("digitization") or product not in entry["products"]:
            raise FileNotFoundError(f"Produto vigente da digitalização indisponível: {product}.")
        reference = entry["products"][product]
        source = _check_reference(self.paths, reference)
        stable = self._verify_link(self.paths.results / "11_digitalizacao" / source.name, reference["path"])
        return source if physical else stable

    def resolve_planimetric(self, product, *, physical=False):
        """Open a 12A product only for the current intersection and digitization."""
        from .comparacao_planimetrica import planimetric_catalog_entry

        entry = planimetric_catalog_entry(self.paths, strict=True)
        if entry is None or entry != self.status().get("planimetric_comparison") or product not in entry["products"]:
            raise FileNotFoundError(f"Produto vigente da comparação planimétrica indisponível: {product}.")
        reference = entry["products"][product]
        source = _check_reference(self.paths, reference)
        stable = self._verify_link(self.paths.results / "12_comparacao" / source.name, reference["path"])
        return source if physical else stable

    def resolve_relief(self, product, *, physical=False):
        """Open a relief product only while its raster and planimetric authorities are current."""
        from .deslocamento_relevo import relief_catalog_entry

        entry = relief_catalog_entry(self.paths, strict=True)
        if entry is None or entry != self.status().get("relief_displacement") or product not in entry["products"]:
            raise FileNotFoundError(f"Produto vigente do deslocamento de relevo indisponível: {product}.")
        reference = entry["products"][product]
        source = _check_reference(self.paths, reference)
        stable = self._verify_link(self.paths.results / "12_comparacao" / "relief" / source.name, reference["path"])
        return source if physical else stable

    def resolve_synthesis(self, product, *, physical=False):
        """Open stage 12C only if its verified upstream versions still match."""
        from .sintese_resultados import synthesis_catalog_entry

        entry = synthesis_catalog_entry(self.paths, strict=True)
        if entry is None or entry != self.status().get("scientific_synthesis") or product not in entry["products"]:
            raise FileNotFoundError(f"Produto vigente da síntese científica indisponível: {product}.")
        reference = entry["products"][product]
        source = _check_reference(self.paths, reference)
        stable = self._verify_link(self.paths.results / "12_comparacao" / "synthesis" / source.name, reference["path"])
        return source if physical else stable

    def _verify_link(self, name, destination):
        path = self.paths.path(name, strict=True)
        expected = self.paths.path(destination, strict=True)
        if not path.is_symlink() or path.readlink().is_absolute() or path.resolve() != expected.resolve():
            raise ValueError(f"Link inválido ou com destino divergente: {path}")
        return path

    def validate(self, *, include_ground_seeds=True):
        """Verify current authorities, or only inputs through 08H when requested by 09A."""
        stored = self.status()
        if not include_ground_seeds:
            stored["experiments"] = {name: _upstream_experiment(entry) for name, entry in stored["experiments"].items()}
            stored.pop("digitization", None)
            stored.pop("planimetric_comparison", None)
            stored.pop("relief_displacement", None)
            stored.pop("scientific_synthesis", None)
        for name, destination in _catalog_entries(self.paths, stored)[0].items():
            self._verify_link(name, destination)
        current = _catalog_data(self.paths, include_ground_seeds=include_ground_seeds)
        if stored != current:
            raise ValueError("Catálogo desatualizado em relação aos registros científicos. Execute refresh.")
        for name, content in _catalog_entries(self.paths, current)[1].items():
            path = self.paths.path(name, strict=True)
            observed = read_json(path)
            if not include_ground_seeds and Path(name).name == "manifest.json":
                observed = _upstream_experiment(observed)
            if path.is_symlink() or observed != content:
                raise ValueError(f"Arquivo derivado incompatível com o catálogo: {path}")
        return stored

    def refresh(self, *, digitization_only=False, planimetric_only=False, relief_only=False, synthesis_only=False):
        """Derive and commit the stable product paths without copying scientific files."""
        paths = self.paths
        with locked_update(paths, paths.results / ".catalog-update") as update:
            old = self.status() if paths.catalog.exists() or paths.catalog.is_symlink() else {"diagnostics": {}, "experiments": {}}
            if digitization_only or planimetric_only or relief_only or synthesis_only:
                current = dict(self.status())
                _add_synthesis(paths, current)
                old_links, links = _synthesis_links(paths, old), _synthesis_links(paths, current)
                if relief_only or planimetric_only or digitization_only:
                    _add_relief(paths, current)
                    old_links.update(_relief_links(paths, old))
                    links.update(_relief_links(paths, current))
                if planimetric_only or digitization_only:
                    _add_planimetric(paths, current)
                    old_links.update(_planimetric_links(paths, old))
                    links.update(_planimetric_links(paths, current))
                if digitization_only:
                    _add_digitization(paths, current)
                    old_links.update(_digitization_links(paths, old))
                    links.update(_digitization_links(paths, current))
                old_snippets, snippets = {}, {}
            else:
                current = _catalog_data(paths)
                old_links, old_snippets = _catalog_entries(paths, old)
                links, snippets = _catalog_entries(paths, current)
            with TemporaryDirectory(dir=update.directory, prefix="work-") as temporary:
                work = Path(temporary)
                changes = {}
                for index, name in enumerate(sorted(old_links.keys() | links.keys())):
                    target = paths.root / name
                    paths.path(target.parent)
                    if target.is_symlink() or target.exists():
                        if not target.is_symlink():
                            raise FileExistsError(f"O destino está ocupado por um arquivo físico: {target}")
                        before = os.path.relpath(paths.root / old_links[name], target.parent) if name in old_links else None
                        after = os.path.relpath(paths.path(links[name], strict=True), target.parent) if name in links else None
                        if str(target.readlink()) not in (before, after):
                            raise ValueError(f"Link fora do controle do catálogo: {target}")
                    staged = None
                    if name in links:
                        destination = paths.path(links[name], strict=True)
                        staged = work / f"link-{index}"
                        staged.symlink_to(os.path.relpath(destination, target.parent))
                    changes[target] = staged
                for index, name in enumerate(sorted(old_snippets.keys() | snippets.keys())):
                    target = paths.path(name)
                    if (target.exists() or target.is_symlink()) and (
                        target.is_symlink() or not target.is_file()
                        or read_json(target) not in (old_snippets.get(name), snippets.get(name))
                    ):
                        raise FileExistsError(f"Arquivo já existente fora do controle do catálogo: {target}")
                    staged = None
                    if name in snippets:
                        staged = work / f"manifest-{index}.json"
                        staged.write_text(json_text(snippets[name]), encoding="utf-8")
                    changes[target] = staged
                catalog = work / "catalog.json"
                catalog.write_text(json_text(current), encoding="utf-8")
                changes[paths.catalog] = catalog
                update.replace(changes)
        return current


def refresh_existing_catalog(root):
    """Refresh an initialized inventory after the stage's publication lock is released."""
    catalog = ProductCatalog(root)
    if catalog.paths.catalog.is_file():
        catalog.refresh()


def summary(record):
    """Render a compact view without maintaining a second inventory."""
    rows = ["| Configuração | Fotos | Esparsa | Densa | Máscara 08H | Pontos mantidos |",
            "|---|---|---|---|---|---:|"]
    labels = {"approved": "aprovado", "approved_with_limitations": "aprovado com limitações",
              "awaiting_review": "aguardando revisão", "rejected": "rejeitado", "not_produced": "não produzido",
              "running": "em processamento", "invalid": "inválido", "technically_valid": "tecnicamente válido",
              "produced": "produzido"}
    for name, value in record["experiments"].items():
        products = value["products"]
        directory = f"data/results/experiments/{name}"
        label = f"[{name}]({directory})" if any(item["available"] for item in products.values()) else name
        parts = [label, " ".join(value.get("configuration", {}).get("images", []))]
        for key in ("sparse", "dense", "filter_mask"):
            product = products.get(key, {})
            state = product.get("approval_state")
            if state in (None, "not_reviewed"):
                state = product.get("technical_state", "not_produced")
            parts.append(labels[state])
        rows.append("| " + " | ".join([*parts, str(products.get("filter_mask", {}).get("kept", "—"))]) + " |")
    ready = record["filtering"].get("readiness", {}).get("inputs_ready_for_09", False)
    return "\n".join(rows) + f"\n\ninputs_ready_for_09 = {ready}\n"


def experiment_summary(record, name):
    experiment = record["experiments"][name]
    lines = [f"# {name}", ""]
    for key, value in experiment["products"].items():
        state = value["approval_state"] if value["available"] else value["technical_state"]
        path = value.get("stable_path", value.get("path"))
        lines.append(f"- `{key}` · {state}" + (f" · `{path}`" if path else ""))
        lines.extend(f"  - {note}" for note in value.get("limitations", ()))
    if experiment.get("diagnostics"):
        lines.extend(["", "## Diagnósticos", "", *(f"- `{path}`" for path in experiment["diagnostics"])])
    if experiment.get("historical"):
        lines.extend(["", "## Histórico", "", *(f"- `{entry['path']}`" for entry in experiment["historical"])])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "validate", "refresh"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--experiment", choices=EXPERIMENTS)
    parser.add_argument("--json", action="store_true", dest="as_json")
    options = parser.parse_args(argv)
    catalog = ProductCatalog(options.root)
    try:
        record = {"inspect": catalog.status, "validate": catalog.validate, "refresh": catalog.refresh}[options.command]()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(error, file=sys.stderr)
        return 1
    experiment = options.experiment
    if options.as_json:
        output = json_text(record["experiments"][experiment] if experiment else record)
    else:
        output = experiment_summary(record, experiment) if experiment else summary(record)
    print(output, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
