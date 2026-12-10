"""Consolidate 09B field diagnostics and publish only explicitly approved results."""

from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from .armazenamento import file_record, locked_update
from .classificacao_terreno import (CLASS_FILE, GRID_FILE, LABELS, LOCAL_NOISE, PROCESSED_CLASSES, STAGE,
                                   load_classification)
from .etapa_09a import analysis_reference, load_arrays
from .filtragem_nuvens import _publish_artifact
from .latex_utils import save_variable_as_tex
from .publicacao import ArticlePublisher, article_files
from .revisao_classificacao import classification_status, load_policy, _review_context
from .revisao_sfm import APPROVED
from .visualizacao_terreno import DEFAULT_PROFILES, _limits, _map_axes, _panel, _rgb, _save, profile_points, profile_table

COLORS = {2: "#20624e", 1: "#855142", 7: "#7535a1", LOCAL_NOISE: "#bd315e"}
LEGEND = {1: "Não terreno", 2: "Terreno", 7: "Ruído ELM", LOCAL_NOISE: "Exclusão local"}


def load_runs(plan, experiments, candidates):
    runs, failures = {}, {}
    for name in experiments:
        for candidate in candidates:
            try:
                run = load_classification(plan, name, candidate)
                if run is not None:
                    runs[name, candidate] = run
            except (OSError, ValueError, KeyError) as failure:
                failures[f"{name} / {candidate}"] = str(failure)
    return runs, failures


def comparison_table(runs):
    rows = []
    for (name, candidate), run in runs.items():
        result = run.manifest["result"]
        complement = result.get("complement", {})
        for region, data in result["regions"].items():
            z = data["classes"]["2"]["heights"] or {}
            local = data["classes"].get(str(LOCAL_NOISE), {"points": 0, "fraction": 0.0})
            suffix = "_main_points" if region == "main" else "_points"
            rows.append(dict(experiment_id=name, candidate=candidate, classification_id=run.id,
                             region=region, domain_points=data["total"], ground_points=data["classes"]["2"]["points"],
                             ground_fraction=data["classes"]["2"]["fraction"],
                             non_ground_points=data["classes"]["1"]["points"],
                             non_ground_fraction=data["classes"]["1"]["fraction"],
                             elm_points=data["classes"]["7"]["points"], elm_fraction=data["classes"]["7"]["fraction"],
                             excluded_local_points=local["points"], excluded_local_fraction=local["fraction"],
                             local_reference_points=complement.get(f"supported{suffix}"),
                             local_ambiguous_points=complement.get(f"ambiguous{suffix}"),
                             outside_context=result["counts"]["0"], rejected_08h=result["counts"]["255"],
                             unprocessed_in_region=data["unprocessed"], lower_alert_points=data["lower_alert_points"],
                             lower_alert_cells=data["lower_alert_cells"], ground_z_min=z.get("min"),
                             ground_z_p0_1=z.get("p0_1"), ground_z_p1=z.get("p1"), ground_z_p5=z.get("p5"),
                             ground_z_p50=z.get("p50"),
                             ground_z_max=z.get("max"), **data["coverage"],
                             preparation_seconds=result["preparation"]["elapsed_seconds"],
                             local_seconds=complement.get("elapsed_seconds", 0.0),
                             pdal_input_points=result["worker"]["points"],
                             pdal_seconds=result["worker"]["elapsed_seconds"],
                             pdal_peak_rss_mib=result["worker"]["peak_rss_bytes"] / 2**20,
                             classification_seconds=result["classification_elapsed_seconds"],
                             parent_peak_rss_mib=max(part.get("python_sampled_peak_rss_bytes") or 0
                                                     for part in (result["preparation"], result["analysis_memory"], complement)) / 2**20,
                             output_bytes=result["output_bytes"]))
    return pd.DataFrame(rows)


def _robust_scale(layers, key):
    positive = [values[key][values[key] > 0] for values in layers.values() if np.any(values[key] > 0)]
    return Normalize(0, max(1, np.percentile(np.concatenate(positive), 98)) if positive else 1)


def _maps(grid, name, arrays, members, norms):
    metrics = (
        ("context_density", "Terreno (pt/m²)", "viridis"),
        ("context_class_1", "Não terreno (pt/célula)", "copper"),
        ("context_class_7", "Ruído ELM (pt/célula)", "Purples"),
        ("context_distance", "Distância ao terreno (m)", "magma"),
        ("context_lower_alert", "Terreno baixo sinalizado (pt/célula)", "plasma"),
    )
    fig, axes = plt.subplots(len(members) + 1, len(metrics), figsize=(17, 2.85 * (len(members) + 1)),
                             squeeze=False, layout="constrained")
    _rgb(axes[0, 0], grid, arrays)
    axes[0, 0].set_title(f"{name} · RGB 09A")
    z = arrays["z_p10"]
    if np.isfinite(z).any():
        im = _panel(axes[0, 1], grid, z, norms["z_p10"], "terrain")
        fig.colorbar(im, ax=axes[0, 1], extend="both", shrink=0.7)
    axes[0, 1].set_title("P10 09A (m)")
    for ax in axes[0, 2:]:
        ax.set_visible(False)
    for row, (candidate, values) in zip(axes[1:], members.items(), strict=True):
        for ax, (key, title, cmap) in zip(row, metrics, strict=True):
            layer = np.where(arrays["context_area"] > 0, values[key], np.nan)
            if key in {"context_class_1", "context_class_7", "context_lower_alert"}:
                layer = np.where(layer > 0, layer, np.nan)
            image = _panel(ax, grid, layer, norms[key], cmap)
            ax.set_title(f"{candidate} · {title}", fontsize=9)
            fig.colorbar(image, ax=ax, extend="max", shrink=0.72)
    return fig


def _comparison(summary):
    frame = summary[summary.region.eq("main")]
    panels = [("ground_fraction", "Fração de pontos de terreno"),
              ("ground_area_fraction", "Fração da área com células de terreno"),
              ("lower_alert_points", "Pontos de terreno sinalizados")]
    if frame.local_reference_points.notna().any():
        panels.append(("excluded_local_points", "Pontos excluídos pelo filtro local"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4), layout="constrained")
    for ax, (column, title) in zip(axes, panels, strict=True):
        values = 100 * frame[column] if column.endswith("fraction") else frame[column]
        table = frame.assign(value=values).pivot(index="experiment_id", columns="candidate", values="value")
        table.plot.bar(ax=ax, legend=False, rot=0, width=0.8)
        ax.set(xlabel="Configuração", ylabel="%" if column.endswith("fraction") else "Pontos", title=title)
        ax.grid(axis="y", alpha=0.22)
    axes[-1].legend(title="Combinação")
    fig.suptitle("Classificação automática · região principal")
    return fig


def _local_effect_figure(grid, layers, pairs, arrays):
    names = tuple(dict.fromkeys(name for name, _ in pairs))
    candidates = tuple(dict.fromkeys(candidate for _, candidate in pairs))
    key = f"context_class_{LOCAL_NOISE}"
    exclusions = _robust_scale({pair: layers[pair] for pair in pairs}, key)
    difference = {pair: layers[pair]["context_class_2"] - layers[pair[0], "B"]["context_class_2"]
                  for pair in pairs}
    limit = _robust_scale({pair: {"abs": np.abs(values)} for pair, values in difference.items()}, "abs").vmax
    fig, axes = plt.subplots(len(names), 2 * len(candidates), figsize=(6.4 * len(candidates), 3.2 * len(names)),
                             squeeze=False, layout="constrained")
    for row, name in zip(axes, names, strict=True):
        area = arrays[name]["context_area"]
        for index, candidate in enumerate(candidates):
            pair = name, candidate
            first, second = row[2 * index:2 * index + 2]
            if pair not in difference:
                first.set_visible(False)
                second.set_visible(False)
                continue
            excluded = layers[pair][key]
            image = _panel(first, grid, np.where(excluded > 0, excluded, np.nan), exclusions, "RdPu")
            fig.colorbar(image, ax=first, extend="max", shrink=0.7)
            first.set_title(f"{name} / {candidate} · exclusões por célula", fontsize=9)
            image = _panel(second, grid, np.where(area > 0, difference[pair], np.nan), Normalize(-limit, limit),
                           "RdBu")
            fig.colorbar(image, ax=second, extend="both", shrink=0.7)
            second.set_title(f"{name} / {candidate} · terreno por célula menos B", fontsize=9)
    return fig


def _local_transitions(runs, pairs):
    """Compare exact native-index labels against B using bounded array slices."""
    records = []
    for name, candidate in pairs:
        before = np.load(runs[name, "B"].directory / CLASS_FILE, mmap_mode="r", allow_pickle=False)
        after = np.load(runs[name, candidate].directory / CLASS_FILE, mmap_mode="r", allow_pickle=False)
        if before.shape != after.shape:
            raise ValueError(f"Os vetores de classe de {name} e da combinação {candidate} têm tamanhos diferentes.")
        counts = np.zeros((256, 256), dtype=np.int64)
        for start in range(0, len(before), 500_000):
            span = slice(start, start + 500_000)
            transitions = before[span].astype(np.uint16) * 256 + after[span]
            counts += np.bincount(transitions, minlength=256**2).reshape(counts.shape)
        for code_b, code_local in zip(*np.nonzero(counts), strict=True):
            if code_b in PROCESSED_CLASSES or code_local in PROCESSED_CLASSES:
                records.append(dict(experiment_id=name, candidate=candidate, class_b_code=code_b,
                                    class_b=LABELS[code_b], class_candidate_code=code_local,
                                    class_candidate=LABELS[code_local], points=counts[code_b, code_local]))
    return pd.DataFrame(records)


def _distribution(layers, bin_metres):
    names = tuple(dict.fromkeys(name for name, _ in layers))
    candidates = tuple(dict.fromkeys(candidate for _, candidate in layers))
    fig, axes = plt.subplots(len(names), len(candidates), figsize=(3.7 * len(candidates), 2.6 * len(names)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for i, name in enumerate(names):
        for j, candidate in enumerate(candidates):
            ax = axes[i, j]
            values = layers.get((name, candidate))
            if values is None:
                ax.set_visible(False)
                continue
            for code in PROCESSED_CLASSES:
                z = values.get(f"context_bins_{code}")
                if z is None or not len(z):
                    continue
                counts = values[f"context_frequency_{code}"]
                # Use markers so discontinuous classes in the tails are not connected visually.
                ax.plot(z * bin_metres, counts, ".", color=COLORS[code], markersize=2, label=LEGEND[code])
            ax.set(title=f"{name} / {candidate}", yscale="log")
    handles = {name: handle for ax in axes.flat for handle, name in zip(*ax.get_legend_handles_labels())}
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="outside upper right", ncol=len(handles), fontsize=8)
    fig.supxlabel("Cota local (m)")
    fig.supylabel("Pontos por classe vertical · contexto")
    return fig


def _profile_figure(profile, observations, layers, tables, grid):
    names = tuple(observations)
    candidates = tuple(dict.fromkeys(candidate for _, candidate in layers))
    fig, axes = plt.subplots(len(names), len(candidates), figsize=(3.55 * len(candidates), 2.7 * len(names)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    interval_start = np.arange(int(np.ceil(profile.length / grid.cell))) * grid.cell
    centers = (interval_start + np.minimum(interval_start + grid.cell, profile.length)) / 2
    rows = []
    for i, (name, (distance, height, original)) in enumerate(observations.items()):
        for j, candidate in enumerate(candidates):
            ax = axes[i, j]
            run = layers.get((name, candidate))
            if run is None:
                ax.set_visible(False)
                continue
            classes = np.load(run.directory / CLASS_FILE, mmap_mode="r", allow_pickle=False)[original]
            for code in PROCESSED_CLASSES:
                take = np.flatnonzero(classes == code)
                if not take.size:
                    continue
                table = profile_table(profile, distance[take], height[take], grid.cell)
                rows.append(table.assign(experiment_id=name, candidate=candidate, classification=code))
                ordered = take[np.argsort(distance[take], kind="stable")]
                render = ordered[np.linspace(0, len(ordered) - 1, min(len(ordered), 1600), dtype=int)]
                sample = np.unique(np.r_[render, take[np.argmin(height[take])], take[np.argmax(height[take])]])
                ax.scatter(distance[sample], height[sample], s=4, alpha=0.32, linewidths=0,
                           color=COLORS[code], rasterized=True, label=LEGEND[code])
                if code == 2:
                    median = np.full(len(centers), np.nan)
                    median[np.floor(table.distance_m.to_numpy() / grid.cell).astype(int)] = table["median"]
                    ax.plot(centers, median, marker=".", markersize=2, linewidth=1, color=COLORS[code])
            ax.set(title=f"{name} / {candidate}", xlim=(0, profile.length))
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(tables / f"{profile.name}.csv", index=False)
    handles, labels = [], []
    for ax in axes.flat:
        for handle, text in zip(*ax.get_legend_handles_labels()):
            if text not in labels:
                handles.append(handle)
                labels.append(text)
    if handles:
        fig.legend(handles, labels, loc="outside upper right", ncol=len(labels), fontsize=8)
    fig.supxlabel("Distância ao início (m)")
    fig.supylabel("Cota local (m)")
    fig.suptitle(f"{profile.name} · faixa de {profile.width_metres:g} m")
    return fig


def classification_report(plan, runs, *, profiles=DEFAULT_PROFILES):
    """Create comparable panels and exact tables separately from the science products."""
    if not runs:
        return None
    profiles = tuple(profiles)
    request = dict(stage="09b_diagnostics", runs={f"{n}/{c}": analysis_reference(plan.terrain, run)
                                                for (n, c), run in runs.items()},
                   profiles=[profile.record() for profile in profiles],
                   code=file_record(Path(__file__))["sha256"],
                   profile_code=file_record(Path(profile_points.__code__.co_filename))["sha256"])

    def build(work, _):
        figures, tables = work / "figures", work / "tables"
        tables.mkdir()
        summary = comparison_table(runs)
        summary.to_csv(tables / "comparacao.csv", index=False)
        rows, layers = [], {}
        for key, run in runs.items():
            with np.load(run.directory / GRID_FILE, allow_pickle=False) as data:
                layers[key] = dict(data)
            for region, values in run.manifest["result"]["regions"].items():
                for code, stats in values["classes"].items():
                    rows.append(dict(experiment_id=key[0], candidate=key[1], region=region, code=code,
                                     classe=LABELS[int(code)], points=stats["points"], fraction=stats["fraction"],
                                     **(stats["heights"] or {})))
        pd.DataFrame(rows).to_csv(tables / "altimetria.csv", index=False)
        keys = ("context_density", "context_class_1", "context_class_7", "context_distance", "context_lower_alert")
        norms = {key: _robust_scale(layers, key) for key in keys}
        grid = plan.terrain.grid
        reviews = {
            name: SimpleNamespace(plan=plan.terrain, name=name, analysis=plan.analyses[name],
                                  arrays=load_arrays(plan.analyses[name]))
            for name in dict.fromkeys(name for name, _ in runs)
        }
        norms["z_p10"] = _limits({name: view.arrays for name, view in reviews.items()})["z_p10"]
        for name, view in reviews.items():
            _save(_maps(grid, name, view.arrays, {c: v for (n, c), v in layers.items() if n == name}, norms),
                  figures, f"09b-mapas-{name}")
        pairs = [pair for pair, values in layers.items() if f"context_class_{LOCAL_NOISE}" in values
                 and (pair[0], "B") in layers]
        if pairs:
            _local_transitions(runs, pairs).to_csv(tables / "transicoes-b.csv", index=False)
            _save(_local_effect_figure(grid, layers, pairs, {name: view.arrays for name, view in reviews.items()}),
                  figures, "09b-tratamento-local")
        _save(_comparison(summary), figures, "09b-comparacao")
        _save(_distribution(layers, plan.terrain.settings.vertical_bin_metres), figures, "09b-altimetria")
        for profile in profiles:
            observations = {name: profile_points(view, profile, include_indices=True) for name, view in reviews.items()}
            _save(_profile_figure(profile, observations, runs, tables, grid), figures, f"09b-{profile.name}")
        if profiles:
            fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
            _map_axes(ax, grid)
            for profile in profiles:
                ax.plot(*zip(profile.start, profile.end), linewidth=2, label=profile.name)
            ax.set_title("Traçados dos perfis · coordenadas locais")
            ax.legend(loc="best", fontsize=8)
            _save(fig, figures, "09b-localizacao-perfis")
        return dict(combinations=len(runs), profiles=len(profiles))

    with locked_update(plan.paths, plan.diagnostics / ".report-update"):
        return _publish_artifact(plan.diagnostics / "reports", request, build)


def publish_classification(plan, *, publish=False):
    """Prepare approved coverage and parameter summaries for the central publisher."""
    _, status, issues = classification_status(plan)
    if not status["inputs_ready_for_09c"]:
        raise ValueError("A publicação exige as oito classificações aprovadas e vigentes. " + " | ".join(issues))
    policy = load_policy(plan)
    record, _, decision = _review_context(plan.paths)
    runs, failures = load_runs(plan, record["experiments"], (policy["candidate"],))
    if failures or len(runs) != len(record["experiments"]):
        raise ValueError("Algumas classificações aprovadas não estão disponíveis.")
    report = classification_report(plan, runs, profiles=())
    request = dict(stage="09b_article", report=analysis_reference(plan.terrain, report),
                   review=dict(path=plan.paths.relative(decision), **file_record(decision)),
                   code=file_record(Path(__file__))["sha256"])

    def build(work, _):
        figures = work / "figures"
        figures.mkdir()
        for extension in ("png", "pdf"):
            name = f"09b-comparacao.{extension}"
            copyfile(report.directory / "figures" / name, figures / name)
        summary = comparison_table(runs).query('region == "main"')
        smrf = policy["pipeline"][-1]
        values = {f"smrf_{key}": smrf[key] for key in ("cell", "slope", "window", "threshold", "scalar", "cut")}
        if len(policy["pipeline"]) > 1:
            elm = policy["pipeline"][0]
            values.update(elm_cell=elm["cell"], elm_threshold=elm["threshold"])
        if (local := policy["method"].get("local_lower_filter")) is not None:
            values.update(local_tolerance_metres=local["tolerance_metres"],
                          excluded_local_points=int(summary.excluded_local_points.sum()))
        values.update(experiments=len(summary), ground_points=int(summary.ground_points.sum()),
                      non_ground_points=int(summary.non_ground_points.sum()), elm_points=int(summary.elm_points.sum()),
                      min_ground_area_percent=float(100 * summary.ground_area_fraction.min()))
        for name, value in values.items():
            save_variable_as_tex(f"ground_classification_{name}", value,
                                 work / "variables" / f"09b_{name}.tex", rebuild=False)
        return {"experiments": len(summary)}

    with locked_update(plan.paths, plan.diagnostics / ".report-update"):
        bundle = _publish_artifact(plan.paths.publication(STAGE) / "bundles", request, build)
    publisher = ArticlePublisher(plan.paths.root)
    candidate = publisher.prepare("09b", bundle.directory, article_files(bundle.manifest["products"]), manifest=bundle.path)

    def approval():
        _, current, _ = classification_status(plan)
        context = _review_context(plan.paths)
        if current["inputs_ready_for_09c"] and context and context[0] == record:
            states = set(record["decisions"].values())
            if states <= APPROVED:
                return "approved_with_limitations" if "approved_with_limitations" in states else "approved"
        return "pending"

    if publish:
        publisher.publish(candidate, approval_check=approval)
    return bundle
