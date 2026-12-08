"""Figures, spatial context and manuscript artifacts for verified 08D pilots."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from PIL import Image

from .build_variables_tex import build_variables_tex
from .latex_utils import save_variable_as_tex
from .plotting import plot_polygon_boundaries, save_figure_pair
from .reconstrucao_telhados import XYZ
from .reconstrucao_sfm import MANIFEST, _lock, _read_json, verify_products

MAIN_COLOR = "#136771"
CONTEXT_COLOR = "#b45f06"


def _sample(table, count, seed=0):
    return table.sample(n=count, random_state=seed).sort_index() if len(table) > count else table


def _photo(ax, photo, *, x0=0, scale=1):
    with Image.open(photo.pixels) as raster:
        raster.thumbnail((1200, 1200))
        ax.imshow(raster, extent=(x0, x0 + photo.intrinsics.width * scale, photo.intrinsics.height * scale, 0))


def _save(fig, folder, prefix, name):
    save_figure_pair(fig, folder, prefix + name)
    plt.close(fig)


def _draw_regions(ax, plan, outlines):
    plot_polygon_boundaries(ax, plan.context, color=CONTEXT_COLOR, linestyle="--", linewidth=1, label="Contexto")
    plot_polygon_boundaries(ax, plan.region, color=MAIN_COLOR, linewidth=1.3, label="Região principal")
    for label, outline in outlines.items():
        plot_polygon_boundaries(ax, outline, color="#6a2c70", linewidth=.9)
        interior = outline.representative_point()
        ax.annotate(label, (interior.x, interior.y), fontsize=7, color="#6a2c70", ha="center",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.7, pad=1))
    ax.set(xlabel="X local (m)", ylabel="Y local (m)", aspect="equal")


def render_diagnostics(work, plan, features, pairs, epipolar, points, residual, tracks,
                       grid, outlines, references, cell_m):
    folder = work / "figures"
    folder.mkdir()
    prefix = f"08d-{plan.experiment.lower()}-"
    fig, axes = plt.subplots(1, len(plan.photos), figsize=(4.8 * len(plan.photos), 5), layout="constrained")
    for ax, photo in zip(axes, plan.photos, strict=True):
        keys = pd.read_csv(features / f"keypoints_{photo.known.image_id}.csv")
        selected = _sample(keys, 2200)
        _photo(ax, photo)
        ax.scatter(selected.u_px, selected.v_px, s=2, c="#ffca67", alpha=.68, linewidths=0)
        ax.set(title=f"{photo.label} · {len(keys):,} feições", xlabel="u (px)", ylabel="v (px)")
    _save(fig, folder, prefix, "feicoes")

    source = pairs.loc[pairs.accepted.gt(0)]
    for pair in source.itertuples():
        left, right = (
            next(photo for photo in plan.photos if photo.known.image_id == i)
            for i in (pair.image_id1, pair.image_id2)
        )
        height = 1_000
        scales = [height / p.intrinsics.height for p in (left, right)]
        offset = left.intrinsics.width * scales[0] + 20
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        _photo(ax, left, scale=scales[0])
        _photo(ax, right, x0=offset, scale=scales[1])
        selected = _sample(epipolar.loc[
            epipolar.image_id1.eq(pair.image_id1) & epipolar.image_id2.eq(pair.image_id2) & epipolar.accepted.eq(1)
        ], 160)
        a = selected[["u1_px", "v1_px"]].to_numpy() * scales[0]
        b = selected[["u2_px", "v2_px"]].to_numpy() * scales[1] + (offset, 0)
        ax.add_collection(LineCollection(np.stack((a, b), axis=1), colors="#ffca67", linewidths=.4, alpha=.55))
        ax.scatter(*np.vstack((a, b)).T, s=3, c="#ffca67")
        ax.set(xlim=(0, offset + right.intrinsics.width * scales[1]), ylim=(height, 0),
               title=f"{left.label} e {right.label} · {len(selected)} de {pair.accepted} correspondências verificadas")
        ax.set_axis_off()
        _save(fig, folder, prefix, f"correspondencias-{left.label.lower()}-{right.label.lower()}")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    values = epipolar.sampson_px.dropna()
    # Display the full Sampson tail on a logarithmic axis with a small zero bin.
    edges = np.geomspace(.01, max(5., float(values.max()) * 1.01), 45)
    for sample, label in ((values, "Descritores"), (epipolar.loc[epipolar.ransac_inlier.eq(1), "sampson_px"].dropna(), "RANSAC")):
        ax1.hist(sample.clip(lower=edges[0]), bins=edges, histtype="step", linewidth=1.5, label=label)
    ax1.axvline(float(pairs.sampson_limit_px.iloc[0]), color=CONTEXT_COLOR, linestyle="--", label="Limite adotado")
    ax1.set(xscale="log", xlabel="Raiz da discrepância de Sampson (px)", ylabel="Correspondências")
    ax1.legend(fontsize=8)
    ax2.hist(residual.residual_2d_px, bins=32, color=MAIN_COLOR)
    ax2.set(xlabel="Resíduo de reprojeção (px)", ylabel="Observações")
    ax3.hist(tracks.max_acute_angle_deg, bins=30, color=MAIN_COLOR)
    ax3.set(xlabel="Maior ângulo agudo do track (°)", ylabel="Pontos")
    for ax in (ax1, ax2, ax3):
        ax.grid(axis="y", alpha=.2)
    _save(fig, folder, prefix, "geometria")

    selected = _sample(points, 12_000)
    fig, ax = plt.subplots(figsize=(7.4, 6.1), layout="constrained")
    scatter = ax.scatter(selected.x_m, selected.y_m, c=selected.z_m, s=4, linewidths=0, cmap="viridis", rasterized=True)
    _draw_regions(ax, plan.preparation, outlines)
    ax.scatter(references[XYZ[0]], references[XYZ[1]], marker="+", c="#6a2c70", s=14, label="Vértices da 07D")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(scatter, ax=ax, label="Cota local (m)")
    _save(fig, folder, prefix, "nuvem-planta")

    fig, ax = plt.subplots(figsize=(7.3, 5.8), layout="constrained", subplot_kw={"projection": "3d"})
    ax.scatter(selected.x_m, selected.y_m, selected.z_m, c=selected.z_m, s=4, linewidths=0, cmap="viridis")
    ax.set(xlabel="X local (m)", ylabel="Y local (m)", zlabel="Cota local (m)")
    _save(fig, folder, prefix, "nuvem-3d")

    fig, ax = plt.subplots(figsize=(7.4, 6.1), layout="constrained")
    cells = grid.loc[grid.in_context]
    origin = cells[["x_min_m", "y_min_m"]].to_numpy()[:, None, :]
    rectangles = origin + cell_m * np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
    collection = PolyCollection(rectangles, cmap="Blues", edgecolor="#b8bcc0", linewidth=.25)
    collection.set_array(cells.context_points.to_numpy())
    ax.add_collection(collection, autolim=True)
    _draw_regions(ax, plan.preparation, outlines)
    ax.autoscale_view()
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(collection, ax=ax, label=f"Pontos por célula de {cell_m:g} m")
    _save(fig, folder, prefix, "ocupacao")


def write_article_variables(directory, summary, features, resources):
    metrics = dict(
        images=summary["images"], descriptor_matches=summary["descriptor_matches"],
        ransac_inliers=summary["ransac_inliers"], fixed_pose_matches=summary["verified_matches"],
        points=summary["points"], observations=summary["observations"],
        reprojection_rmse=summary["reprojection_px"]["rmse"],
        reprojection_median=summary["reprojection_px"]["median"],
        median_angle=summary["intersection_angle_deg"]["median"],
        main_percent=100 * summary["main_region_fraction"], seconds=resources["staged_processing_seconds"],
    )
    metrics.update({f"extent_{axis}": extent for axis, extent in summary["extent_m"].items()})
    metrics.update({f"features_view_{letter}": row["features"] for letter, row in zip("abcdef", features)})
    for key, value in metrics.items():
        save_variable_as_tex(f"sfm_sparse_{key}", value, directory / f"08d_c01_{key}.tex", precision=4, rebuild=False)


def publish_article_artifacts(root, publication):
    """Promote selected figures and macros associated with a verified C01 manifest."""
    publication = Path(publication)
    root = Path(root)
    manifest = _read_json(publication / MANIFEST)
    if (
        manifest["configuration"]["experiment_id"] != "C01" or manifest["validation"]["numerical"] != "passed"
        or manifest["validation"]["products"] != "passed"
        or root / manifest["run_path"] != publication
    ):
        raise ValueError("A publicação de artigo exige um piloto científico C01 válido.")
    verify_products(publication, manifest["products"])
    paper = root / "paper"
    names = ("08d-c01-geometria", "08d-c01-nuvem-planta", "08d-c01-ocupacao")
    with _lock(publication.parent), TemporaryDirectory(prefix=".08d-article-", dir=paper) as staging:
        work = Path(staging)
        variables = work / "variables"
        variables.mkdir()
        for path in (paper / "variables").glob("*.tex"):
            shutil.copyfile(path, variables / path.name)
        updates = []
        for name in manifest["products"]:
            path = Path(name)
            if path.parent == Path("variables") or (path.parent == Path("figures") and path.stem in names):
                staged = work / path
                staged.parent.mkdir(exist_ok=True)
                shutil.copyfile(publication / path, staged)
                updates.append((staged, paper / path))
        consolidated = build_variables_tex(variables, work / "variables_all.tex")
        content = consolidated.read_text(encoding="utf-8").replace(
            f"% Source dir:   {variables.as_posix()}", "% Source dir:   paper/variables", 1,
        )
        consolidated.write_text(content, encoding="utf-8")
        for staged, target in updates:
            target.parent.mkdir(exist_ok=True)
            os.replace(staged, target)
        os.replace(consolidated, paper / consolidated.name)
    return [target for _, target in updates]
