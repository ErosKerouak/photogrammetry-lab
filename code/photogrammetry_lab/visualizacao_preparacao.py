"""Reduced diagnostics and article exports for stage 08C."""

from pathlib import Path
import json
import os
import shutil
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .build_variables_tex import build_variables_tex
from .camera_colmap import colmap_to_ideal_pixels, ideal_to_observed_pixels
from .fotogrametria import CHECK_POINTS
from .latex_utils import save_variable_as_tex, scientific_tex
from .plotting import grouped_bars, plot_polygon_boundaries, save_figure_pair
from .preparacao_imagens import MANIFEST, PILOT, _open_image, _raster_paths
from .reconstrucao_telhados import XYZ, file_hash


def _thumbnail(path, limit, *, jpeg=False):
    with _open_image(path) as image:
        size = image.size
        if jpeg:
            image.draft(image.mode, limit)
        image.thumbnail(limit)
        raster = np.asarray(image)
    return raster, size


def plot_crop_overview(plan):
    """Show the ideal crop boundaries mapped onto reduced observed photographs."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
    for ax, photo in zip(axes.flat, plan.photos.values()):
        thumb, (width, height) = _thumbnail(photo.source, (720, 620), jpeg=True)
        ax.imshow(thumb, extent=(-0.5, width - 0.5, height - 0.5, -0.5), cmap="gray")
        c = photo.crop
        corners = np.array([(c.u0, c.v0), (c.u1, c.v0), (c.u1, c.v1), (c.u0, c.v1), (c.u0, c.v0)])
        boundary = np.concatenate([np.linspace(a, b, 81) for a, b in zip(corners[:-1], corners[1:])])
        observed = ideal_to_observed_pixels(colmap_to_ideal_pixels(boundary), plan.camera)
        ax.plot(*observed.T, color="#ffde59", linewidth=1.4)
        ax.set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5),
               title=f"{photo.image} | {c.width} × {c.height} px")
        ax.set_axis_off()
    return fig


def _plot_regions(plan):
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    plot_polygon_boundaries(ax, plan.context, color="#b45f06", linewidth=1.2, linestyle="--")
    plot_polygon_boundaries(ax, plan.region, color="#136771", linewidth=1.8)
    ax.plot([], [], "--", color="#b45f06", label="Contexto")
    ax.plot([], [], color="#136771", label="Região principal")
    ax.scatter([], [], s=11, color="#293949", label="Vértices de referência 07D")
    for name, group in plan.references.groupby("building_id"):
        x, y = (group[col] for col in XYZ[:2])
        ax.scatter(x, y, s=11, color="#293949")
        ax.annotate(name, (x.mean(), y.mean()), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.scatter(CHECK_POINTS.X, CHECK_POINTS.Y, s=26, marker="+", color="#a33232", label="Pontos de verificação")
    for point in CHECK_POINTS.itertuples():
        ax.annotate(str(point.id), (point.X, point.Y), xytext=(5, 3), textcoords="offset points", fontsize=8)
    ax.set(xlabel="X local (m)", ylabel="Y local (m)", aspect="equal")
    ax.legend(loc="best", frameon=False)
    return fig


def _plot_pixels(crops):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    grouped_bars(ax, crops.image, [
        ("Sensor", crops.original_pixels / 1e6, "#98a8b7"),
        ("Recorte planejado", crops.crop_pixels / 1e6, "#136771"),
    ], "Megapixels")
    ax.legend(frameon=False)
    return fig


def _plot_feature(plan, directory, photo, coverage):
    rows = coverage.loc[coverage.image.eq(photo.image) & coverage.mask_valid.eq(True)]
    if rows.empty:
        return None
    point = rows.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, path, xy, label, jpeg in (
        (axes[0], photo.source, (point.col_obs, point.row_obs), "Original observada", True),
        (axes[1], directory / _raster_paths(photo)[0], (point.u_crop - 0.5, point.v_crop - 0.5), "Ideal recortada", False),
    ):
        with _open_image(path) as raster:
            width, height = raster.size
            if jpeg:
                raster.draft(raster.mode, (width // 2, height // 2))
            sx, sy = np.array(raster.size) / (width, height)
            col, row = (np.asarray(xy) + 0.5) * (sx, sy) - 0.5
            x0, x1 = max(0, int(col - 180 * sx)), min(raster.width, int(col + 181 * sx))
            y0, y1 = max(0, int(row - 180 * sy)), min(raster.height, int(row + 181 * sy))
            patch = raster.crop((x0, y0, x1, y1))
            display_size = (max(1, round((x1 - x0) * 0.5 / sx)),
                            max(1, round((y1 - y0) * 0.5 / sy)))
            patch = patch.resize(display_size, Image.Resampling.BOX)
            ax.imshow(patch, extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5), cmap="gray")
        ax.scatter(col, row, s=110, facecolors="none", edgecolors="#ffde59", linewidths=1.5)
        ax.set_title(label)
        ax.set_axis_off()
    fig.suptitle(f"{photo.image} · {point.building_id}/{point.vertex_id}")
    return fig


def _plot_masks(plan, directory, masks, images):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    photo = plan.photos[PILOT if PILOT in images else images[0]]
    mask, _ = _thumbnail(directory / _raster_paths(photo)[1], (720, 720))
    axes[0].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Máscara · {photo.image}")
    axes[0].set(xticks=[], yticks=[], xlabel="Branco válido · preto inválido")
    measured = masks.loc[masks.status.eq("prepared")]
    invalid = measured.invalid_pixels / measured.total_pixels * 100
    axes[1].bar(measured.image, invalid, color="#a33232")
    axes[1].scatter(measured.image, invalid, color="#a33232", s=13, zorder=3, clip_on=False)
    axes[1].set(ylabel="Pixels inválidos (%)", ylim=(0, max(0.1, invalid.max() * 1.2)))
    axes[1].tick_params(axis="x", labelrotation=40)
    for i, value in enumerate(invalid):
        axes[1].annotate(f"{value:.3f}%", (i, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    return fig


def _plot_inclusion(coverage, images):
    fig, axes = plt.subplots(1, 2 if images else 1, figsize=(9, 4), squeeze=False, layout="constrained")
    grouped = coverage.groupby("building_id")
    count = grouped.size()
    grouped_bars(axes[0, 0], count.index, [
        ("Confirmadas", count, "#98a8b7"),
        ("Dentro do recorte", grouped.in_crop.sum(), "#136771"),
        ("Com suporte previsto", grouped.mapping_supported.sum(), "#2c2c48"),
    ], "Observações")
    axes[0, 0].set_title("Planejamento · oito fotografias")
    axes[0, 0].legend(frameon=False, fontsize=8)
    if images:
        measured = coverage.loc[coverage.raster_prepared].copy()
        measured["valid"] = measured.mask_valid.eq(True)
        grouped = measured.groupby("building_id")
        count = grouped.size()
        grouped_bars(axes[0, 1], count.index, [
            ("Confirmadas", count, "#98a8b7"),
            ("Com suporte na máscara", grouped.valid.sum(), "#136771"),
        ], "Observações")
        axes[0, 1].set_title("Máscaras produzidas")
        axes[0, 1].legend(frameon=False, fontsize=8)
    return fig


def render_diagnostics(plan, directory, tables, images, mode):
    """Save the diagnostic figures for the immutable run."""
    output = directory / "figures"
    output.mkdir()
    coverage = tables["coverage_diagnostics"]
    figures = [
        ("regioes", _plot_regions(plan)),
        ("recortes", plot_crop_overview(plan)),
        ("pixels", _plot_pixels(tables["crop_inventory"])),
        ("inclusao", _plot_inclusion(coverage, images)),
    ]
    if images:
        figures.append(("mascaras", _plot_masks(plan, directory, tables["mask_diagnostics"], images)))
        image = PILOT if PILOT in images else images[0]
        feature = _plot_feature(plan, directory, plan.photos[image], coverage)
        if feature is not None:
            figures.append(("feicao", feature))
    for name, fig in figures:
        try:
            save_figure_pair(fig, output, f"08c-{mode}-{name}", transparent=False)
        finally:
            plt.close(fig)


def write_article_variables(directory, mode, plan, summary):
    variables = directory / "variables"
    variables.mkdir()
    metrics = dict(
        main_area=summary["main_area_m2"], context_area=summary["context_area_m2"],
        min_height=plan.settings.z_min_m, max_height=plan.settings.z_max_m,
        horizontal_buffer=plan.settings.context_buffer_m, pixel_margin=plan.settings.pixel_margin,
        planned_images=summary["planned_images"], prepared_images=summary["prepared_images"],
        original_width=plan.camera.width, original_height=plan.camera.height,
        planned_mean_width=summary["planned_crop_width_mean_px"],
        planned_mean_height=summary["planned_crop_height_mean_px"],
        planned_pixel_reduction=summary["planned_pixel_reduction_percent"],
        projection_max=scientific_tex(summary["full_vs_cropped_max_px"], decimals=3),
        brown_projection_max=scientific_tex(summary["corrected_vs_cropped_max_px"], decimals=3),
    )
    if summary["mask_valid_fraction"] is not None:
        metrics.update(
            measured_mask_valid_percent=100 * summary["mask_valid_fraction"],
            prepared_mean_width=summary["prepared_crop_width_mean_px"],
            prepared_mean_height=summary["prepared_crop_height_mean_px"],
            prepared_pixel_reduction=summary["prepared_pixel_reduction_percent"],
        )
    for label, value in metrics.items():
        save_variable_as_tex(f"sfm_preparation_{mode}_{label}", value,
                             variables / f"08c_{mode}_{label}.tex", precision=4, rebuild=False)


def publish_article_artifacts(root, publication):
    """Promote a verified run's figures and variables to the article directories."""
    paper = Path(root) / "paper"
    manifest = json.loads((publication / MANIFEST).read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix=".08c-article-", dir=paper) as staging:
        work = Path(staging)
        variables = paper / "variables"
        destination_figures = paper / "figures"
        staged_variables = work / "variables"
        staged_variables.mkdir()
        if variables.is_dir():
            for path in variables.glob("*.tex"):
                shutil.copyfile(path, staged_variables / path.name)
        updates = []
        for name, record in manifest["products"].items():
            path = Path(name)
            if path.parent not in (Path("variables"), Path("figures")):
                continue
            source = publication / path
            if file_hash(source) != record["sha256"]:
                raise ValueError(f"Arquivo de artigo 08C alterado: {name}")
            staged = work / path
            staged.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, staged)
            updates.append((staged, paper / path))
        consolidated = build_variables_tex(staged_variables, work / "variables_all.tex")
        content = consolidated.read_text(encoding="utf-8").replace(
            f"% Source dir:   {staged_variables.as_posix()}", "% Source dir:   paper/variables", 1,
        )
        consolidated.write_text(content, encoding="utf-8")
        variables.mkdir(exist_ok=True)
        destination_figures.mkdir(exist_ok=True)
        for staged, target in updates:
            os.replace(staged, target)
        os.replace(consolidated, paper / consolidated.name)
    return [target for _, target in updates]
