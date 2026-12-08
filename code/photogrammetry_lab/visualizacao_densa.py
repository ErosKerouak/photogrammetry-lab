"""Scientific figures for the two-view pilot, using bounded display samples."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from PIL import Image

from .plotting import save_figure_pair

DISPLAY_POINTS = 60_000


def _sample_indices(indices, limit, seed):
    if len(indices) <= limit:
        return indices
    return np.sort(np.random.default_rng(seed).choice(indices, limit, replace=False))


def _limits(values, quantiles=(2, 98)):
    values = np.asarray(values)
    if not len(values):
        return 0., 1.
    lo, hi = np.percentile(values, quantiles)
    if lo == hi:
        pad = max(abs(lo) * .01, 1e-6)
        return lo - pad, hi + pad
    return lo, hi


def _save(fig, folder, prefix, label):
    save_figure_pair(fig, folder, f"{prefix}-{label}", transparent=False)
    plt.close(fig)


def _boundaries(ax, regions, outlines, *, labels=False):
    for region, color in regions:
        for ring in shapely.get_parts(region.boundary):
            coordinates = np.asarray(ring.coords)
            ax.plot(*coordinates[:, :2].T, color=color, linewidth=.8, linestyle="--")
    for name, polygon in outlines.items():
        for line in shapely.get_parts(polygon.boundary):
            ax.plot(*np.asarray(line.coords)[:, :2].T, color="firebrick", linewidth=1.)
        if labels:
            position = polygon.representative_point()
            ax.annotate(name, (position.x, position.y), color="firebrick", fontsize=8)


def _map_figures(folder, prefix, photos, maps, cameras):
    fig, axes = plt.subplots(1, len(photos), figsize=(10, 4), layout="constrained", squeeze=False)
    for ax, photo in zip(axes[0], photos, strict=True):
        with Image.open(photo.pixels) as image:
            width, height = image.size
            image.thumbnail((1500, 1500))
            ax.imshow(image, extent=(0, width, height, 0))
        ax.set(title=photo.label, xlabel="Coluna no recorte 08C (px)", ylabel="Linha (px)")
    _save(fig, folder, prefix, "fotografias")
    selected = [(photo.label, maps[cameras[photo.known.name].image_id])
                for photo in photos if cameras[photo.known.name].image_id in maps]
    if not selected:
        return
    sampled = {}
    confidence_parts = []
    for label, depth in selected:
        valid = np.flatnonzero(depth.valid)
        ids = _sample_indices(valid, DISPLAY_POINTS, 804)
        sampled[label] = depth.depth.ravel()[ids]
        if depth.confidence is not None:
            confidence = depth.confidence.ravel()[ids]
            confidence_parts.append(confidence[np.isfinite(confidence)])
    depth_values = np.concatenate(list(sampled.values()))
    z0, z1 = _limits(depth_values)
    conf0, conf1 = _limits(np.concatenate(confidence_parts)) if confidence_parts else (0., 1.)
    labels = ["Profundidade Z da câmera (m)", "Profundidade válida"]
    if confidence_parts:
        labels.append("Confiança OpenMVS")
    fig, axes = plt.subplots(len(labels), len(selected), figsize=(10, 3.2 * len(labels)),
                             layout="constrained", squeeze=False)
    for i, (label, depth) in enumerate(selected):
        valid = depth.valid
        arrays = [np.where(valid, depth.depth, np.nan), valid]
        if confidence_parts:
            arrays.append(np.where(valid, depth.confidence, np.nan) if depth.confidence is not None else None)
        for j, (array, cmap, limits) in enumerate(zip(arrays, ("viridis", "gray", "cividis"),
                                                    ((z0, z1), (0, 1), (conf0, conf1)))):
            ax = axes[j, i]
            if array is not None:
                handle = ax.imshow(array, cmap=cmap, vmin=limits[0], vmax=limits[1], interpolation="nearest")
                if i == len(selected) - 1:
                    fig.colorbar(handle, ax=list(axes[j]), label=labels[j], shrink=.8)
            ax.set(title=f"{label} · {labels[j]}", xlabel="Coluna DMAP (px)", ylabel="Linha (px)")
    _save(fig, folder, prefix, "mapas")
    if depth_values.size:
        fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
        edges = np.histogram_bin_edges(depth_values, bins=55)
        for label, values in sampled.items():
            if values.size:
                ax.hist(values, bins=edges, density=True, histtype="step", label=f"{label} · n={len(values):,}")
        ax.set(xlabel="Profundidade Z da câmera (m)", ylabel="Densidade da amostra (1/m)")
        ax.legend()
        _save(fig, folder, prefix, "distribuicao-profundidades")


def _difference_figures(folder, prefix, deltas, sparse):
    if deltas:
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        pairs = [frame for frame in deltas if len(frame)]
        values = np.concatenate([frame.delta_m.dropna().to_numpy() for frame in pairs]) if pairs else np.array([])
        bounds = _limits(values, (1, 99))
        for frame in pairs:
            name = f'{frame.source_id.iat[0]} → {frame.target_id.iat[0]}'
            available = frame.delta_m.dropna()
            inside = available.between(*bounds)
            a.hist(available[inside], bins=np.linspace(*bounds, 45), histtype="step",
                   label=f"{name} · n={inside.sum():,}")
        statuses = pd.DataFrame({f'{p.source_id.iat[0]} → {p.target_id.iat[0]}':
                                 p.status.value_counts(normalize=True) for p in pairs}).fillna(0.)
        a.axvline(0, color=".45", linewidth=.8)
        a.set(xlabel="ΔZ da câmera (m), janela P1–P99", ylabel="Amostras")
        if pairs:
            a.legend(fontsize=7, ncol=max(1, len(pairs) // 5))
            statuses.plot.barh(ax=b, width=.85)
        b.set(xlabel="Fração das amostras por direção", ylabel="")
        _save(fig, folder, prefix, "consistencia-reciproca")
    if not sparse.empty:
        groups = list(sparse.groupby("image"))
        fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4), layout="constrained", squeeze=False)
        finite = sparse.delta_m.dropna()
        lo, hi = _limits(finite)
        limit = max(abs(lo), abs(hi))
        for ax, (image, values) in zip(axes[0], groups, strict=True):
            observed = values.delta_m.notna()
            handle = ax.scatter(values.u_px[observed], values.v_px[observed], c=values.delta_m[observed], s=4,
                                cmap="coolwarm", vmin=-limit, vmax=limit, rasterized=True)
            ax.scatter(values.u_px[~observed], values.v_px[~observed], s=2, c=".7", label="Sem consulta válida")
            ax.set(title=image, xlabel="Coluna DMAP (px)", ylabel="Linha (px)", aspect="equal")
            ax.invert_yaxis()
            ax.legend(fontsize=7)
        fig.colorbar(handle, ax=list(axes[0]), label="DMAP − profundidade esparsa (m)", shrink=.75)
        _save(fig, folder, prefix, "comparacao-profundidade-esparsa")


def _cloud_figures(folder, prefix, cloud, sparse, preparation, outlines):
    finite = np.isfinite(cloud.xyz).all(axis=1)
    indices = _sample_indices(np.flatnonzero(finite), DISPLAY_POINTS, 805)
    if not len(indices):
        return {}
    x, y, z = cloud.xyz[indices].T
    core = shapely.intersects_xy(preparation.region, cloud.xyz[:, 0], cloud.xyz[:, 1])
    main_indices = _sample_indices(np.flatnonzero(finite & core), DISPLAY_POINTS, 806)
    regions = [(preparation.context, ".5"), (preparation.region, ".2")]
    fig, axes = plt.subplots(1, 3 if cloud.rgb is not None else 2, figsize=(14, 4.4), layout="constrained")
    color = axes[0].scatter(x, y, c=z, s=1, cmap="terrain", rasterized=True)
    fig.colorbar(color, ax=axes[0], label="Cota local Z (m)", shrink=.7)
    axes[0].set_title("Nuvem densa · cota")
    axes[1].scatter(x, y, c="#40778a", s=1, alpha=.45, rasterized=True, label=f"Densa · n={len(indices):,}")
    axes[1].scatter(sparse.x_m, sparse.y_m, c="#252525", s=2, rasterized=True, label=f"Esparsa · n={len(sparse):,}")
    axes[1].set_title("Estrutura esparsa e densa")
    axes[1].legend(markerscale=2, fontsize=7)
    if cloud.rgb is not None:
        axes[2].scatter(x, y, c=cloud.rgb[indices] / 255., s=1, rasterized=True)
        axes[2].set_title("Nuvem densa · RGB")
    for ax in axes:
        _boundaries(ax, regions, outlines, labels=True)
        ax.set(xlabel="X local (m)", ylabel="Y local (m)", aspect="equal")
    _save(fig, folder, prefix, "nuvens-planta")
    fig = plt.figure(figsize=(11, 5), layout="constrained")
    for i, (take, title) in enumerate(((indices, "Área reconstruída"), (main_indices, "Região principal"))):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        if len(take):
            coords = cloud.xyz[take]
            color = ax.scatter(*coords.T, c=coords[:, 2], cmap="terrain", s=1, rasterized=True)
            fig.colorbar(color, ax=ax, shrink=.55, label="Cota local (m)")
            extents = np.ptp(coords, axis=0)
            ax.set_box_aspect(np.maximum(extents, 1e-3))
        ax.set(title=f"{title} · n={len(take):,}", xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    _save(fig, folder, prefix, "nuvem-3d")
    return dict(cloud_xy_shown=len(indices), cloud_3d_shown=len(indices),
                main_cloud_3d_shown=len(main_indices), sparse_xy_shown=len(sparse))


def _grid_figures(folder, prefix, grids, preparation, outlines):
    if "main" not in grids or "context" not in grids:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, name, kind in zip(axes, ("main", "context"), ("density_per_m2", "points"), strict=True):
        grid = grids[name]
        step = grid.cell_m.iat[0]
        raster = grid.pivot(index="j", columns="i", values=kind)
        raster = raster.reindex(index=range(raster.index.min(), raster.index.max() + 1),
                                columns=range(raster.columns.min(), raster.columns.max() + 1))
        values = raster.to_numpy()
        mode = "viridis" if name == "main" else "Blues"
        if name == "context":
            values = np.where(np.isfinite(values), values > 0, np.nan)
        handle = ax.imshow(values, origin="lower", interpolation="nearest", cmap=mode,
                           extent=(raster.columns.min() * step, (raster.columns.max() + 1) * step,
                                   raster.index.min() * step, (raster.index.max() + 1) * step))
        fig.colorbar(handle, ax=ax, shrink=.75,
                     label="Pontos por área efetiva (m⁻²)" if name == "main" else "Célula ocupada",
                     **({"ticks": [0, 1]} if name == "context" else {}))
        _boundaries(ax, [(preparation.region, ".25")], outlines, labels=True)
        ax.set(title="Densidade na região principal" if name == "main" else "Ocupação e edificações no contexto",
               xlabel="X local (m)", ylabel="Y local (m)", aspect="equal")
    _save(fig, folder, prefix, "cobertura")


def write_pilot_figures(directory, plan, cloud, maps, grids, outlines, deltas, sparse_comparison, *, prefix="08f-c01"):
    directory = Path(directory)
    directory.mkdir()
    _map_figures(directory, prefix, plan.photos, maps, plan.cameras)
    _difference_figures(directory, prefix, deltas, sparse_comparison)
    if cloud is not None and len(cloud.xyz):
        preparation = plan.upstream.sparse.preparation
        counts = _cloud_figures(directory, prefix, cloud, plan.sparse_points, preparation, outlines)
        _grid_figures(directory, prefix, grids, preparation, outlines)
        return counts
    return {}
