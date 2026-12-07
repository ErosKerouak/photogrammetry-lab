"""Shared figure export and plot routines used in the notebooks."""

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from shapely import from_wkt


def save_figure_pair(fig, directory, name, *, transparent=None):
    """Save the standard article PDF and PNG, at 300 dpi with a white background."""
    paths = tuple(directory / f"{name}.{extension}" for extension in ("pdf", "png"))
    options = {} if transparent is None else {"transparent": transparent}
    for path in paths:
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", **options)
    return paths


def publish_article_figure(fig, directory, name):
    """Save, show and close a staged article figure."""
    directory.mkdir(parents=True, exist_ok=True)
    save_figure_pair(fig, directory, name, transparent=False)
    plt.show()
    plt.close(fig)


def publish_titled_figure(
    fig, name, title, *, directory, relative_dir, figure_paths, prefix
):
    """Save and show a titled figure and record its final relative paths."""
    name = prefix + name
    fig.suptitle(title, fontsize=12)
    paths = save_figure_pair(fig, directory, name)
    figure_paths.extend(relative_dir / path.name for path in paths)
    plt.show()
    plt.close(fig)


def display_camera_figure(fig, name, *, directory, figure_files):
    """Save and display the camera diagnostic figure in the notebook."""
    from IPython.display import display

    figure_files.extend(save_figure_pair(fig, directory, name))
    display(fig)
    plt.close(fig)


def save_publication_figure(fig, name, dpi=300, *, directory):
    """Save the calibration figure using its original PDF and PNG settings."""
    stem = directory / name
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    return stem


def grouped_bars(ax, labels, series, ylabel):
    """Draw labeled series as offset bars in the same axes."""
    positions = np.arange(len(labels))
    width = 0.78 / len(series)
    for index, (legend, values, color) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        ax.bar(positions + offset, values, width, label=legend, color=color)
    ax.set(xticks=positions, xticklabels=labels, ylabel=ylabel)
    ax.grid(axis="y", linestyle=":", alpha=0.6)


def draw_marginal_ellipse(ax, covariance, indices, color, linestyle):
    """Draw the marginal precision ellipse in centimetres."""
    marginal = 100**2 * covariance[np.ix_(indices, indices)]
    eigenvalues, eigenvectors = np.linalg.eigh(marginal)
    if eigenvalues[0] <= 0:
        return 0.0
    minor, major = np.sqrt(eigenvalues)
    direction = eigenvectors[:, 1]
    angle = np.degrees(np.arctan2(direction[1], direction[0]))
    ax.add_patch(
        Ellipse(
            (0, 0),
            2 * major,
            2 * minor,
            angle=angle,
            edgecolor=color,
            facecolor="none",
            linestyle=linestyle,
            linewidth=1.5,
        )
    )
    return major


def matrix_plot(ax, values, xlabels, ylabels, cmap, low, high):
    """Draw a matrix with one cell per observation grouping."""
    height, width = values.shape
    artist = ax.pcolormesh(
        np.arange(width + 1) - 0.5,
        np.arange(height + 1) - 0.5,
        values,
        cmap=cmap,
        vmin=low,
        vmax=high,
        edgecolors="white",
        linewidth=0.5,
    )
    ax.set(
        xticks=range(width),
        xticklabels=xlabels,
        yticks=range(height),
        yticklabels=ylabels,
    )
    ax.invert_yaxis()
    return artist


def boxplot_by_count(ax, data, field, *, counts, color, offset=0, width=0.55):
    """Draw the planning summaries in order of configuration size."""
    values = [
        data.loc[data.n_images.eq(k), field].replace([np.inf, -np.inf], np.nan).dropna()
        for k in counts
    ]
    ax.boxplot(
        values,
        positions=counts + offset,
        widths=width,
        manage_ticks=False,
        whis=(0, 100),
        patch_artist=True,
        boxprops={"facecolor": color, "alpha": 0.64},
        medianprops={"color": "#18212b", "linewidth": 1.3},
        showfliers=False,
    )
    ax.set_xticks(counts)
    ax.grid(axis="y", linestyle=":", alpha=0.55)


def plot_polygon_boundaries(ax, geometry, **style):
    """Draw exterior and interior rings of polygonal geometries."""
    if geometry.geom_type == "Polygon":
        ax.plot(*geometry.exterior.xy, **style)
        for ring in geometry.interiors:
            ax.plot(*ring.xy, **style)
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            plot_polygon_boundaries(ax, part, **style)


def geometry_parts(wkt):
    """Read the line parts of a WKT contour."""
    if pd.isna(wkt):
        return []
    geometry = from_wkt(wkt)
    parts = geometry.geoms if geometry.geom_type == "MultiLineString" else (geometry,)
    return [np.asarray(part.coords) for part in parts]


def draw_roof(
    ax, group, record, spatial=False, *, building_colors, xyz_columns, wkt_xyz_tol_m
):
    """Draw the reconstructed edges and vertices, including isolated vertices."""
    bid = record.building_id
    color = building_colors[bid]
    dims = 3 if spatial else 2
    parts = geometry_parts(record.geometry_wkt)
    for part in parts:
        ax.plot(
            *part[:, :dims].T,
            color=color,
            lw=1.65,
            linestyle="-" if record.closed_contour else "--",
        )
    points = group.loc[group.valid_solution, xyz_columns].to_numpy()
    if len(points):
        style = {"depthshade": False} if spatial else {"zorder": 3}
        ax.scatter(*points[:, :dims].T, c=[color], s=11, **style)
        isolated = points
        if parts:
            endpoints = np.vstack(parts)
            matches = np.isclose(
                points[:, None, :], endpoints[None, :, :], rtol=0, atol=wkt_xyz_tol_m
            )
            isolated = points[~matches.all(axis=2).any(axis=1)]
        if len(isolated):
            ax.scatter(
                *isolated.T[:dims],
                s=31,
                facecolors="white",
                edgecolors=[color],
                marker="o",
            )
    return points


def plot_height_scale(ax, xyz, exaggeration):
    """Set equal horizontal scale with the requested vertical exaggeration."""
    if len(xyz):
        spread = np.maximum(np.ptp(xyz, axis=0), 1.0)
        pad = 0.06 * spread
        lo, hi = xyz.min(axis=0) - pad, xyz.max(axis=0) + pad
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
        ax.set_box_aspect((hi - lo) * [1.0, 1.0, exaggeration])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))


def by_size_boxes(
    frame,
    fields,
    name,
    title,
    *,
    size_column,
    palette,
    publish,
    scale=1,
    positive=False,
    limits=None,
    reference=None,
    linear_threshold=None,
):
    """Draw a panel of boxplots grouped by the number of rays."""
    sizes = sorted(frame[size_column].unique())
    n_rows = 2 if len(fields) > 3 else 1
    n_cols = min(3, len(fields))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(max(6, 2.65 * n_cols), 3.0 * n_rows + 0.6),
        layout="constrained",
        squeeze=False,
    )
    for j, (ax, (field, label)) in enumerate(zip(axes.flat, fields)):
        groups = [
            frame.loc[frame[size_column].eq(n), field].dropna() * scale for n in sizes
        ]
        values = [v[v.gt(0)] if positive else v for v in groups]
        ax.boxplot(
            values,
            tick_labels=[str(n) for n in sizes],
            patch_artist=True,
            showfliers=True,
            boxprops={"facecolor": "#dbe7ed", "edgecolor": palette[0]},
            medianprops={"color": palette[1]},
            flierprops={"markersize": 2, "alpha": 0.23},
        )
        ax.set(xlabel="Raios", ylabel=label)
        if positive:
            ax.set_yscale("log")
        if linear_threshold:
            ax.set_yscale("symlog", linthresh=linear_threshold)
        if limits is not None:
            ax.set_ylim(*limits[j])
        if reference is not None:
            ax.axhline(reference[j], color=palette[1], linestyle="--", linewidth=0.8)
        if any(
            len(v) != int(frame[size_column].eq(n).sum()) for n, v in zip(sizes, values)
        ):
            ax.set_title(
                "n válidos por grupo: " + " / ".join(str(len(v)) for v in values),
                fontsize=8,
            )
    for ax in axes.flat[len(fields) :]:
        ax.set_visible(False)
    distributions = frame[size_column].value_counts()
    fig.supxlabel(
        "Registros por grupo · "
        + "  |  ".join(f"{n} raios: {distributions[n]}" for n in sizes),
        fontsize=8,
    )
    publish(fig, name, title)


def rays_scatter(ax, data, x, y, *, size_column, palette, xscale=1, yscale=1):
    """Plot each ray-count group with its own color and sample count."""
    for (n, rows), color in zip(data.groupby(size_column), palette):
        ax.scatter(
            rows[x] * xscale,
            rows[y] * yscale,
            s=5,
            alpha=0.20,
            color=color,
            edgecolors="none",
            label=f"{n} ({len(rows)})",
        )
