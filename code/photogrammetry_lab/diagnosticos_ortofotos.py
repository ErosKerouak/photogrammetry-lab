"""Measure orthophoto coverage and seams and produce compact review panels."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import bounds as window_bounds
import shapely

from . import verificacao_ortofotos
from .armazenamento import file_record, locked_update, read_json
from .catalogo_produtos import EXPERIMENTS, _check_reference
from .etapa_09a import _write_pointer
from .filtragem_nuvens import _artifact, _publish_artifact
from .fotogrametria import CAM
from .interpolacao_terreno import describe
from .latex_utils import save_variable_as_tex
from .mosaicos import LocalGrid, region_pixels, seam_segments
from .ortorretificacao import IMAGE_CODES, PILOT_EXPERIMENT, PRODUCTS, area_metrics, read_terrain
from .plotting import plot_polygon_boundaries, save_figure_pair
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference
from .revisao_ortofotos import collect_runs, load_policy, run_references
from .verificacao_ortofotos import (
    STATES, approximate_window, check_point_progress, check_point_references, point_inventory,
)

SOURCE_COLOURS = ("#eeeeee", "#314d83", "#d17e24", "#45885c", "#1c8a98", "#925a9f", "#d05a53", "#967540", "#4e5558")
SEAM_COLOUR = "#ffce38"


def _rgb(path, *, window=None, size=None):
    with rasterio.open(path) as raster:
        options = {"window": window}
        if size is not None:
            bands = raster.read(out_shape=(3, *size), **options)
            alpha = raster.dataset_mask(out_shape=size, **options)
        else:
            bands = raster.read(**options)
            alpha = raster.dataset_mask(**options)
    return np.dstack((np.moveaxis(bands, 0, -1), alpha))


def _nearest(path, window=None, size=None):
    with rasterio.open(path) as data:
        options = {"window": window, "masked": True}
        if size is not None:
            options["out_shape"] = size
        return data.read(1, **options)


def _seam_lengths(segments, polygons):
    lines = shapely.linestrings(segments)
    clipped = {}
    for name, polygon in polygons.items():
        lengths = shapely.length(shapely.intersection(lines[shapely.intersects(lines, polygon)], polygon))
        clipped[name] = dict(seam_segments=int(np.count_nonzero(lengths > 0)), seam_length_m=float(lengths.sum()))
    return clipped


def _terrain_building_metrics(plan, terrain_source, polygons):
    grid, terrain, flags = read_terrain(plan.paths, terrain_source, plan.settings.origin)
    with rasterio.open(_check_reference(plan.paths, terrain_source["mdt_support"])) as handle:
        distance, longest, triangle_area = handle.read(masked=True).astype(float).filled(np.nan)
    rows = {}
    for name, polygon in polygons.items():
        footprint = region_pixels(grid, polygon)
        vicinity = region_pixels(grid, polygon.buffer(5).difference(polygon))
        valid = footprint.mask & flags["valid"]
        nearby = vicinity.mask & flags["valid"]
        valid_area = footprint.area(valid)
        observed = footprint.area(valid & flags["direct"])
        median = float(np.median(terrain[valid])) if valid.any() else np.nan
        surrounding = float(np.median(terrain[nearby])) if nearby.any() else np.nan
        rows[name] = dict(
            mdt_valid_area_m2=valid_area, mdt_direct_area_m2=observed,
            mdt_direct_fraction=observed / valid_area if valid_area else np.nan,
            mdt_median_m=median, mdt_ring_median_m=surrounding, mdt_median_minus_ring_m=median - surrounding,
            mdt_min_m=float(terrain[valid].min()) if valid.any() else np.nan,
            mdt_max_m=float(terrain[valid].max()) if valid.any() else np.nan,
            mdt_distance_p95_m=describe(distance[valid])["p95"],
            mdt_max_edge_p95_m=describe(longest[valid])["p95"],
            mdt_triangle_area_p95_m2=describe(triangle_area[valid])["p95"],
        )
    return rows


def _spatial_tables(plan, name, run):
    surroundings = {f"{building}_entorno": polygon.buffer(6).difference(polygon).intersection(plan.regions["context"])
                    for building, polygon in plan.buildings.items()}
    local_polygons = plan.buildings | {region: polygon for region, polygon in surroundings.items() if polygon.area > 0}
    polygons = plan.regions | local_polygons
    regions = plan.areas | {region: region_pixels(plan.grid, polygon) for region, polygon in local_polygons.items()}
    inputs = run.manifest["request"]["photographs"]
    source = _nearest(run.directory / PRODUCTS["orthophoto_source"]).filled(0)
    angle = _nearest(run.directory / PRODUCTS["orthophoto_angle"]).astype(float).filled(np.nan)
    with rasterio.open(run.directory / PRODUCTS["orthophoto_validity"]) as flags:
        valid, terrain, main, context = flags.read().astype(bool)
    views = _nearest(run.directory / PRODUCTS["orthophoto_view_count"]).filled(0)
    if (not np.array_equal(valid, source > 0) or not np.array_equal(valid, views > 0)
            or not np.array_equal(valid, np.isfinite(angle)) or np.any(valid & ~terrain)
            or not np.array_equal(main, regions["main"].mask) or not np.array_equal(context, regions["context"].mask)
            or not set(np.unique(source)) <= {0, *(row["code"] for row in inputs.values())}
            or int(views.max(initial=0)) > len(inputs)):
        raise ValueError(f"As bandas de validade, proveniência e ângulo divergem em {name}.")
    seams = seam_segments(plan.grid, source)
    counts = _seam_lengths(seams, polygons)
    support = _terrain_building_metrics(plan, run.manifest["request"]["source"], plan.buildings)
    coverage = area_metrics(regions, valid, terrain)
    comparisons, contributions, angles, counts_table = [], [], [], []
    for region_name, region in regions.items():
        cfg = dict(experiment=name, region=region_name)
        metrics = coverage[region_name]
        summary = describe(angle[valid & region.mask])
        angles.append(cfg | summary)
        contributing = []
        for image, photo in inputs.items():
            selection = source == photo["code"]
            pixels = np.count_nonzero(selection & region.mask)
            area = region.area(selection)
            if pixels:
                contributing.append(image)
            valid_area = metrics["valid_area_m2"]
            contributions.append(cfg | dict(image=image, source_code=photo["code"], pixels=pixels,
                                            area_m2=area, share_valid=area / valid_area if valid_area else None))
        for eligible in range(len(inputs) + 1):
            selection = views == eligible
            counts_table.append(cfg | dict(eligible_photos=eligible, pixels=np.count_nonzero(selection & region.mask),
                                           area_m2=region.area(selection)))
        comparisons.append(
            cfg | metrics | counts[region_name] | support.get(region_name, {})
            | dict(input_photos=len(inputs), contributing_photos=len(contributing), sources=" ".join(contributing),
                   angle_p05_deg=summary["p05"], angle_median_deg=summary["median"], angle_p95_deg=summary["p95"])
        )
    return comparisons, contributions, angles, counts_table, seams


def _photo_rows(name, run):
    output = []
    for image, values in run.manifest["result"]["photos"].items():
        diagnostics = {key: value for key, value in values.items() if key not in {"regions", "nominal_gsd"}}
        for region, metrics in values["regions"].items():
            angles = metrics["angles_degrees"]
            row = {key: value for key, value in metrics.items() if key != "angles_degrees"}
            output.append(dict(experiment=name, photo=image, region=region)
                          | row | diagnostics | values["nominal_gsd"]
                          | {f"angle_{key}_deg": angles[key] for key in ("min", "p05", "median", "p95", "max")})
    return output


def _save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    try:
        save_figure_pair(fig, directory, name)
    finally:
        plt.close(fig)


def _map(ax, values, extent, title, *, cmap=None, norm=None, seams=None, outline=None, scale=False):
    picture = ax.imshow(values, extent=extent, origin="upper", interpolation="nearest", cmap=cmap, norm=norm)
    if seams is not None and len(seams):
        ax.add_collection(LineCollection(seams, colors=SEAM_COLOUR, linewidths=0.7))
    if outline is not None:
        plot_polygon_boundaries(ax, outline, color="#fcfcfc", linewidth=0.9, linestyle="--")
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal", title=title,
           xlabel="X local (m)", ylabel="Y local (m)")
    ax.tick_params(labelsize=7)
    if scale:
        width = extent[1] - extent[0]
        step = 20 if width > 100 else 5
        x = extent[0] + 0.07 * width
        y = extent[2] + 0.08 * (extent[3] - extent[2])
        ax.plot((x, x + step), (y, y), color="black", linewidth=2.6, solid_capstyle="butt")
        ax.text(x + step / 2, y, f"{step} m", ha="center", va="bottom", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.5))
    return picture


def _preview_size(grid, width=960):
    height, full_width = grid.shape
    return round(height * min(1., width / full_width)), min(width, full_width)


def _overview(plan, runs, directory):
    count = len(runs)
    columns = 1 if count == 1 else 4
    figure, axes = plt.subplots(int(np.ceil(count / columns)), columns, squeeze=False,
                                figsize=(6.5, 8.0) if count == 1 else (14, 9), layout="constrained")
    preview = _preview_size(plan.grid)
    for ax, (name, run) in zip(axes.ravel(), runs.items()):
        _map(ax, _rgb(run.directory / PRODUCTS["orthophoto"], size=preview), plan.grid.extent, name, scale=True)
        plot_polygon_boundaries(ax, plan.regions["main"], color="white", linewidth=0.7, linestyle=":")
    figure.suptitle("Ortofotos convencionais · grade de 5 cm no referencial local"
                    if plan.grid.resolution == 0.05 else
                    f"Ortofotos convencionais · grade de {plan.grid.resolution:g} m")
    _save(figure, directory, "10-visao-geral")


def _sources_style():
    return ListedColormap(SOURCE_COLOURS), BoundaryNorm(np.arange(-0.5, 9.5), len(SOURCE_COLOURS))


def _provenance_figure(plan, run, seams, directory):
    preview = _preview_size(plan.grid)
    extent = plan.grid.extent
    source = _nearest(run.directory / PRODUCTS["orthophoto_source"], size=preview).filled(0)
    angle = _nearest(run.directory / PRODUCTS["orthophoto_angle"], size=preview)
    count = _nearest(run.directory / PRODUCTS["orthophoto_view_count"], size=preview)
    colours, norm = _sources_style()
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.2), layout="constrained")
    _map(axes[0], source, extent, "Fotografia de origem", cmap=colours, norm=norm)
    picture = _map(axes[1], angle, extent, "Ângulo de visada", cmap="viridis", norm=Normalize(0, 35))
    fig.colorbar(picture, ax=axes[1], location="bottom", shrink=0.8, label="Graus", extend="max")
    picture = _map(axes[2], count, extent, "Fotografias elegíveis", cmap="cividis",
                   norm=BoundaryNorm(np.arange(-0.5, 7.5), 256))
    fig.colorbar(picture, ax=axes[2], location="bottom", shrink=0.8, ticks=np.arange(0, 7))
    _map(axes[3], _rgb(run.directory / PRODUCTS["orthophoto"], size=preview), extent,
         "Transições entre fontes válidas", seams=seams, scale=True)
    sources = run.manifest["request"]["photographs"]
    patches = [Patch(color=SOURCE_COLOURS[photo["code"]], label=image) for image, photo in sources.items()]
    patches.append(Patch(color=SOURCE_COLOURS[0], label="Sem fonte válida"))
    fig.legend(handles=patches, loc="outside lower center", ncol=len(patches), fontsize=8)
    fig.suptitle(f'{run.manifest["request"]["experiment_id"]} · proveniência, cobertura e costuras')
    _save(fig, directory, "10-proveniencia")


def _building_tiles(plan, runs, directory, kind):
    names = sorted(plan.buildings)
    if kind == "pilot":
        run = runs[PILOT_EXPERIMENT]
        columns = [(PILOT_EXPERIMENT, run.directory / PRODUCTS["orthophoto"], run)]
        columns += [(image, run.directory / image / "ortoimagem.tif", None)
                    for image in run.manifest["request"]["photographs"]]
    else:
        columns = [(name, run.directory / PRODUCTS["orthophoto"], run) for name, run in runs.items()]
    fig, axes = plt.subplots(len(names), len(columns), squeeze=False,
                             figsize=(max(8, 3.4 * len(columns)), 2.75 * len(names)), layout="constrained")
    for row, building in zip(axes, names, strict=True):
        polygon = plan.buildings[building]
        window = plan.grid.window_for(polygon.buffer(6).bounds)
        left, bottom, right, top = window_bounds(window, plan.grid.transform)
        local = LocalGrid((left, bottom, right, top), plan.grid.resolution, plan.grid.origin)
        for ax, (label, path, run) in zip(row, columns, strict=True):
            seams = None
            if run:
                source = _nearest(run.directory / PRODUCTS["orthophoto_source"], window=window).filled(0)
                seams = seam_segments(local, source)
            _map(ax, _rgb(path, window=window), local.extent, f"{building} · {label}",
                 outline=polygon, seams=seams, scale=ax is row[0])
    fig.suptitle("Entorno das edificações · contorno diagnóstico tracejado · costuras em amarelo")
    _save(fig, directory, "10-edificacoes")


def _e04_figure(plan, runs, directory):
    polygon = plan.buildings["E04"]
    chosen = [name for name in ("C01", "C03", "C06") if name in runs]
    fig, axes = plt.subplots(len(chosen), 5, figsize=(15, 3.65 * len(chosen)), squeeze=False, layout="constrained")
    ortho_window = plan.grid.window_for(polygon.buffer(6).bounds)
    left, bottom, right, top = window_bounds(ortho_window, plan.grid.transform)
    local = LocalGrid((left, bottom, right, top), plan.grid.resolution, plan.grid.origin)
    terrain_window = plan.terrain_grid.window_for(local.bounds)
    left, bottom, right, top = window_bounds(terrain_window, plan.terrain_grid.transform)
    native_extent = left, right, bottom, top
    colours, norm = _sources_style()
    elevations, distances = [], []
    for name in chosen:
        source = plan.sources[name]
        elevations.append(_nearest(plan.paths.path(source["mdt"]["path"]), window=terrain_window))
        distances.append(_nearest(plan.paths.path(source["mdt_support"]["path"]), window=terrain_window))
    finite_z = np.concatenate([layer.compressed() for layer in elevations])
    z_limits = Normalize(*np.percentile(finite_z, (2, 98))) if len(finite_z) else Normalize(0, 1)
    images = {}
    all_sources = {}
    for i, (row, name) in enumerate(zip(axes, chosen, strict=True)):
        run = runs[name]
        path = run.directory
        source_codes = _nearest(path / PRODUCTS["orthophoto_source"], window=ortho_window).filled(0)
        seams = seam_segments(local, source_codes)
        _map(row[0], _rgb(path / PRODUCTS["orthophoto"], window=ortho_window), local.extent,
             f"{name} · Ortofoto", outline=polygon, seams=seams, scale=True)
        _map(row[1], source_codes, local.extent, "Fotografia de origem", outline=polygon, seams=seams, cmap=colours, norm=norm)
        images["Ângulo (°)"] = _map(row[2], _nearest(path / PRODUCTS["orthophoto_angle"], window=ortho_window),
                                  local.extent, "Ângulo", outline=polygon, cmap="viridis", norm=Normalize(0, 35))
        images["Elevação (m)"] = _map(row[3], elevations[i], native_extent, "Elevação do MDT",
                                    outline=polygon, cmap="terrain", norm=z_limits)
        images["Distância (m)"] = _map(row[4], distances[i], native_extent, "Distância à amostra 09C",
                                     outline=polygon, cmap="cividis", norm=Normalize(0, 10))
        all_sources.update(run.manifest["request"]["photographs"])
        for axis in row:
            axis.set(xlim=local.extent[:2], ylim=local.extent[2:])
    for index, (label, picture) in enumerate(images.items(), start=2):
        fig.colorbar(picture, ax=axes[:, index].tolist(), location="bottom", label=label, extend="both", shrink=0.85)
    patches = [Patch(color=SOURCE_COLOURS[photo["code"]], label=image) for image, photo in sorted(all_sources.items())]
    fig.legend(handles=patches, loc="outside lower center", ncol=len(patches), fontsize=8)
    fig.suptitle("E04 · superfície aprovada, suporte e proveniência radiométrica")
    _save(fig, directory, "10-e04")


def _check_figure(plan, runs, rows, directory):
    eligible = [row for row in rows if row["inside_context"]]
    if not eligible:
        return
    columns = min(4, len(eligible))
    fig, axes = plt.subplots(int(np.ceil(len(eligible) / columns)), columns, squeeze=False,
                            figsize=(4.4 * columns, 4.1 * int(np.ceil(len(eligible) / columns))), layout="constrained")
    for ax, row in zip(axes.ravel(), eligible):
        window = approximate_window(plan.grid, row["point_id"])
        left, bottom, right, top = window_bounds(window, plan.grid.transform)
        path = runs[row["experiment"]].directory / PRODUCTS["orthophoto"]
        _map(ax, _rgb(path, window=window), (left, right, bottom, top),
             f'{row["experiment"]} · entorno de P{row["point_id"]}', scale=True)
    for ax in axes.ravel()[len(eligible):]:
        ax.set_visible(False)
    fig.suptitle("Recortes aproximados para identificação visual dos pontos independentes")
    _save(fig, directory, "10-pontos-verificacao")


_CHECK_COLUMNS = {
    "experiment": "Configuração", "point_id": "Ponto", "status": "Estado", "x_m": "X medido (m)",
    "y_m": "Y medido (m)", "delta_x_m": "ΔX (m)", "delta_y_m": "ΔY (m)", "distance_m": "dXY (m)",
    "image": "Fotografia de origem", "view_angle_deg": "Ângulo de visada (°)", "terrain_z_m": "Cota do MDT (m)",
    "reviewer": "Revisor", "notes": "Observações",
}


def check_point_table(rows):
    table = pd.DataFrame(rows).reindex(columns=_CHECK_COLUMNS)
    table["status"] = table["status"].map(STATES)
    return table.rename(columns=_CHECK_COLUMNS).fillna("")


def _check_discrepancies(rows, directory):
    cases = [row for row in rows if row["inside_context"]]
    if not cases:
        return
    fig, (magnitude, vector) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    points = {row["point_id"] for row in cases}
    labels = [row["experiment"] if len(points) == 1 else f'{row["experiment"]}\nP{row["point_id"]}' for row in cases]
    palette = plt.get_cmap("tab10")
    measured = [(index, row) for index, row in enumerate(cases) if row["status"] == "measured"]
    for index, row in measured:
        color = palette(index % palette.N)
        magnitude.vlines(index, 0, row["distance_m"], color=color, linewidth=2)
        magnitude.scatter(index, row["distance_m"], color=color, zorder=3)
        vector.quiver(0, 0, row["delta_x_m"], row["delta_y_m"], color=color,
                      angles="xy", scale_units="xy", scale=1)
    magnitude.set(xticks=range(len(cases)), xticklabels=labels, xlim=(-.55, len(cases) - .45),
                  ylabel="Discrepância planimétrica (m)", ylim=(0, None))
    limit = max((row["distance_m"] for _, row in measured), default=0) * 1.12 or .05
    vector.set(xlabel="ΔX (m)", ylabel="ΔY (m)", xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    vector.axhline(0, color=".65", linewidth=.8, zorder=0)
    vector.axvline(0, color=".65", linewidth=.8, zorder=0)
    magnitude.grid(axis="y", alpha=.25)
    progress = check_point_progress(rows)
    context = f'Um ponto físico (P{next(iter(points))})' if len(points) == 1 else f'{len(points)} pontos físicos'
    fig.suptitle(f'Verificação planimétrica · {context}\n'
                 f'Medidas {len(measured)} · Não identificáveis {progress["not_identifiable"]} · '
                 f'Pendentes {progress["pending"]}')
    _save(fig, directory, "10-verificacao-planimetrica")


def check_point_summary(plan, runs):
    """Save a diagnostic snapshot of the current decisions without publishing to the article."""
    rows = point_inventory(plan, runs)
    request = dict(
        stage="10_independent_check_summary", runs=run_references(plan.paths, runs),
        observations=check_point_references(plan, rows), diagnostic_code=file_record(Path(__file__))["sha256"],
        verification_code=file_record(Path(verificacao_ortofotos.__file__))["sha256"],
    )
    base = plan.diagnostics / "check_points" / "summaries"

    def build(work, _):
        tables = work / "tables"
        tables.mkdir()
        table = pd.DataFrame(rows)
        columns = list(dict.fromkeys([*_CHECK_COLUMNS, *table.columns]))
        table.reindex(columns=columns).to_csv(tables / "pontos-verificacao.csv", index=False)
        _check_discrepancies(rows, work / "figures")
        return check_point_progress(rows)

    with locked_update(plan.paths, base / ".update"):
        return _publish_artifact(base, request, build)


def _md_table(table, columns):
    def format_cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}".replace(".", ",")
        return str(value)

    lines = ["| " + " | ".join(columns.values()) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(map(format_cell, row)) + " |"
                 for row in table[list(columns)].itertuples(index=False, name=None))
    return "\n".join(lines)


def _write_report(plan, kind, work, coverage, contributions, photo_rows, checks, resources):
    region = coverage.loc[coverage.region.isin(plan.regions)].copy()
    region["coverage_percent"] = 100 * region["coverage"]
    buildings = coverage.loc[coverage.region.isin(plan.buildings)].copy()
    buildings["coverage_percent"] = 100 * buildings["coverage"]
    surroundings = coverage.loc[coverage.region.str.endswith("_entorno")].copy()
    surroundings["building"] = surroundings["region"].str.removesuffix("_entorno")
    main_photos = contributions.loc[contributions.region == "main"].copy()
    main_photos["share_percent"] = 100 * main_photos["share_valid"]
    measured = checks.loc[checks.status == "measured"].copy()
    geometry = plan.grid
    xmin, ymin, xmax, ymax = geometry.bounds
    height, width = geometry.shape
    gsd = photo_rows.loc[photo_rows.region == "main"].copy()
    gsd["nominal_gsd_cm"] = gsd["gsd_metres"] * 100
    base_gsd = 580 * CAM.pixel_mm / CAM.f_mm * 100
    scope = "Piloto C01" if kind == "pilot" else "Produção C01–C08"
    text = [
        f"# Etapa 10 — {scope} de geração de ortofotos convencionais",
        "Cada ortoimagem usa a cota bilinear do MDT aprovado, a colinearidade direta com orientação fixa e a "
        "inversão de Brown verificada pela correção em sentido inverso. A intensidade de cada canal RGB é "
        "reamostrada uma vez, por interpolação bilinear em Float64 no JPEG original, e arredondada para UInt8. "
        "Em cada pixel válido, o mosaico usa a fotografia de menor ângulo em relação à vertical local. "
        "O menor código global de fotografia resolve empates exatos.",
        f"A grade comum tem {width} colunas × {height} linhas e passo de {geometry.resolution:.2f} m. "
        f"A extensão vai de X {xmin:.2f} a {xmax:.2f} m e de Y {ymin:.2f} a {ymax:.2f} m. A transformação "
        f"afim é `{tuple(geometry.transform)[:6]}`. A primeira linha contém os centros mais ao norte no Y local. "
        "As áreas usam o recorte exato do pixel nos polígonos. As máscaras internas do GeoTIFF preservam "
        "os pixels pretos válidos. A banda de quantidade conta fotografias com projeção e suporte bilinear elegíveis.",
        "## Cobertura e ângulos",
        _md_table(region, {
            "experiment": "Config.", "region": "Região", "area_m2": "Área (m²)", "valid_area_m2": "Válida (m²)",
            "coverage_percent": "Cobertura (%)", "valid_pixels": "Pixels válidos",
            "no_terrain_pixels": "Sem MDT", "no_projection_pixels": "Sem foto válida",
            "angle_median_deg": "Ângulo P50 (°)", "angle_p95_deg": "Ângulo P95 (°)", "seam_length_m": "Costuras (m)",
        }),
        "## Fotografias contribuintes e GSD nominal",
        f"A aproximação H·p/f fornece {base_gsd:.2f} cm para H = 580 m. As estimativas por fotografia usam a diferença "
        "entre a cota do centro perspectivo e a mediana do MDT na região principal. O passo da grade, o GSD nominal, "
        "a resolução efetiva e a exatidão planimétrica representam grandezas distintas.",
        _md_table(gsd, {"experiment": "Config.", "photo": "Foto", "valid_pixels": "Pixels válidos da ortoimagem",
                        "nominal_gsd_cm": "GSD (cm)", "angle_median_deg": "Ângulo P50 (°)",
                        "angle_p95_deg": "Ângulo P95 (°)", "processing_seconds": "Tempo (s)"}),
        _md_table(main_photos, {"experiment": "Config.", "image": "Foto", "source_code": "Código",
                                "area_m2": "Área principal fornecida (m²)", "share_percent": "Fração válida (%)"}),
        "## Costuras e edificações",
        "O comprimento aproximado soma as arestas compartilhadas por pixels válidos com fontes diferentes. "
        "Uma costura dentro do contorno diagnóstico identifica um trecho a inspecionar quanto à continuidade "
        "das bordas, à duplicação ou ao desaparecimento aparente de feições. As ortoimagens individuais conservam "
        "as duas projeções do piloto para essa inspeção. A cobertura geométrica admite oclusões reais e preserva "
        "o deslocamento de relevo da retificação sobre o MDT.",
        _md_table(buildings, {
            "experiment": "Config.", "region": "Edificação", "coverage_percent": "Cobertura (%)",
            "sources": "Fontes", "seam_length_m": "Costuras (m)", "angle_p95_deg": "Ângulo P95 (°)",
            "mdt_median_m": "Mediana MDT (m)", "mdt_ring_median_m": "Entorno MDT (m)",
            "mdt_distance_p95_m": "Distância P95 às amostras (m)",
        }),
        "As métricas do MDT nessa tabela usam a grade original de 0,50 m. A coluna de entorno usa um anel de 5 m. "
        "O contraste de cotas e o suporte na E04 ajudam a interpretar os indícios de cobertura elevada "
        "incorporada ao terreno, que pode reduzir o deslocamento aparente da edificação.",
        "A proveniência e as costuras ao redor de cada contorno foram medidas em um anel de 6 m no contexto.",
        _md_table(surroundings, {
            "experiment": "Config.", "building": "Edificação", "sources": "Fontes no entorno",
            "contributing_photos": "Fotos contribuintes", "seam_length_m": "Costuras no entorno (m)",
        }),
        "## Limitações da 09C",
        *[f'- **{name}** — {plan.limitations[name]}' for name in sorted(region.experiment.unique()) if name in plan.limitations],
        "## Verificação independente",
        "A consulta de domínio usa as posições levantadas. A discrepância planimétrica só é registrada após "
        "a confirmação de um clique. O recorte usa apenas um entorno aproximado, sem marcador de referência. "
        "A leitura nominal de meio pixel equivale a 2,5 cm na grade de 5 cm. Uma posição independente é insuficiente "
        "para estimar a exatidão global, mesmo quando observada em várias ortofotos.",
        _md_table(checks, {"experiment": "Config.", "point_id": "Ponto", "inside_context": "No contexto",
                           "reference_pixel_valid": "Pixel de referência válido", "status": "Estado"}),
    ]
    if not measured.empty:
        text.append(_md_table(measured, {"experiment": "Config.", "point_id": "Ponto", "image": "Fonte",
                                         "delta_x_m": "ΔX (m)", "delta_y_m": "ΔY (m)", "distance_m": "dXY (m)"}))
    text += [
        "## Recursos e arquivos",
        _md_table(resources, {"experiment": "Config.", "processing_seconds": "Processamento (s)",
                              "terrain_seconds": "Leitura e amostragem do MDT (s)", "peak_rss_mib": "Pico RSS (MiB)",
                              "tiff_mib": "GeoTIFFs (MiB)", "tile_size": "Lado do bloco (px)"}),
        "- Visão geral com a região principal e escala gráfica. [Ortofotos](figures/10-visao-geral.pdf)",
        "- Proveniência, ângulos, quantidade de fotografias e linhas de costura. [Proveniência](figures/10-proveniencia.pdf)",
        "- Entorno das cinco edificações e diagnóstico local de suporte altimétrico. "
        "[Edificações](figures/10-edificacoes.pdf) · [E04](figures/10-e04.pdf)",
        "- Cobertura, frações por fotografia, distribuição dos ângulos e número de fotos elegíveis. "
        "[Cobertura](tables/cobertura.csv) · [Contribuições](tables/contribuicoes.csv) · "
        "[Ângulos](tables/angulos.csv) · [Elegibilidade](tables/elegibilidade.csv)",
        "- Métricas das ortoimagens individuais e estados da verificação planimétrica. "
        "[Ortoimagens](tables/ortoimagens.csv) · [Pontos independentes](tables/pontos-verificacao.csv)",
    ]
    if (work / "figures" / "10-pontos-verificacao.pdf").is_file():
        text.append("- Recortes de localização para as medições independentes. [Pontos](figures/10-pontos-verificacao.pdf)")
    if (work / "figures" / "10-verificacao-planimetrica.pdf").is_file():
        text.append("- Magnitudes e vetores das discrepâncias medidas. [Verificação planimétrica](figures/10-verificacao-planimetrica.pdf)")
    if kind == "pilot":
        text += [
            "## Decisão do piloto",
            "No notebook 10, ative `review_pilot` para consultar o relatório e os painéis. Use `POLICY_SELECTION` "
            "para registrar sua decisão, com o ID deste relatório, revisor e justificativa. A produção depende "
            "da aprovação do piloto.",
        ]
    (work / "relatorio.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


def _article_variables(plan, work, coverage, checks, resources, photos):
    height, width = plan.grid.shape
    values = dict(orthoResolutionMetres=plan.grid.resolution, orthoGridRows=height, orthoGridColumns=width,
                  orthoNominalHalfPixelMetres=plan.grid.resolution / 2)
    suffixes = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight")
    digits = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
    for name, suffix in zip(EXPERIMENTS, suffixes, strict=True):
        main = coverage.loc[(coverage.experiment == name) & (coverage.region == "main")].iloc[0]
        context = coverage.loc[(coverage.experiment == name) & (coverage.region == "context")].iloc[0]
        gsd = photos.loc[(photos.experiment == name) & (photos.region == "main"), "gsd_metres"]
        time = resources.loc[resources.experiment == name, "processing_seconds"].iloc[0]
        buildings = coverage.loc[(coverage.experiment == name) & coverage.region.isin(plan.buildings)]
        prefix = "orthoConfiguration" + suffix
        fields = dict(MainCoveragePercent=100 * main.coverage, ContextCoveragePercent=100 * context.coverage,
                      ContributingPhotos=main.contributing_photos, SeamLengthMetres=main.seam_length_m,
                      NominalMedianGsdMetres=float(gsd.median()), AngleMedianDegrees=main.angle_median_deg,
                      AnglePNinetyFiveDegrees=main.angle_p95_deg, ElapsedSeconds=time,
                      BuildingsWithValidPixels=int((buildings.valid_pixels > 0).sum()))
        values.update({prefix + key: value for key, value in fields.items()})
        measured = checks.loc[(checks.experiment == name) & (checks.status == "measured")]
        for point in measured.itertuples(index=False):
            digits_label = "".join(digits[int(char)] for char in str(point.point_id))
            values.update({prefix + "Point" + digits_label + key: value for key, value in
                           (("DeltaXMetres", point.delta_x_m), ("DeltaYMetres", point.delta_y_m),
                            ("DistanceMetres", point.distance_m))})
    with redirect_stdout(StringIO()):
        for name, value in values.items():
            if pd.notna(value) and np.isfinite(value):
                save_variable_as_tex(name, value, work / "variables" / f"10_{name}.tex", precision=4, rebuild=False)


def _build_report(plan, kind, runs, work, checks):
    tables, figures = work / "tables", work / "figures"
    tables.mkdir()
    coverage, photos, contrib, angles, eligibility, resources = [], [], [], [], [], []
    for name, run in sorted(runs.items()):
        rows, from_photos, distributions, views, seams = _spatial_tables(plan, name, run)
        coverage.extend(rows)
        contrib.extend(from_photos)
        angles.extend(distributions)
        eligibility.extend(views)
        photos.extend(_photo_rows(name, run))
        data = run.manifest["result"]["resources"]
        peak = data["python_sampled_peak_rss_bytes"]
        resources.append(dict(experiment=name, processing_seconds=data["processing_seconds"],
                              terrain_seconds=data["terrain_seconds"], tile_size=data["tile_size"],
                              geotiff_threads=data["geotiff_threads"], tiff_mib=data["tiff_bytes"] / 2**20,
                              peak_rss_mib=peak / 2**20 if peak is not None else None,
                              max_angle_rounding_deg=run.manifest["result"]["max_angle_float32_rounding_degrees"]))
        if name == PILOT_EXPERIMENT:
            _provenance_figure(plan, run, seams, figures)
    coverage, photos, contrib, checks, resources = map(pd.DataFrame, (coverage, photos, contrib, checks, resources))
    for filename, table in (
        ("cobertura", coverage), ("ortoimagens", photos), ("contribuicoes", contrib), ("angulos", pd.DataFrame(angles)),
        ("elegibilidade", pd.DataFrame(eligibility)), ("pontos-verificacao", checks), ("recursos", resources)
    ):
        table.to_csv(tables / f"{filename}.csv", index=False)
    _overview(plan, runs, figures)
    _building_tiles(plan, runs, figures, kind)
    _e04_figure(plan, runs, figures)
    check_rows = checks.to_dict("records")
    progress = check_point_progress(check_rows)
    _check_figure(plan, runs, check_rows, figures)
    if kind == "production" and progress["all_check_points_reviewed"]:
        _check_discrepancies(check_rows, figures)
    _write_report(plan, kind, work, coverage, contrib, photos, checks, resources)
    if kind == "production":
        _article_variables(plan, work, coverage, checks, resources, photos)
    return progress | dict(
        evaluated_experiments=len(runs), seamline_diagnostics_available=True,
        building_regions_evaluated=int(coverage.region.isin(plan.buildings).sum()) == len(runs) * len(plan.buildings),
        independent_points_in_domain=int(checks.loc[checks.inside_context, "point_id"].nunique()),
        independent_points_measured=int(checks.loc[checks.status == "measured", "point_id"].nunique()),
    )


def orthophoto_report(plan, kind):
    """Consolidate the designated pilot or complete production without changing scientific outputs."""
    plan.require_ready()
    runs, failures = collect_runs(plan, kind)
    expected = 1 if kind == "pilot" else len(EXPERIMENTS)
    if failures or len(runs) != expected:
        raise ValueError(f"O relatório {kind} exige {expected} execução(ões) vigente(s).")
    checks = point_inventory(plan, runs)
    request = dict(
        stage="10_orthophoto_report", kind=kind, grid=plan.grid.record(), runs=run_references(plan.paths, runs),
        building_wkt={name: polygon.wkt for name, polygon in plan.buildings.items()}, mdt_limitations=plan.limitations,
        diagnostic_code=file_record(Path(__file__))["sha256"], check_measurements=check_point_references(plan, checks),
        verification_code=file_record(Path(verificacao_ortofotos.__file__))["sha256"],
    )
    if kind == "production":
        request["policy_id"] = identity(load_policy(plan))
    base = plan.diagnostics / "reports" / kind
    with locked_update(plan.paths, base / ".update") as update:
        report = _publish_artifact(base, request, lambda work, _: _build_report(plan, kind, runs, work, checks))
        _write_pointer(update, base / "current.json", _reference(plan.paths, report.path))
    return report


def current_report(plan, kind, runs):
    """Read the consolidation for this exact product set."""
    folder = plan.diagnostics / "reports" / kind
    pointer = folder / "current.json"
    if not pointer.is_file():
        return None
    path = _check_reference(plan.paths, read_json(pointer))
    if path.parent.parent != folder:
        raise ValueError("O relatório aponta para outro diretório da etapa 10.")
    report = _artifact(path.parent)
    request = report.manifest["request"]
    if (request["stage"] == "10_orthophoto_report" and request["kind"] == kind
            and request["grid"] == plan.grid.record() and request["runs"] == run_references(plan.paths, runs)):
        return report
    return None
