"""Build the comparative 09C reports and their scientific figures."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.ndimage import label
import shapely

from . import interpolacao_terreno as interpolation
from .armazenamento import file_record, locked_update, read_json
from .catalogo_produtos import EXPERIMENTS, _check_reference
from .etapa_09a import PILOT_EXPERIMENTS, _write_pointer, load_arrays
from .filtragem_nuvens import _artifact, _publish_artifact
from .latex_utils import save_variable_as_tex
from .modelos_digitais_terreno import CANDIDATES, CELL_FILE, CV_FILE, TIN_FILE, read_ground, read_mdt_rasters
from .plotting import plot_polygon_boundaries
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference
from .revisao_mdt import collect_runs, load_policy, run_references
from .visualizacao_terreno import DEFAULT_PROFILES, _map_axes, _rgb, _save, profile_table

CHECK_POINTS = Path("data/results/07_intersecao_fotogrametrica/07b_check_point_discrepancies.csv")
PROFILE_COLOURS = ("#17617a", "#b34a19")


def comparison_table(runs):
    """Summarize area-based coverage, elevations and diagnostic tails."""
    rows = []
    for (name, candidate), run in sorted(runs.items()):
        result = run.manifest["result"]
        for region, values in result["regions"].items():
            rows.append(dict(
                experiment=name, candidate=candidate, region=region, run=run.id, spacing_m=CANDIDATES[candidate],
                **{key: values[key] for key in ("original_points", "representatives", "used_triangles",
                                               "reduction_fraction", "area_m2", "valid_area_m2",
                                               "nodata_area_m2", "direct_valid_area_m2", "gap_valid_area_m2")},
                vertices=result["triangulation"]["vertices"], triangles=result["triangulation"]["triangles"],
                coverage_pct=100 * values["coverage"], source_min_m=values["source_z"]["min"],
                source_p001_m=values["source_z"]["p001"], median_min_m=values["cell_z"]["min"],
                mdt_min_m=values["elevation"]["min"], mdt_p001_m=values["elevation"]["p001"],
                mdt_median_m=values["elevation"]["median"], mdt_max_m=values["elevation"]["max"],
                iqr_p99_m=values["iqr"]["p99"], neighbor_delta_min_m=values["neighbor_delta"]["min"],
                neighbor_delta_max_m=values["neighbor_delta"]["max"],
                distance_p95_m=values["distance"]["p95"], distance_max_m=values["distance"]["max"],
                max_edge_p95_m=values["max_edge"]["p95"], max_edge_m=values["max_edge"]["max"],
                slope_p95_deg=values["slope"]["p95"], slope_p99_deg=values["slope"]["p99"],
                slope_max_deg=values["slope"]["max"],
                cv_rmse_m=result["cross_validation"]["pooled"]["rmse"],
                cv_valid_pct=100 * result["cross_validation"]["pooled"]["valid_fraction"],
                elapsed_s=result["resources"]["elapsed_seconds"],
                reading_s=result["resources"]["reading_seconds"],
                cv_s=result["resources"]["cross_validation_seconds"],
                peak_rss_mib=(result["resources"]["python_sampled_peak_rss_bytes"] or 0) / 2**20,
                max_rounding_m=result["maximum_float32_rounding"]["elevation"],
            ))
    return pd.DataFrame(rows)


def _distribution_table(runs):
    rows = []
    for (name, candidate), run in sorted(runs.items()):
        result = run.manifest["result"]
        base = dict(experiment=name, candidate=candidate)
        for region, data in result["regions"].items():
            rows.extend(base | dict(region=region, metric=metric) | values
                        for metric, values in data.items() if isinstance(values, dict))
        rows.extend(base | dict(region="full_tin", metric=metric) | result["triangulation"][metric]
                    for metric in ("edges", "areas"))
    return pd.DataFrame(rows)


def _cv_tables(runs, kind):
    rows, paired = [], []
    for (name, candidate), run in sorted(runs.items()):
        cv = run.manifest["result"]["cross_validation"]
        rows.extend(dict(experiment=name, candidate=candidate, occupied_blocks=cv["occupied_blocks"]) | result
                    for result in [dict(fold="all") | cv["pooled"], *cv["partitions"]])
    if kind == "pilot":
        for name in PILOT_EXPERIMENTS:
            a, b = (runs[name, candidate] for candidate in CANDIDATES)
            with np.load(a.directory / CV_FILE) as first, np.load(b.directory / CV_FILE) as second:
                x, y = first["samples"], second["samples"]
                if (not np.array_equal(x[:, :4], y[:, :4])
                        or not np.array_equal(first["block_assignment"], second["block_assignment"])):
                    raise ValueError(f"As amostras de validação dos candidatos divergem em {name}.")
            common = np.isfinite(x[:, -1]) & np.isfinite(y[:, -1])
            for candidate, data in zip(CANDIDATES, (x, y), strict=True):
                paired.append(dict(experiment=name, candidate=candidate, total_sites=len(data))
                              | interpolation.residual_metrics(data[common, -1]))
    return pd.DataFrame(rows), pd.DataFrame(paired)


def _layer_statistics(plan, terrain, cells, areas, limits):
    """Measure diagnostic regions and retain the coordinates of notable tails."""
    grid = plan.raster
    rows, alerts = [], []
    distances, edges = terrain["distance"], terrain["max_edge"]
    valid = terrain["valid"]
    direct = terrain["direct"]
    limited = valid & ~direct & ((distances > limits[0]) | (edges > limits[1]))
    for name, fraction in areas.items():
        domain = fraction > 0
        covered = valid & domain
        area = float(fraction.sum())
        occupied = covered & direct
        missing = domain & ~valid
        gaps = covered & ~direct
        group, count = label(gaps)
        gap_areas = np.bincount(group[gaps], weights=fraction[gaps], minlength=count + 1)
        stats = dict(region=name, area_m2=area, valid_area_m2=float(fraction[covered].sum()),
                     no_data_area_m2=float(fraction[missing].sum()),
                     direct_area_m2=float(fraction[occupied].sum()), gap_area_m2=float(fraction[gaps].sum()),
                     limited_gap_area_m2=float(fraction[domain & limited].sum()),
                     largest_connected_gap_m2=float(gap_areas.max(initial=0)))
        stats["coverage_pct"] = 100 * stats["valid_area_m2"] / area if area else np.nan
        for field in ("distance", "max_edge", "triangle_area"):
            for domain_name, mask in [("valid", covered), ("domain", domain)] if field == "distance" else [("valid", covered)]:
                values = interpolation.describe(terrain[field][mask])
                stats.update({f"{field}_{domain_name}_{quantile}": values[quantile]
                              for quantile in ("median", "p95", "p99", "max")})
        rows.append(stats)

    xyz = cells["xyz"]
    plot_centers = grid.centers()
    fields = (
        ("median_min", xyz[:, 2], xyz, np.argmin), ("median_max", xyz[:, 2], xyz, np.argmax),
        ("iqr_max", cells["iqr"], xyz, np.argmax), ("mad_max", cells["mad"], xyz, np.argmax),
        ("neighbor_delta_min", cells["neighbor_delta"], xyz, np.argmin),
        ("neighbor_delta_max", cells["neighbor_delta"], xyz, np.argmax),
        ("slope_max", terrain["slope"].ravel(), plot_centers, np.argmax),
        ("max_edge", terrain["max_edge"].ravel(), plot_centers, np.argmax),
        ("distance_max_valid", np.where(valid, distances, np.nan).ravel(), plot_centers, np.argmax),
    )
    for region in ("main", "context"):
        polygon = getattr(grid, region)
        inside_cells = shapely.intersects_xy(polygon, xyz[:, 0], xyz[:, 1])
        for field, values, xy, extremum in fields:
            is_cell = xy is xyz
            domain = inside_cells if is_cell else areas[region].ravel() > 0
            candidates = np.flatnonzero(domain & np.isfinite(values))
            if len(candidates):
                index = candidates[extremum(values[candidates])]
                x, y = xy[index, :2]
                alerts.append(dict(
                    region=region, indicator=field, x_m=x, y_m=y, value=values[index],
                    z_m=xyz[index, 2] if is_cell else terrain["elevation"].ravel()[index],
                    points_in_cell=cells["count"][index] if is_cell else None,
                    adjacent_cells=cells["neighbors"][index] if is_cell else None,
                ))
    return rows, alerts, limited


def compare_surfaces(plan, datasets, kind):
    """Compare only jointly valid cells, including a common eight-surface domain."""
    if kind == "pilot":
        pairs = [(f"{name} · 1,00 − 0,50 m", (name, "09c-100"), (name, "09c-050"))
                 for name in PILOT_EXPERIMENTS]
    else:
        candidate = next(iter(datasets))[1]
        pairs = [(name, (name, candidate), ("C08", candidate)) for name in EXPERIMENTS if name != "C08"]
    shared = np.logical_and.reduce([data["valid"] for data in datasets.values()])
    maps, rows = {}, []
    for name, other, reference in pairs:
        a, b = datasets[other], datasets[reference]
        joint = a["valid"] & b["valid"]
        difference = np.where(joint, a["elevation"] - b["elevation"], np.nan)
        maps[name] = difference
        masks = [("pair", joint)]
        if kind == "production":
            masks.append(("all_eight", shared))
        for scope, area_mask in masks:
            for region, areas in plan.region_areas.items():
                take = (areas > 0) & area_mask
                values = difference[take]
                rows.append(dict(comparison=name, experiment=other[0], candidate=other[1],
                                 reference=f"{reference[0]}/{reference[1]}", region=region, scope=scope,
                                 common_area_m2=float(areas[take].sum()),
                                 rmse=float(np.sqrt(np.mean(values**2))) if len(values) else np.nan)
                            | interpolation.describe(values))
    return pd.DataFrame(rows), maps


def _restore_tin(run):
    with np.load(run.directory / TIN_FILE) as saved:
        tin = interpolation.TerrainTIN(saved["xyz"])
        if not np.array_equal(tin.simplices, saved["simplices"]):
            raise ValueError("A triangulação armazenada diverge da reconstrução para diagnóstico.")
    return tin


def _independent_checks(plan, tables, tins, datasets):
    """Evaluate the existing surveyed coordinates after the policy is fixed."""
    source = pd.read_csv(plan.paths.path(CHECK_POINTS, strict=True))
    surveyed = source.loc[source["reference_available"], ["point_id", "ref_x_m", "ref_y_m", "ref_z_m"]]
    if surveyed.empty or surveyed["point_id"].duplicated().any() or not np.isfinite(
        surveyed[["ref_x_m", "ref_y_m", "ref_z_m"]].to_numpy()
    ).all():
        raise ValueError("As referências independentes da 07B não puderam ser recuperadas.")
    rows = []
    for (name, candidate), tin in tins.items():
        tree = tin.tree()
        for point, x, y, z in surveyed.itertuples(index=False, name=None):
            xy = np.array([[x, y]])
            in_main = bool(shapely.intersects_xy(plan.raster.main, x, y))
            in_context = bool(shapely.intersects_xy(plan.raster.context, x, y))
            result = dict(experiment=name, candidate=candidate, point_id=point, x_m=x, y_m=y,
                          reference_z_m=z, inside_main=in_main, inside_context=in_context,
                          tin_valid=False, raster_valid=False, nearest_m=np.nan, tin_z_m=np.nan,
                          bilinear_z_m=np.nan, reference_minus_tin_m=np.nan,
                          reference_minus_raster_m=np.nan, raster_minus_tin_m=np.nan,
                          inside_building_outline=False, compatibility="fora do contexto",
                          nearby_representatives=0, local_z_p05_m=np.nan, local_z_p95_m=np.nan)
            if in_context:
                distance = tree.query(xy)[0][0]
                tin_z = tin.evaluate(xy)[0]
                raster_z = interpolation.bilinear_at_centers(datasets[name, candidate]["elevation"], plan.raster, xy)[0]
                under_building = any(shapely.intersects_xy(polygon, x, y)
                                     for polygon in plan.building_outlines.values())
                nearby = tree.query_ball_point(xy[0], plan.settings.block_size)
                p05, p95 = np.percentile(tin.vertices[nearby, 2], (5, 95)) if len(nearby) else (np.nan, np.nan)
                compatibility = (
                    "sob contorno, feição a investigar" if under_building else
                    "compatível com a faixa local, feição a confirmar em campo" if p05 <= z <= p95 else
                    "fora da faixa local P5–P95, feição a investigar" if len(nearby) else
                    "sem amostras na vizinhança diagnóstica"
                )
                result.update(
                    nearest_m=distance, tin_z_m=tin_z, tin_valid=bool(np.isfinite(tin_z)),
                    bilinear_z_m=raster_z, raster_valid=bool(np.isfinite(raster_z)),
                    reference_minus_tin_m=z - tin_z, reference_minus_raster_m=z - raster_z,
                    raster_minus_tin_m=raster_z - tin_z, inside_building_outline=under_building,
                    compatibility=compatibility, nearby_representatives=len(nearby),
                    local_z_p05_m=p05, local_z_p95_m=p95,
                )
            rows.append(result)
    result = pd.DataFrame(rows)
    result.to_csv(tables / "verificacao-independente.csv", index=False)
    return result


def _profile_coordinates(xyz, profile):
    unit = profile.vector / profile.length
    delta = xyz[:, :2] - profile.start
    length = delta @ unit
    strip = (length >= 0) & (length <= profile.length) & (np.abs(delta @ (-unit[1], unit[0])) <= profile.width_metres / 2)
    return length[strip], xyz[strip, 2]


def _profiles(plan, tins, cells, tables, profiles):
    raw_tables, surface_tables, raw_plot, candidate_plot = [], [], {}, {}
    for name in sorted({name for name, _ in tins}):
        points, _ = read_ground(plan, name)
        for profile in profiles:
            distance, z = _profile_coordinates(points, profile)
            summary = profile_table(profile, distance, z, plan.raster.resolution)
            raw_tables.append(summary.assign(experiment=name, profile=profile.name))
            sample = np.unique(np.r_[np.linspace(0, len(z) - 1, min(1600, len(z)), dtype=int),
                                     [z.argmin(), z.argmax()] if len(z) else []]).astype(int)
            raw_plot[name, profile.name] = distance[sample], z[sample], summary
        del points
        for (other, candidate), tin in tins.items():
            if other != name:
                continue
            for profile in profiles:
                d = np.linspace(0, profile.length, 1 + int(np.ceil(2 * profile.length / plan.raster.resolution)))
                xy = profile.start + (d / profile.length)[:, None] * profile.vector
                inside = shapely.intersects_xy(plan.raster.context, xy[:, 0], xy[:, 1])
                z = np.where(inside, tin.evaluate(xy), np.nan)
                occupied = cells[name, candidate]["keys"]
                direct = inside & interpolation.observed_cells(xy, plan.metric_grid(CANDIDATES[candidate]), occupied)
                valid = np.isfinite(z)
                rep_x, rep_z = _profile_coordinates(tin.vertices, profile)
                candidate_plot[name, candidate, profile.name] = d, z, direct, rep_x, rep_z
                surface_tables.append(pd.DataFrame(dict(experiment=name, candidate=candidate, profile=profile.name,
                                                        distance_m=d, x_m=xy[:, 0], y_m=xy[:, 1],
                                                        z_m=z, direct=direct, valid=valid)))
    pd.concat(raw_tables).to_csv(tables / "perfis-terreno.csv", index=False)
    pd.concat(surface_tables).to_csv(tables / "perfis-tin.csv", index=False)
    return raw_plot, candidate_plot


def _plot_map(ax, plan, data, title, cmap, norm):
    image = ax.imshow(data, extent=plan.raster.extent, origin="upper", cmap=cmap, norm=norm,
                      interpolation="nearest")
    _map_axes(ax, plan.raster)
    for polygon in plan.building_outlines.values():
        plot_polygon_boundaries(ax, polygon, color="#432a3e", linewidth=0.55)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    return image


def _norm(values, bounds=(2, 98)):
    pool = np.concatenate([x[np.isfinite(x)] for x in values])
    low, high = np.percentile(pool, bounds) if len(pool) else (0, 1)
    return Normalize(low, high if high > low else low + 1)


def _surfaces_figure(plan, datasets, cells):
    names = sorted({name for name, _ in datasets})
    candidates = sorted({candidate for _, candidate in datasets})
    fig, axes = plt.subplots(len(names), 1 + 2 * len(candidates), squeeze=False,
                             figsize=(3.05 * (1 + 2 * len(candidates)), 2.9 * len(names)), layout="constrained")
    norm = _norm([data["elevation"] for data in datasets.values()])
    colours = plt.get_cmap("terrain").with_extremes(bad="#eae8e4", under="#4c234f", over="#b54839")
    for row, name in zip(axes, names, strict=True):
        _rgb(row[0], plan.terrain.grid, load_arrays(plan.analyses[name]))
        row[0].set_title(f"{name} · RGB da 09A", fontsize=9)
        row[0].tick_params(labelsize=7)
        for index, candidate in enumerate(candidates):
            xyz = cells[name, candidate]["xyz"]
            ax = row[2 * index + 1]
            ax.scatter(*xyz[:, :2].T, c=xyz[:, 2], s=1.1, cmap=colours, norm=norm, rasterized=True)
            _map_axes(ax, plan.raster)
            ax.set_title(f"{candidate} · Medianas", fontsize=9)
            ax.tick_params(labelsize=7)
            image = _plot_map(row[2 * index + 2], plan, datasets[name, candidate]["elevation"],
                              f"{candidate} · MDT", colours, norm)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Cota (m)", extend="both", shrink=0.82)
    fig.suptitle(f"Elevação em escala comum · P2 a P98 dos pixels válidos ({norm.vmin:.2f} a {norm.vmax:.2f} m)")
    return fig


def _support_figure(plan, datasets, limited, limits):
    norms = {field: _norm([np.where(d["valid"], d[field], np.nan) for d in datasets.values()], (0, 98))
             for field in ("slope", "distance", "max_edge")}
    colors = ("#f0ebe4", "#28766d", "#ffd170", "#be4a51")
    category = ListedColormap(colors)
    status_norm = BoundaryNorm(np.arange(-0.5, 4.5), len(colors))
    fig, axes = plt.subplots(len(datasets), 5, squeeze=False, figsize=(15.2, 2.8 * len(datasets)), layout="constrained")
    images = {}
    for row, (pair, data) in zip(axes, sorted(datasets.items()), strict=True):
        name, candidate = pair
        east, north = interpolation.surface_gradients(data["elevation"], plan.raster.resolution)
        # Illumination at azimuth 315° and altitude 45°, expressed in local XY.
        shade = np.maximum(0, (0.5 * east - 0.5 * north + 2**-0.5) / np.sqrt(1 + east**2 + north**2))
        _plot_map(row[0], plan, shade, f"{name} / {candidate} · Relevo", "gray", Normalize(0, 1))
        for ax, field, title, cmap in zip(row[1:4], ("slope", "distance", "max_edge"),
                                         ("Declividade", "Distância", "Aresta máxima"),
                                         ("magma", "viridis", "cividis"), strict=True):
            values = np.where(data["valid"], data[field], np.nan)
            images[field] = _plot_map(ax, plan, values, title, cmap, norms[field])
        regions = np.where(data["context"], np.where(data["valid"], np.where(data["direct"], 1, 2), 0), np.nan)
        regions[limited[pair]] = 3
        _plot_map(row[4], plan, regions, "Validade e suporte", category, status_norm)
    for index, (field, unit) in enumerate(zip(images, ("°", "m", "m"), strict=True), start=1):
        fig.colorbar(images[field], ax=axes[:, index].tolist(), location="bottom", shrink=0.8, extend="max",
                     label=f"{unit} · até {norms[field].vmax:.2f} (P98)")
    fig.legend(handles=[Patch(color=color, label=name) for color, name in zip(
        colors, ("Sem interpolação", "Célula observada", "Lacuna interpolada", "Lacuna com suporte limitado"), strict=True
    )], loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle(f"Suporte limitado em lacunas · distância > {limits[0]:.2f} m ou aresta > {limits[1]:.2f} m (P95 conjunto)")
    return fig


def _profile_figure(raw, candidates, profiles, names, step_metres):
    fig, axes = plt.subplots(len(names), len(profiles), figsize=(4.85 * len(profiles), 2.55 * len(names)),
                             squeeze=False, sharey="col", layout="constrained")
    for row, name in zip(axes, names, strict=True):
        for ax, profile in zip(row, profiles, strict=True):
            distance, height, summary = raw[name, profile.name]
            ax.scatter(distance, height, s=3, color=".35", alpha=0.16, rasterized=True, label="Pontos 09B")
            starts = np.arange(np.ceil(profile.length / step_metres)) * step_metres
            centers = (starts + np.minimum(starts + step_metres, profile.length)) / 2
            bins = np.floor(summary.distance_m / step_metres).to_numpy(dtype=int)
            medians = np.full(len(centers), np.nan)
            medians[bins] = summary["median"]
            ax.plot(centers, medians, color=".4", linewidth=0.65, alpha=0.65)
            selected = [(candidate, data) for (experiment, candidate, slug), data in candidates.items()
                        if experiment == name and slug == profile.name]
            for (candidate, (d, z, direct, rx, rz)), colour in zip(selected, PROFILE_COLOURS):
                ax.scatter(rx, rz, marker=".", color=colour, s=8, alpha=0.55, rasterized=True)
                ax.plot(d, z, color=colour, linewidth=1.2, linestyle=":", label=candidate)
                ax.plot(d, np.where(direct, z, np.nan), color=colour, linewidth=1.35)
                ax.scatter(d[~np.isfinite(z)], np.full((~np.isfinite(z)).sum(), 0.03), marker="|",
                           s=13, color=colour, alpha=0.45, transform=ax.get_xaxis_transform())
            ax.set(xlabel="Distância (m)", ylabel="Cota (m)", xlim=(0, profile.length),
                   title=f"{name} · {profile.name}")
            ax.grid(alpha=0.15)
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle("Perfis do TIN · pontos nas faixas 09A · linha pontilhada em lacunas · marcas inferiores em NoData")
    return fig


def _differences_figure(plan, maps, kind):
    halves = [np.abs(values) for values in maps.values()]
    limit = max(0.01, _norm(halves, (0, 98)).vmax)
    fig, axes = plt.subplots(1 if kind == "pilot" else 2, 3 if kind == "pilot" else 4, squeeze=False,
                             figsize=(12.8, 4.1 if kind == "pilot" else 7.1), layout="constrained")
    for ax, (name, data) in zip(axes.ravel(), maps.items()):
        cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#eae8e4")
        image = _plot_map(ax, plan, data, name, cmap, TwoSlopeNorm(0, -limit, limit))
    for ax in axes.ravel()[len(maps):]:
        ax.set_visible(False)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Diferença de cota (m)", shrink=0.85, extend="both")
    reference = "Agregação de 1,00 m menos 0,50 m" if kind == "pilot" else "Cada configuração menos C08"
    fig.suptitle(f"{reference} · pixels válidos em ambos · escala visual ±{limit:.2f} m (P98 absoluto)")
    return fig


def _markdown_table(table, columns):
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}".replace(".", ",")
        return str(value)

    head = "| " + " | ".join(columns.values()) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(map(cell, row)) + " |"
            for row in table[list(columns)].itertuples(index=False, name=None)]
    return "\n".join((head, divider, *rows))


def _report_text(plan, kind, work, comparison, buildings, differences, cv, paired, checks, limits):
    main = comparison.loc[comparison.region == "main"].copy()
    main["reduction_pct"] = 100 * main["reduction_fraction"]
    grid = plan.raster
    expected = "Pilotos" if kind == "pilot" else "Produção"
    common_grid = ", ".join(f"{value:.2f}" for value in grid.bounds)
    width, height = grid.shape[1], grid.shape[0]
    time_s = main["elapsed_s"].sum()
    peak = main["peak_rss_mib"].max()
    text = [
        f"# 09C — {expected} de geração dos MDTs",
        "Cada superfície usa exclusivamente os pontos da classe 2 da classificação E aprovada para a sua configuração. "
        "A mediana de X, Y e Z representa uma célula ocupada e pode corresponder a uma posição que não foi medida. "
        "Todas as células ocupadas participam com o mesmo peso. O TIN de Delaunay em XY fornece cotas interpoladas "
        "linearmente nos centros dos pixels. O exterior do envoltório recebe NoData.",
        f"A grade comum tem {width} colunas × {height} linhas, resolução de {grid.resolution:.2f} m, "
        f"origem de alinhamento {grid.metric.origin} e extensão XY de ({common_grid}) m. "
        "A primeira linha é a mais ao norte em Y local. O cálculo de área usa a interseção exata "
        "do pixel com cada polígono. As distribuições das cotas e do suporte do TIN usam pixels válidos. "
        "A resolução indica o espaçamento da grade.",
        "## Região principal",
        _markdown_table(main, {
            "experiment": "Config.", "candidate": "Candidato", "representatives": "Medianas",
            "reduction_pct": "Redução (%)", "coverage_pct": "Área válida (%)", "mdt_min_m": "Mín. (m)",
            "mdt_p001_m": "P0,1 (m)", "mdt_max_m": "Máx. (m)", "distance_p95_m": "Dist. P95 (m)",
            "max_edge_p95_m": "Aresta P95 (m)", "slope_p99_deg": "Decliv. P99 (°)",
        }),
        "## Altimetria e suporte",
    ]
    for name, rows in main.groupby("experiment", sort=True):
        if not rows["mdt_min_m"].notna().any():
            text.append(f"- **{name}** — região principal sem cotas interpoladas.")
            continue
        lowest = rows.loc[rows["mdt_min_m"].idxmin()]
        slopes = rows["slope_p99_deg"].dropna()
        greatest = rows.loc[slopes.idxmax()] if len(slopes) else None
        text.append(
            f"- **{name}** — mínimo original {lowest.source_min_m:.2f} m, mínima mediana {lowest.median_min_m:.2f} m "
            f"e mínimo interpolado de {lowest.mdt_min_m:.2f} m em `{lowest.candidate}`. "
            + (f"A maior declividade P99 foi {greatest.slope_p99_deg:.1f}° em `{greatest.candidate}`."
               if greatest is not None else "Os pixels válidos ficaram sem vizinhança suficiente para declividade.")
        )
    finite_distance = main["distance_p95_m"].dropna()
    weakest = main.loc[finite_distance.idxmax()] if len(finite_distance) else None
    roof = buildings.loc[buildings["distance_valid_p95"].idxmax()] if buildings["distance_valid_p95"].notna().any() else None
    text += [
        (f"O maior P95 de distância na região principal ocorreu em {weakest.experiment} / "
         f"`{weakest.candidate}` ({weakest.distance_p95_m:.2f} m). " if weakest is not None else "")
        + f"O mapa destaca lacunas que excedem {limits[0]:.2f} m de distância ou {limits[1]:.2f} m "
        "de aresta, os P95 conjuntos na região principal. Esses indicadores são diagnósticos. "
        "A maior componente usa conectividade por quatro vizinhos em células válidas sem observação direta.",
        "Os contornos E01–E05 foram usados para medir cobertura e suporte. "
        + (f"O maior P95 de distância sob um contorno ocorreu em {roof.experiment} / "
           f"`{roof.candidate}`, {roof.region} ({roof.distance_valid_p95:.2f} m). " if roof is not None else "")
        + "A área válida sem observação direta é apresentada por edificação. A área de células observadas "
        "depende do lado de agregação. Distâncias e arestas em metros ajudam a comparar o suporte das superfícies.",
        "## Validação cruzada espacial",
        f"Os blocos de {plan.settings.block_size:g} m usam {plan.settings.splits} partições determinadas pela semente "
        f"{plan.settings.seed}. Todos os pontos de um bloco retido saem do treinamento antes da agregação. "
        "A avaliação usa uma mediana observada por célula de 1 m em cada partição. "
        "Os resíduos são cota observada menos cota prevista. A EMQ agrupada usa os resíduos individuais das "
        "predições válidas. A classificação anterior à partição condiciona a avaliação à 09B.",
        _markdown_table(cv.loc[cv["fold"] == "all"], {
            "experiment": "Config.", "candidate": "Candidato", "occupied_blocks": "Blocos ocupados",
            "samples": "Amostras", "invalid_predictions": "Sem predição", "mean": "Média (m)",
            "mae": "EAM (m)", "rmse": "EMQ (m)", "mad": "MAD (m)",
        }),
    ]
    if not paired.empty:
        text += [
            "A comparação pareada usa as mesmas posições com predição válida nos dois candidatos.",
            _markdown_table(paired, {"experiment": "Config.", "candidate": "Candidato", "samples": "Amostras comuns",
                                     "mae": "EAM (m)", "rmse": "EMQ (m)"}),
        ]
    difference_rows = differences.loc[differences.region == "main"]
    text += [
        "## Diferenças sobre a área válida em comum",
        ("As diferenças são 09c-100 menos 09c-050 na mesma configuração."
         if kind == "pilot" else "C08 é a referência interna. As diferenças também são avaliadas onde os oito MDTs são válidos."),
        _markdown_table(difference_rows, {
            "comparison": "Comparação", "scope": "Máscara", "common_area_m2": "Área comum (m²)",
            "median": "Mediana (m)", "rmse": "EMQ das diferenças (m)", "p05": "P5 (m)", "p95": "P95 (m)",
        }),
        "## Recursos e exportação",
        f"Os processamentos sequenciais somaram {time_s:.1f} s. O maior RSS amostrado do processo Python "
        f"foi {peak:.0f} MiB, em intervalos de 0,25 s. O maior desvio de arredondamento da cota para Float32 "
        f"foi {main['max_rounding_m'].max():.2e} m. Os GeoTIFFs usam compressão DEFLATE, referencial cartesiano "
        "local em metros e NoData −9999 nas bandas contínuas.",
        "## Figuras e tabelas",
        "- Elevação, RGB e medianas, com P2 a P98 de cor comuns. [Superfícies](figures/09c-superficies.pdf)",
        "- Declividade, relevo, distâncias, arestas e validade. [Suporte](figures/09c-suporte.pdf)",
        "- Diferenças de cota em escala simétrica comum. [Diferenças](figures/09c-diferencas.pdf)",
        "- Métricas completas das regiões principal e de contexto. [Comparação](tables/comparacao.csv) · "
        "[Distribuições](tables/distribuicoes.csv) · [Alertas com coordenadas](tables/alertas.csv) · "
        "[Suporte por região e edifício](tables/suporte-regioes.csv) · [Partições de validação](tables/cv.csv)",
    ]
    if (work / "figures/09c-perfis.pdf").is_file():
        text.append("- Cotas observadas e interpoladas ao longo dos traçados de diagnóstico. [Perfis](figures/09c-perfis.pdf)")
    if kind == "pilot":
        text += [
            "## Escolha da política",
            "Compare as caudas altimétricas, as declividades, a extensão das lacunas, o suporte sob as edificações "
            "e os perfis em conjunto com os resíduos. Os pontos independentes ficam reservados para depois da escolha.",
            "No notebook 09C, use `review_pilot` e informe o identificador deste relatório, o candidato, "
            "seu nome e a justificativa em `POLICY_SELECTION` para registrar a decisão.",
        ]
    else:
        text += [
            "## Verificação independente",
            "A tabela distingue domínio, pertinência física, distâncias, TIN na coordenada exata e amostragem "
            "bilinear pelos centros válidos do GeoTIFF. A mesma posição repetida nos oito MDTs conta como um ponto "
            "independente. Uma única posição é insuficiente para caracterizar a exatidão global.",
            _markdown_table(checks.loc[checks.inside_context], {
                "experiment": "Config.", "point_id": "Ponto", "nearest_m": "Distância (m)",
                "tin_z_m": "TIN (m)", "bilinear_z_m": "Raster (m)",
                "reference_minus_raster_m": "Discrepância no raster (m)",
            }),
            "[Tabela de verificação independente](tables/verificacao-independente.csv)",
            "A disponibilização para a etapa 10 depende das decisões consolidadas da revisão.",
        ]
    (work / "relatorio.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


def _article_macros(plan, work, comparison, differences, checks):
    main = comparison.loc[comparison.region == "main"]
    values = dict(mdtResolutionMetres=plan.raster.resolution, mdtAggregationMetres=float(main.spacing_m.iloc[0]),
                  mdtIndependentPointsInContext=int(checks.loc[checks.inside_context, "point_id"].nunique()))
    suffixes = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight")
    for row, suffix in zip(main.itertuples(index=False), suffixes, strict=True):
        check = checks.loc[(checks.experiment == row.experiment) & checks.inside_context & checks.raster_valid]
        difference = differences.loc[(differences.experiment == row.experiment) & (differences.region == "main")
                                     & (differences.scope == "pair")]
        metrics = dict(
            Representatives=row.representatives, CoveragePercent=row.coverage_pct, DistancePNinetyFiveMetres=row.distance_p95_m,
            EdgePNinetyFiveMetres=row.max_edge_p95_m, MinimumMetres=row.mdt_min_m, MaximumMetres=row.mdt_max_m,
            MedianMetres=row.mdt_median_m, CrossValidationRMSEMetres=row.cv_rmse_m,
            CrossValidationValidPercent=row.cv_valid_pct, ElapsedSeconds=row.elapsed_s, PeakRSSMiB=row.peak_rss_mib,
            CheckDiscrepancyMetres=float(check.reference_minus_raster_m.iloc[0]) if len(check) == 1 else "n/d",
            DifferenceRMSEMetres=float(difference.rmse.iloc[0]) if len(difference) else 0,
        )
        values.update({f"mdtConfiguration{suffix}{metric}": value for metric, value in metrics.items()})
    with redirect_stdout(StringIO()):
        for macro, value in values.items():
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                value = "n/d"
            save_variable_as_tex(macro, value, work / "variables" / f"09c_{macro}.tex", rebuild=False, precision=3)


def _build_report(plan, kind, work, runs, profiles):
    tables = work / "tables"
    tables.mkdir()
    comparison = comparison_table(runs)
    comparison.to_csv(tables / "comparacao.csv", index=False)
    _distribution_table(runs).to_csv(tables / "distribuicoes.csv", index=False)
    cv, paired = _cv_tables(runs, kind)
    cv.to_csv(tables / "cv.csv", index=False)
    if not paired.empty:
        paired.to_csv(tables / "cv-pareada.csv", index=False)
    areas = plan.region_areas | {name: plan.raster.clipped_areas(polygon)
                                 for name, polygon in plan.building_outlines.items()}
    datasets, cells, tins = {}, {}, {}
    for pair, run in runs.items():
        data = read_mdt_rasters(run)
        east, north = interpolation.surface_gradients(data["elevation"], plan.raster.resolution)
        data["slope"] = np.degrees(np.arctan(np.hypot(east, north)))
        datasets[pair] = data
        tins[pair] = _restore_tin(run)
        with np.load(run.directory / CELL_FILE) as saved:
            cells[pair] = {name: saved[name] for name in ("xyz", "keys", "iqr", "mad", "neighbor_delta", "count", "neighbors")}
    valid_main = [data["valid"] & data["main"] for data in datasets.values()]
    limits = tuple(float(np.percentile(pool, 95)) if len(pool) else 0.0
                   for field in ("distance", "max_edge")
                   for pool in [np.concatenate([data[field][mask] for data, mask in zip(datasets.values(), valid_main)])])
    support, alerts, limited = [], [], {}
    for pair, data in datasets.items():
        rows, extremes, limited[pair] = _layer_statistics(plan, data, cells[pair], areas, limits)
        support.extend(dict(experiment=pair[0], candidate=pair[1]) | row for row in rows)
        alerts.extend(dict(experiment=pair[0], candidate=pair[1]) | row for row in extremes)
    support = pd.DataFrame(support)
    support.to_csv(tables / "suporte-regioes.csv", index=False)
    buildings = support.loc[support.region.isin(plan.building_outlines)]
    buildings.to_csv(tables / "edificacoes.csv", index=False)
    pd.DataFrame(alerts).to_csv(tables / "alertas.csv", index=False)
    differences, maps = compare_surfaces(plan, datasets, kind)
    differences.to_csv(tables / "diferencas.csv", index=False)

    checks = None
    if kind == "production":
        checks = _independent_checks(plan, tables, tins, datasets)
        _article_macros(plan, work, comparison, differences, checks)
    figures = work / "figures"
    _save(_surfaces_figure(plan, datasets, cells), figures, "09c-superficies")
    _save(_support_figure(plan, datasets, limited, limits), figures, "09c-suporte")
    if profiles:
        raw, candidate_profiles = _profiles(plan, tins, cells, tables, profiles)
        names = PILOT_EXPERIMENTS if kind == "pilot" else ("C01", "C02", "C03", "C04", "C08")
        _save(_profile_figure(raw, candidate_profiles, profiles, names, plan.raster.resolution), figures, "09c-perfis")
    _save(_differences_figure(plan, maps, kind), figures, "09c-diferencas")
    _report_text(plan, kind, work, comparison, buildings, differences, cv, paired, checks, limits)
    return dict(
        products_evaluated=len(runs), building_regions_evaluated=len(buildings) == len(runs) * 5,
        independent_check_points_evaluated=checks is not None,
        independent_points_in_context=(int(checks.loc[checks.inside_context, "point_id"].nunique())
                                       if checks is not None else None),
        support_diagnostic_p95=dict(distance_m=limits[0], max_edge_m=limits[1]),
    )


def mdt_report(plan, kind, *, profiles=DEFAULT_PROFILES):
    """Consolidate exact pilot or production products without altering their scientific identities."""
    plan.require_ready()
    runs, failures = collect_runs(plan, kind)
    expected = len(PILOT_EXPERIMENTS) * len(CANDIDATES) if kind == "pilot" else len(EXPERIMENTS)
    if failures or len(runs) != expected:
        raise ValueError(f"A consolidação {kind} exige os {expected} produtos vigentes.")
    opened = {name: _reference(plan.paths, plan.analyses[name].path) for name, _ in runs}
    request = dict(
        stage="09c_interpolation_report", kind=kind, runs=run_references(plan.paths, runs),
        grid=plan.raster.record(), building_wkt={name: polygon.wkt for name, polygon in plan.building_outlines.items()},
        diagnostic_code=file_record(Path(__file__))["sha256"], profiles=[profile.record() for profile in profiles],
        rgb_characterizations=opened,
    )
    if kind == "production":
        policy = load_policy(plan)
        request.update(policy_id=identity(policy),
                       check_points=_reference(plan.paths, plan.paths.path(CHECK_POINTS, strict=True)))
    base = plan.diagnostics / "reports" / kind
    with locked_update(plan.paths, base / ".update") as update:
        report = _publish_artifact(base, request, lambda work, _: _build_report(plan, kind, work, runs, profiles))
        _write_pointer(update, base / "current.json", _reference(plan.paths, report.path))
    return report


def current_report(plan, kind, runs):
    """Resolve the report recorded for this exact set of scientific products."""
    pointer = plan.diagnostics / "reports" / kind / "current.json"
    if not pointer.is_file():
        return None
    path = _check_reference(plan.paths, read_json(pointer))
    if path.parent.parent != pointer.parent:
        raise ValueError("Referência de relatório fora do diretório de diagnósticos da 09C.")
    report = _artifact(path.parent)
    request = report.manifest["request"]
    if (request["stage"] == "09c_interpolation_report" and request["kind"] == kind
            and request["grid"] == plan.raster.record() and request["runs"] == run_references(plan.paths, runs)):
        if kind == "production":
            _check_reference(plan.paths, request["check_points"])
        return report
    return None
