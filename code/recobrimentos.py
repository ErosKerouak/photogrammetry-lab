"""Pegadas fotogramétricas, recobrimento e triagem geométrica — notebook 05.

Convenção das aulas: M direto; coeficientes de distorção fornecidos.
As cotas são planos hipotéticos no referencial local dos EOPs, sem CRS conhecido.
A cobertura geométrica não comprova visibilidade de telhados.

Dependências de projeto: fotogrametria, latex_utils, build_variables_tex.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import redirect_stdout
import io
from functools import reduce
from pathlib import Path
import json

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MaxNLocator
from shapely import contains_xy
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union

from fotogrametria import IMAGE_IDS, CHECK_POINTS, footprint, ground_to_pixels, load_eop
from latex_utils import save_variable_as_tex
from build_variables_tex import build_variables_tex


@dataclass(frozen=True)
class CoverageSettings:
    """Todas as cotas no referencial local dos EOPs (m)."""
    rotation_mode: str = "direct"
    lens_correction: bool = True
    z_ref_m: float = 3.0
    z_levels_m: tuple[float, ...] = (0.0, 3.0, 10.0, 20.0, 40.0)
    z_candidate_m: tuple[float, ...] = (0.0, 3.0, 10.0, 20.0)
    margin_m: float = 10.0
    grid_step_m: float = 5.0
    samples_per_side: int = 80

    def validate(self, eop):
        if self.rotation_mode != "direct":
            raise ValueError("A convenção 'direct' foi validada nos notebooks 03 e 04.")
        if not isinstance(self.samples_per_side, int) or self.samples_per_side < 2:
            raise ValueError("samples_per_side precisa ser inteiro >= 2.")
        if not np.isfinite(self.grid_step_m) or self.grid_step_m <= 0:
            raise ValueError("grid_step_m deve ser positivo e finito.")
        if not np.isfinite(self.margin_m) or self.margin_m < 0:
            raise ValueError("margin_m deve ser não negativo e finito.")
        levels = tuple(self.z_levels_m)
        candidates = tuple(self.z_candidate_m)
        if not levels or len(set(levels)) != len(levels) or not candidates:
            raise ValueError("Informe cotas únicas e pelo menos uma cota de triagem.")
        if not np.isfinite([self.z_ref_m, *levels, *candidates]).all():
            raise ValueError("Cotas precisam ser finitas.")
        if not set(candidates).issubset(levels):
            raise ValueError("Todas as cotas de triagem devem constar em z_levels_m.")
        if float(eop.Z0.min()) <= max(self.z_ref_m, *levels):
            raise ValueError("Todos os planos devem estar abaixo de todos os centros de câmera.")


@dataclass
class CoverageResult:
    root: Path
    settings: CoverageSettings
    eop: pd.DataFrame
    polygons: dict[str, Polygon]
    union: object
    common: object
    scenarios: dict[float, object]
    robust: object
    triage: object
    summary: pd.DataFrame
    sensitivity: pd.DataFrame
    geometry_check: pd.DataFrame
    x_centers: np.ndarray
    y_centers: np.ndarray
    coverage: np.ndarray
    processed_dir: Path
    results_dir: Path
    figures_dir: Path
    variables_dir: Path

    @property
    def common_area_m2(self) -> float:
        return float(self.common.area)

    @property
    def triage_area_m2(self) -> float:
        return float(self.triage.area)


def repository_root(start: str | Path | None = None) -> Path:
    """Busca raiz com code/, data/, paper/ a partir de cwd ou caminho dado."""
    start = Path.cwd() if start is None else Path(start)
    start = start.resolve()
    for parent in (start, *start.parents):
        if all((parent / dirname).is_dir() for dirname in ("code", "data", "paper")):
            return parent
    raise FileNotFoundError("Raiz não encontrada: diretórios code/, data/, paper/ ausentes.")


def _common(polygons):
    result = reduce(lambda a, b: a.intersection(b), polygons.values())
    if not result.is_valid:
        raise ValueError("A interseção gerou geometria inválida.")
    return result


def _parts(geometry):
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    if hasattr(geometry, 'geoms'):
        return [g for g in geometry.geoms if isinstance(g, Polygon)]
    return []


def _boundary(ax, geometry, **kwargs):
    for part in _parts(geometry):
        ax.plot(*part.exterior.xy, **kwargs)
        for ring in part.interiors:
            ax.plot(*ring.xy, **kwargs)


def _fill(ax, geometry, **kwargs):
    """Desenha polígonos; recortes internos são respeitados pela geometria de contorno."""
    for part in _parts(geometry):
        xy = np.asarray(part.exterior.coords)
        ax.fill(xy[:, 0], xy[:, 1], **kwargs)
        for hole in part.interiors:
            coords = np.asarray(hole.coords)
            ax.fill(coords[:, 0], coords[:, 1], facecolor="white", edgecolor="none", zorder=2)


def _style_axes(ax):
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#9aa7b1", alpha=.22, lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)


def _save_figure(fig, figure_dir, name):
    for extension in ("pdf", "png"):
        fig.savefig(figure_dir / f"{name}.{extension}", dpi=300,
                    bbox_inches="tight", facecolor="white")


def _plot_footprints(result: CoverageResult):
    s = result.settings
    fig = Figure(figsize=(8.3, 6.5), layout="constrained")
    ax = fig.subplots()
    colors = colormaps["tab10"].colors
    for idx, (name, geom) in enumerate(result.polygons.items()):
        color = colors[idx]
        _boundary(ax, geom, lw=1.0, color=color, label=name, alpha=.9)
        center = geom.centroid
        ax.annotate(name.split('_')[1], (center.x, center.y), ha="center", va="center",
                    fontsize=7.5, color=color, weight="bold", alpha=.85)
    _fill(ax, result.common, facecolor="#43a899", alpha=.33, zorder=0)
    _boundary(ax, result.common, color="#156d62", lw=2, zorder=3)
    ax.scatter(CHECK_POINTS.X, CHECK_POINTS.Y, color="#343b45", marker="x", s=37,
               linewidths=1.2, zorder=4)
    for point in CHECK_POINTS.itertuples():
        ax.annotate(f"P{point.id}", (point.X, point.Y), xytext=(5, 5),
                    textcoords="offset points", fontsize=7.5, color="#343b45")
    _style_axes(ax)
    ax.set_title(f"Image footprints at local Z = {s.z_ref_m:g} m", loc="left", fontsize=12, pad=10)
    legend = [Patch(facecolor="#43a899", edgecolor="#156d62", alpha=.55,
                    label="Shared coverage (8 images)")]
    legend += [Patch(facecolor="none", edgecolor=colors[i], label=name)
               for i, name in enumerate(IMAGE_IDS)]
    ax.legend(handles=legend, fontsize=7.5, frameon=False, ncol=3,
              loc="upper center", bbox_to_anchor=(.5, -.10))
    _save_figure(fig, result.figures_dir, "05-image-footprints")


def _plot_multiplicity(result: CoverageResult):
    s = result.settings
    fig = Figure(figsize=(8.3, 6.0), layout="constrained")
    ax = fig.subplots()
    colors = colormaps["viridis"].resampled(len(IMAGE_IDS) + 1)
    norm = BoundaryNorm(np.arange(-.5, len(IMAGE_IDS) + 1.5, 1), colors.N)
    x, y = result.x_centers, result.y_centers
    mesh = ax.imshow(result.coverage, cmap=colors, norm=norm, origin="lower",
                     interpolation="nearest",
                     extent=[x[0] - s.grid_step_m/2, x[-1] + s.grid_step_m/2,
                             y[0] - s.grid_step_m/2, y[-1] + s.grid_step_m/2],
                     rasterized=True)
    _boundary(ax, result.common, color="white", lw=1.8, zorder=5)
    _style_axes(ax)
    ax.grid(visible=False)
    ax.set_title(f"Coverage multiplicity at local Z = {s.z_ref_m:g} m",
                 loc="left", fontsize=12, pad=10)
    cbar = fig.colorbar(mesh, ax=ax, ticks=np.arange(len(IMAGE_IDS) + 1),
                        fraction=.04, pad=.025, shrink=.83)
    cbar.set_label("Overlapping images", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    _save_figure(fig, result.figures_dir, "05-coverage-multiplicity")


def _plot_sensitivity(result: CoverageResult):
    fig = Figure(figsize=(7.4, 4.6), layout="constrained")
    ax = fig.subplots()
    data = result.sensitivity.sort_values("Z_m")
    ax.plot(data.Z_m, data.area_common8_m2 / 1000, marker="o", lw=2,
            markersize=6, color="#216f94")
    ax.fill_between(data.Z_m.to_numpy(), data.area_common8_m2.to_numpy()/1000,
                    0, alpha=.08, color="#216f94")
    ax.set(xlabel="Local horizontal-plane elevation Z (m)",
           ylabel="Shared area (10³ m²)")
    ax.set_title("Sensitivity of common coverage to plane elevation",
                 loc="left", fontsize=12, pad=10)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(color="#7e8d99", alpha=.25, lw=.6)
    ax.set_axisbelow(True)
    for row in data.itertuples():
        ax.annotate(f"{row.area_common8_m2 / 1000:.1f}",
                    (row.Z_m, row.area_common8_m2 / 1000),
                    xytext=(4, 7), textcoords="offset points", fontsize=8)
    _save_figure(fig, result.figures_dir, "05-elevation-sensitivity")


def _plot_triage(result: CoverageResult):
    fig = Figure(figsize=(7.4, 6.3), layout="constrained")
    ax = fig.subplots()
    vals = result.settings.z_candidate_m
    colors = colormaps["viridis"](np.linspace(.14, .7, len(vals)))
    for z, color in zip(vals, colors):
        _boundary(ax, result.scenarios[float(z)], color=color, lw=1.3,
                  label=f"Z = {z:g} m", alpha=.9)
    _fill(ax, result.robust, facecolor="#349a89", alpha=.13, zorder=0)
    _boundary(ax, result.robust, color="#168778", lw=2, zorder=3,
              label="Intersection of selected planes")
    _fill(ax, result.triage, facecolor="#eaa44f", alpha=.42, zorder=1)
    _boundary(ax, result.triage, color="#b65d19", lw=2.4, zorder=4,
              label=f"Triage region (−{result.settings.margin_m:g} m)")
    _style_axes(ax)
    ax.set_title("Conservative region for building selection",
                 loc="left", fontsize=12, pad=10)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2,
              bbox_to_anchor=(.5, -.11))
    _save_figure(fig, result.figures_dir, "05-building-triage")


def _export_macros(result: CoverageResult):
    s = result.settings
    variables = result.variables_dir
    values = {
        "overlap_photo_count": (len(IMAGE_IDS), 0),
        "overlap_reference_plane_m": (s.z_ref_m, 2),
        "overlap_scenario_count": (len(s.z_levels_m), 0),
        "overlap_triage_plane_count": (len(s.z_candidate_m), 0),
        "overlap_samples_per_side": (s.samples_per_side, 0),
        "overlap_grid_step_m": (s.grid_step_m, 2),
        "overlap_margin_m": (s.margin_m, 2),
        "overlap_union_area_sqm": (result.union.area, 2),
        "overlap_common_area_sqm": (result.common.area, 2),
        "overlap_common_fraction_pct": (
            100 * result.common.area / result.union.area, 2),
        "overlap_robust_area_sqm": (result.robust.area, 2),
        "overlap_triage_area_sqm": (result.triage.area, 2),
        "overlap_retained_fraction_pct": (
            100 * result.triage.area / result.robust.area if result.robust.area else 0., 2),
        "overlap_full_coverage_cells": (int(np.count_nonzero(result.coverage == len(IMAGE_IDS))), 0),
        "overlap_full_grid_area_sqm": (
            np.count_nonzero(result.coverage == len(IMAGE_IDS)) * s.grid_step_m**2, 2),
        "overlap_geometry_checks": (len(result.geometry_check), 0),
        "overlap_geometry_agreements": (int(result.geometry_check.agree.sum()), 0),
        "overlap_min_scenario_area_sqm": (result.sensitivity.area_common8_m2.min(), 2),
        "overlap_max_scenario_area_sqm": (result.sensitivity.area_common8_m2.max(), 2),
    }
    with redirect_stdout(io.StringIO()):
        for variable, (value, precision) in values.items():
            save_variable_as_tex(variable, value, variables / f"05_{variable}.tex",
                                 precision=precision, rebuild=False)
    build_variables_tex(variables_dir=variables,
                        output_file=result.root / "paper" / "variables_all.tex")
    return len(values)


def run_coverage05(root: str | Path | None = None, settings: CoverageSettings | None = None,
                   export: bool = True, figures: bool = True) -> CoverageResult:
    """Executa análise completa sem cliques nem entrada repetitiva.

    Os arquivos de triagem .wkt são mantidos em data/processed/05_recobrimentos
    para consumo pelo notebook 06. Nunca presume um CRS projetado.
    """
    root = repository_root(root)
    s = settings if settings is not None else CoverageSettings()
    eop = load_eop(root / "data" / "raw")
    s.validate(eop)
    processed = root / "data" / "processed" / "05_recobrimentos"
    results = root / "data" / "results" / "05_recobrimentos"
    figure_dir = root / "paper" / "figures"
    variables = root / "paper" / "variables"
    for folder in (processed, results, figure_dir, variables):
        folder.mkdir(parents=True, exist_ok=True)

    # Reutiliza as geometrias da cota de referência caso esta esteja nos cenários.
    scenario_polygons = {}
    scenario_geometries = {}
    for z in dict.fromkeys((*s.z_levels_m, s.z_ref_m)):
        polygons_z = {
            image: footprint(eop, image, z=float(z), mode=s.rotation_mode,
                             lens=s.lens_correction, samples=s.samples_per_side)
            for image in IMAGE_IDS
        }
        if any((p.is_empty or not p.is_valid) for p in polygons_z.values()):
            raise ValueError(f"Pegada vazia/inválida para Z={z:g} m.")
        scenario_polygons[float(z)] = polygons_z
        scenario_geometries[float(z)] = _common(polygons_z)
    polygons = scenario_polygons[float(s.z_ref_m)]
    common = scenario_geometries[float(s.z_ref_m)]
    union = unary_union(tuple(polygons.values()))
    if not union.is_valid or union.is_empty:
        raise ValueError("União geométrica inválida.")
    scenarios = {float(z): scenario_geometries[float(z)] for z in s.z_levels_m}
    robust = reduce(lambda a, b: a.intersection(b),
                    (scenarios[float(z)] for z in s.z_candidate_m))
    triage = robust.buffer(-s.margin_m) if not robust.is_empty else robust
    if not robust.is_valid or not triage.is_valid:
        raise ValueError("A região de triagem é geometricamente inválida.")
    if triage.area > robust.area + 1e-6:
        raise AssertionError("Buffer negativo aumentou área de triagem.")

    summary = pd.DataFrame([{
        "image": name, "area_m2": geom.area,
        "centroid_x_m": geom.centroid.x, "centroid_y_m": geom.centroid.y,
        "valid": geom.is_valid,
    } for name, geom in polygons.items()])
    sensitivity = pd.DataFrame([{
        "Z_m": float(z), "area_common8_m2": scenarios[float(z)].area,
        "is_empty": scenarios[float(z)].is_empty,
        "is_valid": scenarios[float(z)].is_valid,
    } for z in s.z_levels_m])

    xmin, ymin, xmax, ymax = union.bounds
    xx_centers = np.arange(xmin+s.grid_step_m/2, xmax, s.grid_step_m)
    yy_centers = np.arange(ymin+s.grid_step_m/2, ymax, s.grid_step_m)
    if len(xx_centers) == 0 or len(yy_centers) == 0:
        raise ValueError("A malha de cobertura ficou vazia.")
    X, Y = np.meshgrid(xx_centers, yy_centers)
    coverage = np.zeros(X.shape, dtype=np.uint8)
    for geom in polygons.values():
        coverage += contains_xy(geom, X, Y).astype(np.uint8)
    if coverage.max() > len(IMAGE_IDS):
        raise AssertionError("Contagem de cobertura excedeu número de fotografias.")

    # Checagem algébrica: pixel e interseção no plano da cota conhecida do ponto.
    # Não há observações reais nessa etapa e isto NÃO é validação independente.
    check_rows = []
    for point in CHECK_POINTS.itertuples(index=False):
        xyz = np.array([[point.X, point.Y, point.Z]], dtype=float)
        for image in IMAGE_IDS:
            predicted, inside = ground_to_pixels(
                eop, image, xyz, mode=s.rotation_mode, lens=s.lens_correction)
            check_poly = footprint(eop, image, z=float(point.Z),
                                   mode=s.rotation_mode, lens=s.lens_correction,
                                   samples=s.samples_per_side)
            inside_polygon = check_poly.covers(Point(point.X, point.Y))
            check_rows.append({
                "point_id": int(point.id), "image": image,
                "col_pred": float(predicted[0, 0]),
                "row_pred": float(predicted[0, 1]),
                "inside_image": bool(inside[0]),
                "inside_footprint": bool(inside_polygon),
                "agree": bool(inside[0]) == bool(inside_polygon),
            })
    check_df = pd.DataFrame(check_rows)
    if len(check_df) != len(CHECK_POINTS) * len(IMAGE_IDS):
        raise AssertionError("Número inesperado de verificações geométricas.")
    if not bool(check_df.agree.all()):
        fails = check_df.loc[~check_df.agree]
        raise AssertionError(f"Inconsistência geométrica: {fails.to_dict('records')}")

    out = CoverageResult(root=root, settings=s, eop=eop, polygons=polygons,
                         union=union, common=common, scenarios=scenarios,
                         robust=robust, triage=triage, summary=summary,
                         sensitivity=sensitivity, geometry_check=check_df,
                         x_centers=xx_centers, y_centers=yy_centers,
                         coverage=coverage, processed_dir=processed,
                         results_dir=results, figures_dir=figure_dir,
                         variables_dir=variables)
    if export:
        summary.to_csv(results / "pegadas_resumo.csv", index=False)
        sensitivity.to_csv(results / "sensibilidade_cota.csv", index=False)
        check_df.to_csv(processed / "checagem_geom_pontos.csv", index=False)
        pd.DataFrame([{"image": image, "Z_m": s.z_ref_m,
                       "geometry_wkt": geom.wkt}
                      for image, geom in polygons.items()]).to_csv(
                          processed / "pegadas_wkt.csv", index=False)
        (processed / "regiao_comum_zref.wkt").write_text(common.wkt, encoding="utf-8")
        (processed / "zona_triagem_cotas.wkt").write_text(robust.wkt, encoding="utf-8")
        (processed / "zona_triagem_com_margem.wkt").write_text(triage.wkt, encoding="utf-8")
        np.savez_compressed(processed / "multiplicidade_cobertura.npz",
                            x_centers=xx_centers, y_centers=yy_centers,
                            count=coverage, step_m=s.grid_step_m, z_m=s.z_ref_m)
        configuration = {
            **asdict(s),
            "coordinate_reference": "local XY in meters; CRS unspecified",
            "observational_validation": "Notebooks 03 and 04; not recomputed here",
            "limitations": "Horizontal plane projections; no DEM, building heights or occlusions",
            "reference_common_area_m2": common.area,
            "candidate_intersection_area_m2": robust.area,
            "triage_area_m2": triage.area,
            "geometry_checks_passed": len(check_df),
            "results_dir": "data/results/05_recobrimentos",
            "figures_dir": "paper/figures",
            "variables_dir": "paper/variables",
        }
        (processed / "configuracao.json").write_text(
            json.dumps(configuration, indent=2, ensure_ascii=False), encoding="utf-8")
        if figures:
            _plot_footprints(out)
            _plot_multiplicity(out)
            _plot_sensitivity(out)
            _plot_triage(out)
        _export_macros(out)
    return out
