"""Draw article results using persisted scientific products."""

from dataclasses import replace
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import bounds as window_bounds
import shapely
from matplotlib import patheffects
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .armazenamento import file_record, read_json
from .catalogo_produtos import ProductCatalog
from .diagnosticos_comparacao import _draw_comparison
from .figuras_artigo import ArticleFigure, _source_records, mm_to_inches
from .fotogrametria import CAM, brown_offsets, pixel_to_mm
from .metricas_comparacao import SAMPLES, STRATEGIES
from .mosaicos import LocalGrid
from .paths import module_path
from .plotting import boxplot_by_count, plot_polygon_boundaries

CONFIGS = tuple(f"C{i:02d}" for i in range(1, 9))
RAYS = np.arange(2, 9)
MAIN, EXTENDED, _ = STRATEGIES
COMMON = SAMPLES[1]
BLUE, ORANGE, GREEN, PURPLE = "#295980", "#a65425", "#26786c", "#755590"
TRIAGE = Path("data/processed/05_recobrimentos/zona_triagem_com_margem.wkt")
LEGACY = {
    "intersection-geometry": ("fig:geom", ("07c-intersection-geometry",)),
    "intersection-quality": ("fig:prec", ("12c-intersecoes", "07e-global-test-summary")),
    "point-clouds-and-terrain-differences": ("fig:superficies", ("08g-nuvens-planta", "09c-diferencas")),
    "planimetric-discrepancies": ("fig:bordas", ("12a-distribuicoes", "12a-e03-contornos")),
    "contour-translation-and-iou": ("fig:iou", ("12a-sobreposicao", "12c-decomposicao")),
    "reprojection-and-relief-residual": ("fig:assistencia", ("12b-observacoes-originais",)),
    "e04-terrain-diagnostic": ("fig:e04", ("12b-e04",)),
    "external-position-check": ("fig:verificacao", ("12c-verificacao",)),
}
PURPOSES = {
    "distortion-fields": "Distribuição das magnitudes das correções no sensor",
    "terrain-models": "Comparação das oito superfícies de retificação",
    "orthophotos": "Comparação radiométrica e espacial dos oito mosaicos",
    "intersection-geometry": "Abertura aguda e condição do sistema inicial por número de vistas",
    "intersection-quality": "Precisão formal, estabilidade interna e teste global",
    "point-clouds-and-terrain-differences": "Distribuição de pontos densos e diferenças de cota em relação a C08",
    "planimetric-discrepancies": "Discrepâncias em A e contornos da E03 em B",
    "contour-translation-and-iou": "Sobreposição e decomposição quadrática em B",
    "reprojection-and-relief-residual": "Reprojeção e resíduos nos pares modeláveis em A",
    "e04-terrain-diagnostic": "Separações, alertas de superfície elevada e EMQs na E04",
    "external-position-check": "Verificação em três pontos de terreno e em P33 nos produtos regionais",
}
REVISIONS = {
    "intersection-geometry": "Eixos ampliados, escala logarítmica explícita e chave comum",
    "intersection-quality": "Quatro painéis, denominadores sob as barras e legibilidade por símbolos e tramas",
    "point-clouds-and-terrain-differences": "Composição direta de cinco painéis, barras separadas e saturações explícitas",
    "planimetric-discrepancies": "Distribuição e dois mapas E03 em um arquivo, com barras de escala e chave comum",
    "contour-translation-and-iou": "IoU em eixos de mesma escala e decomposição em painel próprio",
    "reprojection-and-relief-residual": "Escala linear e logarítmica demarcada e distinção por símbolo",
    "e04-terrain-diagnostic": "Três painéis alinhados e alertas de superfície elevada em faixas",
    "external-position-check": "Três métodos em painéis distintos com sinais e unidade em cm",
}


class Sources:
    """Track identities of the files read for one composition."""

    def __init__(self, paths):
        self.paths = paths
        self.records = {}

    @cached_property
    def catalog(self):
        return ProductCatalog(self.paths.root)

    def file(self, role, location, stage):
        record = _source_records(self.paths, {role: (location, stage)})
        self.records.update(record)
        return self.paths.path(location)

    def csv(self, location, stage):
        return pd.read_csv(self.file(Path(location).stem, location, stage))

    def table(self, group, name):
        stage = {"planimetric": "12A", "relief": "12B", "synthesis": "12C"}[group]
        resolve = getattr(self.catalog, f"resolve_{group}")
        path = resolve(name, physical=True)
        if f"manifesto_{stage}" not in self.records:
            self.file(f"manifesto_{stage}", path.parent / "manifest.json", stage)
        return self.csv(path, stage)

    def raster(self, configuration, product):
        stage = "09C" if product.startswith("mdt") else "10"
        path = self.catalog.resolve(configuration, product, physical=True)
        if f"manifesto_{configuration}_{stage}" not in self.records:
            self.file(f"manifesto_{configuration}_{stage}", path.parent / "manifest.json", stage)
        return self.file(f"{configuration}_{product}", path, stage)

    def triage(self):
        return shapely.from_wkt(self.file("triagem", TRIAGE, "05").read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _configs(frame, key="experiment"):
    _require(sorted(frame[key]) == list(CONFIGS), f"Esperadas as configurações C01–C08 em {key}.")
    return frame.set_index(key).loc[list(CONFIGS)]


def _figure(height, width=172):
    return Figure(figsize=mm_to_inches((width, height)), layout="constrained")


def _title(ax, index, text):
    ax.set_title(f"({chr(97 + index)}) {text}", loc="left")


def _decimal(ax, *, x=False, y=True):
    formatter = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",").replace("-", "−"))
    if x:
        ax.xaxis.set_major_formatter(formatter)
    if y:
        ax.yaxis.set_major_formatter(formatter)


def _grid(ax):
    ax.grid(axis="y", color="#e0e5e6", lw=.55)
    ax.set_axisbelow(True)
    _decimal(ax)


def distortion(src):
    summary = src.csv("data/processed/01_calibracao_camera/distortion_summary.csv", "01")
    src.file("modelo_Brown", module_path("fotogrametria"), "01")
    c = np.linspace(0, CAM.width - 1, 181)
    r = np.linspace(0, CAM.height - 1, 141)
    x, y = pixel_to_mm(*np.meshgrid(c, r))
    cameras = [replace(CAM, p1=0, p2=0), replace(CAM, k1=0, k2=0, k3=0), CAM]
    vectors = [np.asarray(brown_offsets(x, y, camera)) for camera in cameras]
    _require(np.allclose(vectors[0] + vectors[1], vectors[2]), "As componentes de Brown divergem da soma vetorial.")
    fields = [np.hypot(*field) / CAM.pixel_mm for field in vectors]
    maxima = [float(field.max()) for field in fields]
    expected = summary.set_index("component").loc[["radial", "decentering", "total"]]
    _require(np.allclose(maxima, expected.sampled_max_px), "Máximos incompatíveis com a etapa de calibração.")
    fig = _figure(69)
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    scale = Normalize(0, 95)
    for i, (ax, label, field) in enumerate(zip(axes, ("Radial", "Descentrada", "Conjunta"), fields, strict=True)):
        norm = Normalize(0, 2.2) if i == 1 else scale
        art = ax.pcolormesh(x, y, field, norm=norm, cmap="cividis", rasterized=True, shading="nearest")
        ax.axhline(0, color="white", lw=.45, ls=":")
        ax.axvline(0, color="white", lw=.45, ls=":")
        ax.plot(CAM.xp_mm, CAM.yp_mm, "+", color="white", ms=6, mew=1.1,
                path_effects=[patheffects.withStroke(linewidth=2.2, foreground="#263238")])
        ax.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()), aspect="equal",
               xticks=[-20, 0, 20], yticks=[-15, 0, 15], xlabel="x (mm)")
        _decimal(ax, x=True)
        _title(ax, i, label)
        bar = fig.colorbar(art, ax=ax, location="bottom", shrink=.9, aspect=16,
                           ticks=[0, .5, 1, 1.5, 2] if i == 1 else [0, 30, 60, 90],
                           label="Magnitude (px)")
        _decimal(bar.ax, x=True, y=False)
    axes[0].set_ylabel("y (mm)")
    return fig, dict(malha=[181, 141], maximos_px=maxima, escalas_px=[95, 2.2, 95],
                     dominio_sensor_mm=[float(x.min()), float(y.min()), float(x.max()), float(y.max())],
                     ponto_principal_mm=[CAM.xp_mm, CAM.yp_mm], convencao="observado → ideal; magnitude do vetor")


def geometry(src):
    frame = src.csv("data/processed/07_intersecao_fotogrametrica/07c_intersection_plan.csv", "07C")
    common = frame.loc[frame.in_common_sample]
    vertices = ["building_id", "vertex_id"]
    _require(common[vertices].drop_duplicates().shape[0] == 39
             and frame[vertices].drop_duplicates().shape[0] == 42 and frame.building_id.nunique() == 5,
             "A geometria deve abranger cinco edificações e 39/42 vértices.")
    fig = _figure(67)
    axes = fig.subplots(1, 2)
    for i, (ax, column, title, unit) in enumerate(zip(
        axes, ("max_acute_angle_deg", "geometric_condition"),
        ("Abertura entre raios", "Condicionamento geométrico"), ("Maior abertura aguda (°)", "Condição de N"),
        strict=True,
    )):
        for data, offset, color in ((common, -.18, BLUE), (frame, .18, GREEN)):
            boxplot_by_count(ax, data, column, counts=RAYS, color=color, offset=offset, width=.29)
        failed = frame.loc[frame.geometry_status.ne("ready_for_adjustment") & np.isfinite(frame[column])]
        if len(failed):
            ax.scatter(failed.n_images, failed[column], color=ORANGE, marker="x", s=14)
        ax.set(xlabel="Fotografias", ylabel=unit)
        _title(ax, i, title)
    axes[1].set_yscale("log")
    handles = [Patch(color=color, alpha=.64, label=label) for color, label in ((BLUE, "Amostra comum"), (GREEN, "Amostra ampliada"))]
    if (frame.geometry_status.ne("ready_for_adjustment")
        & frame[["max_acute_angle_deg", "geometric_condition"]].notna().any(axis=1)).any():
        handles.append(Line2D([], [], color=ORANGE, marker="x", ls="", label="Triagem inadequada"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
    return fig, dict(edificacoes=5, vertices_comuns=39, vertices_ampliados=42,
                     intervalo_raios=[2, 8], bigodes="mínimo e máximo", escala_condicao="log")


def _lines(ax, x, data, specs):
    for (column, label, color), marker in zip(specs, ("o", "^", "s"), strict=False):
        ax.plot(x, data[column], color=color, marker=marker, label=label, lw=1.25, ms=3.6)


def quality(src):
    fit = src.table("synthesis", "sintese_intersecao").sort_values("n_rays")
    stochastic = src.csv("data/results/07_intersecao_fotogrametrica/07e_stochastic_model_summary.csv", "07E")
    stochastic = stochastic.loc[stochastic.grouping.eq("n_images")]
    fields = ["not_rejected", "rejected_low", "rejected_high", "unavailable"]
    _require(fit.n_valid.sum() == 9836 and fit.n_test_rejected.sum() == 6561, "A síntese diverge do total de ajustes ou rejeições.")
    fig = _figure(113)
    axes = fig.subplots(2, 2)
    _lines(axes[0, 0], fit.n_rays, fit.assign(
        prior_h=100 * fit.prior_sigma_horizontal_m_median, prior_z=100 * fit.prior_sigma_z_m_median,
        post_h=100 * fit.posterior_sigma_horizontal_m_median),
        (("prior_h", "A priori · horizontal", BLUE), ("prior_z", "A priori · vertical", ORANGE),
         ("post_h", "A posteriori · horizontal", PURPLE)))
    _lines(axes[0, 1], fit.n_rays, fit,
           (("internal_rmse_xy_m", "XY", BLUE), ("internal_rmse_xyz_m", "XYZ", ORANGE)))
    for i, (ax, ylabel, title) in enumerate(zip(axes[0], ("Mediana (cm)", "EMQ (m)"),
                                               ("Precisão formal", "Estabilidade interna"), strict=True)):
        ax.set(xlabel="Raios", xticks=RAYS, ylabel=ylabel)
        _title(ax, i, title)
        ax.legend(loc="upper right", frameon=False)
    denominators = {}
    colors = (BLUE, ORANGE, GREEN, PURPLE)
    labels = ("Não rejeitado", "Rejeição inferior", "Rejeição superior", "Indisponível")
    hatches = ("", "//", "", "xx")
    for i, (ax, sample, title) in enumerate(zip(axes[1], ("common", "extended"),
                                               ("Teste global · comum", "Teste global · ampliada"), strict=True)):
        data = stochastic.loc[stochastic["sample"].eq(sample)].sort_values("n_images")
        _require(np.array_equal(data.n_images, RAYS) and data[fields].sum(axis=1).eq(data.n_intersections).all(),
                 f"Denominadores divergentes no teste global ({sample}).")
        if sample == "extended":
            _require(np.array_equal(data.n_intersections, fit.n_valid)
                     and np.array_equal(data.rejected_low + data.rejected_high, fit.n_test_rejected),
                     "As decisões do teste global divergem da síntese.")
        denominators[sample] = data.n_intersections.tolist()
        fractions = data[fields].div(data.n_intersections, axis=0) * 100
        bottom = np.zeros(len(data))
        for field, color, hatch in zip(fields, colors, hatches, strict=True):
            ax.bar(RAYS, fractions[field], bottom=bottom, color=color, hatch=hatch, width=.68)
            bottom += fractions[field].to_numpy()
        ax.set(xticks=RAYS, xticklabels=[f"{k}\n{n}" for k, n in zip(RAYS, data.n_intersections)],
               xlabel="Raios / ajustes válidos", ylabel="Proporção (%)", ylim=(0, 104))
        _title(ax, i + 2, title)
    for ax in axes.flat:
        _grid(ax)
    fig.legend(handles=[Patch(facecolor=c, hatch=h, label=l) for c, h, l in zip(colors, hatches, labels, strict=True)],
               loc="outside lower center", ncols=4, frameon=False)
    rejected = float(100 * fit.n_test_rejected.sum() / fit.n_valid.sum())
    return fig, dict(ajustes_validos=9836, rejeicoes=6561, rejeicoes_pct=rejected, denominadores=denominators,
                     estabilidade="referência de oito raios, sem autocotejo")


def raster_window(raster, validity, domain, *, pixel_size, preview_limit=None):
    """Read one aligned raster and its valid band, with optional nearest preview."""
    grid = LocalGrid.from_dataset(raster)
    _require(np.isclose(grid.resolution, pixel_size), f"Passo inesperado em {Path(raster.name).name}.")
    _require(raster.shape == validity.shape and raster.transform == validity.transform
             and validity.crs == raster.crs and validity.descriptions[0] == "valid",
             f"Máscara divergente em {Path(validity.name).name}.")
    window = grid.window_for(domain)
    stride = 1 if preview_limit is None else max(1, max(window.height, window.width) / preview_limit)
    shape = tuple(max(1, round(n / stride)) for n in (window.height, window.width))
    options = dict(window=window, resampling=Resampling.nearest)
    valid = validity.read(1, out_shape=shape, **options) == 1
    if raster.count == 3:
        _require(raster.dtypes == ("uint8",) * 3, "Esperado mosaico RGB de 8 bits.")
        rgb = raster.read(out_shape=(3, *shape), **options).transpose(1, 2, 0)
        values = np.dstack((rgb, valid.astype("uint8") * 255))
    else:
        data = raster.read(1, out_shape=shape, masked=True, **options).astype("float32", copy=False)
        values = np.ma.masked_where(~valid | ~np.isfinite(data), data).filled(np.nan)
    left, bottom, right, top = window_bounds(window, raster.transform)
    return values, (left, right, bottom, top), ((right - left) / shape[1], (top - bottom) / shape[0])


def _read_raster(src, configuration, product, domain):
    step = .5 if product == "mdt" else .05
    with (rasterio.open(src.raster(configuration, product)) as raster,
          rasterio.open(src.raster(configuration, product + "_validity")) as validity):
        return raster_window(raster, validity, domain, pixel_size=step,
                             preview_limit=None if product == "mdt" else 1040)


def _raster_bounds(path):
    with rasterio.open(path) as raster:
        return LocalGrid.from_dataset(raster).bounds


def _regional_domain(src):
    """Use the bounding rectangle of the persisted 10 m triage context."""
    region = src.triage()
    domain = tuple(region.buffer(10).bounds)
    return region, domain


def _map(ax, title, domain, *, missing_color="#dedede"):
    west, south, east, north = domain
    ax.set(title=title, xlim=(west, east), ylim=(south, north), aspect="equal", facecolor=missing_color)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(length=2, pad=1.5)
    _decimal(ax, x=True)


def _triage_outline(ax, region, *, color="#2f3334", halo="white"):
    plot_polygon_boundaries(ax, region, color=color, lw=.55, ls="--",
                            path_effects=[patheffects.withStroke(linewidth=1.05, foreground=halo)])


def _map_key(fig, missing_color):
    handles = [
        Line2D([], [], color="#2f3334", lw=.65, ls="--", label="Limite da triagem"),
        Patch(facecolor=missing_color, edgecolor="#a9a9a9", label="Sem cobertura"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), frameon=False)


def regional(src, product):
    region, domain = _regional_domain(src)
    fig = _figure(104)
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    is_terrain = product == "mdt"
    missing_color = "#ffffff" if is_terrain else "#dedede"
    normalization = None
    if is_terrain:
        tiles = [_read_raster(src, name, product, domain) for name in CONFIGS]
        values = [raster[np.isfinite(raster)] for raster, _, _ in tiles]
        _require(all(len(x) for x in values), "Há MDT sem pixels válidos no domínio comum.")
        lower = float(min(min(x) for x in values))
        upper = float(max(max(x) for x in values))
        normalization = Normalize(lower, upper)
    else:
        tiles = (_read_raster(src, name, product, domain) for name in CONFIGS)
    resolutions = {}
    for ax, name, (pixels, extent, resolution) in zip(axes.flat, CONFIGS, tiles, strict=True):
        resolutions[name] = list(resolution)
        art = ax.imshow(pixels, extent=extent, interpolation="nearest",
                        cmap="cividis", norm=normalization)
        _map(ax, name, domain, missing_color=missing_color)
        _triage_outline(ax, region)
        ax.label_outer(remove_inner_ticks=True)
    if is_terrain:
        _decimal(fig.colorbar(art, ax=axes, shrink=.8, label="Cota local (m)").ax)
    fig.supxlabel("X local (m)")
    fig.supylabel("Y local (m)")
    _map_key(fig, missing_color)
    return fig, dict(configuracoes=list(CONFIGS), dominio_xy_m=list(domain), passo_nativo_m=.5 if is_terrain else .05,
                     passo_representacao_m=resolutions,
                     reamostragem="grade nativa" if is_terrain else "vizinho mais próximo na prévia",
                     limites_cota_m=[lower, upper] if is_terrain else None, mascara="banda valid",
                     cor_sem_cobertura=missing_color)


# This batch is the byte-identical source of the 08G figure in the manuscript.
_CLOUD_BATCH = Path("data/processed/08_sfm/experiments/d3d0afdf732a4400b0f5438c64a10463")


def _cloud_preview(src, experiment, ply):
    base = _CLOUD_BATCH.parent / ".metrics" / experiment / ".cache" / "height"
    candidates = []
    for path in src.paths.path(base).glob("*/stage.json"):
        entry = read_json(path)
        if entry["inputs"]["ply"] == ply and entry["inputs"]["sample_size"] == 50_000:
            candidates.append((path, entry))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Subamostra original de {experiment} ausente ou ambígua em {base}.")
    manifest, entry = candidates[0]
    src.file(experiment + "_seleção_gráfica", manifest, "08G")
    array = src.file(experiment + "_subamostra", manifest.with_name("preview.npy"), "08G")
    _require(file_record(array) == entry["products"]["preview.npy"],
             f"Subamostra registrada de {experiment} alterada.")
    xyz = np.load(array, allow_pickle=False)
    _require(xyz.shape == (50_000, 3) and np.isfinite(xyz).all(), f"Subamostra inválida de {experiment}.")
    return xyz


def _terrain_differences(tiles, reference):
    """Compute a display difference only on jointly valid native cells."""
    baseline, extent, resolution = reference
    differences = []
    for values, bounds, res in tiles:
        _require(values.shape == baseline.shape and extent == bounds and resolution == res,
                 "Grades distintas na comparação de cotas com C08.")
        differences.append(values - baseline)
    return differences


def clouds(src):
    manifest_path = src.file("execução_original_08g", _CLOUD_BATCH / "08g_experiments_manifest.json", "08G")
    batch = read_json(manifest_path)
    summary = _configs(src.csv(_CLOUD_BATCH / "08g_dense_summary.csv", "08G"), "experiment_id")
    inventory = src.csv(_CLOUD_BATCH / "08g_product_inventory.csv", "08G")
    for table in ("08g_dense_summary", "08g_product_inventory"):
        identity = src.records[table]
        _require({key: identity[key] for key in ("bytes", "sha256")} == batch["products"][table + ".csv"],
                 f"Tabela {table} alterada em relação ao lote original.")
    region = shapely.from_wkt(batch["spatial_support"]["main_wkt"])
    cloud_domain = shapely.from_wkt(batch["spatial_support"]["context_wkt"]).bounds
    chosen = ("C01", "C06", "C08")
    points = {}
    for name in chosen:
        row, = inventory.loc[inventory.experiment_id.eq(name) & inventory.stage.eq("native")
                             & inventory.path.str.endswith("/scene_dense.ply")].itertuples()
        points[name] = _cloud_preview(src, name, dict(bytes=int(row.bytes), sha256=row.sha256))
    full_domain = _raster_bounds(src.raster("C08", "mdt"))
    terrain = {name: _read_raster(src, name, "mdt", full_domain) for name in CONFIGS}
    pairs = [name for name in CONFIGS if name != "C08"]
    data = dict(zip(pairs, _terrain_differences([terrain[name] for name in pairs], terrain["C08"]), strict=True))
    limit = float(np.percentile(np.concatenate([np.abs(v[np.isfinite(v)]) for v in data.values()]), 98))
    _require(round(limit, 2) == 4.90, f"P98 absoluto ({limit:.3f} m) difere do limite original de 4,90 m.")
    norms = (Normalize(float(summary.z_p05_m.min()), float(summary.z_p95_m.max())), TwoSlopeNorm(0, -limit, limit))
    refs = src.csv("data/results/07_intersecao_fotogrametrica/07d_reference_solutions.csv", "07D")
    roofs = [shapely.make_valid(shapely.Polygon(rows[["adjusted_x_m", "adjusted_y_m"]]))
             for _, rows in refs.sort_values("vertex_order").groupby("building_id")]
    fig = _figure(118)
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, .065))
    axes = [[fig.add_subplot(grid[row, col]) for col in range(count)]
            for row, count in enumerate((3, 2))]
    for i, col in enumerate(chosen):
        ax = axes[0][i]
        x, y, z = points[col].T
        art = ax.scatter(x, y, c=z, s=.48, linewidths=0, cmap="terrain", norm=norms[0], rasterized=True)
        _map(ax, "", cloud_domain)
        _title(ax, i, col + " · nuvem")
        _triage_outline(ax, region)
    colorbar = fig.add_subplot(grid[0, 3])
    _decimal(fig.colorbar(art, cax=colorbar, label="Cota local (m)", extend="both").ax)
    for i, name in enumerate(chosen[:2]):
        ax = axes[1][i]
        art = ax.imshow(data[name], extent=terrain[name][1], cmap="RdBu_r", norm=norms[1], interpolation="nearest")
        _map(ax, "", full_domain)
        _title(ax, i + 3, f"{name} − C08 · MDT")
    key_area = fig.add_subplot(grid[1, 2])
    key_area.set_axis_off()
    colorbar = key_area.inset_axes((.05, .08, .07, .84))
    _decimal(fig.colorbar(art, cax=colorbar, label="Diferença de cota (m)", extend="both").ax)
    for row in axes:
        for i, ax in enumerate(row):
            for polygon in roofs:
                plot_polygon_boundaries(ax, polygon, color="#251c2a", lw=.6,
                                        path_effects=[patheffects.withStroke(linewidth=1.2, foreground="white")])
            if i > 0:
                ax.tick_params(labelleft=False)
    fig.supxlabel("X local (m)")
    fig.supylabel("Y local (m)")
    fig.legend(handles=[Line2D([], [], color="#251c2a", lw=.8, label="Contorno por interseção"),
                        Line2D([], [], color="#2f3334", lw=.65, ls="--", label="Limite da triagem")],
               loc="outside upper center", ncols=2, frameon=False)
    return fig, dict(subamostra_08g={k: len(v) for k, v in points.items()}, referencia="C08", limite_p98_m=limit,
                     dominio_mdt_m=list(full_domain), dominio_nuvem_m=list(cloud_domain),
                     limites_cota_nuvens_m=[norms[0].vmin, norms[0].vmax])


def _roof_envelope(edges):
    """Use the source figure's extent across all eight configurations."""
    xy = edges[[f"{end}_{axis}_m_{suffix}" for suffix in ("i", "o")
                for end in ("start", "end") for axis in ("x", "y")]].to_numpy().reshape(-1, 2)
    low, high = np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)
    margin = max(1.5, np.max(high - low) * .07)
    return tuple(map(float, (*(low - margin), *(high + margin))))


def _metre_bar(ax, extent, length=5):
    left, bottom, right, top = extent
    x, y = left + .07 * (right - left), bottom + .08 * (top - bottom)
    stroke = [patheffects.withStroke(linewidth=2.3, foreground="#222d33")]
    ax.plot([x, x + length], [y, y], color="white", lw=1.2, path_effects=stroke)
    ax.annotate(f"{length} m", (x + length / 2, y), xytext=(0, 3), textcoords="offset points",
                ha="center", color="white", path_effects=stroke)


def planar(src):
    pairs = src.table("planimetric", "discrepancias_vertices")
    sample = pairs.loc[pairs.strategy.eq(MAIN) & pairs[COMMON]]
    groups = [sample.loc[sample.experiment.eq(key), "distance_m"].to_numpy() for key in CONFIGS]
    pooled = np.concatenate(groups)
    _require(all(len(v) == 39 and np.isfinite(v).all() for v in groups)
             and round(float(np.sqrt(np.mean(pooled**2))), 3) == 1.579,
             "A amostra planimétrica A diverge de 312 pares ou do EMQ de 1,579 m.")
    fig = _figure(124)
    grid = fig.add_gridspec(2, 2, height_ratios=[.86, 1])
    plot = fig.add_subplot(grid[0, :])
    plot.boxplot(groups, widths=.50, patch_artist=True, medianprops=dict(color=BLUE),
                 boxprops=dict(facecolor="#cfdee8", edgecolor=BLUE),
                 flierprops=dict(marker="o", markersize=2.8, markeredgecolor=BLUE, alpha=.7))
    plot.scatter(np.arange(1, 9), [np.sqrt(np.mean(v**2)) for v in groups],
                 marker="D", s=15, color=ORANGE, label="EMQ XY", zorder=3)
    configs = _configs(src.table("synthesis", "configuracoes_experimentais"))
    plot.set(xticks=np.arange(1, 9), xticklabels=[f"{c}\n{configs.at[c, 'n_photos']} fotos" for c in CONFIGS],
             ylabel="Magnitude (m)")
    _grid(plot)
    plot.legend(frameon=False, loc="upper right")
    _title(plot, 0, "Discrepância planimétrica · estratégia A")
    edges = src.table("planimetric", "discrepancias_arestas")
    edges = edges.loc[edges.strategy.eq(EXTENDED) & edges.building_id.eq("E03")]
    envelope = _roof_envelope(edges)
    roofs = pairs.loc[pairs.strategy.eq(EXTENDED) & pairs.building_id.eq("E03")]
    for i, name in enumerate(("C05", "C06")):
        axis = fig.add_subplot(grid[1, i])
        raster, extent, _ = _read_raster(src, name, "orthophoto", envelope)
        axis.imshow(raster, extent=extent, interpolation="nearest")
        _draw_comparison(axis, roofs.loc[roofs.experiment.eq(name)], edges.loc[edges.experiment.eq(name)])
        _map(axis, "", envelope)
        axis.set(xlabel="X local (m)", ylabel="Y local (m)" if i == 0 else "")
        _title(axis, i + 1, f"E03 · {name} (B)")
        _metre_bar(axis, envelope)
    handles = [Line2D([], [], lw=1.5, color=color, label=label,
                      path_effects=[patheffects.withStroke(linewidth=2.5, foreground="#2e3438")])
               for color, label in (("#68f1e1", "Interseção"), ("#ffc66a", "Digitalização"), ("white", "Vetor ortofoto → interseção"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    return fig, dict(pares_A=len(pooled), emq_A_m=float(np.sqrt(np.mean(pooled**2))),
                     recortes_B=["C05", "C06"], dominio_xy_m=list(envelope))


def contour(src):
    outlines = src.table("planimetric", "metricas_contornos")
    valid = outlines.loc[outlines.strategy.eq(EXTENDED) & outlines.polygon_comparable]
    dec = src.table("synthesis", "decomposicao_hierarquica")
    rows = _configs(dec.loc[dec.scope.eq("experiment")], "group").reset_index()
    total = dec.loc[dec.scope.eq("global")].assign(group="Total")
    _require(len(valid) == 40 and len(total) == 1 and total.n_pairs.iat[0] == 336
             and round(100 * total.shift_fraction.iat[0], 2) == 83.62
             and round(valid.iou.median(), 3) == .780 and round(valid.iou_translated.median(), 3) == .923
             and round(total.rms_within_roof_shape_m.iat[0], 3) == .634,
             "A decomposição ou os contornos da estratégia B divergem do manuscrito.")
    rows = pd.concat([rows, total], ignore_index=True)
    fig = _figure(134)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.3, 1])
    iou = fig.add_subplot(grid[0])
    iou.plot([0, 1], [0, 1], ls="--", lw=.8, color="#899397")
    for (building, group), marker, color in zip(valid.groupby("building_id"), ("o", "s", "^", "D", "P"),
                                                (BLUE, ORANGE, GREEN, PURPLE, "#5f7134"), strict=True):
        iou.scatter(group.iou, group.iou_translated, s=21, marker=marker, color=color, label=building, alpha=.85)
    low = max(0, float(valid[["iou", "iou_translated"]].min().min()) - .06)
    iou.set(xlim=(low, 1.025), ylim=(low, 1.025), aspect="equal", xlabel="IoU original",
            ylabel="IoU após retirar a translação")
    _decimal(iou, x=True)
    _title(iou, 0, "Sobreposição · estratégia B")
    iou.legend(loc="center left", bbox_to_anchor=(1.02, .5), frameon=False)
    bar = fig.add_subplot(grid[1])
    x = np.arange(len(rows))
    shift, shape = 100 * rows.shift_fraction, 100 * rows.shape_fraction
    bar.bar(x, shift, color=BLUE, width=.7, label="Translações médias")
    bar.bar(x, shape, bottom=shift, color=GREEN, width=.7, hatch="//", edgecolor="#ffffff70",
            linewidth=0, label="Dispersão interna")
    for i, (d, s) in enumerate(zip(shift, shape)):
        bar.text(i, d / 2, f"{d:.1f}".replace(".", ","), ha="center", va="center", color="white")
        if s >= 9:
            bar.text(i, d + s / 2, f"{s:.1f}".replace(".", ","), ha="center", va="center",
                     color="white", path_effects=[patheffects.withStroke(linewidth=1, foreground=GREEN)])
    bar.set(ylabel="Participação (%)", ylim=(0, 102), xlabel="Configuração (pares)",
            xticks=x, xticklabels=[f"{k}\n({n})" for k, n in zip(rows.group, rows.n_pairs)])
    _title(bar, 1, "Decomposição quadrática · estratégia B")
    _grid(bar)
    fig.legend(*bar.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    return fig, dict(contornos=40, pares=336, composicao="por vértice", translação_global_pct=float(shift.iloc[-1]),
                     mediana_iou=[float(valid.iou.median()), float(valid.iou_translated.median())],
                     emq_interno_m=float(total.rms_within_roof_shape_m.iat[0]))


def reprojection(src):
    relief = src.table("relief", "deslocamento_relevo")
    core = relief.loc[relief.strategy.eq(MAIN) & relief[COMMON] & relief.model_eligible]
    fields = ["experiment", "building_id", "vertex_id", "strategy"]
    data = src.table("relief", "diagnosticos_observacoes_originais").merge(core[fields], on=fields, validate="one_to_one")
    data = data.loc[data.confirmed_original & data.reprojection_magnitude_px.notna()]
    direct = data.digitization_status.isin(("confirmed_proposal", "confirmed_alternative"))
    _require(len(core) == len(data) == 304 and direct.sum() == 301, "A amostra de reprojeção deve ter 301/3 pares.")
    models = src.table("synthesis", "comparacao_modelos")
    model, = models.loc[models.scope.eq("global") & models.strategy.eq(MAIN)
                        & models["sample"].eq(COMMON)].itertuples()
    residuals = [model.bilinear_res_rmse_xy_m, model.horizontal_res_rmse_xy_m]
    _require(model.n_paired == len(data) and [round(value, 3) for value in residuals] == [.308, .375],
             "A comparação do MDT e do plano horizontal diverge da síntese vigente.")
    fig = _figure(75, width=130)
    ax = fig.subplots()
    ax.axvspan(0, 1, color="#e5eef3", alpha=.65)
    ax.axvline(1, color="#59696e", lw=.8, ls="--")
    ax.scatter(data.loc[direct, "reprojection_magnitude_px"], data.loc[direct, "orthophoto_residual_m"],
               color=BLUE, s=13, alpha=.65, linewidths=0, label="Proposta confirmada (301)")
    ax.scatter(data.loc[~direct, "reprojection_magnitude_px"], data.loc[~direct, "orthophoto_residual_m"],
               marker="^", color=ORANGE, edgecolor="white", s=41, linewidths=.6, zorder=5, label="Medida manual (3)")
    ax.set_xscale("symlog", linthresh=1)
    ax.set(xlim=(0, float(data.reprojection_magnitude_px.max()) * 1.18),
           xlabel="Magnitude da discrepância de reprojeção (px)",
           ylabel="Magnitude residual na ortofoto (m)", title="Pares modeláveis · estratégia A")
    ax.set_xticks([x for x in (0, .5, 1, 2, 5, 10, 20, 50, 100) if x <= ax.get_xlim()[1]])
    _decimal(ax, x=True)
    ax.annotate("Linear", (.07, .68), xycoords="axes fraction", fontsize=8)
    ax.annotate("Logarítmico acima de 1 px", (.48, .68), xycoords="axes fraction", fontsize=8)
    ax.legend(loc="upper left", frameon=False)
    _grid(ax)
    return fig, dict(pares=304, confirmadas=301, manuais=3, eixo_x="symlog", limiar_linear_px=1,
                     emq_residual_m=dict(mdt_bilinear=residuals[0], plano_horizontal=residuals[1]))


def e04(src):
    data = _configs(src.table("relief", "diagnostico_e04"))
    metrics = src.table("relief", "metricas_deslocamento")
    scoped = _configs(metrics.loc[metrics.strategy.eq(EXTENDED) & metrics["sample"].eq(COMMON)
                                  & metrics.scope.eq("configuration_building") & metrics.building_id.eq("E04")])
    fig = _figure(133, width=140)
    axes = fig.subplots(3, 1, sharex=True)
    x = np.arange(len(CONFIGS))
    flags = data.prior_elevated_surface_alert
    for ax in axes:
        for idx in x[flags.to_numpy(dtype=bool)]:
            ax.axvspan(idx - .47, idx + .47, color="#f3e3c4", zorder=0)
        ax.axhline(0, color="#747d81", lw=.7, zorder=0)
        _grid(ax)
    _lines(axes[0], x, data, (("h_i_m_median", r"Referência $h_I$", BLUE),
                             ("h_t_m_median", r"Previsão $h_T$", ORANGE),
                             ("h_o_m_median", r"Digitalização $h_O$", GREEN)))
    axes[1].bar(x, data.stage_10_mdt_median_minus_ring_m, color=PURPLE, width=.53)
    _lines(axes[2], x, scoped, (("obs_rmse_xy_m", "Observado", BLUE),
                                ("pred_rmse_xy_m", "Previsto", ORANGE),
                                ("res_rmse_xy_m", "Residual", GREEN)))
    for i, (ax, title) in enumerate(zip(axes, ("Separação vertical", "MDT interior − entorno", "EMQ planimétrico"))):
        _title(ax, i, title)
        ax.set_ylabel("m")
    for ax in (axes[0], axes[2]):
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.02),
                  borderaxespad=0, ncols=3, columnspacing=.9, handlelength=1.4, handletextpad=.45)
        ax.margins(y=.32)
    axes[2].set(xlabel="Configuração", xticks=x, xticklabels=CONFIGS)
    fig.suptitle("Diagnóstico da superfície sob a E04", fontweight="bold")
    fig.legend(handles=[Patch(facecolor="#f3e3c4", label="Alerta de superfície elevada")],
               loc="outside lower center", frameon=False)
    return fig, dict(edificacao="E04", alertas=list(data.index[flags]), estrategia_emq="B", unidade="m",
                     legendas_series="acima dos eixos")


def verification(src):
    table = src.table("synthesis", "verificacao_independente")
    obs = table.loc[table.scope.eq("point") & table.observed.eq(True)]
    first = obs.loc[obs.stage.eq("07B")].sort_values("point_id")
    _require(first.point_id.tolist() == [33, 35, 36], "Esperados P33, P35 e P36 na interseção.")
    fig = _figure(72)
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": (1, 1.05, 1.05)})
    for field, offset, color, hatch in zip(("x", "y", "z"), (-.22, 0, .22),
                                           (BLUE, ORANGE, GREEN), ("", "//", "..")):
        axes[0].bar(np.arange(3) + offset, 100 * first[f"delta_{field}_m"], width=.2,
                    color=color, hatch=hatch, label=field.upper())
    axes[0].set(xticks=range(3), xticklabels=["P33", "P35", "P36"], ylabel="Componente (cm)")
    _title(axes[0], 0, "Interseção")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncols=3)
    for i, (ax, stage, field, label) in enumerate(zip(
        axes[1:], ("09C", "10B"), ("delta_z_m", "distance_xy_m"),
        ("Discrepância Z (cm)", "Magnitude XY (cm)"),
    ), 1):
        data = _configs(obs.loc[obs.stage.eq(stage)])
        _require(data.point_id.eq(33).all(), f"A verificação {stage} deve se restringir a P33.")
        ax.scatter(range(8), 100 * data[field], color=(GREEN if i == 1 else BLUE), s=20,
                   marker=("s" if i == 1 else "o"))
        ax.set(xticks=range(8), xticklabels=CONFIGS, ylabel=label)
        ax.tick_params(axis="x", rotation=55)
        _title(ax, i, ("MDTs · P33" if i == 1 else "Ortofotos · P33"))
    for ax in axes:
        ax.axhline(0, color="#7b8a8a", lw=.7, zorder=0)
        _grid(ax)
    return fig, dict(pontos_intersecao=["P33", "P35", "P36"], ponto_regional="P33",
                     avaliacoes_por_produto_regional=8, unidade="cm",
                     sinais=["interseção − referência", "referência − MDT", "norma em XY"])


NEW_RESULTS = {
    "distortion-fields": distortion,
    "terrain-models": lambda src: regional(src, "mdt"),
    "orthophotos": lambda src: regional(src, "orthophoto"),
}
REVISED_RESULTS = {
    "intersection-geometry": geometry,
    "intersection-quality": quality,
    "point-clouds-and-terrain-differences": clouds,
    "planimetric-discrepancies": planar,
    "contour-translation-and-iou": contour,
    "reprojection-and-relief-residual": reprojection,
    "e04-terrain-diagnostic": e04,
    "external-position-check": verification,
}


def draw_result(paths, name):
    """Build one independent, auditable result figure."""
    source = Sources(paths)
    figure, details = (NEW_RESULTS | REVISED_RESULTS)[name](source)
    label, legacy = LEGACY.get(name, (None, ()))
    composition = {
        "finalidade": PURPOSES[name],
        "rotulo_latex_vigente": label,
        "figuras_anteriores": [f"paper/figures/{item}.pdf" for item in legacy],
        "tratamento": "Composição gráfica a partir de dados persistidos",
    }
    if legacy:
        composition["alteracoes"] = REVISIONS[name]
        composition["amostras_e_metricas_preservadas"] = True
    return ArticleFigure(f"13-results-{name}", figure, source.records, details, composition)


def draw_results(paths, names):
    """Collect independently available figures and explain rejected inputs."""
    figures, unavailable = [], {}
    for name in names:
        try:
            figures.append(draw_result(paths, name))
        except (OSError, ValueError) as error:
            unavailable[f"13-results-{name}"] = str(error)
    return figures, unavailable
