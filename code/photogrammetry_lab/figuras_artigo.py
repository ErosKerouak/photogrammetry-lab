"""Render the article's data figures from persisted geometry and reference pixels."""

from dataclasses import dataclass
from hashlib import sha256
from math import ceil, floor, isclose
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import warnings

import matplotlib as mpl
from matplotlib import patheffects
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from pandas import DataFrame
import PIL
from PIL import Image
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

from .armazenamento import file_record, json_text, locked_update, read_json
from .configuracoes_experimentais import checked_index, read_boolean, read_required
from .dados_selecao import VERTEX_COLUMNS, contour_error, load_vertices
from .fotogrametria import CAM, CHECK_POINTS, IMAGE_IDS
from .paths import module_path
from .plotting import plot_polygon_boundaries
from .publicacao import ARTICLE_STAGES, ArticlePublisher

REFERENCE_IMAGE = "I_357"
REFERENCE_PHOTO = Path("data/raw/i_357.jpg")
BLOCK_FIGURE = "13-data-photogrammetric-block"
ROOFS_FIGURE = "13-data-selected-roofs"
NOTEBOOK = Path("code/13-figuras_artigo.ipynb")

ARTICLE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "text.color": "#1c292e",
    "axes.labelcolor": "#1c292e",
    "axes.edgecolor": "#535f63",
    "axes.linewidth": 0.55,
    "axes.unicode_minus": False,
    "hatch.linewidth": 0.3,
    "pdf.fonttype": 42,
    "text.usetex": False,
    "figure.facecolor": "white",
    "savefig.bbox": None,
}

_BUILDING_SOURCES = {
    "candidatas": (
        "data/processed/06_selecao_edificacoes/edificacoes_candidatas.csv",
        "06B",
    ),
    "selecao": ("data/processed/06_selecao_edificacoes/configuracao.json", "06H"),
    "aprovadas": (
        "data/results/06_selecao_edificacoes/edificacoes_aprovadas.csv",
        "06H",
    ),
}
_BLOCK_SOURCES = {
    "poes": ("data/processed/00_conferencia_dados/eop_conferidos.csv", "00"),
    "pegadas": ("data/processed/05_recobrimentos/pegadas_wkt.csv", "05"),
    "recobrimento": ("data/processed/05_recobrimentos/regiao_comum_zref.wkt", "05"),
    "triagem": ("data/processed/05_recobrimentos/zona_triagem_com_margem.wkt", "05"),
    "configuracao_recobrimento": (
        "data/processed/05_recobrimentos/configuracao.json",
        "05",
    ),
    "verificadores_fornecidos": (
        module_path("fotogrametria"),
        "enunciado da disciplina",
    ),
}
_ROOF_SOURCES = {
    "vertices": (
        "data/processed/06_selecao_edificacoes/vertices_referencia.csv",
        "06C",
    ),
    "fotografia": (REFERENCE_PHOTO, "dados originais da disciplina"),
    "convencao_sensor": (module_path("fotogrametria"), "enunciado da disciplina"),
}
_PLANNED_VERTICES = {
    "E01": (1, 2, 3, 4),
    "E02": (*range(1, 11), 14),
    "E03": (1, 2, 3, 4),
    "E04": (1, 2, 3, 4, 5, 7),
    "E05": (*range(1, 6), *range(13, 25)),
}
_IMAGE_XY = ["col_obs", "row_obs"]
_MARKER_PIXELS = ["col_ref_px", "row_ref_px"]
_MARKER_XY = ["x_aprox_m", "y_aprox_m"]
_LOCAL_XY = "local XY in meters; CRS unspecified"

# Positions on or near each footprint's bounding box, and label offsets in points.
FOOTPRINT_LABELS = {
    "I_264": ((1, 0.34), (-4, 0)),
    "I_265": ((0.52, 0), (0, 4)),
    "I_266": ((0.14, 0), (0, -5)),
    "I_356": ((0.13, 1), (0, -4)),
    "I_357": ((0.50, 1), (0, -4)),
    "I_358": ((0.91, 1), (0, -4)),
    "I_574": ((0, 0.34), (4, 0)),
    "I_575": ((0.18, 1), (0, -5)),
}
VERTEX_LABELS = {
    "E01": {"V01": (3, 6), "V02": (-2, 5), "V03": (-3, -6), "V04": (-2, -5)},
    "E02": {"V01": (-5, 0), "V06": (-6, 10), "V10": (4, 0), "V14": (-3, -6)},
    "E03": {"V01": (4, 4), "V02": (4, -4), "V03": (-4, -4), "V04": (-4, 4)},
    "E04": {
        "V01": (4, 4),
        "V02": (12, 9),
        "V03": (-13, 4),
        "V04": (5, -4),
        "V05": (-4, -4),
        "V07": (-4, 4),
    },
    "E05": {
        "V01": (4, 5),
        "V05": (4, -4),
        "V13": (0, -5),
        "V15": (-4, -3),
        "V19": (0, -10),
        "V22": (10, 5),
    },
}
_CENTER_OFFSETS = {"I_265": (0, -6), "I_266": (-5, -5), "I_357": (0, 15)}
_CHECK_OFFSETS = {33: (0, 8), 35: (4, 4), 36: (-4, 0)}
_FOOTPRINT_COLORS = (
    "#39718c",
    "#a4602c",
    "#4f7f4c",
    "#9d505f",
    "#76518d",
    "#77663e",
    "#3d7972",
    "#5f6f84",
)
_COMMON = "#235258"
_TRIAGE = "#536883"
_BUILDING = "#af4d16"
_INK = "#222d33"
_ROOF_LINE = "#ffdf70"


@dataclass(frozen=True)
class BlockData:
    centers: DataFrame
    footprints: dict[str, Polygon | MultiPolygon]
    common: Polygon | MultiPolygon
    triage: Polygon | MultiPolygon
    check_points: DataFrame
    buildings: DataFrame
    inputs: dict
    checks: dict


@dataclass(frozen=True)
class RoofData:
    jpeg: Path
    buildings: DataFrame
    vertices: DataFrame
    inputs: dict
    checks: dict


@dataclass(frozen=True)
class ArticleFigure:
    name: str
    figure: Figure
    inputs: dict
    checks: dict
    composition: dict


def _source_records(paths, descriptions):
    """Record repository-relative source identities before reading the inputs."""
    records = {}
    for role, (location, stage) in descriptions.items():
        source = paths.path(location)
        if not source.is_file():
            raise FileNotFoundError(f"Entrada ausente: {location} ({stage}).")
        records[role] = dict(
            path=paths.relative(source), origem=stage, **file_record(source)
        )
    return records


def _verify_sources(paths, records):
    """Detect an input change between validation, rendering and publication."""
    for record in records.values():
        source = paths.path(record["path"])
        identity = {key: record[key] for key in ("bytes", "sha256")}
        if not source.is_file() or file_record(source) != identity:
            raise ValueError(
                f"Entrada ausente ou alterada durante a produção: {record['path']}."
            )


def select_buildings(candidate_path, approved_path):
    """Join the approved sample to its persisted markers in E01–E05 order."""
    candidates = checked_index(
        read_required(
            candidate_path,
            [
                "building_id",
                "ref_image",
                *_MARKER_PIXELS,
                "z_assumido_m",
                *_MARKER_XY,
                "inside_triagem",
            ],
        ),
        ["building_id"],
        candidate_path.name,
    )
    approvals = checked_index(
        read_required(
            approved_path,
            [
                "building_id",
                "approved",
                "inside_triagem",
                "vertex_count",
                "contorno_concluido",
            ],
        ),
        ["building_id"],
        approved_path.name,
    )
    approved = approvals.loc[read_boolean(approvals.approved)]
    if set(approved.index) != _PLANNED_VERTICES.keys():
        raise ValueError(
            f"{approved_path.name}: esperadas as aprovações E01–E05; encontradas "
            f"{list(approved.index)}."
        )
    if not approved.index.isin(candidates.index).all():
        missing = approved.index.difference(candidates.index).tolist()
        raise ValueError(f"{candidate_path.name}: faltam marcadores para {missing}.")
    buildings = candidates.loc[list(_PLANNED_VERTICES)].join(
        approved[["vertex_count", "contorno_concluido"]], validate="one_to_one"
    )
    if (
        not read_boolean(buildings.inside_triagem).all()
        or not read_boolean(approved.inside_triagem).all()
    ):
        raise ValueError(
            f"Registros de {candidate_path.name} e {approved_path.name} devem indicar triagem aprovada."
        )
    return buildings


def _selection(paths, sources):
    buildings = select_buildings(
        paths.path(sources["candidatas"]["path"]),
        paths.path(sources["aprovadas"]["path"]),
    )
    settings = read_json(paths.path(sources["selecao"]["path"]))
    if (
        settings.get("reference_image") != REFERENCE_IMAGE
        or not buildings.ref_image.eq(REFERENCE_IMAGE).all()
        or settings.get("inspection_z_m") != 10
        or not buildings.z_assumido_m.eq(10).all()
    ):
        raise ValueError(
            "Os registros de reconhecimento da etapa 06 devem usar I_357 e o plano Z = 10 m."
        )
    return buildings


def _read_polygon(value, label):
    """Parse a finite, valid polygonal geometry in the original local XY."""
    try:
        geometry = shapely.from_wkt(value)
    except (shapely.errors.GEOSException, TypeError) as error:
        raise ValueError(f"WKT inválido em {label}.") from error
    if (
        geometry is None
        or geometry.geom_type not in ("Polygon", "MultiPolygon")
        or geometry.is_empty
        or shapely.get_coordinate_dimension(geometry) != 2
        or not geometry.is_valid
        or not np.isfinite(geometry.bounds).all()
        or not 0 < geometry.area < float("inf")
    ):
        raise ValueError(f"Geometria poligonal XY inválida em {label}.")
    return geometry


def load_block_data(paths):
    """Validate the published spatial inputs without loading any photograph."""
    sources = _source_records(paths, _BLOCK_SOURCES | _BUILDING_SOURCES)
    buildings = _selection(paths, sources)
    poe = paths.path(sources["poes"]["path"])
    footprint_file = paths.path(sources["pegadas"]["path"])
    centers = checked_index(
        read_required(poe, ["image", "X0", "Y0", "Z0"]), ["image"], poe.name
    )
    outlines = checked_index(
        read_required(footprint_file, ["image", "Z_m", "geometry_wkt"]),
        ["image"],
        footprint_file.name,
    )
    if set(centers.index) != set(IMAGE_IDS) or set(outlines.index) != set(
        centers.index
    ):
        raise ValueError(
            f"IDs das oito fotografias incompatíveis entre {poe.name} e {footprint_file.name}."
        )
    centers = centers.loc[list(IMAGE_IDS)]
    if not np.isfinite(centers.to_numpy(dtype=float)).all():
        raise ValueError(f"Centros de perspectiva inválidos em {poe.name}.")
    config = read_json(paths.path(sources["configuracao_recobrimento"]["path"]))
    if (
        config.get("coordinate_reference") != _LOCAL_XY
        or config.get("z_ref_m") != 3
        or config.get("z_candidate_m") != [0, 3, 10, 20]
        or config.get("margin_m") != 10
        or not outlines.Z_m.eq(3).all()
    ):
        raise ValueError(
            "Referencial ou planos/margem incompatíveis nos registros da etapa 05."
        )
    footprints = {
        image: _read_polygon(
            outlines.at[image, "geometry_wkt"], f"{footprint_file.name} ({image})"
        )
        for image in IMAGE_IDS
    }
    common, triage = (
        _read_polygon(
            paths.path(sources[key]["path"]).read_text(encoding="utf-8"),
            sources[key]["path"],
        )
        for key in ("recobrimento", "triagem")
    )
    discrepancies = []
    for key, geometry, reference in (
        ("reference_common_area_m2", common, 34740.87),
        ("triage_area_m2", triage, 22797.28),
    ):
        area = config.get(key)
        if not isinstance(area, (int, float)) or not isclose(
            geometry.area, area, abs_tol=1e-4
        ):
            raise ValueError(
                f"Área do WKT divergente da configuração da etapa 05 ({key})."
            )
        if not isclose(geometry.area, reference, abs_tol=0.005):
            discrepancies.append(
                f"{key}: WKT e configuração 05 = {geometry.area:.2f} m², "
                f"planejamento = {reference:.2f} m²."
            )
    # Allow floating-point noise at shared edges of the persisted WKT rings.
    if (
        any(
            common.difference(footprint).area > 1e-4
            for footprint in footprints.values()
        )
        or triage.difference(common).area > 1e-4
    ):
        raise ValueError(
            "Recobrimento e região de triagem incompatíveis com as geometrias da etapa 05."
        )
    marker_xy = buildings[_MARKER_XY].to_numpy(dtype=float)
    if not np.isfinite(marker_xy).all() or not all(
        triage.covers(Point(*xy)) for xy in marker_xy
    ):
        raise ValueError(
            "Há marcadores aprovados fora da triagem no registro de edificações candidatas."
        )
    points = checked_index(CHECK_POINTS, ["id"], "CHECK_POINTS")
    if (
        set(points.index) != {33, 35, 36}
        or not np.isfinite(points.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Confira P33, P35 e P36 em fotogrametria.CHECK_POINTS.")
    checks = {
        "referencial": "Cartesiano local em metros",
        "fotografias": list(centers.index),
        "edificacoes_aprovadas": list(buildings.index),
        "verificadores_fornecidos_m": {
            f"P{point}": dict(xyz) for point, xyz in points.iterrows()
        },
        "z_ref_m": config["z_ref_m"],
        "planos_triagem_m": config["z_candidate_m"],
        "margem_interna_m": config["margin_m"],
        "plano_marcadores_m": 10,
        "area_comum_m2": common.area,
        "area_triagem_m2": triage.area,
        "divergencias_planejamento": discrepancies,
    }
    return BlockData(
        centers, footprints, common, triage, points, buildings, sources, checks
    )


def select_active_vertices(path, buildings):
    """Keep the active reference vertices in the selection's persisted order."""
    raw = read_required(path, VERTEX_COLUMNS, measurement=True)
    if raw.loc[read_boolean(raw.ativo), "ordem"].isna().any():
        raise ValueError(f"{path.name}: vértices ativos sem ordem registrada.")
    vertices = load_vertices(path).loc[
        lambda table: table.ativo & table.building_id.isin(buildings.index)
    ]
    if not vertices.image.eq(REFERENCE_IMAGE).all():
        raise ValueError(
            f"{path.name}: há vértices ativos cuja referência difere de I_357."
        )
    for building, approval in buildings.iterrows():
        contour = vertices.loc[vertices.building_id.eq(building)]
        if len(contour) != approval.vertex_count:
            raise ValueError(
                f"{path.name}: {building} tem {len(contour)} vértices ativos, mas "
                f"edificacoes_aprovadas.csv registra {approval.vertex_count}."
            )
        error = contour_error(contour)
        if error or not contour.contorno_concluido.all():
            raise ValueError(
                f"{path.name} ({building}): {error or 'contorno ativo sem conclusão.'}"
            )
    if not read_boolean(buildings.contorno_concluido).all():
        raise ValueError("Há contornos sem conclusão em edificacoes_aprovadas.csv.")
    return vertices


def _open_reference(jpeg):
    """Read the native pixel grid using the documented sensor dimensions."""
    with warnings.catch_warnings():
        # The native 101 MP JPEG exceeds Pillow's warning threshold.
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        image = Image.open(jpeg)
    if (
        image.format != "JPEG"
        or image.size != (CAM.width, CAM.height)
        or image.mode != "RGB"
    ):
        image.close()
        raise ValueError(
            f"{jpeg.name}: esperado JPEG RGB de {CAM.width} × {CAM.height} px."
        )
    return image


def load_roof_data(paths):
    """Load the reference selection and check its native photographic pixel grid."""
    sources = _source_records(paths, _ROOF_SOURCES | _BUILDING_SOURCES)
    buildings = _selection(paths, sources)
    vertices = select_active_vertices(
        paths.path(sources["vertices"]["path"]), buildings
    )
    jpeg = paths.path(REFERENCE_PHOTO)
    with _open_reference(jpeg) as image:
        size = image.size
    for coordinates, label in (
        (buildings[_MARKER_PIXELS], "edificacoes_candidatas.csv"),
        (vertices[_IMAGE_XY], "vertices_referencia.csv"),
    ):
        pixels = coordinates.to_numpy(dtype=float)
        if not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels >= size)):
            raise ValueError(f"{label}: há coordenadas fora da fotografia I_357.")
    ids = {
        building: group.vertex_id.tolist()
        for building, group in vertices.groupby("building_id")
    }
    expected = {
        building: [f"V{number:02d}" for number in numbers]
        for building, numbers in _PLANNED_VERTICES.items()
    }
    discrepancies = [
        f"{building}: {len(ids[building])} ativos em vertices_referencia.csv e na aprovação "
        f"vigente, {len(planned)} no planejamento. IDs vigentes {ids[building]}; "
        f"IDs de referência {planned}."
        for building, planned in expected.items()
        if ids[building] != planned
    ]
    checks = {
        "fotografia": REFERENCE_IMAGE,
        "sensor_px": list(size),
        "referencial": "Pixels nativos, centro do primeiro pixel em (0, 0), linhas crescentes para baixo",
        "vertices_ativos": {building: len(group) for building, group in ids.items()},
        "total_vertices_ativos": len(vertices),
        "ids_em_ordem": ids,
        "divergencias_planejamento": discrepancies,
    }
    return RoofData(jpeg, buildings, vertices, sources, checks)


def mm_to_inches(size_mm):
    """Convert a pair of physical dimensions for Matplotlib."""
    width, height = size_mm
    if not np.isfinite([width, height]).all() or min(width, height) <= 0:
        raise ValueError("Largura e altura devem ser positivas e finitas.")
    return width / 25.4, height / 25.4


def _polygon_fill(axis, geometry, **style):
    """Draw a vector fill with winding directions that preserve interior holes."""
    parts = geometry.geoms if geometry.geom_type == "MultiPolygon" else (geometry,)
    for part in parts:
        polygon = orient(part, sign=1)
        rings = [
            PlotPath(ring.coords, closed=True)
            for ring in (polygon.exterior, *polygon.interiors)
        ]
        axis.add_patch(PathPatch(PlotPath.make_compound_path(*rings), **style))


def _map_axes(axis, bounds, title, ticks):
    xmin, ymin, xmax, ymax = bounds
    axis.set(
        xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel="X local (m)", ylabel="Y local (m)"
    )
    axis.set_title(title, loc="left", pad=6)
    axis.set_aspect("equal", adjustable="box")
    for counter in (axis.xaxis, axis.yaxis):
        counter.set_major_locator(MaxNLocator(nbins=ticks, steps=[1, 2, 2.5, 5, 10]))
        counter.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "."))
        )
    axis.tick_params(length=2.5, width=0.55, pad=2)
    axis.set_axisbelow(True)
    axis.grid(color="#e0e5e6", linewidth=0.45)


def _padded_bounds(bounds, x_margin, y_margin):
    xmin, ymin, xmax, ymax = bounds
    return xmin - x_margin, ymin - y_margin, xmax + x_margin, ymax + y_margin


def _label(
    axis,
    text,
    location,
    offset,
    *,
    color=_INK,
    halo="white",
    leader=False,
    weight="normal",
):
    """Offset a text label in typographic points, leaving its anchor unchanged."""
    dx, dy = offset
    line = (
        dict(arrowstyle="-", color=color, lw=0.55, shrinkA=1.5, shrinkB=2)
        if leader
        else None
    )
    label = axis.annotate(
        text,
        location,
        xytext=offset,
        textcoords="offset points",
        ha="left" if dx > 0 else "right" if dx < 0 else "center",
        va="bottom" if dy > 0 else "top" if dy < 0 else "center",
        color=color,
        fontweight=weight,
        arrowprops=line,
        zorder=8,
    )
    label.set_path_effects([patheffects.withStroke(linewidth=1.8, foreground=halo)])
    if leader:
        label.arrow_patch.set_path_effects(
            [patheffects.withStroke(linewidth=1.25, foreground=halo)]
        )


def draw_block(data, *, size_mm, footprint_labels=FOOTPRINT_LABELS):
    """Compose the equal-aspect block map and its nested triage map."""
    figure = Figure(figsize=mm_to_inches(size_mm), layout="none")
    block, triage = figure.subplots(
        1,
        2,
        gridspec_kw=dict(
            left=0.105,
            right=0.981,
            bottom=0.235,
            top=0.926,
            wspace=0.35,
            width_ratios=(1.11, 1),
        ),
    )
    frame = _padded_bounds(data.triage.bounds, 24, 18)
    xmin, ymin, xmax, ymax = np.asarray(
        [geom.bounds for geom in data.footprints.values()]
    ).T
    block_view = _padded_bounds(
        (xmin.min(), ymin.min(), xmax.max(), ymax.max()), 48, 34
    )
    _map_axes(block, block_view, "(a) Bloco fotogramétrico", ticks=5)
    _map_axes(triage, frame, "(b) Região de triagem", ticks=5)

    # A direct label ties each perimeter to the same image ID at its center.
    for image, color in zip(IMAGE_IDS, _FOOTPRINT_COLORS, strict=True):
        geometry = data.footprints[image]
        plot_polygon_boundaries(block, geometry, color=color, linewidth=0.65, zorder=2)
        if image in footprint_labels:
            (fx, fy), offset = footprint_labels[image]
            x0, y0, x1, y1 = geometry.bounds
            target = Point(x0 + fx * (x1 - x0), y0 + fy * (y1 - y0))
            point, _ = nearest_points(geometry.boundary, target)
            _label(block, image, (point.x, point.y), offset, color=color)
        center = data.centers.loc[image]
        block.plot(
            center.X0,
            center.Y0,
            "o",
            ms=3.2,
            mfc="white",
            mec=color,
            mew=0.95,
            zorder=5,
        )
        _label(block, image, (center.X0, center.Y0), _CENTER_OFFSETS.get(image, (4, 4)))

    _polygon_fill(
        block, data.common, facecolor="#dcebe8", edgecolor=_COMMON, lw=0.95, zorder=3
    )
    x0, y0, x1, y1 = frame
    frame_style = dict(edgecolor=_INK, lw=0.7, linestyle=(0, (3, 2)))
    block.add_patch(
        Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, zorder=4, **frame_style)
    )
    for point, xyz in data.check_points.iterrows():
        block.plot(xyz.X, xyz.Y, "+", ms=5.2, mew=1.05, color=_INK, zorder=6)
        _label(
            block,
            f"P{point}",
            (xyz.X, xyz.Y),
            _CHECK_OFFSETS[point],
            weight="bold",
        )

    triage_style = dict(edgecolor=_TRIAGE, facecolor="#e7edf5", lw=0.95, hatch="//")
    _polygon_fill(triage, data.triage, **triage_style)
    for building, marker in data.buildings.iterrows():
        triage.plot(
            marker.x_aprox_m,
            marker.y_aprox_m,
            "D",
            ms=4.3,
            mfc=_BUILDING,
            mec=_INK,
            mew=0.55,
            zorder=5,
        )
        _label(
            triage,
            building,
            (marker.x_aprox_m, marker.y_aprox_m),
            (-4, 4) if building == "E03" else (4, 3),
            weight="bold",
        )

    keys = [
        Line2D([], [], color=_FOOTPRINT_COLORS[0], lw=0.75, label="Pegadas (Z = 3 m)"),
        Patch(facecolor="#dcebe8", edgecolor=_COMMON, label="Recobrimento comum"),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="white",
            mec=_INK,
            ms=3.2,
            label="Centros de perspectiva",
        ),
        Line2D(
            [],
            [],
            marker="+",
            ls="",
            color=_INK,
            ms=5.2,
            label="Verificadores fornecidos",
        ),
        Patch(facecolor="none", label="Quadro de (b)", **frame_style),
        Patch(label="Triagem final", **triage_style),
        Line2D(
            [],
            [],
            marker="D",
            ls="",
            mfc=_BUILDING,
            mec=_INK,
            ms=4.3,
            label="Posições aproximadas",
        ),
    ]
    figure.legend(
        handles=keys,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.013),
        ncols=4,
        frameon=False,
        handlelength=1.55,
        columnspacing=1.15,
    )
    composition = {
        "limites_xy_m": {"a": list(block_view), "b": list(frame)},
        "rotulos_pegadas": footprint_labels,
        "deslocamentos_centros_pt": _CENTER_OFFSETS,
        "deslocamentos_verificadores_pt": {
            f"P{point}": offset for point, offset in _CHECK_OFFSETS.items()
        },
    }
    return ArticleFigure(BLOCK_FIGURE, figure, data.inputs, data.checks, composition)


def crop_bounds(points, image_size, *, fraction, minimum_px):
    """Return a padded, clamped crop in Pillow's half-open integer coordinates."""
    pixels = np.asarray(points, dtype=float)
    extent = np.asarray(image_size)
    if (
        pixels.ndim != 2
        or pixels.shape[1] != 2
        or not pixels.size
        or not np.isfinite(pixels).all()
        or np.any((pixels < 0) | (pixels >= extent))
    ):
        raise ValueError("O recorte requer coordenadas válidas dentro da imagem.")
    if not np.isfinite([fraction, minimum_px]).all() or min(fraction, minimum_px) < 0:
        raise ValueError("A margem do recorte deve ser finita e não negativa.")
    low, high = pixels.min(axis=0), pixels.max(axis=0)
    margin = max(minimum_px, float(np.max(high - low)) * fraction)
    left, top = np.maximum(0, np.floor(low - margin)).astype(int)
    right, bottom = np.minimum(extent, np.ceil(high + margin + 1)).astype(int)
    return int(left), int(top), int(right), int(bottom)


def _expand_crop(bounds, window_px, image_size):
    """Expand a crop about its center and shift it back inside the sensor."""
    left, top, right, bottom = bounds
    width = min(image_size[0], max(right - left, ceil(window_px[0])))
    height = min(image_size[1], max(bottom - top, ceil(window_px[1])))
    x = min(max(0, floor((left + right - width) / 2)), image_size[0] - width)
    y = min(max(0, floor((top + bottom - height) / 2)), image_size[1] - height)
    return x, y, x + width, y + height


def _draw_crop(axis, image, bounds):
    """Use the selection editor's pixel-center convention on a native JPEG crop."""
    left, top, right, bottom = bounds
    extent = (left - 0.5, right - 0.5, bottom - 0.5, top - 0.5)
    with image.crop(bounds) as raster:
        axis.imshow(
            np.asarray(raster), extent=extent, origin="upper", interpolation="hanning"
        )
    axis.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
    axis.set_axis_off()


def _pixel_scale(axis, bounds, length, *, align_left=False):
    left, top, right, bottom = bounds
    inset = 0.06 * (right - left)
    x = left + inset if align_left else right - inset - length
    y = bottom - 0.085 * (bottom - top)
    stroke = [patheffects.withStroke(linewidth=2.8, foreground=_INK)]
    axis.plot(
        [x, x + length], [y, y], lw=1.4, color="white", path_effects=stroke, zorder=7
    )
    _label(axis, f"{length} px", (x + length / 2, y), (0, 3), color="white", halo=_INK)


def _roof_outline(axis, pixels):
    closed = np.vstack([pixels, pixels[0]])
    axis.plot(
        *closed.T,
        lw=0.8,
        color=_ROOF_LINE,
        zorder=5,
        path_effects=[patheffects.withStroke(linewidth=1.65, foreground=_INK)],
    )
    axis.plot(*pixels.T, "o", ms=2.15, mfc="white", mec=_INK, mew=0.45, zorder=6)


def draw_roofs(
    data,
    *,
    size_mm,
    vertex_labels=VERTEX_LABELS,
    overview_margin_px=160,
    detail_fraction=0.105,
    detail_minimum_px=32,
):
    """Compose six panels with a common pixel scale across the individual roofs."""
    figure = Figure(figsize=mm_to_inches(size_mm), layout="none")
    grid = figure.add_gridspec(
        2,
        1,
        left=0.009,
        right=0.991,
        bottom=0.057,
        top=0.951,
        hspace=0.13,
        height_ratios=(54, 51),
    )
    upper = grid[0].subgridspec(1, 3, width_ratios=(74, 42, 46), wspace=0.067)
    lower = grid[1].subgridspec(1, 3, width_ratios=(43, 54, 65), wspace=0.067)
    axes = [figure.add_subplot(cell) for row in (upper, lower) for cell in row]
    overview, *details = axes
    buildings = list(data.buildings.index)
    groups = dict(tuple(data.vertices.groupby("building_id", sort=False)))
    image_size = tuple(data.checks["sensor_px"])
    markers = data.buildings[_MARKER_PIXELS].to_numpy()
    all_points = np.vstack((data.vertices[_IMAGE_XY].to_numpy(), markers))
    overview_bounds = crop_bounds(
        all_points, image_size, fraction=0, minimum_px=overview_margin_px
    )
    detail_bounds = [
        crop_bounds(
            groups[key][_IMAGE_XY],
            image_size,
            fraction=detail_fraction,
            minimum_px=detail_minimum_px,
        )
        for key in buildings
    ]

    # Map both rows of slots to physical sizes before choosing the detail scale.
    panel_mm = [
        np.asarray((axis.get_position().width, axis.get_position().height)) * size_mm
        for axis in axes
    ]
    crop_px = np.asarray([overview_bounds, *detail_bounds])
    px_per_mm = np.max((crop_px[:, 2:] - crop_px[:, :2]) / panel_mm, axis=1)
    px_per_mm[1:] = max(px_per_mm[1:])
    crops = [
        _expand_crop(bounds, mm * scale, image_size)
        for bounds, mm, scale in zip(crop_px.tolist(), panel_mm, px_per_mm, strict=True)
    ]

    with _open_reference(data.jpeg) as image:
        for index, (axis, bounds) in enumerate(zip(axes, crops, strict=True)):
            _draw_crop(axis, image, bounds)
            _pixel_scale(
                axis, bounds, 500 if index == 0 else 100, align_left=index in (0, 4)
            )

    overview.set_title("(a) Visão geral em I_357", loc="left", pad=4)
    boxes = {}
    for letter, building, axis in zip("bcdef", buildings, details, strict=True):
        axis.set_title(f"({letter}) {building}", loc="left", pad=4)
        group = groups[building]
        pixels = group[_IMAGE_XY].to_numpy()
        left, top, right, bottom = crop_bounds(
            pixels, image_size, fraction=0, minimum_px=56
        )
        boxes[building] = (left, top, right, bottom)
        rect = Rectangle(
            (left, top),
            right - left,
            bottom - top,
            fill=False,
            edgecolor=_ROOF_LINE,
            lw=0.85,
            zorder=5,
            path_effects=[patheffects.withStroke(linewidth=1.55, foreground=_INK)],
        )
        overview.add_patch(rect)
        anchor, offset = ((left, top), (2, 3))
        if (top - crops[0][1]) / px_per_mm[0] < 5:
            anchor, offset = ((left, bottom), (2, -3))
        _label(
            overview, building, anchor, offset, color="white", halo=_INK, weight="bold"
        )
        _roof_outline(axis, pixels)
        for vertex in group.itertuples():
            offset = vertex_labels.get(building, {}).get(vertex.vertex_id)
            if offset is not None:
                _label(
                    axis,
                    vertex.vertex_id,
                    (vertex.col_obs, vertex.row_obs),
                    offset,
                    color="white",
                    halo=_INK,
                    leader=max(map(abs, offset)) >= 10,
                )

    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                color=_ROOF_LINE,
                lw=0.8,
                label="Contorno",
                path_effects=[patheffects.withStroke(linewidth=1.65, foreground=_INK)],
            ),
            Line2D(
                [],
                [],
                marker="o",
                ms=2.15,
                mfc="white",
                mec=_INK,
                ls="",
                label="Vértice ativo",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.007),
        ncols=2,
        frameon=False,
    )
    composition = {
        "paineis": {"a": "Visão geral", **dict(zip("bcdef", buildings, strict=True))},
        "recortes_px": dict(zip("abcdef", crops, strict=True)),
        "caixas_visao_geral_px": boxes,
        "convencao_recortes": "[esquerda, topo, direita exclusiva, base exclusiva]",
        "margens": {
            "geral_px": overview_margin_px,
            "fracao_detalhes": detail_fraction,
            "minimo_detalhes_px": detail_minimum_px,
        },
        "barras_px": [500, 100, 100, 100, 100, 100],
        "px_por_mm": dict(
            zip(
                "abcdef",
                [
                    float(max((np.array(bounds[2:]) - bounds[:2]) / mm))
                    for bounds, mm in zip(crops, panel_mm, strict=True)
                ],
                strict=True,
            )
        ),
        "deslocamentos_rotulos_pt": vertex_labels,
    }
    return ArticleFigure(ROOFS_FIGURE, figure, data.inputs, data.checks, composition)


def _export(figure, path, dpi):
    """Use a fixed media box and keep text and linework vector in the PDF."""
    if path.suffix == ".pdf":
        figure.savefig(
            path, dpi=dpi, facecolor="white", metadata={"CreationDate": None}
        )
        with path.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError(f"Exportação em PDF inválida: {path.name}.")
        return {}
    figure.savefig(path, dpi=dpi, facecolor="white")
    with Image.open(path) as image:
        expected = figure.get_size_inches() * dpi
        if image.format != "PNG" or np.any(np.abs(image.size - expected) > 1):
            raise ValueError(f"Dimensões PNG inesperadas: {path.name}.")
        if (
            abs(image.info["dpi"][0] - dpi) > 0.1
            or abs(image.info["dpi"][1] - dpi) > 0.1
        ):
            raise ValueError(f"Resolução PNG inesperada: {path.name}.")
        image.verify()
        return {"dimensoes_px": list(image.size), "dpi": dpi}


def export_article_figures(paths, figures, *, formats, dpi, style):
    """Persist a complete, content-addressed figure bundle using the project journal."""
    if (
        not figures
        or len(set(formats)) != len(formats)
        or not formats
        or not set(formats) <= {"pdf", "png"}
        or not np.isfinite(dpi)
        or dpi <= 0
    ):
        raise ValueError(
            "Selecione figuras, formatos PDF/PNG distintos e uma resolução válida."
        )
    stage = paths.diagnostic_stage(ARTICLE_STAGES["13"])
    source_code = {
        "notebook": (NOTEBOOK, "13"),
        "modulo": (module_path("figuras_artigo"), "13"),
    }
    if any(item.name.startswith("13-results-") for item in figures):
        source_code["modulo_resultados"] = (module_path("figuras_resultados"), "13")
    code = _source_records(paths, source_code)
    manifest = {
        "schema": 1,
        "stage": "13",
        "codigo": code,
        "estilo": style,
        "dpi_exportacao": dpi,
        "software": {
            "python": platform.python_version(),
            "matplotlib": mpl.__version__,
            "pillow": PIL.__version__,
            "shapely": shapely.__version__,
        },
        "figures": {},
    }
    with (
        locked_update(paths, stage / ".figures-update") as update,
        mpl.rc_context(style),
    ):
        with TemporaryDirectory(dir=update.directory, prefix="work-") as temporary:
            work = Path(temporary)
            (work / "figures").mkdir()
            products = {}
            for item in figures:
                if item.name in manifest["figures"]:
                    raise ValueError(f"Figura repetida no manifesto: {item.name}.")
                files = {}
                for extension in formats:
                    name = f"figures/{item.name}.{extension}"
                    path = work / name
                    export = _export(item.figure, path, dpi)
                    files[name] = dict(formato=extension, **export, **file_record(path))
                    products[name] = path
                _verify_sources(paths, item.inputs)
                manifest["figures"][item.name] = {
                    "entradas": item.inputs,
                    "verificacoes": item.checks,
                    "composicao": item.composition,
                    "dimensoes_mm": [
                        round(float(x) * 25.4, 6) for x in item.figure.get_size_inches()
                    ],
                    "produtos": files,
                }
            content = json_text(manifest)
            snapshot = stage / "runs" / sha256(content.encode()).hexdigest()[:20]
            manifest_file = work / "manifest.json"
            manifest_file.write_text(content, encoding="utf-8")
            products["manifest.json"] = manifest_file
            update.replace({snapshot / name: path for name, path in products.items()})
    return snapshot, manifest


def _publication_status(paths, records):
    _verify_sources(paths, records)
    return "technically_valid"


def publish_article_figures(paths, snapshot):
    """Publish each figure pair independently and keep an auditable receipt for each."""
    manifest_path = paths.path(snapshot / "manifest.json", strict=True)
    manifest = read_json(manifest_path)
    publisher = ArticlePublisher(paths.root)
    published = []
    for name, entry in manifest["figures"].items():
        files = {
            filename: {key: record[key] for key in ("bytes", "sha256")}
            for filename, record in entry["produtos"].items()
        }
        candidate = publisher.prepare(
            "13",
            snapshot,
            files,
            manifest=manifest_path,
            slot=name.removeprefix("13-data-").removeprefix("13-"),
        )
        published.extend(
            publisher.publish(
                candidate,
                figures_only=True,
                approval_check=lambda: _publication_status(paths, entry["entradas"]),
            )
        )
    return published
