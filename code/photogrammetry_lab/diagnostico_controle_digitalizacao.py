"""Inspect two discrepant control pairs using the persisted 11A, 11B and 11C records."""

from contextlib import ExitStack
from math import ceil, hypot
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import rasterio
from rasterio.windows import bounds as window_bounds

from .armazenamento import locked_update, read_json
from .auditoria_digitalizacao import PIXEL_ATOL, XY_ATOL_M, _different_fields, _verify_sample
from .catalogo_produtos import _check_reference
from .consolidacao_digitalizacao import (
    CONSOLIDATION, load_current_consolidation, scientific_table, verify_consolidation,
)
from .diagnosticos_digitalizacao import _markdown_table, _rgba
from .diagnosticos_ortofotos import SEAM_COLOUR, _map, _save, _sources_style
from .filtragem_nuvens import _artifact, _publish_artifact
from .geometria_digitalizacao import SeamWindow
from .mosaicos import LocalGrid
from .ortorretificacao import read_terrain
from .paths import ProjectPaths
from .preparacao_imagens import _open_image
from .propostas_digitalizacao import MosaicAudit, ProposalSettings, VERTEX_KEY
from .revisao_classificacao import _reference
from .revisao_digitalizacao import _POSITION_COLUMNS

CASES = (("C08", "E02", "V06"), ("C05", "E04", "V01"))
PHOTO_KEY = ("building_id", "vertex_id", "image")
BLUE = "#1676d5"
RED = "#e5293a"
YELLOW = "#ffd559"
HALO = [withStroke(linewidth=2.5, foreground="#17242b")]
# Visual descriptions apply to the inspected 11C snapshot.
INSPECTED_RUN = "ea112c865ab7ac02c80bb1c87fd7f7298e03edef4dcd210085cd4275bae95ce9"
VISUAL_NOTES = {
    CASES[0]: (
        "No mosaico, o controle está junto ao encontro de superfícies da cobertura. A posição "
        "definitiva está na borda externa voltada para o corredor entre as edificações.",
        "A presença desses dois elementos torna plausível a identificação de feições diferentes. "
        "As fotografias auxiliares mostram o encontro das superfícies sob outras perspectivas.",
    ),
    CASES[1]: (
        "As duas posições ficam na vizinhança do canto do telhado azul, onde uma faixa clara "
        "estreita encontra a zona em sombra.",
        "A escolha do ponto na transição entre borda, faixa clara e sombra é uma hipótese "
        "a examinar. A representação da borda também pode sofrer influência do MDT.",
    ),
}


def _indexed(frame, fields):
    indexed = frame.set_index(list(fields), drop=False)
    if not indexed.index.is_unique:
        raise ValueError(f"Chaves duplicadas para {fields}.")
    return indexed


def _read_csv(paths, reference):
    return pd.read_csv(_check_reference(paths, reference), float_precision="round_trip")


def _record(frame, key):
    row = frame.loc[key]
    return {name: value if pd.notna(value) else None for name, value in row.items()}


def _compare(label, expected, observed, atol=XY_ATOL_M):
    if not np.allclose(expected, observed, rtol=0, atol=atol):
        raise ValueError(f"{label} diverge dos registros persistidos.")


def _xy(record, prefix=""):
    return np.array([record[prefix + "x_m"], record[prefix + "y_m"]])


def _history(key, pair, events, records):
    result = []
    confirmed = set()
    for event in events:
        if tuple(event["task"]) != key[:2]:
            continue
        positions = [record for record in event["records"] if record["vertex_id"] == key[2]]
        if not positions and key[2] not in event["exposed"]:
            continue
        if len(positions) > 1:
            raise ValueError(f"Evento duplicado para {key}.")
        position = positions[0] if positions else {}
        phase = "manual" if event["phase"] == "control" else "final"
        if event["id"] == pair[f"{phase}_event_id"]:
            fields = (*_POSITION_COLUMNS, "candidate_id", "timestamp", "notes", "status", "orthophoto_id", "mdt_id")
            if _different_fields(position, records[phase], fields):
                raise ValueError(f"Evento e tabela 11B incompatíveis para {key}.")
            confirmed.add(phase)
        result.append(dict(event_id=event["id"], prior_event_id=event["previous"], phase=event["phase"],
                           action=event["action"], timestamp=event["timestamp"], reviewer=event["reviewer"],
                           assistance_exposed=key[2] in event["exposed"]) | {
            name: position.get(name) for name in ("status", "x_m", "y_m", "candidate_id", "notes")
        })
    if confirmed != set(records):
        raise ValueError(f"Histórico 11B incompleto para {key}.")
    return result


def _audit_case(paths, sources, key, pair, definitive, records, original, events):
    experiment, building, vertex = key
    configuration = sources["configurations"][experiment]
    proposal = _artifact(_check_reference(paths, sources["proposals"]["cases"]["/".join(key[:2])]).parent)
    mosaic = _artifact(_check_reference(paths, configuration["orthophoto"]).parent)
    terrain = configuration["mdt"]
    mdt = read_json(_check_reference(paths, terrain["mdt_manifest"]))
    if (proposal.manifest["request"]["orthophoto"] != configuration["orthophoto"]
            or proposal.manifest["request"]["terrain"] != terrain
            or mosaic.manifest["request"]["source"] != terrain
            or mosaic.manifest["request"]["photographs"] != configuration["photographs"]):
        raise ValueError(f"Versões de ortofoto, fotografias, proposta e MDT incompatíveis para {key}.")

    observed = []
    for observation in proposal.manifest["request"]["observations"]:
        row = _record(original, tuple(observation[field] for field in PHOTO_KEY))
        fields = ("status", "origem")
        if any(row[field] != observation[field] for field in fields):
            raise ValueError(f"Estado da observação fotográfica incompatível para {key}.")
        _compare(f"{key} {observation['image']} (06/11A)", [row["col_obs"], row["row_obs"]],
                 [observation["col_obs"], observation["row_obs"]], PIXEL_ATOL)
        observed.append(observation | {"notas_06": row["observacoes"]})
    # Use the verified case tables, whose rows retain the original convention of the proposal.
    candidate_table = proposal.table("candidatos")
    candidates = candidate_table.loc[candidate_table["vertex_id"].eq(vertex)]
    principal = _record(_indexed(proposal.table("propostas"), VERTEX_KEY), key)
    candidate = _record(_indexed(candidates, ("candidate_id",)), principal["main_candidate_id"])
    source_observation = next(row for row in observed if row["observation_id"] == candidate["observation_id"])
    if (not pair["pair_valid"] or not candidate["compatible"]
            or not (pair["final_candidate_id"] == candidate["candidate_id"] == definitive["candidate_id"]
                    == records["final"]["candidate_id"])
            or not (candidate["image"] == pair["raw_proposal_image"] == source_observation["image"])
            or (candidate["orthophoto_id"], candidate["mdt_id"]) != (mosaic.id, mdt["execution_id"])
            or source_observation["observation_id"] != definitive["original_observation_id"]):
        raise ValueError(f"Proposta principal ou vínculo com o registro definitivo incompatível para {key}.")
    _compare(f"{key} observação geradora (11A/11C)",
             [source_observation["col_obs"], source_observation["row_obs"]],
             [definitive["original_observation_col"], definitive["original_observation_row"]], PIXEL_ATOL)
    _compare(f"{key} definitivo (11A/11C)",
             [candidate["x_ortho_m"], candidate["y_ortho_m"]], _xy(pair, "final_"))
    _compare(f"{key} definitivo (vértices/controle 11C)", _xy(definitive), _xy(pair, "final_"))
    for phase, record in records.items():
        if ((record["orthophoto_id"], record["mdt_id"], record["proposal_case_id"])
                != (mosaic.id, mdt["execution_id"], proposal.id)
                or record["proposal_run_id"] != Path(sources["proposals"]["manifest"]["path"]).parent.name
                or record["orthophoto_id"] != pair["orthophoto_id"]
                or record["image"] != pair[f"{phase}_radiometric_image"]
                or record["notes"] != pair[f"{phase}_notes"]):
            raise ValueError(f"Vínculo da medição {phase} incompatível para {key}.")
        _compare(f"{key} {phase} (11B/11C)", _xy(record), _xy(pair, phase + "_"))
        _compare(f"{key} ângulo de {phase} (11B/11C)",
                 record["view_angle_deg"], pair[f"{phase}_view_angle_deg"])

    delta = _xy(pair, "manual_") - _xy(pair, "final_")
    metres = hypot(*delta)
    _compare(f"{key} discrepância", [*delta, metres, metres / configuration["resolution_m"]],
             [pair[name] for name in ("delta_x_m", "delta_y_m", "distance_m", "distance_px")])
    history = _history(key, pair, events, records)
    photos = pd.DataFrame(observed)
    pair |= dict(proposal_case_id=proposal.id, proposal_image=candidate["image"],
                 proposal_observation_id=source_observation["observation_id"],
                 proposal_col_photo=source_observation["col_obs"], proposal_row_photo=source_observation["row_obs"],
                 proposal_observation_origin=source_observation["origem"],
                 proposal_compatible_candidates=principal["compatible_count"],
                 proposal_ambiguity_11a=principal["ambiguous"],
                 mdt_limitation=definitive["mdt_limitation"], building_limitation=definitive["building_limitation"])
    return mosaic, terrain, candidate, photos, candidates, history


def _photo_box(points, image, margin, *, square=False):
    coordinates = np.asarray(points)
    low = np.floor(coordinates.min(axis=0)).astype(int) - margin
    high = np.ceil(coordinates.max(axis=0)).astype(int) + margin + 1
    if square:
        high = low + max(high - low)
    left, top = np.maximum(low, 0)
    right, bottom = np.minimum(high, image.size)
    return int(left), int(top), int(right), int(bottom)


def _open_crops(paths, mosaic, confirmed, roof, vertex, main_image):
    """Read only the selected details and the full roof in the generating photograph."""
    details, context = {}, None
    for observation in confirmed.loc[confirmed["vertex_id"].eq(vertex)].itertuples(index=False):
        name = observation.image
        declared = mosaic.manifest["request"]["photographs"][name]
        position = (observation.col_obs, observation.row_obs)
        with _open_image(_check_reference(paths, declared["file"])) as image:
            if image.size != (declared["width"], declared["height"]) or declared["apply_exif_orientation"]:
                raise ValueError(f"Convenção da fotografia original incompatível para {name}.")
            box = _photo_box([position], image, 100, square=True)
            pixels = np.asarray(image.crop(box).convert("RGB"))
            details[name] = (pixels, _photo_extent(box), position, box)
            if name == main_image:
                chain = roof[["vertex_id"]].merge(
                    confirmed.loc[confirmed["image"].eq(name)], on="vertex_id", how="left", validate="one_to_one",
                )
                box = _photo_box(chain[["col_obs", "row_obs"]].dropna().to_numpy(), image, 75)
                context = (np.asarray(image.crop(box).convert("RGB")), _photo_extent(box), chain, box)
    return details, context


def _photo_extent(box):
    left, top, right, bottom = box
    return left - .5, right - .5, bottom - .5, top - .5


def _map_crop(ax, raster, extent, title, **style):
    picture = _map(ax, raster, extent, "", **style)
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    return picture


def _scale(ax, extent, unit, *, right=False):
    width = abs(extent[1] - extent[0])
    lengths = [factor * 10. ** power for factor in (1, 2, 5) for power in range(-2, 5)]
    step = max(length for length in lengths if length <= width / 4)
    left = .945 - step / width if right else .055
    ax.plot([left, left + step / width], [.07, .07], transform=ax.transAxes,
            lw=2.3, color="white", path_effects=HALO)
    ax.text(left + step / (2 * width), .089, f"{step:g} {unit}".replace(".", ","),
            transform=ax.transAxes, ha="center", va="bottom", color="white", fontsize=8, path_effects=HALO)


def _outline(ax, coordinates, names, corner, adjacent=()):
    coordinates = np.asarray(coordinates, dtype=float)
    ax.plot(*np.vstack([coordinates, coordinates[0]]).T, lw=1.15, color="#8bf6df", path_effects=HALO)
    span = [ax.get_xlim()[1] - ax.get_xlim()[0], ax.get_ylim()[1] - ax.get_ylim()[0]]
    relative = (coordinates - np.nanmean(coordinates, axis=0)) / span
    for index, (position, name) in enumerate(zip(coordinates, names, strict=True)):
        if not np.isfinite(position).all():
            continue
        color = YELLOW if name == corner else "#8bf6df" if name in adjacent else "white"
        ax.plot(*position, "o", ms=2.4, color=color, zorder=2)
        offset = np.where(relative[index] >= 0, 5, -5)
        separations = relative[index] - relative
        distances = np.linalg.norm(separations, axis=1)
        distances[index] = np.inf
        distances[~np.isfinite(distances)] = np.inf
        closest = int(distances.argmin())
        leader = None
        if distances[closest] < .075:
            axis = int(np.abs(separations[closest]).argmax())
            direction = np.sign(separations[closest, axis]) or (1 if index > closest else -1)
            offset[axis] = 10 * direction
            leader = dict(arrowstyle="-", color=color, lw=.65, shrinkA=1.4, shrinkB=2.5)
        ax.annotate(name, position, xytext=offset, textcoords="offset points", arrowprops=leader,
                    ha="left" if offset[0] > 0 else "right", va="bottom" if offset[1] > 0 else "top", fontsize=8.1,
                    fontweight="bold" if name in (corner, *adjacent) else "normal",
                    color=color, path_effects=HALO)


def _pair_overlay(ax, xy, *, segment=False):
    if segment:
        ax.plot(*xy.T, color="white", ls="--", lw=1.1, path_effects=HALO, zorder=3)
    for (x, y), marker, color in zip(xy, ("+", "o"), (BLUE, RED), strict=True):
        ax.plot(x, y, marker=marker, ms=7.8, mew=1.7, mfc="none", mec=color, ls="none",
                path_effects=[withStroke(linewidth=2.55, foreground="white")], zorder=4)


def _export_png_pair(directory, stem, pixels, extent, points):
    """Repeat native raster pixels by an integer factor and overlay the same positions."""
    height, width = pixels.shape[:2]
    factor = max(1, ceil(1000 / max(height, width)))
    image = Image.fromarray(pixels).resize((width * factor, height * factor), Image.Resampling.NEAREST)
    image.save(directory / f"{stem}_sem_marcadores.png")
    draw = ImageDraw.Draw(image)
    xmin, xmax, ymin, ymax = extent
    displayed = [(float((x - xmin) / (xmax - xmin) * image.width),
                  float((y - ymax) / (ymin - ymax) * image.height)) for x, y in points]
    if len(displayed) == 2:
        a, b = np.asarray(displayed)
        step = 10 / max(hypot(*(b - a)), 10)
        for start in np.arange(0, 1, 2 * step):
            draw.line((tuple(a + start * (b - a)), tuple(a + min(1, start + step) * (b - a))),
                      fill="white", width=2)
    for index, (x, y) in enumerate(displayed):
        mark = (x - 9, y - 9, x + 9, y + 9)
        if len(displayed) == 2 and index == 0:
            for ink, width in (("white", 6), (BLUE, 3)):
                draw.line((x - 9, y, x + 9, y), fill=ink, width=width)
                draw.line((x, y - 9, x, y + 9), fill=ink, width=width)
        else:
            draw.ellipse(mark, outline="#1c292f", width=4)
            draw.ellipse(mark, outline=RED if index == 1 else YELLOW, width=2)
    image.save(directory / f"{stem}_com_marcadores.png")
    return dict(native_shape=[height, pixels.shape[1]], extent=list(extent), scale_factor=factor,
                markers_in_source=list(map(tuple, points)), markers_in_png=displayed)


def _square_window(grid, points, minimum, margin):
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    half = max(minimum / 2, (high - low).max() / 2 + margin)
    left, bottom = center - half
    right, top = center + half
    return grid.window_for((left, bottom, right, top))


def _plot_case(directory, key, pair, roof, context, details, candidates, audit, terrain, xy):
    """Render shared native-grid panels and export both versions of each detail."""
    distance = pair["distance_m"]
    window = _square_window(audit.grid, xy, 7.5 if distance > 1 else 2.1, .8)
    roof_points = roof[["x_m", "y_m"]].to_numpy()
    roof_window = _square_window(audit.grid, np.vstack([roof_points, xy]), 0, 2.2)
    extent = LocalGrid(tuple(window_bounds(window, audit.mosaic.transform)), audit.grid.resolution).extent
    roof_extent = LocalGrid(tuple(window_bounds(roof_window, audit.mosaic.transform)), audit.grid.resolution).extent
    rgb, roof_rgb = _rgba(audit.mosaic, window), _rgba(audit.mosaic, roof_window)
    source, seams = audit.source_window(window)
    grid, values, _, support = terrain
    terrain_window = _square_window(grid, xy, 11, 3)
    terrain_extent = LocalGrid(tuple(window_bounds(terrain_window, grid.transform)), grid.resolution).extent
    terrain_values = np.ma.masked_invalid(values[terrain_window.toslices()])
    support_values = support.read(1, window=terrain_window, masked=True)

    figure = plt.figure(figsize=(15.5, 12.6), layout="constrained")
    panel_grid = figure.add_gridspec(3, 3, height_ratios=(.95, 1, 1))
    figure.suptitle(f"{'/'.join(key)}    Diagnóstico da amostra de controle", fontsize=17, weight="bold")
    ax = figure.add_subplot(panel_grid[0, 0])
    original, photo_extent, photo_chain, context_box = context
    _map_crop(ax, original, photo_extent, f"A | Fotografia original {pair['proposal_image']}")
    _outline(ax, photo_chain[["col_obs", "row_obs"]], photo_chain.vertex_id, key[2])
    original_position = details[pair["proposal_image"]][2]
    ax.plot(*original_position, "o", ms=7.5, mfc="none", mec=YELLOW, mew=1.5, path_effects=HALO)
    _scale(ax, photo_extent, "px", right=True)

    others = candidates.loc[candidates["image"].ne(pair["proposal_image"])].sort_values("ray_view_angle_deg")
    auxiliary = list(dict.fromkeys(others.iloc[[0, -1]]["image"])) if len(others) else []
    displayed = [pair["proposal_image"], *auxiliary]
    upper = panel_grid[0, 1:].subgridspec(1, len(displayed))
    for index, name in enumerate(displayed):
        pixels, ext, position, _ = details[name]
        ax = figure.add_subplot(upper[0, index])
        label = f"B | {name} · geradora" if index == 0 else f"{name} · vista auxiliar"
        _map_crop(ax, pixels, ext, label)
        ax.plot(*position, "o", ms=7.5, mfc="none", mec=YELLOW, mew=1.5, path_effects=HALO)
        _scale(ax, ext, "px")

    clean_ax = figure.add_subplot(panel_grid[1, 0])
    _map_crop(clean_ax, rgb, extent, "C | Ortofoto para inspeção")
    annotated_ax = figure.add_subplot(panel_grid[1, 1])
    measure = f"{distance:.3f} m".replace(".", ",")
    _map_crop(annotated_ax, rgb, extent, f"D | Controle e definitivo · {measure}")
    _pair_overlay(annotated_ax, xy, segment=True)
    _scale(annotated_ax, extent, "m")
    ax = figure.add_subplot(panel_grid[1, 2])
    _map_crop(ax, roof_rgb, roof_extent, "E | Contexto do contorno definitivo")
    _outline(ax, roof_points, roof.vertex_id, key[2], (pair["previous_vertex_id"], pair["next_vertex_id"]))
    _pair_overlay(ax, xy)
    _scale(ax, roof_extent, "m", right=True)

    source_ax = figure.add_subplot(panel_grid[2, 0])
    colours, norm = _sources_style()
    transitions = pair["radiometric_transitions"]
    _map_crop(source_ax, source, extent, f"F | Proveniência · {transitions} transições", cmap=colours, norm=norm, seams=seams)
    legend = [Patch(facecolor=colours(norm(code)), edgecolor="#64717b",
                    label=audit.codes[code] if code else "Área inválida") for code in np.unique(source)]
    if len(seams):
        legend.append(Line2D([], [], lw=1.5, color=SEAM_COLOUR, label="Costura"))
    source_ax.legend(handles=legend, loc="upper right", framealpha=.96, fontsize=8, ncols=2)
    _pair_overlay(source_ax, xy, segment=True)
    _scale(source_ax, extent, "m")

    for column, data, cmap, title, colorbar in (
        (1, terrain_values, "terrain", "G | Modelo digital do terreno", "Cota auxiliar (m)"),
        (2, support_values, "cividis", "Suporte espacial do MDT", "Distância à amostra mais próxima (m)"),
    ):
        ax = figure.add_subplot(panel_grid[2, column])
        image = _map_crop(ax, data, terrain_extent, title, cmap=cmap)
        figure.colorbar(image, ax=ax, location="right", label=colorbar, shrink=.72, fraction=.05).ax.tick_params(labelsize=8)
        _pair_overlay(ax, xy)
        _scale(ax, terrain_extent, "m")

    figure.legend(handles=[
        Line2D([], [], marker="+", color=BLUE, ls="", mew=1.7, label="Medição de controle"),
        Line2D([], [], marker="o", markerfacecolor="none", color=RED, ls="", mew=1.7, label="Posição definitiva"),
        Line2D([], [], color="#526571", ls="--", label="Segmento entre posições"),
        Line2D([], [], marker="o", markerfacecolor="none", color="#b88808", ls="", mew=1.7, label="Observação na fotografia"),
    ], loc="outside lower center", ncols=4, frameon=False, fontsize=10)
    figure.canvas.draw()
    panel_sizes = [[ax.bbox.width / figure.dpi, ax.bbox.height / figure.dpi]
                   for ax in (clean_ax, annotated_ax, source_ax)]
    if not np.allclose(panel_sizes, panel_sizes[0], atol=.01, rtol=0):
        plt.close(figure)
        raise ValueError(f"Escalas de impressão diferentes nos painéis C, D e F de {key}.")
    _save(figure, directory, "diagnostico")

    crops = directory / "recortes"
    crops.mkdir()
    exports = {"ortofoto": _export_png_pair(crops, "ortofoto", rgb, extent, xy)}
    exports["ortofoto"]["window_col_row_width_height"] = list(window.flatten())
    for name, (pixels, ext, position, box) in details.items():
        tag = f"fotografia_{name}"
        exports[tag] = _export_png_pair(crops, tag, pixels, ext, [position])
        exports[tag]["box_col_row"] = list(box)
    return dict(
        crops=exports, panel_b_photos=displayed, original_context_box=list(context_box),
        panel_cdf_inches=panel_sizes,
        contour_window=list(roof_window.flatten()), terrain_window=list(terrain_window.flatten()),
    )


def _verify_and_render(directory, paths, parameters, key, pair, roof, mosaic, terrain_refs,
                       records, principal, photos, candidates):
    convention = parameters["coordinate_convention"]
    grid = LocalGrid(tuple(convention["bounds"]), convention["resolution_metres"], tuple(convention["origin"]))
    settings = ProposalSettings(**parameters["proposal_settings"])
    if grid.resolution != pair["resolution_m"]:
        raise ValueError(f"Resolução incompatível para {key}.")
    xy = np.array([_xy(pair, "manual_"), _xy(pair, "final_")])
    terrain = read_terrain(paths, terrain_refs, grid.origin)
    details, context = _open_crops(paths, mosaic, photos, roof, key[2], pair["proposal_image"])
    with ExitStack() as stack:
        audit = MosaicAudit(stack, mosaic, grid, settings)
        support = stack.enter_context(rasterio.open(_check_reference(paths, terrain_refs["mdt_support"])))
        terrain = (*terrain, support)
        for phase, record in records.items():
            evidence = _verify_sample(record, audit, terrain, key, principal if phase == "final" else None)
            if evidence["source_code"] != pair[f"{phase}_source_code"]:
                raise ValueError(f"Código de origem divergente para {key} ({phase}).")
            pair.update({f"{phase}_{field}": record[field] for field in (
                "mdt_z_m", "mdt_direct", "mdt_valid", "support_distance_m",
                "support_max_edge_m", "support_triangle_area_m2", "seam_search_m",
            )})
        path = SeamWindow.around(audit, xy).edge(xy[0], xy[1])
        pair |= {name: path[name] for name in (
            "radiometric_transitions", "seam_relation", "invalid_length_m", "source_images",
        )}
        location = list(roof.vertex_id).index(key[2])
        for name, step in (("previous", -1), ("next", 1)):
            adjacent = roof.iloc[(location + step) % len(roof)]
            pair[f"{name}_vertex_id"] = adjacent["vertex_id"]
            for phase, point in zip(("manual", "final"), xy, strict=True):
                pair[f"{phase}_to_{name}_m"] = hypot(*(point - _xy(adjacent)))
        return _plot_case(directory, key, pair, roof, context, details, candidates, audit, terrain, xy)


def _decimal(value, digits=3):
    return "n/d" if value is None else f"{value:.{digits}f}".replace(".", ",")


def _report(work, run, results):
    frame = pd.DataFrame(results).assign(caso=lambda f: f[list(VERTEX_KEY)].agg("/".join, axis=1))
    for column in ("delta_x_m", "delta_y_m", "distance_m"):
        frame[column] = frame[column].map(lambda value: _decimal(value, 6))
    text = [
        "# Etapa 11C - Diagnóstico dos casos discrepantes do controle",
        f"Consolidação {run.id}. Os pares foram confrontados com o candidato principal e a "
        "observação fotográfica da 11A, as medições e os eventos da 11B e os produtos da 11C. "
        "Os manifestos vinculam as versões da ortofoto, das fotografias e do MDT. A conferência "
        "amostrou as posições com as máscaras, os códigos de origem, os ângulos e o suporte do MDT.",
        "## Discrepâncias verificadas",
        "As componentes seguem controle menos definitivo. As distâncias em pixels usam a grade "
        "da ortofoto. A tabela completa inclui as coordenadas, as declarações, os identificadores "
        "e as distâncias aos vértices anterior e seguinte na ordem do contorno.",
        _markdown_table(frame, dict(caso="Caso", delta_x_m="ΔX (m)", delta_y_m="ΔY (m)",
                                   distance_m="Distância (m)", distance_px="Distância (px)",
                                   sample_squared_share_pct="Fração de Σd² (%)", proposal_image="Fotografia geradora")),
    ]
    for row in results:
        key = tuple(row[name] for name in VERTEX_KEY)
        folder = "_".join(key)
        text.extend([
            f"## {'/'.join(key)}",
            f"Origem radiométrica do controle **{row['manual_radiometric_image']}** e da definitiva "
            f"**{row['final_radiometric_image']}**, na mesma versão do mosaico. O segmento tem "
            f"{row['radiometric_transitions']} transições e {_decimal(row['invalid_length_m'])} m sem cobertura válida. "
            f"As distâncias às costuras na 11C são {_decimal(row['manual_seam_distance_m'])} m e "
            f"{_decimal(row['final_seam_distance_m'])} m, na ordem controle e definitiva.",
            f"As cotas auxiliares do MDT são {_decimal(row['manual_mdt_z_m'])} m e "
            f"{_decimal(row['final_mdt_z_m'])} m. As distâncias à amostra mais próxima na grade de "
            f"suporte são {_decimal(row['manual_support_distance_m'])} m e "
            f"{_decimal(row['final_support_distance_m'])} m. O histórico documenta "
            f"as observações do pesquisador e a apresentação da assistência.",
        ])
        if run.id == INSPECTED_RUN:
            seen, hypothesis = VISUAL_NOTES[key]
            text.extend([f"**Leitura visual.** {seen}", f"**Hipótese.** {hypothesis}"])
        text.append(f"[Diagnóstico PDF]({folder}/diagnostico.pdf) · [Diagnóstico PNG]({folder}/diagnostico.png) · "
                    f"[Recortes]({folder}/recortes/)")
    text.extend([
        "## Limites da inspeção",
        "A distinção entre os detalhes depende da visibilidade nas fotografias e da resolução do mosaico. "
        "A cota e o suporte espacial descrevem o MDT. O relevo e a representação da borda podem influenciar "
        "a forma aparente, e ambas as digitalizações usam a mesma ortofoto. A decisão sobre a correspondência "
        "homóloga cabe ao pesquisador.",
        "Os painéis C, D e F usam o mesmo recorte. As fotografias auxiliares do painel B representam "
        "os menores e maiores ângulos de visada disponíveis fora da fotografia geradora. Os PNGs avulsos "
        "ampliam por fator inteiro os pixels nativos para facilitar a inspeção.",
        "[Comparação completa](comparacao.csv) · [Observações fotográficas](observacoes_fotografias.csv) · "
        "[Histórico da 11B](historico.csv) · [Manifesto](manifest.json)",
    ])
    (work / "relatorio.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


def generate_control_review(root=None):
    """Create a versioned diagnostic bundle from the current, hash-verified consolidation."""
    paths = ProjectPaths(root)
    run = load_current_consolidation(paths.root)
    request = run.manifest["request"]
    sources = request["sources"]
    base = paths.diagnostic_stage(CONSOLIDATION / "control_review")
    recipe = dict(stage="11c_focused_control_review", cases=CASES, consolidation=_reference(paths, run.path),
                  review_snapshot_id=sources["review"]["snapshot_id"], script=_reference(paths, Path(__file__)))

    def build(work, _):
        control = scientific_table(run, "controle")
        total_squared = control.loc[control.pair_valid, "distance_m"].pow(2).sum()
        control = _indexed(control, VERTEX_KEY)
        vertices = scientific_table(run, "vertices")
        definitive = _indexed(vertices, VERTEX_KEY)
        review = sources["review"]
        records = {phase: _indexed(_read_csv(paths, review["tables"][table]), VERTEX_KEY)
                   for phase, table in (("manual", "observacoes_controle"), ("final", "observacoes_ortofotos"))}
        original = _indexed(_read_csv(paths, sources["selection"]["confirmed"]), PHOTO_KEY)
        events = [read_json(_check_reference(paths, ref)) for ref in review["events"]]
        comparisons, photo_rows, history_rows, imagery = [], [], [], {}
        for key in CASES:
            experiment, building, vertex = key
            case = "_".join(key)
            pair = _record(control, key)
            pair["sample_squared_share_pct"] = 100 * pair["distance_m"] ** 2 / total_squared
            observations = {phase: _record(records[phase], key) for phase in records}
            roof = vertices.loc[vertices.experiment.eq(experiment) & vertices.building_id.eq(building)]
            roof = roof.sort_values("vertex_order")
            mosaic, terrain, candidate, confirmed, candidates, history = _audit_case(
                paths, sources, key, pair, _record(definitive, key), observations, original, events,
            )
            imagery[case] = _verify_and_render(
                work / case, paths, request["parameters"], key, pair, roof,
                mosaic, terrain, observations, candidate, confirmed, candidates,
            )
            comparisons.append(pair)
            photo_rows.extend(
                dict(experiment=experiment, generating_photo=row["image"] == pair["proposal_image"]) | row
                for row in confirmed.loc[confirmed.vertex_id.eq(vertex)].to_dict("records")
            )
            history_rows.extend(dict(zip(VERTEX_KEY, key, strict=True)) | row for row in history)
        verify_consolidation(paths.root, run)
        for name, rows in (("comparacao", comparisons), ("observacoes_fotografias", photo_rows), ("historico", history_rows)):
            pd.DataFrame(rows).to_csv(work / f"{name}.csv", index=False)
        _report(work, run, comparisons)
        return dict(case_count=len(comparisons), imagery=imagery)

    with locked_update(paths, base / ".update"):
        return _publish_artifact(base, recipe, build)


if __name__ == "__main__":
    print(generate_control_review().directory)
