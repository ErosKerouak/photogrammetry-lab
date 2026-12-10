"""Notebook review controls for the unassisted sample and assisted roof tasks."""

from functools import lru_cache
from html import escape

from IPython.display import display
import ipywidgets as W
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, to_hex
from matplotlib.patheffects import withStroke
import numpy as np
import rasterio
from rasterio.windows import bounds, Window

from .diagnosticos_digitalizacao import SOURCE_COLORS
from .interface_verificacao_ortofotos import CheckPointWidget, _photo_crop, _valid_click
from .medicao_pontos import jpeg_path
from .mosaicos import LocalGrid, seam_segments
from .ortorretificacao import PRODUCTS
from .preparacao_imagens import _open_image
from .revisao_digitalizacao import DEFAULT_NOTES, DEFAULT_REVIEWER, GEOMETRIC_STATES, MEASURED, REASONS, REVIEW_STATES, _outline, review_status

_TOOLS = (("Selecionar", "select"), ("Medir / corrigir", "measure"), ("Zoom", "zoom"), ("Mover", "pan"))
_LAYERS = (
    ("Propostas", "principal", True), ("Identificadores", "ids", True), ("Arestas", "edges", True),
    ("Incompatíveis", "incompatible", False), ("Alternativas", "alternative", False),
    ("Salvas", "saved", True), ("Costuras", "seams", False), ("Proveniência", "source", False),
)
_FILTERS = (("Todas", "all"), ("Pendentes", "pending"), ("Com atenção", "issues"),
            ("Parciais", "partial"), ("Concluídas", "done"))
_ERRORS = (ValueError, OSError, RuntimeError, KeyError, TypeError)
_SOURCE_MAP = ListedColormap(SOURCE_COLORS)
_SOURCE_NORM = BoundaryNorm(np.arange(-.5, len(SOURCE_COLORS) + .5), _SOURCE_MAP.N)
_HIGHLIGHT = [withStroke(linewidth=2.5, foreground="#162027")]


@lru_cache(maxsize=6)
def _crop(path, region, origin, *, rgb=False):
    with rasterio.open(path) as raster:
        grid = LocalGrid.from_dataset(raster, origin)
        window = grid.window_for(region)
        left, bottom, right, top = bounds(window, raster.transform)
        if rgb:
            image = np.dstack((np.moveaxis(raster.read(window=window), 0, -1), raster.dataset_mask(window=window)))
        else:
            image = raster.read(1, window=window, masked=True)
        return image, (left, right, bottom, top)


@lru_cache(maxsize=5)
def _building_photo(path, rectangle):
    with _open_image(path) as photo:
        left, top, right, bottom = rectangle
        right, bottom = min(right, photo.width), min(bottom, photo.height)
        image = np.asarray(photo.crop((left, top, right, bottom)).convert("RGB"))
    return image, (left-.5, right-.5, bottom-.5, top-.5)


class DigitizationWidget:
    """Render native windows once per view and update the review overlays in place."""

    _row = staticmethod(CheckPointWidget._row)
    _button = staticmethod(CheckPointWidget._button)

    def __init__(self, session, *, reviewer=DEFAULT_REVIEWER, default_notes=DEFAULT_NOTES, read_only=False):
        self.session = session
        self.read_only = read_only
        self.default_notes = default_notes
        self.closed = False
        self.updating = True
        self.overlays = True
        self.extent = None
        self.photo_extent = None
        self.overlay_artists = []
        self.photo_selection_artists = []
        self.targets = {}
        self.exposure_ok = True

        with plt.ioff():
            self.figure, (self.photo_axis, self.ortho_axis) = plt.subplots(
                1, 2, figsize=(12.3, 5.5), width_ratios=(1, 1.48), layout="constrained",
            )
        self.canvas = self.figure.canvas
        if not isinstance(self.canvas, W.Widget):
            plt.close(self.figure)
            raise RuntimeError("Ative %matplotlib widget com ipympl para abrir a revisão.")
        self.canvas.toolbar_visible = False
        self.canvas.header_visible = False
        self.canvas.footer_visible = False
        self.canvas.layout.width = "100%"

        style = {"description_width": "initial"}
        self.header, self.totals, self.feedback, self.tool_hint, self.photo_hint = (W.HTML() for _ in range(5))
        self.vertex_info, self.candidate_info, self.alerts, self.status_table = (W.HTML() for _ in range(4))
        self.legend = W.HTML()
        self.progress = W.IntProgress(layout=W.Layout(width="100%"))
        self.phase = W.ToggleButtons(options=[("Amostra de controle", "control"), ("Revisão assistida", "assisted")],
                                    value=session.phase)
        self.filter = W.Dropdown(options=_FILTERS, description="Fila", style=style, layout=W.Layout(width="180px"))
        self.config = W.Dropdown(description="Configuração", style=style, layout=W.Layout(width="165px"))
        self.building = W.Dropdown(description="Edificação", style=style, layout=W.Layout(width="140px"))
        self.control_case = W.Dropdown(description="Caso de controle", style=style, layout=W.Layout(width="275px"))
        self.photo = W.Dropdown(description="Foto original", style=style, layout=W.Layout(width="206px"))
        self.product = W.Dropdown(description="Painel direito", style=style, layout=W.Layout(width="235px"))
        self.vertex = W.Dropdown(description="Vértice", style=style, layout=W.Layout(width="150px"))
        self.candidate = W.Dropdown(description="Candidato", style=style, layout=W.Layout(width="310px"))
        self.tool = W.ToggleButtons(options=_TOOLS, value="select", style={"button_width": "auto"})
        self.layers = {key: W.Checkbox(description=label, value=value, indent=False, layout=W.Layout(width="auto"))
                       for label, key, value in _LAYERS}

        self.author = W.Text(value=reviewer, description="Revisor", style=style, layout=W.Layout(width="360px"))
        self.notes = W.Text(value=default_notes, description="Observações", style=style, layout=W.Layout(width="100%"))
        self.reason = W.Dropdown(options=[("Selecione uma justificativa", ""), *((reason, reason) for reason in REASONS)],
                                 description="Motivo", style=style, layout=W.Layout(width="305px"))
        self.detail = W.Text(description="Complemento", placeholder="Detalhe da não identificação ou da correção",
                             style=style, layout=W.Layout(width="100%"))
        self.prior_seen = W.Checkbox(description="Já havia visto a proposta deste vértice em outro momento",
                                     indent=False, layout=W.Layout(width="auto"))

        self.previous = self._button("Anterior", self._previous)
        self.following = self._button("Próximo", self._following)
        self.pending = self._button("Próxima tarefa pendente", self._next_pending)
        self.previous_vertex = self._button("Vértice anterior", self._previous_vertex)
        self.following_vertex = self._button("Vértice seguinte", self._following_vertex)
        self.pending_vertex = self._button("Próximo vértice pendente", self._next_vertex_pending)
        self.defer = self._button("Adiar tarefa", self._defer)
        self.restore = self._button("Restaurar enquadramento", self._restore)
        self.focus = self._button("Enquadrar vértice", self._focus)
        self.toggle = self._button("Ocultar sobreposições", self._toggle_overlays)
        self.photo_origin = self._button("Foto de origem", self._show_photo_origin)
        self.individual = self._button("Ortoimagem do candidato", self._show_individual)
        self.use_candidate = self._button("Usar candidato compatível", self._use_candidate)
        self.clear = self._button("Limpar edição", self._clear)
        self.save_vertex = self._button("Salvar vértice", self._save_vertex, style="primary")
        self.save = self._button("Salvar alterações", self._save_staged)
        self.bulk = self._button("Confirmar contorno e avançar", self._bulk, style="success")
        self.bulk.tooltip = "Confirma as propostas principais exibidas e as alternativas escolhidas explicitamente."
        self.unavailable = self._button("Feição não identificável", self._unidentifiable)
        self.close = self._button("Fechar sessão", self._close)

        self.navigation = self._row()
        self.views = self._row()
        self.layer_row = self._row(self.toggle, *self.layers.values())
        self.vertices_row = self._row()
        self.alternative_row = self._row(self.candidate, self.use_candidate, self.individual)
        self.actions = self._row()
        self.panel = W.VBox([
            self.phase, self.header, self.totals, self.progress, self.navigation, self.alerts, self.views,
            self.tool_hint, self.layer_row, self.canvas, self.legend, self.photo_hint, self.feedback, self.vertices_row,
            self.vertex_info, self.alternative_row, self.candidate_info, self.actions,
            self._row(self.author, self.prior_seen), self.notes, self._row(self.reason, self.unavailable), self.detail,
            self.status_table,
        ])
        self.inventory_update = self._button("Atualizar inventário gravado", self._inventory_update, style="info")
        self.inventory_text = W.HTML()
        self.inventory = W.VBox([self.inventory_update, self.inventory_text])

        for widget, callback in (
            (self.phase, self._phase_changed), (self.filter, self._filter_changed), (self.config, self._configuration_changed),
            (self.building, self._building_changed), (self.control_case, self._control_changed), (self.photo, self._photo_changed),
            (self.product, self._product_changed), (self.vertex, self._vertex_changed), (self.candidate, self._candidate_changed),
            (self.tool, self._tool_changed), (self.reason, self._reason_changed), (self.detail, self._reason_changed),
        ):
            widget.observe(callback, names="value")
        for checkbox in self.layers.values():
            checkbox.observe(self._layer_changed, names="value")
        self.click_id = self.canvas.mpl_connect("button_press_event", self._click)
        self.key_id = self.canvas.mpl_connect("key_press_event", self._sync_navigation)
        self._open_case()
        self._show_inventory()

    @property
    def assisted(self):
        return self.session.phase == "assisted"

    def _message(self, text="", *, error=False):
        self.feedback.value = f'<div role="{"alert" if error else "status"}">{escape(text)}</div>' if text else ""

    def _filtered(self):
        session = self.session
        if not self.assisted:
            return session.keys()
        mode = self.filter.value
        result = []
        for task in session.inputs.tasks.values():
            left = len(session.remaining(task.key))
            if (mode == "all" or mode == "pending" and left or mode == "issues" and (task.issues or task.limitation)
                    or mode == "partial" and 0 < left < len(task.vertices) or mode == "done" and not left):
                result.append(task.key)
        return tuple(result)

    def _phase_changed(self, change):
        if not self.updating:
            self.session.select_first(change["new"])
            self.notes.value = self.default_notes
            self._open_case()

    def _filter_changed(self, change):
        if self.updating:
            return
        keys = self._filtered()
        if keys and self.session.key not in keys:
            self._go(keys[0])
        else:
            self._selectors()
            self._refresh()

    def _configuration_changed(self, change):
        if not self.updating:
            keys = [key for key in self._filtered() if key[0] == change["new"]]
            if keys:
                current_building = self.session.task.key[1]
                self._go(next((key for key in keys if key[1] == current_building), keys[0]))

    def _building_changed(self, change):
        if not self.updating and change["new"]:
            self._go((self.config.value, change["new"]))

    def _control_changed(self, change):
        if not self.updating and change["new"]:
            self._go(change["new"])

    def _selectors(self):
        already_updating = self.updating
        self.updating = True
        state = self.session
        keys = self._filtered()
        if self.assisted:
            experiment, building = state.task.key
            self.config.options = tuple(dict.fromkeys(k[0] for k in keys))
            self.config.value = experiment if experiment in self.config.options else None
            self.building.options = tuple(k[1] for k in keys if k[0] == self.config.value)
            self.building.value = building if building in self.building.options else None
            selectors = (self.filter, self.config, self.building)
        else:
            self.control_case.options = [(" · ".join(key), key) for key in keys]
            self.control_case.value = state.key
            selectors = (self.control_case,)
        self.navigation.children = (*selectors, self.previous, self.following, self.pending, self.defer, self.close)
        self.updating = already_updating

    def _go(self, key):
        self.session.select(self.session.phase, key)
        self._open_case()

    def _previous(self, button):
        keys = self._filtered()
        if self.session.key in keys and (index := keys.index(self.session.key)) > 0:
            self._go(keys[index - 1])

    def _following(self, button):
        keys = self._filtered()
        if self.session.key in keys and (index := keys.index(self.session.key)) < len(keys) - 1:
            self._go(keys[index + 1])

    def _next_pending(self, button):
        if self._filtered() and self.session.next_pending(self._filtered()):
            self._open_case()
        else:
            self._message("A seleção da fila está sem outra tarefa pendente.")

    def _previous_vertex(self, button):
        index = self.session.vertices.index(self.session.vertex_id)
        if index:
            self.vertex.value = self.session.vertices[index - 1]

    def _following_vertex(self, button):
        index = self.session.vertices.index(self.session.vertex_id)
        if index + 1 < len(self.session.vertices):
            self.vertex.value = self.session.vertices[index + 1]

    def _next_vertex_pending(self, button):
        vertices = self.session.vertices
        index = vertices.index(self.session.vertex_id)
        pending = self.session.remaining(self.session.key)
        next_vertex = next((v for v in vertices[index+1:] + vertices[:index] if v in pending), None)
        if next_vertex:
            self.vertex.value = next_vertex
        else:
            self._message("A tarefa está sem outro vértice pendente.")

    def _collect_observations(self):
        items = self.session.inputs.observations(self.session.task.key)
        observations = {}
        for row in items:
            if self.assisted or row["vertex_id"] == self.session.vertex_id:
                observations.setdefault(row["image"], []).append(row)
        return observations

    def _original_available(self, photo, vertex):
        return any(row["vertex_id"] == vertex for row in self.photo_rows.get(photo, []))

    def _best_photo(self, vertex=None):
        images = self.session.task.images
        return max(self.photo_rows, key=lambda image: (
            self._original_available(image, vertex), len(self.photo_rows[image]), image in images, image,
        ), default=None)

    def _candidate_record(self):
        return self.session.inputs.candidates.get(self.candidate.value) if self.assisted else None

    def _proposed_record(self, vertex):
        state = self.session
        if not self.assisted or not state.eligible((*state.task.key, vertex)) or not self.exposure_ok:
            return None
        return state.inputs.proposals[(*state.task.key, vertex)]

    def _set_candidates(self):
        proposal = self._proposed_record(self.session.vertex_id)
        options = [("Escolha para inspecionar", None)]
        if proposal:
            for cid in proposal["candidate_ids"]:
                candidate = self.session.inputs.candidates[cid]
                state = "compatível" if candidate["compatible"] else "incompatível"
                options.append((f'{candidate["image"]} · raiz {candidate["root_index"]} · {state}', cid))
        self.candidate.options = options
        self.candidate.value = None

    def _open_case(self):
        self.updating = True
        self.exposure_ok = True
        state = self.session
        assisted = self.assisted
        self.phase.value = state.phase
        self._selectors()
        self.vertex.options = [(v, v) for v in state.vertices]
        self.vertex.value = state.vertex_id
        self.reason.value = ""
        self.detail.value = ""
        self.prior_seen.value = bool(state.records.get(state.vertex, {}).get("prior_exposure_declared"))
        self.photo_rows = self._collect_observations()
        self.photo.options = tuple(sorted(self.photo_rows))
        self.photo.value = self._best_photo()
        self.photo.disabled = not bool(self.photo_rows)
        products = [("Mosaico final", "mosaic")]
        if assisted:
            products.extend((("Proveniência", "source"), ("MDT", "mdt")))
            products.extend((f"Ortoimagem {image}", image) for image in state.task.images)
        self.product.options = products
        self.product.value = "mosaic"
        self._set_candidates()
        self.tool.value = "select" if assisted else "measure"
        self.views.children = (self.photo, self.product, self.tool, self.restore, self.focus) + (
            (self.photo_origin,) if assisted else ()
        )
        self.vertices_row.children = (self.vertex, self.previous_vertex, self.following_vertex, self.pending_vertex) if assisted else ()
        self.actions.children = (self.save_vertex, self.clear, self.save, self.bulk) if assisted else (self.save_vertex, self.clear)
        self.alternative_row.layout.display = "" if assisted else "none"
        self.layer_row.layout.display = "" if assisted else "none"
        self.prior_seen.layout.display = "none" if assisted else ""
        self.candidate_info.value = ""
        self._message()
        self.updating = False
        self._apply_tool()
        self._draw_photo()
        self._draw_product(preserve=False)
        self._expose_if_visible()
        self._update_overlays()
        self._refresh()

    def _expose_if_visible(self):
        if (self.assisted and self.overlays and not self.read_only and self.extent is not None
                and (self.layers["principal"].value or self.layers["alternative"].value
                     or self.layers["incompatible"].value or len(self.candidate.options) > 1)):
            try:
                self.session.note_exposure(self.author.value)
            except _ERRORS as error:
                self.exposure_ok = False
                self.updating = True
                self._set_candidates()
                self.updating = False
                self._message(f"Exposição da amostra por registrar. {error}", error=True)

    def _draw_photo(self):
        axis = self.photo_axis
        axis.clear()
        self.photo_selection_artists = []
        self.photo_extent = None
        photo = self.photo.value
        self.photo_hint.value = ""
        if photo is None:
            axis.set_axis_off()
            axis.text(.5, .5, "Sem observação original confirmada disponível", ha="center", va="center",
                      transform=axis.transAxes)
            return
        try:
            rows = self.photo_rows[photo]
            path = jpeg_path(photo, self.session.inputs.paths.raw)
            x = np.array([row["col_obs"] for row in rows])
            y = np.array([row["row_obs"] for row in rows])
            if not self.assisted:
                image, extent = _photo_crop(path, float(x[0]), float(y[0]))
            else:
                margin = 76
                rectangle = (max(0, int(x.min())-margin), max(0, int(y.min())-margin),
                             int(np.ceil(x.max()))+margin, int(np.ceil(y.max()))+margin)
                image, extent = _building_photo(path, rectangle)
            self.photo_extent = extent
            axis.imshow(image, extent=extent, origin="upper", interpolation="nearest")
            axis.set(title=f"Referência original · {photo}", xlim=extent[:2], ylim=extent[2:])
            axis.set_axis_off()
            if self.assisted and self.layers["edges"].value and self.overlays:
                positions = {row["vertex_id"]: (row["col_obs"], row["row_obs"]) for row in rows}
                self._edges(axis, positions, self.session.task.vertices, "#83c6ff")
            for row in rows:
                if self.overlays or not self.assisted:
                    axis.plot(row["col_obs"], row["row_obs"], "o", color="#61acff", markersize=4)
                    if not self.assisted or self.layers["ids"].value:
                        self._label(axis, row["vertex_id"], (row["col_obs"], row["row_obs"]))
            self._highlight_photo()
            if photo not in self.session.task.images:
                self.photo_hint.value = "Fotografia de referência visual de fora da configuração."
        except _ERRORS as error:
            axis.set_axis_off()
            axis.text(.5, .5, "Recorte da fotografia indisponível", ha="center", va="center", transform=axis.transAxes)
            self.photo_hint.value = escape(str(error))

    def _highlight_photo(self):
        for artist in self.photo_selection_artists:
            artist.remove()
        self.photo_selection_artists.clear()
        if self.photo_extent is None or not self.photo.value or not self.overlays:
            return
        row = next((r for r in self.photo_rows[self.photo.value] if r["vertex_id"] == self.session.vertex_id), None)
        if row:
            marker, = self.photo_axis.plot(row["col_obs"], row["row_obs"], marker="o", linestyle="none",
                                          markerfacecolor="none", markeredgecolor="#fff4ae", markeredgewidth=1.7,
                                          markersize=12, zorder=5)
            self.photo_selection_artists.append(marker)

    def _draw_product(self, *, preserve):
        state = self.session
        axis = self.ortho_axis
        previous = (axis.get_xlim(), axis.get_ylim()) if self.extent and preserve else None
        axis.clear()
        self.overlay_artists.clear()
        self.extent = None
        self.source_pixels, self.source_extent = None, None
        key = self.product.value
        experiment, building = state.task.key
        run = state.inputs.plan.runs[experiment]
        region = state.task.bounds if self.assisted else state.task.control_bounds
        origin = state.inputs.plan.ortho.settings.origin
        try:
            if key == "mdt":
                terrain = state.inputs.paths.path(state.inputs.plan.ortho.sources[experiment]["mdt"]["path"])
                array, extent = _crop(terrain, region, origin)
                axis.imshow(array, extent=extent, origin="upper", cmap="terrain", interpolation="nearest")
                title = f"MDT auxiliar · {experiment}"
            elif key == "source":
                array, extent = _crop(run.directory / PRODUCTS["orthophoto_source"], region, origin)
                axis.imshow(array, extent=extent, origin="upper", cmap=_SOURCE_MAP, norm=_SOURCE_NORM, interpolation="nearest")
                self.source_pixels, self.source_extent = array, extent
                title = f"Origem radiométrica · {experiment}"
            else:
                path = run.directory / PRODUCTS["orthophoto"] if key == "mosaic" else run.directory / key / "ortoimagem.tif"
                array, extent = _crop(path, region, origin, rgb=True)
                axis.imshow(array, extent=extent, origin="upper", interpolation="nearest")
                title = f"Mosaico · {experiment} / {building}" if key == "mosaic" else f"Ortoimagem individual · {key}"
            self.extent = extent
            limits = previous or (extent[:2], extent[2:])
            axis.set(title=title, xlim=limits[0], ylim=limits[1], aspect="equal")
            axis.set_axis_off()
        except _ERRORS as error:
            axis.set_axis_off()
            axis.text(.5, .5, "Recorte do produto indisponível", ha="center", va="center", transform=axis.transAxes)
            self._message(str(error), error=True)

    @staticmethod
    def _label(axis, label, xy, *, selected=False):
        return axis.annotate(label, xy, textcoords="offset points", xytext=(5, 4) if selected else (4, 3),
                             fontsize=8 if selected else 7, color="white", path_effects=_HIGHLIGHT,
                             annotation_clip=True, zorder=7)

    @staticmethod
    def _edges(axis, positions, order, color):
        segments = [(positions[a], positions[b]) for a, b in zip(order, order[1:] + order[:1], strict=True)
                    if a in positions and b in positions]
        lines = LineCollection(segments, colors=color, linewidths=1.1, alpha=.85, zorder=3)
        axis.add_collection(lines, autolim=False)
        return lines

    def _source_window(self):
        if self.source_pixels is None:
            task = self.session.task
            plan = self.session.inputs.plan
            path = plan.runs[task.key[0]].directory / PRODUCTS["orthophoto_source"]
            self.source_pixels, self.source_extent = _crop(path, task.bounds, plan.ortho.settings.origin)
        return self.source_pixels, self.source_extent

    def _draw_source_layers(self):
        if not self.assisted or not self.overlays or not (self.layers["seams"].value or self.layers["source"].value):
            return
        pixels, extent = self._source_window()
        axis = self.ortho_axis
        left, right, bottom, top = extent
        plan = self.session.inputs.plan.ortho
        if self.layers["source"].value and self.product.value == "mosaic":
            layer = axis.imshow(pixels, extent=extent, cmap=_SOURCE_MAP, norm=_SOURCE_NORM, interpolation="nearest",
                                alpha=.47, zorder=2)
            self.overlay_artists.append(layer)
        if self.layers["seams"].value:
            grid = LocalGrid((left, bottom, right, top), plan.grid.resolution, plan.grid.origin)
            segments = seam_segments(grid, np.asarray(np.ma.filled(pixels, 0)))
            lines = LineCollection(segments, colors="#ffca42", linewidths=1.0, zorder=4)
            axis.add_collection(lines, autolim=False)
            self.overlay_artists.append(lines)

    def _position(self, vertex, *, visible=False):
        state = self.session
        if vertex in state.current_drafts():
            return state.current_drafts()[vertex]
        alternative = state.current_staged().get(vertex)
        if alternative:
            row = state.inputs.candidates[alternative.candidate_id]
            return row["x_ortho_m"], row["y_ortho_m"]
        record = state.records.get((*state.task.key, vertex))
        if record:
            if record["status"] in MEASURED and (not visible or not self.assisted or self.layers["saved"].value):
                return record["x_m"], record["y_m"]
            return None
        proposal = self._proposed_record(vertex)
        if proposal and proposal["main_candidate_id"] and (not visible or self.layers["principal"].value):
            return proposal["proposed_x_m"], proposal["proposed_y_m"]
        return None

    def _mark(self, vertex, xy, marker, color, *, filled=True, primary=False):
        size = 7.7 if vertex == self.session.vertex_id else 5.8
        artist, = self.ortho_axis.plot(*xy, linestyle="none", marker=marker, markersize=size,
                                      markerfacecolor=color if filled else "none", markeredgecolor=color,
                                      markeredgewidth=1.55, zorder=6)
        self.overlay_artists.append(artist)
        self.targets.setdefault(vertex, []).append(xy)
        if primary and (not self.assisted or self.layers["ids"].value):
            self.overlay_artists.append(self._label(self.ortho_axis, vertex, xy, selected=vertex == self.session.vertex_id))

    def _update_overlays(self):
        axis, state = self.ortho_axis, self.session
        self.targets.clear()
        if self.extent is None:
            return
        limits = axis.get_xlim(), axis.get_ylim()
        for artist in self.overlay_artists:
            artist.remove()
        self.overlay_artists.clear()
        if self.overlays:
            try:
                self._draw_source_layers()
            except _ERRORS as error:
                self._message(f"Não foi possível abrir a proveniência. {error}", error=True)
            current_drafts, current_staged = state.current_drafts(), state.current_staged()
            positions = {}
            for v in state.vertices:
                XY = self._position(v, visible=True)
                record = state.records.get((*state.task.key, v), {})
                proposal = self._proposed_record(v)
                if XY is None:
                    if (self.assisted and record.get("status") == "not_identifiable" and proposal
                            and proposal["main_candidate_id"] and self.layers["saved"].value):
                        self._mark(v, (proposal["proposed_x_m"], proposal["proposed_y_m"]), "s", "#a6adb2",
                                   filled=False, primary=True)
                    continue
                positions[v] = XY
                if v in current_drafts or v in current_staged:
                    self._mark(v, XY, "+", "#ffca42", primary=True)
                elif record.get("status") in MEASURED:
                    self._mark(v, XY, "o", "#5cf19b", primary=True)
                elif proposal and proposal["near_seamline"]:
                    self._mark(v, XY, "D", "#ffca42", filled=False, primary=True)
                else:
                    self._mark(v, XY, "o", "#5cf19b", filled=False, primary=True)

            if self.assisted and self.layers["edges"].value:
                self.overlay_artists.append(self._edges(axis, positions, state.task.vertices, "#f3f8fb"))
            proposal = self._proposed_record(state.vertex_id)
            current = self._candidate_record()
            if proposal:
                for cid in proposal["candidate_ids"]:
                    candidate = state.inputs.candidates[cid]
                    compatible = candidate["compatible"]
                    shown = (
                        (compatible and self.layers["alternative"].value and cid != proposal["main_candidate_id"])
                        or (not compatible and self.layers["incompatible"].value)
                        or (current is not None and cid == current["candidate_id"])
                    )
                    if shown:
                        xy = candidate["x_ortho_m"], candidate["y_ortho_m"]
                        self._mark(state.vertex_id, xy, "D" if compatible else "x",
                                   "#ffca42" if compatible else "#ff716b", filled=False)
            selected = self.targets.get(state.vertex_id, [])
            if selected:
                highlight, = axis.plot(*selected[0], "o", linestyle="none", markerfacecolor="none",
                                      markeredgewidth=1.2, markeredgecolor="white", markersize=13, zorder=6)
                self.overlay_artists.append(highlight)
        axis.set(xlim=limits[0], ylim=limits[1])
        self.canvas.draw_idle()

    def _tool_changed(self, change):
        if not self.updating:
            self._apply_tool()
            self._refresh_buttons()

    def _apply_tool(self):
        toolbar = self.canvas.toolbar
        wanted = self.tool.value if self.tool.value in {"zoom", "pan"} else "none"
        active = toolbar.mode.name.lower()
        if active != wanted:
            if active != "none":
                getattr(toolbar, active)()
            if wanted != "none":
                getattr(toolbar, wanted)()
        self._sync_navigation()

    def _sync_navigation(self, event=None):
        actual = self.canvas.toolbar.mode.name.lower()
        if actual in {"zoom", "pan"} and self.tool.value != actual:
            self.tool.value = actual
        elif actual == "none" and self.tool.value in {"zoom", "pan"}:
            self.tool.value = "select"
        hints = {
            "select": "Selecionar · clique em um marcador ou use o seletor de vértices.",
            "measure": "Medir / corrigir · clique no mosaico para posicionar o vértice selecionado.",
            "zoom": "Zoom ativo · arraste para aproximar e volte a Selecionar ou Medir.",
            "pan": "Movimentação ativa · arraste o recorte e volte a Selecionar ou Medir.",
        }
        hint = hints[self.tool.value]
        if self.product.value != "mosaic" or self._source_overlay_active():
            hint += " Vista auxiliar · captura de posição suspensa."
        self.tool_hint.value = escape(hint)

    def _restore(self, button=None):
        self.tool.value = "select" if self.assisted else "measure"
        self._apply_tool()
        for axis, extent in ((self.photo_axis, self.photo_extent), (self.ortho_axis, self.extent)):
            if extent:
                axis.set(xlim=extent[:2], ylim=extent[2:])
        self.canvas.toolbar.update()
        self.canvas.draw_idle()

    def _focus(self, button):
        xy = self._position(self.session.vertex_id)
        candidate = self._candidate_record()
        if xy is None and candidate is not None:
            xy = candidate["x_ortho_m"], candidate["y_ortho_m"]
        if xy is None or self.extent is None:
            self._message("Selecione um candidato, um clique ou uma posição salva para enquadrar.")
            return
        x, y = xy
        half = 4.0
        left, right, bottom, top = self.extent
        if not (left <= x <= right and bottom <= y <= top):
            self._message("O candidato está além do recorte de reconhecimento.")
            return
        self.ortho_axis.set(xlim=(max(left, x-half), min(right, x+half)), ylim=(max(bottom, y-half), min(top, y+half)))
        self.canvas.draw_idle()

    def _source_overlay_active(self):
        return self.assisted and self.overlays and self.layers["source"].value

    def _mosaic_active(self):
        return self.extent is not None and self.product.value == "mosaic" and not self._source_overlay_active()

    def _mosaic_image(self, xy):
        if xy is None:
            return None
        experiment = self.session.task.key[0]
        run = self.session.inputs.plan.runs[experiment]
        with rasterio.open(run.directory / PRODUCTS["orthophoto_source"]) as source:
            row, col = source.index(*xy)
            if 0 <= row < source.height and 0 <= col < source.width:
                code = int(source.read(1, window=Window(col, row, 1, 1))[0, 0])
                return next((name for name, photo in run.manifest["request"]["photographs"].items()
                             if photo["code"] == code), None)
        return None

    def _set_photo_origin(self):
        state = self.session
        vertex = state.vertex_id
        record = state.records.get(state.vertex, {})
        proposal = self._proposed_record(vertex) or {}
        candidate = self._candidate_record() or {}
        wanted = candidate.get("mosaic_image") or record.get("image") or proposal.get("proposed_image")
        if state.current_drafts().get(vertex) is not None:
            wanted = self._mosaic_image(state.current_drafts()[vertex])
        if wanted and self._original_available(wanted, vertex):
            self.photo.value = wanted
        else:
            self.photo.value = self._best_photo(vertex)
            if wanted:
                fallback = self.photo.value or "indisponível"
                self.photo_hint.value = escape(f"{wanted} sem observação confirmada de {vertex}. Referência visual {fallback}.")

    def _show_photo_origin(self, button):
        try:
            self._set_photo_origin()
        except _ERRORS as error:
            self._message(str(error), error=True)

    def _photo_changed(self, change):
        if not self.updating:
            self._draw_photo()
            self.canvas.draw_idle()

    def _product_changed(self, change):
        if not self.updating:
            self._draw_product(preserve=True)
            self._sync_navigation()
            self._update_overlays()
            self._refresh()

    def _show_individual(self, button):
        candidate = self._candidate_record()
        if candidate:
            self.product.value = candidate["image"]

    def _vertex_changed(self, change):
        if not self.updating and change["new"]:
            self.session.select_vertex(change["new"])
            self.updating = True
            self.reason.value = ""
            self.detail.value = ""
            self._set_candidates()
            self.updating = False
            if self.assisted:
                self._show_photo_origin(None)
            self._highlight_photo()
            self._update_overlays()
            self._refresh()

    def _candidate_changed(self, change):
        if not self.updating:
            if change["new"] and not self.overlays:
                self._toggle_overlays(None)
            self._expose_if_visible()
            self._update_overlays()
            self._refresh()

    def _repaint_photo_layers(self):
        extent = self.photo_extent
        limits = self.photo_axis.get_xlim(), self.photo_axis.get_ylim()
        self._draw_photo()
        if extent and self.photo_extent:
            self.photo_axis.set(xlim=limits[0], ylim=limits[1])

    def _layer_changed(self, change):
        if not self.updating:
            self._repaint_photo_layers()
            self._expose_if_visible()
            self._sync_navigation()
            self._update_overlays()
            self._refresh()

    def _toggle_overlays(self, button):
        self.overlays = not self.overlays
        self.toggle.description = "Ocultar sobreposições" if self.overlays else "Mostrar sobreposições"
        if self.overlays:
            self._expose_if_visible()
        self._repaint_photo_layers()
        self._sync_navigation()
        self._update_overlays()
        self._refresh()

    def _click(self, event):
        if self.closed or not _valid_click(event, self.ortho_axis):
            return
        if self.tool.value == "select":
            if self.targets:
                x, y = event.x, event.y
                nearest = min((np.linalg.norm(self.ortho_axis.transData.transform(xy) - [x, y]), vertex)
                              for vertex, positions in self.targets.items() for xy in positions)
                if nearest[0] <= 11:
                    self.vertex.value = nearest[1]
            return
        if not self._can_measure():
            return
        left, right, bottom, top = self.extent
        if not (left <= event.xdata < right and bottom < event.ydata <= top):
            self._message("Clique dentro do recorte da ortofoto.", error=True)
            return
        try:
            self.session.capture((event.xdata, event.ydata))
            if not self.overlays:
                self._toggle_overlays(None)
        except _ERRORS as error:
            self._message(str(error), error=True)
            return
        self._message(f"{self.session.vertex_id} · clique capturado. Use Salvar vértice para confirmar.")
        self._update_overlays()
        self._refresh()

    def _can_measure(self):
        return bool(not self.read_only and not self.closed and self._mosaic_active() and self.tool.value == "measure"
                    and not self.canvas.toolbar.mode and self.session.eligible(self.session.vertex))

    def _can_bulk(self):
        return bool(self.assisted and not self.read_only and self.exposure_ok and self._mosaic_active()
                    and self.overlays and self.layers["principal"].value
                    and (self.session.principal_choices(self.notes.value) or self.session.current_staged()))

    def _reason_changed(self, change):
        if not self.updating:
            self._refresh_buttons()

    def _refresh_buttons(self):
        state = self.session
        candidates = self._candidate_record()
        key = state.phase, state.vertex
        draft, staged = key in state.drafts, key in state.staged
        keys = self._filtered()
        current = keys.index(state.key) if state.key in keys else None
        self.previous.disabled = current is None or current == 0
        self.following.disabled = current is None or current == len(keys) - 1
        self.pending.disabled = not any(k != state.key and state.remaining(k) for k in keys)
        self.defer.disabled = self.read_only or not state.remaining(state.key)
        self.previous_vertex.disabled = state.vertices[0] == state.vertex_id
        self.following_vertex.disabled = state.vertices[-1] == state.vertex_id
        self.pending_vertex.disabled = not any(v != state.vertex_id for v in state.remaining(state.key))
        self.clear.disabled = not (draft or staged)
        self.save_vertex.disabled = self.read_only or not (draft or staged) or not self._mosaic_active()
        self.save.disabled = self.read_only or not state.current_staged() or not self._mosaic_active()
        self.bulk.disabled = not self._can_bulk()
        self.unavailable.disabled = (self.read_only or not state.eligible(state.vertex) or draft or staged or not self.reason.value
                                     or (self.reason.value == "Outro motivo" and not self.detail.value.strip()))
        self.individual.disabled = not candidates
        self.use_candidate.disabled = bool(self.read_only or not candidates or not candidates["compatible"]
                                           or not self._mosaic_active() or draft)
        self.focus.disabled = self.extent is None

    def _show_table(self):
        rows = []
        state = self.session
        for vertex in state.vertices:
            key = (*state.task.key, vertex)
            saved = state.records.get(key, {})
            proposal = self._proposed_record(vertex) or {}
            reviewed = REVIEW_STATES[saved.get("status", "pending")]
            if (state.phase, key) in state.drafts:
                reviewed += " · clique em espera"
            elif (state.phase, key) in state.staged:
                reviewed += " · alternativa em espera"
            if self.assisted:
                geom = GEOMETRIC_STATES.get(proposal.get("geometric_state"), "Controle pendente")
                image = saved.get("image") or proposal.get("proposed_image") or "—"
                attention = []
                if proposal.get("ambiguous"):
                    attention.append("Ambiguidade")
                if proposal.get("near_seamline"):
                    attention.append("Costura")
                if proposal.get("manual_required"):
                    attention.append("Clique manual")
                cells = (vertex, geom, reviewed, image, " · ".join(attention) or "—")
            else:
                cells = (vertex, reviewed, saved.get("image") or "—")
            color = "background:rgba(76,161,231,.16)" if vertex == state.vertex_id else ""
            rows.append(f'<tr style="{color}">' + "".join(
                f'<td style="padding:2px 8px">{escape(str(value))}</td>' for value in cells
            ) + "</tr>")
        headers = ("Vértice", "Proposta", "Revisão", "Fonte", "Atenção") if self.assisted else ("Vértice", "Revisão", "Fonte")
        table = "<tr>" + "".join(f"<th>{header}</th>" for header in headers) + "</tr>"
        self.status_table.value = (
            '<div style="max-height:220px;overflow:auto"><table style="width:100%;text-align:left">'
            f"{table}{''.join(rows)}</table></div>"
        )

    def _show_legend(self):
        marks = [("●", "#61acff", "Original"), ("●", "#159350", "Salvo"), ("+", "#ba8000", "Edição em espera")]
        if self.assisted:
            marks.extend([("○", "#159350", "Proposta"), ("◇", "#ba8000", "Rever"),
                          ("×", "#d94c49", "Incompatível"), ("□", "#7c8185", "Não identificável")])
        if self.assisted and self.source_pixels is not None and (self.product.value == "source" or self._source_overlay_active()):
            sources = self.session.inputs.plan.runs[self.session.task.key[0]].manifest["request"]["photographs"]
            codes = set(np.unique(np.ma.filled(self.source_pixels, 0)))
            marks.extend(("■", to_hex(_SOURCE_MAP(_SOURCE_NORM(photo["code"]))), image)
                         for image, photo in sources.items() if photo["code"] in codes)
        self.legend.value = " &emsp; ".join(f'<b style="color:{color}">{symbol}</b> {label}' for symbol, color, label in marks)

    def _refresh(self):
        state = self.session
        s = review_status(state.inputs, state.snapshot)
        phase_keys = state.keys()
        experiment, building = state.task.key
        case = f"{experiment} · {building}" if self.assisted else f"{experiment} · {building} · {state.vertex_id}"
        header = f'{case} · {len(state.task.images)} fotos · {phase_keys.index(state.key) + 1} de {len(phase_keys)}'
        self.header.value = f'<h3 style="margin:3px 0">{header}</h3>'
        edits = len(state.drafts) + len(state.staged)
        if self.assisted:
            confirmed = sum(s[k] for k in ("confirmed_proposals", "confirmed_alternatives", "manually_corrected", "manually_digitized"))
            self.totals.value = (f'Tarefas concluídas {s["completed_tasks"]}/{s["expected_tasks"]} · Parciais '
                                 f'{s["partially_reviewed_tasks"]} · Vértices salvos {confirmed} · '
                                 f'Não identificáveis {s["not_identifiable"]} · Pendentes {s["pending"]} · '
                                 f'Edições em espera {edits}')
            total, done = s["expected_tasks"], s["completed_tasks"]
            contour = [self._position(vertex) for vertex in state.task.vertices]
            complete, valid, issue = _outline(contour)
            notes = [*state.task.issues, state.task.limitation]
            if complete and not valid:
                notes.append(f"Contorno com inconsistência geométrica. {issue}")
            notes.append("Contorno com posições para todos os vértices." if complete else "Contorno incompleto.")
            if not self._filtered():
                notes.append("O filtro atual está sem tarefas.")
            self.alerts.value = '<div role="status">' + " · ".join(escape(note) for note in notes if note) + "</div>"
        else:
            total, done = s["control_expected"], s["control_measured"] + s["control_not_identifiable"]
            self.totals.value = (f'Controle · Medidos {s["control_measured"]} · '
                                 f'Não identificáveis {s["control_not_identifiable"]} · Pendentes {s["control_pending"]} · '
                                 f'Edições em espera {edits}')
            exposed = state.snapshot.exposures.get(state.vertex)
            self.alerts.value = (
                "Digitalize a feição a partir da fotografia original. "
                + (f"Propostas desta tarefa já estiveram disponíveis na fase assistida ({exposed})." if exposed else "")
            )
        self.progress.max = total
        self.progress.value = done
        self.progress.bar_style = "success" if done == total else "info"
        pending = REVIEW_STATES[state.records.get(state.vertex, {}).get("status", "pending")]
        extra = " · Termine primeiro a amostra de controle deste vértice." if not state.eligible(state.vertex) else ""
        self.vertex_info.value = f"<b>{state.vertex_id}</b> · {pending}{extra}"
        candidate = self._candidate_record()
        if candidate:
            source = candidate.get("mosaic_image") or "—"
            self.candidate_info.value = escape(
                f'{candidate["image"]} · raiz {candidate["root_index"]} de {candidate["roots_on_ray"]}'
                f' · X {candidate["x_ortho_m"]:.3f} m · Y {candidate["y_ortho_m"]:.3f} m'
                f' · cota do MDT {candidate["terrain_z_m"]:.3f} m · fonte do mosaico {source}'
            )
        else:
            self.candidate_info.value = ""
        self._show_table()
        self._show_legend()
        self._refresh_buttons()

    def _use_candidate(self, button):
        if self.use_candidate.disabled:
            return
        try:
            self.session.choose(self.candidate.value, notes=self.notes.value, reason=self.detail.value)
        except _ERRORS as error:
            self._message(str(error), error=True)
            return
        self._message("Alternativa escolhida. Use Salvar alterações ou confirme o contorno.")
        self._update_overlays()
        self._refresh()

    def _clear(self, button):
        self.session.clear()
        self._message("Edição em espera limpa.")
        self._update_overlays()
        self._refresh()

    def _saved(self, message):
        self._message(message)
        self._update_overlays()
        self._selectors()
        self._refresh()
        self._show_inventory()

    def _save_vertex(self, button):
        if self.save_vertex.disabled:
            return
        vertex = self.session.vertex_id
        try:
            self.session.save_vertex(self.author.value, notes=self.notes.value, reason=self.detail.value,
                                     prior_exposure=self.prior_seen.value)
        except _ERRORS as error:
            self._message(f"Gravação por confirmar em {vertex}. {error}", error=True)
            return
        if not self.assisted and self.session.next_pending():
            self._open_case()
        self._saved(f"{vertex} salvo e conferido no disco.")

    def _save_staged(self, button):
        if self.save.disabled:
            return
        try:
            self.session.save_staged(self.author.value)
        except _ERRORS as error:
            self._message(f"Gravação por confirmar. {error}", error=True)
            return
        self._saved("Alterações salvas e conferidas no disco.")

    def _bulk(self, button):
        if not self._can_bulk():
            return
        try:
            count, remaining, advanced = self.session.confirm_contour(
                self.author.value, notes=self.notes.value, keys=self._filtered(),
            )
        except _ERRORS as error:
            self._message(f"Gravação por confirmar. {error}", error=True)
            return
        if advanced:
            self._open_case()
        feedback = f"{count} vértice(s) salvo(s) e conferido(s)."
        if remaining:
            feedback += " Pendentes nesta tarefa · " + ", ".join(remaining) + "."
        elif advanced:
            feedback += " Próxima tarefa pendente aberta."
        self._saved(feedback)

    def _unidentifiable(self, button):
        if self.unavailable.disabled:
            return
        vertex = self.session.vertex_id
        try:
            self.session.mark_unidentifiable(self.author.value, notes=self.notes.value, reason=self.reason.value,
                                             detail=self.detail.value, prior_exposure=self.prior_seen.value)
        except _ERRORS as error:
            self._message(f"Gravação por confirmar em {vertex}. {error}", error=True)
            return
        if not self.assisted and self.session.next_pending():
            self._open_case()
        self._saved(f"{vertex} registrado como feição não identificável.")

    def _defer(self, button):
        if self.defer.disabled:
            return
        try:
            advanced = self.session.defer(self.author.value, keys=self._filtered())
        except _ERRORS as error:
            self._message(f"Não foi possível adiar a tarefa. {error}", error=True)
            return
        if advanced:
            self._open_case()
        self._saved("Tarefa adiada. Edições em espera são mantidas na sessão.")

    def _show_inventory(self):
        s = review_status(self.session.inputs, self.session.snapshot)
        public = dict(
            Versão=s["proposal_run_id"], Tarefas=f'{s["completed_tasks"]}/{s["expected_tasks"]}',
            **{"Contornos completos": s["complete_contours"], "Propostas confirmadas": s["confirmed_proposals"],
               "Alternativas confirmadas": s["confirmed_alternatives"], "Corrigidos com clique": s["manually_corrected"],
               "Medidos com clique": s["manually_digitized"], "Não identificáveis": s["not_identifiable"],
               "Pendentes": s["pending"], "Controle medido": s["control_measured"],
               "Controle não identificável": s["control_not_identifiable"], "Controle pendente": s["control_pending"],
               "Prontidão para 11C": s["inputs_ready_for_11c"]},
        )
        items = "".join(f"<tr><th style='text-align:left;padding-right:12px'>{key}</th><td>{escape(str(value))}</td></tr>"
                        for key, value in public.items())
        path = self.session.store.manifest_path
        label = f"<code>{escape(str(path))}</code>" if self.session.snapshot.manifest else "Aguardando a primeira gravação."
        other = self.session.store.other_versions()
        if other:
            label += "<br>Há históricos separados de outras versões da 11A."
        self.inventory_text.value = f"<table>{items}</table>{label}"

    def _inventory_update(self, button):
        try:
            self.session.refresh()
        except _ERRORS as error:
            self.inventory_text.value = f'<div role="alert">{escape(str(error))}</div>'
            return
        self._show_inventory()
        if not self.closed:
            self._selectors()
            self._update_overlays()
            self._refresh()

    def _close(self, button):
        state = self.session
        if state.drafts or state.staged:
            edits = sorted({" · ".join(key) for _, key in (*state.drafts, *state.staged)})
            self._message("Salve ou limpe as edições em espera antes de fechar. " + "; ".join(edits), error=True)
            return
        self.closed = True
        self.canvas.mpl_disconnect(self.click_id)
        self.canvas.mpl_disconnect(self.key_id)
        self.canvas.close()
        plt.close(self.figure)
        self.panel.children = (W.HTML("Sessão encerrada. Execute o notebook para retomar os registros gravados."),)
        self._show_inventory()


def show_digitization_review(session, *, reviewer=DEFAULT_REVIEWER, default_notes=DEFAULT_NOTES):
    view = DigitizationWidget(session, reviewer=reviewer, default_notes=default_notes)
    display(view.panel)
    return view
