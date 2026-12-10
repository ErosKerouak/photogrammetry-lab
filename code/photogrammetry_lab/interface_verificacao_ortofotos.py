"""Notebook controls for the sequential inspection of approved orthophotos."""

from functools import lru_cache
from html import escape

from IPython.display import HTML, Image, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import rasterio
from rasterio.windows import bounds

from .medicao_pontos import jpeg_path, load_observations
from .notebook_display import _original_link, make_image_preview
from .ortorretificacao import PRODUCTS
from .preparacao_imagens import _open_image
from .selecao_edificacoes import _valid_click
from .verificacao_ortofotos import DEFAULT_NOTES, STATES, approximate_window, check_point_progress

_ERRORS = (OSError, ValueError, KeyError, RuntimeError)
_TOOLS = (("Medir", "none"), ("Zoom", "zoom"), ("Mover", "pan"))
_COLORS = {"pending": "#b76c00", "measured": "#008459", "not_identifiable": "#586579"}


@lru_cache(maxsize=16)
def _photo_crop(path, col, row, radius=125):
    with _open_image(path) as original:
        left, top = max(int(col) - radius, 0), max(int(row) - radius, 0)
        right, bottom = min(int(col) + radius + 1, original.width), min(int(row) + radius + 1, original.height)
        crop = np.asarray(original.crop((left, top, right, bottom)).convert("RGB"))
    return crop, (left - .5, right - .5, bottom - .5, top - .5)


def _confirmed_photos(plan, point_ids):
    path = plan.paths.processed / "02_orientacao_exterior" / "medidas_pontos_verificacao.csv"
    observations = load_observations(path)
    photos = {point_id: {} for point_id in point_ids}
    for obs in observations.itertuples(index=False):
        if obs.point_id in photos:
            try:
                path = jpeg_path(obs.image, plan.paths.raw)
            except FileNotFoundError:
                continue
            photos[obs.point_id][obs.image] = (path, obs.col_obs, obs.row_obs)
    return photos


class CheckPointWidget:
    def __init__(self, session, *, reviewer, default_notes=DEFAULT_NOTES):
        self.session = session
        self.default_notes = default_notes
        self.photos = _confirmed_photos(session.plan, {item["point_id"] for item in session.queue})
        self.fields = {}
        self.closed = False
        self.rendering = True
        self.extent = None

        with plt.ioff():
            self.figure, (self.photo_axis, self.ortho_axis) = plt.subplots(
                1, 2, figsize=(10, 4.9), layout="constrained",
            )
        self.canvas = self.figure.canvas
        if not isinstance(self.canvas, widgets.Widget):
            plt.close(self.figure)
            raise RuntimeError("Ative %matplotlib widget com ipympl antes de abrir a sessão.")
        self.canvas.toolbar_visible = False
        self.canvas.header_visible = False
        self.canvas.footer_visible = False

        self.current_label, self.totals, self.queue_label = (widgets.HTML() for _ in range(3))
        self.progress = widgets.IntProgress(max=len(session.queue), layout=widgets.Layout(width="100%"))
        self.configuration = widgets.Dropdown(
            description="Configuração", options=[(f'{row["experiment"]} · P{row["point_id"]}', index)
                                                for index, row in enumerate(session.queue)],
        )
        self.photo = widgets.Dropdown(description="Foto original")
        self.tool = widgets.ToggleButtons(options=_TOOLS, value="none")
        self.tool_label = widgets.HTML()
        self.position_label, self.feedback = widgets.HTML(), widgets.HTML()
        entry_layout = widgets.Layout(width="100%")
        entry_style = {"description_width": "initial"}
        self.author = widgets.Text(value=reviewer, description="Revisor", style=entry_style, layout=entry_layout)
        self.notes = widgets.Text(description="Observações", style=entry_style, layout=entry_layout)
        self.reason = widgets.Text(description="Justificativa", placeholder="Descreva o motivo da não identificação",
                                   style=entry_style, layout=entry_layout)

        self.back = self._button("Anterior", lambda _: self._go(self.session.index - 1))
        self.forward = self._button("Próximo", lambda _: self._go(self.session.index + 1))
        self.clear = self._button("Limpar clique", self._clear)
        self.save = self._button("Salvar e avançar", lambda _: self._save("measured"), style="success")
        self.correct = self._button("Corrigir medição anterior", self._correct)
        self.unavailable = self._button("Feição não identificável", lambda _: self._save("not_identifiable"))
        self.defer = self._button("Adiar", self._defer)
        self.restore = self._button("Restaurar enquadramento", self._restore)
        self.close = self._button("Fechar sessão", self._close)

        self.summary_button = self._button("Consolidar resultados", self._consolidate)
        self.publish_button = self._button("Publicar resultados no artigo", self._publish, style="primary")
        self.summary_feedback = widgets.HTML()
        self.results = widgets.Output()
        self.panel = widgets.VBox([
            self.current_label, self.totals, self.progress, self.queue_label,
            self._row(self.back, self.forward, self.configuration, self.defer, self.close),
            self._row(self.photo, self.tool, self.restore), self.tool_label, self.canvas,
            self.position_label, self.feedback, self.author, self.notes,
            self._row(self.clear, self.save, self.correct),
            self._row(self.reason, self.unavailable),
        ])
        self.consolidation = widgets.VBox([
            self._row(self.summary_button, self.publish_button), self.summary_feedback, self.results,
        ])
        self.configuration.observe(self._select, names="value")
        self.photo.observe(self._select_photo, names="value")
        self.tool.observe(self._set_tool, names="value")
        self.reason.observe(lambda _: self._refresh(), names="value")
        self.click_id = self.canvas.mpl_connect("button_press_event", self._click)
        self.key_id = self.canvas.mpl_connect("key_press_event", self._sync_tool)
        self._open_case()

    @staticmethod
    def _row(*items):
        return widgets.Box(items, layout=widgets.Layout(display="flex", flex_flow="row wrap", align_items="center"))

    @staticmethod
    def _button(description, callback, *, style=""):
        button = widgets.Button(description=description, button_style=style, layout=widgets.Layout(width="auto"))
        button.on_click(callback)
        return button

    def _message(self, message, *, error=False):
        role = "alert" if error else "status"
        self.feedback.value = f'<div role="{role}">{escape(message)}</div>'

    def _refresh(self):
        state = self.session
        current = state.current
        progress = check_point_progress(state.rows)
        measured, unavailable, pending = (progress[key] for key in ("measured", "not_identifiable", "pending"))
        self.current_label.value = (
            f'<h3>{current["experiment"]} · P{current["point_id"]} · {state.index + 1} de {len(state.queue)}</h3>'
        )
        self.totals.value = f"Medidas {measured} · Não identificáveis {unavailable} · Pendentes {pending}"
        self.progress.value = measured + unavailable
        self.progress.bar_style = "success" if not pending else "info"
        self.queue_label.value = " &ensp; ".join(
            f'<span style="color:{_COLORS[row["status"]]}">{row["experiment"]} · P{row["point_id"]} '
            f'{STATES[row["status"]]}{" · clique em espera" if index in state.drafts else ""}</span>'
            for index, row in enumerate(state.queue)
        )
        self.back.disabled = state.index == 0
        self.forward.disabled = state.index + 1 == len(state.queue)
        self.defer.disabled = current["status"] != "pending"
        self.clear.disabled = state.draft is None
        self.save.disabled = not state.editing or state.draft is None or self.extent is None
        self.correct.disabled = current["status"] == "pending" or state.draft is not None
        self.correct.description = "Cancelar correção" if state.index in state.corrections else "Corrigir medição anterior"
        self.unavailable.disabled = not state.editing or state.draft is not None or not self.reason.value.strip()
        can_publish = progress["all_check_points_reviewed"] and not state.drafts and not state.corrections
        self.summary_button.disabled = not (self.closed or can_publish)
        self.publish_button.disabled = not can_publish
        if not self.closed:
            self.summary_feedback.value = (
                "Resultados disponíveis após encerrar a sessão ou revisar todas as configurações."
                if not can_publish else "Fila revisada. A publicação atualiza os produtos da etapa 10 no artigo."
            )

    def _open_case(self):
        state, row = self.session, self.session.current
        self.rendering = True
        self.extent = None
        self.configuration.value = state.index
        self._set_mode("none")
        self.photo.options = tuple(self.photos[row["point_id"]])
        self.photo.disabled = not self.photo.options
        selected = row.get("image")
        if selected not in self.photo.options:
            sources = state.runs[row["experiment"]].manifest["request"]["photographs"]
            selected = next((image for image in self.photo.options if image in sources), next(iter(self.photo.options), None))
        self.photo.value = selected
        self.notes.value, self.reason.value = self.fields.get(
            state.index, (row.get("notes", self.default_notes) if row["status"] == "measured" else self.default_notes,
                          row.get("notes", "") if row["status"] == "not_identifiable" else ""),
        )
        self.photo_axis.clear()
        self.ortho_axis.clear()
        self.saved_marker, = self.ortho_axis.plot([], [], marker="+", linestyle="none", color="#20dc93",
                                                 markersize=16, markeredgewidth=2)
        self.draft_marker, = self.ortho_axis.plot([], [], marker="+", linestyle="none", color="#ffbf34",
                                                 markersize=16, markeredgewidth=2)
        for marker in (self.saved_marker, self.draft_marker):
            marker.set_zorder(3)
        try:
            run = state.runs[row["experiment"]]
            window = approximate_window(state.plan.grid, row["point_id"])
            with rasterio.open(run.directory / PRODUCTS["orthophoto"]) as raster:
                left, bottom, right, top = bounds(window, raster.transform)
                if row["status"] == "measured":
                    x, y = row["x_m"], row["y_m"]
                    if not (left <= x < right and bottom < y <= top):
                        window = state.plan.grid.window_for((x - 11, y - 11, x + 11, y + 11))
                        left, bottom, right, top = bounds(window, raster.transform)
                rgb = np.moveaxis(raster.read(window=window), 0, -1)
                alpha = raster.dataset_mask(window=window)
            self.extent = left, right, bottom, top
            self.ortho_axis.imshow(np.dstack((rgb, alpha)), extent=self.extent, origin="upper", interpolation="nearest")
            self.ortho_axis.set(title=f'Ortofoto {row["experiment"]}', xlabel="X local (m)", ylabel="Y local (m)")
            for axis in (self.ortho_axis.xaxis, self.ortho_axis.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=5))
            self._show_position()
        except _ERRORS as error:
            self.position_label.value = "Recorte indisponível."
            self._message(f"Não foi possível abrir o recorte da ortofoto. {error}", error=True)
        self._draw_photo()
        self._restore()
        self.rendering = False
        self._refresh()

    def _draw_photo(self):
        axis = self.photo_axis
        axis.clear()
        axis.set_title("Fotografia original de referência")
        if self.photo.value is None:
            axis.text(.5, .5, "Sem observação confirmada\nem um JPEG disponível",
                      transform=axis.transAxes, ha="center", va="center")
            axis.set_axis_off()
        else:
            path, col, row = self.photos[self.session.current["point_id"]][self.photo.value]
            try:
                image, extent = _photo_crop(path, col, row)
                axis.imshow(image, extent=extent, origin="upper", interpolation="nearest")
                axis.plot(col, row, marker="+", color="#20dc93", markersize=16, markeredgewidth=2)
                axis.set(xlabel="Observação confirmada · coluna (px)", ylabel="Linha (px)")
            except _ERRORS as error:
                axis.text(.5, .5, f"Não foi possível ler {self.photo.value}.\n{error}",
                          transform=axis.transAxes, ha="center", va="center", wrap=True)
                axis.set_axis_off()

    def _select_photo(self, change):
        if not self.rendering:
            self._draw_photo()
            self.canvas.draw_idle()

    def _show_position(self):
        state, row = self.session, self.session.current
        saved = (row["x_m"], row["y_m"]) if row["status"] == "measured" else None
        for marker, point in ((self.saved_marker, saved), (self.draft_marker, state.draft)):
            if point is None:
                marker.set_data([], [])
            else:
                marker.set_data([point[0]], [point[1]])
        if state.draft is not None:
            message = "Clique capturado em amarelo. Salve, substitua ou limpe a posição."
        elif state.editing:
            message = "Aguardando clique na ortofoto."
            if saved:
                message += " A cruz verde mostra a medição vigente."
        elif saved:
            message = "Medição salva. A cruz verde mostra a posição registrada."
        else:
            message = f'Feição não identificável. Justificativa registrada: {row["notes"]}'
        self.position_label.value = escape(message)
        self.feedback.value = ""
        self.canvas.draw_idle()

    def _set_mode(self, mode):
        toolbar = self.canvas.toolbar
        active = toolbar.mode.name.lower()
        if mode != active:
            if active != "none":
                getattr(toolbar, active)()
            if mode != "none":
                getattr(toolbar, mode)()
        self._sync_tool()

    def _set_tool(self, change):
        self._set_mode(change["new"])

    def _sync_tool(self, event=None):
        mode = self.canvas.toolbar.mode.name.lower()
        self.tool.value = mode
        self.tool_label.value = {
            "none": "Modo Medir · clique com o botão esquerdo na ortofoto.",
            "zoom": "Zoom ativo · arraste uma área e volte a Medir para capturar um clique.",
            "pan": "Movimentação ativa · arraste o recorte e volte a Medir para capturar um clique.",
        }[mode]

    def _restore(self, button=None):
        self._set_mode("none")
        for axis in (self.photo_axis, self.ortho_axis):
            if axis.images:
                left, right, bottom, top = axis.images[0].get_extent()
                axis.set(xlim=(left, right), ylim=(bottom, top))
        self.canvas.toolbar.update()
        self.canvas.draw_idle()

    def _click(self, event):
        if self.closed or not self.extent or not _valid_click(event, self.ortho_axis):
            return
        left, right, bottom, top = self.extent
        if not (left <= event.xdata < right and bottom < event.ydata <= top):
            self._message("Clique dentro do recorte visível da ortofoto.", error=True)
            return
        try:
            self.session.capture((event.xdata, event.ydata))
        except ValueError as error:
            self._message(str(error), error=True)
            return
        self._show_position()
        self._refresh()

    def _remember_fields(self):
        self.fields[self.session.index] = self.notes.value, self.reason.value

    def _select(self, change):
        if not self.rendering:
            self._go(change["new"])

    def _go(self, index):
        self._remember_fields()
        self.session.select(index)
        self._open_case()

    def _defer(self, button):
        self._remember_fields()
        name = self.session.current["experiment"]
        has_draft = self.session.draft is not None
        if self.session.next_pending():
            self._open_case()
            self._message(f"{name} continua pendente." + (" O clique continua em espera na sessão." if has_draft else ""))
        else:
            self._message(f"{name} é a única configuração pendente.")

    def _clear(self, button):
        self.session.clear()
        self._show_position()
        self._refresh()

    def _correct(self, button):
        self.session.toggle_correction()
        self._show_position()
        self._refresh()

    def _save(self, status):
        self._remember_fields()
        name = self.session.current["experiment"]
        notes = self.notes.value if status == "measured" else self.reason.value
        try:
            advanced = self.session.confirm(status=status, reviewer=self.author.value, notes=notes)
        except _ERRORS as error:
            self._message(f"Não foi possível confirmar o registro de {name}. {error}", error=True)
            return
        self.results.outputs = ()
        if advanced:
            self._open_case()
        else:
            self._show_position()
            self._refresh()
        self._message(f"{name} · {STATES[status]}. " + ("Próxima configuração pendente aberta." if advanced else "Fila revisada."))

    def _close(self, button):
        if self.session.drafts:
            self._message("Salve ou limpe os cliques em espera antes de fechar a sessão.", error=True)
            return
        self.session.corrections.clear()
        self.closed = True
        self.canvas.mpl_disconnect(self.click_id)
        self.canvas.mpl_disconnect(self.key_id)
        self.canvas.close()
        plt.close(self.figure)
        self.panel.children = (widgets.HTML("Sessão encerrada."),)
        self._refresh()
        self._consolidate(button)

    def _consolidate(self, button):
        from .diagnosticos_ortofotos import check_point_summary, check_point_table

        self.results.outputs = ()
        try:
            report = check_point_summary(self.session.plan, self.session.runs)
            table = report.table("tables/pontos-verificacao")
            self.results.append_display_data(check_point_table(table.to_dict("records")))
            preview = make_image_preview(report.directory / "figures/10-verificacao-planimetrica.png")
            self.results.append_display_data(Image(data=preview.data, format=preview.format))
            self._append_links(report.directory)
            progress = report.manifest["result"]
            self.summary_feedback.value = (
                f'Medidas {progress["measured"]} · Não identificáveis {progress["not_identifiable"]} · '
                f'Pendentes {progress["pending"]} · Pontos físicos medidos {progress["independent_check_point_ids_measured"]}'
            )
        except _ERRORS as error:
            self.summary_feedback.value = escape(f"Não foi possível consolidar os resultados. {error}")

    def _publish(self, button):
        from .revisao_ortofotos import publish_article

        self.publish_button.disabled = True
        self.summary_feedback.value = "Atualizando os resultados no artigo…"
        try:
            bundle = publish_article(self.session.plan, publish=True, require_reviewed_checks=True)
            self._append_links(bundle.directory)
            self.summary_feedback.value = "Publicação confirmada. Figuras e macros do artigo atualizadas."
        except _ERRORS as error:
            self.summary_feedback.value = escape(f"Não foi possível publicar os resultados. {error}")
        finally:
            self.publish_button.disabled = False

    def _append_links(self, directory):
        files = ("tables/pontos-verificacao.csv", "figures/10-verificacao-planimetrica.pdf", "manifest.json")
        links = (_original_link(directory / name, label) for name, label in zip(files, ("Tabela CSV", "Figura PDF", "Manifesto")))
        self.results.append_display_data(HTML(" · ".join(links)))


def show_check_point_workflow(session, *, reviewer, default_notes=DEFAULT_NOTES):
    view = CheckPointWidget(session, reviewer=reviewer, default_notes=default_notes)
    display(view.panel)
    return view
