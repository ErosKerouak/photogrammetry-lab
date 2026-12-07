"""Editor interativo dos contornos externos na fotografia de referência."""
from html import escape
import json

import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString

from .dados_selecao import contour_error, save_json
from .selecao_edificacoes import _valid_click


def widget_figure(columns=1):
    import ipywidgets as widgets

    with plt.ioff():
        fig, axes = plt.subplots(1, columns, figsize=(7 if columns == 1 else 11, 6), layout="constrained")
    if not isinstance(fig.canvas, widgets.Widget):
        plt.close(fig)
        raise RuntimeError("Ative %matplotlib widget (ipympl) nesta sessão do Jupyter.")
    fig.canvas.header_visible = False
    return fig, axes


def plot_vertices(ax, vertices, selected=None, *, connect=True):
    xy = vertices[["col_obs", "row_obs"]].to_numpy(float)
    if connect and len(xy) > 1:
        error = contour_error(vertices)
        closed = not error and vertices.contorno_concluido.all()
        if closed:
            xy = np.vstack((xy, xy[0]))
        simple = LineString(xy).is_simple
        ax.plot(*xy.T, color="#1ed1ab" if simple else "#ff6b6b", ls="-" if closed else "--", lw=1.4)
    for v in vertices.itertuples():
        point = v.col_obs, v.row_obs
        current = v.vertex_id == selected
        ax.plot(*point, "o", c="#1ed1ab", mec="white" if current else "black",
                mew=2 if current else 1, ms=9 if current else 5)
        ax.annotate(v.vertex_id, point, xytext=(6, 5), textcoords="offset points", color="white",
                    bbox={"facecolor": "black", "alpha": .65, "pad": 1})


class ContourEditor:
    def __init__(self, selection, ids=None, radius=None):
        self.selection = selection
        if selection.jpeg_paths[selection.ref] is None:
            raise FileNotFoundError(f"JPEG ausente: {selection.ref}.")
        buildings = list(selection.candidates_df().building_id)
        self.buildings = buildings if ids is None else list(ids)
        if not self.buildings or not set(self.buildings).issubset(buildings):
            raise ValueError("Selecione edificações cadastradas.")
        self.radius = radius
        self.cursor_file = selection.processed_dir / "estado_editor_contornos.json"
        self.bid = self.buildings[0]
        if self.cursor_file.is_file():
            cursor = json.loads(self.cursor_file.read_text(encoding="utf8"))
            if cursor.get("building_id") in self.buildings:
                self.bid = cursor["building_id"]
        self._rendering = False
        self._message = ""

    def show(self):
        from IPython.display import display
        import ipywidgets as widgets

        self.figure, self.axes = widget_figure()
        self._building = widgets.Dropdown(description="Edificação", options=self.buildings, value=self.bid,
                                          layout=widgets.Layout(width="210px"))
        self._vertex = widgets.Dropdown(description="Vértice", layout=widgets.Layout(width="180px"))
        self._mode = widgets.ToggleButtons(options=[("Adicionar ao final", "add"), ("Inserir após", "insert"),
                                                    ("Corrigir", "correct")], description="Clique")
        self._label = widgets.HTML()
        self._building.observe(lambda _: self._change_building(), names="value")
        self._vertex.observe(lambda _: self._render(), names="value")
        self._mode.observe(lambda _: self._render(), names="value")
        controls = [
            ("Mover antes", lambda: self._move(-1)),
            ("Mover depois", lambda: self._move(1)),
            ("Excluir vértice", self._delete),
            ("Concluir contorno", lambda: self.selection.finish_contour(self.bid)),
            ("Fechar", self.selection.close_session),
        ]
        buttons = []
        for label, fn in controls:
            button = widgets.Button(description=label, layout=widgets.Layout(width="auto"))
            button.on_click(lambda _, action=fn: self._do(action))
            buttons.append(button)
        self.widget = widgets.VBox([
            widgets.HBox([self._building, self._vertex], layout=widgets.Layout(flex_flow="row wrap")),
            self._mode, widgets.HBox(buttons, layout=widgets.Layout(flex_flow="row wrap")),
            self._label, self.figure.canvas,
        ])
        self._click_id = self.figure.canvas.mpl_connect("button_press_event", self._click)
        self._render()
        display(self.widget)

    def close(self):
        self.figure.canvas.mpl_disconnect(self._click_id)
        plt.close(self.figure)
        self.widget.close()
        self.widget = None

    def _change_building(self):
        self.bid = self._building.value
        save_json({"building_id": self.bid}, self.cursor_file)
        self._message = ""
        self._render()

    def _do(self, fn):
        self._message = ""
        try:
            fn()
        except (ValueError, KeyError, OSError) as exc:
            self._message = str(exc)
        if self.widget is not None:
            self._render()

    def _selected(self):
        value = self._vertex.value
        if value is None:
            raise ValueError("Selecione um vértice.")
        return value

    def _move(self, offset):
        order = list(self.selection._vertices(self.bid).vertex_id)
        index = order.index(self._selected())
        new = index + offset
        if 0 <= new < len(order):
            order[index], order[new] = order[new], order[index]
            self.selection.reorder_vertices(self.bid, order)

    def _delete(self):
        vid = self._selected()
        self.selection.delete_vertex(self.bid, vid)
        self._message = f"{vid} excluído do contorno. As medições estão preservadas no histórico."

    def _click(self, event):
        if not _valid_click(event, self.axes):
            return

        def edit():
            if self._mode.value == "correct":
                self.selection.save_vertex(self.bid, self._selected(), event.xdata, event.ydata, replace=True)
                return
            after = self._selected() if self._mode.value == "insert" else None
            new = self.selection.add_vertex(self.bid, event.xdata, event.ydata, after=after)
            self._render(selected=new["vertex_id"])

        self._do(edit)

    def _render(self, selected=None):
        if self._rendering:
            return
        self._rendering = True
        try:
            vertices = self.selection._vertices(self.bid)
            ids = list(vertices.vertex_id)
            selected = self._vertex.value if selected is None else selected
            self._vertex.options = ids
            if selected in ids:
                self._vertex.value = selected
            error = contour_error(vertices)
            state = error or ("Contorno concluído." if vertices.contorno_concluido.all()
                              else "Confira a ordem e clique em Concluir contorno.")
            self._label.value = escape(f"{len(ids)} vértices · {state} {self._message}")
            self.axes.clear()
            self.selection._draw_crop(self.axes, self.selection.ref,
                                      self.selection.reference_bounds(self.bid, self.radius))
            plot_vertices(self.axes, vertices, self._vertex.value)
            self.axes.set_title(f"{self.bid} · {self.selection.ref}")
            self.figure.canvas.draw_idle()
        finally:
            self._rendering = False
