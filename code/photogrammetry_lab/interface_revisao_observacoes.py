"""Interface 07F sobre os recortes e o editor de contornos da etapa 06."""
from html import escape

from IPython.display import display
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd

from .dados_selecao import CONFIRMED, KEY, sensor_point
from .interface_contornos import plot_vertices, widget_figure
from .revisao_observacoes import compare_failed_solver
from .rodadas_revisao import (
    _selection, apply_review_changes, export_session, record_experimental_decision,
    simulate_observation_change,
)
from .selecao_edificacoes import _valid_click


CATEGORIES = {
    "swap":"Possível troca","severe":"Incompatibilidade severa","persistent":"Incompatibilidade persistente",
    "pending_shared":"Pendente para SfM","pending":"Outra pendência","inconclusive":"Diagnóstico inconclusivo",
}
ACTIONS = {
    "keep":"Manter","correct":"Corrigir por clique","confirm_pending":"Medir pendência por clique",
    "swap":"Confirmar troca","unidentifiable":"Registrar não identificável","defer":"Adiar",
}


def _bounds(points, radius):
    points = np.asarray(points,dtype=float)
    return (*(points.min(axis=0)-radius),*(points.max(axis=0)+radius))


class ObservationReviewer:
    """Recortes com a mesma coordenada nativa usada pelo editor 06G."""

    def __init__(self, session, inputs, diagnostics):
        import ipywidgets as w
        self.session = session
        self.inputs = inputs
        self.selection = _selection(session.root)
        self.plan = session.plan_before().reset_index()
        self.queue = session.queue().set_index("task_id")
        diagnostic = pd.concat([diagnostics["diagnostic"],diagnostics["pending"]],ignore_index=True)
        self.diagnostic = diagnostic.set_index(KEY)
        self.suggestions = self.selection.suggestions_df().set_index(KEY)
        self.click = None
        self.figure,self.axes = widget_figure(2)
        self.figure.canvas.mpl_connect("button_press_event",self._record_click)
        self.msg = w.HTML()
        self.detail = w.HTML()
        self.case = w.Dropdown(description="Tarefa",layout=w.Layout(width="100%"))
        self.building = w.Dropdown(description="Edificação",options=["Todas",*sorted(self.queue.building_id.unique())])
        self.image = w.Dropdown(description="Fotografia",options=["Todas",*sorted(self.queue.image.unique())])
        self.category = w.Dropdown(description="Categoria",options=[("Todas","all"),*[(s,c) for c,s in CATEGORIES.items()]])
        self.limit = w.BoundedIntText(description="Limite",value=min(10,max(1,len(self.queue))),
                                     min=1,max=max(1,len(self.queue)))
        self.zoom = w.IntSlider(description="Margem (px)",value=100,min=35,max=500,step=5,continuous_update=False)
        self.view = w.Dropdown(description="Recorte",options=[("Geral","overview"),("Medição","observed"),("Previsão","predicted")])
        self.aux = w.SelectMultiple(description="Fotos auxiliares",rows=3)
        self.aux_output = w.Output()
        self.action = w.Dropdown(description="Decisão",options=[(v,k) for k,v in ACTIONS.items()])
        self.reviewer = w.Text(description="Pesquisador")
        self.reason = w.Textarea(description="Justificativa",placeholder="Ex.: oclusão, ambiguidade, sombra ou borda incorreta")
        self.visual = w.Checkbox(description="Inspecionei a feição na fotografia original",indent=False)
        self.withdraw = w.Checkbox(description="Desconfirmar explicitamente a medição",indent=False)
        self.confirm = w.Checkbox(description="Autorizo a consolidação ou o encerramento mostrado",indent=False)
        self.inspect = w.Output()
        self.console = w.Output()
        self.record_button = w.Button(description="Registrar proposta",button_style="primary")
        self.simulate_button = w.Button(description="Simular")
        self.apply_button = w.Button(description="Aplicar propostas",button_style="warning")
        self.close_button = w.Button(description="Encerrar rodada")
        self.reopen_button = w.Button(description="Reabrir rodada")
        self.undo_button = w.Button(description="Desfazer proposta")
        for filter_ in (self.building,self.image,self.category,self.limit):
            filter_.observe(lambda _:self._filter(),names="value")
        for obj in (self.zoom,self.view):
            obj.observe(lambda _:self._guard(self._render),names="value")
        self.case.observe(lambda _:self._guard(self._changed_case),names="value")
        self.aux.observe(lambda _:self._guard(self._render_auxiliary),names="value")
        self.record_button.on_click(lambda _:self._guard(self._propose))
        self.simulate_button.on_click(lambda _:self._guard(self._simulate))
        self.apply_button.on_click(lambda _:self._guard(self._apply))
        self.close_button.on_click(lambda _:self._guard(self._close_round))
        self.reopen_button.on_click(lambda _:self._guard(self._reopen))
        self.undo_button.on_click(lambda _:self._guard(self._undo))
        previous,next_ = w.Button(description="Anterior"),w.Button(description="Próxima")
        previous.on_click(lambda _:self._move(-1))
        next_.on_click(lambda _:self._move(1))
        self.widget = w.VBox([w.HBox([self.building,self.image,self.category,self.limit],layout=w.Layout(flex_flow="row wrap")),
            self.case,w.HBox([previous,next_,self.view,self.zoom]),self.msg,self.figure.canvas,self.detail,
            self.aux,self.aux_output,w.HBox([self.action,self.reviewer]),self.reason,self.visual,self.withdraw,
            w.HBox([self.record_button,self.undo_button,self.simulate_button]),self.console,self.inspect,
            self.confirm,w.HBox([self.apply_button,self.close_button,self.reopen_button])])
        self._filter(session.state()["cursor"])
        self._inspection()
        self._session_buttons()

    def show(self):
        display(self.widget)
        return self

    def close(self):
        plt.close(self.figure)
        self.widget.close()

    def _guard(self, fn):
        try:
            fn()
        except (ValueError, RuntimeError, OSError) as error:
            self.msg.value = f"<b>{escape(str(error))}</b>"

    def _filter(self, resume=None):
        frame = self.queue
        for widget,name in [(self.building,"building_id"),(self.image,"image"),(self.category,"category")]:
            if widget.value not in ("Todas","all"):
                frame = frame.loc[frame[name].eq(widget.value)]
        old = resume or self.case.value
        if old in frame.index:
            n = max(self.limit.value, frame.index.get_loc(old)+1)
        else:
            n = self.limit.value
        self.case.options = [(f"{r.priority} · {r.building_id}/{r.vertex_id} · {r.image} · {CATEGORIES[r.category]}",task)
                             for task,r in frame.iloc[:n].iterrows()]
        if old in dict(self.case.options).values():
            self.case.value = old
        elif self.case.options:
            self.case.index = 0
        if not len(frame):
            self.msg.value = "Nenhuma tarefa atende aos filtros."
        elif self.case.value:
            self._guard(self._changed_case)

    def _move(self, step):
        if self.case.index is not None:
            self.case.index = int(np.clip(self.case.index+step,0,len(self.case.options)-1))

    def _changed_case(self):
        self.click = None
        self.visual.value = False
        self.withdraw.value = False
        if self.case.value is None:
            return
        task = self.queue.loc[self.case.value]
        if not self.session.state()["closed"]:
            self.session.move(self.case.value)
        others = self.plan.loc[self.plan.building_id.eq(task.building_id) & self.plan.vertex_id.eq(task.vertex_id)
                               & self.plan.status.isin(CONFIRMED) & self.plan.image.ne(task.image)]
        self.aux.options = [im for im in others.image if self.selection.jpeg_paths.get(im)]
        self._render()

    def _record_click(self, event):
        if self.case.value is None or not _valid_click(event,self.axes[1]):
            return
        if self.action.value in {"correct","confirm_pending"} and sensor_point(event.xdata,event.ydata):
            self.click = (float(event.xdata),float(event.ydata))
            self._guard(self._render)

    @staticmethod
    def _mark(ax, xy, marker, color, label, *, size=8):
        ax.plot(*xy,marker,ms=size,c=color,mec="black" if marker!="x" else color,label=label,linestyle="none")

    def _render(self):
        if self.case.value is None:
            return
        task = self.queue.loc[self.case.value]
        bid,vid,image = task[KEY]
        vertices = self.selection._vertices(bid)
        active = [vid]
        if pd.notna(task.other_vertex_id):
            active.append(task.other_vertex_id)
        a,b = self.axes
        a.clear()
        b.clear()
        ref = self.selection.ref
        if self.selection.jpeg_paths.get(ref):
            self.selection._draw_crop(a,ref,self.selection.reference_bounds(bid,self.zoom.value))
            plot_vertices(a,vertices,vid)
        else:
            a.text(.5,.5,"JPEG de referência ausente",ha="center",transform=a.transAxes)
        a.set_title(f"Referência {ref} · {bid}")
        samples = self.plan.loc[self.plan.building_id.eq(bid) & self.plan.image.eq(image) & self.plan.status.isin(CONFIRMED)]
        observed,predicted,proposals = {},{},{}
        descriptions = []
        for vertex in active:
            key = (bid,vertex,image)
            d = self.diagnostic.loc[key]
            values = d.reindex(["col_obs","row_obs"]).to_numpy(float)
            if np.isfinite(values).all():
                observed[vertex] = values
            if d.prediction_valid:
                predicted[vertex] = np.array([d.predicted_col_px,d.predicted_row_px])
            if key in self.suggestions.index:
                suggestion = self.suggestions.loc[key][["col_suggested","row_suggested"]].to_numpy(float)
                if np.isfinite(suggestion).all():
                    proposals[vertex] = suggestion
            fields = {"col_obs":"coluna medida","row_obs":"linha medida","predicted_col_px":"coluna prevista",
                "predicted_row_px":"linha prevista","error_col_px":"Δ col.","error_row_px":"Δ lin.",
                "prediction_error_px":"discrepância excluída","reference_residual_px":"resíduo convencional",
                "reference_max_abs_normalized":"|resíduo normalizado| máx.","fit_rays":"fotos remanescentes",
                "fit_rmse_2d_px":"RMSE remanescente (px)","influence_3d_m":"mudança XYZ (m)","origin":"origem",
                "measurement_status":"estado da medição","prediction_status":"estado da previsão"}
            items = [f"{label} {f'{d[k]:.3f}' if isinstance(d[k],(float,np.floating)) else escape(str(d[k]))}"
                     for k,label in fields.items() if k in d.index and pd.notna(d[k])]
            history = [e for e in self.selection.review_log.load()
                       if (e["building_id"],e["vertex_id"],e["image"])==key]
            audit = ", ".join(escape(str(e.get("acao",""))) for e in history[-4:]) or "sem evento no histórico"
            descriptions.append(f"<b>{escape(vertex)}</b> · {' · '.join(items)}<br>Últimas decisões · {audit}")
        points = [*observed.values(),*predicted.values(),*proposals.values()]
        if self.view.value == "observed" and observed:
            points = list(observed.values())
        elif self.view.value == "predicted" and predicted:
            points = list(predicted.values())
        if not points:
            points = samples[["col_obs","row_obs"]].to_numpy().tolist()
        if self.selection.jpeg_paths.get(image):
            frame = _bounds(points,self.zoom.value) if len(points) else self.selection.reference_bounds(bid)
            self.selection._draw_crop(b,image,frame)
            for row in samples.itertuples():
                if row.vertex_id not in active:
                    self._mark(b,(row.col_obs,row.row_obs),".","#52e19a",None,size=5)
                    b.annotate(row.vertex_id,(row.col_obs,row.row_obs),color="white",fontsize=7,clip_on=True)
            for j,vertex in enumerate(active):
                d = self.diagnostic.loc[(bid,vertex,image)]
                if vertex in observed:
                    self._mark(b,observed[vertex],"o","#64ef9f" if j==0 else "#f58ce1","Medição "+vertex)
                    b.annotate(vertex,observed[vertex],xytext=(4,4),textcoords="offset points",color="white",clip_on=True)
                if vertex in predicted:
                    self._mark(b,predicted[vertex],"x","#58bcff","Previsão "+vertex)
                    terms = d[["prediction_cc_px2","prediction_cl_px2","prediction_ll_px2"]].to_numpy(float)
                    if np.isfinite(terms).all():
                        cc,cl,ll = terms
                        eigen,vec = np.linalg.eigh([[cc,cl],[cl,ll]])
                        width,height = 2*np.sqrt(np.maximum(eigen,0))
                        angle = np.degrees(np.arctan2(vec[1,0],vec[0,0]))
                        b.add_patch(Ellipse(predicted[vertex],width,height,angle=angle,fill=False,color="#58bcff",
                                            label="Elipse unitária" if j==0 else None))
                    if vertex in observed:
                        b.annotate("",xy=observed[vertex],xytext=predicted[vertex],
                                   arrowprops=dict(arrowstyle="->",color="#58bcff"))
                if vertex in proposals:
                    self._mark(b,proposals[vertex],"^","#ffab52","Proposta SIFT "+vertex)
            if len(active)==2 and all(v in observed and v in predicted for v in active):
                for measured,target in zip(active,active[::-1]):
                    xy = np.stack([observed[measured],predicted[target]])
                    b.plot(*xy.T,ls="--",color="#f58ce1",lw=1,label="Associação alternativa" if measured==vid else None)
            if self.click:
                self._mark(b,self.click,"+","#ffe065","Clique proposto",size=14)
            if b.get_legend_handles_labels()[0]:
                b.legend(loc="upper right",fontsize=7)
        else:
            b.text(.5,.5,"JPEG ausente · diagnóstico numérico disponível",ha="center",transform=b.transAxes)
        b.set_title(f"{image} · {CATEGORIES[task.category]}")
        state = self.session.state()
        reviewed = {r["event_id"] for ev in state["events"] if ev["type"]=="applied"
                    for r in ev["decisions"] if r["action"]!="defer"}
        self.detail.value = "<br>".join([escape(task.reason),*descriptions])
        self.msg.value = (f"Prioridade {task.priority}/{len(self.queue)} · {len(reviewed)} tarefas revisadas"
                          f" · {max(0,len(self.queue)-len(reviewed))} pendentes"
                          f" · propostas ativas {len(self.session.proposals(state))}"
                          + (f" · clique {self.click[0]:.3f}, {self.click[1]:.3f} px" if self.click else ""))
        self.figure.canvas.draw_idle()
        self._render_auxiliary()

    def _render_auxiliary(self):
        if self.case.value is None:
            return
        row = self.queue.loc[self.case.value]
        with self.aux_output:
            self.aux_output.clear_output(wait=True)
            if not self.aux.value:
                return
            fig,axes = widget_figure(len(self.aux.value))
            for ax,image in zip(np.atleast_1d(axes),self.aux.value):
                obs = self.plan.loc[self.plan.building_id.eq(row.building_id)&self.plan.vertex_id.eq(row.vertex_id)
                                    &self.plan.image.eq(image)].iloc[0]
                self.selection._draw_crop(ax,image,_bounds([[obs.col_obs,obs.row_obs]],self.zoom.value))
                self._mark(ax,(obs.col_obs,obs.row_obs),"o","#64ef9f",row.vertex_id)
                ax.set_title(image)
            display(fig.canvas)
            if getattr(self,"aux_figure",None) is not None:
                plt.close(self.aux_figure)
            self.aux_figure = fig

    def _inspection(self):
        with self.inspect:
            self.inspect.clear_output(wait=True)
            changes = self.session.inspection_table()
            if changes.empty:
                print("Nenhuma proposta ativa.")
            else:
                display(changes)

    def _propose(self):
        self.session.propose(self.case.value,self.action.value,self.reviewer.value,self.reason.value,
                             pixel=self.click,visual_confirmed=self.visual.value,withdraw=self.withdraw.value)
        self.confirm.value = False
        self.visual.value = False
        export_session(self.session)
        self._inspection()
        self._render()

    def _undo(self):
        self.session.undo(self.case.value)
        self.confirm.value = False
        export_session(self.session)
        self._inspection()
        self._render()

    def _simulate(self):
        result = simulate_observation_change(self.session,self.case.value,self.inputs["plan"]["exterior"],
                                              self.inputs["reconstruction"]["parameters"]["adjustment"])
        with self.console:
            self.console.clear_output(wait=True)
            display(result)

    def _apply(self):
        result = apply_review_changes(self.session,self.reviewer.value,confirmed=self.confirm.value)
        export_session(self.session)
        self.confirm.value = False
        self._inspection()
        if result.get("reprocessing_required"):
            self._session_buttons()
            self.msg.value = "<b>Aguardando reprocessamento.</b> Execute 07C–E e retorne à 07F. Verifique as composições da rodada."
        else:
            self.msg.value = "Decisões registradas no histórico da rodada."

    def _close_round(self):
        self.session.close(self.reviewer.value,self.reason.value,confirmed=self.confirm.value)
        export_session(self.session)
        self.confirm.value = False
        self.msg.value = "Rodada encerrada pelo pesquisador."
        self._session_buttons()

    def _session_buttons(self):
        state = self.session.state()
        self.reopen_button.disabled = not state["closed"]
        for button in (self.record_button,self.simulate_button,self.apply_button,self.undo_button,self.close_button):
            button.disabled = state["closed"]

    def _reopen(self):
        self.session.reopen(self.reviewer.value,self.reason.value,confirmed=self.confirm.value)
        export_session(self.session)
        self.confirm.value = False
        self._session_buttons()
        self._render()


class ReviewLauncher:
    """Keep track of the open reviewer for a single notebook session."""

    def __init__(self, session, inputs, diagnostics, output):
        self.session = session
        self.inputs = inputs
        self.diagnostics = diagnostics
        self.output = output
        self.reviewer = None

    def __call__(self, _button):
        with self.output:
            self.output.clear_output(wait=True)
            if self.reviewer is not None:
                self.reviewer.close()
            try:
                self.reviewer = ObservationReviewer(self.session, self.inputs, self.diagnostics).show()
            except (ValueError, RuntimeError, FileNotFoundError) as error:
                print(error)


def inspect_solver(_button, *, output, inputs, choice):
    """Show the solver comparison for the current dropdown selection."""
    with output:
        output.clear_output(wait=True)
        try:
            display(compare_failed_solver(inputs, choice.value))
        except (ValueError, ArithmeticError) as error:
            print(error)


def document_change(_button, *, output, session, drift, challenge, author, rationale, criterion, consent):
    """Record a confirmed composition decision from the notebook controls."""
    with output:
        output.clear_output(wait=True)
        try:
            display(record_experimental_decision(
                session, drift.loc[challenge.value], author.value, rationale.value,
                criterion.value, confirmed=consent.value,
            ))
            consent.value = False
        except ValueError as error:
            print(error)
