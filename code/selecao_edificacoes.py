"""Seleção de telhados e correspondências assistidas — fotogrametria, etapa 06.

Mantém a geometria do módulo fotogrametria.py, sem refazer EOPs/calibração.
- Cota de inspeção é hipótese operacional, nunca altura estimada do telhado.
- Propostas de correspondência NÃO são observações confirmadas.
- Interações requerem backend Matplotlib interativo (recomenda-se ipympl).
"""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import io
import json
import warnings

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon as PolygonPatch
from shapely import wkt
from shapely.geometry import Point

from fotogrametria import CAM, IMAGE_IDS, ground_to_pixels, load_eop, plane_intersection
from latex_utils import save_variable_as_tex
from build_variables_tex import build_variables_tex

CANDIDATE_COLUMNS = ["building_id", "ref_image", "col_ref_px", "row_ref_px", "z_assumido_m", "x_aprox_m", "y_aprox_m", "inside_triagem", "observacoes"]
VERTEX_COLUMNS = ["building_id", "vertex_id", "image", "col_obs", "row_obs", "observacoes"]
VISIBILITY_COLUMNS = ["building_id", "image", "status", "observacoes"]
PLAN_COLUMNS = ["building_id", "vertex_id", "image", "col_obs", "row_obs", "status", "observacoes"]
SUGGESTION_COLUMNS = ["building_id", "vertex_id", "image", "col_suggested", "row_suggested", "epipolar_distance_px", "feature_matches", "inliers", "reproj_rmse_px", "method", "status"]
SUMMARY_COLUMNS = ["building_id", "inside_triagem", "vertex_count", "verified_images", "pending_images", "approved"]
VALID_STATUSES = ("pendente", "sim", "duvida", "nao")
VIEW_COLORS = {"pendente": "#7a8492", "sim": "#0b8b67", "duvida": "#cf9224", "nao": "#c84b48"}


def find_repository_root(start=None):
    p = (Path.cwd() if start is None else Path(start)).resolve()
    for folder in (p, *p.parents):
        if all((folder / sub).is_dir() for sub in ("code", "data", "paper")):
            return folder
    raise FileNotFoundError("Não encontrei a raiz: esperados code/, data/ e paper/.")


def read_csv(path, columns):
    path = Path(path)
    if path.is_file() and path.stat().st_size > 0:
        try:
            result = pd.read_csv(path, dtype={"building_id": "string", "vertex_id": "string", "image": "string", "status": "string", "observacoes": "string"})
            result = result.reindex(columns=columns)
            if "observacoes" in result:
                result["observacoes"] = result["observacoes"].fillna("").astype("string")
            if "status" in result:
                result["status"] = result["status"].fillna("pendente").astype("string")
            return result
        except pd.errors.EmptyDataError:
            pass
    return pd.DataFrame(columns=columns)


def _combine(old, new):
    """Concatena sem coerções/avisos gerados por DataFrames vazios."""
    if old.empty:
        return new.copy()
    if new.empty:
        return old.copy()
    return pd.concat([old,new],ignore_index=True)


def _save_table(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _valid_click(event, ax):
    if event.inaxes is not ax or event.xdata is None or event.ydata is None:
        return False
    if getattr(event, "button", 1) != 1:
        return False
    toolbar = getattr(event.canvas, "toolbar", None)
    return not (toolbar and getattr(toolbar, "mode", ""))


def _save_figure(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


def _polygon_boundaries(geom):
    if geom.geom_type == "Polygon":
        parts = [geom]
    elif geom.geom_type == "MultiPolygon":
        parts = list(geom.geoms)
    else:
        raise ValueError("Esperado Polygon ou MultiPolygon.")
    for part in parts:
        yield part.exterior
        yield from part.interiors


def _line_distance(point, polyline):
    """Distância em pixels à polilinha estimada por cenários de cota."""
    pt = np.asarray(point, float)
    seg = np.asarray(polyline, float)
    if len(seg) == 1:
        return float(np.linalg.norm(pt - seg[0]))
    a, b = seg[:-1], seg[1:]
    v = b - a
    den = np.sum(v * v, axis=1)
    t = np.clip(np.sum((pt - a) * v, axis=1) / np.maximum(den, 1e-14), 0, 1)
    closest = a + t[:, None] * v
    return float(np.linalg.norm(closest - pt, axis=1).min())


@dataclass(frozen=True)
class SelectionSettings:
    reference_image: str = "I_357"
    inspection_z_m: float = 10.0
    required_buildings: int = 5
    vertices_per_building: int = 4
    vertex_crop_radius_px: int = 360
    search_crop_radius_px: int = 560
    thumbnail_max_px: int = 950
    height_search_m: tuple[float, float] = (0.0, 20.0)
    min_sift_inliers: int = 8
    max_epipolar_distance_px: float = 20.0

    def validate(self, eop):
        if self.reference_image not in IMAGE_IDS:
            raise ValueError("Imagem de referência inválida.")
        if self.required_buildings < 1 or self.vertices_per_building < 3:
            raise ValueError("São necessários ao menos uma edificação e três vértices.")
        if self.vertex_crop_radius_px < 20 or self.search_crop_radius_px < 30:
            raise ValueError("Raios de recorte inválidos.")
        if self.thumbnail_max_px < 50:
            raise ValueError("Tamanho de thumbnail inválido.")
        a, b = self.height_search_m
        if not all(np.isfinite([a,b,self.inspection_z_m])) or not a < b:
            raise ValueError("Intervalo de cotas inválido.")
        if max(b, self.inspection_z_m) >= float(eop.Z0.min()):
            raise ValueError("Cotas hipotéticas precisam estar abaixo das câmeras.")
        if self.min_sift_inliers < 4 or self.max_epipolar_distance_px <= 0:
            raise ValueError("Critérios de correspondência inválidos.")


class SelecaoEdificacoes:
    """Gerencia seleção, persistência e sugestões de correspondência de telhados."""

    def __init__(self, root=None, settings=None):
        self.root = find_repository_root(root)
        self.settings = settings or SelectionSettings()
        self.raw_dir = self.root / "data" / "raw"
        self.eop = load_eop(self.raw_dir)
        self.settings.validate(self.eop)
        self.processed_dir = self.root / "data" / "processed" / "06_selecao_edificacoes"
        self.results_dir = self.root / "data" / "results" / "06_selecao_edificacoes"
        self.figures_dir = self.root / "paper" / "figures"
        self.variables_dir = self.root / "paper" / "variables"
        self.zone_file = self.root / "data" / "processed" / "05_recobrimentos" / "zona_triagem_com_margem.wkt"
        if not self.zone_file.exists():
            raise FileNotFoundError(f"WKT não encontrado: {self.zone_file}; execute o 05 antes do 06.")
        self.zone = wkt.loads(self.zone_file.read_text(encoding="utf8"))
        if self.zone.is_empty or not self.zone.is_valid or self.zone.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError("Região de triagem vazia ou inválida.")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.variables_dir.mkdir(parents=True, exist_ok=True)
        self.candidate_file = self.processed_dir / "edificacoes_candidatas.csv"
        self.vertex_file = self.processed_dir / "vertices_referencia.csv"
        self.visibility_file = self.processed_dir / "visibilidade_edificacoes.csv"
        self.plan_file = self.processed_dir / "plano_medicoes_vertices.csv"
        self.suggestion_file = self.processed_dir / "propostas_correspondencia.csv"
        self.summary_file = self.results_dir / "resumo_selecao.csv"
        self.approved_file = self.results_dir / "edificacoes_aprovadas.csv"
        self.jpeg_paths = {
            image_id: next((p for p in (self.raw_dir / f"{image_id.lower()}.jpg", self.raw_dir / f"{image_id}.jpg") if p.exists()), None)
            for image_id in IMAGE_IDS
        }

    @property
    def missing_jpegs(self):
        return [k for k, path in self.jpeg_paths.items() if path is None]

    @property
    def ref(self):
        return self.settings.reference_image

    def candidates_df(self):
        return read_csv(self.candidate_file, CANDIDATE_COLUMNS)

    def vertices_df(self):
        return read_csv(self.vertex_file, VERTEX_COLUMNS)

    def visibility_df(self):
        return read_csv(self.visibility_file, VISIBILITY_COLUMNS)

    def suggestions_df(self):
        return read_csv(self.suggestion_file, SUGGESTION_COLUMNS)

    def plan_df(self):
        return read_csv(self.plan_file, PLAN_COLUMNS)

    def _candidate(self, bid):
        row = self.candidates_df().loc[lambda d: d.building_id.astype(str).eq(str(bid))]
        if row.empty:
            raise KeyError(f"Edificação {bid} ainda não cadastrada.")
        return row.iloc[0]

    def _vertices(self, bid):
        return self.vertices_df().loc[lambda d: d.building_id.astype(str).eq(str(bid))].copy()

    def zone_pixels(self, image_id, z=None):
        z = self.settings.inspection_z_m if z is None else float(z)
        polylines = []
        for ring in _polygon_boundaries(self.zone):
            n = max(100, min(420, int(ring.length / .9)))
            points = np.array([ring.interpolate(d).coords[0] for d in np.linspace(0, ring.length, n)])
            xyz = np.column_stack((points, np.full(len(points), z)))
            pixel, _ = ground_to_pixels(self.eop, image_id, xyz, mode="direct", lens=True)
            polylines.append(pixel)
        return polylines

    def _thumbnail(self, image_id):
        path = self.jpeg_paths[image_id]
        if path is None:
            raise FileNotFoundError(f"JPEG ausente: {image_id}")
        with Image.open(path) as im:
            if im.size != (CAM.width, CAM.height):
                raise ValueError(f"Tamanho inesperado de {image_id}: {im.size}.")
            im.draft("RGB", (self.settings.thumbnail_max_px, self.settings.thumbnail_max_px))
            im.thumbnail((self.settings.thumbnail_max_px, self.settings.thumbnail_max_px))
            return np.asarray(im.convert("RGB"))

    def _crop(self, image_id, bounds, grayscale=False):
        path = self.jpeg_paths[image_id]
        if path is None:
            raise FileNotFoundError(f"Fotografia {image_id} ausente.")
        xmin,ymin,xmax,ymax = bounds
        left = max(0, int(np.floor(xmin)))
        top = max(0, int(np.floor(ymin)))
        right = min(CAM.width, int(np.ceil(xmax)))
        bottom = min(CAM.height, int(np.ceil(ymax)))
        if right <= left or bottom <= top:
            raise ValueError(f"Recorte fora do sensor em {image_id}.")
        with Image.open(path) as im:
            if im.size != (CAM.width, CAM.height):
                raise ValueError(f"Tamanho inesperado de {image_id}: {im.size}.")
            data = np.asarray(im.crop((left,top,right,bottom)).convert("L" if grayscale else "RGB"))
        return data, (left,top,right,bottom)

    def _draw_crop(self, ax, image_id, bounds):
        image, (left,top,right,bottom) = self._crop(image_id, bounds)
        ax.imshow(image, extent=(left-.5,right-.5,bottom-.5,top-.5), origin="upper")
        ax.set(xlim=(left-.5,right-.5), ylim=(bottom-.5,top-.5))
        ax.set_xlabel("Coluna (px)")
        ax.set_ylabel("Linha (px)")
        return (left,top,right,bottom)

    def save_candidate(self, building_id, col, row, notes="", replace=False):
        bid = str(building_id).strip()
        existing = self.candidates_df()
        if bid in set(existing.building_id.astype(str)) and not replace:
            raise ValueError(f"{bid} já existe; use replace=True apenas se quiser substituir sua posição.")
        if not (0 <= col < CAM.width and 0 <= row < CAM.height):
            raise ValueError("Centro fora da fotografia.")
        xyz = plane_intersection(self.eop, self.ref, col, row, z=self.settings.inspection_z_m, mode="direct", lens=True)
        x,y = np.asarray(xyz).reshape(-1,3)[0,:2]
        inside = bool(self.zone.covers(Point(float(x), float(y))))
        if bid in set(existing.building_id.astype(str)) and replace:
            if not self._vertices(bid).empty:
                raise ValueError("A edificação já tem vértices; não substitua o centro sem revisar os pontos existentes.")
        data = dict(building_id=bid, ref_image=self.ref, col_ref_px=float(col), row_ref_px=float(row),
                    z_assumido_m=float(self.settings.inspection_z_m), x_aprox_m=float(x), y_aprox_m=float(y),
                    inside_triagem=inside, observacoes=notes)
        existing = existing.loc[~existing.building_id.astype(str).eq(bid)]
        _save_table(_combine(existing,pd.DataFrame([data])), self.candidate_file)
        if not inside:
            warnings.warn(f"{bid}: centro aproximado fora da zona de triagem.", stacklevel=2)
        return data

    def save_vertex(self, building_id, vertex_id, col, row, notes="", replace=False):
        bid, vid = str(building_id), str(vertex_id).upper()
        self._candidate(bid)
        if not (0 <= col < CAM.width and 0 <= row < CAM.height):
            raise ValueError("Vértice fora da fotografia.")
        data = self.vertices_df()
        mask = data.building_id.astype(str).eq(bid) & data.vertex_id.astype(str).eq(vid)
        if mask.any() and not replace:
            raise ValueError(f"{bid}-{vid} já existe; use replace=True para correção deliberada.")
        data = data.loc[~mask]
        row_data = dict(building_id=bid, vertex_id=vid, image=self.ref,
                        col_obs=float(col), row_obs=float(row), observacoes=notes)
        _save_table(_combine(data,pd.DataFrame([row_data])), self.vertex_file)
        return row_data

    def _init_visibility(self):
        data = self.visibility_df()
        keys = set(zip(data.building_id.astype(str), data.image.astype(str)))
        new = [dict(building_id=bid,image=i,status="pendente",observacoes="")
               for bid in self.candidates_df().building_id.astype(str)
               for i in IMAGE_IDS if (bid,i) not in keys]
        if new:
            data = _combine(data,pd.DataFrame(new))
            _save_table(data,self.visibility_file)
        return data

    def record_visibility(self, building_id, image_id, status, notes=""):
        bid=str(building_id)
        self._candidate(bid)
        if image_id not in IMAGE_IDS or status not in VALID_STATUSES:
            raise ValueError("Imagem ou status inválido.")
        data = self._init_visibility()
        sel = data.building_id.astype(str).eq(bid) & data.image.astype(str).eq(image_id)
        data.loc[sel,"status"] = status
        data.loc[sel,"observacoes"] = notes
        _save_table(data,self.visibility_file)

    def _center_in(self, building_id, image_id):
        p = self._candidate(building_id)
        xyz=np.array([[float(p.x_aprox_m),float(p.y_aprox_m),float(p.z_assumido_m)]])
        pixel,inside=ground_to_pixels(self.eop,image_id,xyz,mode="direct",lens=True)
        return np.asarray(pixel[0],float), bool(inside[0])

    def _vertex_epipolar_band(self, image_id, col, row, z_range=None, n=11):
        za,zb = self.settings.height_search_m if z_range is None else z_range
        zs=np.linspace(za,zb,n)
        projected=[]
        for z in zs:
            xyz=plane_intersection(self.eop,self.ref,float(col),float(row),z=z,mode="direct",lens=True)
            pixels,_=ground_to_pixels(self.eop,image_id,np.asarray(xyz).reshape(1,3),mode="direct",lens=True)
            projected.append(pixels[0])
        return np.asarray(projected)

    def show_eight_overviews(self):
        """Visualização diagnóstica; nunca confirma visibilidade."""
        fig,axes=plt.subplots(2,4,figsize=(16,8),layout="constrained")
        for ax,image_id in zip(axes.flat, IMAGE_IDS):
            if self.jpeg_paths[image_id] is None:
                ax.text(.5,.5,"JPEG ausente",transform=ax.transAxes,ha="center")
                ax.set_axis_off()
                continue
            ax.imshow(self._thumbnail(image_id),extent=(-.5,CAM.width-.5,CAM.height-.5,-.5),origin="upper")
            for polyline in self.zone_pixels(image_id):
                ax.plot(*polyline.T,color="#f4db52",lw=1.5)
            ax.set(xlim=(-.5,CAM.width-.5),ylim=(CAM.height-.5,-.5))
            ax.set_aspect("equal",adjustable="box")
            ax.set_title(image_id,fontsize=10)
            ax.tick_params(labelsize=7)
        fig.suptitle(f"Zona de triagem projetada · Z hipotético = {self.settings.inspection_z_m:g} m",fontsize=12)
        return fig

    def open_candidate_session(self, ids=None, notes="", skip_existing=True):
        """Uma janela, um clique por edificação; não sobrescreve resultados existentes."""
        if self.jpeg_paths[self.ref] is None:
            raise FileNotFoundError(f"JPEG de referência {self.ref} ausente.")
        ids = list(ids or [f"E{i:02d}" for i in range(1,self.settings.required_buildings+1)])
        old=set(self.candidates_df().building_id.astype(str))
        pending=[i for i in ids if i not in old] if skip_existing else ids
        if not pending:
            print("Todos os centros solicitados já estão cadastrados.")
            return None
        pixels=np.vstack(self.zone_pixels(self.ref))
        pad=200
        bounds=(pixels[:,0].min()-pad,pixels[:,1].min()-pad,pixels[:,0].max()+pad,pixels[:,1].max()+pad)
        fig,ax=plt.subplots(figsize=(11,8),layout="constrained")
        self._draw_crop(ax,self.ref,bounds)
        for line in self.zone_pixels(self.ref):
            ax.plot(*line.T,color="#ffdf55",lw=1.8)
        for p in self.candidates_df().itertuples():
            ax.scatter(float(p.col_ref_px),float(p.row_ref_px),s=24,c="#60d3cf",edgecolor="black",zorder=5)
            ax.text(float(p.col_ref_px)+8,float(p.row_ref_px),str(p.building_id),fontsize=9,color="white",weight="bold",bbox={"facecolor":"black","alpha":.45,"pad":1})
        state={"index":0}
        def label():
            if state["index"] < len(pending):
                ax.set_title(f"Clique no CENTRO de {pending[state['index']]} · {state['index']+1}/{len(pending)} · Esc finaliza")
            else:
                ax.set_title("Centros cadastrados! Feche a janela e prossiga para os vértices.")
        label()
        def click(event):
            if not _valid_click(event,ax) or state["index"]>=len(pending):
                return
            bid=pending[state["index"]]
            try:
                self.save_candidate(bid,event.xdata,event.ydata,notes,replace=(not skip_existing))
            except Exception as exc:
                print(f"Não foi possível cadastrar {bid}: {exc}")
                return
            ax.plot(event.xdata,event.ydata,"o",color="#63e2ce",ms=6,mec="black")
            ax.text(event.xdata+8,event.ydata,bid,color="white",fontsize=9,bbox={"facecolor":"black","alpha":.4,"pad":1})
            state["index"]+=1
            label()
            fig.canvas.draw_idle()
            if state["index"] == len(pending):
                fig.canvas.mpl_disconnect(cid)
        def key(event):
            if event.key == "escape":
                fig.canvas.mpl_disconnect(cid)
        cid=fig.canvas.mpl_connect("button_press_event",click)
        fig.canvas.mpl_connect("key_press_event",key)
        plt.show()
        return fig

    def open_vertices_session(self, building_id, n_vertices=None, radius=None):
        """Quatro ou mais vértices com cliques sequenciais na MESMA janela."""
        bid=str(building_id)
        p=self._candidate(bid)
        total=self.settings.vertices_per_building if n_vertices is None else int(n_vertices)
        if total < 3:
            raise ValueError("Informe pelo menos três vértices.")
        radius=self.settings.vertex_crop_radius_px if radius is None else int(radius)
        done=set(self._vertices(bid).vertex_id.astype(str))
        missing=[f"V{i:02d}" for i in range(1,total+1) if f"V{i:02d}" not in done]
        if not missing:
            print(f"{bid}: V01..V{total:02d} já estão marcados. Nada a repetir.")
            return None
        cx,cy = float(p.col_ref_px),float(p.row_ref_px)
        fig,ax=plt.subplots(figsize=(9,8),layout="constrained")
        self._draw_crop(ax,self.ref,(cx-radius,cy-radius,cx+radius,cy+radius))
        ax.plot(cx,cy,"+",color="#f9de64",ms=10,mew=1.5)
        for v in self._vertices(bid).itertuples():
            ax.plot(float(v.col_obs),float(v.row_obs),"o",color="#16ad8b",ms=5)
            ax.annotate(str(v.vertex_id),(float(v.col_obs),float(v.row_obs)),xytext=(6,-7),textcoords="offset points",color="white",fontsize=9,bbox={"facecolor":"black","alpha":.5,"pad":1})
        state={"index":0}
        def label():
            ax.set_title(f"{bid} — clique em {missing[state['index']]} · {state['index']+1}/{len(missing)} · Esc encerra" if state["index"]<len(missing) else f"{bid}: todos os vértices registrados")
        label()
        def click(event):
            if not _valid_click(event,ax) or state["index"]>=len(missing):
                return
            vid=missing[state["index"]]
            self.save_vertex(bid,vid,event.xdata,event.ydata)
            ax.plot(event.xdata,event.ydata,"o",color="#16ad8b",ms=5)
            ax.annotate(vid,(event.xdata,event.ydata),xytext=(6,-7),textcoords="offset points",color="white",fontsize=9,bbox={"facecolor":"black","alpha":.5,"pad":1})
            state["index"]+=1
            label()
            fig.canvas.draw_idle()
            if state["index"]==len(missing):
                fig.canvas.mpl_disconnect(cid)
        def key(event):
            if event.key=="escape":
                fig.canvas.mpl_disconnect(cid)
        cid=fig.canvas.mpl_connect("button_press_event",click)
        fig.canvas.mpl_connect("key_press_event",key)
        plt.show()
        return fig

    def open_visibility_reviewer(self, building_id, radius=None):
        """Uma grade de oito fotos. Clique em cada painel para alternar o estado.

        O clique é uma decisão HUMANA, não uma classificação automática.
        Ciclo: pendente → sim → duvida → nao → pendente.
        """
        bid=str(building_id)
        self._candidate(bid)
        radius=self.settings.search_crop_radius_px if radius is None else int(radius)
        self._init_visibility()
        states={str(r.image):str(r.status) for r in self.visibility_df().loc[lambda d:d.building_id.astype(str).eq(bid)].itertuples()}
        fig,axes=plt.subplots(2,4,figsize=(17,9),layout="constrained")
        axis_to_image={}
        headers={}
        for ax,image_id in zip(axes.flat,IMAGE_IDS):
            axis_to_image[ax]=image_id
            pixels,inside=self._center_in(bid,image_id)
            if self.jpeg_paths[image_id] is None or not inside:
                ax.text(.5,.5,"JPEG ausente" if self.jpeg_paths[image_id] is None else "Centro projetado fora",ha="center",transform=ax.transAxes)
                ax.axis("off")
                continue
            cx,cy=map(float,pixels)
            try:
                self._draw_crop(ax,image_id,(cx-radius,cy-radius,cx+radius,cy+radius))
                ax.plot(cx,cy,"+",color="#fce15b",mew=1.7,ms=11)
                ax.set(xlabel="",ylabel="")
                ax.tick_params(labelsize=6)
            except ValueError:
                ax.axis("off")
            headers[ax]=ax.set_title("",fontsize=10)
        def redraw_status(ax):
            status=states.get(axis_to_image[ax],"pendente")
            headers[ax].set_text(f"{axis_to_image[ax]} · {status.upper()}")
            headers[ax].set_color(VIEW_COLORS[status])
        for ax in headers: redraw_status(ax)
        fig.suptitle(f"{bid} · clique nos painéis para alternar status. 'sim' exige vértices identificáveis.",fontsize=11)
        def click(event):
            ax=event.inaxes
            if ax not in headers or not _valid_click(event,ax): return
            image_id=axis_to_image[ax]
            current=states.get(image_id,"pendente")
            new=VALID_STATUSES[(VALID_STATUSES.index(current)+1)%len(VALID_STATUSES)]
            states[image_id]=new
            self.record_visibility(bid,image_id,new)
            redraw_status(ax)
            fig.canvas.draw_idle()
        fig.canvas.mpl_connect("button_press_event",click)
        plt.show()
        return fig


    def open_vertices_workflow(self, ids=None, n_vertices=None, radius=None):
        """Uma única janela para todos os telhados; avança após o último vértice.

        Preserva vértices existentes e abre só os pontos que ainda faltam.
        Esc interrompe. Pode executar novamente para retomar.
        """
        cands=self.candidates_df()
        all_ids=list(cands.building_id.astype(str))
        target_ids=list(ids) if ids is not None else all_ids
        total=self.settings.vertices_per_building if n_vertices is None else int(n_vertices)
        radius=self.settings.vertex_crop_radius_px if radius is None else int(radius)
        pending=[]
        for bid in target_ids:
            if bid not in all_ids: continue
            known=set(self._vertices(bid).vertex_id.astype(str))
            for i in range(1,total+1):
                vid=f"V{i:02d}"
                if vid not in known: pending.append((bid,vid))
        if not pending:
            print("Vértices solicitados já estão registrados; nenhuma repetição necessária.")
            return None
        if self.jpeg_paths[self.ref] is None:
            raise FileNotFoundError(f"JPEG ausente: {self.ref}")
        fig,ax=plt.subplots(figsize=(9,8),layout="constrained")
        state={"idx":0,"current_bid":None}
        def draw():
            if state["idx"]>=len(pending):
                ax.set_title("Todos os vértices marcados. Execute a célula de resumo.")
                fig.canvas.mpl_disconnect(cid)
                fig.canvas.draw_idle()
                return
            bid,vid=pending[state["idx"]]
            if state["current_bid"]!=bid:
                state["current_bid"]=bid
                ax.clear()
                p=self._candidate(bid)
                cx,cy=float(p.col_ref_px),float(p.row_ref_px)
                self._draw_crop(ax,self.ref,(cx-radius,cy-radius,cx+radius,cy+radius))
                ax.plot(cx,cy,"+",color="#f9de64",ms=11,mew=1.5)
                for v in self._vertices(bid).itertuples():
                    x,y=float(v.col_obs),float(v.row_obs)
                    ax.plot(x,y,"o",color="#1bd1b1",ms=5)
                    ax.annotate(str(v.vertex_id),(x,y),xytext=(5,-8),textcoords="offset points",color="white",fontsize=9,bbox={"facecolor":"black","alpha":.55,"pad":1})
            ax.set_title(f"{bid} — {vid} · clique {state['idx']+1}/{len(pending)} · Esc interrompe")
            fig.canvas.draw_idle()
        def click(event):
            if not _valid_click(event,ax) or state["idx"]>=len(pending):return
            bid,vid=pending[state["idx"]]
            self.save_vertex(bid,vid,event.xdata,event.ydata)
            ax.plot(event.xdata,event.ydata,"o",color="#1bd1b1",ms=5)
            ax.annotate(vid,(event.xdata,event.ydata),xytext=(5,-8),textcoords="offset points",color="white",fontsize=9,bbox={"facecolor":"black","alpha":.55,"pad":1})
            state["idx"]+=1
            draw()
        def key(event):
            if event.key=="escape":fig.canvas.mpl_disconnect(cid)
        cid=fig.canvas.mpl_connect("button_press_event",click)
        fig.canvas.mpl_connect("key_press_event",key)
        draw()
        plt.show()
        return fig

    def open_visibility_workflow(self, ids=None, radius=None):
        """Uma janela de oito fotos que percorre todas as edificações.

        Clique em cada painel para alterar seu estado; n próxima edificação;
        p anterior; Esc encerra. A seleção não marca 'sim' automaticamente.
        """
        candidates=list(self.candidates_df().building_id.astype(str))
        ids=[bid for bid in (ids if ids is not None else candidates) if bid in candidates]
        if not ids:
            print("Cadastre os centros antes de avaliar a visibilidade.")
            return None
        radius=self.settings.search_crop_radius_px if radius is None else int(radius)
        self._init_visibility()
        fig,axes=plt.subplots(2,4,figsize=(17,9),layout="constrained")
        state={"idx":0,"headers":{},"axis_to_image":{},"statuses":{}}
        def draw():
            bid=ids[state["idx"]]
            rows=self.visibility_df().loc[lambda d:d.building_id.astype(str).eq(bid)]
            state["statuses"]={str(r.image):str(r.status) for r in rows.itertuples()}
            state["headers"]={}
            state["axis_to_image"]={}
            for ax,image_id in zip(axes.flat,IMAGE_IDS):
                ax.clear()
                state["axis_to_image"][ax]=image_id
                pt,inside=self._center_in(bid,image_id)
                if self.jpeg_paths[image_id] is None or not inside:
                    ax.text(.5,.5,"JPEG ausente" if self.jpeg_paths[image_id] is None else "Centro fora da foto",ha="center",transform=ax.transAxes)
                    ax.axis("off")
                else:
                    try:
                        self._draw_crop(ax,image_id,(pt[0]-radius,pt[1]-radius,pt[0]+radius,pt[1]+radius))
                        ax.plot(*pt,"+",color="#fce15b",ms=11,mew=1.7)
                        ax.set(xlabel="",ylabel="")
                        ax.tick_params(labelsize=6)
                    except ValueError:
                        ax.axis("off")
                state["headers"][ax]=ax.set_title("",fontsize=10)
                update_title(ax)
            fig.suptitle(f"{bid} ({state['idx']+1}/{len(ids)}) · clique: pendente → sim → dúvida → não · n: próximo · p: anterior",fontsize=11)
            fig.canvas.draw_idle()
        def update_title(ax):
            image_id=state["axis_to_image"][ax]
            status=state["statuses"].get(image_id,"pendente")
            state["headers"][ax].set_text(f"{image_id} · {status.upper()}")
            state["headers"][ax].set_color(VIEW_COLORS[status])
        def click(event):
            ax=event.inaxes
            if ax not in state["headers"] or not _valid_click(event,ax) or not ax.axison:return
            image_id=state["axis_to_image"][ax]
            current=state["statuses"].get(image_id,"pendente")
            new=VALID_STATUSES[(VALID_STATUSES.index(current)+1)%len(VALID_STATUSES)]
            bid=ids[state["idx"]]
            self.record_visibility(bid,image_id,new)
            state["statuses"][image_id]=new
            update_title(ax)
            fig.canvas.draw_idle()
        def key(event):
            if event.key=="n" and state["idx"]<len(ids)-1:
                state["idx"]+=1;draw()
            elif event.key=="p" and state["idx"]>0:
                state["idx"]-=1;draw()
            elif event.key=="escape":
                fig.canvas.mpl_disconnect(cid)
                fig.canvas.mpl_disconnect(kid)
        cid=fig.canvas.mpl_connect("button_press_event",click)
        kid=fig.canvas.mpl_connect("key_press_event",key)
        draw()
        plt.show()
        return fig

    def build_summary_and_plan(self):
        """Atualiza resumos e plano sem descartar medições já confirmadas.

        `approved` é somente elegibilidade visual PROVISÓRIA, nunca prova
        de correspondência epipolar.
        """
        cands=self.candidates_df()
        verts=self.vertices_df()
        vis=self._init_visibility()
        summary=[]
        for p in cands.itertuples():
            bid=str(p.building_id)
            v=verts.loc[verts.building_id.astype(str).eq(bid)]
            views=vis.loc[vis.building_id.astype(str).eq(bid)]
            yes=int(views.status.eq("sim").sum())
            pending=int(views.status.eq("pendente").sum())
            inside=str(p.inside_triagem).lower() in {"true","1"}
            n=int(v.vertex_id.nunique())
            summary.append(dict(building_id=bid,inside_triagem=inside,vertex_count=n,verified_images=yes,
                                pending_images=pending,approved=bool(inside and yes==len(IMAGE_IDS) and n>=3)))
        summary=pd.DataFrame(summary,columns=SUMMARY_COLUMNS)
        _save_table(summary,self.summary_file)
        approved=summary.loc[summary.approved].copy()
        _save_table(approved,self.approved_file)
        old=self.plan_df()
        # Respeita medidas existentes e as vincula ao candidato/vértice aprovado.
        expected={(str(v.building_id),str(v.vertex_id),image): v
                  for v in verts.itertuples() if str(v.building_id) in set(approved.building_id.astype(str))
                  for image in IMAGE_IDS}
        # Nunca elimina linhas já existentes: podem conter medições manuais valiosas.
        # O arquivo de resumo informa separadamente quais edifícios estão aprovados.
        keys=set(zip(old.building_id.astype(str),old.vertex_id.astype(str),old.image.astype(str)))
        rows=[]
        for key,v in expected.items():
            bid,vid,image=key
            if key in keys:
                continue
            source=image==self.ref
            rows.append(dict(building_id=bid,vertex_id=vid,image=image,
                             col_obs=float(v.col_obs) if source else np.nan,
                             row_obs=float(v.row_obs) if source else np.nan,
                             status="medido" if source else "pendente",observacoes=""))
        plan=_combine(old,pd.DataFrame(rows,columns=PLAN_COLUMNS))
        if not plan.empty:
            plan=plan.drop_duplicates(subset=["building_id","vertex_id","image"],keep="last")
            plan=plan.sort_values(["building_id","vertex_id","image"],ignore_index=True)
        _save_table(plan,self.plan_file)
        return summary,plan

    def suggest_correspondences(self, building_id, *, overwrite=False, crop_radius=580):
        """SIFT + homografia local e filtro epipolar (sugestões, não medições).

        Requer opencv-python com SIFT. Se faltarem características, registra
        `sem_proposta` e deixa o ponto para medição manual.
        """
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("Para correspondências assistidas: instale opencv-python (cv2).") from exc
        if not hasattr(cv2,"SIFT_create"):
            raise ImportError("Sua instalação OpenCV não oferece SIFT_create.")
        bid=str(building_id)
        anchor=self._candidate(bid)
        vertices=self._vertices(bid)
        if vertices.empty:
            raise ValueError("Marque os vértices de referência antes das sugestões.")
        if self.missing_jpegs:
            raise FileNotFoundError("Faltam JPEGs em data/raw/: "+", ".join(self.missing_jpegs))
        old=self.suggestions_df()
        if not overwrite and (old.building_id.astype(str)==bid).any():
            print("Sugestões já registradas; reutilizando. Use overwrite=True para recalcular.")
            return old.loc[old.building_id.astype(str).eq(bid)]
        radius=int(crop_radius)
        refcx,refcy=float(anchor.col_ref_px),float(anchor.row_ref_px)
        ref_image,ref_bounds=self._crop(self.ref,(refcx-radius,refcy-radius,refcx+radius,refcy+radius),grayscale=True)
        detector=cv2.SIFT_create(nfeatures=3600)
        key_ref,desc_ref=detector.detectAndCompute(ref_image,None)
        if desc_ref is None or len(key_ref)<8:
            warnings.warn("Sem características suficientes na imagem de referência.")
        matcher=cv2.BFMatcher(cv2.NORM_L2)
        rows=[]
        for image_id in IMAGE_IDS:
            if image_id==self.ref:
                continue
            key_target=desc_target=None
            H=None
            n_matches=0
            n_inliers=0
            rmse=float("nan")
            target_bounds=None
            if desc_ref is not None and len(key_ref)>=8:
                try:
                    za,zb=self.settings.height_search_m
                    center_bands=[]
                    for z in (za,zb,self.settings.inspection_z_m):
                        xyz=plane_intersection(self.eop,self.ref,refcx,refcy,z=z,mode="direct",lens=True)
                        pix,_=ground_to_pixels(self.eop,image_id,np.asarray(xyz).reshape(1,3),mode="direct",lens=True)
                        center_bands.append(pix[0])
                    center_bands=np.array(center_bands)
                    xmin,ymin=center_bands.min(axis=0)-radius
                    xmax,ymax=center_bands.max(axis=0)+radius
                    target_image,target_bounds=self._crop(image_id,(xmin,ymin,xmax,ymax),grayscale=True)
                    key_target,desc_target=detector.detectAndCompute(target_image,None)
                    if desc_target is not None and len(desc_target)>2:
                        pairs=matcher.knnMatch(desc_ref,desc_target,k=2)
                        good=[m for m,n in pairs if m.distance < .74*n.distance]
                        n_matches=len(good)
                        if len(good)>=8:
                            p1=np.asarray([key_ref[m.queryIdx].pt for m in good],np.float32)
                            p2=np.asarray([key_target[m.trainIdx].pt for m in good],np.float32)
                            H,mask=cv2.findHomography(p1,p2,cv2.RANSAC,4.0)
                            if H is not None and mask is not None:
                                inlier=mask.ravel().astype(bool)
                                n_inliers=int(inlier.sum())
                                if n_inliers>=4:
                                    transform=cv2.perspectiveTransform(p1[inlier,None,:],H)[:,0,:]
                                    rmse=float(np.sqrt(np.mean(np.sum((transform-p2[inlier])**2,axis=1))))
                except (ValueError,cv2.error) as exc:
                    warnings.warn(f"Correspondência {bid}/{image_id}: {exc}")
            for v in vertices.itertuples():
                col=row=epi=float("nan")
                status="sem_proposta"
                if H is not None and n_inliers>=self.settings.min_sift_inliers and target_bounds is not None:
                    pixel=np.asarray([[[float(v.col_obs)-ref_bounds[0],float(v.row_obs)-ref_bounds[1]]]],np.float32)
                    local=cv2.perspectiveTransform(pixel,H)[0,0]
                    col=float(local[0]+target_bounds[0])
                    row=float(local[1]+target_bounds[1])
                    band=self._vertex_epipolar_band(image_id,float(v.col_obs),float(v.row_obs))
                    epi=_line_distance((col,row),band)
                    if (np.isfinite([col,row,epi,rmse]).all() and
                        0<=col<CAM.width and 0<=row<CAM.height and
                        epi<=self.settings.max_epipolar_distance_px):
                        status="revisar"
                    else:
                        col=row=float("nan")
                        status="rejeitada_geometria"
                rows.append(dict(building_id=bid,vertex_id=str(v.vertex_id),image=image_id,
                                 col_suggested=col,row_suggested=row,epipolar_distance_px=epi,
                                 feature_matches=n_matches,inliers=n_inliers,reproj_rmse_px=rmse,
                                 method="SIFT + homografia local + banda epipolar",status=status))
        old=old.loc[~old.building_id.astype(str).eq(bid)]
        result=pd.DataFrame(rows,columns=SUGGESTION_COLUMNS)
        _save_table(_combine(old,result),self.suggestion_file)
        return result

    def record_confirmed_point(self, bid, vertex_id, image_id, col, row, notes="revisão visual"):
        """Só um humano deve chamar após verificar visualmente a correspondência."""
        if image_id not in IMAGE_IDS:
            raise ValueError("Imagem inválida.")
        if not (0 <= col < CAM.width and 0 <= row < CAM.height):
            raise ValueError("Observação fora do sensor.")
        summary,plan=self.build_summary_and_plan()
        sel=(plan.building_id.astype(str).eq(str(bid)) & plan.vertex_id.astype(str).eq(str(vertex_id)) & plan.image.astype(str).eq(image_id))
        if not sel.any():
            raise ValueError("O vértice não está no plano; conclua a aprovação visual da edificação antes.")
        plan.loc[sel,"col_obs"]=float(col)
        plan.loc[sel,"row_obs"]=float(row)
        plan.loc[sel,"status"]="medido_revisado"
        plan.loc[sel,"observacoes"]=notes
        _save_table(plan,self.plan_file)

    def open_match_review_session(self, building_id, image_ids=None, radius=None):
        """Compatibilidade: substitui a antiga janela isolada pelo painel seguro.

        Não existe mais o atalho de aceitação em lote `a`.
        """
        warnings.warn(
            "open_match_review_session foi substituído pelo revisor sequencial "
            "(sem aceitação em lote). Prefira open_sequential_match_reviewer().",
            DeprecationWarning, stacklevel=2
        )
        if radius is not None and int(radius) != self.settings.search_crop_radius_px:
            raise ValueError("Configure search_crop_radius_px em SelectionSettings para ajustar o recorte.")
        return self.open_sequential_match_reviewer(
            building_ids=[str(building_id)], image_ids=image_ids, resume=False
        )

    def open_sequential_match_reviewer(self, building_ids=None, image_ids=None, *, resume=True):
        """Abre UM revisor interativo de todas as fotos e edificações aprovadas.

        Os quatro comandos atuam apenas sobre o vértice selecionado. Um cursor
        persistente permite retomar a última foto após fechar o notebook.
        Requer ipywidgets + ipympl (%matplotlib widget) no VS Code/Jupyter.
        """
        reviewer = SequentialMatchReviewer(
            self, building_ids=building_ids, image_ids=image_ids, resume=resume
        )
        reviewer.show()
        return reviewer

    def export_outputs(self):
        """Figuras/publicação + tabelas + macros; execute APÓS as sessões interativas."""
        summary,plan=self.build_summary_and_plan()
        candidates=self.candidates_df()
        vertices=self.vertices_df()
        visibility=self._init_visibility()
        suggestions=self.suggestions_df()
        _save_table(visibility,self.processed_dir/"visibilidade_edificacoes.csv")
        # Figura vetorial da região, centros e anotações (sem declarar CRS inexistente).
        fig=Figure(figsize=(7.2,7),layout="constrained")
        ax=fig.subplots()
        for ring in _polygon_boundaries(self.zone):
            ax.plot(*ring.xy,lw=1.5,color="#1b8f8c")
        for row in candidates.itertuples():
            color="#0c987b" if str(row.inside_triagem).lower()=="true" else "#d24d46"
            x,y=float(row.x_aprox_m),float(row.y_aprox_m)
            ax.scatter(x,y,s=65,c=color,edgecolors="white",linewidths=.8,zorder=4)
            ax.annotate(str(row.building_id),(x,y),xytext=(6,5),textcoords="offset points",fontsize=10)
        ax.set(xlabel="Local X (m)",ylabel="Local Y (m)")
        ax.set_aspect("equal",adjustable="box")
        ax.grid(alpha=.2,lw=.6)
        ax.set_title("Building candidates within the geometric triage area",loc="left",fontsize=11)
        _save_figure(fig,self.figures_dir,"06-building-candidates")
        # Matriz de visibilidade; sem dados, não gerar matriz fictícia.
        if not candidates.empty:
            ids=list(candidates.building_id.astype(str))
            statuses={"pendente":0,"sim":1,"duvida":2,"nao":3}
            arr=np.zeros((len(ids),len(IMAGE_IDS)),dtype=int)
            for yi,bid in enumerate(ids):
                for xi,image_id in enumerate(IMAGE_IDS):
                    cell=visibility.loc[visibility.building_id.astype(str).eq(bid)&visibility.image.astype(str).eq(image_id)]
                    if not cell.empty:
                        arr[yi,xi]=statuses.get(str(cell.iloc[0].status),0)
            fig=Figure(figsize=(9,max(2.8,.6*len(ids)+1.6)),layout="constrained")
            ax=fig.subplots()
            cmap=ListedColormap([VIEW_COLORS[s] for s in VALID_STATUSES])
            ax.imshow(arr,cmap=cmap,vmin=-.5,vmax=3.5,aspect="auto")
            ax.set_xticks(np.arange(len(IMAGE_IDS)), IMAGE_IDS,fontsize=9)
            ax.set_yticks(np.arange(len(ids)),ids,fontsize=9)
            ax.set_xticks(np.arange(-.5,len(IMAGE_IDS),1),minor=True)
            ax.set_yticks(np.arange(-.5,len(ids),1),minor=True)
            ax.grid(which="minor",color="white",lw=1.5)
            ax.tick_params(which="minor",length=0)
            for yi in range(len(ids)):
                for xi in range(len(IMAGE_IDS)):
                    ax.text(xi,yi,["·","✓","?","×"][arr[yi,xi]],ha="center",va="center",fontsize=12,color="white",weight="bold")
            ax.set_title("Visual inspection of roof visibility",loc="left",fontsize=11)
            _save_figure(fig,self.figures_dir,"06-roof-visibility")
        # Anotações nos recortes da foto de referência (raster+híbrido).
        if self.jpeg_paths[self.ref] is not None:
            for p in candidates.itertuples():
                bid=str(p.building_id)
                v=self._vertices(bid)
                if v.empty: continue
                cx,cy=float(p.col_ref_px),float(p.row_ref_px)
                radius=self.settings.vertex_crop_radius_px
                fig=Figure(figsize=(6.2,6.0),layout="constrained")
                ax=fig.subplots()
                self._draw_crop(ax,self.ref,(cx-radius,cy-radius,cx+radius,cy+radius))
                for point in v.itertuples():
                    x,y=float(point.col_obs),float(point.row_obs)
                    ax.plot(x,y,"o",color="#1ed1ab",markeredgecolor="black",ms=5)
                    ax.annotate(str(point.vertex_id),(x,y),xytext=(5,5),textcoords="offset points",fontsize=9,color="white",bbox={"facecolor":"black","alpha":.6,"pad":1})
                ax.set_title(f"{bid} — reference image {self.ref}",fontsize=10)
                _save_figure(fig,self.figures_dir,f"06-roof-{bid.lower()}-vertices")
        macros={
            "selection_target_buildings": self.settings.required_buildings,
            "selection_candidate_count": len(candidates),
            "selection_approved_count": int(summary.approved.sum()) if len(summary) else 0,
            "selection_vertex_count": len(vertices),
            "selection_photo_count": len(IMAGE_IDS),
            "selection_confirmed_view_count": int(visibility.status.eq("sim").sum()),
            "selection_pending_view_count": int(visibility.status.eq("pendente").sum()),
            "selection_assumed_z_m": self.settings.inspection_z_m,
            "selection_required_vertices": 3,
            "selection_suggested_match_count": int(suggestions.status.eq("revisar").sum()),
            "selection_confirmed_measurement_count": int(plan.status.astype(str).isin(("medido","medido_revisado")).sum()) if not plan.empty else 0,
            "selection_user_rejected_match_count": int(suggestions.status.eq("rejeitada_usuario").sum()),
            "selection_user_accepted_match_count": int(suggestions.status.eq("aceita_usuario").sum()),
            "selection_user_corrected_match_count": int(suggestions.status.eq("corrigida_usuario").sum()),
        }
        # Exclui macros antigas desta etapa para evitar valores obsoletos se a configuração mudar.
        for name,value in macros.items():
            with redirect_stdout(io.StringIO()):
                save_variable_as_tex(name,value,self.variables_dir/f"06_{name}.tex",rebuild=False)
        build_variables_tex(self.variables_dir,self.root/"paper"/"variables_all.tex")
        settings=asdict(self.settings)
        settings["geometric_convention"]="direct"
        settings["calibration"]="lens correction enabled"
        settings["selection_does_not_determine_roof_elevation"]=True
        (self.processed_dir/"configuracao.json").write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding="utf8")
        return summary,plan


class SequentialMatchReviewer:
    """Controlador da revisão sequencial, separado da interface gráfica.

    A persistência é imediata: observações em plano_medicoes_vertices.csv,
    decisões sobre sugestões em propostas_correspondencia.csv e a vista atual
    em estado_revisor_sequencial.json. Não converte propostas em medições por si só.
    """

    CONFIRMED = frozenset(("medido", "medido_revisado"))

    def __init__(self, selection, building_ids=None, image_ids=None, *, resume=True):
        self.selection = selection
        summary, _ = selection.build_summary_and_plan()
        approved = list(summary.loc[summary.approved, "building_id"].astype(str))
        wanted = approved if building_ids is None else list(map(str, building_ids))
        missing = [bid for bid in wanted if bid not in approved]
        if missing:
            raise ValueError(f"Edificações não aprovadas: {', '.join(missing)}")
        if len(set(wanted)) != len(wanted):
            raise ValueError("Há edificações duplicadas na fila.")
        photos = [i for i in (IMAGE_IDS if image_ids is None else image_ids) if i != selection.ref]
        if len(set(photos)) != len(photos) or any(i not in IMAGE_IDS for i in photos):
            raise ValueError("IDs de fotografias inválidos ou duplicados.")
        self.slots = [(bid, photo) for bid in wanted for photo in photos]
        if not self.slots:
            raise ValueError("Nenhuma combinação edificação/fotografia para revisar.")
        self.cursor_file = selection.processed_dir / "estado_revisor_sequencial.json"
        self.index = 0
        self.finished = False
        self.selected = None
        self.correct_mode = False
        self.widget = None
        self.figure = None
        self.axes = None
        self._click_id = None
        self._rendering = False
        self._message = "Selecione um vértice e confira a posição sugerida."
        if resume and self.cursor_file.exists():
            try:
                cursor = json.loads(self.cursor_file.read_text(encoding="utf8"))
                slot = (cursor.get("building_id"), cursor.get("image"))
                if slot in self.slots:
                    self.index = self.slots.index(slot)
                    self.finished = bool(cursor.get("finished", False))
            except (OSError, json.JSONDecodeError, AttributeError):
                warnings.warn("Cursor de revisão inválido: iniciando na primeira vista.")
        self._select_first_actionable()
        self._save_cursor()

    @property
    def slot(self):
        return self.slots[self.index]

    @property
    def vertex_ids(self):
        return sorted(self.selection._vertices(self.slot[0]).vertex_id.astype(str).unique())

    def _save_cursor(self):
        bid, image = self.slot
        self.cursor_file.parent.mkdir(parents=True, exist_ok=True)
        self.cursor_file.write_text(json.dumps({
            "building_id": bid, "image": image,
            "finished": self.finished,
            "current_position": self.index + 1,
            "total_positions": len(self.slots),
        }, ensure_ascii=False, indent=2), encoding="utf8")

    def _plan_entry(self, vid):
        bid, image = self.slot
        plan = self.selection.plan_df()
        item = plan.loc[
            plan.building_id.astype(str).eq(bid)
            & plan.vertex_id.astype(str).eq(str(vid))
            & plan.image.astype(str).eq(image)
        ]
        if item.empty:
            raise KeyError(f"{bid}/{vid}/{image} não consta no plano.")
        return item.iloc[0]

    def _suggestion_entry(self, vid):
        bid, image = self.slot
        proposals = self.selection.suggestions_df()
        item = proposals.loc[
            proposals.building_id.astype(str).eq(bid)
            & proposals.vertex_id.astype(str).eq(str(vid))
            & proposals.image.astype(str).eq(image)
        ]
        return None if item.empty else item.iloc[-1]

    def status(self, vid):
        observation = self._plan_entry(vid)
        if str(observation.status) in self.CONFIRMED and np.isfinite([observation.col_obs, observation.row_obs]).all():
            return "confirmado"
        proposal = self._suggestion_entry(vid)
        if proposal is None:
            return "sem proposta"
        return {
            "revisar": "proposta",
            "rejeitada_usuario": "rejeitada",
            "rejeitada_geometria": "incompatível",
            "sem_proposta": "sem proposta",
        }.get(str(proposal.status), str(proposal.status))

    def _select_first_actionable(self):
        vids = self.vertex_ids
        actionable = [v for v in vids if self.status(v) == "proposta"]
        other = [v for v in vids if self.status(v) in ("incompatível", "sem proposta")]
        self.selected = (actionable or other or vids or [None])[0]

    def _select_next_actionable(self):
        vids = self.vertex_ids
        if self.selected not in vids:
            self._select_first_actionable()
            return
        start = vids.index(self.selected)
        for step in range(1, len(vids) + 1):
            candidate = vids[(start + step) % len(vids)]
            if self.status(candidate) == "proposta":
                self.selected = candidate
                return
        # Permanecer no mesmo vértice se não houver novas propostas.

    def _change_proposal_status(self, vid, status):
        bid, image = self.slot
        table = self.selection.suggestions_df()
        mask = (table.building_id.astype(str).eq(bid)
                & table.vertex_id.astype(str).eq(str(vid))
                & table.image.astype(str).eq(image))
        if mask.any():
            table.loc[mask, "status"] = status
            _save_table(table, self.selection.suggestion_file)

    def accept(self, vid=None):
        """Confirma APENAS a proposta do vértice selecionado."""
        vid = str(self.selected if vid is None else vid)
        if vid not in self.vertex_ids:
            raise ValueError("Selecione um vértice válido.")
        if self.status(vid) == "confirmado":
            raise ValueError("Este vértice já está confirmado. Use Corrigir para alterá-lo.")
        row = self._suggestion_entry(vid)
        if row is None or str(row.status) != "revisar":
            raise ValueError("Este vértice não possui proposta válida para aceitar; use Corrigir.")
        x, y = float(row.col_suggested), float(row.row_suggested)
        if not (np.isfinite([x, y]).all() and 0 <= x < CAM.width and 0 <= y < CAM.height):
            raise ValueError("A proposta tem coordenadas inválidas.")
        bid, image = self.slot
        self.selection.record_confirmed_point(
            bid, vid, image, x, y, notes="Proposta SIFT/epipolar aceita após conferência visual"
        )
        self._change_proposal_status(vid, "aceita_usuario")
        self.correct_mode = False
        self._message = f"{bid}/{image}/{vid}: proposta confirmada e salva."
        self._select_next_actionable()
        self._save_cursor()

    def reject(self, vid=None):
        """Rejeita uma sugestão SEM inventar medição ou alterar medições existentes."""
        vid = str(self.selected if vid is None else vid)
        if vid not in self.vertex_ids:
            raise ValueError("Selecione um vértice válido.")
        if self.status(vid) == "confirmado":
            raise ValueError("Existe medição confirmada; use Corrigir se a posição estiver errada.")
        row = self._suggestion_entry(vid)
        if row is None or str(row.status) != "revisar":
            raise ValueError("Não há sugestão pendente para rejeitar.")
        self._change_proposal_status(vid, "rejeitada_usuario")
        self.correct_mode = False
        bid, image = self.slot
        self._message = f"{bid}/{image}/{vid}: sugestão rejeitada; medição continua pendente."
        self._select_next_actionable()
        self._save_cursor()

    def correct(self, col, row, vid=None):
        """Grava uma medição HUMANA, inclusive quando não existia proposta."""
        vid = str(self.selected if vid is None else vid)
        if vid not in self.vertex_ids:
            raise ValueError("Selecione um vértice válido.")
        x, y = float(col), float(row)
        if not (np.isfinite([x, y]).all() and 0 <= x < CAM.width and 0 <= y < CAM.height):
            raise ValueError("Clique fora da área do sensor.")
        bid, image = self.slot
        self.selection.record_confirmed_point(
            bid, vid, image, x, y, notes="Vértice medido/corrigido manualmente na revisão sequencial"
        )
        self._change_proposal_status(vid, "corrigida_usuario")
        self.correct_mode = False
        self._message = f"{bid}/{image}/{vid}: coordenada corrigida e salva."
        self._select_next_actionable()
        self._save_cursor()

    def next(self):
        self.correct_mode = False
        if self.index < len(self.slots) - 1:
            self.index += 1
            self.finished = False
            self._select_first_actionable()
            self._message = "Próxima fotografia carregada; nenhuma proposta foi aceita automaticamente."
        else:
            self.finished = True
            self._message = "Fim da fila. Revise os dados e execute a exportação."
        self._save_cursor()

    def previous(self):
        self.correct_mode = False
        was_finished = self.finished
        self.finished = False
        if not was_finished:
            self.index = max(0, self.index - 1)
        self._select_first_actionable()
        self._message = "Vista anterior carregada."
        self._save_cursor()

    def progress(self):
        plan = self.selection.plan_df()
        selected = set(self.slots)
        subset = plan.loc[
            [ (str(b), str(i)) in selected for b, i in zip(plan.building_id, plan.image)]
        ]
        confirmed = int(subset.status.astype(str).isin(self.CONFIRMED).sum())
        proposals = self.selection.suggestions_df()
        subset_p = proposals.loc[
            [ (str(b), str(i)) in selected for b, i in zip(proposals.building_id, proposals.image)]
        ]
        rejected = int(subset_p.status.astype(str).eq("rejeitada_usuario").sum())
        return {"confirmed": confirmed, "target": len(subset), "rejected": rejected,
                "position": self.index + 1, "photos": len(self.slots)}

    def show(self):
        """Monta o painel único no Jupyter, sem exibir várias figuras."""
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as exc:
            raise ImportError("Instale ipywidgets e ipympl no ambiente do notebook.") from exc

        if self.widget is not None:
            display(self.widget)
            return self.widget
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(9.5, 7), layout="constrained")
        if not isinstance(fig.canvas, widgets.Widget):
            plt.close(fig)
            raise RuntimeError("Ative %matplotlib widget antes de abrir o revisor (ipympl).")
        self.figure, self.axes = fig, ax
        if hasattr(fig.canvas, "toolbar_visible"):
            fig.canvas.toolbar_visible = "fade-in-fade-out"
        self._info = widgets.HTML()
        self._message_widget = widgets.HTML()
        self._vertex = widgets.Dropdown(description="Vértice:", layout=widgets.Layout(width="360px"))
        self._vertex.observe(self._on_select, names="value")
        self._accept_button = widgets.Button(description="Aceitar", button_style="success", icon="check")
        self._reject_button = widgets.Button(description="Rejeitar", button_style="danger", icon="times")
        self._correct_button = widgets.Button(description="Corrigir", button_style="warning", icon="pencil")
        self._next_button = widgets.Button(description="Avançar", button_style="primary", icon="arrow-right")
        self._prev_button = widgets.Button(description="Voltar", icon="arrow-left")
        self._accept_button.on_click(lambda _: self._do(self.accept))
        self._reject_button.on_click(lambda _: self._do(self.reject))
        self._correct_button.on_click(lambda _: self._toggle_correct())
        self._next_button.on_click(lambda _: self._do(self.next))
        self._prev_button.on_click(lambda _: self._do(self.previous))
        help_text = widgets.HTML(
            "<small><b>Operação:</b> selecione V01–V04. Aceitar registra apenas o vértice selecionado. "
            "Rejeitar descarta a <i>sugestão</i> (não a foto). Corrigir habilita um clique no canto real. "
            "Avançar não confirma pontos pendentes. Verde = medido; laranja = sugestão; "
            "vermelho = rejeitada; amarelo = faixa geométrica hipotética.</small>"
        )
        buttons = widgets.HBox([
            self._accept_button, self._reject_button,
            self._correct_button, self._prev_button, self._next_button
        ])
        self.widget = widgets.VBox([
            self._info, help_text, self._vertex, buttons, self._message_widget, fig.canvas
        ])
        self._click_id = fig.canvas.mpl_connect("button_press_event", self._on_click)
        self._render()
        display(self.widget)
        return self.widget

    def _on_select(self, change):
        if self._rendering or change["new"] is None:
            return
        self.selected = str(change["new"])
        self.correct_mode = False
        self._message = f"{self.selected} selecionado. Confira a marcação antes de aceitar."
        self._render()

    def _do(self, fn):
        try:
            fn()
        except (ValueError, KeyError, OSError) as exc:
            self._message = f"Ação não realizada: {exc}"
        self._render()

    def _toggle_correct(self):
        self.correct_mode = not self.correct_mode
        self._message = (
            f"Clique na posição REAL do {self.selected} dentro do recorte."
            if self.correct_mode else "Correção cancelada."
        )
        self._render()

    def _on_click(self, event):
        if not self.correct_mode or not _valid_click(event, self.axes):
            return
        self._do(lambda: self.correct(event.xdata, event.ydata))

    def _render(self):
        if self.widget is None:
            return
        from html import escape
        self._rendering = True
        try:
            bid, image_id = self.slot
            n = self.progress()
            self._info.value = (
                f"<b>{escape(bid)} · {escape(image_id)}</b> &nbsp; "
                f"vista <b>{n['position']}/{n['photos']}</b> &nbsp; | &nbsp; "
                f"medidas adicionais <b>{n['confirmed']}/{n['target']}</b> &nbsp; | &nbsp; "
                f"sugestões rejeitadas <b>{n['rejected']}</b>"
            )
            options = [(f"{v} — {self.status(v)}", v) for v in self.vertex_ids]
            self._vertex.options = options
            if self.selected not in self.vertex_ids:
                self._select_first_actionable()
            self._vertex.value = self.selected
            state = self.status(self.selected) if self.selected else ""
            self._accept_button.disabled = bool(self.finished or state != "proposta")
            self._reject_button.disabled = bool(self.finished or state != "proposta")
            self._correct_button.disabled = bool(self.finished or self.selection.jpeg_paths.get(image_id) is None)
            self._next_button.description = "Concluir" if self.index == len(self.slots)-1 else "Avançar"
            self._next_button.disabled = self.finished
            self._prev_button.disabled = self.index == 0 and not self.finished
            msg = escape(self._message)
            suffix = " <b>(modo correção: clique na imagem)</b>" if self.correct_mode else ""
            self._message_widget.value = f"<small>{msg}{suffix}</small>"
            self._draw_current()
        finally:
            self._rendering = False

    def _draw_current(self):
        ax = self.axes
        ax.clear()
        bid, image_id = self.slot
        if self.finished:
            ax.axis("off")
            n = self.progress()
            ax.text(.5,.5, f"Fim da fila de revisão\n{n['confirmed']} medições confirmadas\n"
                    "Execute a exportação do notebook 06.", ha="center", va="center",
                    transform=ax.transAxes, fontsize=14)
            self.figure.canvas.draw_idle()
            return
        s = self.selection
        verts = s._vertices(bid)
        proposal = s.suggestions_df()
        proposal = proposal.loc[proposal.building_id.astype(str).eq(bid)
                                & proposal.image.astype(str).eq(image_id)]
        plan = s.plan_df()
        plan = plan.loc[plan.building_id.astype(str).eq(bid)
                        & plan.image.astype(str).eq(image_id)
                        & plan.status.astype(str).isin(self.CONFIRMED)]
        coords = []
        try:
            anchor, _ = s._center_in(bid, image_id)
            coords.append(np.asarray(anchor,float))
        except (ValueError, KeyError):
            anchor = None
        for p in proposal.itertuples():
            xy = np.array([p.col_suggested, p.row_suggested], dtype=float)
            if np.isfinite(xy).all():
                coords.append(xy)
        for p in plan.itertuples():
            xy = np.array([p.col_obs, p.row_obs], dtype=float)
            if np.isfinite(xy).all():
                coords.append(xy)
        coords = [pt for pt in coords if np.isfinite(pt).all()]
        if coords:
            center = np.nanmean(np.vstack(coords), axis=0)
        else:
            center = np.array([CAM.width/2,CAM.height/2],float)
        radius = int(s.settings.search_crop_radius_px)
        try:
            s._draw_crop(ax,image_id,(
                center[0]-radius,center[1]-radius,
                center[0]+radius,center[1]+radius
            ))
        except (ValueError, FileNotFoundError) as exc:
            ax.text(.5,.5,f"Imagem indisponível: {exc}",ha="center",va="center",transform=ax.transAxes)
        if anchor is not None and np.isfinite(anchor).all():
            ax.plot(anchor[0],anchor[1],"+",color="#e7ce4f",ms=12,mew=1.5)
        for v in verts.itertuples():
            try:
                band = s._vertex_epipolar_band(image_id,float(v.col_obs),float(v.row_obs))
                ax.plot(band[:,0],band[:,1],color="#e7ce4f",ls="--",lw=1,alpha=.8)
            except ValueError:
                pass
        confirmed_ids = set(plan.vertex_id.astype(str))
        for v in proposal.itertuples():
            vid = str(v.vertex_id)
            if vid in confirmed_ids:
                continue
            xy = np.array([v.col_suggested,v.row_suggested],float)
            if not np.isfinite(xy).all():
                continue
            color = "#e04848" if str(v.status) == "rejeitada_usuario" else "#ffb149"
            marker = "x"
            ax.scatter(xy[0],xy[1],s=78 if vid==self.selected else 55,
                       color=color,marker=marker,linewidths=1.8,zorder=7)
            ax.annotate(vid,(xy[0],xy[1]),xytext=(5,-14),textcoords="offset points",
                        color="white",fontsize=9,bbox={"facecolor":"black","alpha":.7})
        for v in plan.itertuples():
            x,y = float(v.col_obs),float(v.row_obs)
            ax.scatter(x,y,s=80 if str(v.vertex_id)==self.selected else 55,
                       color="#1bb999",marker="o",edgecolor="white",zorder=8)
            ax.annotate(str(v.vertex_id),(x,y),xytext=(5,5),textcoords="offset points",
                        color="white",fontsize=9,bbox={"facecolor":"black","alpha":.65})
        if self.correct_mode:
            ax.set_title(f"{bid}/{image_id} · CLIQUE no {self.selected} para medir/corrigir",fontsize=11)
        else:
            ax.set_title(f"{bid}/{image_id} · {self.selected}: {self.status(self.selected)}",fontsize=11)
        self.figure.canvas.draw_idle()
