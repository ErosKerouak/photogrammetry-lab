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
from functools import lru_cache
import io
import json
import warnings

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from shapely import wkt
from shapely.geometry import Point

from fotogrametria import CAM, IMAGE_IDS, ground_to_pixels, load_eop, orientation, pixel_rays, plane_intersection
from dados_selecao import (
    CONFIRMED, KEY, PLAN_COLUMNS, SUGGESTION_COLUMNS, VERTEX_COLUMNS, ReviewLog,
    archive_legacy, contour_error, load_vertices, proposal_signature, read_csv, save_json,
    save_table as _save_table, sensor_point,
)
from prontidao_intersecao import SIGMA_OBSERVACAO_PX, ray_diagnostics
from latex_utils import save_variable_as_tex
from build_variables_tex import build_variables_tex

CANDIDATE_COLUMNS = ["building_id", "ref_image", "col_ref_px", "row_ref_px", "z_assumido_m", "x_aprox_m", "y_aprox_m", "inside_triagem", "observacoes"]
VISIBILITY_COLUMNS = ["building_id", "image", "status", "observacoes"]
SUMMARY_COLUMNS = ["building_id", "inside_triagem", "vertex_count", "verified_images", "pending_images", "approved", "contorno_concluido", "diagnostico_contorno"]
VALID_STATUSES = ("pendente", "sim", "duvida", "nao")
_ACTIVE_SESSION = None
VIEW_COLORS = {"pendente": "#7a8492", "sim": "#0b8b67", "duvida": "#cf9224", "nao": "#c84b48"}


def find_repository_root(start=None):
    p = (Path.cwd() if start is None else Path(start)).resolve()
    for folder in (p, *p.parents):
        if all((folder / sub).is_dir() for sub in ("code", "data", "paper")):
            return folder
    raise FileNotFoundError("Não encontrei a raiz: esperados code/, data/ e paper/.")


def _combine(old, new):
    """Concatena sem coerções/avisos gerados por DataFrames vazios."""
    if old.empty:
        return new.copy()
    if new.empty:
        return old.copy()
    return pd.concat([old,new],ignore_index=True)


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
    left, right = seg[:-1], seg[1:]
    valid = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    a, b = left[valid], right[valid]
    v = b - a
    den = np.sum(v * v, axis=1)
    if not len(den) or den.max() <= 1e-14:
        return float("nan")
    t = np.clip(np.sum((pt - a) * v, axis=1) / np.maximum(den, 1e-14), 0, 1)
    closest = a + t[:, None] * v
    return float(np.linalg.norm(closest - pt, axis=1).min())


@dataclass(frozen=True)
class SelectionSettings:
    reference_image: str = "I_357"
    inspection_z_m: float = 10.0
    required_buildings: int = 5
    vertex_crop_radius_px: int = 360
    search_crop_radius_px: int = 560
    thumbnail_max_px: int = 950
    height_search_m: tuple[float, float] = (0.0, 20.0)
    min_sift_inliers: int = 8
    max_epipolar_distance_px: float = 20.0
    min_intersection_angle_deg: float = 1.0

    def validate(self, eop):
        if self.reference_image not in IMAGE_IDS:
            raise ValueError("Imagem de referência inválida.")
        if self.required_buildings < 1:
            raise ValueError("É necessária ao menos uma edificação.")
        if self.vertex_crop_radius_px < 20 or self.search_crop_radius_px < 30:
            raise ValueError("Raios de recorte inválidos.")
        if self.thumbnail_max_px < 50:
            raise ValueError("Tamanho de thumbnail inválido.")
        a, b = self.height_search_m
        if not all(np.isfinite([a,b,self.inspection_z_m])) or not a < b:
            raise ValueError("Intervalo de cotas inválido.")
        if max(b, self.inspection_z_m) >= float(eop.Z0.min()):
            raise ValueError("Cotas hipotéticas precisam estar abaixo das câmeras.")
        if self.min_sift_inliers < 4 or not np.isfinite(self.max_epipolar_distance_px) or self.max_epipolar_distance_px <= 0:
            raise ValueError("Critérios de correspondência inválidos.")
        if not 0 < self.min_intersection_angle_deg <= 90:
            raise ValueError("A abertura mínima dos raios deve estar entre 0° e 90°.")


class SelecaoEdificacoes:
    """Gerencia seleção, persistência e sugestões de correspondência de telhados."""

    def __init__(self, root=None, settings=None):
        self.root = find_repository_root(root)
        self.settings = settings or SelectionSettings()
        self.raw_dir = self.root / "data" / "raw"
        self.eop = load_eop(self.raw_dir)
        if not np.isfinite(self.eop.to_numpy(float)).all():
            raise ValueError("Os parâmetros de orientação exterior devem ser finitos.")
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
        self.review_log = ReviewLog(self.processed_dir / "historico_revisao.json")
        self.confirmed_file = self.processed_dir / "observacoes_confirmadas.csv"
        self.readiness_file = self.results_dir / "prontidao_intersecao.csv"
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
        return self._all_vertices().loc[lambda table: table.ativo.astype(bool)].reset_index(drop=True)

    def _all_vertices(self):
        vertices = load_vertices(self.vertex_file)
        if not vertices.image.eq(self.ref).all():
            raise ValueError("A imagem de referência configurada diverge dos vértices já gravados.")
        return vertices

    def visibility_df(self):
        return read_csv(self.visibility_file, VISIBILITY_COLUMNS)

    def _raw_suggestions(self):
        return read_csv(self.suggestion_file, SUGGESTION_COLUMNS)

    def _ensure_migrated(self):
        if self.review_log.path.exists():
            return
        vertices = self._all_vertices()
        legacy = read_csv(self.plan_file, PLAN_COLUMNS)
        if legacy.duplicated(KEY).any():
            raise ValueError("Chaves duplicadas no plano legado; revise o CSV antes de migrar.")
        anchors = {(v.building_id, v.vertex_id): v for v in vertices.itertuples()}
        original = self._raw_suggestions()
        if original.duplicated(KEY).any():
            raise ValueError("Chaves duplicadas no CSV de propostas legado.")
        automatic = original.copy()
        for i, proposal in automatic.iterrows():
            anchor = anchors.get((proposal.building_id, proposal.vertex_id))
            if anchor is not None and pd.isna(proposal.col_ref) and pd.isna(proposal.row_ref):
                automatic.loc[i, ["col_ref", "row_ref"]] = [anchor.col_obs, anchor.row_obs]

        proposals = {tuple(r[k] for k in KEY): r for r in automatic.to_dict("records")}
        events = []
        for row in legacy.to_dict("records"):
            key = tuple(row[k] for k in KEY)
            anchor = anchors.get(key[:2])
            confirmed = row["status"] in CONFIRMED
            if confirmed and not sensor_point(row["col_obs"], row["row_obs"]):
                raise ValueError(f"Coordenada confirmada inválida no plano legado: {key}.")
            if key[2] == self.ref and anchor is not None:
                if confirmed and not np.allclose(
                    (row["col_obs"], row["row_obs"]), (anchor.col_obs, anchor.row_obs), atol=1e-8, rtol=0
                ):
                    raise ValueError(f"Medições de referência divergentes para {key}; confira os dois CSVs antes de migrar.")
                # A coordenada de referência é mantida na tabela de vértices.
                if row["status"] == "medido" and not row["observacoes"] and not row["origem"]:
                    continue
            elif not confirmed and row["status"] == "pendente" and not row["observacoes"]:
                continue
            proposal = proposals.get(key, {})
            notes = str(row["observacoes"]).lower()
            origin = row["origem"]
            if confirmed and not origin:
                if key[2] == self.ref:
                    origin = "referencia"
                elif proposal.get("status") == "aceita_usuario" or "proposta sift/epipolar aceita" in notes:
                    origin = "proposta_aceita"
                elif proposal.get("status") == "corrigida_usuario" or "manualmente" in notes:
                    origin = "manual"
                else:
                    origin = "medicao_legada"
            events.append({
                **{k: row[k] for k in KEY}, "status": row["status"], "origem": origin,
                "observacoes": row["observacoes"], "acao": "legado",
                "col_obs": float(row["col_obs"]) if pd.notna(row["col_obs"]) else None,
                "row_obs": float(row["row_obs"]) if pd.notna(row["row_obs"]) else None,
            })
        baseline = ReviewLog.current(events)
        for key, proposal in proposals.items():
            if proposal["status"] == "rejeitada_usuario" and all(
                pd.notna(proposal[k]) for k in ("col_suggested", "row_suggested", "col_ref", "row_ref")
            ):
                if key in baseline and baseline[key]["status"] in CONFIRMED:
                    continue
                events.append({
                    **dict(zip(KEY, key)), "status": "pendente", "origem": "", "acao": "rejeitar",
                    "col_obs": None, "row_obs": None, "observacoes": "", "proposta": proposal_signature(proposal),
                })
        backup = self.processed_dir / "backups" / "legado_06"
        for path in (self.plan_file, self.suggestion_file):
            archive_legacy(path, backup)
        if not automatic.equals(original):
            _save_table(automatic, self.suggestion_file)
        self.review_log.save(events)

    def _decisions(self):
        self._ensure_migrated()
        return ReviewLog.current(self.review_log.load())

    def suggestions_df(self):
        decisions = self._decisions()
        vertices = self.vertices_df()
        proposals = self._raw_suggestions()
        anchors = vertices[KEY[:2] + ["col_obs", "row_obs"]]
        proposals = proposals.merge(anchors, on=KEY[:2], how="inner")
        stale = proposals.col_ref.ne(proposals.col_obs) | proposals.row_ref.ne(proposals.row_obs)
        proposals.loc[stale, "status"] = "desatualizada"
        proposals.loc[stale, ["col_suggested", "row_suggested"]] = np.nan
        # As decisões pertencem à observação ou à proposta exata rejeitada.
        for i, row in proposals.loc[~stale].iterrows():
            decision = decisions.get(tuple(row[k] for k in KEY))
            has_position = sensor_point(row.col_suggested, row.row_suggested)
            if row["status"] in {"aceita_usuario", "rejeitada_usuario", "corrigida_usuario"}:
                proposals.at[i, "status"] = "revisar" if has_position else "sem_proposta"
            elif row["status"] == "revisar" and not has_position:
                proposals.at[i, "status"] = "rejeitada_geometria"
            if not decision or not has_position:
                continue
            same_proposal = decision.get("proposta") == proposal_signature(row)
            if decision["acao"] == "rejeitar" and same_proposal:
                proposals.at[i, "status"] = "rejeitada_usuario"
            elif decision["origem"] == "proposta_aceita" and (same_proposal or (
                decision["acao"] == "legado"
                and (decision["col_obs"], decision["row_obs"]) == (row.col_suggested, row.row_suggested)
            )):
                proposals.at[i, "status"] = "aceita_usuario"
            elif decision["origem"] == "manual":
                proposals.at[i, "status"] = "corrigida_usuario"
        return proposals[SUGGESTION_COLUMNS]

    def plan_df(self):
        decisions = self._decisions()
        rows = []
        for vertex in self.vertices_df().itertuples():
            for image in IMAGE_IDS:
                bid, vid = str(vertex.building_id), str(vertex.vertex_id)
                key = (bid, vid, image)
                record = dict(
                    building_id=bid, vertex_id=vid, image=image, col_obs=np.nan, row_obs=np.nan,
                    status="pendente", observacoes="", origem="",
                )
                decision = decisions.get(key, {})
                if image == self.ref:
                    record.update(
                        col_obs=vertex.col_obs, row_obs=vertex.row_obs, status=decision["status"] if decision.get("status") in CONFIRMED else "medido",
                        origem=decision.get("origem") or "referencia",
                        observacoes=vertex.observacoes or decision.get("observacoes", ""),
                    )
                elif decision:
                    record.update({k: decision[k] for k in ("col_obs", "row_obs", "status", "observacoes", "origem")})
                rows.append(record)
        return pd.DataFrame.from_records(rows, columns=PLAN_COLUMNS)

    def confirmed_observations(self, plan=None):
        plan = self.plan_df() if plan is None else plan
        confirmed = plan.loc[plan.status.isin(CONFIRMED)].copy()
        if any(not sensor_point(r.col_obs, r.row_obs) for r in confirmed.itertuples()):
            raise ValueError("Há coordenadas confirmadas fora do sensor.")
        return confirmed.reset_index(drop=True)

    def intersection_diagnostics(self, confirmed=None):
        confirmed = self.confirmed_observations() if confirmed is None else confirmed
        return ray_diagnostics(self.eop, self.vertices_df(), confirmed, self.settings.min_intersection_angle_deg)

    def _sync_observation_exports(self):
        plan = self.plan_df()
        confirmed = self.confirmed_observations(plan)
        diagnostics = self.intersection_diagnostics(confirmed)
        _save_table(plan, self.plan_file)
        _save_table(confirmed, self.confirmed_file)
        _save_table(diagnostics, self.readiness_file)
        return plan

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

    @lru_cache(maxsize=8)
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

    def reference_bounds(self, bid, radius=None):
        candidate = self._candidate(bid)
        cx, cy = candidate.col_ref_px, candidate.row_ref_px
        radius = self.settings.vertex_crop_radius_px if radius is None else radius
        vertices = self._vertices(bid)
        if vertices.empty:
            return (cx-radius, cy-radius, cx+radius, cy+radius)
        return (min(cx-radius, vertices.col_obs.min()-25), min(cy-radius, vertices.row_obs.min()-25),
                max(cx+radius, vertices.col_obs.max()+25), max(cy+radius, vertices.row_obs.max()+25))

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

    def save_vertex(self, building_id, vertex_id, col, row, notes=None, replace=False, *, after=None):
        bid, vid = str(building_id), str(vertex_id).upper()
        self._candidate(bid)
        if not sensor_point(col, row):
            raise ValueError("Vértice fora da fotografia.")
        if not vid.startswith("V") or not vid[1:].isdigit() or len(vid) < 3:
            raise ValueError("Use um identificador como V01.")
        self._ensure_migrated()
        data = self._all_vertices()
        mask = data.building_id.eq(bid) & data.vertex_id.eq(vid)
        active = self._vertices(bid)
        if mask.any() and (not replace or vid not in set(active.vertex_id)):
            raise ValueError(f"{bid}-{vid} já foi atribuído.")
        if replace and not mask.any():
            raise ValueError(f"{bid}-{vid} ainda não existe.")
        others = active.loc[active.vertex_id.ne(vid)]
        if ((others.col_obs == col) & (others.row_obs == row)).any():
            raise ValueError("Já existe um vértice nessas coordenadas.")
        # IDs identificam cantos físicos. Uma correção de pixel mantém a identidade.
        if mask.any():
            old = data.loc[mask].iloc[0]
            data.loc[mask, ["col_obs", "row_obs"]] = [float(col), float(row)]
            if notes is not None:
                data.loc[mask, "observacoes"] = notes
            if (col, row) != (old.col_obs, old.row_obs):
                data.loc[data.building_id.eq(bid), "contorno_concluido"] = False
        else:
            order = list(active.vertex_id)
            if after is not None and after not in order:
                raise ValueError(f"Vértice de inserção inválido: {after}.")
            index = order.index(after) + 1 if after is not None else len(order)
            order.insert(index, vid)
            record = dict(building_id=bid, vertex_id=vid, image=self.ref, col_obs=float(col),
                          row_obs=float(row), observacoes=notes or "", ordem=0,
                          ativo=True, contorno_concluido=False)
            data = _combine(data, pd.DataFrame([record], columns=VERTEX_COLUMNS))
            self._assign_order(data, bid, order)
        _save_table(data, self.vertex_file)
        self._sync_observation_exports()
        return self._vertices(bid).loc[lambda table: table.vertex_id.eq(vid)].iloc[0].to_dict()

    def add_vertex(self, building_id, col, row, *, after=None):
        bid = str(building_id)
        data = self._all_vertices()
        reserved = data.loc[data.building_id.eq(bid), "vertex_id"]
        next_id = max((int(vid[1:]) for vid in reserved), default=0) + 1
        return self.save_vertex(bid, f"V{next_id:02d}", col, row, after=after)

    @staticmethod
    def _assign_order(data, bid, order):
        building = data.building_id.eq(bid)
        active = building & data.ativo.astype(bool)
        ranks = {vid: i for i, vid in enumerate(order, 1)}
        data.loc[active, "ordem"] = data.loc[active, "vertex_id"].map(ranks)
        data.loc[building, "contorno_concluido"] = False

    def reorder_vertices(self, building_id, order):
        bid = str(building_id)
        vertices = self._vertices(bid)
        original = list(vertices.vertex_id)
        if not original or len(order) != len(original) or set(order) != set(original):
            raise ValueError("Informe cada vértice ativo exatamente uma vez.")
        if list(order) == original:
            return
        self._ensure_migrated()
        data = self._all_vertices()
        self._assign_order(data, bid, order)
        _save_table(data, self.vertex_file)
        self._sync_observation_exports()

    def delete_vertex(self, building_id, vertex_id):
        bid, vid = str(building_id), str(vertex_id)
        self._ensure_migrated()
        data = self._all_vertices()
        mask = data.building_id.eq(bid) & data.vertex_id.eq(vid) & data.ativo.astype(bool)
        if not mask.any():
            raise ValueError("Selecione um vértice ativo.")
        data.loc[mask, "ativo"] = False
        remaining = list(self._vertices(bid).loc[lambda table: table.vertex_id.ne(vid), "vertex_id"])
        self._assign_order(data, bid, remaining)
        _save_table(data, self.vertex_file)
        self._sync_observation_exports()

    def finish_contour(self, building_id):
        bid = str(building_id)
        error = contour_error(self._vertices(bid))
        if error:
            raise ValueError(error)
        self._ensure_migrated()
        data = self._all_vertices()
        data.loc[data.building_id.eq(bid) & data.ativo.astype(bool), "contorno_concluido"] = True
        _save_table(data, self.vertex_file)
        self._sync_observation_exports()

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
        za, zb = self.settings.height_search_m if z_range is None else z_range
        center, _ = orientation(self.eop, self.ref)
        target, rotation = orientation(self.eop, image_id)
        ray = pixel_rays(self.eop, self.ref, col, row)
        band = np.full((n, 2), np.nan)
        if abs(ray[2]) < 1e-12:
            return band
        distance = (np.linspace(za, zb, n) - center[2]) / ray[2]
        xyz = center + distance[:, None] * ray
        depth = (xyz - target) @ rotation[2]
        forward = (distance > 0) & (depth < -1e-12)
        # Pontos fora do quadro ainda definem a trajetória que pode cruzar o sensor.
        if forward.any():
            band[forward], _ = ground_to_pixels(self.eop, image_id, xyz[forward])
        return band

    @staticmethod
    def close_session():
        global _ACTIVE_SESSION
        session, _ACTIVE_SESSION = _ACTIVE_SESSION, None
        if isinstance(session, Figure):
            plt.close(session)
        elif session is not None:
            session.close()

    @staticmethod
    def _set_session(session):
        global _ACTIVE_SESSION
        _ACTIVE_SESSION = session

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
        self.close_session()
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
        self._set_session(fig)
        plt.show()
        return fig

    def open_vertices_session(self, building_id, radius=None):
        return self.open_vertices_workflow([str(building_id)], radius=radius)

    def open_visibility_reviewer(self, building_id, radius=None):
        self._candidate(str(building_id))
        return self.open_visibility_workflow([str(building_id)], radius=radius)

    def open_vertices_workflow(self, ids=None, radius=None):
        from interface_contornos import ContourEditor

        self.close_session()
        editor = ContourEditor(self, ids, radius)
        editor.show()
        self._set_session(editor)
        return editor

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
        self.close_session()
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
        self._set_session(fig)
        plt.show()
        return fig

    def build_summary_and_plan(self):
        cands = self.candidates_df()
        vis = self._init_visibility()
        summary = []
        for p in cands.itertuples():
            bid = str(p.building_id)
            vertices = self._vertices(bid)
            views = vis.loc[vis.building_id.eq(bid)]
            yes = int(views.status.eq("sim").sum())
            pending = int(views.status.eq("pendente").sum())
            inside = str(p.inside_triagem).lower() in {"true", "1"}
            error = contour_error(vertices)
            closed = bool(not error and vertices.contorno_concluido.all())
            summary.append(dict(
                building_id=bid, inside_triagem=inside, vertex_count=len(vertices), verified_images=yes,
                pending_images=pending, approved=bool(inside and yes == len(IMAGE_IDS) and not error),
                contorno_concluido=closed, diagnostico_contorno=error or ("concluído" if closed else "aguarda conclusão"),
            ))
        summary = pd.DataFrame(summary, columns=SUMMARY_COLUMNS)
        _save_table(summary, self.summary_file)
        _save_table(summary.loc[summary.approved.astype(bool)], self.approved_file)
        plan = self._sync_observation_exports()
        settings = {
            **asdict(self.settings),
            "geometric_convention": "direct",
            "calibration": "lens correction enabled",
            "selection_does_not_determine_roof_elevation": True,
            "nominal_measurement_sigma_px": SIGMA_OBSERVACAO_PX,
        }
        save_json(settings, self.processed_dir / "configuracao.json")
        return summary, plan

    def suggest_correspondences(self, building_id, *, overwrite=False, crop_radius=580):
        """SIFT + homografia local e filtro epipolar (sugestões, não medições).

        Requer opencv-python com SIFT. Se faltarem características, registra
        `sem_proposta` e deixa o ponto para medição manual.
        """
        bid = str(building_id)
        anchor = self._candidate(bid)
        vertices = self._vertices(bid)
        if vertices.empty:
            raise ValueError("Marque os vértices de referência antes das sugestões.")
        self._ensure_migrated()
        old = self._raw_suggestions()
        current = self.suggestions_df().loc[lambda table: table.building_id.eq(bid)]
        usable = set(zip(current.loc[current.status.ne("desatualizada"), "vertex_id"],
                         current.loc[current.status.ne("desatualizada"), "image"]))
        photos = [image for image in IMAGE_IDS if image != self.ref and self.jpeg_paths[image] is not None]
        pending = {
            image: [v for v in vertices.itertuples() if overwrite or (v.vertex_id, image) not in usable]
            for image in photos
        }
        if not any(pending.values()):
            return current
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("Para correspondências assistidas, instale OpenCV com SIFT.") from exc
        if not hasattr(cv2, "SIFT_create"):
            raise ImportError("Sua instalação OpenCV não oferece SIFT_create.")
        radius = int(crop_radius)
        if radius < 30:
            raise ValueError("O raio do recorte SIFT deve ser de ao menos 30 pixels.")
        refcx, refcy = float(anchor.col_ref_px), float(anchor.row_ref_px)
        left = min(refcx - radius, vertices.col_obs.min() - 20)
        top = min(refcy - radius, vertices.row_obs.min() - 20)
        right = max(refcx + radius, vertices.col_obs.max() + 20)
        bottom = max(refcy + radius, vertices.row_obs.max() + 20)
        ref_image, ref_bounds = self._crop(self.ref, (left, top, right, bottom), grayscale=True)
        detector=cv2.SIFT_create(nfeatures=3600)
        key_ref,desc_ref=detector.detectAndCompute(ref_image,None)
        if desc_ref is None or len(key_ref)<8:
            warnings.warn("Sem características suficientes na imagem de referência.")
        matcher=cv2.BFMatcher(cv2.NORM_L2)
        rows=[]
        for image_id, requested in pending.items():
            if not requested:
                continue
            H=None
            n_matches=0
            n_inliers=0
            rmse=float("nan")
            target_bounds=None
            if desc_ref is not None and len(key_ref)>=8:
                try:
                    center_band = self._vertex_epipolar_band(image_id, refcx, refcy)
                    center_band = center_band[np.isfinite(center_band).all(axis=1)]
                    corner_bands = np.vstack([
                        self._vertex_epipolar_band(image_id, v.col_obs, v.row_obs) for v in requested
                    ])
                    corner_bands = corner_bands[np.isfinite(corner_bands).all(axis=1)]
                    if not len(center_band) and not len(corner_bands):
                        raise ValueError("Nenhuma posição prevista à frente da câmera.")
                    anchor_band = center_band if len(center_band) else corner_bands
                    low = anchor_band.min(axis=0) - radius
                    high = anchor_band.max(axis=0) + radius
                    if len(corner_bands):
                        low = np.minimum(low, corner_bands.min(axis=0) - 20)
                        high = np.maximum(high, corner_bands.max(axis=0) + 20)
                    xmin, ymin = low
                    xmax, ymax = high
                    target_image,target_bounds=self._crop(image_id,(xmin,ymin,xmax,ymax),grayscale=True)
                    key_target,desc_target=detector.detectAndCompute(target_image,None)
                    if desc_target is not None and len(desc_target)>2:
                        pairs=matcher.knnMatch(desc_ref,desc_target,k=2)
                        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .74 * pair[1].distance]
                        n_matches=len(good)
                        if len(good)>=8:
                            p1=np.asarray([key_ref[m.queryIdx].pt for m in good],np.float32)
                            p2=np.asarray([key_target[m.trainIdx].pt for m in good],np.float32)
                            H,mask=cv2.findHomography(p1,p2,cv2.RANSAC,4.0)
                            if H is not None and mask is not None and np.isfinite(H).all() and np.linalg.matrix_rank(H) == 3:
                                inlier=mask.ravel().astype(bool)
                                n_inliers=int(inlier.sum())
                                if n_inliers>=4:
                                    transform=cv2.perspectiveTransform(p1[inlier,None,:],H)[:,0,:]
                                    rmse=float(np.sqrt(np.mean(np.sum((transform-p2[inlier])**2,axis=1))))
                except (ValueError,cv2.error) as exc:
                    warnings.warn(f"Correspondência {bid}/{image_id}: {exc}")
            for v in requested:
                col=row=epi=float("nan")
                status="sem_proposta"
                if H is not None and n_inliers>=self.settings.min_sift_inliers and target_bounds is not None:
                    xy = np.array([v.col_obs - ref_bounds[0], v.row_obs - ref_bounds[1], 1.0])
                    mapped = H @ xy
                    with np.errstate(invalid="ignore", divide="ignore"):
                        col, row = mapped[:2] / mapped[2] + target_bounds[:2]
                    if np.isfinite([col, row]).all():
                        band = self._vertex_epipolar_band(image_id, v.col_obs, v.row_obs)
                        epi = _line_distance((col, row), band)
                    in_crop = target_bounds[0] <= col < target_bounds[2] and target_bounds[1] <= row < target_bounds[3]
                    if (in_crop and sensor_point(col, row) and np.isfinite([epi, rmse]).all()
                            and epi <= self.settings.max_epipolar_distance_px):
                        status = "revisar"
                    else:
                        col = row = float("nan")
                        status = "rejeitada_geometria"
                rows.append(dict(building_id=bid, vertex_id=str(v.vertex_id), image=image_id,
                                 col_suggested=col, row_suggested=row, epipolar_distance_px=epi,
                                 feature_matches=n_matches, inliers=n_inliers, reproj_rmse_px=rmse,
                                 method="SIFT + homografia local + banda epipolar", status=status,
                                 col_ref=v.col_obs, row_ref=v.row_obs))
        result = pd.DataFrame.from_records(rows, columns=SUGGESTION_COLUMNS)
        replaced = pd.MultiIndex.from_frame(old[KEY]).isin(pd.MultiIndex.from_frame(result[KEY]))
        if replaced.any():
            path = self.processed_dir / "propostas_anteriores.csv"
            history = read_csv(path, SUGGESTION_COLUMNS)
            versions = _combine(history, old.loc[replaced]).drop_duplicates(ignore_index=True)
            _save_table(versions, path)
        _save_table(_combine(old.loc[~replaced], result), self.suggestion_file)
        return self.suggestions_df().loc[lambda table: table.building_id.eq(bid)]

    def record_confirmed_point(self, bid, vertex_id, image_id, col, row, notes="revisão visual", *,
                               replace=False, proposal=None):
        """Grava uma coordenada confirmada explicitamente por inspeção visual."""
        self._validate_review_key(bid, vertex_id, image_id)
        if not sensor_point(col, row):
            raise ValueError("Observação fora do sensor.")
        previous = self._decisions().get((bid, vertex_id, image_id), {})
        if previous.get("status") in CONFIRMED and not replace:
            raise ValueError("Este vértice já está confirmado. Use Corrigir para alterá-lo.")
        event = dict(
            building_id=bid, vertex_id=vertex_id, image=image_id,
            col_obs=float(col), row_obs=float(row), status="medido_revisado", observacoes=notes,
            origem="manual" if proposal is None else "proposta_aceita",
            acao="corrigir" if proposal is None else "aceitar",
            proposta=None if proposal is None else proposal_signature(proposal),
        )
        self.review_log.save([*self.review_log.load(), event])
        self._sync_observation_exports()

    def _validate_review_key(self, bid, vid, image):
        if image not in IMAGE_IDS or image == self.ref:
            raise ValueError("Use uma fotografia adicional; corrija a referência no editor de contornos.")
        if vid not in set(self._vertices(bid).vertex_id):
            raise ValueError("O vértice não está ativo no plano.")
        self._ensure_migrated()

    def reject_suggestion(self, bid, vid, image, proposal):
        self._validate_review_key(bid, vid, image)
        existing = self._decisions().get((bid, vid, image), {})
        if existing.get("status") in CONFIRMED:
            raise ValueError("Já existe medição confirmada.")
        event = dict(
            building_id=bid, vertex_id=vid, image=image, col_obs=None, row_obs=None,
            status="pendente", observacoes=existing.get("observacoes", ""), origem="",
            acao="rejeitar", proposta=proposal_signature(proposal),
        )
        self.review_log.save([*self.review_log.load(), event])

    def undo_review(self, bid, vid, image):
        self._validate_review_key(bid, vid, image)
        entries = self.review_log.load()
        for i in range(len(entries) - 1, -1, -1):
            entry = entries[i]
            if tuple(entry[k] for k in KEY) == (bid, vid, image):
                if entry["acao"] == "legado":
                    break
                self.review_log.save(entries[:i] + entries[i+1:])
                self._sync_observation_exports()
                return
        raise ValueError("Não há decisão da revisão para desfazer neste vértice.")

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
        self.close_session()
        reviewer = SequentialMatchReviewer(
            self, building_ids=building_ids, image_ids=image_ids, resume=resume
        )
        reviewer.show()
        self._set_session(reviewer)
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
                fig=Figure(figsize=(6.2,6.0),layout="constrained")
                ax=fig.subplots()
                self._draw_crop(ax, self.ref, self.reference_bounds(bid))
                xy = v[["col_obs", "row_obs"]].to_numpy()
                if v.contorno_concluido.all() and not contour_error(v):
                    xy = np.vstack((xy, xy[0]))
                ax.plot(*xy.T, color="#1ed1ab", lw=1.3)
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
            "selection_user_accepted_match_count": int(plan.origem.eq("proposta_aceita").sum()),
            "selection_user_corrected_match_count": int(plan.origem.eq("manual").sum()),
            "selection_measurement_plan_count": len(plan),
            "selection_completed_contour_count": int(summary.contorno_concluido.sum()),
        }
        for name,value in macros.items():
            with redirect_stdout(io.StringIO()):
                save_variable_as_tex(name,value,self.variables_dir/f"06_{name}.tex",rebuild=False)
        build_variables_tex(self.variables_dir,self.root/"paper"/"variables_all.tex")
        return summary,plan


class SequentialMatchReviewer:
    """Controlador persistente da fila de edificações e fotografias adicionais."""

    CONFIRMED = CONFIRMED

    def __init__(self, selection, building_ids=None, image_ids=None, *, resume=True):
        self.selection = selection
        _, plan = selection.build_summary_and_plan()
        available = list(plan.building_id.unique())
        wanted = available if building_ids is None else list(map(str, building_ids))
        if len(set(wanted)) != len(wanted) or not set(wanted).issubset(available):
            raise ValueError("Escolha edificações distintas com vértices ativos.")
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
        self._rendering = False
        self._message = "Confira o mesmo canto nas duas fotografias."
        if resume and self.cursor_file.exists():
            try:
                cursor = json.loads(self.cursor_file.read_text(encoding="utf8"))
                slot = (cursor.get("building_id"), cursor.get("image"))
                if slot in self.slots:
                    self.index = self.slots.index(slot)
                    self.finished = bool(cursor.get("finished", False))
                    self.selected = cursor.get("vertex_id")
            except (OSError, json.JSONDecodeError, AttributeError):
                warnings.warn("Cursor de revisão inválido: iniciando na primeira vista.")
        if self.selected not in self.vertex_ids:
            self._select_first_actionable()
        self._save_cursor()

    @property
    def slot(self):
        return self.slots[self.index]

    @property
    def vertex_ids(self):
        return list(self.selection._vertices(self.slot[0]).vertex_id)

    def _save_cursor(self):
        bid, image = self.slot
        save_json(dict(building_id=bid, image=image, vertex_id=self.selected, finished=self.finished,
                       current_position=self.index + 1, total_positions=len(self.slots)), self.cursor_file)

    def _current_rows(self):
        bid, image = self.slot
        selection = self.selection
        plan = selection.plan_df().loc[lambda d: d.building_id.eq(bid) & d.image.eq(image)]
        suggestions = selection.suggestions_df().loc[lambda d: d.building_id.eq(bid) & d.image.eq(image)]
        return plan.set_index("vertex_id"), suggestions.set_index("vertex_id")

    @staticmethod
    def _vertex_status(vid, plan, proposals):
        if plan.at[vid, "status"] in CONFIRMED:
            return "confirmado"
        if vid not in proposals.index:
            return "sem proposta"
        return {
            "revisar": "proposta",
            "rejeitada_usuario": "rejeitada",
            "rejeitada_geometria": "incompatível",
            "desatualizada": "desatualizada",
            "sem_proposta": "sem proposta",
        }.get(proposals.at[vid, "status"], "sem proposta")

    def status(self, vid):
        return self._vertex_status(vid, *self._current_rows())

    def _select_first_actionable(self):
        plan, proposals = self._current_rows()
        states = {vid: self._vertex_status(vid, plan, proposals) for vid in plan.index}
        self.selected = next((vid for vid, state in states.items() if state == "proposta"), None)
        if self.selected is None:
            self.selected = next((vid for vid, state in states.items() if state != "confirmado"), plan.index[0])

    def select(self, vid):
        if vid not in self.vertex_ids:
            raise ValueError("Selecione um vértice válido.")
        self.selected = vid
        self.correct_mode = False
        self._save_cursor()

    def _checked_vertex(self, vid):
        vid = self.selected if vid is None else str(vid)
        if self.finished:
            raise ValueError("Use Voltar para retomar a revisão.")
        if vid not in self.vertex_ids:
            raise ValueError("Selecione um vértice válido.")
        return vid

    def _after_action(self, vid, message):
        self.correct_mode = False
        self._message = f"{self.slot[0]}/{self.slot[1]}/{vid} · {message}"
        plan, proposals = self._current_rows()
        ids = list(plan.index)
        i = ids.index(vid) + 1
        self.selected = next(
            (v for v in ids[i:] + ids[:i] if self._vertex_status(v, plan, proposals) == "proposta"), vid
        )
        self._save_cursor()

    def _pending_proposal(self, vid):
        plan, proposals = self._current_rows()
        if self._vertex_status(vid, plan, proposals) != "proposta":
            raise ValueError("Selecione uma proposta pendente ou use Corrigir.")
        return proposals.loc[vid]

    def accept(self, vid=None):
        vid = self._checked_vertex(vid)
        proposal = self._pending_proposal(vid)
        bid, image = self.slot
        self.selection.record_confirmed_point(
            bid, vid, image, proposal.col_suggested, proposal.row_suggested,
            notes="Proposta SIFT/epipolar aceita após conferência visual", proposal=proposal,
        )
        self._after_action(vid, "proposta confirmada e salva.")

    def reject(self, vid=None):
        vid = self._checked_vertex(vid)
        proposal = self._pending_proposal(vid)
        self.selection.reject_suggestion(self.slot[0], vid, self.slot[1], proposal)
        self._after_action(vid, "proposta rejeitada.")

    def correct(self, col, row, vid=None):
        vid = self._checked_vertex(vid)
        bid, image = self.slot
        self.selection.record_confirmed_point(
            bid, vid, image, col, row, notes="Vértice medido manualmente na revisão sequencial", replace=True,
        )
        self._after_action(vid, "medição manual salva.")

    def undo(self, vid=None):
        vid = self._checked_vertex(vid)
        self.selection.undo_review(self.slot[0], vid, self.slot[1])
        self.select(vid)
        self._message = f"Última decisão de {vid} desfeita."

    def next(self):
        self.correct_mode = False
        if self.index < len(self.slots) - 1:
            self.index += 1
            self._select_first_actionable()
            self._message = "Próxima vista."
        else:
            self.finished = True
            self._message = "Fim da fila. Use Voltar para continuar a revisão."
        self._save_cursor()

    def previous(self):
        self.correct_mode = False
        if not self.finished:
            self.index = max(0, self.index - 1)
        self.finished = False
        self._select_first_actionable()
        self._message = "Vista anterior carregada."
        self._save_cursor()

    def progress(self):
        plan = self.selection.plan_df()
        suggestions = self.selection.suggestions_df()
        slots = pd.MultiIndex.from_tuples(self.slots)
        plan = plan.loc[pd.MultiIndex.from_frame(plan[["building_id", "image"]]).isin(slots)]
        suggestions = suggestions.loc[pd.MultiIndex.from_frame(suggestions[["building_id", "image"]]).isin(slots)]
        return dict(confirmed=int(plan.status.isin(CONFIRMED).sum()), target=len(plan),
                    rejected=int(suggestions.status.eq("rejeitada_usuario").sum()),
                    position=self.index + 1, photos=len(self.slots))

    def show(self):
        from interface_contornos import widget_figure
        from IPython.display import display
        import ipywidgets as widgets

        self.figure, (self.reference_axes, self.axes) = widget_figure(columns=2)
        self._info = widgets.HTML()
        self._message_widget = widgets.HTML()
        self._vertex = widgets.Dropdown(description="Vértice", layout=widgets.Layout(width="260px"))
        self._vertex.observe(self._on_select, names="value")
        self._accept_button = widgets.Button(description="Aceitar", button_style="success")
        self._reject_button = widgets.Button(description="Rejeitar", button_style="danger")
        self._correct_button = widgets.Button(description="Corrigir", button_style="warning")
        self._undo_button = widgets.Button(description="Desfazer vértice")
        self._next_button = widgets.Button(description="Avançar", button_style="primary")
        self._prev_button = widgets.Button(description="Voltar")
        close = widgets.Button(description="Fechar")
        self._wider_crop = widgets.ToggleButton(description="Ampliar área")
        self._wider_crop.observe(lambda _: self._render(), names="value")
        for button, fn in (
            (self._accept_button, self.accept), (self._reject_button, self.reject),
            (self._correct_button, self._toggle_correct), (self._undo_button, self.undo),
            (self._next_button, self.next), (self._prev_button, self.previous),
        ):
            button.on_click(lambda _, action=fn: self._do(action))
        close.on_click(lambda _: self.selection.close_session())
        help_text = widgets.HTML(
            "<small>● verde: medição confirmada · × laranja: proposta · × vermelho: rejeição · "
            "amarelo: geometria prevista para cotas hipotéticas.</small>"
        )
        self.widget = widgets.VBox([
            self._info, help_text,
            widgets.HBox([self._vertex, self._accept_button, self._reject_button, self._correct_button],
                         layout=widgets.Layout(flex_flow="row wrap")),
            widgets.HBox([self._undo_button, self._prev_button, self._next_button, self._wider_crop, close],
                         layout=widgets.Layout(flex_flow="row wrap")),
            self._message_widget, self.figure.canvas,
        ])
        self._click_id = self.figure.canvas.mpl_connect("button_press_event", self._on_click)
        self._render()
        display(self.widget)

    def close(self):
        if self.widget is not None:
            self.figure.canvas.mpl_disconnect(self._click_id)
            plt.close(self.figure)
            self.widget.close()
            self.widget = None

    def _on_select(self, change):
        if not self._rendering and change["new"] is not None:
            self._do(lambda: self.select(str(change["new"])))

    def _do(self, fn):
        try:
            fn()
        except (ValueError, KeyError, OSError) as exc:
            self._message = f"Ação não realizada: {exc}"
        self._render()

    def _toggle_correct(self):
        self.correct_mode = not self.correct_mode
        self._message = (
            f"Clique no canto {self.selected} na fotografia à direita."
            if self.correct_mode else "Correção cancelada."
        )

    def _on_click(self, event):
        if self.correct_mode and self._target_available and _valid_click(event, self.axes):
            self._do(lambda: self.correct(event.xdata, event.ydata))

    def _render(self):
        from html import escape

        self._rendering = True
        try:
            bid, image = self.slot
            progress = self.progress()
            self._info.value = (
                f"<b>{escape(bid)} · {escape(image)}</b> · vista {progress['position']}/{progress['photos']} · "
                f"medições adicionais {progress['confirmed']}/{progress['target']}"
            )
            plan, proposals = self._current_rows()
            options = [(f"{vid} — {self._vertex_status(vid, plan, proposals)}", vid) for vid in plan.index]
            self._vertex.options = options
            self._vertex.value = self.selected
            self._draw_current(plan, proposals)
            has_proposal = self._vertex_status(self.selected, plan, proposals) == "proposta"
            self._accept_button.disabled = self.finished or not has_proposal or not self._target_available
            self._reject_button.disabled = self.finished or not has_proposal
            self._correct_button.disabled = self.finished or not self._target_available
            event = self.selection._decisions().get((bid, self.selected, image), {})
            self._undo_button.disabled = self.finished or event.get("acao") in (None, "legado")
            self._vertex.disabled = self.finished
            self._next_button.description = "Concluir fila" if self.index == len(self.slots)-1 else "Avançar"
            self._next_button.disabled = self.finished
            self._prev_button.disabled = self.index == 0 and not self.finished
            self._message_widget.value = f"<small>{escape(self._message)}</small>"
        finally:
            self._rendering = False

    def _draw_current(self, plan, proposals):
        from interface_contornos import plot_vertices

        s = self.selection
        bid, image = self.slot
        vertices = s._vertices(bid)
        ref_ax, ax = self.reference_axes, self.axes
        ref_ax.clear()
        ax.clear()
        try:
            s._draw_crop(ref_ax, s.ref, s.reference_bounds(bid))
            plot_vertices(ref_ax, vertices, self.selected)
        except (ValueError, OSError) as exc:
            ref_ax.text(.5, .5, str(exc), ha="center", transform=ref_ax.transAxes)
        ref_ax.set_title(f"Referência · {s.ref}")
        confirmed = plan.loc[plan.status.isin(CONFIRMED)]
        shown = proposals.loc[proposals.status.isin(("revisar", "rejeitada_usuario"))
                              & ~proposals.index.isin(confirmed.index)]
        selected = vertices.loc[vertices.vertex_id.eq(self.selected)].iloc[0]
        band = s._vertex_epipolar_band(image, selected.col_obs, selected.row_obs)
        try:
            anchor, _ = s._center_in(bid, image)
        except ValueError:
            anchor = np.full(2, np.nan)
        positions = np.vstack((anchor, band, confirmed[["col_obs", "row_obs"]].to_numpy(),
                              shown[["col_suggested", "row_suggested"]].to_numpy()))
        bounded = positions[(positions[:, 0] >= 0) & (positions[:, 0] < CAM.width)
                            & (positions[:, 1] >= 0) & (positions[:, 1] < CAM.height)]
        center = np.array([CAM.width / 2, CAM.height / 2])
        if not len(bounded):
            bounded = np.asarray([np.clip(anchor, 0, [CAM.width - 1, CAM.height - 1])
                                  if np.isfinite(anchor).all() else center])
        radius = s.settings.search_crop_radius_px * (2 if self._wider_crop.value else 1)
        middle = (bounded.min(axis=0) + bounded.max(axis=0)) / 2
        lo = np.minimum(middle - radius, bounded.min(axis=0) - 30)
        hi = np.maximum(middle + radius, bounded.max(axis=0) + 30)
        try:
            s._draw_crop(ax, image, (*lo, *hi))
            self._target_available = True
        except (ValueError, OSError) as exc:
            self._target_available = False
            ax.text(.5, .5, str(exc), ha="center", transform=ax.transAxes)
        if self._target_available:
            ax.plot(*anchor, "+", color="#f5db4c", ms=12)
            ax.plot(*band.T, "--", color="#f5db4c", lw=1.5)
            for vid, row in shown.iterrows():
                color = "#ef5c5c" if row.status == "rejeitada_usuario" else "#ffb149"
                xy = (row.col_suggested, row.row_suggested)
                ax.plot(*xy, "x", c=color, mew=2, ms=13 if vid == self.selected else 8)
                ax.annotate(vid, xy, xytext=(6, -7), textcoords="offset points", color="white",
                            bbox={"facecolor": "black", "alpha": .55, "pad": 1})
            plot_vertices(ax, confirmed.reset_index(), self.selected, connect=False)
        ax.set_title(f"{image} · {self.selected}" + (" · clique para medir" if self.correct_mode else ""))
        self.figure.canvas.draw_idle()
