"""Persistência e validação dos registros da seleção de telhados."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.validation import explain_validity

from .fotogrametria import CAM

KEY = ["building_id", "vertex_id", "image"]
CONFIRMED = frozenset(("medido", "medido_revisado"))
VERTEX_COLUMNS = KEY + ["col_obs", "row_obs", "observacoes", "ordem", "ativo", "contorno_concluido"]
PLAN_COLUMNS = KEY + ["col_obs", "row_obs", "status", "observacoes", "origem"]
SUGGESTION_COLUMNS = KEY + [
    "col_suggested", "row_suggested", "epipolar_distance_px", "feature_matches",
    "inliers", "reproj_rmse_px", "method", "status", "col_ref", "row_ref",
]


def read_csv(path, columns):
    path = Path(path)
    if path.is_file() and path.stat().st_size:
        try:
            data = pd.read_csv(
                path, dtype={k: "string" for k in KEY + ["status", "observacoes", "origem"]},
                keep_default_na=False, na_values=[""], float_precision="round_trip",
            ).reindex(columns=columns)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=columns)
        for name, default in (("observacoes", ""), ("status", "pendente"), ("origem", "")):
            if name in data:
                data[name] = data[name].fillna(default).astype("string")
        return data
    return pd.DataFrame(columns=columns)


def _atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", newline="", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            writer(temp)
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def save_table(data, path):
    _atomic_write(path, lambda stream: data.to_csv(stream, index=False))


def save_json(data, path):
    _atomic_write(path, lambda stream: json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False))


def archive_legacy(path, folder):
    if not path.is_file():
        return
    target = folder / path.name
    if not target.exists():
        with path.open("rb") as original:
            _atomic_write(target, lambda stream: shutil.copyfileobj(original, stream.buffer))


def sensor_point(col, row):
    return bool(0 <= col < CAM.width and 0 <= row < CAM.height)


def contour_error(vertices):
    xy = vertices[["col_obs", "row_obs"]].to_numpy(float)
    if len(xy) < 3:
        return "São necessários pelo menos três vértices."
    if not all(sensor_point(x, y) for x, y in xy):
        return "Há vértices fora do sensor."
    if len(np.unique(xy, axis=0)) != len(xy):
        return "Há vértices duplicados."
    polygon = Polygon(xy)
    if not polygon.is_valid:
        return f"Contorno inválido: {explain_validity(polygon)}."
    if polygon.area <= 0:
        return "O contorno tem área nula."
    return ""


def load_vertices(path):
    vertices = read_csv(path, VERTEX_COLUMNS)
    if vertices.empty:
        return vertices
    if vertices.duplicated(KEY[:2]).any():
        raise ValueError("Identificadores de vértices duplicados em vertices_referencia.csv.")
    for vid in vertices.vertex_id:
        if not re.fullmatch(r"V[0-9]{2,}", str(vid)):
            raise ValueError(f"Identificador de vértice inválido: {vid}.")
    # A ordem do CSV legado era a sequência dos cliques.
    fallback = vertices.groupby("building_id", sort=False).cumcount() + 1
    order = pd.to_numeric(vertices.ordem, errors="raise").fillna(fallback)
    if not ((order > 0) & (order % 1 == 0)).all():
        raise ValueError("A ordem de cada vértice deve ser um inteiro positivo.")
    vertices["ordem"] = order.astype(int)
    for name, default in (("ativo", True), ("contorno_concluido", False)):
        values = vertices[name].astype("string").str.lower().map({"true": True, "false": False})
        if values[vertices[name].notna()].isna().any():
            raise ValueError(f"Use true ou false na coluna {name}.")
        vertices[name] = values.where(vertices[name].notna(), default).astype(bool)
    if vertices.loc[vertices.ativo].duplicated(["building_id", "ordem"]).any():
        raise ValueError("Há posições de ordem duplicadas no contorno.")
    return vertices.sort_values(["building_id", "ordem"], kind="stable", ignore_index=True)


def proposal_signature(row):
    xy = [float(row[k]) for k in ("col_suggested", "row_suggested", "col_ref", "row_ref")]
    return sha256(json.dumps(xy, allow_nan=False).encode()).hexdigest()


class ReviewLog:
    """Histórico de decisões por chave, gravado em uma substituição atômica."""

    def __init__(self, path):
        self.path = path

    def load(self):
        return json.loads(self.path.read_text(encoding="utf8"))

    @staticmethod
    def current(entries):
        return {tuple(entry[k] for k in KEY): entry for entry in entries}

    def save(self, entries):
        save_json(entries, self.path)
