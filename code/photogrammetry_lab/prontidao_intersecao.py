"""Triagem de raios observados para a futura interseção fotogramétrica."""
from itertools import combinations

import numpy as np
import pandas as pd

from .fotogrametria import orientation, pixel_rays

SIGMA_OBSERVACAO_PX = 0.5
DIAGNOSTIC_COLUMNS = [
    "building_id", "vertex_id", "contorno_concluido", "n_fotos_confirmadas", "fotos_confirmadas",
    "n_pares_adequados", "melhor_par", "angulo_max_deg", "angulo_melhor_par_deg", "distancia_entre_raios_m", "status",
]


def ray_pair_geometry(center_a, direction_a, center_b, direction_b, min_angle_deg):
    """Devolve abertura orientada, abertura aguda, aptidão e distância entre retas."""
    cross = np.linalg.norm(np.cross(direction_a, direction_b))
    dot = direction_a @ direction_b
    angle = float(np.degrees(np.arctan2(cross, dot)))
    acute_angle = float(np.degrees(np.arctan2(cross, abs(dot))))
    if acute_angle < min_angle_deg:
        return angle, acute_angle, False, np.nan
    distances, _, rank, _ = np.linalg.lstsq(
        np.column_stack((direction_a, -direction_b)), center_b - center_a, rcond=None,
    )
    if rank != 2 or not np.all(distances > 0):
        return angle, acute_angle, False, np.nan
    miss = float(np.linalg.norm(center_a + distances[0] * direction_a
                                - center_b - distances[1] * direction_b))
    return angle, acute_angle, True, miss


def ray_diagnostics(eop, vertices, confirmed, min_angle_deg):
    """Conta pares com abertura suficiente e ponto de aproximação à frente das câmeras.

    O ponto auxiliar serve apenas para testar o sentido dos raios. Nenhuma
    coordenada é exportada.
    """
    groups = confirmed.groupby(["building_id", "vertex_id"], sort=False)
    records = []
    for vertex in vertices.itertuples():
        key = (str(vertex.building_id), str(vertex.vertex_id))
        obs = groups.get_group(key) if key in groups.groups else confirmed.iloc[:0]
        rays = {
            r.image: (orientation(eop, r.image)[0], pixel_rays(eop, r.image, r.col_obs, r.row_obs))
            for r in obs.itertuples()
        }
        angles = []
        adequate = []
        for a, b in combinations(rays, 2):
            ca, ra = rays[a]
            cb, rb = rays[b]
            _, angle, pair_is_adequate, miss = ray_pair_geometry(ca, ra, cb, rb, min_angle_deg)
            angles.append(angle)
            if pair_is_adequate:
                adequate.append((angle, a, b, miss))
        best_angle, first, second, miss = max(adequate, default=(np.nan, "", "", np.nan))
        if len(rays) < 2:
            status = "observacoes_insuficientes"
        else:
            status = "apto_para_intersecao" if adequate else "geometria_inadequada"
        records.append(dict(
            building_id=key[0], vertex_id=key[1], contorno_concluido=vertex.contorno_concluido,
            n_fotos_confirmadas=len(rays), fotos_confirmadas=" ".join(rays),
            n_pares_adequados=len(adequate), melhor_par=f"{first} {second}".strip(),
            angulo_max_deg=max(angles, default=np.nan), angulo_melhor_par_deg=best_angle,
            distancia_entre_raios_m=miss, status=status,
        ))
    return pd.DataFrame.from_records(records, columns=DIAGNOSTIC_COLUMNS)
