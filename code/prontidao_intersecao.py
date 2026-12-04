"""Triagem de raios observados para a futura interseção fotogramétrica."""
from itertools import combinations

import numpy as np
import pandas as pd

from fotogrametria import orientation, pixel_rays

SIGMA_OBSERVACAO_PX = 0.5
DIAGNOSTIC_COLUMNS = [
    "building_id", "vertex_id", "contorno_concluido", "n_fotos_confirmadas", "fotos_confirmadas",
    "n_pares_adequados", "melhor_par", "angulo_max_deg", "angulo_melhor_par_deg", "distancia_entre_raios_m", "status",
]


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
            # Ângulo agudo entre as retas: 0° também detecta raios antiparalelos.
            angle = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(ra, rb)), abs(ra @ rb))))
            angles.append(angle)
            if angle < min_angle_deg:
                continue
            distances, _, rank, _ = np.linalg.lstsq(np.column_stack((ra, -rb)), cb - ca, rcond=None)
            if rank == 2 and np.all(distances > 0):
                miss = float(np.linalg.norm(ca + distances[0] * ra - cb - distances[1] * rb))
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
