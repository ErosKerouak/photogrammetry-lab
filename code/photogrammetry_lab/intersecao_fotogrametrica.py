"""Interseção de múltiplos raios e ajuste fotogramétrico com câmeras fixas.

A solução geométrica minimiza distâncias às retas em metros. A solução
fotogramétrica começa nesse XYZ e minimiza resíduos observado menos
projetado em pixels, sem estimar parâmetros de câmera. A geometria
direct, as rotações R(kappa) R(phi) R(omega) e as distorções são
fornecidas por fotogrametria.py.

O modelo estocástico adota observações independentes e homocedásticas,
com 0,5 pixel por coordenada como padrão. As precisões são aproximações
locais condicionadas ao modelo e às câmeras fixas. A verificação de
exatidão e de oclusões requer informação externa ao ajustamento.

O módulo usa NumPy, Pandas e fotogrametria. Apenas o teste qui-quadrado
global usa SciPy, quando disponível.
"""
from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real
import warnings

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from .fotogrametria import CAM, ground_to_pixels, orientation, pixel_rays


PROJECTION_MODE = "direct"
APPLY_DISTORTION = True
DEFAULT_SIGMA_PX = 0.5
DEFAULT_DIFFERENCE_STEP_M = 1e-3
DEFAULT_OPTIMALITY_TOLERANCE_PX = 1e-5
UNIT_RAY_TOLERANCE = 1e-12
# Different limits for the linear normal matrix and the weighted image Jacobian.
MAX_NORMAL_CONDITION_NUMBER = float(1.0 / np.sqrt(np.finfo(float).eps))
MAX_JACOBIAN_CONDITION_NUMBER = float(np.sqrt(MAX_NORMAL_CONDITION_NUMBER))


def _positive_finite(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} deve ser positivo e finito.")


def _iteration_limit(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} deve ser um inteiro não negativo.")


def _xyz(point):
    point = np.asarray(point, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("O ponto deve ter três coordenadas XYZ finitas.")
    return point


def _xyz_rows(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{name} deve ter dimensão (n, 3) e valores finitos.")
    return values


def _unit_directions(directions):
    directions = _xyz_rows(directions, "O array de direções")
    if not np.allclose(np.linalg.norm(directions, axis=1), 1.0, rtol=0, atol=UNIT_RAY_TOLERANCE):
        raise ValueError("As direções dos raios devem ser vetores unitários.")
    return directions


def _photo_ids(photographs, minimum=1):
    if isinstance(photographs, str):
        raise ValueError("Forneça uma sequência de identificadores de fotografias.")
    ids = tuple(photographs)
    if len(ids) < minimum:
        raise ValueError(f"Informe ao menos {minimum} fotografia(s).")
    if any(not isinstance(image, str) or not image for image in ids):
        raise ValueError("Os identificadores de fotografias devem ser textos não vazios.")
    return ids


def _camera_orientation(exterior, image):
    try:
        center, rotation = orientation(exterior, image)
    except (KeyError, AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"POEs ausentes ou inválidos para {image}.") from error
    if (center.shape != (3,) or rotation.shape != (3, 3)
            or not np.isfinite(center).all() or not np.isfinite(rotation).all()):
        raise ValueError(f"POEs inválidos para {image}.")
    return center, rotation


def _inside_sensor(pixels):
    return np.all((pixels >= 0) & (pixels < (CAM.width, CAM.height)), axis=-1)


def _observation_vector(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or values.size % 2 or not np.isfinite(values).all():
        raise ValueError(f"{name} deve ser um vetor finito e não vazio de pares coluna/linha.")
    return values


def _jacobian_inputs(jacobian, residuals):
    residuals = _observation_vector(residuals, "O vetor de resíduos")
    jacobian = np.asarray(jacobian, dtype=float)
    if jacobian.shape != (len(residuals), 3) or not np.isfinite(jacobian).all():
        raise ValueError("Prepare uma jacobiana finita 2n × 3 e o vetor de resíduos correspondente.")
    if len(residuals) <= 3:
        raise ValueError("A linearização requer ao menos duas fotografias e graus de liberdade positivos.")
    return jacobian, residuals


def build_rays(exterior: pd.DataFrame, photographs: Sequence[str], observed_pixels: ArrayLike):
    """Constrói raios na ordem das fotografias por meio de pixel_rays.

    Parameters
    ----------
    exterior : DataFrame
        POEs indexados pelos identificadores das fotografias.
    photographs : sequence of str
        Fotografias na mesma ordem das linhas de observed_pixels.
    observed_pixels : array_like, shape (n, 2)
        Coordenadas observadas (coluna, linha) dentro do sensor, em px.

    Returns
    -------
    centers, directions : ndarray, shape (n, 3)
        Centros em metros e direções unitárias no sistema de terreno.

    Raises
    ------
    ValueError
        Entrada incompatível ou geometria de câmera inválida.
    """
    images = _photo_ids(photographs)
    pixels = np.asarray(observed_pixels, dtype=float)
    if pixels.shape != (len(images), 2) or not np.isfinite(pixels).all():
        raise ValueError("Forneça um par finito (coluna, linha) por fotografia, com dimensão (n, 2).")
    if not _inside_sensor(pixels).all():
        raise ValueError("As coordenadas observadas devem estar dentro do sensor.")

    centers, directions = [], []
    for image, (col, row) in zip(images, pixels):
        center, _ = _camera_orientation(exterior, image)
        centers.append(center)
        directions.append(pixel_rays(exterior, image, col, row, mode=PROJECTION_MODE,
                                     lens=APPLY_DISTORTION))
    return np.asarray(centers), _unit_directions(directions)


def orthogonal_projectors(directions: ArrayLike) -> np.ndarray:
    """Calcula os projetores ortogonais I − d dᵀ.

    Parameters
    ----------
    directions : array_like, shape (n, 3)
        Direções em terreno, unitárias com tolerância absoluta de 1e-12.

    Returns
    -------
    ndarray, shape (n, 3, 3)
        Projetor adimensional de cada direção na ordem fornecida.

    Raises
    ------
    ValueError
        Direções não finitas, fora do formato ou da norma exigida.
    """
    directions = _unit_directions(directions)
    identity = np.eye(3)
    return np.stack([identity - np.outer(direction, direction) for direction in directions])


def build_normal_system(projectors: ArrayLike, camera_centers: ArrayLike):
    """Empilha as contribuições de cada reta no sistema normal N p = b.

    Parameters
    ----------
    projectors : array_like, shape (n, 3, 3)
        Projetores ortogonais adimensionais.
    camera_centers : array_like, shape (n, 3)
        Centros em metros na mesma ordem, com n >= 2.

    Returns
    -------
    N : ndarray, shape (3, 3)
        Soma dos projetores.
    b : ndarray, shape (3,)
        Soma dos centros projetados, em metros.

    Raises
    ------
    ValueError
        Matrizes ou centros incompatíveis, não finitos ou insuficientes.
    """
    centers = _xyz_rows(camera_centers, "O array de centros")
    projectors = np.asarray(projectors, dtype=float)
    if len(centers) < 2:
        raise ValueError("A interseção geométrica requer ao menos dois raios.")
    if projectors.shape != (len(centers), 3, 3) or not np.isfinite(projectors).all():
        raise ValueError("Forneça uma matriz projetora finita (3, 3) por centro.")
    projected_centers = (projectors @ centers[..., None])[..., 0]
    return projectors.sum(axis=0), projected_centers.sum(axis=0)


def solve_normal_system(matrix: ArrayLike, right_hand_side: ArrayLike, *,
                        condition_limit: float = MAX_NORMAL_CONDITION_NUMBER) -> np.ndarray:
    """Resolve o sistema normal geométrico após verificar posto e condição.

    Parameters
    ----------
    matrix : array_like, shape (3, 3)
        Matriz normal adimensional.
    right_hand_side : array_like, shape (3,)
        Membro direito em metros.
    condition_limit : float, optional
        Limite para a matriz normal. O padrão é 1/sqrt(eps de float64).

    Returns
    -------
    ndarray, shape (3,)
        XYZ inicial em metros.

    Raises
    ------
    ValueError
        Sistema inválido, degenerado ou com condição acima do limite.
    """
    matrix = np.asarray(matrix, dtype=float)
    rhs = np.asarray(right_hand_side, dtype=float)
    _positive_finite(condition_limit, "O limite de condição normal")
    if (matrix.shape != (3, 3) or rhs.shape != (3,)
            or not np.isfinite(matrix).all() or not np.isfinite(rhs).all()):
        raise ValueError("O sistema normal requer uma matriz (3, 3) e um vetor (3,) finitos.")
    system_rank = np.linalg.matrix_rank(matrix)
    if system_rank != 3:
        raise ValueError(
            f"Geometria degenerada: posto {system_rank}/3. A interseção requer ao menos duas retas não paralelas."
        )
    condition = np.linalg.cond(matrix)
    if not np.isfinite(condition) or condition > condition_limit:
        raise ValueError(
            f"Geometria mal condicionada: número de condição {condition:.3g} "
            f"acima do limite {condition_limit:.3g}. Confira a abertura entre os raios."
        )
    return np.linalg.solve(matrix, rhs)


def linear_intersection(centers: ArrayLike, directions: ArrayLike, *,
                        condition_limit: float = MAX_NORMAL_CONDITION_NUMBER):
    """Estima XYZ pela menor soma de distâncias perpendiculares quadráticas.

    Parameters
    ----------
    centers, directions : array_like, shape (n, 3)
        Centros em metros e direções unitárias correspondentes, com n >= 2.
    condition_limit : float, optional
        Limite de condição da matriz normal geométrica.

    Returns
    -------
    point : ndarray, shape (3,)
        XYZ em metros.
    diagnostics : dict
        Projetores, matriz normal, vetor b, posto, autovalores e condição.

    Raises
    ------
    ValueError
        Entradas inválidas ou geometria degenerada ou mal condicionada.
    """
    projectors = orthogonal_projectors(directions)
    matrix, rhs = build_normal_system(projectors, centers)
    point = solve_normal_system(matrix, rhs, condition_limit=condition_limit)
    return point, dict(projectors=projectors, matrix=matrix, rhs=rhs,
                       rank=int(np.linalg.matrix_rank(matrix)),
                       eigenvalues=np.linalg.eigvalsh(matrix),
                       condition_number=float(np.linalg.cond(matrix)))


def ray_distances(point: ArrayLike, centers: ArrayLike, directions: ArrayLike,
                  rotations: ArrayLike | None = None) -> dict:
    """Projeta um XYZ nas retas e calcula as distâncias perpendiculares.

    Parameters
    ----------
    point : array_like, shape (3,)
        XYZ em metros.
    centers, directions : array_like, shape (n, 3)
        Centros em metros e direções unitárias correspondentes.
    rotations : array_like, shape (n, 3, 3), optional
        Matrizes de terreno para câmera de orientation() na ordem dos raios.

    Returns
    -------
    dict
        Inclui t_m, closest_points, discrepancies_m, distances_m e positive_t.
        Com rotações, camera_z_m, in_front e valid_geometry informam o
        semiespaço da câmera e a validade física conjunta. Sem rotações,
        esses três campos valem None.

    Raises
    ------
    ValueError
        Entradas com dimensões ou valores inválidos.
    """
    point = _xyz(point)
    centers = _xyz_rows(centers, "O array de centros")
    directions = _unit_directions(directions)
    if centers.shape != directions.shape:
        raise ValueError("O número de centros e direções deve coincidir.")
    offsets = point - centers
    t_values = np.sum(directions * offsets, axis=1)
    closest_points = centers + t_values[:, None] * directions
    discrepancies = point - closest_points
    positive_t = t_values > 0

    camera_z = in_front = valid_geometry = None
    if rotations is not None:
        rotations = np.asarray(rotations, dtype=float)
        if rotations.shape != (len(centers), 3, 3) or not np.isfinite(rotations).all():
            raise ValueError("Forneça uma matriz de rotação finita (3, 3) por raio.")
        camera_z = (rotations @ offsets[..., None])[:, 2, 0]
        in_front = camera_z < 0
        valid_geometry = positive_t & in_front

    return dict(t_m=t_values, closest_points=closest_points, discrepancies_m=discrepancies,
                distances_m=np.linalg.norm(discrepancies, axis=1), positive_t=positive_t,
                camera_z_m=camera_z, in_front=in_front, valid_geometry=valid_geometry)


def predict_observations(point: ArrayLike, exterior: pd.DataFrame, photographs: Sequence[str]):
    """Projeta um único XYZ com ground_to_pixels em cada fotografia.

    Parameters
    ----------
    point : array_like, shape (3,)
        XYZ em metros.
    exterior : DataFrame
        POEs indexados por fotografia.
    photographs : sequence of str
        Ordem das projeções.

    Returns
    -------
    predicted : ndarray, shape (2*n,)
        Pixels [c1, l1, c2, l2, ...] na ordem fornecida.
    depths : ndarray, shape (n,)
        Coordenada z de câmera em metros, negativa à frente.
    in_frame : ndarray of bool, shape (n,)
        Enquadramento no sensor, independente do semiespaço da câmera.

    Raises
    ------
    ValueError
        Entrada inválida, projeção singular ou não finita, ou distorção
        sem convergência.

    Notes
    -----
    Projeções finitas fora do sensor são preservadas. A visibilidade real
    também depende de oclusões, que esse modelo não avalia.
    """
    point = _xyz(point)
    images = _photo_ids(photographs)
    predicted = np.empty((len(images), 2))
    depths = np.empty(len(images))
    in_frame = np.empty(len(images), dtype=bool)
    for i, image in enumerate(images):
        center, rotation = _camera_orientation(exterior, image)
        try:
            with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise"):
                warnings.filterwarnings("error", message="Distorção direta: não convergiu",
                                        category=RuntimeWarning)
                depths[i] = (rotation @ (point - center))[2]
                pixels, _ = ground_to_pixels(
                    exterior, image, point, mode=PROJECTION_MODE, lens=APPLY_DISTORTION,
                )
        except (ValueError, FloatingPointError, RuntimeWarning) as error:
            raise ValueError(f"Projeção inválida em {image}. {error}") from error
        if pixels.shape != (1, 2) or not np.isfinite(pixels).all() or not np.isfinite(depths[i]):
            raise ValueError(f"Projeção não finita ou com dimensão inválida em {image}.")
        predicted[i] = pixels[0]
        in_frame[i] = _inside_sensor(predicted[i])

    return predicted.ravel(), depths, in_frame


def compute_residuals(observations: ArrayLike, predicted: ArrayLike) -> np.ndarray:
    """Subtrai a projeção da observação.

    Parameters
    ----------
    observations, predicted : array_like, shape (2*n,)
        Vetores em px com pares (coluna, linha) na mesma ordem.

    Returns
    -------
    ndarray, shape (2*n,)
        Resíduos observados menos projetados, em px.

    Raises
    ------
    ValueError
        Vetores incompatíveis ou valores não finitos.
    """
    observations = _observation_vector(observations, "O vetor observado")
    predicted = _observation_vector(predicted, "O vetor projetado")
    if observations.shape != predicted.shape:
        raise ValueError("Use dois vetores com os mesmos pares de coluna e linha.")
    with np.errstate(over="ignore", invalid="ignore"):
        residuals = observations - predicted
    if not np.isfinite(residuals).all():
        raise ValueError("Os resíduos precisam ser finitos.")
    return residuals


def compute_jacobian(point: ArrayLike, exterior: pd.DataFrame, photographs: Sequence[str],
                     step_m: float = DEFAULT_DIFFERENCE_STEP_M) -> np.ndarray:
    """Aproxima as derivadas do modelo por diferenças finitas centrais.

    Parameters
    ----------
    point : array_like, shape (3,)
        XYZ em metros no qual diferenciar.
    exterior : DataFrame
        POEs indexados por fotografia.
    photographs : sequence of str
        Ordem dos pares de observações.
    step_m : float, optional
        Passo positivo em metros, por padrão 0,001 m.

    Returns
    -------
    ndarray, shape (2*n, 3)
        Jacobiana em px/m com linhas (c1, l1, ...) e colunas X, Y e Z.

    Raises
    ------
    ValueError
        Entrada inválida ou projeção perturbada inválida ou atrás da câmera.
    """
    point = _xyz(point)
    images = _photo_ids(photographs)
    _positive_finite(step_m, "O passo de diferenças finitas")
    jacobian = np.empty((2 * len(images), 3))
    for j, axis in enumerate(np.eye(3)):
        offset = step_m * axis
        plus, depth_plus, _ = predict_observations(point + offset, exterior, images)
        minus, depth_minus, _ = predict_observations(point - offset, exterior, images)
        if np.any(depth_plus >= 0) or np.any(depth_minus >= 0):
            raise ValueError(f"A perturbação em {'XYZ'[j]} saiu do semiespaço à frente.")
        jacobian[:, j] = (plus - minus) / (2 * step_m)
    if not np.isfinite(jacobian).all():
        raise ValueError("A jacobiana contém valores não finitos.")
    return jacobian




def _nominal_variance(sigma_px):
    _positive_finite(sigma_px, "O desvio padrão nominal")
    variance = float(sigma_px) * float(sigma_px)
    if not np.isfinite(variance) or variance == 0 or not np.isfinite(1.0 / variance):
        raise ValueError("A variância nominal e seu inverso devem ser representáveis.")
    return variance


def reprojection_metrics(residuals: ArrayLike, sigma_px: float = DEFAULT_SIGMA_PX) -> dict:
    """Resume as discrepâncias por componente e por fotografia.

    Parameters
    ----------
    residuals : array_like, shape (2*n,)
        Resíduos em px na ordem (c1, l1, ...).
    sigma_px : float, optional
        Desvio padrão nominal positivo por coordenada, em px.

    Returns
    -------
    dict
        Soma de quadrados em px², objetivo ponderado adimensional e RMSEs
        de coluna, linha e magnitude 2D em px.

    Raises
    ------
    ValueError
        Resíduos ou peso inválidos, ou objetivo não finito.
    """
    residuals = _observation_vector(residuals, "O vetor de resíduos")
    variance = _nominal_variance(sigma_px)
    pairs = residuals.reshape(-1, 2)
    with np.errstate(over="ignore", invalid="ignore"):
        ssr = float(residuals @ residuals)
        rmse_col, rmse_row = np.sqrt(np.mean(pairs**2, axis=0))
    objective = ssr / variance
    if not np.isfinite(objective):
        raise ValueError("O objetivo ponderado deve ser finito.")
    return dict(ssr_px2=ssr, objective=objective, rmse_col_px=rmse_col,
                rmse_row_px=rmse_row, rmse_2d_px=np.sqrt(ssr / len(pairs)))


def gauss_newton_step(jacobian: ArrayLike, residuals: ArrayLike,
                      sigma_px: float = DEFAULT_SIGMA_PX,
                      condition_limit: float = MAX_JACOBIAN_CONDITION_NUMBER):
    """Resolve a linearização ponderada por numpy.linalg.lstsq.

    Parameters
    ----------
    jacobian : array_like, shape (2*n, 3)
        Derivadas em px/m na ordem dos resíduos.
    residuals : array_like, shape (2*n,)
        Resíduos observados menos projetados em px, com n >= 2.
    sigma_px : float, optional
        Desvio padrão nominal em px.
    condition_limit : float, optional
        Limite de condição da jacobiana ponderada.

    Returns
    -------
    correction : ndarray of shape (3,) or None
        Correção XYZ em metros quando o sistema é válido.
    diagnostics : dict
        Posto, condição, norma do gradiente (1/m) e estacionariedade em px.
    status : str
        valid, rank_deficient ou ill_conditioned.

    Raises
    ------
    ValueError
        Entrada inválida ou linearização ponderada não finita.
    """
    jacobian, residuals = _jacobian_inputs(jacobian, residuals)
    _nominal_variance(sigma_px)
    _positive_finite(condition_limit, "O limite de condição da jacobiana")
    with np.errstate(over="ignore", invalid="ignore"):
        weighted_jacobian = jacobian / sigma_px
        weighted_residuals = residuals / sigma_px
    if not np.isfinite(weighted_jacobian).all() or not np.isfinite(weighted_residuals).all():
        raise ValueError("A linearização ponderada deve ser finita.")

    correction, _, rank_gn, singular = np.linalg.lstsq(
        weighted_jacobian, weighted_residuals, rcond=None,
    )
    condition = singular[0] / singular[-1] if singular[-1] > 0 else np.inf
    gradient_norm = np.linalg.norm(-2 * weighted_jacobian.T @ weighted_residuals)
    optimality_px = sigma_px * gradient_norm / (2 * singular[0]) if singular[0] > 0 else np.inf
    diagnostics = dict(jacobian_rank=int(rank_gn), jacobian_condition=condition,
                       gradient_norm_inv_m=gradient_norm, optimality_px=optimality_px)
    if rank_gn != 3:
        return None, diagnostics, "rank_deficient"
    if not np.isfinite(condition) or condition > condition_limit:
        return None, diagnostics, "ill_conditioned"
    if not np.isfinite(correction).all() or not np.isfinite(optimality_px):
        raise ValueError("A linearização produziu correções ou estacionariedade não finitas.")
    return correction, diagnostics, "valid"


def evaluate_adjustment(point: ArrayLike, observations: ArrayLike, exterior: pd.DataFrame,
                        photographs: Sequence[str], sigma_px: float = DEFAULT_SIGMA_PX):
    """Avalia o objetivo nos pixels e verifica o semiespaço físico.

    Parameters
    ----------
    point : array_like, shape (3,)
        XYZ em metros.
    observations : array_like, shape (2*n,)
        Pixels observados em pares (coluna, linha).
    exterior : DataFrame
        POEs indexados por fotografia.
    photographs : sequence of str
        Fotografias na ordem das observações.
    sigma_px : float, optional
        Desvio padrão nominal em px.

    Returns
    -------
    residuals : ndarray, shape (2*n,)
        Resíduos em px.
    metrics : dict
        Saída de reprojection_metrics com a contagem dentro do sensor.

    Raises
    ------
    ValueError
        Entrada ou projeção inválida, inclusive ponto atrás de uma câmera.
        Projeções finitas fora do quadro à frente da câmera são mantidas.
    """
    predicted, depths, in_frame = predict_observations(point, exterior, photographs)
    if np.any(depths >= 0):
        behind = np.asarray(photographs)[depths >= 0]
        raise ValueError(f"Ponto atrás das câmeras {', '.join(behind)}.")
    residuals = compute_residuals(observations, predicted)
    return residuals, dict(reprojection_metrics(residuals, sigma_px),
                           in_frame_count=int(in_frame.sum()))


def search_gauss_newton_update(point: ArrayLike, correction: ArrayLike, evaluate,
                               objective: float, sigma_px: float, max_backtracks: int,
                               stationary: bool, objective_tolerance: float):
    """Testa o passo integral e reduções sucessivas pela metade.

    Parameters
    ----------
    point, correction : array_like, shape (3,)
        XYZ atual e correção integral em metros.
    evaluate : callable
        Retorna (resíduos, métricas) com objective para o ponto candidato.
        Projeções inválidas devem sinalizar ValueError.
    objective, sigma_px : float
        Objetivo atual adimensional e desvio padrão nominal em px.
    max_backtracks : int
        Máximo de reduções após a tentativa integral.
    stationary : bool
        Resultado da verificação da proposta integral e da estacionariedade.
    objective_tolerance : float
        Tolerância adimensional de mudança relativa do objetivo.

    Returns
    -------
    status, trial, relative_decrease, detail : tuple
        Estado accepted, converged ou line_search_failed. trial é a tupla
        (XYZ, resíduos, métricas, alfa) de um passo aceito ou None. A
        redução relativa fica indisponível em caso de falha.

    Raises
    ------
    ValueError
        Parâmetros da busca inválidos.
    """
    point, correction = _xyz(point), _xyz(correction)
    variance = _nominal_variance(sigma_px)
    _positive_finite(objective_tolerance, "A tolerância do objetivo")
    _iteration_limit(max_backtracks, "O limite de reduções")
    if not np.isfinite(objective) or objective < 0:
        raise ValueError("O objetivo atual deve ser não negativo e finito.")
    denominator = max(objective, 1.0 / variance)
    for attempt in range(max_backtracks + 1):
        alpha = 0.5**attempt
        candidate = point + alpha * correction
        try:
            residuals, metrics = evaluate(candidate)
        except ValueError as error:
            detail = str(error)
            continue
        relative_decrease = (objective - metrics["objective"]) / denominator
        if attempt == 0 and stationary and abs(relative_decrease) <= objective_tolerance:
            return "converged", None, relative_decrease, (
                "Proposta integral, estacionariedade e variação do objetivo dentro das tolerâncias."
            )
        if relative_decrease >= 0:
            return "accepted", (candidate, residuals, metrics, alpha), relative_decrease, ""
        detail = "A função objetivo aumentou na tentativa."
    return "line_search_failed", None, None, detail


def gauss_newton(point_start: ArrayLike, observations: ArrayLike, exterior: pd.DataFrame,
                 photographs: Sequence[str], *, sigma_px: float = DEFAULT_SIGMA_PX,
                 finite_difference_step_m: float = DEFAULT_DIFFERENCE_STEP_M,
                 parameter_tolerance_m: float = 1e-6, objective_relative_tolerance: float = 1e-10,
                 optimality_tolerance_px: float = DEFAULT_OPTIMALITY_TOLERANCE_PX,
                 max_iterations: int = 30, max_backtracks: int = 12,
                 condition_limit: float = MAX_JACOBIAN_CONDITION_NUMBER):
    """Ajusta XYZ por Gauss–Newton com busca linear e câmeras fixas.

    Parameters
    ----------
    point_start : array_like, shape (3,)
        XYZ inicial em metros.
    observations : array_like, shape (2*n,)
        Pixels medidos em pares (coluna, linha).
    exterior : DataFrame
        POEs indexados por fotografia.
    photographs : sequence of str
        Ordem dos pares, com pelo menos duas fotografias.
    sigma_px : float, optional
        Desvio padrão nominal por coordenada em px.
    finite_difference_step_m : float, optional
        Passo da diferenciação central em metros.
    parameter_tolerance_m : float, optional
        Tolerância para a norma da proposta integral em metros.
    objective_relative_tolerance : float, optional
        Tolerância adimensional para a alteração do objetivo do passo integral.
    optimality_tolerance_px : float, optional
        Limite para a norma do gradiente escalada em px. O padrão é
        DEFAULT_OPTIMALITY_TOLERANCE_PX.
    max_iterations, max_backtracks : int, optional
        Limites de atualizações aceitas e reduções por tentativa.
    condition_limit : float, optional
        Limite de condição da jacobiana ponderada.

    Returns
    -------
    point : ndarray, shape (3,)
        Último XYZ calculado em metros, mesmo se houver falha no ajuste.
    history : DataFrame
        Estimativa inicial, atualizações aceitas e causa de encerramento.
    status : str
        converged, invalid_projection, invalid_linearization, rank_deficient,
        ill_conditioned, line_search_failed ou max_iterations. Somente o
        primeiro estado indica convergência.

    Raises
    ------
    ValueError
        Argumentos de forma, unidade ou configuração inválidos.
    """
    point = _xyz(point_start).copy()
    photographs = _photo_ids(photographs, minimum=2)
    observations = _observation_vector(observations, "O vetor observado")
    if observations.shape != (2 * len(photographs),):
        raise ValueError("Forneça dois pixels por fotografia.")
    _nominal_variance(sigma_px)
    for value, name in (
        (finite_difference_step_m, "O passo de diferenças finitas"),
        (parameter_tolerance_m, "A tolerância das correções"),
        (objective_relative_tolerance, "A tolerância do objetivo"),
        (optimality_tolerance_px, "A tolerância de estacionariedade"),
        (condition_limit, "O limite de condição da jacobiana"),
    ):
        _positive_finite(value, name)
    _iteration_limit(max_iterations, "O limite de iterações")
    _iteration_limit(max_backtracks, "O limite de reduções")

    def evaluate(candidate):
        return evaluate_adjustment(candidate, observations, exterior, photographs, sigma_px)

    initial_record = dict(iteration=0, X_m=point[0], Y_m=point[1], Z_m=point[2])
    try:
        residuals, metrics = evaluate(point)
    except ValueError as error:
        initial_record.update(state="invalid_projection", detail=str(error))
        return point, pd.DataFrame([initial_record]), "invalid_projection"

    history = []
    transition = {}
    for k in range(max_iterations + 1):
        record = dict(iteration=k, X_m=point[0], Y_m=point[1], Z_m=point[2],
                      **metrics, **transition, state="initial" if k == 0 else "accepted")
        history.append(record)
        try:
            jacobian = compute_jacobian(point, exterior, photographs, finite_difference_step_m)
            correction, diagnostics, status = gauss_newton_step(
                jacobian, residuals, sigma_px, condition_limit,
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            record.update(state="invalid_linearization", detail=str(error))
            break
        record.update(diagnostics)
        if correction is None:
            detail = (f"Posto da jacobiana = {diagnostics['jacobian_rank']}/3."
                      if status == "rank_deficient" else
                      f"Número de condição {diagnostics['jacobian_condition']:.3g} acima de {condition_limit:.3g}.")
            record.update(state=status, detail=detail)
            break

        proposal_norm = np.linalg.norm(correction)
        record["next_proposal_norm_m"] = proposal_norm
        stationary = (proposal_norm <= parameter_tolerance_m
                      and diagnostics["optimality_px"] <= optimality_tolerance_px)
        status, trial, relative_decrease, detail = search_gauss_newton_update(
            point, correction, evaluate, metrics["objective"], sigma_px,
            max_backtracks if k < max_iterations else 0, stationary, objective_relative_tolerance,
        )
        if status == "converged":
            record.update(state=status, detail=detail, trial_objective_relative_change=-relative_decrease)
            break
        if k == max_iterations:
            record.update(state="max_iterations", detail="Limite de atualizações aceitas atingido.")
            break
        if trial is None:
            record.update(state=status, detail=detail)
            break

        point, residuals, metrics, alpha = trial
        applied = alpha * correction
        transition = dict(proposed_dX_m=correction[0], proposed_dY_m=correction[1],
                          proposed_dZ_m=correction[2], applied_dX_m=applied[0],
                          applied_dY_m=applied[1], applied_dZ_m=applied[2],
                          correction_norm_m=np.linalg.norm(applied), alpha=alpha,
                          objective_relative_decrease=relative_decrease)

    return point, pd.DataFrame(history), history[-1]["state"]




def _covariance_array(covariance):
    covariance = np.asarray(covariance, dtype=float)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or not len(covariance) or not np.isfinite(covariance).all()):
        raise ValueError("A covariância deve ser uma matriz quadrada finita.")
    tolerance = 100 * np.finfo(float).eps * np.abs(covariance).max()
    if not np.allclose(covariance, covariance.T, rtol=0, atol=tolerance):
        raise ValueError("A covariância deve ser simétrica.")
    if np.any(covariance.diagonal() < 0) or np.linalg.eigvalsh(covariance)[0] < -tolerance:
        raise ValueError("A covariância deve ter variâncias não negativas e ser semidefinida positiva.")
    return covariance


def estimate_covariances(jacobian: ArrayLike, residuals: ArrayLike,
                         sigma_px: float = DEFAULT_SIGMA_PX,
                         condition_limit: float = MAX_JACOBIAN_CONDITION_NUMBER):
    """Propaga a variância das observações com a SVD ponderada em posto pleno.

    Parameters
    ----------
    jacobian : array_like, shape (2*n, 3)
        Jacobiana na solução convergente, em px/m.
    residuals : array_like, shape (2*n,)
        Vetor de resíduos na ordem da jacobiana, em px.
    sigma_px : float, optional
        Desvio padrão nominal por coordenada em px.
    condition_limit : float, optional
        Limite de condição da jacobiana ponderada.

    Returns
    -------
    prior, posterior : ndarray, shape (3, 3)
        Covariâncias formais em m².
    variance_factor : float
        Fator de variância a posteriori adimensional.
    dof : int
        Graus de liberdade 2n - 3.
    U : ndarray, shape (2*n, 3)
        Vetores singulares esquerdos para diagnosticar os resíduos.

    Raises
    ------
    ValueError
        Peso, dimensões, valores ou covariâncias inválidos, falta de posto
        pleno, graus de liberdade insuficientes ou condição acima do limite.
    """
    jacobian, residuals = _jacobian_inputs(jacobian, residuals)
    _nominal_variance(sigma_px)
    _positive_finite(condition_limit, "O limite de condição da jacobiana")
    dof = len(residuals) - 3
    with np.errstate(over="ignore", invalid="ignore"):
        weighted_jacobian = jacobian / sigma_px
        weighted_residuals = residuals / sigma_px
    if not np.isfinite(weighted_jacobian).all() or not np.isfinite(weighted_residuals).all():
        raise ValueError("A linearização ponderada deve ser finita para estimar covariâncias.")

    U, singular, Vt = np.linalg.svd(weighted_jacobian, full_matrices=False)
    rank_threshold = np.finfo(float).eps * max(weighted_jacobian.shape) * singular[0]
    if np.count_nonzero(singular > rank_threshold) != 3:
        raise ValueError("Covariância indefinida para jacobiana sem posto pleno.")
    if singular[0] / singular[-1] > condition_limit:
        raise ValueError("Jacobiana mal condicionada para estimar a covariância.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled_vectors = Vt.T / singular
        prior = scaled_vectors @ scaled_vectors.T
        variance_factor = float(weighted_residuals @ weighted_residuals) / dof
        posterior = variance_factor * prior

    _covariance_array(prior)
    _covariance_array(posterior)
    if np.linalg.eigvalsh(prior)[0] <= 0:
        raise ValueError("A covariância a priori deve ser definida positiva.")
    return prior, posterior, variance_factor, dof, U


def coordinate_precision(covariance: ArrayLike) -> np.ndarray:
    """Extrai os desvios padrão formais e suas combinações em metros.

    Parameters
    ----------
    covariance : array_like, shape (3, 3)
        Matriz de covariância XYZ em m², simétrica e semidefinida positiva.

    Returns
    -------
    ndarray, shape (5,)
        Desvios padrão de X, Y, Z, horizontal e tridimensional, nesta ordem.
        As combinações são as normas em 2D e 3D dos desvios padrão.

    Raises
    ------
    ValueError
        Covariância inválida ou dimensão diferente de (3, 3).
    """
    covariance = _covariance_array(covariance)
    if covariance.shape != (3, 3):
        raise ValueError("As precisões XYZ requerem uma covariância (3, 3).")
    sigma = np.sqrt(covariance.diagonal())
    return np.r_[sigma, np.linalg.norm(sigma[:2], axis=0), np.linalg.norm(sigma, axis=0)]


def covariance_to_correlation(covariance: ArrayLike) -> np.ndarray:
    """Converte covariâncias em coeficientes de correlação.

    Parameters
    ----------
    covariance : array_like, shape (n, n)
        Covariância quadrada simétrica e semidefinida positiva.

    Returns
    -------
    ndarray, shape (n, n)
        Coeficientes adimensionais. Pares com uma variância nula recebem
        NaN porque a correlação fica indefinida.

    Raises
    ------
    ValueError
        Covariância incompatível ou inválida.
    """
    covariance = _covariance_array(covariance)
    sigma = np.sqrt(covariance.diagonal())
    denominator = np.outer(sigma, sigma)
    correlation = np.full(covariance.shape, np.nan)
    return np.divide(covariance, denominator, out=correlation, where=denominator > 0)


def residual_covariance(left_singular_vectors: ArrayLike,
                        sigma_px: float = DEFAULT_SIGMA_PX) -> np.ndarray:
    """Calcula a covariância residual a priori com a projeção I − U Uᵀ.

    Parameters
    ----------
    left_singular_vectors : array_like, shape (2*n, 3)
        Três vetores singulares esquerdos ortonormais da jacobiana ponderada,
        devolvidos por estimate_covariances.
    sigma_px : float, optional
        Desvio padrão nominal por coordenada em px.

    Returns
    -------
    ndarray, shape (2*n, 2*n)
        Covariância dos resíduos em px².

    Raises
    ------
    ValueError
        Vetores singulares ou peso inválidos.
    """
    vectors = np.asarray(left_singular_vectors, dtype=float)
    variance = _nominal_variance(sigma_px)
    if (vectors.ndim != 2 or vectors.shape[1] != 3 or len(vectors) < 4 or len(vectors) % 2
            or not np.isfinite(vectors).all()):
        raise ValueError("Forneça os três vetores singulares esquerdos em uma matriz finita (2n, 3).")
    if not np.allclose(vectors.T @ vectors, np.eye(3), rtol=0, atol=1e-12):
        raise ValueError("Os vetores singulares esquerdos devem ser ortonormais.")
    return variance * (np.eye(len(vectors)) - vectors @ vectors.T)


def normalized_residuals(residuals: ArrayLike, covariance: ArrayLike,
                         sigma_px: float = DEFAULT_SIGMA_PX):
    """Normaliza resíduos pelas respectivas variâncias residuais.

    Parameters
    ----------
    residuals : array_like, shape (2*n,)
        Vetor de resíduos observados menos projetados em px.
    covariance : array_like, shape (2*n, 2*n)
        Covariância dos resíduos em px².
    sigma_px : float, optional
        Desvio padrão nominal em px que define o limiar numérico de variância
        100 eps sigma².

    Returns
    -------
    normalized : ndarray, shape (2*n,)
        Resíduos adimensionais, com NaN onde a normalização é indefinida.
    normalizable : ndarray of bool, shape (2*n,)
        Indica variâncias residuais estritamente acima do limiar.

    Raises
    ------
    ValueError
        Entrada inválida ou variâncias negativas além do erro numérico.
    """
    residuals = _observation_vector(residuals, "O vetor de resíduos")
    covariance = np.asarray(covariance, dtype=float)
    variance_floor = 100 * np.finfo(float).eps * _nominal_variance(sigma_px)
    if (covariance.shape != (len(residuals), len(residuals))
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=0, atol=variance_floor)):
        raise ValueError("Forneça uma covariância residual finita e simétrica na ordem dos resíduos.")
    variances = covariance.diagonal()
    if np.any(variances < -variance_floor):
        raise ValueError("Há variâncias residuais negativas além da tolerância numérica.")
    normalizable = variances > variance_floor
    normalized = np.full(residuals.shape, np.nan)
    normalized[normalizable] = residuals[normalizable] / np.sqrt(variances[normalizable])
    return normalized, normalizable


def global_variance_test(statistic: float, dof: int, significance: float = 0.05) -> dict | None:
    """Compara o objetivo com a distribuição qui-quadrado bilateral.

    Parameters
    ----------
    statistic : float
        Objetivo ponderado adimensional, finito e não negativo.
    dof : int
        Graus de liberdade positivos.
    significance : float, optional
        Nível de significância estritamente entre zero e um.

    Returns
    -------
    dict or None
        Estatística, limites, valor-p, nível e decisão (rejeitado ou
        nao_rejeitado). None indica SciPy indisponível.

    Raises
    ------
    ValueError
        Estatística, graus de liberdade ou nível inválidos.
    """
    if not np.isfinite(statistic) or statistic < 0:
        raise ValueError("A estatística qui-quadrado deve ser não negativa e finita.")
    _iteration_limit(dof, "Os graus de liberdade")
    if dof == 0 or not np.isfinite(significance) or not 0 < significance < 1:
        raise ValueError("Use graus de liberdade positivos e significância entre zero e um.")
    try:
        from scipy.stats import chi2
    except ImportError:
        return None

    lower, upper = chi2.ppf([significance / 2, 1 - significance / 2], dof)
    p_value = min(1.0, 2 * min(chi2.cdf(statistic, dof), chi2.sf(statistic, dof)))
    status = "nao_rejeitado" if lower <= statistic <= upper else "rejeitado"
    return dict(statistic=statistic, lower=lower, upper=upper, p_value=p_value,
                significance=significance, status=status)


def intersect_point(exterior: pd.DataFrame, photographs: Sequence[str], observed_pixels: ArrayLike,
                    *, normal_condition_limit: float = MAX_NORMAL_CONDITION_NUMBER,
                    **adjustment_options: float | int) -> dict:
    """Executa a interseção linear e o ajuste para um único ponto.

    Parameters
    ----------
    exterior : DataFrame
        POEs indexados por fotografia.
    photographs : sequence of str
        Identificadores distintos, com pelo menos duas fotografias, na
        ordem das observações.
    observed_pixels : array_like, shape (n, 2)
        Pares (coluna, linha) observados em px dentro do sensor.
    normal_condition_limit : float, optional
        Limite da matriz normal geométrica, distinto de condition_limit.
    **adjustment_options
        Opções nomeadas de gauss_newton, como sigma_px,
        finite_difference_step_m, optimality_tolerance_px, max_iterations
        e condition_limit.

    Returns
    -------
    dict
        Campos estáveis para status, message, converged, image_ids, XYZ em
        metros, histórico, projeções (n, 2), resíduos (2*n), jacobiana,
        métricas, diagnósticos e covariâncias. Precisões em metros seguem a
        ordem X, Y, Z, H, 3D. Campos indisponíveis valem None. Em falhas,
        point_last pode conter a última aproximação e point_adjusted fica
        indisponível junto com as covariâncias definitivas.

    Raises
    ------
    ValueError
        Entradas ou opções inválidas, incluindo fotografias duplicadas.

    Notes
    -----
    Falhas do sistema linear retornam linear_failure. Durante o ajuste são
    preservados os estados de gauss_newton. invalid_covariance indica falha
    na análise formal após a iteração. converged confirma a conclusão da
    solução e de seus diagnósticos formais, sem testar exatidão externa.
    """
    images = _photo_ids(photographs, minimum=2)
    if len(set(images)) != len(images):
        raise ValueError("Os identificadores das fotografias devem ser distintos.")
    _positive_finite(normal_condition_limit, "O limite de condição normal")
    centers, directions = build_rays(exterior, images, observed_pixels)
    observations = np.asarray(observed_pixels, dtype=float).ravel()
    result = dict(
        status=None, message=None, converged=False, image_ids=images,
        point_initial=None, point_last=None, point_adjusted=None, iteration_history=None,
        residuals_px=None, predicted_pixels=None, camera_z_m=None, in_frame=None, jacobian=None,
        covariance_prior=None, covariance_posterior=None, variance_factor=None,
        degrees_of_freedom=None, precision_prior=None, precision_posterior=None, correlation=None,
        residual_covariance=None, normalized_residuals=None, normalizable=None,
        metrics_initial=None, metrics_adjusted=None, linear_diagnostics=None, ray_diagnostics=None,
    )
    try:
        initial, linear_diagnostics = linear_intersection(
            centers, directions, condition_limit=normal_condition_limit,
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        result.update(status="linear_failure", message=str(error))
        return result

    rotations = np.stack([orientation(exterior, image)[1] for image in images])
    result.update(point_initial=initial, linear_diagnostics=linear_diagnostics,
                  ray_diagnostics={"initial": ray_distances(initial, centers, directions, rotations),
                                   "adjusted": None})

    point, history, status = gauss_newton(initial, observations, exterior, images, **adjustment_options)
    result.update(status=status, message=history["detail"].iloc[-1],
                  point_last=point, iteration_history=history)
    if "objective" in history:
        metric_names = ["ssr_px2", "objective", "rmse_col_px", "rmse_row_px",
                        "rmse_2d_px", "in_frame_count"]
        result["metrics_initial"] = history.loc[0, metric_names].to_dict()
    if status != "converged":
        return result

    sigma_px = adjustment_options.get("sigma_px", DEFAULT_SIGMA_PX)
    step_m = adjustment_options.get("finite_difference_step_m", DEFAULT_DIFFERENCE_STEP_M)
    condition_limit = adjustment_options.get("condition_limit", MAX_JACOBIAN_CONDITION_NUMBER)
    try:
        predicted, depths, in_frame = predict_observations(point, exterior, images)
        residuals = compute_residuals(observations, predicted)
        jacobian = compute_jacobian(point, exterior, images, step_m)
        prior, posterior, factor, dof, U = estimate_covariances(jacobian, residuals,
                                                               sigma_px, condition_limit)
        prior_precision = coordinate_precision(prior)
        posterior_precision = coordinate_precision(posterior)
        correlation = covariance_to_correlation(prior)
        residual_cov = residual_covariance(U, sigma_px)
        normalized, normalizable = normalized_residuals(residuals, residual_cov, sigma_px)
    except (ValueError, np.linalg.LinAlgError) as error:
        result.update(status="invalid_covariance", message=str(error))
        return result

    result.update(
        converged=True, point_adjusted=point, residuals_px=residuals,
        predicted_pixels=predicted.reshape(-1, 2), camera_z_m=depths, in_frame=in_frame,
        jacobian=jacobian, covariance_prior=prior, covariance_posterior=posterior,
        variance_factor=factor, degrees_of_freedom=dof,
        precision_prior=prior_precision, precision_posterior=posterior_precision,
        correlation=correlation, residual_covariance=residual_cov,
        normalized_residuals=normalized, normalizable=normalizable,
        metrics_adjusted=dict(reprojection_metrics(residuals, sigma_px),
                              in_frame_count=int(in_frame.sum())),
    )
    result["ray_diagnostics"]["adjusted"] = ray_distances(point, centers, directions, rotations)
    return result



def weighted_image_residuals(point, *, observations, exterior, photographs, sigma_px):
    """Return weighted image residuals for the independent SciPy check."""
    residuals, _ = evaluate_adjustment(
        point, observations, exterior, photographs, sigma_px
    )
    return residuals / sigma_px
