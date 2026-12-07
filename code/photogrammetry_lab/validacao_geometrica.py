"""Validação geométrica reprodutível do notebook 03.

Separa campanha inicial (três pares foto/ponto) da validação ampliada do
notebook 04. Não ajusta EOP, câmera ou coordenadas observadas e nunca
converte posições previstas em observações.

Arquivos de saída seguem a convenção do template CompGeoLab.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import io
import json
from contextlib import redirect_stdout, nullcontext
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

from .fotogrametria import IMAGE_IDS, CHECK_POINTS, load_eop, ground_to_pixels
from .medicao_pontos import MeasurementQueue, load_observations
from .latex_utils import save_variable_as_tex
from .build_variables_tex import build_variables_tex
from .paths import find_repository_root

# Três pares efetivamente empregados na validação inicial (não todas as
# observações que seriam coletadas posteriormente para o notebook 04).
INITIAL_TARGETS = (("I_357", 33), ("I_357", 36), ("I_574", 33))


@dataclass
class ValidationResult:
    predictions: pd.DataFrame
    coverage: pd.DataFrame
    measurements: pd.DataFrame
    status: pd.DataFrame
    residuals: pd.DataFrame
    summary: pd.DataFrame
    flagged: pd.DataFrame
    campaign: str
    observations_path: Path
    figures_dir: Path
    targets: tuple[tuple[str, int], ...]
    warning_threshold_px: float

    @property
    def pending(self) -> pd.DataFrame:
        return self.status.loc[self.status["status"] == "pendente"].copy()


def _rms(series: Iterable[float]) -> float:
    values = np.asarray(series, dtype=float)
    return float(np.sqrt(np.mean(values ** 2))) if len(values) else float("nan")


def _write_figures(result: ValidationResult) -> None:
    """Regenera os dois gráficos publicáveis; não exibe janelas interativas."""
    figures_dir = result.figures_dir
    stem_residuals = figures_dir / "03-reprojection-residuals"
    stem_modes = figures_dir / "03-orientation-comparison"
    if result.summary.empty:
        # Evita manter figuras obsoletas se as observações não estão presentes.
        for stem in (stem_residuals, stem_modes):
            for ext in ("pdf", "png"):
                stem.with_suffix(f".{ext}").unlink(missing_ok=True)
        return

    direct = result.residuals.loc[result.residuals["mode"] == "direct"]
    point_ids = sorted(direct["point_id"].unique())
    palette = plt.get_cmap("tab10")
    colors = {p: palette(i % 10) for i, p in enumerate(point_ids)}

    # Figure independente do backend interativo (não abre widgets durante cliques).
    fig = Figure(figsize=(6.5, 6), layout="constrained")
    ax = fig.subplots()
    ax.axhline(0, c="#7c8792", lw=0.8, zorder=0)
    ax.axvline(0, c="#7c8792", lw=0.8, zorder=0)
    ax.add_patch(Circle((0, 0), radius=1, ec="#a9b5c1", fill=False,
                        lw=1.0, linestyle=(0, (4, 3)), zorder=0))
    for p in point_ids:
        part = direct.loc[direct["point_id"] == p]
        color = colors[p]
        ax.scatter(part["delta_col_px"], part["delta_row_px"], s=65,
                   edgecolor="white", lw=0.8, c=[color], label=f"Ponto {p}", zorder=3)
        for row in part.itertuples():
            ax.annotate("", xy=(row.delta_col_px, row.delta_row_px), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.15,
                                        shrinkA=0, shrinkB=4, alpha=0.74))
            ax.annotate(row.image, (row.delta_col_px, row.delta_row_px),
                        xytext=(6, 5), textcoords="offset points", fontsize=8,
                        color="#364759")
    max_component = max(1.05, 1.26 * np.abs(direct[["delta_col_px", "delta_row_px"]].to_numpy()).max())
    ax.set(xlim=(-max_component, max_component), ylim=(-max_component, max_component),
           xlabel=r"Resíduo da coluna, $\Delta c$ (px)",
           ylabel=r"Resíduo da linha, $\Delta l$ (px)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.16, lw=0.6)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title("Resíduos de reprojeção — orientação $M$", loc="left", fontsize=12)
    for extension in ("pdf", "png"):
        fig.savefig(stem_residuals.with_suffix(f".{extension}"), dpi=300,
                    bbox_inches="tight", facecolor="white")
    del fig

    frame = result.summary.set_index("mode").loc[["direct", "transposed"]]
    values = frame["RMSE_2D_px"].to_numpy(dtype=float)
    fig = Figure(figsize=(5.7, 4.5), layout="constrained")
    ax = fig.subplots()
    bars = ax.bar(np.arange(2), values, width=0.52,
                  color=["#267e91", "#bd8c4f"], zorder=3)
    ax.set_xticks(np.arange(2), [r"$M$ (aulas)", r"$M^T$ (alternativa)"])
    ax.set_ylabel("RMSE bidimensional (px)")
    ax.set_title("Efeito da convenção de rotação", loc="left", fontsize=12)
    ax.grid(axis="y", alpha=0.22, zorder=0)
    if (values > 0).all():
        ax.set_yscale("log")
        ax.set_ylim(max(0.1, values.min() / 4), values.max() * 4.5)
    for bar, value in zip(bars, values):
        pos_y = value * 1.25 if (values > 0).all() else value
        ax.text(bar.get_x() + bar.get_width() / 2, pos_y,
                f"{value:,.3f} px", ha="center", va="bottom", fontsize=9)
    for extension in ("pdf", "png"):
        fig.savefig(stem_modes.with_suffix(f".{extension}"), dpi=300,
                    bbox_inches="tight", facecolor="white")
    del fig


def _write_macros(result: ValidationResult, variables_dir: Path, *, verbose: bool) -> None:
    """Publica macros da etapa 03 e descarta somente suas macros obsoletas."""
    metrics = [
        ("reproj_check_point_count", len(CHECK_POINTS), 0),
        ("reproj_photo_count", len(IMAGE_IDS), 0),
        ("reproj_predicted_inside_m", int(result.coverage["dentro_M"].sum()), 0),
        ("reproj_target_count", len(result.targets), 0),
        ("reproj_warning_threshold_px", result.warning_threshold_px, 1),
        ("reproj_observation_count", len(result.measurements), 0),
        ("reproj_pending_count", len(result.pending), 0),
        ("reproj_measured_photo_count", result.measurements["image"].nunique(), 0),
        ("reproj_measured_point_count", result.measurements["point_id"].nunique(), 0),
    ]
    if not result.summary.empty:
        bymode = result.summary.set_index("mode")
        direct = bymode.loc["direct"]
        transposed = bymode.loc["transposed"]
        metrics += [
            ("reproj_rmse_direct_two_d_px", direct["RMSE_2D_px"], 3),
            ("reproj_rmse_direct_col_px", direct["RMSE_col_px"], 3),
            ("reproj_rmse_direct_row_px", direct["RMSE_row_px"], 3),
            ("reproj_median_direct_two_d_px", direct["mediana_2D_px"], 3),
            ("reproj_max_direct_two_d_px", direct["maximo_2D_px"], 3),
            ("reproj_mean_direct_col_px", direct["media_assinada_col_px"], 3),
            ("reproj_mean_direct_row_px", direct["media_assinada_row_px"], 3),
            ("reproj_rmse_transposed_two_d_px", transposed["RMSE_2D_px"], 3),
        ]
    # Conjunto exclusivo da etapa 03: não se tocam as macros 00, 01 e 02.
    expected = {f"03_{name}.tex" for name, *_ in metrics}
    for path in variables_dir.glob("03_reproj_*.tex"):
        if path.name not in expected:
            path.unlink()
    with (redirect_stdout(io.StringIO()) if not verbose else nullcontext()):
        for name, value, precision in metrics:
            save_variable_as_tex(name, int(value) if precision == 0 else float(value),
                                 variables_dir / f"03_{name}.tex", rebuild=False,
                                 decimal_sep=".", precision=precision)
        build_variables_tex(variables_dir=variables_dir,
                            output_file=variables_dir.parent / "variables_all.tex")


def run_validation03(
    root: Path | str | None = None,
    *,
    campaign: str = "initial",
    warning_threshold_px: float = 3.0,
    verbose: bool = True,
) -> ValidationResult:
    """Processa CSV existente, salva auditoria, tabelas, figuras e LaTeX.

    initial: somente pares (I_357,33), (I_357,36), (I_574,33).
    all: todas as observações reais existentes (apenas análise exploratória;
         a validação ampliada pertence ao notebook 04).
    """
    if campaign not in ("initial", "all"):
        raise ValueError("campaign deve ser 'initial' ou 'all'")
    if warning_threshold_px <= 0 or not np.isfinite(warning_threshold_px):
        raise ValueError("warning_threshold_px deve ser positivo e finito")
    root = find_repository_root(root)
    raw_dir = root / "data" / "raw"
    out = root / "data" / "processed" / "03_validacao_pontos"
    results_dir = root / "data" / "results" / "03_validacao_pontos"
    figures_dir = root / "paper" / "figures"
    variables_dir = root / "paper" / "variables"
    obs_path = root / "data" / "processed" / "02_orientacao_exterior" / "medidas_pontos_verificacao.csv"
    for path in (out, results_dir, figures_dir, variables_dir):
        path.mkdir(parents=True, exist_ok=True)

    eop = load_eop(raw_dir)
    xyz = CHECK_POINTS[["X", "Y", "Z"]].to_numpy(float)
    records = []
    for mode in ("direct", "transposed"):
        for image_id in IMAGE_IDS:
            pixels, inside = ground_to_pixels(eop, image_id, xyz, mode=mode, lens=True)
            for i, point_id in enumerate(CHECK_POINTS["id"]):
                records.append({"mode": mode, "image": image_id, "point_id": int(point_id),
                                "col_pred": float(pixels[i, 0]), "row_pred": float(pixels[i, 1]),
                                "inside": bool(inside[i])})
    predictions = pd.DataFrame(records)
    if len(predictions) != 2 * len(IMAGE_IDS) * len(CHECK_POINTS):
        raise AssertionError("Número de projeções inesperado.")
    if not np.isfinite(predictions[["col_pred", "row_pred"]].to_numpy()).all():
        raise ValueError("A projeção produziu coordenadas não finitas.")
    predictions.to_csv(out / "projecoes_pontos_verificacao.csv", index=False)
    coverage = (predictions.pivot(index=["image", "point_id"], columns="mode", values="inside")
                .reset_index().rename(columns={"direct": "dentro_M", "transposed": "dentro_MT"}))
    coverage.to_csv(out / "presenca_prevista.csv", index=False)

    all_measurements = load_observations(obs_path)
    if campaign == "initial":
        targets = INITIAL_TARGETS
        target_index = pd.MultiIndex.from_tuples(targets, names=["image", "point_id"])
        if all_measurements.empty:
            measurements = all_measurements.copy()
        else:
            mask = pd.MultiIndex.from_frame(all_measurements[["image", "point_id"]]).isin(target_index)
            measurements = all_measurements.loc[mask].reset_index(drop=True)
    else:
        # Para a análise exploratória ampla, a fila inclui apenas pares para
        # os quais M prevê enquadramento ou que já possuem medição real.
        in_frame = predictions.loc[(predictions["mode"] == "direct") & predictions["inside"]]
        possible = set(zip(in_frame["image"], in_frame["point_id"]))
        existing = set(zip(all_measurements["image"], all_measurements["point_id"]))
        targets = tuple(sorted(possible | existing))
        measurements = all_measurements.copy()

    expected = pd.DataFrame(targets, columns=["image", "point_id"])
    if expected.empty:
        # Não exportar macros de campanha sem alvo: impede evidência vazia.
        raise ValueError("Não há pares foto/ponto candidatos.")
    direct_predictions = predictions.loc[predictions["mode"] == "direct",
                                         ["image", "point_id", "col_pred", "row_pred", "inside"]]
    status = expected.merge(direct_predictions, on=["image", "point_id"],
                            how="left", validate="one_to_one")
    status = status.merge(measurements, on=["image", "point_id"], how="left", validate="one_to_one")
    status["status"] = np.where(status["col_obs"].notna(), "medido", "pendente")
    status.to_csv(out / "plano_medicoes.csv", index=False)

    if measurements.empty:
        residuals, summary, flagged = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        for path in (out / "residuos_reprojecao.csv", out / "observacoes_revisar.csv",
                     results_dir / "resumo_rmse.csv"):
            path.unlink(missing_ok=True)
    else:
        residuals = predictions.merge(measurements, on=["image", "point_id"],
                                      how="inner", validate="many_to_one")
        if len(residuals) != 2 * len(measurements):
            raise AssertionError("Observação sem previsão correspondente.")
        residuals["delta_col_px"] = residuals["col_obs"] - residuals["col_pred"]
        residuals["delta_row_px"] = residuals["row_obs"] - residuals["row_pred"]
        residuals["error_two_d_px"] = np.hypot(residuals["delta_col_px"], residuals["delta_row_px"])
        summary = (residuals.groupby("mode").agg(
            n=("error_two_d_px", "size"),
            RMSE_col_px=("delta_col_px", _rms),
            RMSE_row_px=("delta_row_px", _rms),
            RMSE_2D_px=("error_two_d_px", _rms),
            mediana_2D_px=("error_two_d_px", "median"),
            maximo_2D_px=("error_two_d_px", "max"),
            media_assinada_col_px=("delta_col_px", "mean"),
            media_assinada_row_px=("delta_row_px", "mean"),
        ).reset_index().sort_values("RMSE_2D_px"))
        flagged = residuals.loc[(residuals["mode"] == "direct") &
                                ((residuals["error_two_d_px"] > warning_threshold_px) |
                                 (~residuals["inside"].astype(bool)))].copy()
        flagged["review_reason"] = np.where(
            ~flagged["inside"].astype(bool), "projecao_fora_da_imagem", "erro_maior_que_alerta"
        )
        residuals.to_csv(out / "residuos_reprojecao.csv", index=False)
        summary.to_csv(results_dir / "resumo_rmse.csv", index=False)
        flagged.to_csv(out / "observacoes_revisar.csv", index=False)

    result = ValidationResult(predictions, coverage, measurements, status, residuals,
                              summary, flagged, campaign, obs_path, figures_dir,
                              tuple(targets), float(warning_threshold_px))
    config = {
        "campaign": campaign,
        "observation_scope": "initial_three_pairs" if campaign == "initial" else "all_available",
        "targets": [{"image": image, "point_id": point} for image, point in targets],
        "rotation_modes": ["direct", "transposed"],
        "primary_rotation": "direct",
        "lens_correction": True,
        "eop_fixed": True,
        "zero_based_native_pixels": True,
        "warning_threshold_px": float(warning_threshold_px),
        "source_observations": obs_path.relative_to(root).as_posix(),
        "observation_count_used": int(len(measurements)),
    }
    (out / "configuracao.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_figures(result)
    _write_macros(result, variables_dir, verbose=verbose)
    if verbose:
        print(f"Campanha: {campaign} | {len(measurements)} medidas / {len(targets)} pares "
              f"| {len(result.pending)} pendentes | {len(flagged)} para revisão")
        if not summary.empty:
            for row in summary.itertuples():
                print(f"  {row.mode}: RMSE 2D = {row.RMSE_2D_px:.3f} px (n={row.n})")
        if not result.pending.empty:
            print("  Pendências: " + ", ".join(f"{r.image}/P{r.point_id}" for r in result.pending.itertuples()))
        if not flagged.empty:
            print("  Atenção: alertas indicam pontos a conferir, não rejeições automáticas.")
    return result


def _refresh_initial_measurements(image_id, point_id, _col, _row, *, root, result):
    """Update the validation results after an observation is saved."""
    refreshed = run_validation03(root, campaign="initial", warning_threshold_px=3.0, verbose=False)
    vars(result).update(vars(refreshed))
    print(f"Atualizado após {image_id}/P{point_id}. Pendentes: {len(result.pending)}")


def start_measurement_session(root, raw_dir, result, *, missing_only=True):
    """Start the guided queue and update the caller's result after each click."""
    import ipympl  # noqa: F401
    from IPython import get_ipython

    get_ipython().run_line_magic("matplotlib", "widget")
    queue = MeasurementQueue(
        raw_dir=raw_dir,
        observations_path=result.observations_path,
        eop=load_eop(raw_dir),
        targets=INITIAL_TARGETS,
        radius=220,
        on_saved=partial(_refresh_initial_measurements, root=root, result=result),
    )
    return queue.start(missing_only=missing_only)
