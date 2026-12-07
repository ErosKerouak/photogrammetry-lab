"""Campanha ampliada de validação geométrica (notebook 04).

Reprodutível, sem ajuste de EOP, sem observações sintéticas, e sem modificar
os produtos da campanha inicial 03. Requer fotogrametria.py,
medicao_pontos.py, latex_utils.py e build_variables_tex.py em code/.
"""
from __future__ import annotations

from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from datetime import datetime
from hashlib import sha256
import io
import json
import shutil

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .fotogrametria import CAM, CHECK_POINTS, IMAGE_IDS, load_eop, ground_to_pixels
from .medicao_pontos import MeasurementQueue, load_observations
from .latex_utils import save_variable_as_tex
from .build_variables_tex import build_variables_tex
from .paths import find_repository_root as repository_root
from .paths import module_path

REGION_ORDER = ("borda", "intermediaria", "interior")
REGION_LABELS = {"borda": "Borda", "intermediaria": "Intermediária", "interior": "Interior"}
POINT_COLORS = {33: "#32678c", 35: "#cc8150", 36: "#3a8c76"}


@dataclass
class ExtendedValidation:
    observations: pd.DataFrame
    plan: pd.DataFrame
    predictions: pd.DataFrame
    residuals: pd.DataFrame
    direct: pd.DataFrame
    summary: pd.DataFrame
    regions: pd.DataFrame
    correlations: pd.DataFrame
    warnings: pd.DataFrame
    root: Path
    observations_path: Path
    figures_dir: Path
    processed_dir: Path
    results_dir: Path
    threshold_px: float

    @property
    def pending(self) -> pd.DataFrame:
        return self.plan.loc[self.plan["status"] == "pendente"].copy()

    @property
    def queue_targets(self) -> tuple[tuple[str, int], ...]:
        """Priority P35, then varied photos; never include out-of-frame targets."""
        pending = self.pending.sort_values(["point_priority", "region_priority", "image"])
        return tuple((r.image, int(r.point_id)) for r in pending.itertuples())


def rms(values) -> float:
    array = np.asarray(values, float)
    return float(np.sqrt(np.mean(array**2))) if len(array) else float("nan")


def _sensor_regions(col, row):
    col, row = np.asarray(col, float), np.asarray(row, float)
    edge = np.minimum.reduce([col, row, CAM.width-1-col, CAM.height-1-row])
    fraction = edge / min(CAM.width, CAM.height)
    region = np.select([fraction < .10, fraction < .25],
                       ["borda", "intermediaria"], default="interior")
    return edge, fraction, region


def _make_predictions(eop):
    xyz = CHECK_POINTS[["X", "Y", "Z"]].to_numpy(float)
    items = []
    for mode in ("direct", "transposed"):
        for image in IMAGE_IDS:
            pixels, inside = ground_to_pixels(eop, image, xyz, mode=mode, lens=True)
            for k, point in enumerate(CHECK_POINTS.id):
                c, l = pixels[k]
                items.append(dict(image=image, point_id=int(point), mode=mode,
                                  col_pred=float(c), row_pred=float(l),
                                  inside_pred=bool(inside[k])))
    df = pd.DataFrame(items)
    if len(df) != 2 * len(IMAGE_IDS) * len(CHECK_POINTS):
        raise AssertionError("Número inesperado de projeções.")
    if not np.isfinite(df[["col_pred", "row_pred"]].to_numpy(float)).all():
        raise ValueError("Projeções inválidas ou não finitas.")
    return df


def _make_plan(predictions, observations):
    plan = predictions.loc[predictions["mode"] == "direct", [
        "image", "point_id", "col_pred", "row_pred", "inside_pred"]].copy()
    distance, fraction, region = _sensor_regions(plan.col_pred, plan.row_pred)
    plan["distancia_borda_px"] = distance
    plan["distancia_borda_frac"] = fraction
    plan["regiao"] = np.where(plan.inside_pred, region, "fora")
    plan = plan.merge(observations, on=["image", "point_id"], how="left", validate="one_to_one")
    measured = plan.col_obs.notna()
    plan["status"] = np.select([measured & ~plan.inside_pred, measured,
                                ~plan.inside_pred],
                               ["medido_fora_projecao", "medido", "fora_quadro"],
                               default="pendente")
    plan["point_priority"] = np.where(plan.point_id == 35, 0, 1)
    plan["region_priority"] = plan.regiao.map(
        {"borda": 0, "intermediaria": 1, "interior": 2, "fora": 3}).astype(int)
    return plan.sort_values(["point_priority", "region_priority", "image"]).reset_index(drop=True)


def _calculate(predictions, observations, warning_threshold_px):
    if observations.empty:
        return (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
                pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    residuals = observations.merge(predictions, on=["image", "point_id"],
                                   how="left", validate="one_to_many")
    if len(residuals) != 2 * len(observations) or residuals[["mode", "col_pred"]].isna().any().any():
        raise AssertionError("Observações sem projeção correspondente.")
    residuals["delta_col_px"] = residuals.col_obs - residuals.col_pred
    residuals["delta_row_px"] = residuals.row_obs - residuals.row_pred
    residuals["error_2d_px"] = np.hypot(residuals.delta_col_px, residuals.delta_row_px)
    summary = (residuals.groupby("mode").agg(
        n=("error_2d_px", "size"),
        bias_col_px=("delta_col_px", "mean"),
        bias_row_px=("delta_row_px", "mean"),
        RMSE_col_px=("delta_col_px", rms),
        RMSE_row_px=("delta_row_px", rms),
        RMSE_2D_px=("error_2d_px", rms),
        max_error_2d_px=("error_2d_px", "max"),
        median_error_2d_px=("error_2d_px", "median"),
    ).reset_index())
    direct = residuals.loc[residuals["mode"] == "direct"].copy()
    direct["col_normalizada"] = direct.col_obs / (CAM.width - 1)
    direct["row_normalizada"] = direct.row_obs / (CAM.height - 1)
    edge, frac, region = _sensor_regions(direct.col_obs, direct.row_obs)
    direct["distancia_borda_px"] = edge
    direct["distancia_borda_frac"] = frac
    direct["regiao"] = region
    regions = (direct.groupby("regiao").agg(
        n=("error_2d_px", "size"),
        bias_col_px=("delta_col_px", "mean"),
        bias_row_px=("delta_row_px", "mean"),
        RMSE_2D_px=("error_2d_px", rms),
    ).reindex(REGION_ORDER).dropna(subset=["n"]).reset_index())
    regions["n"] = regions["n"].astype(int)
    corrs = []
    for x in ("col_normalizada", "row_normalizada", "distancia_borda_frac"):
        for y in ("delta_col_px", "delta_row_px", "error_2d_px"):
            sub = direct[[x, y]].dropna()
            enough = len(sub) >= 6 and sub[x].nunique() >= 4 and sub[y].nunique() >= 2
            corrs.append(dict(x=x, y=y, n=len(sub),
                              r=float(sub[x].corr(sub[y])) if enough else np.nan,
                              classificacao="exploratoria" if enough else "amostra_insuficiente"))
    correlations = pd.DataFrame(corrs)
    warnings = direct.loc[(direct.error_2d_px > warning_threshold_px) |
                          (~direct.inside_pred)].copy()
    warnings["motivo"] = np.where(~warnings.inside_pred, "projecao_fora_quadro",
                                  "erro_acima_limiar_operacional")
    return residuals, direct, summary, regions, correlations, warnings


def _save_figure(fig, root, name):
    for suffix in ("pdf", "png"):
        fig.savefig(root / f"{name}.{suffix}", dpi=300, bbox_inches="tight",
                    facecolor="white")


def _plot_plan(out, fig_dir):
    fig = Figure(figsize=(8.3, 5.9), layout="constrained")
    ax = fig.subplots()
    inside = out.plan.loc[out.plan.inside_pred]
    for pid, part in inside.groupby("point_id"):
        ax.scatter(part.col_pred, part.row_pred, s=44, alpha=.40,
                   c=POINT_COLORS.get(int(pid), "#445566"),
                   label=f"P{pid}: previsão (M)", zorder=2)
    measured = out.plan.loc[out.plan.status.isin(["medido", "medido_fora_projecao"])]
    if len(measured):
        ax.scatter(measured.col_obs, measured.row_obs, s=100,
                   facecolors="none", edgecolors="black", linewidths=1.2,
                   label="Observação medida", zorder=3)
    for t, ls in ((.10, "--"), (.25, ":")):
        margin = t * min(CAM.width, CAM.height)
        ax.add_patch(Rectangle((margin, margin), CAM.width-2*margin,
                               CAM.height-2*margin, fill=False,
                               ls=ls, lw=.8, ec="#8794a2", alpha=.65))
    ax.set(xlim=(0,CAM.width), ylim=(CAM.height,0), xlabel="Coluna (px)",
           ylabel="Linha (px)", title="Planejamento das observações no sensor")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.12, lw=.5)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=2,
              frameon=False, fontsize=8)
    _save_figure(fig, fig_dir, "04-observation-plan")


def _plot_residuals(out, fig_dir):
    direct = out.direct
    fig = Figure(figsize=(7, 6), layout="constrained")
    ax = fig.subplots()
    for p, part in direct.groupby("point_id"):
        color = POINT_COLORS.get(int(p), "#445566")
        ax.scatter(part.delta_col_px, part.delta_row_px, s=67, c=color,
                   edgecolors="white", lw=.8, label=f"Ponto {p}", zorder=3)
        for row in part.itertuples():
            ax.annotate("", xy=(row.delta_col_px, row.delta_row_px), xytext=(0,0),
                        arrowprops={"arrowstyle":"->", "color": color, "lw":1,
                                    "alpha":.65, "shrinkA":0, "shrinkB":4})
            ax.annotate(row.image, xy=(row.delta_col_px, row.delta_row_px),
                        xytext=(5,4), textcoords="offset points", fontsize=8)
    ax.axhline(0,c="#7f8b99",lw=.8)
    ax.axvline(0,c="#7f8b99",lw=.8)
    bound = max(1.2, 1.38 * float(np.abs(direct[["delta_col_px", "delta_row_px"]].to_numpy()).max()))
    ax.set(xlim=(-bound,bound),ylim=(-bound,bound),xlabel=r"Resíduo em coluna, $\Delta c$ (px)",
           ylabel=r"Resíduo em linha, $\Delta l$ (px)",
           title=f"Resíduos de reprojeção (M) · n = {len(direct)}")
    ax.set_aspect("equal")
    ax.grid(alpha=.15,lw=.6)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    _save_figure(fig, fig_dir, "04-reprojection-residuals")


def _plot_sensor_errors(out, fig_dir):
    direct = out.direct
    fig = Figure(figsize=(8.5, 5.8), layout="constrained")
    ax = fig.subplots()
    cloud = ax.scatter(direct.col_obs, direct.row_obs, c=direct.error_2d_px,
                       cmap="viridis", edgecolors="white", linewidths=.75,
                       s=85, zorder=3, vmin=0)
    for row in direct.itertuples():
        ax.annotate(f"{row.image}/P{row.point_id}",
                    (row.col_obs, row.row_obs), xytext=(6,4),
                    textcoords="offset points", fontsize=7.5)
    for frac, ls in ((.10,"--"),(.25,":")):
        m = frac * min(CAM.width,CAM.height)
        ax.add_patch(Rectangle((m,m), CAM.width-2*m, CAM.height-2*m,
                               fill=False, ls=ls, lw=.85, ec="#788793",alpha=.60))
    ax.set(xlim=(0,CAM.width),ylim=(CAM.height,0),xlabel="Coluna (px)",
           ylabel="Linha (px)",title="Distribuição dos erros no sensor (M)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.1,lw=.5)
    fig.colorbar(cloud,ax=ax,label="Erro 2D de reprojeção (px)",shrink=.83)
    _save_figure(fig, fig_dir, "04-sensor-error-map")


def _plot_trends(out, fig_dir):
    direct = out.direct
    xitems = [("col_normalizada", "Coluna normalizada"),
              ("row_normalizada", "Linha normalizada"),
              ("distancia_borda_frac", "Distância relativa à borda")]
    yitems = [("delta_col_px",r"$\Delta c$ (px)"),
              ("delta_row_px",r"$\Delta l$ (px)")]
    fig = Figure(figsize=(11.2, 6.2), layout="constrained")
    axs = fig.subplots(2,3)
    cmap = {int(k): POINT_COLORS.get(int(k),"#445566") for k in direct.point_id.unique()}
    for i,(y,ylabel) in enumerate(yitems):
        for j,(x,xlabel) in enumerate(xitems):
            ax = axs[i,j]
            for p, part in direct.groupby("point_id"):
                ax.scatter(part[x], part[y], s=42, c=cmap[int(p)],
                           edgecolor="white", lw=.5)
            ax.axhline(0, c="#7d8792", lw=.8)
            ax.grid(alpha=.15)
            ax.set(xlabel=xlabel,ylabel=ylabel)
            sub = out.correlations.loc[(out.correlations.x == x) & (out.correlations.y == y)]
            if len(sub) and np.isfinite(sub.iloc[0].r):
                ax.annotate(f"r = {sub.iloc[0].r:.2f}",(.97,.94),
                            xycoords="axes fraction",ha="right",va="top",fontsize=8,
                            color="#475467")
    fig.suptitle("Diagnóstico exploratório de tendências espaciais", fontsize=12)
    _save_figure(fig, fig_dir, "04-spatial-trends")


def _plot_regional_rmse(out, fig_dir):
    if out.regions.empty:
        return
    fig = Figure(figsize=(6.8, 4.5), layout="constrained")
    ax = fig.subplots()
    pos = np.arange(len(out.regions))
    values = out.regions.RMSE_2D_px.to_numpy(float)
    bars = ax.bar(pos,values,width=.56,color="#497c94",zorder=3)
    ax.set_xticks(pos,[REGION_LABELS.get(x,x) for x in out.regions.regiao])
    ax.set(xlabel="Região do sensor (heurística)",ylabel="RMSE 2D (px)",
           title="Erros por região do sensor")
    ax.set_ylim(0,max(1.0,values.max()*1.30))
    ax.grid(axis="y",alpha=.18)
    for bar,n,val in zip(bars,out.regions.n,values):
        ax.text(bar.get_x()+bar.get_width()/2,val+.035*ax.get_ylim()[1],
                f"{val:.2f} · n={n}",ha="center",va="bottom",fontsize=9)
    _save_figure(fig,fig_dir,"04-regional-rmse")


def _macros(out, variables_dir, nominal_sigma_px, verbose=False):
    metrics = [
        ("expanded_photo_total", len(IMAGE_IDS), 0),
        ("expanded_check_point_total", len(CHECK_POINTS), 0),
        ("expanded_observation_total", len(out.observations), 0),
        ("expanded_measured_photo_total", out.observations.image.nunique(), 0),
        ("expanded_measured_point_total", out.observations.point_id.nunique(), 0),
        ("expanded_candidate_total", int(out.plan.inside_pred.sum()), 0),
        ("expanded_pending_total", len(out.pending), 0),
        ("expanded_warning_total", len(out.warnings), 0),
        ("expanded_edge_lower_fraction", .10, 2),
        ("expanded_edge_upper_fraction", .25, 2),
        ("expanded_warning_threshold_px", out.threshold_px, 1),
        ("expanded_nominal_measurement_sigma_px", nominal_sigma_px, 1),
    ]
    if not out.summary.empty:
        s = out.summary.set_index("mode")
        direct = s.loc["direct"]
        transposed = s.loc["transposed"]
        metrics += [
            ("expanded_rmse_direct_px", direct.RMSE_2D_px, 3),
            ("expanded_rmse_transposed_px", transposed.RMSE_2D_px, 3),
            ("expanded_bias_col_px", direct.bias_col_px, 3),
            ("expanded_bias_row_px", direct.bias_row_px, 3),
            ("expanded_rmse_col_px", direct.RMSE_col_px, 3),
            ("expanded_rmse_row_px", direct.RMSE_row_px, 3),
            ("expanded_max_error_px", direct.max_error_2d_px, 3),
        ]
        for region, symbol in (("borda", "border"), ("intermediaria", "intermediate"),
                               ("interior", "interior")):
            part = out.regions.loc[out.regions.regiao == region]
            if not part.empty:
                metrics += [(f"expanded_{symbol}_count", int(part.iloc[0].n), 0),
                            (f"expanded_{symbol}_rmse_px", float(part.iloc[0].RMSE_2D_px), 3)]
    variables_dir.mkdir(parents=True, exist_ok=True)
    keep = {f"04_{name}.tex" for name,_,_ in metrics}
    for previous in variables_dir.glob("04_expanded_*.tex"):
        if previous.name not in keep:
            previous.unlink()
    with nullcontext() if verbose else redirect_stdout(io.StringIO()):
        for name, val, precision in metrics:
            save_variable_as_tex(name, val, variables_dir / f"04_{name}.tex",
                                 precision=precision, decimal_sep=".", rebuild=False)
        build_variables_tex(variables_dir, variables_dir.parent / "variables_all.tex")


def backup_measurements(observations_path, backups_dir):
    """Make content-addressed backup before interactive session, if observations exist."""
    path = Path(observations_path)
    if not path.is_file():
        return None
    backups_dir = Path(backups_dir)
    backups_dir.mkdir(parents=True,exist_ok=True)
    fingerprint = sha256(path.read_bytes()).hexdigest()[:12]
    dest = backups_dir / f"medidas_backup_{fingerprint}.csv"
    if not dest.exists():
        shutil.copy2(path,dest)
    return dest


def run_validation04(root=None, *, warning_threshold_px=3.0,
                     nominal_sigma_px=.5, verbose=True) -> ExtendedValidation:
    """Reprocess recorded observations, figures and LaTeX macros in one pass.

    Only reads observation CSV; does not adjust EOP or fabricate measurements.
    Never modifies files with prefix 03 or code/03 notebook.
    """
    root = repository_root(root)
    if (not np.isfinite(warning_threshold_px) or warning_threshold_px <= 0 or
        not np.isfinite(nominal_sigma_px) or nominal_sigma_px <= 0):
        raise ValueError("Limiares e sigma nominal devem ser positivos e finitos.")
    processed_dir = root / "data/processed/04_validacao_ampliada"
    results_dir = root / "data/results/04_validacao_ampliada"
    figures_dir = root / "paper/figures"
    variables_dir = root / "paper/variables"
    obs_path = root / "data/processed/02_orientacao_exterior/medidas_pontos_verificacao.csv"
    for folder in (processed_dir, results_dir, figures_dir, variables_dir):
        folder.mkdir(parents=True,exist_ok=True)

    eop = load_eop(root / "data/raw")
    predictions = _make_predictions(eop)
    obs = load_observations(obs_path)
    plan = _make_plan(predictions, obs)
    residuals,direct,summary,regions,correlations,warnings = _calculate(
        predictions,obs,warning_threshold_px)
    out = ExtendedValidation(obs, plan, predictions, residuals, direct, summary,
                             regions, correlations, warnings, root, obs_path,
                             figures_dir, processed_dir, results_dir,warning_threshold_px)
    predictions.to_csv(processed_dir / "projecoes_pontos_verificacao.csv",index=False)
    plan.drop(columns=["point_priority","region_priority"]).to_csv(
        processed_dir / "plano_observacoes.csv", index=False)
    _plot_plan(out, figures_dir)
    outputs = {
        processed_dir/"residuos_ampliados.csv": residuals,
        processed_dir/"residuos_diretos_com_posicao.csv": direct,
        processed_dir/"correlacoes_exploratorias.csv": correlations,
        processed_dir/"observacoes_revisar.csv": warnings,
        results_dir/"resumo_ampliado.csv": summary,
        results_dir/"resumo_por_regiao.csv": regions,
    }
    for path, dataframe in outputs.items():
        if dataframe.empty:
            path.unlink(missing_ok=True)
        else:
            dataframe.to_csv(path,index=False)
    if not direct.empty:
        _plot_residuals(out,figures_dir)
        _plot_sensor_errors(out,figures_dir)
        _plot_trends(out,figures_dir)
        _plot_regional_rmse(out,figures_dir)
    else:
        for basename in ("04-reprojection-residuals","04-sensor-error-map",
                         "04-spatial-trends","04-regional-rmse"):
            for ext in ("pdf","png"):
                (figures_dir/f"{basename}.{ext}").unlink(missing_ok=True)
    _macros(out,variables_dir,nominal_sigma_px,verbose=False)
    (processed_dir/"configuracao.json").write_text(json.dumps({
        "notebook": "04-validacao_ampliada.ipynb",
        "observation_source": obs_path.relative_to(root).as_posix(),
        "eop_source": "data/raw/Pa_exte_trabalho.txt",
        "camera_source": module_path("fotogrametria"),
        "modes": ["direct","transposed"],
        "primary_mode": "direct",
        "eop_fixed": True, "lens_correction": True,
        "image_pixel_origin": "zero_based",
        "region_thresholds_fraction_of_min_dimension": [0.10,0.25],
        "warning_threshold_px": float(warning_threshold_px),
        "nominal_sigma_image_coordinate_px": float(nominal_sigma_px),
        "observation_total": int(len(obs)),
        "observations_source_is_manual": True,
        "missing_measurements_are_not_imputed": True,
    },indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    if verbose:
        print(f"Campanha 04: {len(obs)} pares observados, "
              f"{obs.image.nunique()} fotografias, {obs.point_id.nunique()} pontos.")
        print(f"Candidatos previstos dentro do quadro (M): {plan.inside_pred.sum()}; "
              f"pendentes: {len(out.pending)}; alertas: {len(warnings)}.")
        if not summary.empty:
            for row in summary.itertuples():
                print(f"  {row.mode}: RMSE 2D = {row.RMSE_2D_px:.3f} px")
    return out


def campaign_has_exploratory_coverage(result, *, min_observations, min_photos, min_points):
    """Test the operational coverage criteria before suggesting more measurements."""
    regions = set(result.regions.regiao) if not result.regions.empty else set()
    return (
        len(result.observations) >= min_observations
        and result.observations.image.nunique() >= min_photos
        and result.observations.point_id.nunique() >= min_points
        and {"borda", "intermediaria", "interior"}.issubset(regions)
    )


def _refresh_extended_measurements(image_id, point_id, _col, _row, *, root, result):
    """Update the expanded validation after an observation is saved."""
    refreshed = run_validation04(root, warning_threshold_px=3.0, nominal_sigma_px=0.5, verbose=False)
    vars(result).update(vars(refreshed))
    print(f"Atualizado após {image_id}/P{point_id}; "
          f"observações={len(result.observations)}, pendências={len(result.pending)}.")


def start_extended_measurement_session(root, raw_dir, result, *, missing_only=True):
    """Back up observations and start the expanded measurement queue."""
    import ipympl  # noqa: F401
    from IPython import get_ipython

    get_ipython().run_line_magic("matplotlib", "widget")
    old_backup = backup_measurements(result.observations_path, result.processed_dir / "backups")
    print("Backup das medidas:", old_backup or "CSV ainda inexistente")
    targets = tuple(
        (row.image, int(row.point_id)) for row in result.plan.loc[result.plan.inside_pred].itertuples()
    )
    queue = MeasurementQueue(
        raw_dir=raw_dir,
        observations_path=result.observations_path,
        eop=load_eop(raw_dir),
        targets=targets,
        radius=240,
        on_saved=partial(_refresh_extended_measurements, root=root, result=result),
    )
    return queue.start(missing_only=missing_only)
