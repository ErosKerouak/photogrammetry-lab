"""Leitura e medição interativa dos pontos de verificação fotogramétricos.

Usado por ``03-validacao_geometrica.ipynb``. As rotinas de câmera e
colinearidade permanecem em ``fotogrametria.py``.

Os caminhos são explícitos: ``raw_dir`` para as fotografias e
``observations_path`` para o CSV das medições. Nenhum diretório ``outputs/``
é assumido pelo módulo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .fotogrametria import CAM, CHECK_POINTS, IMAGE_IDS, ground_to_pixels

COLUMNS = ("image", "point_id", "col_obs", "row_obs")


def jpeg_path(image_id: str, raw_dir: str | Path) -> Path:
    image_id = str(image_id).upper()
    if image_id not in IMAGE_IDS:
        raise ValueError(f"Imagem desconhecida: {image_id}")
    path = Path(raw_dir) / f"{image_id.lower()}.jpg"
    if not path.is_file():
        raise FileNotFoundError(f"JPEG não encontrado: {path}")
    return path


def load_observations(path: str | Path) -> pd.DataFrame:
    """Carrega medições reais, verificando identidade, unicidade e limites."""
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame(columns=COLUMNS)

    df = pd.read_csv(path, float_precision="round_trip")
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes em {path}: {sorted(missing)}")
    df = df.loc[:, list(COLUMNS)].copy()
    if df.empty:
        return df

    df["image"] = df["image"].astype(str).str.strip().str.upper()
    for col in ("point_id", "col_obs", "row_obs"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df.isna().any().any():
        raise ValueError("As observações registradas não podem conter campos vazios.")
    if not np.isfinite(df[["point_id", "col_obs", "row_obs"]].to_numpy(float)).all():
        raise ValueError("As observações precisam ser finitas.")
    if (df["point_id"] % 1 != 0).any():
        raise ValueError("point_id deve ser inteiro.")
    df["point_id"] = df["point_id"].astype(int)
    if not df["image"].isin(IMAGE_IDS).all():
        raise ValueError("O CSV contém IDs de fotografias desconhecidos.")
    if not df["point_id"].isin(CHECK_POINTS["id"]).all():
        raise ValueError("O CSV contém pontos de verificação desconhecidos.")
    if df.duplicated(["image", "point_id"]).any():
        raise ValueError("Há observações duplicadas para o mesmo par fotografia/ponto.")
    if not (
        df["col_obs"].between(0, CAM.width, inclusive="left")
        & df["row_obs"].between(0, CAM.height, inclusive="left")
    ).all():
        raise ValueError("Observação fora do domínio do JPEG original.")
    return df.sort_values(["image", "point_id"]).reset_index(drop=True)


def save_observation(
    image_id: str,
    point_id: int,
    col: float,
    row: float,
    observations_path: str | Path,
) -> Path:
    """Grava (ou atualiza) uma medição real, sem alterar outras linhas."""
    image_id, point_id = str(image_id).upper(), int(point_id)
    col, row = float(col), float(row)
    if image_id not in IMAGE_IDS or point_id not in CHECK_POINTS["id"].to_numpy():
        raise ValueError("Fotografia ou ponto desconhecido.")
    if not (np.isfinite(col) and np.isfinite(row)):
        raise ValueError("Coordenadas não finitas.")
    if not (0 <= col < CAM.width and 0 <= row < CAM.height):
        raise ValueError("Coordenadas fora do JPEG original.")

    path = Path(observations_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = load_observations(path)
    df = df.loc[~((df["image"] == image_id) & (df["point_id"] == point_id))]
    new_row = pd.DataFrame([dict(image=image_id, point_id=point_id, col_obs=col, row_obs=row)])
    updated = (new_row if df.empty else pd.concat([df, new_row], ignore_index=True))
    updated = updated.sort_values(["image", "point_id"])
    temp_path = path.with_name(path.name + ".part")
    try:
        updated.to_csv(temp_path, index=False)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Medição registrada: {image_id} / P{point_id}: ({col:.2f}, {row:.2f}) px")
    return path


def _prediction(eop, image_id: str, point_id: int, mode: str) -> tuple[np.ndarray, bool]:
    point = CHECK_POINTS.loc[CHECK_POINTS["id"] == int(point_id), ["X", "Y", "Z"]]
    if len(point) != 1:
        raise ValueError(f"Ponto desconhecido: {point_id}")
    pixels, inside = ground_to_pixels(eop, image_id, point.to_numpy(dtype=float), mode=mode, lens=True)
    return pixels[0], bool(inside[0])


def show_full_photo(image_id, *, raw_dir, eop, max_size=(1600, 1100)):
    """Exibe JPEG reduzido para reconhecimento, preservando a escala de pixels."""
    from PIL import Image
    import matplotlib.pyplot as plt

    Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, CAM.width * CAM.height)
    image_id = str(image_id).upper()
    with Image.open(jpeg_path(image_id, raw_dir)) as im:
        if im.size != (CAM.width, CAM.height):
            raise ValueError(f"Dimensões inesperadas para {image_id}: {im.size}")
        im.draft("RGB", max_size)
        im.thumbnail(max_size)
        thumbnail = im.convert("RGB").copy()

    fig, ax = plt.subplots(figsize=(11, 7.2))
    ax.imshow(thumbnail, extent=(0, CAM.width, CAM.height, 0))
    for mode, color, marker, label in (
        ("direct", "#00a9bb", "o", r"$M$"),
        ("transposed", "#b954aa", "+", r"$M^T$"),
    ):
        shown_label = False
        for point_id in CHECK_POINTS["id"]:
            (c, l), inside = _prediction(eop, image_id, point_id, mode)
            if not inside:
                continue
            opts = {"facecolors": "none", "edgecolors": color} if marker == "o" else {"color": color}
            ax.scatter(c, l, marker=marker, s=90, linewidths=1.4,
                       label=label if not shown_label else None, **opts)
            shown_label = True
            ax.annotate(str(point_id), (c, l), xytext=(4, 5),
                        textcoords="offset points", color=color, fontsize=9)
    ax.set(xlim=(0, CAM.width), ylim=(CAM.height, 0), xlabel="Coluna (px)",
           ylabel="Linha (px)", title=image_id)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()
    return fig


def show_measurement_crop(
    image_id,
    point_id,
    *,
    raw_dir,
    observations_path,
    eop,
    mode="direct",
    radius=220,
    center=None,
    on_saved=None,
):
    """Exibe recorte nativo e registra clique esquerdo como observação.

    O marcador previsto nunca é salvo automaticamente. Clicar novamente
    atualiza apenas o par fotografia/ponto selecionado.
    """
    from PIL import Image
    import matplotlib.pyplot as plt

    Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, CAM.width * CAM.height)
    image_id, point_id = str(image_id).upper(), int(point_id)
    if mode not in ("direct", "transposed"):
        raise ValueError("mode deve ser 'direct' ou 'transposed'.")
    predictions = {m: _prediction(eop, image_id, point_id, m) for m in ("direct", "transposed")}
    if center is None:
        (cx, cy), inside = predictions[mode]
        if not inside:
            raise ValueError("Previsão fora do JPEG; informe center=(coluna, linha).")
    else:
        cx, cy = map(float, center)
    if not np.isfinite((cx, cy)).all():
        raise ValueError("Centro inválido.")
    radius = int(radius)
    if radius <= 0:
        raise ValueError("radius deve ser positivo.")
    left, right = max(0, int(np.floor(cx - radius))), min(CAM.width, int(np.ceil(cx + radius)))
    top, bottom = max(0, int(np.floor(cy - radius))), min(CAM.height, int(np.ceil(cy + radius)))
    if right <= left or bottom <= top:
        raise ValueError("Recorte vazio.")
    with Image.open(jpeg_path(image_id, raw_dir)) as im:
        if im.size != (CAM.width, CAM.height):
            raise ValueError(f"Dimensões inesperadas para {image_id}: {im.size}")
        crop = im.crop((left, top, right, bottom)).convert("RGB")

    fig, ax = plt.subplots(figsize=(9, 7.2))
    ax.imshow(crop, extent=(left, right, bottom, top))
    for m, color, marker, label in (
        ("direct", "#00a9bb", "o", r"Previsto $M$"),
        ("transposed", "#b954aa", "+", r"Previsto $M^T$"),
    ):
        (c, l), _ = predictions[m]
        if left <= c < right and top <= l < bottom:
            opts = {"facecolors": "none", "edgecolors": color} if marker == "o" else {"color": color}
            ax.scatter(c, l, s=95, marker=marker, linewidths=1.6, label=label, **opts)

    prior = load_observations(observations_path)
    old = prior.loc[(prior["image"] == image_id) & (prior["point_id"] == point_id)]
    mark = {"artist": None}
    if not old.empty:
        col0, row0 = old.iloc[0][["col_obs", "row_obs"]].to_numpy(float)
        if left <= col0 < right and top <= row0 < bottom:
            mark["artist"] = ax.scatter(col0, row0, c="#f0a631", s=85, marker="x", lw=1.7,
                                         label="Observado")

    ax.set(xlim=(left, right), ylim=(bottom, top), xlabel="Coluna (px)",
           ylabel="Linha (px)", title=f"{image_id} · P{point_id} — clique na feição real")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best", frameon=True, fontsize=9)
    fig.tight_layout()

    def on_click(event):
        if event.inaxes is not ax or event.button != 1 or event.xdata is None or event.ydata is None:
            return
        toolbar = getattr(fig.canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            print("Desative zoom e pan antes de clicar.")
            return
        c, l = float(event.xdata), float(event.ydata)
        if not (left <= c < right and top <= l < bottom):
            return
        save_observation(image_id, point_id, c, l, observations_path)
        if mark["artist"] is not None:
            mark["artist"].remove()
        mark["artist"] = ax.scatter(c, l, c="#f0a631", s=95, marker="x", lw=1.9)
        fig.canvas.draw_idle()
        if on_saved is not None:
            on_saved(image_id, point_id, c, l)

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()
    return fig


class MeasurementQueue:
    """Mede uma fila de pares foto/ponto, avançando após cada clique.

    A lista é filtrada contra o CSV; só abre recortes pendentes por padrão.
    Um ponto não identificável pode ser pulado sem inventar uma observação.
    É uma ferramenta interativa opcional; o pipeline numérico independe dela.
    """

    def __init__(
        self, *, raw_dir, observations_path, eop, targets, radius=220,
        on_saved=None,
    ):
        self.raw_dir = Path(raw_dir)
        self.observations_path = Path(observations_path)
        self.eop = eop
        self.targets = tuple((str(image).upper(), int(point)) for image, point in targets)
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("targets contém pares duplicados")
        self.radius = radius
        self.on_saved = on_saved
        self._figure = None
        self._index = 0
        self._queue = []
        self._active = False

    def start(self, *, missing_only=True):
        """Mostra fila no Jupyter com botões de pular e revisar os pontos.

        Usar com %matplotlib widget / ipympl. Não cria coordenadas automaticamente.
        """
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as exc:
            raise ImportError("Instale ipywidgets e ipympl no ambiente Conda.") from exc

        existing = load_observations(self.observations_path)
        saved = set(zip(existing["image"], existing["point_id"]))
        self._queue = [item for item in self.targets if not missing_only or item not in saved]
        self._index = 0
        self._active = True
        self._output = widgets.Output()
        self._label = widgets.HTML()
        self._message = widgets.HTML()
        self._skip_button = widgets.Button(description="Pular: não identificável",
                                           button_style="warning", icon="forward")
        self._skip_button.on_click(lambda _: self._advance())
        self._review_button = widgets.Button(description="Revisar todas", icon="refresh")
        self._review_button.on_click(lambda _: self.start(missing_only=False))
        self._ui = widgets.VBox([self._label, self._message,
                                 widgets.HBox([self._skip_button, self._review_button]),
                                 self._output])
        display(self._ui)
        self._display_next()
        return self

    def _advance(self):
        import matplotlib.pyplot as plt
        if self._figure is not None:
            plt.close(self._figure)
            self._figure = None
        self._index += 1
        self._display_next()

    def _on_click_saved(self, image_id, point_id, col, row):
        if not self._active:
            return
        if self.on_saved is not None:
            try:
                self.on_saved(image_id, point_id, col, row)
                self._message.value = (
                    f"<span style='color:green'>Registrado {image_id}/P{point_id}; "
                    "produtos recalculados.</span>"
                )
            except Exception as exc:
                self._message.value = (
                    f"<span style='color:#b91c1c'>Medição salva, mas o recálculo falhou: "
                    f"{type(exc).__name__}: {exc}</span>"
                )
        self._advance()

    def _display_next(self):
        if not self._active:
            return
        if self._index >= len(self._queue):
            self._label.value = "<b>Fila concluída.</b>"
            self._skip_button.disabled = True
            with self._output:
                self._output.clear_output(wait=True)
                print("As observações foram mantidas no CSV. Pontos pulados permanecem pendentes.")
            self._active = False
            return
        image_id, point_id = self._queue[self._index]
        self._label.value = (f"<b>{self._index + 1}/{len(self._queue)}</b> "
                             f"— {image_id} / P{point_id}")
        with self._output:
            self._output.clear_output(wait=True)
            try:
                self._figure = show_measurement_crop(
                    image_id, point_id, raw_dir=self.raw_dir,
                    observations_path=self.observations_path, eop=self.eop,
                    mode="direct", radius=self.radius,
                    on_saved=self._on_click_saved,
                )
            except Exception as exc:
                self._figure = None
                print(f"Não foi possível abrir {image_id} / P{point_id}: {exc}")
                print("Use Pular para continuar; não haverá registro fictício.")
