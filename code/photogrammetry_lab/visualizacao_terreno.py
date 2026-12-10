"""Create comparable scientific plots and a regional seed review interface."""

from dataclasses import asdict, dataclass
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd
import shapely

from .caracterizacao_terreno import open_vertices
from .etapa_09a import STAGE, analysis_reference, cell_references, input_cloud, load_arrays
from .filtragem_nuvens import _publish_artifact
from .notebook_display import display_figure_preview
from .plotting import save_figure_pair, plot_polygon_boundaries
from .sementes_terreno import (
    DECISIONS,
    EXPLORATORY_CRITERIA,
    PURPOSES,
    SeedReview,
    _read_vertices,
    sensitivity,
)
from .armazenamento import file_record, locked_update

MAPS = {
    "density": ("Densidade (pontos/m²)", "magma"),
    "z_min": ("Cota mínima (m)", "terrain"),
    "z_p05": ("Cota P5 (m)", "terrain"),
    "z_p10": ("Cota P10 (m)", "terrain"),
    "z_p25": ("Cota P25 (m)", "terrain"),
    "z_p50": ("Mediana (m)", "terrain"),
    "z_p95": ("Cota P95 (m)", "terrain"),
    "z_mad": ("MAD bruto (m)", "magma"),
    "z_iqr": ("Amplitude interquartil (m)", "magma"),
    "z_p95_p05": ("Amplitude P5–P95 (m)", "magma"),
    "local3_delta_median": ("Mediana menos vizinhança 3 × 3 (m)", "coolwarm"),
    "local3_neighbors": ("Vizinhos ocupados 3 × 3", "viridis"),
    "vertical_peaks": ("Picos com suporte", "cividis"),
}


@dataclass(frozen=True)
class Profile:
    name: str
    start: tuple
    end: tuple
    width_metres: float
    reference: str

    def __post_init__(self):
        coords = np.asarray((self.start, self.end), dtype=float)
        if (
            not re.fullmatch("[a-z0-9-]+", self.name)
            or coords.shape != (2, 2)
            or not np.isfinite(coords).all()
            or np.array_equal(coords[0], coords[1])
            or not np.isfinite(self.width_metres)
            or self.width_metres <= 0
        ):
            raise ValueError("O perfil precisa de uma faixa positiva e de dois extremos distintos.")

    @property
    def vector(self):
        return np.asarray(self.end) - self.start

    @property
    def length(self):
        return float(np.linalg.norm(self.vector))

    def record(self):
        dx, dy = self.vector
        return asdict(self) | {
            "azimuth_degrees_from_local_y": float(np.degrees(np.arctan2(dx, dy)) % 360),
            "length_metres": self.length,
        }


# The transects cross the archived 08H E01 outline and the C02 kept-tail cells.
DEFAULT_PROFILES = (
    Profile(
        "entorno-e01",
        (1345.0, 956.0),
        (1430.0, 956.0),
        6.0,
        "08H C08 · mapa em planta e contorno E01, referência visual de localização",
    ),
    Profile(
        "cauda-inferior",
        (1428.0, 941.5),
        (1470.0, 941.5),
        6.0,
        "08H C02 · agrupamento 21 abaixo de P0,1 bruto · i 1464–1468, j 937–945",
    ),
    Profile(
        "cauda-superior",
        (1374.0, 977.0),
        (1374.0, 1035.0),
        6.0,
        "08H C02 · agrupamento 22 acima de P99,9 bruto · i 1372–1375, j 999–1004",
    ),
)


def profile_points(review, profile, *, include_indices=False):
    """Measure all vertices in a finite-width XY strip, optionally returning their PLY indices."""
    grid = review.plan.grid
    _, _, x, y = grid.cells()
    u = profile.vector / profile.length
    v = np.array((-u[1], u[0]))
    centers = np.column_stack((x - profile.start[0], y - profile.start[1]))
    along, across = centers @ u, np.abs(centers @ v)
    margin = grid.cell / np.sqrt(2)
    keys = np.flatnonzero(
        (along >= -margin)
        & (along <= profile.length + margin)
        & (across <= profile.width_metres / 2 + margin)
        & (review.arrays["count"] > 0)
    )
    refs, starts = cell_references(review.analysis, review.arrays)
    lengths = starts[keys + 1] - starts[keys]
    positions = (
        np.repeat(starts[keys], lengths)
        + np.arange(lengths.sum())
        - np.repeat(np.cumsum(lengths) - lengths, lengths)
    )
    path, source, keep = input_cloud(review.plan, review.name)
    distance, height, indices = [], [], []
    size = review.plan.settings.block_size
    with open_vertices(path, source) as reader:
        for start in range(0, len(positions), size):
            group = _read_vertices(reader, refs[positions[start : start + size]], keep)
            xyz = group.xyz
            offset = xyz[:, :2].astype(float) - profile.start
            chainage = offset @ u
            strip = (
                (chainage >= 0)
                & (chainage <= profile.length)
                & (np.abs(offset @ v) <= profile.width_metres / 2)
            )
            distance.append(chainage[strip])
            height.append(xyz[strip, 2])
            if include_indices:
                indices.append(group.indices[strip])
    if include_indices:
        if not distance:
            return np.empty(0), np.empty(0), np.empty(0, dtype=np.int64)
        return np.concatenate(distance), np.concatenate(height), np.concatenate(indices)
    if not distance:
        return np.empty(0), np.empty(0)
    return np.concatenate(distance), np.concatenate(height)


def profile_table(profile, distance, height, step_metres):
    keys = np.minimum(
        np.floor(distance / step_metres).astype(np.int64),
        max(0, int(np.ceil(profile.length / step_metres)) - 1),
    )
    order = np.argsort(keys, kind="stable")
    keys, z = keys[order], height[order]
    segments, starts = np.unique(keys, return_index=True)
    rows = []
    stops = np.r_[starts[1:], len(keys)][: len(starts)]
    for key, start, stop in zip(segments, starts, stops, strict=True):
        values = z[start:stop]
        p05, median, p95 = np.percentile(values, (5, 50, 95))
        rows.append(
            dict(
                distance_m=(key * step_metres + min((key + 1) * step_metres, profile.length)) / 2,
                count=len(values),
                minimum=float(values.min()),
                p05=p05,
                median=median,
                p95=p95,
                maximum=float(values.max()),
            )
        )
    return pd.DataFrame(rows, columns=("distance_m", "count", "minimum", "p05", "median", "p95", "maximum"))


def _map_axes(ax, grid):
    ax.set(
        xlim=grid.extent[:2],
        ylim=grid.extent[2:],
        xlabel="X local (m)",
        ylabel="Y local (m)",
        aspect="equal",
    )
    for geometry, style in ((grid.context, ":"), (grid.main, "--")):
        plot_polygon_boundaries(ax, geometry, color=".35", linewidth=0.65, linestyle=style)


def _rgb(ax, grid, arrays):
    pixels = np.nan_to_num(arrays["rgb"] / 255)
    alpha = np.isfinite(arrays["rgb"]).all(axis=1)
    rgba = np.column_stack([pixels.clip(0, 1), alpha.astype(float)])
    ax.imshow(rgba.reshape((*grid.shape, 4)), origin="lower", extent=grid.extent, interpolation="nearest")
    _map_axes(ax, grid)


def _limits(arrays):
    output = {}
    for key in MAPS:
        pool = np.concatenate([values[key][np.isfinite(values[key])] for values in arrays.values()])
        if key == "local3_neighbors":
            output[key] = Normalize(0, 8)
            continue
        if key == "local3_delta_median":
            bound = float(np.quantile(np.abs(pool), 0.98)) if len(pool) else 1.0
            output[key] = TwoSlopeNorm(0, -max(0.01, bound), max(0.01, bound))
            continue
        low, high = np.percentile(pool, [2, 98]) if len(pool) else (0.0, 1.0)
        if high <= low:
            low, high = low - 0.5, high + 0.5
        output[key] = Normalize(float(low), float(high))
    return output


def _panel(ax, grid, values, norm, cmap):
    colormap = plt.get_cmap(cmap).with_extremes(bad="#ececec", under="#59286e", over="#e47048")
    image = ax.imshow(
        values.reshape(grid.shape),
        origin="lower",
        extent=grid.extent,
        interpolation="nearest",
        norm=norm,
        cmap=colormap,
    )
    _map_axes(ax, grid)
    return image


def _save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    try:
        return save_figure_pair(fig, directory, name)
    finally:
        plt.close(fig)


def _characterization_figures(grid, name, values, norms, proposed, directory):
    for group, keys in (
        ("cotas", ("rgb", "density", "z_min", "z_p05", "z_p10", "z_p25", "z_p50", "z_p95")),
        (
            "suporte",
            (
                "z_mad",
                "z_iqr",
                "z_p95_p05",
                "local3_delta_median",
                "local3_neighbors",
                "vertical_peaks",
                "proposed",
                "low_support",
            ),
        ),
    ):
        fig, axes = plt.subplots(2, 4, figsize=(15, 8.5), layout="constrained")
        for ax, key in zip(axes.flat, keys, strict=True):
            if key == "rgb":
                _rgb(ax, grid, values)
                title = "RGB médio"
            elif key in {"proposed", "low_support"}:
                _rgb(ax, grid, values)
                selected = np.flatnonzero(proposed if key == "proposed" else values["low_support"])
                _, _, x, y = grid.cells(selected)
                ax.scatter(x, y, marker="s", s=2, color="#ff812b", rasterized=True)
                title = "Propostas para revisão" if key == "proposed" else "Baixo número de pontos"
            else:
                title, cmap = MAPS[key]
                image = _panel(ax, grid, values[key], norms[key], cmap)
                fig.colorbar(image, ax=ax, extend="both", shrink=0.7)
            ax.set_title(title)
        fig.suptitle(f"{name} · faixa robusta para visualização · valores fora da escala em roxo e laranja")
        _save(fig, directory, f"09a-{name.lower()}-{group}")


def _comparison_figures(plan, reviews, norms, directory):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for name, review in reviews.items():
        hist = load_arrays(review.analysis, "vertical_histograms.npz")
        bins, counts = hist["integral_bins"], hist["integral_counts"]
        ax.plot(
            bins * plan.settings.vertical_bin_metres,
            counts / counts.sum(),
            label=name,
            drawstyle="steps-post",
        )
    ax.set(xlabel="Cota local (m)", ylabel="Fração por classe", yscale="log")
    ax.legend(ncol=4)
    _save(fig, directory, "09a-distribuicao-de-cotas")
    fig, axes = plt.subplots(
        2, len(reviews), figsize=(3.3 * len(reviews), 7), squeeze=False, layout="constrained"
    )
    for column, (name, review) in enumerate(reviews.items()):
        for row, field in enumerate(("z_p10", "z_iqr")):
            ax = axes[row, column]
            image = _panel(ax, plan.grid, review.arrays[field], norms[field], MAPS[field][1])
            ax.set_title(f"{name} · {MAPS[field][0]}")
        fig.colorbar(image, ax=axes[1, column], extend="both", shrink=0.7)
    fig.colorbar(axes[0, 0].images[0], ax=axes[0], extend="both", shrink=0.7)
    _save(fig, directory, "09a-comparacao-altimetrica")


def _profile_figure(profile, data, grid):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), layout="constrained", height_ratios=(1, 2))
    axes[0].plot(
        [profile.start[0], profile.end[0]], [profile.start[1], profile.end[1]], color="#aa521a", linewidth=2
    )
    _map_axes(axes[0], grid)
    for name, (distance, height, table) in data.items():
        points = np.linspace(0, len(distance) - 1, min(3500, len(distance)), dtype=int)
        if len(points):
            points = np.unique(np.r_[points, height.argmin(), height.argmax()])
            axes[1].scatter(
                distance[points], height[points], s=3, alpha=0.22, rasterized=True, label=f"{name} amostra"
            )
            axes[1].plot(table.distance_m, table["median"], linewidth=1.1, label=f"{name} mediana")
    axes[1].set(xlim=(0, profile.length), xlabel="Distância ao início (m)", ylabel="Cota local (m)")
    if axes[1].has_data():
        axes[1].legend(ncol=3, fontsize=8)
    fig.suptitle(f"{profile.name} · largura {profile.width_metres:g} m")
    return fig


def diagnostic_report(plan, analyses, *, criteria_name="intermediario", profiles=()):
    """Render diagnostic snapshots outside the scientific checkpoint."""
    if not analyses:
        return None
    criteria = EXPLORATORY_CRITERIA[criteria_name]
    profiles = tuple(profiles)
    request = dict(
        stage="09a_diagnostics",
        analyses={name: analysis_reference(plan, run) for name, run in sorted(analyses.items())},
        combination=criteria_name,
        criteria=asdict(criteria),
        profiles=[p.record() for p in profiles],
        code=file_record(Path(__file__))["sha256"],
    )

    def build(work, _):
        figures, tables = work / "figures", work / "tables"
        tables.mkdir()
        reviews = {name: SeedReview(plan, run, criteria=criteria) for name, run in analyses.items()}
        norms = _limits({name: review.arrays for name, review in reviews.items()})
        for name, review in reviews.items():
            sensitivity(review.analysis, review.arrays).to_csv(
                tables / f"{name}-sensibilidade.csv", index=False
            )
            _characterization_figures(plan.grid, name, review.arrays, norms, review.proposed, figures)
        _comparison_figures(plan, reviews, norms, figures)
        for profile in profiles:
            data = {}
            for name, review in reviews.items():
                distance, height = profile_points(review, profile)
                table = profile_table(profile, distance, height, plan.settings.cell_metres)
                table.to_csv(tables / f"{name}-{profile.name}.csv", index=False)
                data[name] = (distance, height, table)
            _save(_profile_figure(profile, data, plan.grid), figures, f"09a-{profile.name}")
        if profiles:
            fig, axes = plt.subplots(
                len(profiles), 1, figsize=(8, 2.7 * len(profiles)), layout="constrained", squeeze=False
            )
            for ax, profile in zip(axes[:, 0], profiles, strict=True):
                for name, review in reviews.items():
                    line = shapely.LineString((profile.start, profile.end))
                    swath = line.buffer(profile.width_metres / 2, cap_style="flat")
                    _, keys = review.select(swath)
                    bins, counts = review.histogram(keys)
                    if len(bins):
                        ax.plot(bins, counts / counts.sum(), drawstyle="steps-post", label=name)
                ax.set(
                    title=f"{profile.name} · células com centro na faixa",
                    xlabel="Cota local (m)",
                    ylabel="Fração por classe",
                )
                if ax.has_data():
                    ax.legend()
            _save(fig, figures, "09a-populacoes-verticais")
        return dict(experiments=list(reviews), profiles=len(profiles), exploratory=True)

    with locked_update(plan.paths, plan.diagnostics / ".reports-update"):
        return _publish_artifact(plan.diagnostics / "reports", request, build)


class SeedReviewWidget:
    """Select a cell or polygon and record a human interpretation of its population."""

    def __init__(self, review):
        import ipywidgets as widgets
        from matplotlib.widgets import PolygonSelector
        from .interface_contornos import widget_figure

        self.review = review
        self.figure, self.ax = widget_figure()
        self.frame = widgets.Output()
        self.selection = None
        self.mode = widgets.Dropdown(options=("Célula", "Polígono"), description="Seleção")
        self.layer = widgets.Dropdown(
            options=(
                ("RGB", "rgb"),
                ("Cota mediana", "z_p50"),
                ("P10", "z_p10"),
                ("Amplitude interquartil", "z_iqr"),
            ),
            description="Mapa",
        )
        self.decision = widgets.Dropdown(
            options=tuple(
                zip(
                    ("Pendente", "Terreno confirmado", "Não terreno", "Ambíguo", "Não amostrado", "Adiado"),
                    DECISIONS,
                    strict=True,
                )
            ),
            description="Decisão",
        )
        self.purpose = widgets.Dropdown(
            options=tuple(
                zip(
                    ("Superfície inicial", "Validação reservada", "Revisão complementar"),
                    PURPOSES,
                    strict=True,
                )
            ),
            description="Finalidade",
        )
        self.reviewer = widgets.Text(description="Revisor")
        self.notes = widgets.Textarea(description="Justificativa")
        self.proposed_only = widgets.Checkbox(value=True, description="Células propostas")
        self.interval = widgets.Text(description="Faixa Z (m)", placeholder="mínimo, máximo")
        self.message = widgets.Label(value="Selecione uma célula ou um polígono.")
        self.layers = widgets.HBox([self.mode, self.layer])
        histogram, profile = widgets.Button(description="Histograma"), widgets.Button(
            description="Perfil local"
        )
        histogram.on_click(self._histogram)
        profile.on_click(self._profile)
        controls = [self.layers, self.figure.canvas, widgets.HBox([histogram, profile]), self.frame]
        if review.policy:
            save = widgets.Button(description="Registrar decisão", button_style="primary")
            save.on_click(self._save)
            controls.extend(
                [
                    widgets.HBox([self.purpose, self.decision]),
                    self.proposed_only,
                    self.interval,
                    self.reviewer,
                    self.notes,
                    save,
                ]
            )
        self.control = widgets.VBox([*controls, self.message])
        self.selector_class = PolygonSelector
        self.selector = None
        self.figure.canvas.mpl_connect("button_press_event", self._click)
        self.mode.observe(self._change_mode, names="value")
        self.layer.observe(self._change_layer, names="value")
        self._draw()

    def show(self):
        from IPython.display import display

        display(self.control)

    def _change_layer(self, _):
        self._draw()

    def _change_mode(self, _):
        self.selection = None
        self._draw()

    def _draw(self):
        if self.selector is not None:
            self.selector.disconnect_events()
        self.ax.clear()
        review = self.review
        grid, data = review.plan.grid, review.arrays
        if self.layer.value == "rgb":
            _rgb(self.ax, grid, data)
        else:
            key = self.layer.value
            _panel(self.ax, grid, data[key], _limits({review.name: data})[key], MAPS[key][1])
        _, _, x, y = grid.cells(np.flatnonzero(review.proposed))
        self.ax.scatter(x, y, s=4, color="#ff9b42", marker="s", label="Propostas", rasterized=True)
        if review.policy:
            decisions = review.decisions()
            latest, held_out = review.selections(decisions)
            state = np.full(grid.size, "", dtype="U17")
            for _, decision in decisions:
                if decision["purpose"] != "validation":
                    state[decision["cells"]] = decision["decision"]
            overlays = (
                (list(latest), "#2eaa77", "Terreno confirmado"),
                (np.flatnonzero(held_out), "#2b73ba", "Validação reservada"),
                (np.flatnonzero((state == "ambiguous") & ~held_out), "#9a55ac", "Ambígua"),
                (np.flatnonzero((state == "non_ground") & ~held_out), "#c04f52", "Não terreno"),
            )
            for keys, color, label in overlays:
                if len(keys):
                    _, _, x, y = grid.cells(np.asarray(keys))
                    self.ax.scatter(x, y, s=6, color=color, marker="s", label=label, rasterized=True)
        if self.selection is not None:
            plot_polygon_boundaries(self.ax, self.selection, color="red", linewidth=1.4)
        self.ax.set_title(review.name)
        self.ax.legend(loc="upper right", fontsize=8)
        self.selector = self.selector_class(self.ax, self._polygon)
        self.selector.set_active(self.mode.value == "Polígono")
        self.figure.canvas.draw_idle()

    def _click(self, event):
        if (
            self.mode.value != "Célula"
            or event.inaxes != self.ax
            or event.button != 1
            or event.xdata is None
        ):
            return
        x, y = (
            np.asarray((event.xdata, event.ydata)) - self.review.plan.grid.origin
        ) / self.review.plan.grid.cell
        self.selection, _ = self.review.select((int(np.floor(x)), int(np.floor(y))))
        self._draw()

    def _polygon(self, vertices):
        polygon = shapely.Polygon(vertices)
        if polygon.is_valid and polygon.area > 0:
            self.selection = polygon
            self._draw()
        else:
            self.message.value = "Selecione um polígono válido."

    def _save(self, _):
        if self.selection is None:
            self.message.value = "Selecione a região."
            return
        try:
            bounds = (
                [float(value.strip()) for value in self.interval.value.split(",")]
                if self.interval.value.strip()
                else None
            )
            saved = self.review.record(
                self.selection,
                decision=self.decision.value,
                purpose=self.purpose.value,
                reviewer=self.reviewer.value,
                notes=self.notes.value,
                proposed_only=self.proposed_only.value,
                z_bounds=bounds,
            )
            self.message.value = f"Decisão registrada · {saved[:12]}"
            self._draw()
        except (OSError, ValueError) as failure:
            self.message.value = str(failure)

    def _histogram(self, _):
        if self.selection is None:
            self.message.value = "Selecione a região."
            return
        _, keys = self.review.select(self.selection)
        bins, counts = self.review.histogram(keys)
        with self.frame:
            self.frame.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
            ax.bar(bins, counts, width=self.review.plan.settings.vertical_bin_metres, align="edge")
            if len(keys) == 1 and self.review.proposed[keys[0]]:
                lower, upper = (
                    self.review.arrays[field][keys[0]] for field in ("band_z_min", "band_z_max")
                )
                ax.axvspan(lower, upper, color="#f88d39", alpha=0.25, label="População proposta")
                ax.legend()
            ax.set(
                title=f"{len(keys)} células · {counts.sum():,} pontos",
                xlabel="Cota local (m)",
                ylabel="Pontos mantidos",
            )
            display_figure_preview(fig)

    def _profile(self, _):
        if self.selection is None:
            self.message.value = "Selecione a região."
            return
        x0, y0, x1, y1 = self.selection.bounds
        center = (y0 + y1) / 2
        profile = Profile(
            "perfil-local", (x0, center), (x1, center), y1 - y0, "faixa da região selecionada"
        )
        try:
            distance, height = profile_points(self.review, profile)
            table = profile_table(profile, distance, height, self.review.plan.settings.cell_metres)
        except (OSError, ValueError) as failure:
            self.message.value = str(failure)
            return
        with self.frame:
            self.frame.clear_output(wait=True)
            display_figure_preview(
                _profile_figure(
                    profile, {self.review.name: (distance, height, table)}, self.review.plan.grid
                )
            )


def _coverage_figure(plan, runs, maximum_distance):
    columns = min(4, len(runs))
    rows = (len(runs) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(3.5 * columns, 3.8 * rows), squeeze=False, layout="constrained"
    )
    for ax, (name, run) in zip(axes.flat, runs.items()):
        grid = plan.grid
        with np.load(run.directory / "ground_seed_support.npz", allow_pickle=False) as data:
            image = _panel(ax, grid, data["distance"], Normalize(0, maximum_distance), "viridis")
            _, _, x, y = grid.cells(np.flatnonzero(data["held_out"]))
            ax.scatter(x, y, s=3, marker="s", color="#8dc8ff", label="Validação reservada", rasterized=True)
        seeds = run.table("ground_seeds")
        ax.scatter(seeds.x, seeds.y, s=2, color="#151515", label="Sementes", rasterized=True)
        fraction = run.manifest["result"]["supported_main_fraction"]
        ax.set_title(f"{name} · {len(seeds):,} sementes · {fraction:.1%} da área avaliada")
    for ax in list(axes.flat)[len(runs) :]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="upper right", fontsize=7)
    fig.colorbar(
        image,
        ax=[ax for ax in axes.flat if ax.get_visible()],
        extend="max",
        shrink=0.8,
        label="Distância à semente mais próxima (m)",
    )
    return fig


def seed_report(plan, *, for_article=False, publish=False):
    """Consolidate approved seed coverage and optionally promote the complete article bundle."""
    from .latex_utils import save_variable_as_tex
    from .publicacao import ArticlePublisher, article_files
    from .sementes_terreno import _approved_run, load_seed_policy, stage_status

    plan.require_ready()
    if publish:
        for_article = True
    _, eligibility, blockers = stage_status(plan)
    if for_article and not eligibility["inputs_ready_for_09b"]:
        raise ValueError(
            "A preparação do artigo requer as oito revisões concluídas e com suporte suficiente. "
            + " | ".join(blockers)
        )
    policy = load_seed_policy(plan)
    if not policy:
        return None
    runs = {
        name: run
        for name, source in plan.sources.items()
        if (run := _approved_run(plan.paths, name, source)) is not None
    }
    if not runs:
        return None
    request = dict(
        stage="09a_approved_seed_report",
        approved={name: analysis_reference(plan, run) for name, run in runs.items()},
        policy_id=policy["policy_id"],
        for_article=for_article,
        code=file_record(Path(__file__))["sha256"],
    )

    def build(work, _):
        rows = [{"experiment_id": name, **run.manifest["result"]} for name, run in runs.items()]
        tables = work / "tables"
        tables.mkdir()
        pd.DataFrame(rows).to_csv(tables / "cobertura.csv", index=False)
        fig = _coverage_figure(plan, runs, policy["distance_metres"])
        _save(fig, work / "figures", "09a-cobertura-sementes")
        if for_article:
            values = dict(
                cell_metres=plan.settings.cell_metres,
                experiment_count=len(rows),
                approved_seed_count=sum(row["seed_count"] for row in rows),
                represented_cell_count=sum(row["represented_cells"] for row in rows),
                minimum_supported_main_percent=100 * min(row["supported_main_fraction"] for row in rows),
                coverage_distance_metres=policy["distance_metres"],
            )
            for name, value in values.items():
                save_variable_as_tex(
                    f"terrain_characterization_{name}",
                    value,
                    work / "variables" / f"09a_{name}.tex",
                    rebuild=False,
                )
        return dict(approved_experiments=list(runs), **eligibility)

    base = plan.paths.publication(STAGE) / "bundles" if for_article else plan.diagnostics / "reports"
    with locked_update(plan.paths, plan.diagnostics / ".reports-update"):
        report = _publish_artifact(base, request, build)
    if for_article:
        publisher = ArticlePublisher(plan.paths.root)
        candidate = publisher.prepare(
            "09a", report.directory, article_files(report.manifest["products"]), manifest=report.path
        )
        if publish:

            def approval():
                _, current, _ = stage_status(plan)
                active = {
                    name: analysis_reference(plan, run)
                    for name, source in plan.sources.items()
                    if (run := _approved_run(plan.paths, name, source)) is not None
                }
                if current["inputs_ready_for_09b"] and active == request["approved"]:
                    states = [item.manifest["request"]["approval"] for item in runs.values()]
                    return (
                        "approved_with_limitations" if "approved_with_limitations" in states else "approved"
                    )
                return "pending"

            publisher.publish(candidate, approval_check=approval)
    return report
