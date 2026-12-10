"""Record independent planimetric observations from clicks on the orthophoto."""

import numpy as np
import rasterio
from rasterio.windows import Window
import shapely

from .fotogrametria import CHECK_POINTS
from .interpolacao_terreno import bilinear_at_centers
from .ortorretificacao import IMAGE_CODES, PRODUCTS, read_terrain
from .revisao_classificacao import _read_decision, _reference, _save_decision, _text


def _point(point_id):
    rows = CHECK_POINTS.loc[CHECK_POINTS["id"] == point_id, ["X", "Y", "Z"]]
    if len(rows) != 1:
        raise ValueError("Ponto de verificação desconhecido.")
    return tuple(rows.iloc[0].to_numpy(float))


def _in_domain(plan, x, y):
    return bool(shapely.intersects_xy(plan.regions["context"], x, y))


def _point_folder(plan, name, run, point_id):
    return plan.diagnostics / "check_points" / name / run.id / f"P{point_id}"


def _observation(plan, name, run, point_id):
    directory = _point_folder(plan, name, run, point_id)
    record = _read_decision(plan.paths, directory / "current.json", directory)
    if record is None:
        return None
    value, path = record
    if (value["stage"] != "10_independent_planimetric_check" or value["experiment"] != name
            or value["point_id"] != point_id or value["orthophoto"] != _reference(plan.paths, run.path)):
        raise ValueError("A medição independente está vinculada a outra ortofoto ou feição.")
    return value, path


def point_inventory(plan, runs):
    """List surveyed targets, keeping domain tests and actual observations explicit."""
    rows = []
    for name, run in sorted(runs.items()):
        with rasterio.open(run.directory / PRODUCTS["orthophoto_source"]) as ortho_sources:
            for point_id in CHECK_POINTS["id"].to_numpy(int):
                x, y, _ = _point(int(point_id))
                inside = _in_domain(plan, x, y)
                ref_valid = False
                if inside:
                    row, col = plan.grid.pixel(x, y)
                    ref_valid = bool(ortho_sources.read(1, window=Window(col, row, 1, 1))[0, 0])
                observation = _observation(plan, name, run, int(point_id))
                status = observation[0]["status"] if observation else ("pending" if inside else "outside_domain")
                row = dict(
                    experiment=name, run=run.id, point_id=int(point_id), status=status,
                    inside_main=bool(shapely.intersects_xy(plan.regions["main"], x, y)),
                    inside_context=inside, reference_pixel_valid=ref_valid,
                )
                if observation:
                    value, path = observation
                    row.update({key: value[key] for key in (
                        "x_m", "y_m", "delta_x_m", "delta_y_m", "distance_m", "image",
                        "view_angle_deg", "terrain_z_m", "reviewer", "notes"
                    )}, observation_manifest=plan.paths.relative(path))
                rows.append(row)
    return rows


def check_point_references(plan, rows):
    return {f'{row["experiment"]}/P{row["point_id"]}': _reference(plan.paths, plan.paths.path(row["observation_manifest"]))
            for row in rows if "observation_manifest" in row}


def record_check_point(plan, name, point_id, *, xy=None, status, reviewer, notes):
    """Confirm a click or report that the feature could not be identified."""
    from .revisao_ortofotos import collect_runs

    plan.require_ready()
    runs, _ = collect_runs(plan, "production")
    if name not in runs:
        raise ValueError("A ortofoto deve pertencer à produção da política revisada.")
    run = runs[name]
    x_ref, y_ref, _ = _point(point_id)
    if not _in_domain(plan, x_ref, y_ref):
        raise ValueError("O ponto de verificação está fora do domínio comum.")
    if status not in {"measured", "not_identifiable"} or (xy is None) != (status == "not_identifiable"):
        raise ValueError("Confirme a posição clicada ou informe a impossibilidade de identificação.")
    record = dict(
        stage="10_independent_planimetric_check", experiment=name, point_id=int(point_id), status=status,
        orthophoto=_reference(plan.paths, run.path), reviewer=_text(reviewer, "o revisor"),
        notes=_text(notes, "as observações sobre a identificação"),
        x_m=None, y_m=None, delta_x_m=None, delta_y_m=None, distance_m=None, image=None,
        view_angle_deg=None, terrain_z_m=None,
    )
    if xy is not None:
        x, y = map(float, xy)
        row, col = plan.grid.pixel(x, y)
        window = Window(col, row, 1, 1)
        with rasterio.open(run.directory / PRODUCTS["orthophoto_source"]) as raster:
            code = int(raster.read(1, window=window)[0, 0])
        codes = {value: label for label, value in IMAGE_CODES.items()}
        if code not in codes:
            raise ValueError("A posição clicada está em um pixel sem fotografia válida.")
        with rasterio.open(run.directory / PRODUCTS["orthophoto_angle"]) as raster:
            angle = float(raster.read(1, window=window)[0, 0])
        grid, z, _ = read_terrain(plan.paths, plan.sources[name], plan.settings.origin)
        terrain_z = bilinear_at_centers(z, grid, np.array([[x, y]]))[0]
        dx, dy = x_ref - x, y_ref - y
        record.update(
            x_m=x, y_m=y, row=row, col=col, delta_x_m=dx, delta_y_m=dy, distance_m=float(np.hypot(dx, dy)),
            image=codes[code], view_angle_deg=angle, angle_sample="selected photograph of the containing pixel",
            terrain_z_m=float(terrain_z) if np.isfinite(terrain_z) else None,
            nominal_half_pixel_reading_m=plan.grid.resolution / 2,
        )
    directory = _point_folder(plan, name, run, point_id)
    return _save_decision(plan.paths, directory, directory / "current.json", record)


def approximate_window(grid, point_id, radius=11.0):
    """Center the display on a rounded neighborhood, with no reference marker."""
    x, y, _ = _point(point_id)
    x, y = 10 * round(x / 10), 10 * round(y / 10)
    return grid.window_for((x - radius, y - radius, x + radius, y + radius))


def show_check_point_widget(plan, name, point_id):
    """Open a zoomable neighborhood with explicit click confirmation."""
    from IPython.display import display
    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import MouseButton
    from rasterio.windows import bounds
    from .revisao_ortofotos import collect_runs

    runs, _ = collect_runs(plan, "production")
    if name not in runs or not _in_domain(plan, *_point(point_id)[:2]):
        raise ValueError("A configuração ou o ponto está fora do domínio da produção vigente.")
    run = runs[name]
    window = approximate_window(plan.grid, point_id)
    with rasterio.open(run.directory / PRODUCTS["orthophoto"]) as data:
        rgb = np.moveaxis(data.read(window=window), 0, -1)
        alpha = data.dataset_mask(window=window)
    left, bottom, right, top = bounds(window, plan.grid.transform)
    with plt.ioff():
        figure, axis = plt.subplots(figsize=(7.4, 6.6), layout="constrained")
    if not isinstance(figure.canvas, widgets.Widget):
        plt.close(figure)
        raise RuntimeError("Use o backend interativo do ipympl para medir um ponto.")
    axis.imshow(np.dstack((rgb, alpha)), origin="upper", extent=(left, right, bottom, top))
    axis.set(xlabel="X local (m)", ylabel="Y local (m)", title=f"{name} · entorno do ponto {point_id}", aspect="equal")
    (marker,) = axis.plot([], [], marker="+", color="#ffbf34", markersize=14)
    author = widgets.Text(description="Revisor")
    notes = widgets.Textarea(description="Observações")
    confirm = widgets.Button(description="Confirmar clique", disabled=True, button_style="primary")
    unavailable = widgets.Button(description="Feição não identificável", layout=widgets.Layout(width="190px"))
    output = widgets.Output()
    position = None

    def clicked(event):
        nonlocal position
        if (event.inaxes is not axis or event.button != MouseButton.LEFT
                or getattr(figure.canvas.toolbar, "mode", "") or event.xdata is None or event.ydata is None):
            return
        position = float(event.xdata), float(event.ydata)
        marker.set_data([position[0]], [position[1]])
        figure.canvas.draw_idle()
        confirm.disabled = False

    def save(button):
        widget_status = "measured" if button is confirm else "not_identifiable"
        with output:
            output.clear_output()
            try:
                saved = record_check_point(plan, name, point_id, xy=position if button is confirm else None,
                                           status=widget_status, reviewer=author.value, notes=notes.value)
                display(saved)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                print(error)

    figure.canvas.mpl_connect("button_press_event", clicked)
    confirm.on_click(save)
    unavailable.on_click(save)
    box = widgets.VBox([figure.canvas, author, notes, widgets.HBox([confirm, unavailable]), output])
    display(box)
    return box
