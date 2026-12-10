"""Independent planimetric checks bound to specific orthophoto executions."""

from collections import Counter

import numpy as np
import rasterio
from rasterio.windows import Window
import shapely

from .armazenamento import locked_update, read_json
from .catalogo_produtos import ProductCatalog
from .etapa_09a import _write_pointer
from .fotogrametria import CHECK_POINTS
from .interpolacao_terreno import bilinear_at_centers
from .ortorretificacao import PILOT_EXPERIMENT, PRODUCTS, load_orthophoto, read_terrain
from .reconstrucao_telhados import identity
from .revisao_classificacao import _read_decision, _reference, _text
from .revisao_sfm import APPROVED

DEFAULT_NOTES = "Feição identificada visualmente."
STATES = {
    "pending": "Pendente",
    "measured": "Medição salva",
    "not_identifiable": "Feição não identificável",
    "outside_domain": "Fora do domínio",
}
MEASUREMENT_FIELDS = (
    "x_m", "y_m", "delta_x_m", "delta_y_m", "distance_m", "image", "view_angle_deg", "terrain_z_m",
)


def _point(point_id):
    rows = CHECK_POINTS.loc[CHECK_POINTS["id"] == point_id, ["X", "Y", "Z"]]
    if len(rows) != 1:
        raise ValueError("Ponto de verificação desconhecido.")
    return tuple(rows.iloc[0].to_numpy(float))


def _in_domain(plan, x, y):
    return bool(shapely.intersects_xy(plan.regions["context"], x, y))


def approved_check_point_runs(plan):
    """Load the official reviewed production and resolve its published products."""
    from .revisao_ortofotos import _current_review, collect_runs, run_references

    plan.require_ready()
    runs, failures = collect_runs(plan, "production")
    review = _current_review(plan.paths)
    if (failures or not review or not runs or review[0]["runs"] != run_references(plan.paths, runs)
            or set(review[0]["decisions"]) != set(runs) or not all(
                decision in APPROVED for decision in review[0]["decisions"].values())):
        raise ValueError("A verificação requer as ortofotos vigentes aprovadas na etapa 10.")
    catalog = ProductCatalog(plan.paths.root)
    for name, run in runs.items():
        if catalog.resolve(name, "orthophoto", physical=True) != run.directory / PRODUCTS["orthophoto"]:
            raise ValueError(f"O catálogo aponta para outra ortofoto em {name}.")
    return runs


def _verified_session_run(plan, name, run):
    from .revisao_ortofotos import _current_review

    review = _current_review(plan.paths)
    reference = _reference(plan.paths, run.path)
    item = ProductCatalog(plan.paths.root).list_products(name).get("orthophoto", {})
    pointer = plan.data / name / "current.json"
    if (not review or review[0]["decisions"].get(name) not in APPROVED
            or review[0]["runs"].get(name) != reference
            or not item.get("available") or item.get("manifest") != reference):
        raise ValueError(f"O produto aprovado de {name} mudou. Reabra o notebook para carregar a versão vigente.")
    current = review[2]["pilot"] if name == PILOT_EXPERIMENT else read_json(pointer)
    if current != reference:
        raise ValueError(f"A ortofoto de {name} mudou. Reabra o notebook para carregar a versão vigente.")
    return load_orthophoto(plan, name, reference=reference)


def _point_folder(plan, name, run, point_id):
    return plan.diagnostics / "check_points" / name / run.id / f"P{point_id}"


def _observation(plan, name, run, point_id):
    directory = _point_folder(plan, name, run, point_id)
    record = _read_decision(plan.paths, directory / "current.json", directory)
    if record is None:
        return None
    value, path = record
    if (value["stage"] != "10_independent_planimetric_check" or value["experiment"] != name
            or value["point_id"] != point_id or value["orthophoto"] != _reference(plan.paths, run.path)
            or value["status"] not in {"measured", "not_identifiable"}):
        raise ValueError("A medição independente é incompatível com a ortofoto ou a feição.")
    return value, path


def _observation_fields(plan, observation):
    value, path = observation
    return {key: value[key] for key in (*MEASUREMENT_FIELDS, "reviewer", "notes")} | {
        "status": value["status"], "observation_manifest": plan.paths.relative(path),
    }


def point_inventory(plan, runs):
    """Keep domain tests and actual observations explicit for each run and point."""
    rows = []
    for name, run in sorted(runs.items()):
        with rasterio.open(run.directory / PRODUCTS["orthophoto_source"]) as sources:
            for point_id in CHECK_POINTS["id"].to_numpy(int):
                x, y, _ = _point(point_id)
                inside = _in_domain(plan, x, y)
                ref_valid = False
                observation = None
                if inside:
                    row, col = sources.index(x, y)
                    if 0 <= row < sources.height and 0 <= col < sources.width:
                        ref_valid = bool(sources.read(1, window=Window(col, row, 1, 1))[0, 0])
                    observation = _observation(plan, name, run, int(point_id))
                row = dict(
                    experiment=name, run=run.id, point_id=int(point_id),
                    status="pending" if inside else "outside_domain",
                    inside_main=bool(shapely.intersects_xy(plan.regions["main"], x, y)),
                    inside_context=inside, reference_pixel_valid=ref_valid,
                )
                if observation:
                    row.update(_observation_fields(plan, observation))
                rows.append(row)
    return rows


def check_point_progress(rows, *, expected=None):
    counts = Counter(row["status"] for row in rows)
    measured, unavailable = counts["measured"], counts["not_identifiable"]
    outside = counts["outside_domain"]
    if expected is None:
        expected = len(rows) - outside
    return dict(
        expected_in_domain_measurements=expected, measured=measured, not_identifiable=unavailable,
        pending=expected - measured - unavailable, outside_domain=outside,
        independent_check_point_ids_measured=len({row["point_id"] for row in rows if row["status"] == "measured"}),
        all_check_points_reviewed=bool(expected and expected == measured + unavailable),
        all_in_domain_check_points_measured=bool(expected and expected == measured),
    )


def expected_check_point_count(plan, configurations):
    context = plan.regions.get("context")
    if context is None:
        return 0
    return configurations * int(np.count_nonzero(shapely.intersects_xy(context, CHECK_POINTS.X, CHECK_POINTS.Y)))


def check_point_references(plan, rows):
    return {f'{row["experiment"]}/P{row["point_id"]}': _reference(plan.paths, plan.paths.path(row["observation_manifest"]))
            for row in rows if "observation_manifest" in row}


def _local_position(xy):
    try:
        x, y = map(float, xy)
    except (TypeError, ValueError) as error:
        raise ValueError("O clique precisa fornecer duas coordenadas locais.") from error
    if not np.isfinite([x, y]).all():
        raise ValueError("As coordenadas clicadas precisam ser finitas.")
    return x, y


def _click_measurement(plan, name, run, xy, reference):
    x, y = _local_position(xy)
    with rasterio.open(run.directory / PRODUCTS["orthophoto"]) as raster:
        left, bottom, right, top = raster.bounds
        if not (left <= x < right and bottom < y <= top):
            raise ValueError("O clique está fora do raster da ortofoto.")
        row, col = raster.index(x, y)
        if not (0 <= row < raster.height and 0 <= col < raster.width):
            raise ValueError("O clique está fora do raster da ortofoto.")
        window = Window(col, row, 1, 1)
        if not raster.dataset_mask(window=window)[0, 0]:
            raise ValueError("O clique está em um pixel sem validade radiométrica.")
        half_pixel = raster.res[0] / 2
    with rasterio.open(run.directory / PRODUCTS["orthophoto_source"]) as raster:
        code = int(raster.read(1, window=window)[0, 0])
    codes = {photo["code"]: image for image, photo in run.manifest["request"]["photographs"].items()}
    if code not in codes:
        raise ValueError("O pixel clicado está sem fotografia de origem válida.")
    with rasterio.open(run.directory / PRODUCTS["orthophoto_angle"]) as raster:
        angle = raster.read(1, window=window, masked=True)[0, 0]
    if np.ma.is_masked(angle) or not np.isfinite(angle) or not 0 <= angle <= 90:
        raise ValueError("O pixel clicado está sem ângulo de visada válido.")
    grid, z, _ = read_terrain(plan.paths, plan.sources[name], plan.settings.origin)
    terrain_z = bilinear_at_centers(z, grid, np.array([[x, y]]))[0]
    dx, dy = reference[0] - x, reference[1] - y
    return dict(
        x_m=x, y_m=y, row=row, col=col, delta_x_m=dx, delta_y_m=dy, distance_m=float(np.hypot(dx, dy)),
        image=codes[code], view_angle_deg=float(angle), angle_sample="selected photograph of the containing pixel",
        terrain_z_m=float(terrain_z) if np.isfinite(terrain_z) else None, nominal_half_pixel_reading_m=half_pixel,
    )


def _persist_observation(plan, name, run, point_id, record, expected_revision):
    directory = _point_folder(plan, name, run, point_id)
    pointer = directory / "current.json"
    with locked_update(plan.paths, directory / ".update") as update:
        before = _observation(plan, name, run, point_id)
        if expected_revision is not None:
            record["supersedes"] = _reference(plan.paths, plan.paths.path(expected_revision, strict=True))
        if before and before[0] == record:
            return before[0]
        current = plan.paths.relative(before[1]) if before else None
        if current != expected_revision:
            raise ValueError("Já existe outro registro vigente. Reabra a sessão para conferir a medição antes de corrigir.")

        destination = directory / f"{identity(record)}.json"
        if destination.exists():
            if read_json(destination) != record:
                raise ValueError("A revisão histórica da medição diverge do conteúdo esperado.")
        else:
            _write_pointer(update, destination, record)
        _write_pointer(update, pointer, _reference(plan.paths, destination))
        saved = _observation(plan, name, run, point_id)
        if saved != (record, destination):
            raise ValueError("A releitura da medição gravada diverge do registro esperado.")
        return saved[0]


def record_check_point(plan, name, point_id, *, xy=None, status, reviewer, notes,
                       expected_revision=None, published_run=None):
    """Confirm a click or justified outcome, then verify the stored active record."""
    from .revisao_ortofotos import collect_runs

    plan.require_ready()
    if published_run is None:
        runs, _ = collect_runs(plan, "production")
        if name not in runs:
            raise ValueError("A ortofoto deve pertencer à produção da política revisada.")
        run = runs[name]
    else:
        run = _verified_session_run(plan, name, published_run)
    reference = _point(point_id)
    if not _in_domain(plan, *reference[:2]):
        raise ValueError("O ponto de verificação está fora do domínio comum.")
    if status not in {"measured", "not_identifiable"} or (xy is None) != (status == "not_identifiable"):
        raise ValueError("Confirme a posição clicada ou informe a impossibilidade de identificação.")
    notes = _text(notes, "uma justificativa específica" if status == "not_identifiable" else "as observações")
    if status == "not_identifiable" and notes.casefold() == DEFAULT_NOTES.casefold():
        raise ValueError("Informe uma justificativa específica para a feição não identificável.")
    record = dict(
        stage="10_independent_planimetric_check", experiment=name, point_id=int(point_id), status=status,
        orthophoto=_reference(plan.paths, run.path), reviewer=_text(reviewer, "o revisor"), notes=notes,
    ) | dict.fromkeys(MEASUREMENT_FIELDS)
    if xy is not None:
        record.update(_click_measurement(plan, name, run, xy, reference))
    return _persist_observation(plan, name, run, point_id, record, expected_revision)


def approximate_window(grid, point_id, radius=11.0):
    """Center the display on a rounded neighborhood."""
    x, y, _ = _point(point_id)
    x, y = 10 * round(x / 10), 10 * round(y / 10)
    return grid.window_for((x - radius, y - radius, x + radius, y + radius))


class CheckPointSession:
    """Track navigation and unconfirmed clicks separately from stored decisions."""

    def __init__(self, plan, runs):
        self.plan, self.runs = plan, dict(runs)
        self.rows = point_inventory(plan, self.runs)
        self.queue = [row for row in self.rows if row["inside_context"]]
        if not self.queue:
            raise ValueError("Nenhum ponto de verificação está no domínio das ortofotos.")
        self.index = next((i for i, row in enumerate(self.queue) if row["status"] == "pending"), 0)
        self.drafts = {}
        self.corrections = set()

    @property
    def current(self):
        return self.queue[self.index]

    @property
    def draft(self):
        return self.drafts.get(self.index)

    @property
    def editing(self):
        return self.current["status"] == "pending" or self.index in self.corrections

    def select(self, index):
        if not 0 <= index < len(self.queue):
            raise ValueError("Selecione uma tarefa da fila de verificação.")
        self.index = index

    def next_pending(self):
        for offset in range(1, len(self.queue)):
            index = (self.index + offset) % len(self.queue)
            if self.queue[index]["status"] == "pending":
                self.index = index
                return True
        return False

    def toggle_correction(self):
        if self.current["status"] == "pending" or self.draft is not None:
            raise ValueError("Limpe o clique antes de alterar o modo de correção.")
        self.corrections.symmetric_difference_update({self.index})

    def capture(self, xy):
        if not self.editing:
            raise ValueError("Use «Corrigir medição anterior» para selecionar uma nova posição.")
        self.drafts[self.index] = _local_position(xy)

    def clear(self):
        self.drafts.pop(self.index, None)

    def confirm(self, *, status, reviewer, notes):
        if not self.editing:
            raise ValueError("Ative a correção antes de alterar um registro salvo.")
        if status == "not_identifiable" and self.draft is not None:
            raise ValueError("Limpe o clique antes de registrar a justificativa.")
        row = self.current
        name, point_id = row["experiment"], row["point_id"]
        value = record_check_point(
            self.plan, name, point_id, status=status, xy=self.draft, reviewer=reviewer, notes=notes,
            expected_revision=row.get("observation_manifest"), published_run=self.runs[name],
        )
        path = _point_folder(self.plan, name, self.runs[name], point_id) / f"{identity(value)}.json"
        row.update(_observation_fields(self.plan, (value, path)))
        self.clear()
        self.corrections.discard(self.index)
        return self.next_pending()
