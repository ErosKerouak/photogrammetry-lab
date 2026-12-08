"""Stage 08F: run a fixed-camera OpenMVS pilot and verify its published products."""

from __future__ import annotations

import codecs
import errno
import gzip
import io
import math
import os
import re
import shutil
import signal
import subprocess
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, sleep
from uuid import uuid4

import numpy as np
import pandas as pd
from PIL import Image

from .analise_densa import (
    building_outlines, camera_readback, coverage_grid, pointcloud_diagnostics, projected_depth_masks,
    read_dense_ply, scene_readback, sparse_depth_comparison,
)
from .build_variables_tex import build_variables_tex
from .camera_colmap import quaternion_xyzw
from .interface_openmvs import (
    ARCHIVE, CANDIDATE, CPP_READER, C_FIELDS, K_FIELDS, MANIFEST as INTERFACE_MANIFEST,
    MVS_IMAGES, MVS_MASKS, OPENMVS, R_FIELDS, ModelImage, OpenMVSPlan, _scene_images,
    _regular_products as _products, compare_cameras, load_openmvs_plan, verify_workspace,
)
from .latex_utils import save_variable_as_tex, scientific_tex
from .paths import find_repository_root
from .mapas_profundidade import ConsistencySettings, depth_diagnostics, distribution, read_depthmap, reciprocal_depths
from .reconstrucao_sfm import (
    STAGE, _file_record, _lock, _read_json, _samples, _sha256, _write_json, verify_products,
)
from .reconstrucao_telhados import identity
from .revisao_sfm import APPROVED, read_decision, review_identity
from .sfm_environment import CondaSettings, audit_openmvs, conda_command, run_command

DENSE = STAGE / "dense"
PROCESS_MANIFEST = "08f_processing_manifest.json"
MANIFEST = "08f_dense_manifest.json"
INPUT = "scene_input.mvs"
SCENE = "scene_dense.mvs"
PLY = "scene_dense.ply"
INI = "Densify.ini"
CFG = "DensifyPointCloud.cfg"
REVIEW = Path("review/request.json")
ID_PATTERN = r"[a-f0-9]{32}"
REVIEW_PATTERN = r"[a-f0-9]{64}"
SCENE_TABLES = "validation/scene"
PROTOCOL = 1  # Increment when a change affects native processing or depth-map reuse.
VERSION = "2.4.0"
CPU_BUILD = "cpu_h59d1794_200"
GIB = 1024**3
SOURCE = "https://github.com/cdcseacave/openMVS/blob/v2.4.0"

# Options inherited from the 08E candidate, with 08F fixing the remaining geometry
# safeguards. Keep the CPU defaults visible in the command and effective INI.
CANDIDATE_08E = {
    "--max-threads": 8, "--resolution-level": 0, "--max-resolution": 2000, "--number-views": 0,
    "--number-views-fuse": 2, "--normalize-coordinates": 0, "--tower-mode": 0, "--estimate-roi": 0,
    "--crop-to-roi": 0, "--up-axis": 2, "--remove-dmaps": 0,
}
CLI_TO_INI = {
    "--resolution-level": "Resolution Level", "--max-resolution": "Max Resolution",
    "--min-resolution": "Min Resolution", "--sub-resolution-levels": "SubResolution levels",
    "--number-views": "Num Views", "--number-views-fuse": "Min Views Fuse",
    "--iters": "Estimation Iters", "--geometric-iters": "Estimation Geometric Iters",
    "--estimate-colors": "Estimate Colors", "--estimate-normals": "Estimate Normals",
    "--fusion-filter": "Fuse Filter", "--ignore-mask-label": "Ignore Mask Label",
    "--fusion-depth-diff-threshold": "Depth Diff Threshold",
    "--fusion-reprojection-threshold": "Depth Reprojection Error Threshold",
    "--postprocess-dmaps": "Optimize", "--remove-dmaps": "Remove Dmaps",
}
CRITERIA = {
    "neighbors": ("Min Views", "Min Views Trust Point", "Max Views", "Min Area", "Min Angle",
                  "Optim Angle", "Max Angle", "View Min Score", "View Min Score Ratio"),
    "map_filters": ("Min Views Filter", "Min Views Filter Adjust", "Optimize"),
    "fusion": ("Min Views Fuse", "Max Views Fuse", "Min Pixels Fuse", "Max Points Fuse",
               "Max Fuse Depth", "Depth Diff Threshold", "Depth Reprojection Error Threshold",
               "Normal Diff Threshold", "Fuse Filter"),
}


class DenseFailure(RuntimeError):
    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class DenseOptions:
    max_threads: int = 8
    max_resolution: int = 2000
    min_resolution: int = 640
    patchmatch_iterations: int = 3
    subresolution_levels: int = 2
    geometric_iterations: int = 2
    fusion_mode: int = 0
    fusion_filter: int = 2

    def __post_init__(self):
        if any(type(value) is not int for value in asdict(self).values()):
            raise ValueError("Os parâmetros selecionáveis do OpenMVS precisam ser inteiros.")
        if (not 1 <= self.max_threads <= 8 or not 1 <= self.min_resolution <= self.max_resolution
                or self.patchmatch_iterations < 1 or min(self.subresolution_levels, self.geometric_iterations) < 0
                or self.fusion_mode not in (0, 1) or self.fusion_filter not in (1, 2)):
            raise ValueError("Opções fora da faixa do piloto CPU com fusão em ao menos duas vistas.")

    def arguments(self, use_masks, candidate=None):
        inherited = CANDIDATE_08E if candidate is None else candidate
        return inherited | {
            "--max-threads": self.max_threads, "--max-resolution": self.max_resolution,
            "--min-resolution": self.min_resolution, "--sub-resolution-levels": self.subresolution_levels,
            "--iters": self.patchmatch_iterations, "--geometric-iters": self.geometric_iterations,
            "--fusion-mode": self.fusion_mode, "--fusion-filter": self.fusion_filter,
            "--filter-point-cloud": 0, "--postprocess-dmaps": 0,
            "--fusion-depth-diff-threshold": .01, "--fusion-reprojection-threshold": 1.2,
            "--estimate-colors": 2, "--estimate-normals": 2, "--ignore-mask-label": 0 if use_masks else -1,
            **({"--mask-path": MVS_MASKS.as_posix()} if use_masks else {}),
        }


@dataclass(frozen=True)
class ResourceLimits:
    minimum_ram_gib: float = 2.
    minimum_disk_gib: float = 1.
    timeout_seconds: float = 7200.
    interval_seconds: float = 1.

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in asdict(self).values())
                or min(self.minimum_ram_gib, self.minimum_disk_gib) < 0
                or min(self.timeout_seconds, self.interval_seconds) <= 0):
            raise ValueError("Limites computacionais inválidos.")


@dataclass(frozen=True)
class DensePlan:
    upstream: OpenMVSPlan
    manifest_path: Path
    manifest: dict
    manifest_sha256: str
    candidate: dict
    rows: pd.DataFrame
    cameras: dict
    sparse_points: pd.DataFrame
    inventory: pd.DataFrame

    @property
    def root(self):
        return self.upstream.root

    @property
    def photos(self):
        return self.upstream.sparse.photos

    @property
    def use_masks(self):
        return bool(self.inventory.mask_valid_fraction.lt(1).any())


def _latest(base, manifest_name):
    paths = [p for p in base.glob(f"*/{manifest_name}") if re.fullmatch(ID_PATTERN, p.parent.name)]
    if not paths:
        raise FileNotFoundError(f"Publicação {manifest_name} ausente em {base}.")
    return max(paths, key=lambda p: (p.stat().st_mtime_ns, p.parent.name))


def verify_conversion_manifest(upstream, path):
    """Require the current 08C/08D lineage and a complete, verified 08E publication."""
    path = Path(path)
    root, sparse = upstream.root, upstream.sparse
    manifest = _read_json(path)
    configuration = sparse.configuration
    experiment = configuration["experiment_id"]
    if (path.is_symlink() or not re.fullmatch(ID_PATTERN, path.parent.name)
            or path != root / OPENMVS / experiment / path.parent.name / INTERFACE_MANIFEST
            or manifest.get("schema") != 1 or manifest.get("execution_id") != path.parent.name
            or manifest.get("run_path") != path.parent.relative_to(root).as_posix()
            or identity(manifest.get("configuration")) != identity(configuration)):
        raise ValueError("Configuração ou identidade da publicação 08E incompatível.")
    validation = manifest["validation"]
    if (not upstream.ready or manifest.get("inputs_ready_for_08f") is not True
            or any(validation.get(key) != "passed" for key in
                   ("synthetic", "conversion", "geometry", "links_after_move", "product_hashes"))
            or manifest.get("eop_fixed") is not True or manifest.get("iop_fixed") is not True
            or manifest.get("world_coordinates_unit") != "metre"
            or manifest.get("coordinate_normalization") is not False
            or manifest["archive"].get("requested_archive_type") != -1):
        raise ValueError("A publicação 08E não satisfaz a prontidão geométrica de entrada da 08F.")
    upstream_record = manifest["upstream"]
    expected = {
        "plan_07c": sparse.preparation.upstream["plan_07c"], "sparse_08d": upstream.manifest["execution_id"],
        "sparse_manifest": upstream.manifest_path.relative_to(root).as_posix(),
        "sparse_manifest_sha256": upstream.manifest_sha256,
        "approved_review_id": upstream.manifest.get("review_id", upstream.manifest["approved_review_id"]),
        "preparation_08c": sparse.manifest["run_id"], "preparation_manifest_sha256": sparse.manifest_sha256,
        "preparation_manifest": upstream.manifest["upstream"]["preparation_manifest"],
    }
    if any(upstream_record.get(key) != value for key, value in expected.items()):
        raise ValueError("A publicação 08E diverge da linhagem verificada da 08C e 08D.")
    proof = upstream_record.get("sparse_review_decision")
    if proof:
        path_proof = root / proof["path"]
        decision_dir = upstream.manifest_path.parent / "review/08g"
        if (path_proof.parent != decision_dir or not path_proof.resolve().is_relative_to(root)
                or _file_record(path_proof) != {k: proof[k] for k in ("bytes", "sha256")}
                or read_decision(path_proof, review_identity(upstream.manifest_path, upstream.manifest, "sparse"))["status"]
                not in APPROVED):
            raise ValueError("Registro de aprovação esparsa da conversão 08E incompatível.")
    required = {ARCHIVE, CANDIDATE, *(f"{SCENE_TABLES}/scene_{key}.csv" for key in ("images", "metadata", "points"))}
    if not required <= manifest["products"].keys():
        raise ValueError("Cena, candidato ou inspeção direta ausentes da publicação 08E.")
    verify_products(path.parent, manifest["products"])
    links = verify_workspace(path.parent, upstream.model, sparse.photos, root)
    if links != manifest["input_inventories"]:
        raise ValueError("As referências da 08E divergem do inventário publicado.")
    return manifest


def _raster_inventory(photos, cameras):
    inventory = []
    for photo in photos:
        camera = cameras[photo.known.name].intrinsics
        size = (camera.width, camera.height)
        with Image.open(photo.pixels) as image, Image.open(photo.mask) as mask:
            if image.size != size or mask.size != size or mask.mode != "L":
                raise ValueError(f"Imagem, máscara e câmera têm dimensões ou formato incompatíveis. {photo.label}")
            histogram = mask.histogram()
        if sum(histogram[1:255]):
            raise ValueError(f"A máscara de {photo.label} deve usar apenas 0 e 255.")
        fraction = histogram[255] / sum(histogram)
        if not np.isclose(fraction, photo.valid_fraction, rtol=0, atol=1e-12):
            raise ValueError(f"A validade medida da máscara diverge da 08C. {photo.label}")
        inventory.append(dict(image=photo.label, filename=photo.known.name, image_id=cameras[photo.known.name].image_id,
                              width=size[0], height=size[1], fx_px=camera.fx, fy_px=camera.fy,
                              principal_colmap_x_px=camera.cx, principal_colmap_y_px=camera.cy,
                              principal_outside=not (0 <= camera.cx < size[0] and 0 <= camera.cy < size[1]),
                              mask_valid_fraction=fraction, image_sha256=photo.pixels_sha256,
                              mask_sha256=photo.mask_sha256))
    return pd.DataFrame(inventory)


def load_dense_plan(root=None, experiment="C01"):
    """Audit inputs and the two fixed cameras without starting dense processing."""
    if experiment != "C01":
        raise DenseFailure("inputs", "O piloto científico está restrito à configuração C01.")
    root = find_repository_root(root)
    try:
        path = _latest(root / OPENMVS / experiment, INTERFACE_MANIFEST)
        upstream = load_openmvs_plan(root, experiment)
        return load_dense_input(upstream, path)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as failure:
        raise DenseFailure("inputs", str(failure)) from failure


def load_dense_input(upstream, path):
    """Validate one exact 08E publication for a configuration with two to six photos."""
    try:
        root, path = upstream.root, Path(path)
        digest = _sha256(path)
        manifest = verify_conversion_manifest(upstream, path)
        inspection = manifest["statistics"]["inspection"]
        if inspection["direct_status"] != "passed":
            raise ValueError("A inspeção direta das câmeras e da transformação da cena 08E é obrigatória.")
        rows, cameras = _scene_images(path.parent, upstream.sparse.photos, inspection)
        photos = upstream.sparse.photos
        original = {p.known.name: ModelImage(p.known.image_id, (p.known.camera_id,), p.known.pose,
                                            p.intrinsics, quaternion_xyzw(p.known.pose.rotation)) for p in photos}
        if not compare_cameras(original, cameras, _samples(photos), "08E").passed.all() or not 2 <= len(photos) <= 6:
            raise ValueError("As câmeras publicadas divergem das orientações fixas da configuração.")
        point_file = path.parent / SCENE_TABLES / "scene_points.csv"
        points = pd.read_csv(point_file, keep_default_na=False)
        associations = points.views.map(lambda field: tuple(map(int, str(field).split())))
        ids = set(rows.mvs_index)
        if (len(points) != manifest["statistics"]["points"] or points.point_id.duplicated().any()
                or int(associations.map(len).sum()) != manifest["statistics"]["associations"]
                or not associations.map(lambda views: len(views) == len(set(views)) >= 2 and set(views) <= ids).all()
                or not np.isfinite(points[["x_m", "y_m", "z_m"]]).all().all()):
            raise ValueError("Associações ponto–vista inválidas na cena esparsa da 08E.")
        candidate = _read_json(path.parent / CANDIDATE)
        values = {row["option"]: row["value"] for row in candidate["options"]}
        if (values != CANDIDATE_08E or candidate.get("cpu_only") is not True
                or candidate.get("scene_file") != ARCHIVE or _sha256(path) != digest):
            raise ValueError("O candidato 08F ou o manifesto 08E mudou durante a auditoria.")
        return DensePlan(upstream, path, manifest, digest, values, rows, cameras, points,
                         _raster_inventory(photos, cameras))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as failure:
        raise DenseFailure("inputs", str(failure)) from failure


def resolution_plan(inventory, options):
    """Estimate output dimensions from the longest native sides."""
    frame = inventory[["image", "width", "height", "principal_outside"]].copy()
    longest = frame[["width", "height"]].max(axis=1)
    scale = np.minimum(1., options.max_resolution / longest)
    frame["width_estimated"] = np.maximum(1, (frame.width * scale).round()).astype(int)
    frame["height_estimated"] = np.maximum(1, (frame.height * scale).round()).astype(int)
    frame["native_pixels"] = frame.width * frame.height
    frame["estimated_pixels"] = frame.width_estimated * frame.height_estimated
    frame["estimated_fraction"] = frame.estimated_pixels / frame.native_pixels
    return frame


def parse_ini(text):
    options = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith(("#", ";")):
            continue
        name, separator, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not name or not value or name in options:
            raise ValueError(f"Linha de configuração Densify.ini inválida. {line}")
        options[name] = value
    return options


@dataclass(frozen=True)
class DenseBackend:
    conda: CondaSettings
    executable: Path
    package: dict
    build_date: str
    binary_sha256: str
    library_sha256: str
    defaults: dict
    flags: tuple[str, ...]
    help_text: str
    default_ini: str
    reader: dict

    @property
    def provenance(self):
        return dict(package=self.package, reported_version=VERSION, build_date=self.build_date,
                    executable_sha256=self.binary_sha256, library_sha256=self.library_sha256,
                    openmvs_source=SOURCE)


def audit_densifier(conda=None):
    """Confirm the installed CLI and query the effective INI defaults without a scene."""
    conda = conda or CondaSettings()
    required = set(DenseOptions().arguments(True)) | {
        "--working-folder", "--input-file", "--output-file", "--config-file", "--archive-type",
        "--verbosity", "--output-view-neighbors-file",
    }
    audit, help_texts = audit_openmvs(conda, sorted(required))
    info = audit["executables"]["DensifyPointCloud"]
    package = audit["package"]
    if (not info["help_available"] or info["version_reported"] != VERSION or not audit["cpu_build"]
            or package.get("build_string") != CPU_BUILD or not all(info["options"].values())
            or not info["resolved_path"]):
        raise DenseFailure("interoperability", "O piloto requer o DensifyPointCloud 2.4.0 CPU auditado na 08A.")
    executable = Path(info["resolved_path"])
    prefix = executable.parent.parent
    help_text = help_texts["DensifyPointCloud"]
    build = re.search(r"Build date:\s*([^\n]+)", help_text)
    library = prefix / "lib/libOpenMVSMVS.so"
    include = prefix / "include"
    opencv = next(iter(sorted(include.glob("opencv*/opencv2/core/types.hpp"), reverse=True)), None)
    compiler = shutil.which("c++")
    interface = include / "OpenMVS/MVS/Interface.h"
    if not (build and library.is_file() and compiler and interface.is_file() and opencv):
        raise DenseFailure("interoperability", "Biblioteca OpenMVS ou cabeçalhos e compilador C++ indisponíveis.")
    with TemporaryDirectory(prefix="08f-dense-options-") as folder:
        work = Path(folder)
        (work / CFG).touch()
        # Application::Initialize writes the INI before Scene::Load. The input is
        # deliberately absent, so the executable cannot enter dense processing.
        probe = conda_command(conda, ["DensifyPointCloud", "--input-file", "08f_no_scene.mvs",
                                     "--working-folder", folder + os.sep, "--config-file", CFG,
                                     "--dense-config-file", INI, "--max-threads", "1"],
                              environment=conda.openmvs, cwd=work)
        if probe.ok or not (work / INI).is_file() or "unable to open file" not in probe.stdout + probe.stderr:
            raise DenseFailure("interoperability", "Não foi possível confirmar os padrões internos do DensifyPointCloud.")
        default_ini = (work / INI).read_text(encoding="utf-8")
    options = parse_ini(default_ini)
    if not (set(CLI_TO_INI.values()) | {key for keys in CRITERIA.values() for key in keys}) <= options.keys():
        raise DenseFailure("interoperability", "A compilação instalada expõe chaves Densify.ini incompatíveis.")
    return DenseBackend(
        conda, executable, package, build[1].strip(), _sha256(executable), _sha256(library), options,
        tuple(sorted(set(re.findall(r"--[a-z][a-z-]*", help_text)) | {"--dense-config-file"})), help_text, default_ini,
        dict(compiler=compiler, include=str(include), opencv_include=str(opencv.parents[2]),
             interface_header_sha256=_sha256(interface)),
    )


def effective_ini(backend, arguments):
    return backend.defaults | {name: str(arguments[flag]) for flag, name in CLI_TO_INI.items() if flag in arguments}


def densify_command(work, backend, arguments):
    if not arguments.keys() <= set(backend.flags):
        raise ValueError("Opção do piloto ausente da ajuda ou da sonda do executável instalado.")
    conda = backend.conda.resolve()
    if not conda:
        raise DenseFailure("interoperability", "Executável Conda indisponível.")
    time_command = ["/usr/bin/time", "-f", "%M KiB\n%e s", "-o", "logs/densify_time.txt"]
    return [conda, "run", "--no-capture-output", "-n", backend.conda.openmvs,
            *(time_command if Path(time_command[0]).is_file() else []), str(backend.executable),
            "--working-folder", str(work.resolve()) + os.sep, "--config-file", CFG, "--dense-config-file", INI,
            "--input-file", INPUT, "--output-file", SCENE, "--archive-type=-1", "--verbosity", "2",
            *(token for key, value in arguments.items() for token in (key, str(value)))]


def resource_snapshot(directory):
    wanted = {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
    values = {}
    with suppress(OSError):
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in wanted:
                values[key] = int(value.split()[0]) * 1024
    usage = shutil.disk_usage(directory)
    return dict(ram_total_bytes=values.get("MemTotal"), ram_available_bytes=values.get("MemAvailable"),
                swap_used_bytes=values["SwapTotal"] - values["SwapFree"] if {"SwapTotal", "SwapFree"} <= values.keys()
                else None, disk_free_bytes=usage.free, disk_total_bytes=usage.total)


def _group_rss(pid):
    total = 0
    page_size = os.sysconf("SC_PAGE_SIZE")
    for stat_file in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat_file.read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) == pid:  # Linux /proc/PID/stat field 6 is session.
                total += int(fields[21]) * page_size
        except (OSError, IndexError, ValueError):
            continue
    return total


@contextmanager
def monitor_analysis_memory(interval=.25):
    """Sample this Python process' RSS during one analysis stage."""
    stop = Event()
    measurements = dict(python_rss_before_bytes=None, python_sampled_peak_rss_bytes=None,
                        python_rss_sample_interval_seconds=interval)

    def snapshot():
        with suppress(OSError, ValueError, IndexError):
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        return None

    def sample():
        while not stop.is_set():
            value = snapshot()
            if value is not None:
                measurements["python_sampled_peak_rss_bytes"] = max(measurements["python_sampled_peak_rss_bytes"] or 0, value)
            stop.wait(interval)

    measurements["python_rss_before_bytes"] = snapshot()
    worker = Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield measurements
    finally:
        stop.set()
        worker.join()


def _terminate_group(proc):
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, sig)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                continue
            break
    finally:
        # The wrapper can exit ahead of its children. Address the group again.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _reported_stages(path):
    phrases = {
        "scene_loaded": r"Scene loaded",
        "images_prepared": r"Preparing images for dense reconstruction completed",
        "views_selected": r"Selecting images for dense reconstruction completed",
        "patchmatch": r"Estimated depth-maps .*100%",
        "geometric_refinement": r"Geometric-consistent estimated depth-maps .*100%",
        "map_filtering": r"Filtered depth-maps .*100%",
        "fusion": r"Depth-maps (?:dense fused|fused) and filtered",
        "ply_export": r"Point-cloud '.*\.ply' saved",
    }
    records = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            for stage, pattern in phrases.items():
                if re.search(pattern, line):
                    reported = re.search(r"([^(),]*\d\s*(?:ms|s|min|h))\s*\):?\s*$", line)
                    records.append(dict(stage=stage, reported=reported[1].strip() if reported else None,
                                        log=line.strip()[:400]))
                    break
    return records


def run_external(work, command, limits, *, progress=print):
    """Stream to a file, report progress and terminate the whole isolated process group."""
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    log = logs / "densify.log"
    before = resource_snapshot(work)
    peak_tree = 0
    peak_swap = before["swap_used_bytes"]
    start = perf_counter()
    proc = None
    status, reason = "not_run", None
    try:
        if ((before["ram_available_bytes"] is not None
             and before["ram_available_bytes"] < limits.minimum_ram_gib * GIB)
                or before["disk_free_bytes"] < limits.minimum_disk_gib * GIB):
            raise DenseFailure("resources", "Memória disponível ou espaço livre abaixo do limite do piloto.")
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with log.open("wb") as output, log.open("rb") as reader:
            proc = subprocess.Popen(
                command, cwd=work, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                env={**os.environ, "LC_ALL": "C", "CONDA_REPORT_ERRORS": "false"}, start_new_session=True,
            )
            while proc.poll() is None:
                if perf_counter() - start >= limits.timeout_seconds:
                    raise DenseFailure("resources", "Tempo limite do processamento excedido.")
                peak_tree = max(peak_tree, _group_rss(proc.pid))
                current_swap = resource_snapshot(work)["swap_used_bytes"]
                if current_swap is not None:
                    peak_swap = max(peak_swap or 0, current_swap)
                if progress is not None:
                    chunk = decoder.decode(reader.read(16 * 1024))
                    if chunk:
                        progress(chunk.rstrip())
                sleep(limits.interval_seconds)
            if progress is not None:
                while block := reader.read(16 * 1024):
                    progress(decoder.decode(block).rstrip())
            status = "completed" if proc.returncode == 0 else "external_failure"
    except BaseException as failure:
        status = "interrupted" if isinstance(failure, KeyboardInterrupt) else "aborted"
        reason = str(failure) or type(failure).__name__
        if proc is not None:
            _terminate_group(proc)
        raise
    finally:
        duration = perf_counter() - start
        timing = logs / "densify_time.txt"
        measurements = timing.read_text() if timing.is_file() else ""
        peak = re.search(r"(?m)^(\d+) KiB$", measurements)
        seconds = re.search(r"(?m)^(\d+(?:\.\d+)?) s$", measurements)
        record = dict(
            arguments=command, original_working_directory=str(work), status=status, reason=reason,
            returncode=proc.returncode if proc is not None else None,
            elapsed_seconds=duration, before=before, after=resource_snapshot(work),
            external_peak_rss_bytes=int(peak[1]) * 1024 if peak else None,
            external_elapsed_seconds=float(seconds[1]) if seconds else None,
            sampled_tree_peak_rss_bytes=peak_tree or None, sampled_host_peak_swap_used_bytes=peak_swap,
            sampling_interval_seconds=limits.interval_seconds,
            stages=_reported_stages(log) if log.is_file() else [],
        )
        _write_json(logs / "08f_external.json", record)
    return record


def _input_records(plan):
    names = {INPUT: plan.manifest_path.parent / ARCHIVE}
    for photo in plan.photos:
        names[(MVS_IMAGES / photo.known.name).as_posix()] = photo.pixels
        names[(MVS_MASKS / f"{Path(photo.known.name).stem}.mask.png").as_posix()] = photo.mask
    records = {name: dict(source=path.relative_to(plan.root).as_posix(), **_file_record(path))
               for name, path in names.items()}
    expected = plan.manifest["products"][ARCHIVE]
    if any(records[INPUT][key] != expected[key] for key in expected):
        raise DenseFailure("inputs", "A cena mudou depois da auditoria da publicação 08E.")
    for name, record in records.items():
        if name != INPUT and record != plan.manifest["input_inventories"][name]:
            raise DenseFailure("inputs", f"A imagem ou a máscara mudou depois da auditoria. {name}")
    return records


def _verify_links(work, root, records):
    actual = {path.relative_to(work).as_posix() for path in (work / "workspace").rglob("*")
              if path.is_symlink() or path.is_file()}
    if actual | {INPUT} != set(records):
        raise ValueError("Inventário de referências do ambiente OpenMVS divergente.")
    for name, record in records.items():
        link, target = work / name, root / record["source"]
        if (not link.is_symlink() or link.readlink().is_absolute()
                or not target.resolve().is_relative_to(root) or link.resolve(strict=True) != target.resolve(strict=True)
                or _file_record(link) != {k: record[k] for k in ("bytes", "sha256")}):
            raise ValueError(f"Referência relativa ausente, alterada ou fora do repositório. {link}")


def _prepare_links(work, root, records):
    for name, record in records.items():
        link = work / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(root / record["source"], link.parent))
    _verify_links(work, root, records)


def processing_identity(configuration, upstream, inputs, backend, arguments, ini, replay=None):
    map_arguments = {key: value for key, value in arguments.items() if key not in {"--fusion-mode", "--fusion-filter"}}
    common = dict(protocol=PROTOCOL, configuration=configuration, upstream=upstream, inputs=inputs,
                  openmvs=backend.provenance, mask_policy="08C pixels marked 0 are ignored and 255 is valid",
                  serialized_neighbors="automatic selection from fixed cameras and shared sparse points")
    maps_id = identity(common | dict(arguments=map_arguments,
                                     densify_ini={k: v for k, v in ini.items() if k != "Fuse Filter"}))
    return maps_id, identity(common | dict(arguments=arguments, densify_ini=ini, replay=replay))


@dataclass(frozen=True)
class ProcessingRun:
    root: Path
    directory: Path
    manifest: dict
    manifest_sha256: str


def load_processing(root, directory):
    root, directory = Path(root).resolve(), Path(directory)
    path = directory / PROCESS_MANIFEST
    digest = _sha256(path)
    record = _read_json(path)
    if (path.is_symlink() or directory.is_symlink() or not re.fullmatch(ID_PATTERN, directory.name)
            or record["schema"] != 1 or record["execution_id"] != directory.name
            or root / record["run_path"] != directory
            or not directory.is_relative_to(root / DENSE)):
        raise ValueError("Identidade incompatível da execução nativa 08F.")
    verify_products(directory, record["products"])
    _verify_links(directory, root, record["inputs"])
    for key in ("conversion", "sparse", "preparation"):
        entry = record["upstream"].get(key)
        if entry is not None:
            source = root / entry["manifest"]
            if not source.resolve().is_relative_to(root) or _sha256(source) != entry["manifest_sha256"]:
                raise ValueError(f"Manifesto a montante alterado. {source}")
    if _sha256(path) != digest:
        raise ValueError("Manifesto nativo alterado durante a leitura.")
    return ProcessingRun(root, directory, record, digest)


def _run_native(root, base, backend, configuration, upstream, inputs, options, arguments,
                limits, *, pixels=None, replay=None, progress=print, rerun=False, purpose="computational_viability_pilot",
                diagnostic_reason=None, diagnostic_origin=None, ini_template=None):
    """Build and publish an isolated and immutable native checkpoint."""
    base.mkdir(parents=True, exist_ok=True)
    ini = (backend.defaults if ini_template is None else ini_template) | {
        key: str(arguments[flag]) for flag, key in CLI_TO_INI.items() if flag in arguments
    }
    maps_id, request_id = processing_identity(configuration, upstream, inputs, backend, arguments, ini, replay)
    with _lock(base):
        if not rerun:
            for candidate in sorted(base.glob(f"*/{PROCESS_MANIFEST}"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
                if re.fullmatch(ID_PATTERN, candidate.parent.name) and _read_json(candidate).get("request_id") == request_id:
                    return load_processing(root, candidate.parent)
        execution = uuid4().hex
        stage = base / f".work-{execution}"
        stage.mkdir()
        final = base / execution
        try:
            _prepare_links(stage, root, inputs)
            actual = dict(arguments)
            if replay is not None:
                # Work on copies. The original refined maps are immutable.
                parent = root / replay["run_path"]
                copy_bytes = sum(entry["bytes"] for entry in replay["maps"].values())
                if resource_snapshot(stage)["disk_free_bytes"] < limits.minimum_disk_gib * GIB + copy_bytes:
                    raise DenseFailure("resources", "Espaço insuficiente para copiar os mapas refinados.")
                for name, entry in replay["maps"].items():
                    shutil.copyfile(parent / name, stage / name)
                    if _file_record(stage / name) != entry:
                        raise DenseFailure("inputs", f"Mapa de origem alterado durante a cópia. {name}")
                actual["--geometric-iters"] = 0
            (stage / CFG).touch()
            final_ini = ini | {key: str(actual[flag]) for flag, key in CLI_TO_INI.items() if flag in actual}
            ini_file = stage / INI
            ini_file.write_text("".join(f"{key} = {value}\n" for key, value in final_ini.items()), encoding="utf-8")
            diagnostics = stage / "diagnostics"
            diagnostics.mkdir()
            logs = stage / "logs"
            logs.mkdir()
            (logs / "DensifyPointCloud.help.txt").write_text(backend.help_text + "\n", encoding="utf-8")
            (logs / "Densify.defaults.ini").write_text(backend.default_ini, encoding="utf-8")
            _write_json(diagnostics / "08f_effective_options.json", dict(
                requested_arguments=arguments, effective_arguments=actual, default_ini=backend.defaults,
                effective_ini=final_ini, criteria={group: {k: final_ini[k] for k in keys}
                                                    for group, keys in CRITERIA.items()},
                version=backend.provenance, available_flags=backend.flags,
                cli_reported_defaults=dict(re.findall(r"(--[a-z][a-z-]*)[^\n]*?\(=([^)]*)\)", backend.help_text)),
                archive=("-1 OpenMVS Interface with cameras, neighbors and sparse structure. "
                         "Mode 0 writes the fused PLY with per-point view_indices. "
                         "Mode 1 can export the original sparse structure."),
                replay=replay,
            ))
            command = densify_command(stage, backend, actual)
            external = run_external(stage, command, limits, progress=progress)
            for log in stage.glob("DensifyPointCloud-*.log"):
                log.rename(logs / log.name)
            if parse_ini(ini_file.read_text(encoding="utf-8")) != final_ini or (stage / CFG).stat().st_size:
                raise DenseFailure("interoperability", "As opções isoladas foram alteradas durante a execução.")
            if replay is not None and (
                external["returncode"] != 0 or any(_file_record(stage / n) != r for n, r in replay["maps"].items())
                or any(row["stage"] in {"patchmatch", "geometric_refinement", "map_filtering"} for row in external["stages"])
            ):
                raise DenseFailure("fusion", "A refusão não preservou os mapas e o protocolo de reutilização.")
            products = _products(stage)
            native = {name: entry for name, entry in products.items()
                      if re.fullmatch(r"depth\d+\.dmap", name) or name in {SCENE, PLY}}
            resources = external | dict(
                threads=options.max_threads, planned_images=pixels,
                native_products_bytes={name: record["bytes"] for name, record in native.items()},
                checkpoint_payload_bytes_before_resource_report=sum(r["bytes"] for r in products.values()),
            )
            _write_json(diagnostics / "08f_resource_diagnostics.json", resources)
            products["diagnostics/08f_resource_diagnostics.json"] = _file_record(diagnostics / "08f_resource_diagnostics.json")
            record = dict(
                schema=1, execution_id=execution, request_id=request_id, depthmaps_request_id=maps_id,
                run_path=final.relative_to(root).as_posix(), created_at_utc=datetime.now(timezone.utc).isoformat(),
                experiment=configuration["experiment_id"], configuration=configuration, processing_purpose=purpose,
                diagnostic_reason=diagnostic_reason, diagnostic_origin=diagnostic_origin, eop_fixed=True, iop_fixed=True,
                world_coordinates_unit="metre", coordinate_normalization=False, tower_mode=0,
                input_options=arguments, command=command, options=asdict(options), backend=backend.provenance,
                runtime=resources, upstream=upstream, inputs=inputs, replay=replay, products=products,
            )
            stage.rename(final)
            try:
                _verify_links(final, root, inputs)
                verify_products(final, products)
                _write_json(final / (PROCESS_MANIFEST + ".part"), record)
                (final / (PROCESS_MANIFEST + ".part")).replace(final / PROCESS_MANIFEST)
            except BaseException:
                final.rename(stage)
                raise
            return ProcessingRun(root, final, record, _sha256(final / PROCESS_MANIFEST))
        except BaseException as failure:
            category = getattr(failure, "category", "publication")
            if isinstance(failure, KeyboardInterrupt):
                category = "interrupted"
            elif isinstance(failure, OSError) and failure.errno in (errno.ENOMEM, errno.ENOSPC, errno.EDQUOT):
                category = "resources"
            with suppress(OSError):
                _write_json(stage / "08f_failure.json", dict(
                    category=category, stage="native", error=str(failure),
                    execution_id=execution, request_id=request_id, configuration=configuration,
                    upstream=upstream, inputs=inputs, backend=backend.provenance, options=asdict(options),
                ))
            if stage.exists():
                failed = base / f".failed-{execution}"
                stage.rename(failed)
                failure.add_note(f"Produtos e logs preservados em {failed}.")
            raise


def _upstream_records(plan):
    source = plan.manifest["upstream"]
    return dict(
        conversion=dict(execution_id=plan.manifest["execution_id"],
                        manifest=plan.manifest_path.relative_to(plan.root).as_posix(),
                        manifest_sha256=plan.manifest_sha256),
        sparse=dict(execution_id=source["sparse_08d"], manifest=source["sparse_manifest"],
                    manifest_sha256=source["sparse_manifest_sha256"]),
        preparation=dict(execution_id=source["preparation_08c"], manifest=source["preparation_manifest"],
                         manifest_sha256=source["preparation_manifest_sha256"]),
        plan_07c=source["plan_07c"],
    )


def process_pilot(plan, backend, options=DenseOptions(), limits=ResourceLimits(), *, mode="pilot",
                  source_execution_id=None, source_analysis_id=None, reason=None, reuse_refined_maps=True,
                  rerun=False, progress=print):
    """Start C01 only after an explicit pilot or diagnostic choice by the caller."""
    default_options = replace(DenseOptions(), max_threads=options.max_threads)
    if mode == "pilot":
        if options != default_options or source_execution_id is not None:
            raise ValueError("O modo pilot usa o candidato inicial de 2.000 pixels. Use diagnostic para uma alteração localizada.")
    elif mode != "diagnostic":
        raise ValueError("Apenas pilot ou diagnostic podem iniciar o programa externo.")
    if _sha256(plan.manifest_path) != plan.manifest_sha256:
        raise DenseFailure("inputs", "Manifesto 08E alterado depois da auditoria.")
    inputs = _input_records(plan)
    upstream = _upstream_records(plan)
    if any(_sha256(plan.root / upstream[key]["manifest"]) != upstream[key]["manifest_sha256"]
           for key in ("sparse", "preparation")):
        raise DenseFailure("inputs", "A publicação 08D ou 08C mudou depois da auditoria.")
    configuration = plan.manifest["configuration"]
    arguments = options.arguments(plan.use_masks, plan.candidate)
    base = plan.root / DENSE / "C01"
    replay = None
    if mode == "diagnostic":
        if (not isinstance(source_execution_id, str) or not re.fullmatch(ID_PATTERN, source_execution_id)
                or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("Selecione a execução de origem e descreva a alteração diagnóstica.")
        pending = base / f".failed-{source_execution_id}" / "08f_failure.json"
        source_review = None
        if pending.is_file() and source_analysis_id is None:
            native = _read_json(pending)
            if native["execution_id"] != source_execution_id or native["stage"] != "native":
                raise DenseFailure("inputs", "O registro da tentativa interrompida tem identidade incompatível.")
        else:
            source_review = inspect_run(plan.root, source_execution_id, source_analysis_id)
            native = source_review.processing.manifest
        if native["upstream"] != upstream or native["inputs"] != inputs or native["backend"] != backend.provenance:
            raise DenseFailure("inputs", "A execução diagnóstica deve usar a mesma cena, insumos e compilação.")
        changed = [key for key, value in asdict(options).items() if value != native["options"][key]]
        if len(changed) != 1:
            raise ValueError("Altere um parâmetro por execução diagnóstica.")
        if (reuse_refined_maps and changed[0] in {"fusion_mode", "fusion_filter"} and options.fusion_mode == 0):
            if source_review is None:
                raise DenseFailure("inputs", "A reutilização exige uma origem inspecionada com mapas finais válidos.")
            replay = _replay_source(source_review, configuration, upstream, inputs, backend, arguments)
    return _run_native(plan.root, base, backend, configuration, upstream, inputs,
                       options, arguments, limits,
                       pixels=resolution_plan(plan.inventory, options).to_dict(orient="records"),
                       replay=replay, progress=progress, rerun=rerun, diagnostic_reason=reason,
                       diagnostic_origin=source_execution_id)


def production_arguments(approved_arguments, plan):
    """Apply the approved mask convention to the verified rasters of this configuration."""
    arguments = dict(approved_arguments)
    arguments.pop("--mask-path", None)
    arguments["--ignore-mask-label"] = 0 if plan.use_masks else -1
    if plan.use_masks:
        arguments["--mask-path"] = MVS_MASKS.as_posix()
    return arguments


def process_production(plan, backend, options, limits, *, approved_arguments, approved_ini,
                       approved_backend, progress=print, rerun=False):
    """Process one fixed-pose configuration with the inspected 08F production method."""
    experiment = plan.upstream.sparse.experiment
    if not 2 <= len(plan.photos) <= 6 or plan.manifest["configuration"]["experiment_id"] != experiment:
        raise DenseFailure("inputs", "A produção exige uma configuração verificada de duas a seis fotografias.")
    if backend.provenance != approved_backend or set(approved_ini) != set(backend.defaults):
        raise DenseFailure("interoperability", "A versão ou as chaves do Densify.ini divergem da política aprovada.")
    arguments = production_arguments(approved_arguments, plan)
    expected = options.arguments(plan.use_masks, plan.candidate)
    if (options.fusion_mode != 0 or options.fusion_filter != 1
            or any(arguments.get(key) != expected[key] for key in (
                "--max-threads", "--resolution-level", "--max-resolution", "--min-resolution",
                "--number-views", "--number-views-fuse", "--iters", "--sub-resolution-levels", "--geometric-iters",
                "--fusion-mode", "--fusion-filter", "--normalize-coordinates", "--tower-mode",
                "--estimate-roi", "--crop-to-roi", "--up-axis", "--remove-dmaps",
            ))
            or not arguments.keys() <= expected.keys()):
        raise DenseFailure("inputs", "A política aprovada é incompatível com a produção de câmeras fixas.")
    verified = load_openmvs_plan(plan.root, experiment, sparse=plan.upstream.sparse,
                                 manifest_path=plan.upstream.manifest_path)
    if (not verified.ready or verified.manifest_sha256 != plan.upstream.manifest_sha256
            or _sha256(plan.manifest_path) != plan.manifest_sha256):
        raise DenseFailure("inputs", "A linhagem ou a aprovação esparsa mudou desde o planejamento.")
    upstream = _upstream_records(plan)
    if _sha256(plan.root / upstream["preparation"]["manifest"]) != upstream["preparation"]["manifest_sha256"]:
        raise DenseFailure("inputs", "A publicação da 08C mudou depois da auditoria.")
    return _run_native(plan.root, plan.root / DENSE / experiment, backend, plan.manifest["configuration"], upstream,
                       _input_records(plan), options, arguments, limits,
                       pixels=resolution_plan(plan.inventory, options).to_dict(orient="records"),
                       progress=progress, rerun=rerun, purpose="fixed_pose_experiment", ini_template=approved_ini)


@dataclass(frozen=True)
class DenseRun:
    processing: ProcessingRun
    directory: Path
    manifest: dict

    @property
    def review_id(self):
        return self.manifest["review_id"]


def _scene_audit(work, directory, backend):
    directory.mkdir(parents=True)
    logs = directory.parent / "logs"
    logs.mkdir(exist_ok=True)
    settings = backend.reader
    with TemporaryDirectory(prefix="08f-reader-") as folder:
        exe = Path(folder) / "openmvs_scene_reader"
        commands = [
            ("scene_reader_build", [settings["compiler"], "-std=c++17", "-O2", "-I", settings["include"],
                                    "-I", settings["opencv_include"], str(CPP_READER), "-o", str(exe)]),
            ("scene_readback", [str(exe), SCENE, str(directory), "--neighbors"]),
        ]
        for label, command in commands:
            result = run_command(command, cwd=work, timeout=120)
            (logs / f"{label}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
            _write_json(logs / f"{label}.json", result.diagnostic())
            if not result.ok:
                raise DenseFailure("interoperability", f"Falha na leitura SDK da cena. Consulte {label}.log.")
    return (
        pd.read_csv(directory / "scene_images.csv", keep_default_na=False,
                    converters={name: float for name in (*K_FIELDS, *R_FIELDS, *C_FIELDS)}),
        pd.read_csv(directory / "scene_metadata.csv").iloc[0].to_dict(),
        pd.read_csv(directory / "scene_neighbors.csv"),
    )


def _depth_paths(work, products):
    return [work / name for name in sorted(products) if re.fullmatch(r"depth\d+\.dmap", name)]


def _depthmap_record(path, work, plan, by_id, samples, sizes, options, scene_sizes):
    depth = read_depthmap(path)
    reference, *neighbors = depth.image_ids
    row = by_id[reference]
    filename = Path(row.path).name
    expected = sizes[filename]
    actual = depth.size
    # It is the longest-side scale that changes K uniformly. Rounding of the
    # secondary raster dimension does not introduce a separate focal scale.
    if (Path(depth.image_path).as_posix() != Path(row.path).as_posix()
            or not (work / depth.image_path).is_file()
            or not neighbors or not set(neighbors) <= set(by_id) - {reference}
            or int(path.stem.removeprefix("depth")) != reference):
        raise DenseFailure("selection", f"Arquivos e IDs de vistas DMAP incompatíveis. {path.name}")
    if (max(actual) != max(expected) or max(abs(a - b) for a, b in zip(actual, expected, strict=True)) > 1
            or max(actual) > options.max_resolution
            or (reference in scene_sizes and scene_sizes[reference] not in {depth.image_size, (row.width, row.height)})):
        raise DenseFailure("geometry", f"Dimensões DMAP, câmera e resolução solicitada incompatíveis. {path.name}")
    preservation = camera_readback(plan.cameras, filename, depth.image_matrix, depth.rotation, depth.center,
                                   depth.image_size, samples, "dmap")
    photo = next(p for p in plan.photos if p.known.name == filename)
    map_names = {Path(by_id[i].path).name for i in depth.image_ids}
    participants = [p for p in plan.photos if p.known.name in map_names]
    masks, overlap_plane = projected_depth_masks(depth, photo, plan.upstream.sparse.preparation, participants)
    record = dict(
        file=path.name, image=photo.label, image_id=reference, referenced_raster=depth.image_path,
        neighbor_global_ids=" ".join(map(str, neighbors)), width=actual[0], height=actual[1],
        camera_width=depth.image_size[0], camera_height=depth.image_size[1],
        native_width=row.width, native_height=row.height, native_pixels=row.width * row.height,
        effective_fraction=actual[0] * actual[1] / (row.width * row.height),
        header_min_m=depth.stored_range[0], header_max_m=depth.stored_range[1],
        confidence_available=depth.confidence is not None, normals_available=depth.normals is not None,
        pixel_views_available=depth.views is not None, overlap_plane_local_z_m=overlap_plane,
        **_file_record(path),
    )
    statistics = dict(image=photo.label, image_id=reference, **depth_diagnostics(depth, masks))
    return depth, record, statistics, preservation


def _view_table(plan, native_neighbors, maps, minimum_angle=3., maximum_angle=65.):
    rows = {row.mvs_index: row for row in plan.rows.itertuples()}
    names = {photo.known.name: photo.label for photo in plan.photos}
    native = {(row.reference_index, row.neighbor_index): row for row in native_neighbors.itertuples()}
    used = {(view.image_ids[0], neighbor) for view in maps.values() for neighbor in view.image_ids[1:]}
    tracks = plan.sparse_points.views.astype(str).str.split().map(set)
    pair_rows = plan.manifest.get("statistics", {}).get("pairs", [])
    pairs = {frozenset((row["image1"], row["image2"])): row for row in pair_rows}
    table = []
    for i, a in rows.items():
        for j, b in rows.items():
            if i == j:
                continue
            edge = native.get((i, j))
            reference, neighbor = names[Path(a.path).name], names[Path(b.path).name]
            pair = pairs.get(frozenset((reference, neighbor)), {})
            shared = int(tracks.map(lambda views: {str(i), str(j)} <= views).sum())
            angle = pair.get("intersection_angle_deg_median")
            if angle is not None and not np.isfinite(angle):
                angle = None
            table.append(dict(
                reference=reference, neighbor=neighbor,
                reference_index=i, neighbor_index=j, reference_id=a.mvs_image_id, neighbor_id=b.mvs_image_id,
                available=True, shared_sparse_before=shared, baseline_m=pair.get("baseline_m"),
                sparse_intersection_angle_median_deg=angle,
                eligible_by_sparse_support_and_angle=bool(shared and angle is not None
                                                           and minimum_angle <= angle <= maximum_angle),
                serialized_in_result=edge is not None, used_for_dmap=(a.mvs_image_id, b.mvs_image_id) in used,
                shared_points=edge.shared_points if edge else None, relative_scale=edge.scale if edge else None,
                angle_deg=math.degrees(edge.angle_rad) if edge else None,
                area_fraction=edge.area_fraction if edge else None, score=edge.score if edge else None,
            ))
    return pd.DataFrame(table)


def _compare_maps(maps, neighbors, consistency, destination, *, preview_limit=3000):
    """Stream directional samples for pairs used by at least one map."""
    edges = {(row.reference_id, row.neighbor_id) for row in neighbors.itertuples() if row.used_for_dmap}
    directions = sorted((a, b) for a, b in edges | {(b, a) for a, b in edges} if a in maps and b in maps)
    rows, previews = [], []
    if not directions:
        return rows, previews
    with gzip.GzipFile(destination, "wb", mtime=0) as compressed, io.TextIOWrapper(compressed, encoding="utf-8") as file:
        for a, b in directions:
            sample = reciprocal_depths(maps[a], maps[b], consistency)
            sample.to_csv(file, index=False, header=not rows)
            rows.append(dict(
                reference_id=a, target_id=b, reference_used_target=(a, b) in edges,
                sampled=len(sample), comparable=int(sample.measured_m.notna().sum()),
                **sample.status.value_counts().to_dict(), **distribution(sample.delta_m, "delta_m"),
            ))
            step = max(1, math.ceil(len(sample) / preview_limit))
            previews.append(sample.iloc[::step].copy())
    return rows, previews


def _external_problem(work, runtime):
    if runtime["returncode"] == 0:
        return None
    log = work / "logs/densify.log"
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 128 * 1024))
        tail = stream.read().decode(errors="replace").lower()
    if any(token in tail for token in ("bad_alloc", "out of memory", "no space left", "killed")):
        return "resources", "Verifique a memória, a swap e o espaço registrados antes de ajustar a resolução."
    if "unable to open" in tail or "invalid project" in tail or "mask image" in tail:
        return "interoperability", "Confira os caminhos, os formatos e o ambiente do programa."
    if "not enough images in view" in tail:
        return "selection", "Confira os pontos compartilhados e os critérios de seleção de vistas."
    if any(stage["stage"] == "views_selected" for stage in runtime["stages"]):
        return "patchmatch", "Consulte o último estágio concluído e os arquivos intermediários preservados."
    return "interoperability", "Consulte o código de retorno e o log completo do programa."


def _clean_json(data):
    if isinstance(data, dict):
        return {str(key): _clean_json(value) for key, value in data.items()}
    if isinstance(data, (tuple, list)):
        return [_clean_json(value) for value in data]
    if isinstance(data, np.generic):
        return _clean_json(data.item())
    return None if isinstance(data, float) and not math.isfinite(data) else data


def _diagnose(plan, native, stage, backend, cell_metres, consistency):
    work, record = native.directory, native.manifest
    products, runtime = record["products"], record["runtime"]
    diagnostics = stage / "diagnostics"
    diagnostics.mkdir()
    problems, geometry, native_neighbors = [], [], pd.DataFrame()
    external_problem = _external_problem(work, runtime)
    if external_problem:
        category, detail = external_problem
        problems.append(dict(category=category, detail=detail))
    samples = _samples(plan.photos)
    scene_sizes, metadata, scene_retains_sparse_structure = {}, {}, None
    has_scene = SCENE in products
    if has_scene:
        try:
            rows, metadata, native_neighbors = _scene_audit(work, stage / "scene_readback", backend)
            scene_sizes = {row.mvs_image_id: (row.width, row.height) for row in rows.itertuples()}
            geometry.append(scene_readback(work, rows, metadata, plan.rows, plan.cameras, samples, plan.use_masks))
            output_points = pd.read_csv(stage / "scene_readback/scene_points.csv", keep_default_na=False)
            fields = ["point_id", "x_m", "y_m", "z_m", "views"]
            scene_retains_sparse_structure = output_points[fields].equals(plan.sparse_points[fields])
        except (DenseFailure, ValueError, KeyError, IndexError) as failure:
            problems.append(dict(category=getattr(failure, "category", "geometry"), detail=str(failure)))
    options = DenseOptions(**record["options"])
    planned = resolution_plan(plan.inventory, options)
    planned = planned.merge(plan.inventory[["image", "filename"]], on="image", validate="one_to_one")
    expected_sizes = {row.filename: (row.width_estimated, row.height_estimated) for row in planned.itertuples()}
    by_id = {row.mvs_image_id: row for row in plan.rows.itertuples()}
    maps, inventory, depths = {}, [], []
    paths = _depth_paths(work, products)
    for path in paths:
        try:
            depth, row, stats, preservation = _depthmap_record(path, work, plan, by_id, samples,
                                                               expected_sizes, options, scene_sizes)
            if depth.image_ids[0] in maps:
                raise DenseFailure("patchmatch", f"DMAP repetido para a mesma vista. {path.name}")
            maps[depth.image_ids[0]] = depth
            inventory.append(row)
            depths.append(stats)
            geometry.append(preservation)
        except (ValueError, KeyError, DenseFailure) as failure:
            problems.append(dict(category=getattr(failure, "category", "patchmatch"), detail=str(failure)))
    camera_table = pd.concat(geometry, ignore_index=True) if geometry else pd.DataFrame()
    ini = parse_ini((work / INI).read_text(encoding="utf-8"))
    neighbors = _view_table(plan, native_neighbors, maps, float(ini["Min Angle"]), float(ini["Max Angle"]))
    scene_geometry = bool(len(camera_table) and
                          camera_table.representation.eq("scene_interface").sum() == len(plan.photos) and
                          camera_table.loc[camera_table.representation == "scene_interface", "passed"].all())
    valid_map_ids = {row["image_id"] for row in depths if row["valid"] > 0}
    map_geometry = bool(len(maps) >= 2 and len(paths) == len(maps)
                        and camera_table.loc[camera_table.representation == "dmap", "passed"].all())
    selected = neighbors.loc[neighbors.used_for_dmap]
    neighbors_verified = bool(len(selected) and set(selected.reference_id) == set(maps)
                              and (not has_scene or selected.serialized_in_result.all()))
    map_valid = bool(map_geometry and len(paths) == len(maps) and all(row["valid"] > 0 for row in depths))
    if not neighbors_verified:
        problems.append(dict(category="selection", detail="A seleção registrada nos mapas requer verificação. Consulte vistas e logs."))
    if not map_valid:
        problems.append(dict(category="patchmatch", detail="Conjunto DMAP incompleto, sem profundidade positiva ou com geometria incompatível."))
    if not map_geometry or (has_scene and not scene_geometry):
        problems.append(dict(category="geometry", detail="Câmeras ou projeções fixas sem confirmação integral. Consulte a auditoria."))
    reciprocal, deltas = _compare_maps(
        maps, neighbors, consistency, diagnostics / "08f_depth_consistency_samples.csv.gz",
    ) if map_geometry else ([], [])
    agreeing = {row["reference_id"] for row in reciprocal if row.get("consistent", 0) > 0}
    consistent = bool(valid_map_ids and agreeing == valid_map_ids)
    if map_valid and not consistent:
        problems.append(dict(category="consistency", detail="Há mapas sem concordância externa observada nos pares avaliados."))
    sparse_comparison, sparse_sample = sparse_depth_comparison(
        plan.sparse_points, plan.cameras, maps if map_geometry else {},
        {Path(row.path).name: row.mvs_index for row in plan.rows.itertuples()}, consistency,
    )
    cloud, cloud_stats, support = None, {}, pd.DataFrame()
    if options.fusion_mode == 0 and PLY in products:
        try:
            cloud = read_dense_ply(work / PLY, len(plan.photos))
            cloud_stats, support = pointcloud_diagnostics(cloud, plan.cameras)
        except ValueError as failure:
            problems.append(dict(category="fusion", detail=str(failure)))
    points = cloud_stats.get("points", 0)
    logged_fused_points = [int(match[1]) for item in runtime["stages"] if item["stage"] == "fusion"
                           if (match := re.search(r"(\d+) points", item["log"]))]
    fused = bool(runtime["returncode"] == 0 and options.fusion_mode == 0 and points > 0
                 and cloud_stats.get("finite_points") == points
                 and logged_fused_points and logged_fused_points[-1] == points)
    supported = bool(points and not support.empty
                     and support.loc[support.distinct_views.between(2, len(plan.photos)), "points"].sum() == points)
    two_views = supported and len(plan.photos) == 2
    associated = cloud_stats.get("associated_counts_by_image", {})
    participation = [{
        "image": photo.label, "image_id": plan.cameras[photo.known.name].image_id,
        "map_valid": plan.cameras[photo.known.name].image_id in valid_map_ids,
        "dense_points_seen": associated.get(photo.known.name, 0),
    } for photo in plan.photos]
    effective = sum(row["map_valid"] and row["dense_points_seen"] > 0 for row in participation)
    if points and effective < len(plan.photos):
        problems.append(dict(category="selection", detail="Há fotografias nominais sem contribuição efetiva na nuvem."))
    if options.fusion_mode == 0 and (not fused or not supported):
        problems.append(dict(category="fusion", detail=(
            "A nuvem precisa de pelo menos duas vistas por vértice e de uma contagem compatível com o log de fusão."
        )))
    masks = plan.upstream.sparse.preparation
    outlines = building_outlines(masks)
    coverage, grids = [], {}
    if points:
        for name, shape in (("main", masks.region), ("context", masks.context), *outlines.items()):
            report, grid = coverage_grid(cloud.xyz, shape, cell_metres)
            coverage.append(dict(region=name, **report))
            grids[name] = grid
        if not coverage[0]["points"] or any(not row["points"] for row in coverage[2:]):
            problems.append(dict(category="quality", detail="Há regiões ou edificações sem pontos. Inspecione as lacunas e a geometria projetada."))
    elif options.fusion_mode == 0 and runtime["returncode"] == 0 and not has_scene and map_valid:
        problems.append(dict(category="publication", detail="Cena de saída ausente após a chamada completa."))
    cloud_stats.update(
        sparse_points=len(plan.sparse_points),
        sparse_unique_xyz=len(plan.sparse_points.drop_duplicates(["x_m", "y_m", "z_m"])),
    )
    if points:
        cloud_stats.update(densification_factor=points / cloud_stats["sparse_points"],
                           unique_densification_factor=cloud_stats["unique_coordinates"] / cloud_stats["sparse_unique_xyz"])
    tables = {
        "view_neighbors": neighbors, "depthmap_inventory": pd.DataFrame(inventory),
        "depthmap_diagnostics": pd.DataFrame(depths), "depth_consistency": pd.DataFrame(reciprocal),
        "sparse_depth_comparison": sparse_comparison, "sparse_depth_samples": sparse_sample,
        "camera_preservation": camera_table, "pointcloud_diagnostics": pd.DataFrame([cloud_stats]),
        "view_support": support, "coverage_diagnostics": pd.DataFrame(coverage[:2]),
        "building_coverage": pd.DataFrame(coverage[2:]), "failures": pd.DataFrame(problems, columns=["category", "detail"]),
        "planned_resolution": planned, "image_participation": pd.DataFrame(participation),
    }
    for key, grid in grids.items():
        tables[f"grid_{key}"] = grid
    checks = pd.read_csv(plan.upstream.sparse.publication / "08c_check_point_configurations.csv")
    tables["reserved_checks"] = checks.loc[checks.experiment_id.eq(record["configuration"]["experiment_id"])
                                            & checks.point_id.isin([33, 35, 36])]
    for name, table in tables.items():
        if len(table.columns):
            table.to_csv(diagnostics / f"08f_{name}.csv", index=False)
    flags = dict(
        inputs_verified=True, external_program_executed=runtime["returncode"] is not None,
        external_program_completed=runtime["returncode"] == 0, neighbors_verified=neighbors_verified,
        depthmaps_produced=len(paths) > 0, depthmaps_valid=map_valid, external_consistency_evaluated=bool(reciprocal),
        reciprocal_consistency_observed=consistent, dense_fusion_completed=bool(options.fusion_mode == 0 and
            any(row["stage"] == "fusion" for row in runtime["stages"])),
        dense_cloud_produced=points > 0, dense_fusion_valid=fused, camera_geometry_preserved=scene_geometry and map_geometry,
        two_view_support_verified=two_views, minimum_view_support_verified=supported, coverage_evaluated=bool(coverage),
        all_nominal_views_participate=effective == len(plan.photos),
    )
    flags["dense_technically_valid"] = bool(
        fused and map_valid and neighbors_verified and scene_geometry and consistent and supported and coverage
        and cloud_stats["points_behind_associated_views"] == 0
    )
    flags["pilot_technically_valid"] = bool(
        flags["dense_technically_valid"] and two_views and flags["all_nominal_views_participate"]
        and cloud_stats["front_all_fraction"] == 1.
    )
    summary = dict(
        images=len(plan.photos), effective_images=effective, scene_points=metadata.get("points"),
        scene_retains_sparse_structure=scene_retains_sparse_structure, maps=len(maps),
        valid_depth_pixels=sum(row["valid"] for row in depths),
        dense_points=points, sparse_points=cloud_stats["sparse_points"], coverage=coverage,
        pointcloud=cloud_stats, depthmaps=inventory, depth_diagnostics=depths,
        camera_discrepancies_max=camera_table.select_dtypes(include=[np.number]).drop(
            columns=["native_width", "native_height", "effective_width", "effective_height", "longest_side_scale"],
            errors="ignore").max().to_dict(),
        problems=problems, ply_role=("fused_cloud" if points else "sparse_export_in_maps_only_mode"
                                    if PLY in products and options.fusion_mode == 1 else None),
    )
    pd.DataFrame([dict(images=len(plan.photos), maps=len(maps), dense_points=points, sparse_points=len(plan.sparse_points),
                       valid_depth_pixels=summary["valid_depth_pixels"], **flags)]).to_csv(
                           diagnostics / "08f_dense_summary.csv", index=False)
    return _clean_json(summary), flags, cloud, maps, grids, outlines, deltas, sparse_sample


def _replay_source(review, configuration, upstream, inputs, backend, arguments):
    native = review.processing
    record = native.manifest
    expected_map_id, _ = processing_identity(configuration, upstream, inputs, backend, arguments,
                                             effective_ini(backend, arguments))
    checks = review.manifest["validation"]
    if (record["depthmaps_request_id"] != expected_map_id or not checks["depthmaps_valid"]
            or not checks["neighbors_verified"] or not checks["external_program_completed"]
            or arguments["--postprocess-dmaps"] != 0 or arguments["--remove-dmaps"] != 0
            or record["replay"] is not None):
        raise DenseFailure("inputs", "A origem não possui os mapas finais compatíveis da primeira estimação.")
    count = sum(stage["stage"] == "geometric_refinement" for stage in record["runtime"]["stages"])
    if count != arguments["--geometric-iters"]:
        raise DenseFailure("inputs", "O log da origem não confirma todas as passagens geométricas solicitadas.")
    maps = {row["file"]: dict(bytes=row["bytes"], sha256=row["sha256"])
            for row in review.manifest["statistics"]["depthmaps"]}
    if (len(maps) != len(configuration["images"])
            or any(record["products"].get(name) != content for name, content in maps.items())):
        raise DenseFailure("inputs", "Inventário dos mapas refinados incompatível com o checkpoint.")
    return dict(execution_id=record["execution_id"], run_path=record["run_path"],
                processing_manifest_sha256=native.manifest_sha256, depthmaps_request_id=expected_map_id,
                analysis_id=review.directory.name, source_review_id=review.review_id, maps=maps)


def _write_pilot_macros(stage, native, summary):
    runtime = native.manifest["runtime"]
    geometry = summary["camera_discrepancies_max"]
    cloud = summary["pointcloud"]
    main = summary["coverage"][0] if summary["coverage"] else {}
    depthmaps = summary["depthmaps"]
    metrics = dict(
        images=summary["images"], version=native.manifest["backend"]["reported_version"],
        requested_resolution=native.manifest["options"]["max_resolution"], maps=summary["maps"],
        valid_depth_pixels=summary["valid_depth_pixels"], dense_points=summary["dense_points"],
        densification_factor=cloud.get("densification_factor"), density_main=main.get("density_per_m2"),
        occupancy_main=main.get("cell_occupancy_fraction"),
        seconds=runtime["elapsed_seconds"], peak_rss_mib=(runtime["external_peak_rss_bytes"] / 1024**2
                                                         if runtime["external_peak_rss_bytes"] is not None else None),
        native_products_mib=sum(runtime["native_products_bytes"].values()) / 1024**2,
        center_max=scientific_tex(geometry["center_m"], 3) if geometry.get("center_m") is not None else None,
        projection_max=scientific_tex(geometry["projection_px"], 3) if geometry.get("projection_px") is not None else None,
    )
    if depthmaps:
        metrics["effective_resolutions"] = ", ".join(
            rf"\ensuremath{{{row['width']}\times{row['height']}}}" for row in depthmaps
        )
    support = stage / "diagnostics/08f_view_support.csv"
    if support.is_file():
        table = pd.read_csv(support)
        metrics["two_view_points"] = int(table.loc[table.distinct_views == 2, "points"].sum())
    for name, value in metrics.items():
        if value is not None:
            save_variable_as_tex(f"sfm_dense_pilot_{name}", value,
                                 stage / "variables" / f"08f_c01_{name}.tex", precision=4, rebuild=False)


def _review_payload(native, analysis_id, products):
    return dict(
        execution_id=native.manifest["execution_id"], analysis_id=analysis_id,
        processing_manifest_sha256=native.manifest_sha256,
        native_scene=native.manifest["products"].get(SCENE), pointcloud=native.manifest["products"].get(PLY),
        analysis_products={name: record for name, record in products.items() if name != REVIEW.as_posix()},
    )


def analyze_pilot(plan, processing, backend, *, cell_metres=1., consistency=ConsistencySettings()):
    if processing.manifest["experiment"] != "C01" or processing.manifest["processing_purpose"] == "fixed_pose_experiment":
        raise ValueError("A análise piloto está vinculada à C01.")
    return _analyze_dense(plan, processing, backend, cell_metres=cell_metres, consistency=consistency)


def analyze_production(plan, processing, backend, *, cell_metres=1., consistency=ConsistencySettings()):
    if processing.manifest["processing_purpose"] != "fixed_pose_experiment":
        raise ValueError("A análise de produção requer uma execução experimental da 08G.")
    return _analyze_dense(plan, processing, backend, cell_metres=cell_metres, consistency=consistency)


def _analyze_dense(plan, processing, backend, *, cell_metres, consistency):
    """Publish a hash-bound review without modifying or recreating the native products."""
    from . import analise_densa, mapas_profundidade, visualizacao_densa

    if not math.isfinite(cell_metres) or cell_metres <= 0:
        raise ValueError("O lado da célula deve ser positivo e finito.")
    native = load_processing(plan.root, processing.directory)
    if (native.manifest["upstream"] != _upstream_records(plan)
            or native.manifest["configuration"] != plan.manifest["configuration"]
            or native.manifest["backend"] != backend.provenance):
        raise DenseFailure("inputs", "A análise requer a mesma linhagem e a compilação que produziu os arquivos.")
    code = {Path(path).name: _sha256(Path(path)) for path in
            (__file__, CPP_READER, analise_densa.__file__, mapas_profundidade.__file__, visualizacao_densa.__file__)}
    settings = dict(cell_metres=cell_metres, consistency=asdict(consistency),
                    sample="uniform ranks of valid raster pixels, independently in each direction",
                    occupancy="occupied positive-area cells / all positive-area cells",
                    area_weighted_occupancy="effective area of occupied cells / polygon area")
    production = native.manifest["processing_purpose"] == "fixed_pose_experiment"
    request = identity(dict(processing=native.manifest_sha256, settings=settings, code=code, sdk=backend.reader))
    base = native.directory / "analysis"
    with _lock(base):
        for path in base.glob(f"*/{MANIFEST}"):
            if re.fullmatch(ID_PATTERN, path.parent.name) and _read_json(path).get("analysis_request_id") == request:
                return _load_analysis(native, path.parent)
        analysis_id = uuid4().hex
        stage = base / f".work-{analysis_id}"
        stage.mkdir()
        final = base / analysis_id
        start = perf_counter()
        try:
            with monitor_analysis_memory() as memory:
                summary, flags, cloud, maps, grids, outlines, deltas, sparse = _diagnose(
                    plan, native, stage, backend, cell_metres, consistency,
                )
                prefix = f"08g-{native.manifest['experiment'].lower()}" if production else "08f-c01"
                display_counts = visualizacao_densa.write_pilot_figures(
                    stage / "figures", plan, cloud, maps, grids, outlines, deltas, sparse, prefix=prefix,
                )
            if not production:
                _write_pilot_macros(stage, native, summary)
            products = _products(stage)
            review_payload = _review_payload(native, analysis_id, products)
            review_id = identity(review_payload)
            (stage / REVIEW.parent).mkdir()
            _write_json(stage / REVIEW, dict(
                review_id=review_id, **review_payload, technical_checks=flags,
                assess=["superfícies e bordas dos telhados", "terreno ao redor", "lacunas",
                        "artefatos, superfícies flutuantes e pontos isolados",
                        "descontinuidades, duplicações e deformações aparentes", "compatibilidade com as fotografias"],
            ))
            products[REVIEW.as_posix()] = _file_record(stage / REVIEW)
            record = dict(
                schema=1, execution_id=native.directory.name, analysis_id=analysis_id,
                run_path=final.relative_to(plan.root).as_posix(), analysis_request_id=request,
                created_at_utc=datetime.now(timezone.utc).isoformat(),
                experiment=native.manifest["experiment"], configuration=native.manifest["configuration"],
                processing_purpose=native.manifest["processing_purpose"],
                processing_manifest_sha256=native.manifest_sha256, processing_manifest=native.manifest["run_path"] + "/" + PROCESS_MANIFEST,
                upstream=native.manifest["upstream"], inputs=native.manifest["inputs"], backend=native.manifest["backend"],
                command=native.manifest["command"], native_products=native.manifest["products"],
                eop_fixed=True, iop_fixed=True, world_coordinates_unit="metre", coordinate_normalization=False, tower_mode=0,
                statistics=summary, validation=flags, analysis_settings=settings, code=code,
                resource_diagnostics=native.manifest["runtime"] | memory | dict(analysis_seconds=perf_counter() - start,
                    analysis_payload_bytes=sum(entry["bytes"] for entry in products.values())),
                display_counts=display_counts, review_id=review_id, products=products,
                readiness_at_publication=dict(pilot_visually_approved=False, two_view_dense_viability_demonstrated=False,
                                              production_settings_selected=False, inputs_ready_for_08g=False),
            )
            _write_json(stage / MANIFEST, record)
            stage.rename(final)
            try:
                return _load_analysis(native, final)
            except BaseException:
                final.rename(stage)
                raise
        except BaseException as failure:
            with suppress(OSError):
                _write_json(stage / "08f_failure.json", dict(category="publication", stage="analysis", error=str(failure)))
            failed = base / f".failed-{analysis_id}"
            stage.rename(failed)
            failure.add_note(f"Produtos de análise preservados em {failed}.")
            raise


def _load_analysis(processing, directory):
    path = directory / MANIFEST
    record = _read_json(path)
    if (path.is_symlink() or directory.is_symlink() or not re.fullmatch(ID_PATTERN, directory.name)
            or directory.parent != processing.directory / "analysis" or record["schema"] != 1
            or record["analysis_id"] != directory.name or record["execution_id"] != processing.directory.name
            or processing.root / record["run_path"] != directory
            or record["processing_manifest_sha256"] != processing.manifest_sha256):
        raise ValueError("Identidade da análise 08F incompatível.")
    verify_products(directory, record["products"])
    payload = _review_payload(processing, directory.name, record["products"])
    review = _read_json(directory / REVIEW)
    if (record["review_id"] != identity(payload) or review["review_id"] != record["review_id"]
            or any(review[key] != value for key, value in payload.items())
            or review["technical_checks"] != record["validation"]):
        raise ValueError("O identificador de revisão diverge dos produtos auditados.")
    return DenseRun(processing, directory, record)


def inspect_run(root=None, execution_id=None, analysis_id=None, *, experiment="C01"):
    """Verify one archived run and its chosen analysis without running OpenMVS."""
    root = find_repository_root(root)
    if not re.fullmatch(r"C0[1-8]", experiment):
        raise ValueError("Identificador de configuração SfM/MVS inválido.")
    base = root / DENSE / experiment
    if execution_id is None:
        directory = _latest(base, PROCESS_MANIFEST).parent
    elif re.fullmatch(ID_PATTERN, execution_id):
        directory = base / execution_id
    else:
        raise ValueError("EXECUTION_ID inválido.")
    native = load_processing(root, directory)
    if native.manifest["experiment"] != experiment:
        raise ValueError("A execução pertence a outra configuração.")
    base = directory / "analysis"
    if analysis_id is None:
        analysis = _latest(base, MANIFEST).parent
    elif re.fullmatch(ID_PATTERN, analysis_id):
        analysis = base / analysis_id
    else:
        raise ValueError("ANALYSIS_ID inválido.")
    return _load_analysis(native, analysis)


def read_diagnostic(run, name):
    path = f"diagnostics/08f_{name}.csv"
    if path not in run.manifest["products"]:
        return pd.DataFrame()
    return pd.read_csv(run.directory / path)


@dataclass(frozen=True)
class ProductionPolicy:
    max_resolution: int | str
    min_resolution: int
    fusion_filter: int
    patchmatch_iterations: int
    subresolution_levels: int
    geometric_iterations: int
    justification: str
    number_views: int = 0
    number_views_fuse: int = 2

    def __post_init__(self):
        if self.max_resolution != "native" and (
            type(self.max_resolution) is not int or self.max_resolution < self.min_resolution
        ):
            raise ValueError("Selecione a resolução máxima em pixels ou native.")
        DenseOptions(max_resolution=self.min_resolution, min_resolution=self.min_resolution,
                     fusion_filter=self.fusion_filter, patchmatch_iterations=self.patchmatch_iterations,
                     subresolution_levels=self.subresolution_levels, geometric_iterations=self.geometric_iterations)
        if self.number_views != 0 or self.number_views_fuse != 2 or not self.justification.strip():
            raise ValueError("A política exige pelo menos duas vistas, todos os vizinhos e fundamentação explícita.")


def _decisions(run, kind):
    decisions = []
    for path in (run.directory / "review" / kind).glob("*.json"):
        entry = _read_json(path)
        if (path.is_symlink() or not re.fullmatch(REVIEW_PATTERN, path.stem)
                or identity(entry) != path.stem or entry["review_id"] != run.review_id):
            raise ValueError(f"Registro de decisão visual ou metodológica incompatível. {path}")
        decisions.append((entry["recorded_at_utc"], path.stem, entry))
    return max(decisions, default=(None, None, None))


def _save_decision(run, kind, entry):
    directory = run.directory / "review" / kind
    directory.mkdir(exist_ok=True)
    _, previous_id, previous = _decisions(run, kind)
    if previous is not None and all(previous.get(key) == value for key, value in entry.items()):
        return previous_id
    record = dict(review_id=run.review_id, recorded_at_utc=datetime.now(timezone.utc).isoformat(), **entry)
    decision_id = identity(record)
    temporary = directory / (decision_id + ".part")
    _write_json(temporary, record)
    temporary.replace(directory / (decision_id + ".json"))
    return decision_id


def _verified_review(run, review_id):
    if not isinstance(review_id, str) or not re.fullmatch(REVIEW_PATTERN, review_id):
        raise ValueError("Informe o review_id exato dos produtos inspecionados.")
    verified = inspect_run(run.processing.root, run.processing.directory.name, run.directory.name)
    if verified.review_id != review_id:
        raise ValueError("O review_id informado pertence a outros produtos.")
    return verified


def record_visual_review(run, review_id, *, useful, notes):
    """Record an explicit review decision and its exact set of hashed artifacts."""
    if type(useful) is not bool or not isinstance(notes, str) or not notes.strip():
        raise ValueError("Informe a utilidade visual e registre a justificativa.")
    run = _verified_review(run, review_id)
    if useful and not run.manifest["validation"]["pilot_technically_valid"]:
        raise ValueError("A aprovação exige uma execução tecnicamente válida.")
    with _lock(run.directory / "review"):
        return _save_decision(run, "visual", dict(useful=useful, notes=notes.strip()))


def select_production_policy(run, review_id, policy):
    run = _verified_review(run, review_id)
    if not isinstance(policy, ProductionPolicy):
        raise ValueError("Forneça uma política de resolução e parâmetros explicitamente selecionada.")
    with _lock(run.directory / "review"):
        _, visual_id, visual = _decisions(run, "visual")
        if visual is None or visual["useful"] is not True or not run.manifest["validation"]["pilot_technically_valid"]:
            raise ValueError("Selecione a política após aprovar a utilidade da execução revisada.")
        return _save_decision(run, "production", dict(visual_decision_id=visual_id, policy=asdict(policy)))


def readiness(run):
    if run is None:
        return dict(pilot_technically_valid=False, pilot_visually_approved=False,
                    two_view_dense_viability_demonstrated=False, production_settings_selected=False, inputs_ready_for_08g=False)
    _, visual_id, visual = _decisions(run, "visual")
    _, _, production = _decisions(run, "production")
    technical = run.manifest["validation"]["pilot_technically_valid"]
    approved = bool(visual and visual["useful"] is True and technical)
    production_selected = bool(approved and production and production["visual_decision_id"] == visual_id)
    return run.manifest["validation"] | dict(
        pilot_visually_approved=approved, two_view_dense_viability_demonstrated=approved,
        production_settings_selected=production_selected, inputs_ready_for_08g=production_selected,
        production_policy=production["policy"] if production_selected else None,
    )


def publish_article_artifacts(run, review_id):
    """Promote the explicitly approved pilot's figures and macros via existing tools."""
    run = _verified_review(run, review_id)
    paper = run.processing.root / "paper"
    with _lock(run.directory / "review"):
        if (run.manifest["processing_purpose"] != "computational_viability_pilot"
                or not readiness(run)["pilot_visually_approved"]):
            raise ValueError("A promoção de figuras e macros exige a aprovação visual do piloto.")
        with _lock(run.processing.directory.parent / ".article"), TemporaryDirectory(prefix=".08f-article-", dir=paper) as folder:
            stage = Path(folder)
            variables = stage / "variables"
            variables.mkdir()
            for path in (paper / "variables").glob("*.tex"):
                shutil.copyfile(path, variables / path.name)
            updates = []
            for name in run.manifest["products"]:
                relative = Path(name)
                if relative.parent in (Path("variables"), Path("figures")):
                    artifact = stage / relative
                    artifact.parent.mkdir(exist_ok=True)
                    shutil.copyfile(run.directory / relative, artifact)
                    updates.append((artifact, paper / relative))
            combined = build_variables_tex(variables, stage / "variables_all.tex")
            content = combined.read_text(encoding="utf-8").replace(
                f"% Source dir:   {variables.as_posix()}", "% Source dir:   paper/variables", 1,
            )
            combined.write_text(content, encoding="utf-8")
            for source, target in updates:
                target.parent.mkdir(exist_ok=True)
                os.replace(source, target)
            os.replace(combined, paper / combined.name)
    return [target for _, target in updates]
