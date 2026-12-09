"""Plan, validate and publish fixed-orientation sparse reconstructions (08D)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
from contextlib import contextmanager, closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fcntl import LOCK_EX, flock
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import shapely
from PIL import Image

from .camera_colmap import (
    ColmapPose, KnownImage, MIN_DEPTH_M, PinholeIntrinsics, export_known_camera_model,
    in_sensor, matrix_from_quaternion_xyzw, project_pinhole, quaternion_xyzw,
)
from .paths import find_repository_root, module_path
from .proveniencia_armazenamento import checkpoint_source_hash, source_matches
from .publicacao import report_outputs
from .preparacao_imagens import (
    MANIFEST as PREPARATION_MANIFEST, MODEL_FILES, PREPARATION, STAGE,
    PreparationPlan, PreparationSettings, plan_preparation,
)
from .reconstrucao_telhados import XYZ, identity
from .sfm_environment import CondaSettings, software_versions
from .validacao_camera_colmap import max_vector_error

SPARSE = STAGE / "sparse"
MANIFEST = "08d_sparse_manifest.json"
WORKER = Path(__file__).with_name("pycolmap_worker.py").resolve()
PREPARATION_NOTEBOOK = "code/08c-preparacao_imagens.ipynb"
TOLERANCES = dict(rotation=1e-12, quaternion=1e-12, center_m=1e-9,
                  translation_m=1e-9, intrinsics_px=1e-9, projection_px=1e-6)
STAGES = ("prepare", "features", "matches", "verify", "triangulate", "validate")
PAIRS = ["image_id1", "image_id2"]
INDICES = ["index1", "index2"]
BINARY_MODEL_FILES = {"cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"}


@dataclass(frozen=True)
class SparseSettings:
    threads: int = 8
    max_image_size: int = 5000
    max_features: int = 16384
    max_ratio: float = 0.8
    max_distance: float = 0.7
    sampson_px: float = 2.0
    min_angle_deg: float = 1.5
    max_reprojection_px: float = 4.0
    coverage_cell_m: float = 5.0
    seed: int = 0

    def __post_init__(self):
        for value in (self.threads, self.max_image_size, self.max_features):
            if type(value) is not int or value < 1:
                raise ValueError("Threads, dimensão limite e feições devem ser inteiros positivos.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("Use uma semente inteira entre 0 e 2³¹ − 1.")
        if not 0 < self.max_ratio <= 1 or not 0 < self.max_distance <= np.pi:
            raise ValueError("Limites da comparação de descritores inválidos.")
        if not 0 < self.min_angle_deg <= 90:
            raise ValueError("O ângulo agudo mínimo deve estar no intervalo (0, 90].")
        for value in (self.sampson_px, self.max_reprojection_px, self.coverage_cell_m):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Os limiares em pixels e a célula da grade devem ser positivos e finitos.")


@dataclass(frozen=True)
class SparsePhoto:
    label: str
    known: KnownImage
    intrinsics: PinholeIntrinsics
    pixels: Path
    mask: Path
    pixels_sha256: str
    mask_sha256: str
    valid_fraction: float


@dataclass(frozen=True)
class SparsePlan:
    preparation: PreparationPlan
    publication: Path
    manifest: dict
    manifest_sha256: str
    configuration: dict
    photos: tuple[SparsePhoto, ...]
    notebook_hash_matches: bool

    @property
    def ready(self):
        return preparation_ready(self.manifest)

    @property
    def experiment(self):
        return self.configuration["experiment_id"]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file_record(path):
    return dict(bytes=path.stat().st_size, sha256=_sha256(path))


def _products(directory):
    return {
        p.relative_to(directory).as_posix(): _file_record(p)
        for p in sorted(directory.rglob("*")) if p.is_file()
    }


def verify_products(directory, products):
    """Verify regular, contained files against byte lengths and SHA-256."""
    if not products:
        raise ValueError(f"Manifesto sem produtos em {directory}.")
    for name, record in products.items():
        path = directory / name
        if (
            Path(name).is_absolute() or not path.resolve().is_relative_to(directory.resolve())
            or not path.is_file() or path.is_symlink() or _file_record(path) != record
        ):
            raise ValueError(f"Produto ausente, alterado ou fora da publicação: {path}")


def preparation_ready(manifest):
    summary = manifest["summary"]
    external = manifest["validation"]["pycolmap"]
    return (
        summary.get("visual_approval_recorded") is True and summary.get("inputs_ready_for_08d") is True
        and manifest["validation"].get("numerical_projection") == "passed"
        and external.get("status") == "passed" and external.get("points3D") == 0
        and summary.get("prepared_images") == external.get("verified_images") == len(manifest["rasters"])
        and summary.get("confirmed_mask_valid") == summary["confirmed_observations"]
        and summary.get("mask_invalid_pixels_in_main") == 0
    )


def _current_preparation_manifest(root):
    paths = [
        p for p in (root / PREPARATION / "full").glob(f"*/{PREPARATION_MANIFEST}")
        if re.fullmatch(r"[a-f0-9]{32}", p.parent.name)
    ]
    if not paths:
        raise FileNotFoundError("Publique a preparação integral com o notebook 08C.")
    # Schema 1 records the manifest last, immediately before atomic publication.
    return max(paths, key=lambda p: (p.stat().st_mtime_ns, p.parent.name))


def verify_preparation(root, path):
    """Validate the 08C publication itself, before checking its current upstream."""
    manifest = _read_json(path)
    if (
        manifest.get("schema") != 1 or manifest.get("mode") != "full"
        or not re.fullmatch(r"[a-f0-9]{32}", manifest.get("run_id", ""))
        or not re.fullmatch(r"[a-f0-9]{64}", manifest.get("request_id", ""))
        or path != root / PREPARATION / "full" / manifest["run_id"] / PREPARATION_MANIFEST
        or path.parent.relative_to(root).as_posix() != manifest.get("run_path")
        or manifest["method"].get("world_coordinates") != "cartesian local, metres"
        or manifest["method"].get("resolution_scale") != 1
        or manifest["method"].get("mask_values") != {"valid": 255, "invalid": 0}
    ):
        raise ValueError(f"Identidade ou método da publicação 08C inválidos: {path}")
    required = {f"camera_model/{name}" for name in MODEL_FILES}
    required.add("08c_image_mapping.csv")
    if not required <= manifest["products"].keys():
        raise ValueError("A publicação 08C não contém seu modelo de câmeras e mapeamento.")
    verify_products(path.parent, manifest["products"])
    return manifest


def read_known_model(directory):
    """Read the camera-only PINHOLE format published by 08C and 08D."""
    cameras, images = {}, {}
    for line in (directory / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, model, width, height, *params = line.split()
        camera_id = int(key)
        if model != "PINHOLE" or camera_id in cameras or len(params) != 4:
            raise ValueError(f"Câmera PINHOLE inválida ou repetida: {line}")
        cameras[camera_id] = PinholeIntrinsics(int(width), int(height), *map(float, params))
    names = set()
    for line in (directory / "images.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, w, x, y, z, tx, ty, tz, cid, name = line.split(maxsplit=9)
        i, c = int(key), int(cid)
        if i in images or name in names or c not in cameras or Path(name).name != name:
            raise ValueError(f"Identidade inválida no modelo conhecido: {line}")
        pose = ColmapPose(matrix_from_quaternion_xyzw([float(v) for v in (x, y, z, w)]),
                          np.array([float(v) for v in (tx, ty, tz)]))
        images[i] = KnownImage(i, name, c, pose)
        names.add(name)
    if (
        any(line.strip() and not line.lstrip().startswith("#")
            for line in (directory / "points3D.txt").read_text(encoding="utf-8").splitlines())
        or set(cameras) != {im.camera_id for im in images.values()}
    ):
        raise ValueError("O modelo conhecido deve conter apenas câmeras usadas e poses fixas.")
    return cameras, images


def _check_rasters(directory, mapping, camera, mask_stats):
    size = (camera.width, camera.height)
    pixel_path, mask_path = directory / mapping.image_path, directory / mapping.mask_path
    with Image.open(pixel_path) as image:
        if (image.format, image.mode, image.size) != ("PNG", mapping.channels, size):
            raise ValueError(f"{pixel_path}: formato, canais ou dimensões divergentes da 08C.")
        image.verify()
    with Image.open(mask_path) as mask:
        if (mask.format, mask.mode, mask.size) != ("PNG", "L", size):
            raise ValueError(f"{mask_path}: máscara incompatível com o recorte.")
        histogram = mask.histogram()
    total = camera.width * camera.height
    fraction = histogram[255] / total
    if (
        histogram[0] + histogram[255] != total or mask_stats["total_pixels"] != total
        or mask_stats["valid_pixels"] != histogram[255] or mask_stats["invalid_pixels"] != histogram[0]
        or mask_stats["valid_fraction"] != fraction
    ):
        raise ValueError(f"{mask_path}: valores ou contagens de validade divergentes da 08C.")
    return fraction


def load_sparse_plans(root=None, experiments=None):
    """Audit the full 08C publication once and select independent 07C inputs."""
    root = find_repository_root(root)
    source = _current_preparation_manifest(root)
    digest = _sha256(source)
    manifest = verify_preparation(root, source)
    plan = plan_preparation(root, PreparationSettings(**manifest["settings"]))
    if (
        manifest["upstream"] != plan.upstream
        or identity(manifest["configurations"]) != identity(plan.configurations)
        or set(manifest["rasters"]) != set(plan.photos) or len(plan.photos) != 8
        or set(manifest["input_sha256"]) != set(plan.input_hashes)
        or manifest["summary"]["prepared_images"] != len(plan.photos)
    ):
        raise ValueError("A publicação integral da 08C diverge do plano atual 07C ou dos produtos 08B.")
    # Raw notebook bytes can change as the notebook saves execution metadata.
    # All upstream data and all source modules in its manifest must match.
    for name, actual in plan.input_hashes.items():
        if name != PREPARATION_NOTEBOOK and not source_matches(name, manifest["input_sha256"][name], actual):
            raise ValueError(f"Entrada da 08C alterada desde a publicação: {name}")
    eligible = {row["experiment_id"]: row for row in plan.configurations if 2 <= len(row["images"]) <= 6}
    requested = tuple(eligible) if experiments is None else tuple(experiments)
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= eligible.keys():
        raise ValueError(f"Seleção de experimentos de duas a seis vistas incompatível com a 07C. {requested}")
    directory = source.parent
    cameras, known = read_known_model(directory / "camera_model")
    mapping = pd.read_csv(directory / "08c_image_mapping.csv")
    if (
        len(mapping) != len(plan.photos) or set(mapping.image) != set(plan.photos)
        or set(known) != {item.image_id for item in plan.photos.values()}
    ):
        raise ValueError("O modelo da 08C deve identificar as oito fotografias.")
    photos = {}
    for row in mapping.itertuples():
        expected = plan.photos[row.image]
        actual = known[expected.image_id]
        camera = cameras[actual.camera_id]
        if (
            (row.image_id, row.camera_id, row.ideal_filename) != (actual.image_id, actual.camera_id, actual.name)
            or actual.camera_id != expected.image_id or actual.name != expected.filename
            or row.image_path != f"images/{actual.name}" or row.mask_path != f"masks/{actual.name}"
            or not row.raster_prepared or row.channels != expected.mode
            or row.original_sha256 != expected.source_sha256 or camera != expected.intrinsics
            or np.max(np.abs(actual.pose.rotation - expected.pose.rotation)) > TOLERANCES["rotation"]
            or max_vector_error(actual.pose.translation, expected.pose.translation) > TOLERANCES["translation_m"]
            or max_vector_error(actual.pose.center, expected.pose.center) > TOLERANCES["center_m"]
        ):
            raise ValueError(f"A fotografia {row.image} diverge da geometria publicada na 08C.")
        if not {row.image_path, row.mask_path} <= manifest["products"].keys():
            raise ValueError(f"Raster ou máscara sem hash na 08C: {row.image}.")
        valid = _check_rasters(directory, row, camera, manifest["rasters"][row.image]["mask_stats"])
        photos[row.image] = SparsePhoto(
            row.image, actual, camera, directory / row.image_path, directory / row.mask_path,
            manifest["products"][row.image_path]["sha256"], manifest["products"][row.mask_path]["sha256"], valid,
        )
    if _sha256(source) != digest:
        raise ValueError("Manifesto da 08C alterado durante a inspeção.")
    return {experiment: SparsePlan(
        plan, directory, manifest, digest, eligible[experiment],
        tuple(photos[name] for name in eligible[experiment]["images"]),
        plan.input_hashes[PREPARATION_NOTEBOOK] == manifest["input_sha256"][PREPARATION_NOTEBOOK],
    ) for experiment in requested}


def load_sparse_plan(root=None, experiment="C01"):
    """Read the latest full 08C manifest for one configuration."""
    return load_sparse_plans(root, (experiment,))[experiment]


def configuration_inventory(plan):
    """The selected image identities and geometry from the verified 08C model."""
    return pd.DataFrame([
        dict(
            experiment_id=plan.experiment, configuration_id=plan.configuration["configuration_id"],
            image=p.label, name=p.known.name, image_id=p.known.image_id, camera_id=p.known.camera_id,
            **asdict(p.intrinsics), valid_fraction=p.valid_fraction, image_sha256=p.pixels_sha256,
            mask_sha256=p.mask_sha256, pose_sha256=_pose_hash(p),
            intrinsics_sha256=identity(asdict(p.intrinsics)),
        )
        for p in plan.photos
    ])


def relative_pose(first, second):
    rotation = second.rotation @ first.rotation.T
    return ColmapPose(rotation, second.translation - rotation @ first.translation)


def essential_matrix(pose):
    x, y, z = pose.translation
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ pose.rotation


def fundamental_matrix(essential, camera1, camera2):
    return np.linalg.solve(camera2.matrix.T, essential) @ np.linalg.inv(camera1.matrix)


def sampson_squared(fundamental, first, second):
    """Return squared Sampson discrepancies in pixels, with NaN for invalid rows."""
    f = np.asarray(fundamental, dtype=float)
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if f.shape != (3, 3) or first.shape != second.shape or first.ndim != 2 or first.shape[1] != 2:
        raise ValueError("Esperadas uma matriz 3×3 e duas tabelas de coordenadas (N, 2).")
    result = np.full(len(first), np.nan)
    scale = np.max(np.abs(f))
    if not np.isfinite(scale) or scale == 0:
        return result
    valid = np.isfinite(first).all(axis=1) & np.isfinite(second).all(axis=1)
    a = np.column_stack((first[valid], np.ones(valid.sum())))
    b = np.column_stack((second[valid], np.ones(valid.sum())))
    f = f / scale
    with np.errstate(over="ignore", invalid="ignore"):
        fa, ftb = a @ f.T, b @ f
        den = np.square(fa[:, :2]).sum(axis=1) + np.square(ftb[:, :2]).sum(axis=1)
        num = np.square(np.einsum("ij,ij->i", b, fa))
        use = (den > np.finfo(float).eps**2) & np.isfinite(den) & np.isfinite(num)
        result[np.flatnonzero(valid)[use]] = num[use] / den[use]
    return np.where(np.isfinite(result), result, np.nan)


def reprojection_residuals(pose, intrinsics, xyz, measured):
    q = pose.world_to_camera(xyz)
    return project_pinhole(q, intrinsics) - measured, q[..., 2]


def intersection_angles_deg(xyz, center1, center2):
    a, b = np.asarray(xyz) - center1, np.asarray(xyz) - center2
    # atan2 gives stable acute angles for nearly collinear rays.
    area = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.where((area == 0) & (dot == 0), np.nan, np.degrees(np.arctan2(area, np.abs(dot))))


def _pose_hash(photo):
    return identity(dict(R=photo.known.pose.rotation.tolist(), t=photo.known.pose.translation.tolist()))


def _samples(photos):
    return {
        p.known.name: (
            p.known.pose.center + p.known.pose.world_rays(
                [[0.5, 0.5], [p.intrinsics.width / 2, p.intrinsics.height / 2],
                 [p.intrinsics.width - 0.5, p.intrinsics.height - 0.5]], p.intrinsics,
            ) * np.array([[30], [120], [600]])
        ).tolist() for p in photos
    }


def camera_preservation(snapshots, photos, samples):
    """Compare independent fixed XYZ projections and camera identities at each readback."""
    diagnostics = []
    for name, snapshot in snapshots.items():
        images = {row["image_id"]: row for row in snapshot["images"]}
        cameras = {row["camera_id"]: row for row in snapshot["cameras"]}
        if (
            set(images) != {p.known.image_id for p in photos}
            or set(cameras) != {p.known.camera_id for p in photos}
            or snapshot["num_reg_images"] != len(photos)
            or snapshot["num_frames"] != len(photos) or snapshot["num_rigs"] != len(cameras)
        ):
            raise ValueError(f"Identidades das câmeras divergentes em {name}.")
        for photo in photos:
            im, intrinsics = photo.known, photo.intrinsics
            actual, camera = images[im.image_id], cameras[im.camera_id]
            pose = im.pose
            expected_q, actual_q = quaternion_xyzw(pose.rotation), np.asarray(actual["quaternion_xyzw"])
            expected_uv = project_pinhole(pose.world_to_camera(samples[im.name]), intrinsics)
            differences = dict(
                intrinsics_px=float(np.max(np.abs(np.asarray(camera["params"]) - intrinsics.parameters))),
                rotation=float(np.max(np.abs(np.asarray(actual["rotation"]) - pose.rotation))),
                quaternion=float(min(np.linalg.norm(actual_q - expected_q), np.linalg.norm(actual_q + expected_q))),
                translation_m=max_vector_error(actual["translation"], pose.translation),
                center_m=max(max_vector_error(actual[key], pose.center) for key in ("center", "image_projection_center")),
                projection_px=max_vector_error(actual["projection"], expected_uv),
            )
            same_identity = (
                actual["camera_id"] == im.camera_id and actual["name"] == im.name
                and actual["frame_id"] == im.image_id and actual["rig_id"] == im.camera_id
                and camera["model"] == "PINHOLE"
                and (camera["width"], camera["height"]) == (intrinsics.width, intrinsics.height)
            )
            diagnostics.append(dict(
                model=name, image=photo.label, image_id=im.image_id, camera_id=im.camera_id,
                frame_id=actual["frame_id"], rig_id=actual["rig_id"],
                identity_ok=same_identity, **differences,
                passed=same_identity and all(np.isfinite(v) and v <= TOLERANCES[k] for k, v in differences.items()),
            ))
    return pd.DataFrame(diagnostics)


def _require_fixed(diagnostics, destination):
    diagnostics.to_csv(destination, index=False)
    if not diagnostics.passed.all():
        raise ValueError(f"Os POIs ou POEs foram alterados. Examine {destination.name}.")


def _statistics(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, min=None, p05=None, median=None, p95=None, max=None, rmse=None)
    return dict(
        n=len(values), min=float(values.min()), p05=float(np.quantile(values, .05)),
        median=float(np.median(values)), p95=float(np.quantile(values, .95)),
        max=float(values.max()), rmse=float(np.sqrt(np.mean(np.square(values)))),
    )


def verify_epipolar(matches, photos, threshold):
    diagnostics, known_pairs, pair_rows = [], [], []
    for a, b in combinations(sorted(photos, key=lambda p: p.known.image_id), 2):
        i, j = a.known.image_id, b.known.image_id
        e = essential_matrix(relative_pose(a.known.pose, b.known.pose))
        f = fundamental_matrix(e, a.intrinsics, b.intrinsics)
        known_pairs.append(dict(image_id1=i, image_id2=j, E=e.tolist(), F=f.tolist()))
        pair = matches.loc[matches.image_id1.eq(i) & matches.image_id2.eq(j)].copy()
        uv1, uv2 = pair[["u1_px", "v1_px"]].to_numpy(), pair[["u2_px", "v2_px"]].to_numpy()
        ds = sampson_squared(f, uv1, uv2)
        ds[~(in_sensor(uv1, a.intrinsics) & in_sensor(uv2, b.intrinsics))] = np.nan
        pair["sampson_squared_px2"] = ds
        pair["sampson_px"] = np.sqrt(ds)
        pair["known_compatible"] = (pair.sampson_px <= threshold).astype(int)
        pair["accepted"] = (pair.known_compatible.eq(1) & pair.ransac_inlier.eq(1)).astype(int)
        row = dict(
            image_id1=i, image_id2=j, image1=a.label, image2=b.label,
            candidates_before_descriptor_filters=None, descriptor_matches=len(pair),
            ransac_inliers=int(pair.ransac_inlier.sum()), known_compatible=int(pair.known_compatible.sum()),
            accepted=int(pair.accepted.sum()), invalid_sampson=int(np.isnan(ds).sum()), sampson_limit_px=threshold,
        )
        for limit in (1, 2, 4):
            below = pair.sampson_px <= limit
            row[f"known_at_{limit}px"] = int(below.sum())
            row[f"accepted_at_{limit}px"] = int((below & pair.ransac_inlier.eq(1)).sum())
        row.update({f"sampson_{k}": v for k, v in _statistics(pair.sampson_px).items()})
        pair_rows.append(row)
        diagnostics.append(pair)
    if sum(map(len, diagnostics)) != len(matches):
        raise ValueError("Encontradas correspondências fora da configuração selecionada.")
    return pd.concat(diagnostics, ignore_index=True), known_pairs, pd.DataFrame(pair_rows)


def _run_worker(work, action, options, conda, timeout):
    """Run a cancellable Conda process group and retain requests and logs on disk."""
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    request = logs / f"{action}.request.json"
    response = logs / f"{action}.response.json"
    stdout, stderr = (logs / f"{action}.{stream}.log" for stream in ("stdout", "stderr"))
    _write_json(request, dict(**options, action=action, response=response.relative_to(work).as_posix()))
    executable = conda.resolve()
    args = [executable or "conda", "run", "--no-capture-output", "-n", conda.colmap,
            "python", str(WORKER), request.relative_to(work).as_posix()]
    start = perf_counter()
    error = None
    code = None
    with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
        if executable:
            try:
                with subprocess.Popen(
                    args, cwd=work, stdout=out, stderr=err, start_new_session=True,
                    env={**os.environ, "LC_ALL": "C", "CONDA_REPORT_ERRORS": "false"},
                ) as process:
                    try:
                        code = process.wait(timeout=timeout)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt) as interruption:
                        # Conda launches a wrapper and a Python child. Stop both
                        # before moving the directory or retrying a stage.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        code = process.wait()
                        error = f"Tempo limite excedido após {timeout} s."
                        if isinstance(interruption, KeyboardInterrupt):
                            _write_json(logs / f"{action}.command.json", dict(
                                args=args, returncode=code, error="Interrompido pelo operador.",
                            ))
                            raise
            except OSError as failure:
                error = str(failure)
        else:
            error = "Executável Conda indisponível."
    command = dict(args=args, returncode=code, error=error, wall_seconds=perf_counter() - start)
    _write_json(logs / f"{action}.command.json", command)
    if code == 0 and response.is_file():
        return {**_read_json(response), "command": command}
    detail = stderr.read_text(encoding="utf-8", errors="replace")
    missing = not executable or any(marker in detail for marker in (
        "EnvironmentLocationNotFound", "EnvironmentNameNotFound", "Could not find conda environment",
        "No module named 'pycolmap'",
    ))
    if missing and action == "audit":
        return dict(status="not_run", reason=error or detail.strip(), command=command)
    raise RuntimeError(f"PyCOLMAP {action}: {error or f'código {code}'}. {detail[-2500:].strip()}")


def inspect_pycolmap(conda=None, *, timeout=90):
    with TemporaryDirectory(prefix="sfm08d-api-") as directory:
        return _run_worker(Path(directory), "audit", {}, conda or CondaSettings(), timeout)


def _triangulation_request(settings):
    return {key: getattr(settings, key) for key in ("threads", "seed", "min_angle_deg", "max_reprojection_px")}


def _synthetic_settings(settings):
    # The control has its own geometry and exercises stable reference tolerances.
    return SparseSettings(threads=settings.threads, seed=settings.seed)


def _reprojection_diagnostics(points, observations, photos, settings):
    if points.empty or points.point_id.duplicated().any() or not np.isfinite(points[["x_m", "y_m", "z_m"]]).all().all():
        raise ValueError("A reconstrução deve conter pontos tridimensionais finitos e únicos.")
    if (
        set(observations.point_id) != set(points.point_id)
        or not observations.image_id.isin([p.known.image_id for p in photos]).all()
        or observations.duplicated(["image_id", "point2d_idx"]).any()
        or observations.duplicated(["point_id", "image_id"]).any()
    ):
        raise ValueError("Observações duplicadas, ausentes ou externas à configuração.")
    xyz_cols = ["x_m", "y_m", "z_m"]
    diag = observations.merge(points[["point_id", *xyz_cols]], on="point_id", validate="many_to_one")
    centers = {p.known.image_id: p.known.pose.center for p in photos}
    for photo in photos:
        indices = diag.image_id.eq(photo.known.image_id)
        group = diag.loc[indices]
        uv = group[["u_px", "v_px"]].to_numpy()
        if not in_sensor(uv, photo.intrinsics).all():
            raise ValueError(f"Observações fora do recorte de {photo.label}.")
        residual, depth = reprojection_residuals(photo.known.pose, photo.intrinsics, group[xyz_cols].to_numpy(), uv)
        diag.loc[indices, "depth_m"] = depth
        diag.loc[indices, ["delta_u_px", "delta_v_px"]] = residual
    diag["residual_2d_px"] = np.hypot(diag.delta_u_px, diag.delta_v_px)
    track = diag.groupby("point_id").agg(
        track_length=("image_id", "size"), max_reprojection_px=("residual_2d_px", "max"),
        mean_reprojection_px=("residual_2d_px", "mean"), min_camera_depth_m=("depth_m", "min"),
    )
    if len(photos) == 2 and not track.track_length.eq(2).all():
        raise ValueError("O par exige observações nas duas vistas para cada ponto.")
    angles = pd.Series(0., index=track.index)
    for i, j in combinations(sorted(centers), 2):
        both = diag.loc[diag.image_id.eq(i), ["point_id", *xyz_cols]].set_index("point_id")
        both = both.loc[both.index.isin(diag.loc[diag.image_id.eq(j), "point_id"])]
        sample = intersection_angles_deg(both[xyz_cols].to_numpy(), centers[i], centers[j])
        angles.loc[both.index] = np.maximum(angles.loc[both.index], sample)
    track["max_acute_angle_deg"] = angles
    metrics = diag[["depth_m", "residual_2d_px"]]
    if (
        not np.isfinite(metrics).all().all() or (diag.depth_m <= MIN_DEPTH_M).any()
        or (diag.residual_2d_px > settings.max_reprojection_px + 1e-9).any()
        or not np.isfinite(angles).all() or (angles < settings.min_angle_deg - 1e-10).any()
        or not track.track_length.between(2, len(photos)).all()
    ):
        raise ValueError("A nuvem falhou na validação de profundidade, ângulo, resíduos ou tracks.")
    by_id = points.set_index("point_id")
    if not np.allclose(track.mean_reprojection_px, by_id.loc[track.index, "colmap_mean_error_px"], atol=1e-6, rtol=0):
        raise ValueError("A média de erros COLMAP diverge das reprojeções independentes.")
    return diag, track.reset_index()


def _synthetic_case(work, outside, settings, conda, timeout):
    work.mkdir()
    origin = np.array([1400., 850., 5.])
    cameras = (
        (PinholeIntrinsics(418, 309, 1086, 1076, -166, 434), PinholeIntrinsics(302, 413, 1071, 1080, -157, 47))
        if outside else
        (PinholeIntrinsics(418, 309, 536, 529, 210, 153), PinholeIntrinsics(302, 413, 522, 533, 148, 209))
    )
    offsets = ([0., 0., 0.], [.65, -1.35 if outside else -.1, 0.])
    xs = np.linspace(1.6, 1.88, 5) if outside else np.linspace(.25, .65, 5)
    ys = np.linspace(-1.45, -.95, 5) if outside else np.linspace(-.25, .25, 5)
    xyz = origin + np.array([(x, y, z) for z in (5.1, 5.3) for x in xs for y in ys])
    images = work / "images"
    images.mkdir()
    photos, keypoints = [], {}
    for n, (i, camera, offset) in enumerate(zip((4, 8), cameras, offsets, strict=True)):
        theta = n * .02
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        pose = ColmapPose(rotation, -rotation @ (origin + offset))
        name = f"synthetic_{i}.png"
        raster = images / name
        Image.new("RGB", (camera.width, camera.height), (110, 140, 175)).save(raster)
        photos.append(SparsePhoto(name, KnownImage(i, name, i, pose), camera, raster, raster, "", "", 1.))
        uv = project_pinhole(pose.world_to_camera(xyz), camera)
        if not in_sensor(uv, camera).all():
            raise ValueError("Observação artificial fora do domínio da câmera sintética.")
        keypoints[name] = uv.astype(np.float32).astype(float).tolist()
    _export_seed(work / "known_model", photos)
    samples = _samples(photos)
    initialized = _run_worker(work, "prepare", dict(samples=samples), conda, timeout)
    _run_worker(work, "synthetic_matches", dict(keypoints=keypoints), conda, timeout)
    frame = pd.DataFrame(
        [(4, 8, n, n, *a, *b, 1) for n, (a, b) in enumerate(zip(*keypoints.values(), strict=True))],
        columns=[*PAIRS, *INDICES, "u1_px", "v1_px", "u2_px", "v2_px", "ransac_inlier"],
    )
    epipolar, pairs, _ = verify_epipolar(frame, photos, settings.sampson_px)
    epipolar.to_csv(work / "08d_epipolar_diagnostics.csv", index=False)
    verified = _run_worker(work, "verify", dict(known_pairs=pairs), conda, timeout)
    if verified["geometry_matches"] != len(xyz):
        raise ValueError("O filtro de poses conhecidas rejeitou observações sintéticas exatas.")

    request = dict(samples=samples, images="images", **_triangulation_request(settings))
    rejected_count = None
    if outside:
        control = work / "native_control"
        control.mkdir()
        for name in ("known_model", "images"):
            shutil.copytree(work / name, control / name)
        for name in ("database.db", "08d_epipolar_diagnostics.csv"):
            shutil.copyfile(work / name, control / name)
        rejected = _run_worker(control, "triangulate", dict(**request, diagnose_native_rejection=True), conda, timeout)
        rejected_count = rejected["model"]["binary"]["num_points3D"]
        _require_fixed(camera_preservation(rejected["model"], photos, samples), control / "cameras.csv")
        if rejected_count:
            raise ValueError("O teste de controle mudou de comportamento para pontos principais externos.")
    reconstruction = _run_worker(work, "triangulate", request, conda, timeout)
    cameras_check = camera_preservation(reconstruction["model"], photos, samples)
    _require_fixed(cameras_check, work / "cameras.csv")
    points = pd.read_csv(work / "08d_sparse_points.csv")
    observations = pd.read_csv(work / "observations.csv")
    residual, tracks = _reprojection_diagnostics(points, observations, photos, settings)
    first = observations.loc[observations.image_id.eq(4)].sort_values("point2d_idx")
    second = observations.loc[observations.image_id.eq(8)].set_index("point_id").reindex(first.point_id)
    if (
        len(points) != len(xyz) or not np.array_equal(first.point2d_idx, np.arange(len(xyz)))
        or not np.array_equal(second.point2d_idx, first.point2d_idx)
    ):
        raise ValueError("Pontos ou associações incorretos no ensaio de duas vistas.")
    recovered = points.set_index("point_id").loc[first.point_id, ["x_m", "y_m", "z_m"]].to_numpy()
    xyz_error = max_vector_error(recovered, xyz)
    reprojection = _statistics(residual.residual_2d_px)
    if xyz_error > 1e-5 or reprojection["max"] > 1e-4:
        raise ValueError("A triangulação sintética divergiu das coordenadas e projeções esperadas.")
    return dict(
        method=reconstruction["method"], native_control_points=rejected_count,
        points=len(points), geometry_matches=verified["geometry_matches"], database_identities=initialized["identities"],
        observations=len(observations), max_xyz_error_m=xyz_error, reprojection_px=reprojection,
        min_angle_deg=float(tracks.max_acute_angle_deg.min()),
        cameras={k: float(cameras_check[k].max()) for k in TOLERANCES},
        camera_heuristics=reconstruction["camera_heuristics"], resources=reconstruction["resources"],
        solver=reconstruction.get("solver"),
    )


def run_synthetic(conda=None, *, settings=None, destination=None, timeout=120, api=None):
    """Exercise two views with centered and eccentric intrinsics in isolated directories."""
    conda = conda or CondaSettings()
    api = api if api is not None else inspect_pycolmap(conda, timeout=timeout)
    if api["status"] != "passed":
        return dict(status=api["status"], reason=api.get("reason", "Auditoria da API reprovada."))
    settings = _synthetic_settings(settings or SparseSettings())
    work = Path(destination).resolve() if destination is not None else Path(mkdtemp(prefix="sfm08d-synthetic-"))
    work.mkdir(parents=True, exist_ok=True)
    cases = {
        name: _synthetic_case(work / name, outside, settings, conda, timeout)
        for name, outside in (("centered", False), ("outside", True))
    }
    report = dict(status="passed", backend_sha256=api["backend_sha256"], versions=api["versions"],
                  settings=_triangulation_request(settings) | {"sampson_px": settings.sampson_px}, **cases)
    _write_json(work / "08d_synthetic_report.json", report)
    return dict(**report, directory=str(work))


def _export_seed(directory, photos):
    return export_known_camera_model(
        directory, {p.known.camera_id: p.intrinsics for p in photos}, [p.known for p in photos],
    )


@dataclass(frozen=True)
class SparseStage:
    directory: Path
    record: dict
    reused: bool


@contextmanager
def _lock(base):
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".lock").open("a", encoding="utf-8") as stream:
        flock(stream, LOCK_EX)
        yield


def _preserve_failed(work, base, label):
    failed = base / ".failures" / label
    failed.mkdir(parents=True, exist_ok=True)
    target = failed / uuid4().hex
    work.rename(target)
    return target


def _stage_cache(base, stage, inputs, build):
    """Use an immutable, hash-verified checkpoint or atomically create one."""
    key = identity(inputs)
    parent = base / ".cache" / stage
    target = parent / key
    with _lock(base):
        parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            try:
                record = _read_json(target / "stage.json")
                if record["stage"] != stage or record["key"] != key or identity(record["inputs"]) != key:
                    raise ValueError("Identidade do checkpoint divergente.")
                verify_products(target, record["products"])
                return SparseStage(target, record, True)
            except (OSError, ValueError, KeyError, TypeError):
                _preserve_failed(target, base, f"{stage}-invalid-cache")
        work = Path(mkdtemp(prefix=".staging-", dir=parent))
        start = perf_counter()
        try:
            result = build(work)
            record = dict(stage=stage, key=key, inputs=inputs, result=result,
                          elapsed_seconds=perf_counter() - start, products=_products(work))
            if not record["products"]:
                raise ValueError("Estágio sem produtos.")
            _write_json(work / "stage.json", record)
            work.rename(target)
        except BaseException as failure:
            failed = _preserve_failed(work, base, stage)
            if isinstance(failure, Exception):
                raise RuntimeError(f"Falha 08D em {stage}. Produtos de diagnóstico em {failed}. {failure}") from failure
            raise
    return SparseStage(target, record, False)


class SparseRun:
    """Orchestrate one configuration and reuse compatible stages in its namespace."""

    def __init__(self, plan, settings=None, conda=None, *, timeout=1800, api=None, synthetic=None):
        if not plan.ready:
            raise ValueError("A reconstrução científica exige aprovação visual e prontidão na publicação integral da 08C.")
        self.plan = plan
        self.settings = settings or SparseSettings()
        self.conda = conda or CondaSettings()
        self.timeout = timeout
        self.root = plan.preparation.root
        self.base = self.root / SPARSE / plan.experiment
        self.api = api if api is not None else inspect_pycolmap(self.conda)
        if self.api["status"] != "passed":
            raise RuntimeError(f"Auditoria PyCOLMAP incompleta: {self.api.get('reason', self.api['status'])}")
        self.synthetic = synthetic if synthetic is not None else run_synthetic(
            self.conda, settings=self.settings, api=self.api,
        )
        control = _synthetic_settings(self.settings)
        if (
            self.synthetic["status"] != "passed"
            or self.synthetic["backend_sha256"] != self.api["backend_sha256"]
            or self.synthetic["settings"] != (_triangulation_request(control) | {"sampson_px": control.sampson_px})
        ):
            raise ValueError("A validação sintética precisa corresponder à versão e aos critérios da execução.")
        self.snapshots = _samples(plan.photos)
        self.completed = {}
        self.versions = software_versions("numpy", "scipy", "pandas", "Pillow", "shapely", "matplotlib")
        paths = [module_path(name) for name in (
            "reconstrucao_sfm", "pycolmap_worker", "camera_colmap", "pycolmap_probe", "validacao_camera_colmap",
            "visualizacao_sfm", "plotting", "latex_utils", "build_variables_tex", "sfm_environment", "paths",
            "preparacao_imagens", "reconstrucao_telhados",
        )]
        self.source_hashes = {path: _sha256(self.root / path) for path in paths}
        self.inventory = configuration_inventory(plan)
        self.base.mkdir(parents=True, exist_ok=True)
        self.disk_available = shutil.disk_usage(self.base).free
        n = len(plan.photos)
        max_matches = self.api["defaults"]["FeatureMatchingOptions"]["max_num_matches"]
        self.disk_budget = 64 * 2**20 + n * self.settings.max_features * 1024 + n * (n - 1) // 2 * max_matches * 640
        if self.disk_available < self.disk_budget:
            raise OSError(f"Espaço disponível {self.disk_available} B abaixo do orçamento 08D de {self.disk_budget} B.")

    def execute(self, stage):
        """Execute one notebook stage, requiring its dependencies in the current session."""
        predecessor_index = STAGES.index(stage) - 1
        if predecessor_index >= 0 and STAGES[predecessor_index] not in self.completed:
            raise ValueError(f"Conclua {STAGES[predecessor_index]} antes de {stage}.")
        settings = self.settings
        options = {
            "prepare": {}, "features": {k: getattr(settings, k) for k in ("threads", "max_image_size", "max_features")},
            "matches": {k: getattr(settings, k) for k in ("threads", "max_ratio", "max_distance", "seed")},
            "verify": {"sampson_px": settings.sampson_px}, "triangulate": _triangulation_request(settings),
            "validate": {"coverage_cell_m": settings.coverage_cell_m},
        }[stage]
        sources = self.source_hashes if stage == "validate" else {
            name: value for name, value in self.source_hashes.items()
            if Path(name).stem not in {"visualizacao_sfm", "latex_utils", "build_variables_tex", "plotting"}
        }
        inputs = dict(
            configuration=self.plan.configuration, preparation_sha256=self.plan.manifest_sha256,
            backend_sha256=self.api["backend_sha256"], backend_versions=self.api["versions"], kernel_versions=self.versions,
            sources={name: checkpoint_source_hash(name, value) for name, value in sources.items()},
            stage=stage, options=options,
        )
        if predecessor_index >= 0:
            parent = self.completed[STAGES[predecessor_index]]
            inputs["parent"] = dict(key=parent.record["key"], products=identity(parent.record["products"]))
        else:
            inputs["photos"] = self.inventory.to_dict(orient="records")
        result = _stage_cache(self.base, stage, inputs, lambda work: self._build(stage, work, options))
        previous = self.completed.get(stage)
        if previous and previous.record != result.record:
            for later in STAGES[predecessor_index + 2:]:
                self.completed.pop(later, None)
        self.completed[stage] = result
        return result

    def _build(self, stage, work, options):
        for name in STAGES[:STAGES.index(stage)]:
            item = self.completed[name]
            verify_products(item.directory, item.record["products"])
        paths = {name: item.directory for name, item in self.completed.items()}
        root_from_work = Path(os.path.relpath(self.root, work))

        def relative(path):
            return (root_from_work / path.relative_to(self.root)).as_posix()

        photos = self.plan.photos
        request = dict(options)
        if stage == "prepare":
            _export_seed(work / "known_model", photos)
            self.inventory.to_csv(work / "08d_configuration_inventory.csv", index=False)
            request["samples"] = self.snapshots
        elif stage == "features":
            shutil.copytree(paths["prepare"] / "known_model", work / "known_model")
            request.update(
                parent_db=relative(paths["prepare"] / "database.db"),
                images=relative(self.plan.publication / "images"),
                photos={p.known.name: dict(mask=relative(p.mask), all_valid=p.valid_fraction == 1) for p in photos},
            )
        elif stage == "matches":
            request["parent_db"] = relative(paths["features"] / "database.db")
        elif stage == "verify":
            raw = pd.read_csv(paths["matches"] / "descriptor_matches.csv")
            epipolar, pairs, summary = verify_epipolar(raw, photos, self.settings.sampson_px)
            epipolar.to_csv(work / "08d_epipolar_diagnostics.csv", index=False)
            summary.to_csv(work / "08d_pair_diagnostics.csv", index=False)
            request = dict(known_pairs=pairs, parent_db=relative(paths["matches"] / "database.db"))
        elif stage == "triangulate":
            shutil.copytree(paths["prepare"] / "known_model", work / "known_model")
            shutil.copyfile(paths["verify"] / "08d_epipolar_diagnostics.csv", work / "08d_epipolar_diagnostics.csv")
            request.update(
                parent_db=relative(paths["verify"] / "database.db"),
                samples=self.snapshots, images=relative(self.plan.publication / "images"),
            )
        else:
            return self._diagnose(work, paths)
        uses_rasters = stage in {"features", "triangulate"}
        if uses_rasters:
            self._verify_rasters()
        result = _run_worker(work, stage, request, self.conda, self.timeout)
        if uses_rasters:
            self._verify_rasters()
        if stage == "prepare":
            _require_fixed(camera_preservation({"input": result["model"]}, photos, self.snapshots),
                           work / "08d_seed_camera_preservation.csv")
        if stage == "verify" and result["geometry_matches"] != int(summary.accepted.sum()):
            raise ValueError("O banco contém um número diferente de correspondências aceitas.")
        if stage == "triangulate":
            _require_fixed(camera_preservation(result["model"], photos, self.snapshots),
                           work / "08d_camera_preservation.csv")
        return result

    def _diagnose(self, work, paths):
        from .visualizacao_sfm import render_diagnostics

        model = paths["triangulate"]
        points = pd.read_csv(model / "08d_sparse_points.csv")
        observations = pd.read_csv(model / "observations.csv")
        residual, tracks = _reprojection_diagnostics(points, observations, self.plan.photos, self.settings)
        ply_error = _verify_exports(model, points)
        try:
            database = model / "database.db"
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError("Banco final com inconsistências SQLite.")
        except sqlite3.Error as error:
            raise ValueError("Falha na verificação de integridade do banco final.") from error

        epipolar = pd.read_csv(paths["verify"] / "08d_epipolar_diagnostics.csv")
        pairs = pd.read_csv(paths["verify"] / "08d_pair_diagnostics.csv")
        for n in (1, 2):
            link = observations[["image_id", "point2d_idx", "point_id"]].rename(columns={
                "image_id": f"image_id{n}", "point2d_idx": f"index{n}", "point_id": f"track{n}",
            })
            epipolar = epipolar.merge(link, on=[f"image_id{n}", f"index{n}"], how="left", validate="many_to_one")
        used = epipolar.accepted.eq(1) & epipolar.track1.notna() & epipolar.track1.eq(epipolar.track2)
        epipolar["used_in_final_tracks"] = used.astype(int)
        pairs = pairs.merge(epipolar.groupby(PAIRS)["used_in_final_tracks"].sum(),
                            on=PAIRS, how="left", validate="one_to_one")
        pairs["used_in_final_tracks"] = pairs.used_in_final_tracks.fillna(0).astype(int)
        if len(self.plan.photos) == 2 and int(used.sum()) != len(points):
            raise ValueError("Cada ponto deste par deve corresponder a uma associação verificada.")
        epipolar.drop(columns=["track1", "track2"]).to_csv(work / "08d_epipolar_diagnostics.csv", index=False)
        pairs.to_csv(work / "08d_pair_diagnostics.csv", index=False)
        residual.to_csv(work / "08d_reprojection_diagnostics.csv", index=False)
        tracks.to_csv(work / "08d_track_diagnostics.csv", index=False)
        stats = [
            dict(image=p.label, image_id=p.known.image_id, points_seen=int(residual.image_id.eq(p.known.image_id).sum()),
                 **_statistics(residual.loc[residual.image_id.eq(p.known.image_id), "residual_2d_px"]))
            for p in self.plan.photos
        ]
        pd.DataFrame(stats).to_csv(work / "08d_reprojection_by_image.csv", index=False)
        coverage, grid, outlines, references = spatial_coverage(points, self.plan.preparation, self.settings.coverage_cell_m)
        coverage.to_csv(work / "08d_coverage_diagnostics.csv", index=False)
        grid.to_csv(work / "08d_coverage_grid.csv", index=False)
        with report_outputs(self.root, "08d", work) as reports:
            render_diagnostics(reports, self.plan, paths["features"], pairs, epipolar, points,
                               residual, tracks, grid, outlines, references, self.settings.coverage_cell_m)
        return dict(
            points=len(points), observations=len(residual), images=len(self.plan.photos),
            features=sum(photo["features"] for photo in self.completed["features"].record["result"]["photos"]),
            descriptor_matches=int(pairs.descriptor_matches.sum()), ransac_inliers=int(pairs.ransac_inliers.sum()),
            known_compatible=int(pairs.known_compatible.sum()), verified_matches=int(pairs.accepted.sum()),
            matches_in_final_tracks=int(pairs.used_in_final_tracks.sum()),
            reprojection_px=_statistics(residual.residual_2d_px),
            track_length_counts={str(k): int(v) for k, v in tracks.track_length.value_counts().sort_index().items()},
            intersection_angle_deg=_statistics(tracks.max_acute_angle_deg),
            camera_depth_m=_statistics(residual.depth_m),
            spatial_coordinates_m={axis: _statistics(points[f"{axis}_m"]) for axis in "xyz"},
            extent_m={axis: float(points[f"{axis}_m"].max() - points[f"{axis}_m"].min()) for axis in "xyz"},
            main_region_points=int(coverage.loc[coverage.region.eq("main"), "points"].iloc[0]),
            main_region_fraction=float(coverage.loc[coverage.region.eq("main"), "fraction"].iloc[0]),
            context_region_points=int(coverage.loc[coverage.region.eq("context"), "points"].iloc[0]),
            planning_height_points=int(coverage.loc[coverage.region.eq("planning_height_range"), "points"].iloc[0]),
            coverage_main_cells=dict(total=int(grid.in_main.sum()), occupied=int((grid.in_main & grid.main_points.gt(0)).sum())),
            coverage_context_cells=dict(total=int(grid.in_context.sum()),
                                        occupied=int((grid.in_context & grid.context_points.gt(0)).sum())),
            ply_float32_max_xyz_error_m=ply_error,
            per_image=stats,
        )

    @property
    def review_id(self):
        validated = self.completed["validate"].record
        return identity(dict(key=validated["key"], products=validated["products"]))

    def publish(self, *, approved_review_id=None):
        """Publish an immutable pilot, optionally with approval for these exact diagnostics."""
        if "validate" not in self.completed:
            raise ValueError("Conclua a validação numérica antes da publicação.")
        if approved_review_id is not None and approved_review_id != self.review_id:
            raise ValueError("O identificador de aprovação não corresponde à nuvem e aos diagnósticos desta execução.")
        with _lock(self.base):
            for stage in STAGES:
                result = self.completed[stage]
                verify_products(result.directory, result.record["products"])
            self._verify_inputs()
            return self._publish(approved_review_id)

    def _verify_inputs(self):
        run = self.plan
        source = run.publication / PREPARATION_MANIFEST
        latest = _current_preparation_manifest(self.root)
        if latest != source or _sha256(source) != run.manifest_sha256:
            raise ValueError("A publicação 08C mudou durante a 08D. Refaça o planejamento.")
        verify_products(run.publication, run.manifest["products"])
        all_sources = run.preparation.input_hashes | self.source_hashes
        for name, digest in all_sources.items():
            if name != PREPARATION_NOTEBOOK and not source_matches(name, digest, _sha256(self.root / name)):
                raise ValueError(f"Entrada ou módulo alterado durante a 08D: {name}")

    def _verify_rasters(self):
        for photo in self.plan.photos:
            for path, digest in ((photo.pixels, photo.pixels_sha256), (photo.mask, photo.mask_sha256)):
                if _sha256(path) != digest:
                    raise ValueError(f"Raster alterado desde o planejamento 08D: {path}")

    def _publish(self, approved_review_id):
        from .visualizacao_sfm import write_article_variables

        execution_id = uuid4().hex
        destination = self.base / execution_id
        work = Path(mkdtemp(prefix=".staging-", dir=self.base))
        try:
            diagnostics = work / "diagnostics"
            diagnostics.mkdir()
            for action in STAGES:
                stage = self.completed[action]
                for name in stage.record["products"]:
                    path = Path(name)
                    origin = stage.directory / path
                    if path.parent == Path("logs"):
                        place = work / "logs" / action / path.name
                    elif path.suffix == ".csv" and path.parent == Path("."):
                        # The final diagnostics retain all the match records and
                        # add a column describing actual support in the tracks.
                        place = diagnostics / path
                    elif action == "triangulate" and path.parts[0] in ("sparse_model", "sparse_text", "pointcloud"):
                        place = work / path
                    elif action == "validate" and path.parts[0] == "figures":
                        place = work / path
                        place.parent.mkdir(parents=True, exist_ok=True)
                        place.hardlink_to(origin)
                        continue
                    else:
                        continue
                    place.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(origin, place)
            shutil.copytree(self.completed["prepare"].directory / "known_model", work / "known_model")
            shutil.copyfile(self.completed["triangulate"].directory / "database.db", work / "database.db")
            summary = self.completed["validate"].record["result"]
            feature_stats = self.completed["features"].record["result"]["photos"]
            resources = dict(
                disk_free_bytes_at_start=self.disk_available, disk_budget_bytes_estimate=self.disk_budget,
                staged_processing_seconds=sum(self.completed[s].record["elapsed_seconds"] for s in STAGES[:-1]),
                stages={
                    name: dict(
                        checkpoint=result.directory.relative_to(self.root).as_posix(),
                        elapsed_seconds=result.record["elapsed_seconds"], reused=result.reused,
                        **result.record["result"].get("resources", {}),
                        command_wall_seconds=result.record["result"].get("command", {}).get("wall_seconds"),
                    ) for name, result in self.completed.items()
                },
            )
            _write_json(diagnostics / "08d_resource_diagnostics.json", resources)
            pd.json_normalize(summary, sep="_").to_csv(diagnostics / "08d_sparse_summary.csv", index=False)
            if self.plan.experiment == "C01":
                with report_outputs(self.root, "08d", work) as reports:
                    write_article_variables(reports / "variables", summary, feature_stats, resources)
            _write_json(work / "logs" / "08d_api.json", self.api)
            _write_json(work / "logs" / "08d_synthetic.json", {k: v for k, v in self.synthetic.items() if k != "directory"})
            approved = approved_review_id is not None
            _write_json(work / MANIFEST, dict(
                schema=1, execution_id=execution_id, published_at_utc=datetime.now(timezone.utc).isoformat(),
                run_path=destination.relative_to(self.root).as_posix(), request_id=self.completed["validate"].record["key"],
                configuration=self.plan.configuration, settings=asdict(self.settings),
                tolerances=TOLERANCES, review_id=self.review_id,
                visual_approval_recorded=approved, approved_review_id=approved_review_id,
                inputs_ready_for_08e=approved,
                validation=dict(
                    numerical="passed", synthetic="passed", binary_roundtrip="passed", products="passed",
                    coverage_diagnostics="computed", coverage_reviewed=approved,
                ),
                upstream=dict(
                    plan_07c=self.plan.preparation.upstream["plan_07c"], preparation_08c=self.plan.manifest["run_id"],
                    preparation_manifest=(self.plan.publication / PREPARATION_MANIFEST).relative_to(self.root).as_posix(),
                    preparation_manifest_sha256=self.plan.manifest_sha256, preparation_approved=True,
                    notebook_08c_file_hash_matches=self.plan.notebook_hash_matches,
                ),
                photos=[
                    dict(
                        **row, image_path=p.pixels.relative_to(self.root).as_posix(),
                        mask_path=p.mask.relative_to(self.root).as_posix(),
                    ) for p, row in zip(self.plan.photos, self.inventory.to_dict(orient="records"), strict=True)
                ],
                spatial_diagnostics=dict(
                    grid_cell_m=self.settings.coverage_cell_m,
                    planning_z_m=[self.plan.preparation.settings.z_min_m, self.plan.preparation.settings.z_max_m],
                    context_buffer_m=self.plan.preparation.settings.context_buffer_m,
                ),
                code=self.source_hashes, backend=self.api["versions"], backend_sha256=self.api["backend_sha256"],
                kernel=self.versions, world_coordinates="cartesian local, metres",
                triangulation=self.completed["triangulate"].record["result"]["method"],
                database_identities=self.completed["prepare"].record["result"]["identities"],
                ply=dict(xyz="float32", color="uint8", use="visualization",
                         max_xyz_error_m=summary["ply_float32_max_xyz_error_m"]),
                stages={name: result.record["key"] for name, result in self.completed.items()},
                effective_options={
                    name: {key: result.record["result"][key] for key in (
                        "options", "reader_options", "pairing", "verification", "bundle_adjustment",
                    ) if key in result.record["result"]}
                    for name, result in self.completed.items() if name in {"features", "matches", "triangulate"}
                },
                determinism="Input identity only. Bitwise reproducibility across threads has not been tested.",
                statistics=summary, resources=resources, products=_products(work),
            ))
            check = _read_json(work / MANIFEST)
            verify_products(work, check["products"])
            work.rename(destination)
        except BaseException:
            _preserve_failed(work, self.base, "publication")
            raise
        return destination


def _verify_exports(directory, points):
    if {p.name for p in (directory / "sparse_model").iterdir()} != BINARY_MODEL_FILES:
        raise ValueError("O modelo binário deve conter câmeras, rigs, frames, imagens e pontos.")
    # PyCOLMAP 4.2.1 exports binary XYZ (float32) and RGB (uint8).
    cloud = directory / "pointcloud" / "sparse.ply"
    with cloud.open("rb") as stream:
        header = []
        for _ in range(20):
            line = stream.readline().strip()
            if line == b"end_header":
                break
            header.append(line)
        xyz = points[["x_m", "y_m", "z_m"]].to_numpy()
        xyz32 = xyz.astype(np.float32)
        if (
            line != b"end_header" or b"format binary_little_endian 1.0" not in header
            or any(f"property float {a}".encode() not in header for a in "xyz")
            or any(f"property uchar {c}".encode() not in header for c in ("red", "green", "blue"))
            or f"element vertex {len(points)}".encode() not in header
            or cloud.stat().st_size - stream.tell() != len(points) * 15
            or not np.isfinite(xyz32).all()
        ):
            raise ValueError("A exportação PLY diverge do formato ou das contagens esperadas.")
        dtype = np.dtype([(a, "<f4") for a in "xyz"] + [(c, "u1") for c in ("red", "green", "blue")])
        vertices = np.fromfile(stream, dtype=dtype, count=len(points))
    expected = np.empty(len(points), dtype=dtype)
    for name, values in zip("xyz", xyz32.T, strict=True):
        expected[name] = values
    for color in ("red", "green", "blue"):
        expected[color] = points[color].to_numpy()
    if not np.array_equal(np.sort(vertices), np.sort(expected)):
        raise ValueError("As coordenadas ou cores PLY divergem do modelo binário.")
    return max_vector_error(xyz, xyz32)


def spatial_coverage(points, plan, cell_m):
    """Evaluate XY coverage after reconstruction, using 07D contours as context."""
    references = plan.references.merge(
        plan.vertices[["building_id", "vertex_id", "ordem"]], on=["building_id", "vertex_id"], validate="one_to_one",
    ).sort_values(["building_id", "ordem"])
    outlines = {
        key: shapely.make_valid(shapely.Polygon(group[list(XYZ[:2])].to_numpy()))
        for key, group in references.groupby("building_id") if len(group) >= 3
    }
    heights = points.z_m.between(plan.settings.z_min_m, plan.settings.z_max_m)
    masks = [
        (key, shapely.intersects_xy(geom, points.x_m, points.y_m), geom.area)
        for key, geom in (("main", plan.region), ("context", plan.context), *outlines.items())
    ]
    masks.append(("planning_height_range", heights, None))
    coverage = pd.DataFrame([
        dict(region=name, area_m2=area, points=int(mask.sum()), fraction=float(mask.mean()),
             min_z_m=points.loc[mask, "z_m"].min(), max_z_m=points.loc[mask, "z_m"].max())
        for name, mask, area in masks
    ])
    xy = points[["x_m", "y_m"]].to_numpy()
    cells = np.floor(xy / cell_m).astype(np.int64)
    occupied, counts = np.unique(cells, axis=0, return_counts=True)
    xmin, ymin, xmax, ymax = plan.context.bounds
    lo, hi = np.floor(np.array([(xmin, ymin), (xmax, ymax)]) / cell_m).astype(np.int64)
    if (int(hi[0]) - int(lo[0]) + 1) * (int(hi[1]) - int(lo[1]) + 1) > 1_000_000:
        raise ValueError("Aumente a célula da grade. A região de contexto excede 1 milhão de células.")
    x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    keys = np.unique(np.vstack((np.column_stack((x.ravel(), y.ravel())), occupied)), axis=0)
    u, v = keys.T * cell_m
    squares = shapely.box(u, v, u + cell_m, v + cell_m)
    grid = pd.DataFrame(dict(
        i=keys[:, 0], j=keys[:, 1], x_min_m=u, y_min_m=v, cell_m=cell_m,
        in_main=shapely.area(shapely.intersection(plan.region, squares)) > 0,
        in_context=shapely.area(shapely.intersection(plan.context, squares)) > 0,
    ))
    grid["points"] = 0
    grid = grid.set_index(["i", "j"])
    grid.loc[pd.MultiIndex.from_arrays(occupied.T), "points"] = counts
    for name, mask, _ in masks[:2]:
        locations, totals = np.unique(cells[np.asarray(mask)], axis=0, return_counts=True)
        grid[f"{name}_points"] = 0
        grid.loc[pd.MultiIndex.from_arrays(locations.T), f"{name}_points"] = totals
    grid = grid.reset_index()
    return coverage, grid.loc[grid.in_context | grid.points.gt(0)].reset_index(drop=True), outlines, references
