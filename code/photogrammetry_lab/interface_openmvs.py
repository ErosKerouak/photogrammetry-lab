"""Stage 08E: convert the approved sparse model and audit the OpenMVS scene."""

from __future__ import annotations

import os
import re
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import shapely
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .build_variables_tex import build_variables_tex
from .camera_colmap import (
    ColmapPose, KnownImage, PinholeIntrinsics, colmap_to_ideal_pixels, export_known_camera_model,
    in_sensor, project_pinhole, quaternion_xyzw,
)
from .colmap_interchange_probe import COLMAP_FILES, point_record_positions
from .latex_utils import save_variable_as_tex, scientific_tex
from .paths import find_repository_root, module_path
from .reconstrucao_sfm import (
    BINARY_MODEL_FILES, MANIFEST as SPARSE_MANIFEST, PREPARATION_NOTEBOOK, SPARSE, STAGE,
    TOLERANCES, SparsePhoto, SparsePlan, _file_record, _lock, _read_json, _samples, _sha256, _stage_cache,
    _write_json, configuration_inventory, intersection_angles_deg, load_sparse_plan,
    verify_products,
)
from .reconstrucao_telhados import identity
from .revisao_sfm import APPROVED, latest_decision
from .sfm_environment import CondaSettings, audit_openmvs, conda_command, openmvs_reported_version, run_command, run_pycolmap

OPENMVS = STAGE / "openmvs"
MANIFEST = "08e_conversion_manifest.json"
CANDIDATE = "08f_candidate_options.json"
CPP_READER = Path(__file__).with_name("openmvs_scene_reader.cpp")
COLMAP_PROBE = Path(__file__).with_name("colmap_interchange_probe.py")
ROUNDTRIP = Path("validation/colmap_roundtrip")
ARCHIVE = "scene.mvs"
MVS_IMAGES = Path("workspace/images")
MVS_MASKS = Path("workspace/masks")
NEIGHBOR_RADIUS_M = 1.e-3
XYZ = ["x_m", "y_m", "z_m"]
RGB = ["red", "green", "blue"]
K_FIELDS = [f"k{i}{j}" for i in range(3) for j in range(3)]
R_FIELDS = [f"r{i}{j}" for i in range(3) for j in range(3)]
C_FIELDS = ["center_x", "center_y", "center_z"]
STAGES = ("prepare", "convert", "inspect", "roundtrip", "validate")
REQUIRED_FLAGS = (
    "--input-file", "--output-file", "--image-folder", "--working-folder", "--archive-type", "--normalize",
    "--binary", "--common-intrinsics", "--force-points", "--no-points", "--max-threads",
)


@dataclass(frozen=True)
class InterfaceOptions:
    threads: int = 1

    def __post_init__(self):
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("Use um número inteiro positivo de threads para o InterfaceCOLMAP.")

    def arguments(self, direction):
        common = ["--working-folder", ".", "--binary", "1", "--common-intrinsics", "0",
                  "--max-threads", str(self.threads)]
        if direction == "import":
            return [
                "--input-file", "workspace", "--output-file", ARCHIVE, "--image-folder", "images",
                "--archive-type=-1", "--normalize", "0", *common,
            ]
        if direction == "export":
            return [
                "--input-file", ARCHIVE, "--output-file", ROUNDTRIP.as_posix(),
                "--image-folder", MVS_IMAGES.as_posix(), "--force-points", "1", "--no-points", "0", *common,
            ]
        raise ValueError(f"Direção de conversão desconhecida: {direction}")


@dataclass(frozen=True)
class OpenMVSPlan:
    root: Path
    sparse: SparsePlan
    manifest_path: Path
    manifest: dict
    manifest_sha256: str
    candidate: dict
    decision: tuple[Path, dict] | None = None

    @property
    def approved_review_id(self):
        if self.decision is not None:
            return self.manifest["review_id"] if self.decision[1]["status"] in APPROVED else None
        if (
            self.manifest["visual_approval_recorded"] is True
            and self.manifest["inputs_ready_for_08e"] is True
            and self.manifest["approved_review_id"] == self.manifest["review_id"]
            and self.manifest["validation"].get("coverage_reviewed") is True
        ):
            return self.manifest["review_id"]
        return None

    @property
    def ready(self):
        return bool(self.sparse.ready and self.approved_review_id)

    @property
    def model(self):
        return self.manifest_path.parent / "sparse_model"


def locate_sparse_manifest(root, experiment):
    if not re.fullmatch(r"C[0-9]{2}", experiment):
        raise ValueError(f"Identificador de experimento inválido: {experiment}")
    paths = [
        p for p in (root / SPARSE / experiment).glob(f"*/{SPARSE_MANIFEST}")
        if re.fullmatch(r"[a-f0-9]{32}", p.parent.name)
    ]
    if not paths:
        raise FileNotFoundError(f"Publique primeiro a reconstrução 08D de {experiment}.")
    return max(paths, key=lambda p: (p.stat().st_mtime_ns, p.parent.name))


def verify_sparse_manifest(root, path, sparse):
    """Check 08D publication identity, validated products and its exact 08C inputs."""
    manifest = _read_json(path)
    if (
        manifest.get("schema") != 1 or manifest.get("execution_id") != path.parent.name
        or root / SPARSE / sparse.experiment / path.parent.name / SPARSE_MANIFEST != path
        or manifest.get("run_path") != path.parent.relative_to(root).as_posix()
        or not re.fullmatch(r"[a-f0-9]{64}", manifest.get("review_id", ""))
        or not re.fullmatch(r"[a-f0-9]{64}", manifest.get("request_id", ""))
        or manifest.get("world_coordinates") != "cartesian local, metres"
        or identity(manifest["configuration"]) != identity(sparse.configuration)
    ):
        raise ValueError(f"Identidade ou configuração incompatível no manifesto 08D: {path}.")
    validation = manifest["validation"]
    if any(validation.get(key) != "passed" for key in ("numerical", "synthetic", "binary_roundtrip", "products")):
        raise ValueError("A publicação 08D precisa cumprir as validações técnicas obrigatórias.")
    upstream = manifest["upstream"]
    if (
        upstream.get("plan_07c") != sparse.preparation.upstream["plan_07c"]
        or upstream.get("preparation_08c") != sparse.manifest["run_id"]
        or upstream.get("preparation_manifest") != (sparse.publication / "08c_preparation_manifest.json").relative_to(root).as_posix()
        or upstream.get("preparation_manifest_sha256") != sparse.manifest_sha256
        or upstream.get("preparation_approved") is not True
    ):
        raise ValueError("A publicação 08D diverge da publicação 08C ou da seleção 07C atual.")
    required = {f"sparse_model/{name}" for name in BINARY_MODEL_FILES}
    if not required <= manifest["products"].keys():
        raise ValueError("Modelo COLMAP binário incompleto no manifesto 08D.")
    verify_products(path.parent, manifest["products"])

    records = {row["name"]: row for row in manifest["photos"]}
    expected = configuration_inventory(sparse).to_dict(orient="records")
    if len(records) != len(manifest["photos"]) or set(records) != {p.known.name for p in sparse.photos}:
        raise ValueError("A seleção de imagens da publicação 08D diverge da 07C/08C.")
    for photo, row in zip(sparse.photos, expected, strict=True):
        paths = dict(image_path=photo.pixels.relative_to(root).as_posix(), mask_path=photo.mask.relative_to(root).as_posix())
        if any(records[photo.known.name].get(key) != value for key, value in (row | paths).items()):
            raise ValueError(f"Imagem, máscara ou câmera {photo.label} divergente da 08C.")
    return manifest


def candidate_options(root, photos):
    """Reuse the hashed 08A help and candidate settings, with the 08C mask policy."""
    base = STAGE / "environment"
    source = root / base / "08a_environment_manifest.json"
    upstream = _read_json(source)
    paths = [base / name for name in ("08a_openmvs_candidate_options.json", "08a_densifypointcloud_help.txt")]
    for path in paths:
        if _sha256(root / path) != upstream["products"].get(path.as_posix()):
            raise ValueError(f"Diagnóstico de ambiente 08A divergente: {path}.")
    candidate = _read_json(root / paths[0])
    help_text = (root / paths[1]).read_text(encoding="utf-8")
    flags = set(re.findall(r"--[a-z][a-z-]*", help_text))
    required = dict(zip(
        ("--max-threads", "--resolution-level", "--max-resolution", "--number-views", "--number-views-fuse",
         "--normalize-coordinates", "--tower-mode", "--estimate-roi", "--crop-to-roi", "--up-axis", "--remove-dmaps"),
        (8, 0, 2000, 0, 2, 0, 0, 0, 0, 2, 0), strict=True,
    ))
    if (
        {row["option"]: row["value"] for row in candidate["options"]} != required
        or not (required.keys() | {"--mask-path", "--ignore-mask-label"}) <= flags
        or openmvs_reported_version(help_text) != "2.4.0"
    ):
        raise ValueError("As opções candidatas do piloto 08F divergem da auditoria OpenMVS 2.4.0 da 08A.")
    use_masks = any(photo.valid_fraction < 1 for photo in photos)
    return dict(
        **candidate, executable="DensifyPointCloud", scene_file=ARCHIVE, working_folder=".",
        cpu_only=True, dense_reconstruction_executed=False, neighbor_selection="pending_08f",
        mask_options={"--mask-path": MVS_MASKS.as_posix(), "--ignore-mask-label": 0} if use_masks else {},
        mask_policy="08C binary masks, 0 ignored" if use_masks else "all masks verified 100% valid",
        source_manifest=source.relative_to(root).as_posix(), source_manifest_sha256=_sha256(source),
    )


def load_openmvs_plan(root=None, experiment="C01", *, sparse=None, manifest_path=None):
    root = find_repository_root(root)
    path = Path(manifest_path) if manifest_path is not None else locate_sparse_manifest(root, experiment)
    digest = _sha256(path)
    sparse = sparse or load_sparse_plan(root, experiment)
    if sparse.experiment != experiment:
        raise ValueError("Experimento esparso incompatível com a conversão solicitada.")
    manifest = verify_sparse_manifest(root, path, sparse)
    decision_path, decision = latest_decision(path, manifest, "sparse")
    if _sha256(path) != digest:
        raise ValueError("Manifesto 08D alterado durante a inspeção.")
    return OpenMVSPlan(root, sparse, path, manifest, digest, candidate_options(root, sparse.photos),
                       (decision_path, decision) if decision else None)


def _link_targets(model, photos):
    targets = {Path("workspace/sparse") / name: model / name for name in COLMAP_FILES}
    for photo in photos:
        targets[MVS_IMAGES / photo.known.name] = photo.pixels
        targets[MVS_MASKS / f"{Path(photo.known.name).stem}.mask.png"] = photo.mask
    return targets


def verify_workspace(work, model, photos, root):
    """Check file identities, content and image contracts after any relocation."""
    targets = _link_targets(model, photos)
    expected_rasters = {
        source: digest for photo in photos
        for source, digest in ((photo.pixels, photo.pixels_sha256), (photo.mask, photo.mask_sha256))
    }
    actual = {p.relative_to(work) for p in (work / "workspace").rglob("*") if p.is_symlink() or p.is_file()}
    if actual != set(targets):
        raise ValueError("A área de intercâmbio deve conter apenas o modelo, imagens e máscaras da configuração.")
    records = {}
    for name, source in sorted(targets.items()):
        link = work / name
        if (not link.is_symlink() or link.readlink().is_absolute() or link.resolve(strict=True) != source.resolve(strict=True)):
            raise ValueError(f"Referência de intercâmbio inválida: {link}")
        record = _file_record(link)
        if source in expected_rasters and record["sha256"] != expected_rasters[source]:
            raise ValueError(f"Hash 08C divergente para {name}.")
        records[name.as_posix()] = dict(source=source.relative_to(root).as_posix(), **record)
    return records


def prepare_workspace(work, model, photos, root):
    for name, source in _link_targets(model, photos).items():
        link = work / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(source, link.parent))
    return verify_workspace(work, model, photos, root)


def image_inventory(photos):
    rows = []
    for photo in photos:
        with Image.open(photo.pixels) as raster:
            rows.append(dict(
                image=photo.label, image_id=photo.known.image_id, camera_id=photo.known.camera_id,
                name=photo.known.name, width=raster.width, height=raster.height, channels=len(raster.getbands()),
                mode=raster.mode, **dict(zip(("fx", "fy", "cx_colmap", "cy_colmap"), photo.intrinsics.parameters)),
                valid_fraction=photo.valid_fraction, sha256=photo.pixels_sha256, mask_sha256=photo.mask_sha256,
                workspace_image=(MVS_IMAGES / photo.known.name).as_posix(),
                workspace_mask=(MVS_MASKS / f"{photo.pixels.stem}.mask.png").as_posix(),
            ))
    return pd.DataFrame(rows)


def inspect_openmvs(conda=None):
    """Check the installed CPU build, command options and optional read-only SDK."""
    conda = conda or CondaSettings()
    raw, help_texts = audit_openmvs(conda, [])
    exe = raw["executables"]["InterfaceCOLMAP"]
    path = exe["resolved_path"]
    flags = set(re.findall(r"--[a-z][a-z-]*", help_texts["InterfaceCOLMAP"]))
    if not path or not raw["package"]:
        return dict(status="not_run", reason="OpenMVS indisponível no ambiente Conda solicitado.", audit=raw)
    if not exe["help_available"] or exe["version_reported"] != "2.4.0" or not raw["cpu_build"] or not set(REQUIRED_FLAGS) <= flags:
        raise RuntimeError("A auditoria requer InterfaceCOLMAP 2.4.0 CPU com as opções de intercâmbio binário.")
    include = Path(path).parent.parent / "include"
    header = include / "OpenMVS/MVS/Interface.h"
    opencv = next(iter(sorted(include.glob("opencv*/opencv2/core/types.hpp"), reverse=True)), None)
    cxx = shutil.which("c++")
    reader = None
    if cxx and header.is_file() and opencv is not None:
        reader = dict(compiler=cxx, include=str(include), opencv_include=str(opencv.parents[2]),
                      interface_header_sha256=_sha256(header))
    return dict(
        status="passed", version=exe["version_reported"], package=raw["package"],
        executable_sha256=_sha256(Path(path)), help=help_texts["InterfaceCOLMAP"], audit=raw, reader=reader,
    )


def _save_command(work, name, result, elapsed):
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    (logs / f"{name}.stdout.log").write_text(result.stdout, encoding="utf-8")
    (logs / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
    info = dict(**result.diagnostic(), cwd=str(work), wall_seconds=elapsed)
    _write_json(logs / f"{name}.command.json", info)
    return info


def _interface(work, direction, conda, options, timeout):
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    log_name = f"interface_{direction}"
    args = ["InterfaceCOLMAP", *options.arguments(direction)]
    time_program = shutil.which("time")
    # GNU time reports peak resident memory of the converter, excluding Conda.
    memory_path = logs / f"{log_name}.rss_kib"
    if time_program and sys.platform.startswith("linux"):
        args = [time_program, "-f", "%M", "-o", memory_path.relative_to(work).as_posix(), *args]
    before = set(work.glob("InterfaceCOLMAP-*.log"))
    start = perf_counter()
    result = conda_command(conda, args, cwd=work, environment=conda.openmvs, timeout=timeout)
    elapsed = perf_counter() - start
    info = _save_command(work, log_name, result, elapsed)
    for path in set(work.glob("InterfaceCOLMAP-*.log")) - before:
        path.rename(logs / path.name)
    if not result.ok:
        detail = result.error or result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"InterfaceCOLMAP {direction} falhou (código {result.returncode}). {detail[-1800:]}")
    output = work / ARCHIVE if direction == "import" else work / ROUNDTRIP / "sparse"
    files = (output,) if direction == "import" else tuple(output / name for name in COLMAP_FILES)
    if not all(path.is_file() and path.stat().st_size > 0 for path in files):
        raise ValueError(f"InterfaceCOLMAP retornou sem os produtos completos: {output}.")
    rss_kib = memory_path.read_text(encoding="utf-8").strip() if memory_path.is_file() else ""
    return dict(
        **info, version=openmvs_reported_version(result.stdout),
        output_bytes=sum(path.stat().st_size for path in files),
        peak_rss_bytes=int(rss_kib) * 1024 if rss_kib.isdecimal() else None,
    )


def _inspect_colmap(work, folder, label, conda, timeout):
    output = work / "validation" / label
    start = perf_counter()
    command = ["python", str(COLMAP_PROBE), os.path.relpath(folder, work), output.relative_to(work).as_posix()]
    result = conda_command(conda, command, cwd=work, environment=conda.colmap, timeout=timeout)
    _save_command(work, f"colmap_{label}", result, perf_counter() - start)
    if not result.ok:
        raise RuntimeError(f"PyCOLMAP falhou ao reler {label}: {result.error or result.stderr.strip()}")
    return _read_json(output / "model.json"), output


def _inspect_scene(work, backend, timeout):
    settings = backend["reader"]
    if settings is None:
        return dict(method="binary_roundtrip", direct_status="not_run",
                    reason="Cabeçalhos OpenMVS/OpenCV ou compilador C++ indisponíveis.")
    tables = work / "validation/scene"
    tables.mkdir(parents=True)
    with TemporaryDirectory(prefix="08e-reader-") as tmp:
        binary = Path(tmp) / "openmvs_scene_reader"
        command = [
            settings["compiler"], "-std=c++17", "-O2", "-I", settings["include"], "-I",
            settings["opencv_include"], str(CPP_READER), "-o", str(binary),
        ]
        start = perf_counter()
        compiler = run_command(command, cwd=work, timeout=timeout)
        _save_command(work, "scene_reader_build", compiler, perf_counter() - start)
        if not compiler.ok:
            return dict(method="binary_roundtrip", direct_status="not_run",
                        reason="Falha ao compilar o leitor com o SDK instalado. Consulte scene_reader_build.stderr.log.")
        start = perf_counter()
        result = run_command([str(binary), ARCHIVE, tables.relative_to(work).as_posix()], cwd=work, timeout=timeout)
        _save_command(work, "scene_reader", result, perf_counter() - start)
        if not result.ok:
            raise RuntimeError(f"Leitura direta do arquivo OpenMVS reprovada: {result.error or result.stderr.strip()}")
    metadata = pd.read_csv(tables / "scene_metadata.csv").iloc[0].to_dict()
    return dict(method="direct_and_binary_roundtrip", direct_status="passed", metadata=metadata)


@dataclass(frozen=True)
class ModelImage:
    image_id: int
    camera_key: tuple[int, ...]
    pose: ColmapPose
    intrinsics: PinholeIntrinsics
    quaternion: np.ndarray


def _colmap_images(model):
    cameras = {row["camera_id"]: row for row in model["cameras"]}
    images = {}
    for row in model["images"]:
        camera = cameras[row["camera_id"]]
        name = row["name"]
        if camera["model"] != "PINHOLE" or name in images or Path(name).name != name:
            raise ValueError(f"Imagem COLMAP inválida para o intercâmbio: {name}.")
        intrinsics = PinholeIntrinsics(camera["width"], camera["height"], *camera["params"])
        images[name] = ModelImage(
            row["image_id"], (row["camera_id"],), ColmapPose(row["rotation"], row["translation"]),
            intrinsics, np.asarray(row["quaternion_xyzw"]),
        )
    if len({im.image_id for im in images.values()}) != len(images) or set(cameras) != {x.camera_key[0] for x in images.values()}:
        raise ValueError("IDs repetidos ou câmeras sem imagem no modelo COLMAP.")
    return images


def mvs_pose(rotation, center):
    rotation = np.asarray(rotation, dtype=float)
    return ColmapPose(rotation, -rotation @ np.asarray(center, dtype=float))


def mvs_intrinsics_in_colmap(matrix, width, height):
    """Express OpenMVS pixel intrinsics in the COLMAP corner-origin convention."""
    k = np.asarray(matrix, dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or np.max(np.abs(k - np.array([
        [k[0, 0], 0., k[0, 2]], [0., k[1, 1], k[1, 2]], [0., 0., 1.],
    ]))) > TOLERANCES["intrinsics_px"]:
        raise ValueError("Matriz PINHOLE inválida no OpenMVS.")
    return PinholeIntrinsics(width, height, k[0, 0], k[1, 1], k[0, 2] + .5, k[1, 2] + .5)


def verify_scene_paths(work, rows, photos):
    expected = {(MVS_IMAGES / photo.known.name).as_posix(): photo for photo in photos}
    if len(rows) != len(expected) or set(rows.path) != set(expected):
        raise ValueError("Caminhos armazenados no OpenMVS divergentes dos caminhos relativos esperados.")
    for row in rows.itertuples():
        archive_path = work / row.path
        photo = expected[row.path]
        if (
            archive_path.resolve(strict=True) != photo.pixels.resolve(strict=True)
            or _sha256(archive_path) != photo.pixels_sha256 or row.mask_path
        ):
            raise ValueError(f"Imagem ou máscara da cena inacessível ou incompatível: {row.path}.")


def _scene_images(work, photos, inspection):
    fields = [*K_FIELDS, *R_FIELDS, *C_FIELDS]
    rows = pd.read_csv(work / "validation/scene/scene_images.csv", keep_default_na=False,
                       converters={name: float for name in fields})
    verify_scene_paths(work, rows, photos)
    meta = inspection["metadata"]
    if (
        meta["camera_scalar_bytes"] != 8 or meta["coordinate_bytes"] != 4
        or meta["transform_max_abs_from_identity"] != 0 or meta["poses"] != len(rows)
        or set(rows.mvs_index) != set(range(len(rows))) or rows.mvs_image_id.duplicated().any()
        or len(rows[["mvs_platform_id", "mvs_camera_id"]].drop_duplicates()) != meta["cameras"]
        or rows.mvs_platform_id.nunique() != meta["platforms"] or not rows.model.eq("PINHOLE").all()
    ):
        raise ValueError("Estrutura, tipos numéricos ou transformação de mundo da cena OpenMVS inválidos.")
    records = {}
    for row in rows.to_dict(orient="records"):
        r = np.array([row[key] for key in R_FIELDS]).reshape(3, 3)
        c = np.array([row[key] for key in C_FIELDS])
        k = np.array([row[key] for key in K_FIELDS]).reshape(3, 3)
        pose = mvs_pose(r, c)
        name = PurePosixPath(row["path"]).name
        records[name] = ModelImage(
            row["mvs_image_id"], (row["mvs_platform_id"], row["mvs_camera_id"]),
            pose, mvs_intrinsics_in_colmap(k, row["width"], row["height"]), quaternion_xyzw(r),
        )
    return rows, records


def compare_cameras(original, converted, samples, representation):
    if set(converted) != set(original):
        raise ValueError(f"Conjunto de imagens diferente no modelo {representation}.")
    pairs = {(before.camera_key, converted[name].camera_key) for name, before in original.items()}
    if len({a for a, _ in pairs}) != len(pairs) or len({b for _, b in pairs}) != len(pairs):
        raise ValueError(f"Compartilhamento de câmeras alterado no modelo {representation}.")
    diagnostics = []
    for name, a in original.items():
        b = converted[name]
        r1, r2 = a.pose.rotation, b.pose.rotation
        pa = project_pinhole(a.pose.world_to_camera(samples[name]), a.intrinsics)
        pb = project_pinhole(b.pose.world_to_camera(samples[name]), b.intrinsics)
        errors = dict(
            rotation=float(np.abs(r2 - r1).max()),
            orthogonality=float(np.abs(r2 @ r2.T - np.eye(3)).max()),
            determinant_error=float(abs(np.linalg.det(r2) - 1.)),
            optical_axis=float(np.linalg.norm(r2[2] - r1[2])),
            quaternion=float(min(np.linalg.norm(a.quaternion - b.quaternion), np.linalg.norm(a.quaternion + b.quaternion))),
            center_m=float(np.linalg.norm(b.pose.center - a.pose.center)),
            translation_m=float(np.linalg.norm(b.pose.translation - a.pose.translation)),
            intrinsics_px=float(np.abs(np.array(b.intrinsics.parameters) - a.intrinsics.parameters).max()),
            projection_px=float(np.linalg.norm(pb - pa, axis=1).max()),
        )
        limits = TOLERANCES | dict(orthogonality=1e-12, determinant_error=1e-12, optical_axis=1e-12)
        dimensions_match = (a.intrinsics.width, a.intrinsics.height) == (b.intrinsics.width, b.intrinsics.height)
        diagnostics.append(dict(representation=representation, image=name, dimensions_match=dimensions_match, **errors,
                                passed=dimensions_match and all(np.isfinite(v) and v <= limits[k] for k, v in errors.items())))
    return pd.DataFrame(diagnostics)


def _point_table(path):
    frame = pd.read_csv(path, dtype={"point_id": "uint64"}, converters={axis: float for axis in XYZ})
    if frame.point_id.duplicated().any() or frame.empty or not np.isfinite(frame[XYZ]).all().all():
        raise ValueError(f"IDs duplicados, ausência de pontos ou XYZ não finitos em {path}.")
    return frame


def _colmap_cloud(tables, images):
    points = _point_table(tables / "points.csv")
    observations = pd.read_csv(tables / "observations.csv", dtype={"point_id": "uint64"},
                               converters={"u_px": float, "v_px": float})
    observations["image"] = observations.image_id.map({rec.image_id: name for name, rec in images.items()})
    if observations.image.isna().any() or observations.duplicated(["point_id", "image"]).any():
        raise ValueError("Associações COLMAP duplicadas ou inválidas.")
    visibility = observations.groupby("point_id").image.agg(lambda names: tuple(sorted(names)))
    points["views"] = points.point_id.map(visibility)
    if points.views.isna().any() or not points.views.map(len).ge(2).all() or len(visibility) != len(points):
        raise ValueError("A visibilidade COLMAP deve identificar pelo menos duas vistas por ponto.")
    return points, observations


def _scene_cloud(work, images, metadata):
    points = _point_table(work / "validation/scene/scene_points.csv")
    names = dict(zip(images.mvs_index, images.path.map(lambda path: PurePosixPath(path).name), strict=True))
    points["views"] = points.views.map(lambda indices: tuple(sorted(names[int(i)] for i in str(indices).split())))
    if (
        len(points) != metadata["points"] or set(points.point_id) != set(range(len(points)))
        or not points.views.map(lambda views: len(views) == len(set(views)) >= 2).all()
        or metadata["colors"] != len(points)
    ):
        raise ValueError("Identidade, cores ou vistas incoerentes na nuvem do arquivo OpenMVS.")
    return points


def associate_points(source, destination, *, stored_order=False):
    """Match individual points by XYZ and visibility, verifying provenance for ties."""
    origin = source[XYZ].to_numpy()
    target = destination[XYZ].to_numpy()
    predicted = origin.astype(np.float32).astype(float)
    candidate_indices = cKDTree(target).query_ball_point(origin, r=NEIGHBOR_RADIUS_M)
    original_views, target_views = source.views.tolist(), destination.views.tolist()
    original_rgb, target_rgb = source[RGB].to_numpy(), destination[RGB].to_numpy()
    provenance = None
    if stored_order and len(source) == len(destination):
        # This 2.4.0 importer appends the vertices in COLMAP binary record order.
        # The reverse exporter writes vertex indices as COLMAP point IDs.
        lookup = {int(point): position for position, point in enumerate(destination.point_id)}
        indices = np.array([lookup.get(int(position), -1) for position in source.binary_position])
        if (
            (indices >= 0).all() and len(set(indices)) == len(indices)
            and np.array_equal(predicted, target[indices])
            and np.array_equal(original_rgb, target_rgb[indices])
            and all(a == target_views[b] for a, b in zip(original_views, indices, strict=True))
        ):
            provenance = indices

    pairs, methods = [], []
    for i, nearby in enumerate(candidate_indices):
        same_xyz = [j for j in nearby if np.array_equal(predicted[i], target[j])]
        choices = same_xyz or nearby
        if len(choices) > 1:
            same_views = [j for j in choices if original_views[i] == target_views[j]]
            choices = same_views or choices
        if len(choices) > 1:
            same_color = [j for j in choices if np.array_equal(original_rgb[i], target_rgb[j])]
            choices = same_color or choices
        if len(choices) == 1:
            pairs.append(choices[0])
            methods.append("spatial")
        elif len(choices) > 1 and provenance is not None and provenance[i] in choices:
            pairs.append(provenance[i])
            methods.append("verified_binary_order")
        else:
            pairs.append(None)
            methods.append("ambiguous" if choices else "unmatched")
    counts = Counter(j for j in pairs if j is not None)
    for i, key in enumerate(pairs):
        if key is not None and counts[key] > 1:
            pairs[i] = None
            methods[i] = "collision"
    table = pd.DataFrame(dict(
        original_point_id=source.point_id.to_numpy(),
        original_binary_position=source.binary_position.to_numpy(),
        converted_point_id=pd.array([int(destination.point_id.iloc[j]) if j is not None else None for j in pairs], dtype="UInt64"),
        method=methods, candidates_within_1mm=[len(row) for row in candidate_indices],
        original_xyz_repeated=source.duplicated(XYZ, keep=False).to_numpy(),
    ))
    summary = dict(
        source_count=len(source), converted_count=len(destination), matched=int(table.converted_point_id.notna().sum()),
        missing_source=int(table.converted_point_id.isna().sum()),
        unmatched_converted=len(destination) - int(table.converted_point_id.notna().sum()),
        ambiguous=methods.count("ambiguous"), collisions=methods.count("collision"),
        matched_by_binary_position=methods.count("verified_binary_order"),
        original_xyz_repetitions=int(source.duplicated(XYZ).sum()), converted_xyz_repetitions=int(destination.duplicated(XYZ).sum()),
        exact_binary_order_verified=provenance is not None,
    )
    return table, summary


def _discrepancies(source, destination, mapping):
    matched = mapping.dropna(subset=["converted_point_id"])
    original = source.set_index("point_id").loc[matched.original_point_id]
    converted = destination.set_index("point_id").loc[matched.converted_point_id]
    xyz, other = original[XYZ].to_numpy(), converted[XYZ].to_numpy()
    quantized = xyz.astype(np.float32)
    half_ulp = np.abs(np.spacing(quantized).astype(float)) / 2.
    delta = other - xyz
    norm = np.linalg.norm(delta, axis=1)
    predicted = np.linalg.norm(quantized.astype(float) - xyz, axis=1)
    views_match = [a == b for a, b in zip(original.views, converted.views, strict=True)]
    colors_match = np.equal(original[RGB].to_numpy(), converted[RGB].to_numpy()).all(axis=1)
    rows = matched.reset_index(drop=True).assign(
        x_m=xyz[:, 0], y_m=xyz[:, 1], z_m=xyz[:, 2], delta_x_m=delta[:, 0], delta_y_m=delta[:, 1],
        delta_z_m=delta[:, 2], distance_m=norm, expected_rounding_m=predicted,
        rounding_bound_m=np.linalg.norm(half_ulp, axis=1),
        exact_float32_rounding=np.equal(other, quantized.astype(float)).all(axis=1),
        within_half_ulp=np.less_equal(np.abs(delta), half_ulp).all(axis=1),
        views_match=views_match, colors_match=colors_match,
        original_views=[" ".join(views) for views in original.views], converted_views=[" ".join(views) for views in converted.views],
    )
    if not len(rows):
        return rows, dict(passed=False)
    summary = dict(
        rmse_m=float(np.sqrt(np.mean(norm**2))), max_m=float(norm.max()), median_m=float(np.median(norm)),
        p95_m=float(np.quantile(norm, .95)), p99_m=float(np.quantile(norm, .99)),
        average_delta_m=delta.mean(axis=0).tolist(), rmse_xyz_m=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
        maximum_theoretical_bound_m=float(rows.rounding_bound_m.max()), max_expected_rounding_m=float(predicted.max()),
        original_centroid_m=xyz.mean(axis=0).tolist(), converted_centroid_m=other.mean(axis=0).tolist(),
        original_extent_m=np.ptp(xyz, axis=0).tolist(), converted_extent_m=np.ptp(other, axis=0).tolist(),
        original_z_quantiles_m=np.quantile(xyz[:, 2], [0., .5, 1.]).tolist(),
        converted_z_quantiles_m=np.quantile(other[:, 2], [0., .5, 1.]).tolist(),
        associations_preserved=sum(len(views) for views, good in zip(original.views, views_match, strict=True) if good),
        points_with_preserved_views=int(rows.views_match.sum()), colors_preserved=int(colors_match.sum()),
        passed=bool(rows.exact_float32_rounding.all() and rows.within_half_ulp.all()
                    and norm.max() < NEIGHBOR_RADIUS_M and rows.views_match.all() and colors_match.all()),
    )
    return rows, summary


def _validate_source(geometry, photos, work, statistics=None):
    actual = _colmap_images(geometry)
    expected = {
        p.known.name: ModelImage(p.known.image_id, (p.known.camera_id,), p.known.pose, p.intrinsics,
                                 quaternion_xyzw(p.known.pose.rotation)) for p in photos
    }
    check = compare_cameras(expected, actual, _samples(photos), "08c_vs_08d")
    check.to_csv(work / "diagnostics/08e_input_camera_preservation.csv", index=False)
    if not check.passed.all() or any(
        (actual[name].image_id, actual[name].camera_key) != (image.image_id, image.camera_key)
        for name, image in expected.items()
    ):
        raise ValueError("O modelo binário de entrada diverge dos POIs, POEs ou IDs aprovados.")
    if geometry["num_points3D"] < 1 or geometry["num_observations"] < 2:
        raise ValueError("A entrada precisa de uma reconstrução esparsa com visibilidade multivista.")
    if statistics is not None and (
        geometry["num_points3D"] != statistics["points"]
        or geometry["num_observations"] != statistics["observations"]
        or geometry["num_reg_images"] != statistics["images"]
    ):
        raise ValueError("Contagens da releitura binária divergentes do manifesto 08D.")
    return actual


def _audit_reprojections(observations, original, points, mapping, cameras):
    reference = mapping[["original_point_id", "converted_point_id"]]
    remapped = observations.rename(columns={"point_id": "converted_point_id"}).merge(
        reference, on="converted_point_id", validate="many_to_one",
    )
    rows = remapped.merge(
        original[["point_id", "image", "u_px", "v_px", "point2d_idx"]],
        left_on=["original_point_id", "image"], right_on=["point_id", "image"],
        suffixes=("_regenerated", "_original"), validate="one_to_one",
    ).drop(columns="point_id")
    if len(rows) != len(original) or len(rows) != len(observations):
        raise ValueError("A reexportação alterou as associações das observações.")
    rows = rows.merge(points[["point_id", *XYZ]].rename(columns={"point_id": "converted_point_id"}),
                      on="converted_point_id", validate="many_to_one")
    for name, photo in cameras.items():
        mask = rows.image.eq(name)
        group = rows.loc[mask]
        uv = project_pinhole(photo.pose.world_to_camera(group[XYZ].to_numpy()), photo.intrinsics)
        actual = group[["u_px_regenerated", "v_px_regenerated"]].to_numpy()
        measured = group[["u_px_original", "v_px_original"]].to_numpy()
        # InterfaceCOLMAP projects into Vector2f before adding the half pixel
        # to the same float buffer. It then writes those values as doubles.
        native32 = colmap_to_ideal_pixels(uv).astype(np.float32)
        written32 = native32 + np.float32(.5)
        rounding = (np.abs(np.spacing(native32).astype(float)) + np.abs(np.spacing(written32).astype(float))) / 2
        rows.loc[mask, "regenerated_vs_projection_px"] = np.linalg.norm(actual - uv, axis=1)
        rows.loc[mask, "regenerated_rounding_bound_px"] = np.linalg.norm(rounding, axis=1)
        rows.loc[mask, "regenerated_vs_float32_prediction_px"] = np.linalg.norm(actual - written32, axis=1)
        rows.loc[mask, "regenerated_within_rounding"] = (
            (np.abs(actual - uv) <= rounding + TOLERANCES["projection_px"]).all(axis=1)
            & np.equal(actual, actual.astype(np.float32)).all(axis=1)
        )
        rows.loc[mask, "regenerated_vs_original_px"] = np.linalg.norm(actual - measured, axis=1)
    return rows


def _quantiles(values, prefix):
    numbers = np.asarray(values, dtype=float)
    keys = ("min", "p05", "median", "p95", "max")
    q = np.quantile(numbers, (0., .05, .5, .95, 1.)).tolist() if len(numbers) else [None] * len(keys)
    return {f"{prefix}_{key}": value for key, value in zip(keys, q, strict=True)}


def view_geometry(points, cameras, labels, scene_images=None):
    xy = points[XYZ].to_numpy()
    depths, pairs = [], []
    front = np.ones(len(points), dtype=bool)
    neighbors = Counter()
    # Construct the visibility matrix once from explicit per-point view sets.
    seen = {name: np.array([name in views for views in points.views]) for name in cameras}
    for name, cam in cameras.items():
        depth = cam.pose.world_to_camera(xy)[:, 2]
        front &= depth > 0
        chosen = depth[seen[name]]
        record = dict(image=labels[name], name=name, observations=len(chosen), positive_depth=int((chosen > 0).sum()),
                      **_quantiles(chosen, "depth_m"))
        if scene_images is not None:
            record["serialized_neighbors"] = int(scene_images.loc[scene_images.path.eq(
                (MVS_IMAGES / name).as_posix()), "serialized_neighbors"].iloc[0])
        depths.append(record)
    for first, second in combinations(cameras, 2):
        a, b = cameras[first], cameras[second]
        shared = seen[first] & seen[second]
        angles = intersection_angles_deg(xy[shared], a.pose.center, b.pose.center)
        axis1, axis2 = a.pose.rotation[2], b.pose.rotation[2]
        axis_angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(axis1, axis2)), np.dot(axis1, axis2)))
        pairs.append(dict(
            image1=labels[first], image2=labels[second], shared_points=int(shared.sum()),
            baseline_m=float(np.linalg.norm(a.pose.center - b.pose.center)), optical_axis_angle_deg=float(axis_angle),
            **_quantiles(angles, "intersection_angle_deg"),
        ))
        for name in (first, second):
            neighbors[name] += int(shared.any())
    for record in depths:
        record["available_other_images"] = len(cameras) - 1
        record["images_with_shared_points"] = neighbors[record["name"]]
    return pd.DataFrame(depths), pd.DataFrame(pairs), float(front.mean())


def validate_conversion(work, source, exported, inspection, photos, *, stored_order, regions=None):
    """Validate the source, native scene (when available) and binary audit export."""
    original_info, original_path = source
    exported_info, exported_path = exported
    original, roundtrip = _colmap_images(original_info), _colmap_images(exported_info)
    diagnostics = work / "diagnostics"
    samples = _samples(photos)
    camera_checks = [compare_cameras(original, roundtrip, samples, "binary_roundtrip")]
    source_points, source_obs = _colmap_cloud(original_path, original)
    export_points, export_obs = _colmap_cloud(exported_path, roundtrip)
    scenes = {"binary_roundtrip": export_points}
    scene_images = None
    native_cameras = roundtrip
    shifts = {}
    if inspection["direct_status"] == "passed":
        scene_images, native_cameras = _scene_images(work, photos, inspection)
        camera_checks.append(compare_cameras(original, native_cameras, samples, "direct_openmvs"))
        scenes["direct_openmvs"] = _scene_cloud(work, scene_images, inspection["metadata"])
        shifts = {
            PurePosixPath(row.path).name: (
                original[PurePosixPath(row.path).name].intrinsics.cx - row.k02,
                original[PurePosixPath(row.path).name].intrinsics.cy - row.k12,
            ) for row in scene_images.itertuples()
        }
        if inspection["metadata"]["images"] != len(original):
            raise ValueError("A quantidade de imagens armazenadas na cena diverge da entrada.")
    cameras = pd.concat(camera_checks, ignore_index=True)
    cameras.to_csv(diagnostics / "08e_camera_preservation.csv", index=False)

    ids = []
    for photo in photos:
        name = photo.known.name
        row = dict(image=photo.label, name=name, colmap_image_id=original[name].image_id,
                   colmap_camera_id=original[name].camera_key[0], reexported_image_id=roundtrip[name].image_id,
                   reexported_camera_id=roundtrip[name].camera_key[0])
        if scene_images is not None:
            entry = scene_images.loc[scene_images.path.eq((MVS_IMAGES / name).as_posix())].iloc[0]
            row.update({field: int(entry[field]) for field in (
                "mvs_index", "mvs_image_id", "mvs_platform_id", "mvs_camera_id", "mvs_pose_id",
            )})
            row.update(colmap_minus_mvs_cx_px=shifts[name][0], colmap_minus_mvs_cy_px=shifts[name][1])
        ids.append(row)
    pd.DataFrame(ids).to_csv(diagnostics / "08e_image_identity_mapping.csv", index=False)
    if not cameras.passed.all():
        raise ValueError("Câmeras divergentes após conversão. Consulte 08e_camera_preservation.csv.")

    mappings, all_deltas, statistics = {}, [], {}
    for representation, target in scenes.items():
        mapping, counts = associate_points(source_points, target, stored_order=stored_order)
        deltas, errors = _discrepancies(source_points, target, mapping)
        mappings[representation] = mapping
        all_deltas.append(deltas.assign(representation=representation))
        statistics[representation] = counts | errors
    pd.concat(all_deltas, ignore_index=True).to_csv(diagnostics / "08e_point_discrepancies.csv", index=False)
    mappings_output = mappings["binary_roundtrip"].rename(columns={
        "converted_point_id": "reexported_point_id", "method": "roundtrip_identity_method",
    })
    if "direct_openmvs" in mappings:
        native_mapping = mappings["direct_openmvs"][["original_point_id", "converted_point_id", "method"]].rename(columns={
            "converted_point_id": "mvs_vertex_index", "method": "mvs_identity_method",
        })
        mappings_output = mappings_output.merge(native_mapping, on="original_point_id", validate="one_to_one")
    mappings_output.to_csv(diagnostics / "08e_point_identity_mapping.csv", index=False)
    pd.json_normalize([dict(representation=name, **value) for name, value in statistics.items()], sep="_").to_csv(
        diagnostics / "08e_point_discrepancy_summary.csv", index=False,
    )
    if any(
        not vals["passed"] or vals["missing_source"] or vals["unmatched_converted"] for vals in statistics.values()
    ):
        raise ValueError("Correspondência biunívoca, XYZ, cores ou visibilidade reprovados. Consulte as tabelas de pontos.")

    if "direct_openmvs" in mappings:
        point_ids_match = mappings_output.mvs_vertex_index.eq(mappings_output.reexported_point_id).all()
        if not point_ids_match:
            raise ValueError("A reexportação não preservou o vínculo confirmado com os índices da cena.")
    reprojections = _audit_reprojections(export_obs, source_obs, export_points, mappings["binary_roundtrip"], roundtrip)
    reprojections.to_csv(diagnostics / "08e_projection_diagnostics.csv", index=False)
    projection_error = float(reprojections.regenerated_vs_projection_px.max())
    if (
        not np.isfinite(reprojections.regenerated_vs_projection_px).all()
        or not reprojections.regenerated_within_rounding.all() or not export_points.error_px.eq(0.).all()
    ):
        raise ValueError("Coordenadas 2D reexportadas incompatíveis com as reprojeções do modelo.")
    vertices = scenes.get("direct_openmvs", export_points)
    depths, pairs, positive = view_geometry(vertices, native_cameras, {p.known.name: p.label for p in photos}, scene_images)
    depths.to_csv(diagnostics / "08e_depth_diagnostics.csv", index=False)
    pairs.to_csv(diagnostics / "08e_view_pair_diagnostics.csv", index=False)
    if not (
        depths.observations.eq(depths.positive_depth).all() and depths.images_with_shared_points.gt(0).all()
    ):
        raise ValueError("Existem observações sem profundidade positiva ou imagens sem suporte de outra vista.")
    spatial = {} if regions is None else {
        name: int(shapely.intersects_xy(region, vertices.x_m, vertices.y_m).sum())
        for name, region in regions.items()
    }
    result = dict(
        images=len(original), cameras=len({x.camera_key for x in original.values()}),
        points=len(source_points), associations=len(source_obs), inspection=inspection,
        camera_max={key: float(cameras[key].max()) for key in TOLERANCES},
        points_audit=statistics, archive_principal_point_shift_px=shifts,
        regenerated_projection_max_px=projection_error,
        regenerated_float32_prediction_max_px=float(reprojections.regenerated_vs_float32_prediction_px.max()),
        regenerated_rounding_bound_max_px=float(reprojections.regenerated_rounding_bound_px.max()),
        regenerated_vs_original_rmse_px=float(np.sqrt(np.mean(reprojections.regenerated_vs_original_px**2))),
        reprojection_coordinates="generated_from_xyz_in_binary_roundtrip",
        depth_min_m=float(depths.depth_m_min.min()), depth_max_m=float(depths.depth_m_max.max()),
        positive_in_all_cameras_fraction=positive, points_by_region=spatial,
        track_lengths={str(n): int(count) for n, count in vertices.views.map(len).value_counts().sort_index().items()},
        neighbor_selection="pending_08f", depth=depths.to_dict(orient="records"), pairs=pairs.to_dict(orient="records"),
    )
    _write_json(diagnostics / "08e_interoperability_diagnostics.json", result)
    return result


def _synthetic_fixture(base, conda):
    """Build two eccentric PINHOLE cameras and an intentionally unordered binary cloud."""
    origin = np.array([1400.1267, 850.61789, 591.22345])
    # Define the shared field of view in the first camera, then place it in the
    # same range of metric coordinates and depths as the scientific model.
    rotation = Rotation.from_euler("xyz", [179.6, .4, 9.], degrees=True).as_matrix()
    second_rotation = Rotation.from_euler("z", .9, degrees=True).as_matrix() @ rotation
    center2 = origin + np.array([65., -135., 0.]) @ rotation
    pose1, pose2 = mvs_pose(rotation, origin), mvs_pose(second_rotation, center2)
    cameras = {
        42: PinholeIntrinsics(418, 309, 1086.125, 1076.582, -166.217, 434.036),
        105: PinholeIntrinsics(302, 413, 1071.383, 1080.035, -157.217, 47.170),
    }
    images = (
        KnownImage(17, "synthetic_a.png", 42, pose1), KnownImage(61, "synthetic_b.png", 105, pose2),
    )
    points = origin + np.array([
        [175.3746, -128.6259, 570.1543], [184.3731, -119.8638, 574.85139],
        [176.8275, -126.6114, 582.3537], [181.3379, -103.7383, 586.0710],
        [175.3746, -128.6259, 570.1543], [170.4561, -121.0171, 573.7304],
    ]) @ rotation
    point_ids = [409, 38, 9902, 71, 623, 1590]
    colors = [(228, 109, 74), (64, 187, 223), (141, 211, 102), (239, 207, 101), (228, 109, 74), (81, 134, 216)]
    text = export_known_camera_model(base / "synthetic_text", cameras, images)
    headers = [line for line in (text / "images.txt").read_text().splitlines()
               if line and not line.startswith("#")]
    rasters = base / "rasters"
    rasters.mkdir()
    photos, rows = [], []
    for i, (image, header) in enumerate(zip(images, headers, strict=True)):
        camera = cameras[image.camera_id]
        uv = project_pinhole(image.pose.world_to_camera(points), camera)
        if not in_sensor(uv, camera).all():
            raise ValueError("Controle sintético fora dos recortes de teste.")
        raster, mask = rasters / image.name, rasters / f"mask_{image.name}"
        Image.new("RGB", (camera.width, camera.height), (118, 141, 174)).save(raster)
        Image.new("L", (camera.width, camera.height), 255).save(mask)
        photos.append(SparsePhoto(
            image.name, image, camera, raster, mask, _sha256(raster), _sha256(mask), 1.,
        ))
        # Keep a different number of unused features in each view to verify
        # that the reverse exporter synthesizes its own observation indices.
        observations = ["20.5 30.5 -1"] * (i + 1)
        observations.extend(f"{x:.17g} {y:.17g} {key}" for key, (x, y) in zip(point_ids, uv, strict=True))
        rows.extend([header, " ".join(observations)])
    (text / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rows = [
        " ".join(map(str, (key, *point, *color, 0, 17, i + 1, 61, i + 2)))
        for i, (key, point, color) in enumerate(zip(point_ids, points, colors, strict=True))
    ]
    (text / "points3D.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    binary = base / "synthetic_binary"
    result = run_pycolmap(conda, dict(action="model", model_path=str(text), write_dirs={"binary": str(binary)}))
    _write_json(base / "synthetic_binary_build.json", result)
    if result["status"] != "passed":
        raise RuntimeError(f"Falha na geração do controle COLMAP binário: {result.get('reason', result['status'])}.")
    blob = binary / "points3D.bin"
    records = {i: (start, end) for i, start, end in point_record_positions(blob)}
    data = blob.read_bytes()
    blob.write_bytes(data[:8] + b"".join(data[start:end] for start, end in (records[i] for i in point_ids)))
    return binary, tuple(photos), points


def _verified_after_move(work, inspection, model, photos, root, conda, options, timeout):
    links = verify_workspace(work, model, photos, root)
    if inspection["direct_status"] == "passed":
        rows = pd.read_csv(work / "validation/scene/scene_images.csv", keep_default_na=False)
        verify_scene_paths(work, rows, photos)
    else:
        # ExportScene derives its names from the paths resolved by the scene
        # loader. Matching binary files after relocation verifies these names.
        files = [work / ROUNDTRIP / "sparse" / filename for filename in COLMAP_FILES]
        before = [_sha256(path) for path in files]
        _interface(work, "export", conda, options, timeout)
        if before != [_sha256(path) for path in files]:
            raise ValueError("O modelo de auditoria mudou após a movimentação da cena.")
    return links


def run_synthetic(conda=None, *, backend=None, options=None, destination=None, timeout=120):
    conda = conda or CondaSettings()
    backend = backend if backend is not None else inspect_openmvs(conda)
    options = options or InterfaceOptions()
    if backend["status"] != "passed":
        return dict(status="not_run", reason=backend["reason"])
    availability = run_pycolmap(conda, {"action": "audit"})
    if availability["status"] == "not_run":
        return dict(status="not_run", reason=availability["reason"])
    if availability["status"] != "passed" or availability["versions"]["pycolmap"] != "4.2.1":
        raise RuntimeError("O controle binário requer PyCOLMAP 4.2.1 no ambiente auxiliar.")
    base = Path(destination).resolve() if destination else Path(mkdtemp(prefix="sfm08e-synthetic-"))
    base.mkdir(parents=True, exist_ok=True)
    model, photos, exact_points = _synthetic_fixture(base, conda)
    work = base / "staging"
    (work / "diagnostics").mkdir(parents=True)
    workspace = prepare_workspace(work, model, photos, base)
    source = _inspect_colmap(work, model, "source", conda, timeout)
    _validate_source(source[0], photos, work)
    control = _point_table(source[1] / "points.csv")
    if not np.array_equal(control[XYZ].to_numpy(), exact_points):
        raise ValueError("O controle binário alterou a ordem ou as coordenadas programadas.")
    imported = _interface(work, "import", conda, options, timeout)
    inspection = _inspect_scene(work, backend, timeout)
    exported = _interface(work, "export", conda, options, timeout)
    audit = _inspect_colmap(work, work / ROUNDTRIP / "sparse", "exported", conda, timeout)
    result = validate_conversion(work, source, audit, inspection, photos, stored_order=True)
    measured = result["points_audit"]["binary_roundtrip"]
    if (
        result["points"] != len(exact_points) or result["associations"] != 2 * len(exact_points)
        or measured["matched_by_binary_position"] != 2 or not measured["exact_binary_order_verified"]
        or not all(np.allclose(value, [.5, .5], atol=TOLERANCES["intrinsics_px"], rtol=0)
                   for value in result["archive_principal_point_shift_px"].values())
    ):
        raise ValueError("O controle de pontos excêntricos ou de ordem do arquivo falhou.")
    relocated = base / "relocated"
    work.rename(relocated)
    if workspace != _verified_after_move(relocated, inspection, model, photos, base, conda, options, timeout):
        raise ValueError("Referências sintéticas alteradas após mover a cena.")
    report = dict(
        status="passed", results=result, executable_sha256=backend["executable_sha256"],
        pycolmap=source[0]["pycolmap_version"], options=asdict(options), paths_after_move="passed",
        binary_order_verified=True, resources=dict(imported=imported, exported=exported),
    )
    _write_json(base / "08e_synthetic_report.json", report)
    return dict(**report, directory=str(base))


def _depth_figure(work, tables, photos, experiment):
    from matplotlib import pyplot as plt
    from .plotting import save_figure_pair

    model, path = tables
    cameras = _colmap_images(model)
    points, observations = _colmap_cloud(path, cameras)
    data = observations.merge(points[["point_id", *XYZ]], on="point_id", validate="many_to_one")
    series = {
        photo.label: cameras[photo.known.name].pose.world_to_camera(
            data.loc[data.image.eq(photo.known.name), XYZ].to_numpy()
        )[:, 2] for photo in photos
    }
    low, high = min(values.min() for values in series.values()), max(values.max() for values in series.values())
    if low == high:
        return
    edges = np.linspace(low, high, 33)
    fig, ax = plt.subplots(figsize=(7.8, 4.6), layout="constrained")
    for label, depths in series.items():
        ax.hist(depths, bins=edges, histtype="step", linewidth=1.5, label=label)
    ax.set(xlabel="Profundidade no referencial da câmera (m)", ylabel="Pontos observados")
    ax.grid(axis="y", alpha=.22)
    ax.legend()
    directory = work / "figures"
    directory.mkdir()
    save_figure_pair(fig, directory, f"08e-{experiment.lower()}-profundidades")
    plt.close(fig)


def _write_article_variables(work, summary, version, seconds):
    coordinates = summary["points_audit"]["binary_roundtrip"]
    metrics = dict(
        version=version, cameras=summary["cameras"], points=summary["points"],
        associations=coordinates["associations_preserved"],
        center_max=scientific_tex(summary["camera_max"]["center_m"], 3),
        projection_max=scientific_tex(summary["camera_max"]["projection_px"], 3),
        xyz_rmse=scientific_tex(coordinates["rmse_m"], 3),
        xyz_max=scientific_tex(coordinates["max_m"], 3),
        depth_min=summary["depth_min_m"], depth_max=summary["depth_max_m"], seconds=seconds,
    )
    for key, value in metrics.items():
        save_variable_as_tex(f"sfm_openmvs_{key}", value, work / "variables" / f"08e_c01_{key}.tex",
                             precision=4, rebuild=False)


def _regular_products(directory):
    return {
        path.relative_to(directory).as_posix(): _file_record(path)
        for path in sorted(directory.rglob("*")) if path.is_file() and not path.is_symlink()
    }


class OpenMVSRun:
    """Execute one conversion with a validated immutable input and cached import."""

    def __init__(self, plan, conda=None, *, options=None, backend=None, synthetic=None, timeout=120, pinned=False):
        if not plan.ready:
            raise ValueError("A conversão exige aprovação visual vinculada aos produtos da reconstrução esparsa.")
        self.plan = plan
        self.conda = conda or CondaSettings()
        self.options = options or InterfaceOptions()
        self.timeout = timeout
        self.pinned = pinned
        self.backend = backend if backend is not None else inspect_openmvs(self.conda)
        if self.backend["status"] != "passed":
            raise ValueError("O ambiente OpenMVS precisa passar na auditoria.")
        self.synthetic = synthetic if synthetic is not None else run_synthetic(
            self.conda, backend=self.backend, options=self.options, timeout=timeout,
        )
        if (
            self.synthetic["status"] != "passed"
            or self.synthetic["executable_sha256"] != self.backend["executable_sha256"]
            or self.synthetic["options"] != asdict(self.options)
        ):
            raise ValueError("O teste sintético precisa passar com o mesmo InterfaceCOLMAP e parâmetros.")
        self.photos = plan.sparse.photos
        self.base = plan.root / OPENMVS / plan.sparse.experiment
        self.base.mkdir(parents=True, exist_ok=True)
        self.work = Path(mkdtemp(prefix=".staging-", dir=self.base))
        self.results = {}
        source_files = [module_path(name) for name in (
            "interface_openmvs", "colmap_interchange_probe", "camera_colmap", "pycolmap_probe", "sfm_environment",
            "reconstrucao_sfm", "plotting", "latex_utils", "build_variables_tex",
        )]
        source_files.append(Path(module_path("openmvs_scene_reader")).with_suffix(".cpp").as_posix())
        self.code = {name: _sha256(plan.root / name) for name in source_files}

    def execute(self, stage):
        if stage in self.results:
            return self.results[stage]
        index = STAGES.index(stage)
        if index and STAGES[index - 1] not in self.results:
            raise ValueError(f"Conclua {STAGES[index - 1]} antes de {stage}.")
        task = {
            "prepare": self._prepare, "convert": self._convert, "inspect": self._inspect,
            "roundtrip": self._roundtrip, "validate": self._validate,
        }[stage]
        try:
            result = task()
        except BaseException as failure:
            if self.work.is_dir():
                target = self.base / f".failed-{self.work.name}"
                self.work.rename(target)
                if isinstance(failure, Exception):
                    raise RuntimeError(f"Falha 08E em {stage}. Diagnósticos em {target}. {failure}") from failure
            raise
        self.results[stage] = result
        return result

    def _prepare(self):
        (self.work / "diagnostics").mkdir()
        self.workspace = prepare_workspace(self.work, self.plan.model, self.photos, self.plan.root)
        for artifact in COLMAP_FILES:
            if (
                self.workspace[f"workspace/sparse/{artifact}"]["sha256"]
                != self.plan.manifest["products"][f"sparse_model/{artifact}"]["sha256"]
            ):
                raise ValueError(f"Binário 08D alterado desde a verificação: {artifact}.")
        image_inventory(self.photos).to_csv(self.work / "diagnostics/08e_image_inventory.csv", index=False)
        self.source = _inspect_colmap(self.work, self.plan.model, "source", self.conda, self.timeout)
        _validate_source(self.source[0], self.photos, self.work, self.plan.manifest["statistics"])
        return self.workspace

    def _convert(self):
        inputs = dict(
            configuration=self.plan.sparse.configuration, sparse_manifest_sha256=self.plan.manifest_sha256,
            workspace=self.workspace, executable_sha256=self.backend["executable_sha256"], package=self.backend["package"],
            arguments=self.options.arguments("import"),
            code={key: value for key, value in self.code.items()
                  if Path(key).stem not in {"plotting", "latex_utils", "build_variables_tex"}},
        )

        def build(checkpoint):
            result = _interface(self.work, "import", self.conda, self.options, self.timeout)
            shutil.copyfile(self.work / ARCHIVE, checkpoint / ARCHIVE)
            shutil.copytree(self.work / "logs", checkpoint / "logs", ignore=shutil.ignore_patterns("colmap_source.*"))
            return result

        cache = _stage_cache(self.base, "convert", inputs, build)
        if cache.reused:
            shutil.copyfile(cache.directory / ARCHIVE, self.work / ARCHIVE)
            shutil.copytree(cache.directory / "logs", self.work / "logs", dirs_exist_ok=True)
        self.import_checkpoint = cache
        return dict(**cache.record["result"], reused=cache.reused, key=cache.record["key"])

    def _inspect(self):
        return _inspect_scene(self.work, self.backend, self.timeout)

    def _roundtrip(self):
        profile = _interface(self.work, "export", self.conda, self.options, self.timeout)
        self.exported = _inspect_colmap(self.work, self.work / ROUNDTRIP / "sparse", "exported", self.conda, self.timeout)
        return profile

    def _validate(self):
        geometry = self.plan.sparse.preparation
        result = validate_conversion(
            self.work, self.source, self.exported, self.results["inspect"], self.photos,
            stored_order=self.synthetic["binary_order_verified"],
            regions={"main": geometry.region, "context": geometry.context},
        )
        _depth_figure(self.work, self.exported, self.photos, self.plan.sparse.experiment)
        converter = self.results["convert"]
        if self.plan.sparse.experiment == "C01":
            _write_article_variables(self.work, result, self.backend["version"], converter["wall_seconds"])
        pd.json_normalize({key: val for key, val in result.items() if key not in ("inspection", "depth", "pairs")}).to_csv(
            self.work / "diagnostics/08e_conversion_summary.csv", index=False,
        )
        self.validated_products = _regular_products(self.work)
        return result

    def _verify_inputs(self):
        plan = self.plan
        if not self.pinned and locate_sparse_manifest(plan.root, plan.sparse.experiment) != plan.manifest_path:
            raise ValueError("A publicação atual da 08D mudou durante a conversão.")
        if _sha256(plan.manifest_path) != plan.manifest_sha256:
            raise ValueError("O manifesto da 08D mudou durante a conversão.")
        verified = load_openmvs_plan(plan.root, plan.sparse.experiment, sparse=plan.sparse, manifest_path=plan.manifest_path)
        if not verified.ready or verified.decision != plan.decision:
            raise ValueError("A decisão visual da reconstrução esparsa mudou durante a conversão.")
        if _sha256(plan.root / plan.manifest["upstream"]["preparation_manifest"]) != plan.sparse.manifest_sha256:
            raise ValueError("O manifesto da 08C mudou durante a conversão.")
        if self.code != {name: _sha256(plan.root / name) for name in self.code}:
            raise ValueError("Os módulos da conversão mudaram durante a execução.")
        if candidate_options(plan.root, self.photos) != plan.candidate:
            raise ValueError("A configuração candidata 08F mudou durante a conversão.")

    def publish(self):
        """Make the manifest visible only after final paths and hashes pass."""
        if "validate" not in self.results:
            raise ValueError("Conclua a validação geométrica da cena antes de publicar.")
        plan = self.plan
        execution = uuid4().hex
        final = self.base / execution
        start = perf_counter()
        with _lock(self.base):
            self._verify_inputs()
            verify_products(self.work, self.validated_products)
            inspected = self.results["inspect"]
            self.work.rename(final)
            try:
                links = _verified_after_move(final, inspected, plan.model, self.photos, plan.root,
                                             self.conda, self.options, self.timeout)
                if links != self.workspace:
                    raise ValueError("As referências de trabalho mudaram após a movimentação da cena.")
                if _file_record(final / ARCHIVE) != self.import_checkpoint.record["products"][ARCHIVE]:
                    raise ValueError("O arquivo .mvs mudou após a conversão auditada.")
                _write_json(final / CANDIDATE, {**plan.candidate, "environment": self.conda.openmvs})
                _write_json(final / "logs/08e_openmvs_api.json", self.backend)
                _write_json(final / "logs/08e_synthetic.json", {k: v for k, v in self.synthetic.items() if k != "directory"})
                resource = dict(imported=self.results["convert"], exported=self.results["roundtrip"],
                                publish_check_seconds=perf_counter() - start)
                _write_json(final / "diagnostics/08e_resource_diagnostics.json", resource)
                products = _regular_products(final)
                verify_products(final, products)
                record = dict(
                    schema=1, execution_id=execution, published_at_utc=datetime.now(timezone.utc).isoformat(),
                    run_path=final.relative_to(plan.root).as_posix(), request_id=self.results["convert"]["key"],
                    configuration=plan.sparse.configuration, eop_fixed=True, iop_fixed=True,
                    world_coordinates_unit="metre", coordinate_normalization=False, dense_reconstruction_executed=False,
                    upstream=dict(
                        plan_07c=plan.sparse.preparation.upstream["plan_07c"], sparse_08d=plan.manifest["execution_id"],
                        sparse_manifest=plan.manifest_path.relative_to(plan.root).as_posix(),
                        sparse_manifest_sha256=plan.manifest_sha256, approved_review_id=plan.approved_review_id,
                        **({"sparse_review_decision": dict(
                            path=plan.decision[0].relative_to(plan.root).as_posix(), **_file_record(plan.decision[0]),
                        )} if plan.decision else {}),
                        preparation_08c=plan.sparse.manifest["run_id"], preparation_manifest_sha256=plan.sparse.manifest_sha256,
                        preparation_manifest=plan.manifest["upstream"]["preparation_manifest"],
                        binary_model={name: value for name, value in plan.manifest["products"].items()
                                      if name.startswith("sparse_model/")},
                    ),
                    tools=dict(openmvs=self.backend["package"], executable_sha256=self.backend["executable_sha256"],
                               pycolmap=self.source[0]["pycolmap_version"]),
                    archive=dict(type="OpenMVS Interface", requested_archive_type=-1, point_coordinates="float32",
                                 camera_scalars="float64", output=ARCHIVE),
                    commands=dict(importing=self.options.arguments("import"), exporting=self.options.arguments("export")),
                    tolerances=TOLERANCES | dict(point_association_m=NEIGHBOR_RADIUS_M, point_component_bound="half_float32_ulp"),
                    input_inventories=links, code=self.code, statistics=self.results["validate"],
                    validation=dict(synthetic="passed", conversion="passed", geometry="passed", links_after_move="passed",
                                    product_hashes="passed", neighbor_selection="pending_08f", dense_viability="pending_08f"),
                    resources=resource, products=products, inputs_ready_for_08f=True,
                )
                temporary = final / (MANIFEST + ".part")
                _write_json(temporary, record)
                temporary.replace(final / MANIFEST)
            except BaseException:
                final.rename(self.base / f".failed-{execution}")
                raise
        return final


def publish_article_artifacts(root, publication):
    root, publication = Path(root), Path(publication)
    manifest = _read_json(publication / MANIFEST)
    if (
        root / manifest["run_path"] != publication or manifest["configuration"]["experiment_id"] != "C01"
        or manifest["inputs_ready_for_08f"] is not True or manifest["validation"]["geometry"] != "passed"
    ):
        raise ValueError("A promoção para o artigo exige uma conversão científica C01 validada.")
    verify_products(publication, manifest["products"])
    paper = root / "paper"
    with _lock(publication.parent), TemporaryDirectory(prefix=".08e-article-", dir=paper) as tmp:
        work = Path(tmp)
        variables = work / "variables"
        variables.mkdir()
        for path in (paper / "variables").glob("*.tex"):
            shutil.copyfile(path, variables / path.name)
        updates = []
        for name in manifest["products"]:
            relative = Path(name)
            if relative.parent in (Path("variables"), Path("figures")):
                staged = work / relative
                staged.parent.mkdir(exist_ok=True)
                shutil.copyfile(publication / relative, staged)
                updates.append((staged, paper / relative))
        all_variables = build_variables_tex(variables, work / "variables_all.tex")
        content = all_variables.read_text(encoding="utf-8").replace(
            f"% Source dir:   {variables.as_posix()}", "% Source dir:   paper/variables", 1,
        )
        all_variables.write_text(content, encoding="utf-8")
        for staged, target in updates:
            target.parent.mkdir(exist_ok=True)
            os.replace(staged, target)
        os.replace(all_variables, paper / all_variables.name)
    return [target for _, target in updates]
