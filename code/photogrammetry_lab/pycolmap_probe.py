"""JSON entry point executed in the isolated PyCOLMAP environment."""

from __future__ import annotations

import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

import pycolmap


def audit_api() -> dict[str, Any]:
    """Discover the installed API and exercise ideal projection and pose creation."""
    classes = {
        "Camera": ("img_from_cam", "cam_from_img"),
        "Rotation3d": ("matrix", "quat"),
        "Rigid3d": ("inverse", "rotation", "translation"),
        "Image": ("cam_from_world", "projection_center"),
        "Reconstruction": (
            "read",
            "write_text",
            "write_binary",
            "num_rigs",
            "num_frames",
        ),
    }
    methods = {
        name: {
            method: hasattr(getattr(pycolmap, name, None), method) for method in names
        }
        for name, names in classes.items()
    }
    functions = {
        name: callable(getattr(pycolmap, name, None))
        for name in ("extract_features", "match_exhaustive", "triangulate_points")
    }
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    versions["pycolmap"] = getattr(pycolmap, "__version__", None)
    try:
        versions["scipy"] = version("scipy")
    except PackageNotFoundError:
        versions["scipy"] = None
    device = getattr(pycolmap, "Device", None)
    has_cuda = getattr(pycolmap, "has_cuda", None)
    report = {
        "versions": versions,
        "methods": methods,
        "functions": functions,
        "gpu": {
            "has_cuda": has_cuda if isinstance(has_cuda, bool) else None,
            "cpu_device_enum": hasattr(device, "cpu"),
            "cuda_device_enum": hasattr(device, "cuda"),
        },
    }
    missing = [
        f"{name}.{method}"
        for name, entries in methods.items()
        for method, found in entries.items()
        if not found
    ]
    if missing:
        return {**report, "status": "failed", "missing_api": missing}

    camera = pycolmap.Camera(
        model="PINHOLE", width=96, height=72, params=[75.0, 80.0, 48.5, 35.5]
    )
    root_half = np.sqrt(0.5)
    rotation = pycolmap.Rotation3d(np.array([0.0, 0.0, root_half, root_half]))
    pose = pycolmap.Rigid3d(rotation, np.array([0.5, -1.5, 0.0]))
    test_xyz = np.array([1.5, 0.5, 2.0])
    uv = camera.img_from_cam(pose * test_xyz)
    normal = camera.cam_from_img(uv)
    xyzw = np.allclose(
        rotation.matrix(), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12, rtol=0
    )
    passed = bool(
        xyzw
        and np.allclose(uv, [48.5, 35.5], atol=1e-12, rtol=0)
        and np.allclose(normal, [0.0, 0.0], atol=1e-12, rtol=0)
    )
    return {
        **report,
        "status": "passed" if passed else "failed",
        "camera_model": camera.model.name,
        "rotation3d_quaternion_order": "xyzw" if xyzw else None,
        "pinhole_probe_uv": uv.tolist(),
        "pinhole_probe_normalized": normal.tolist(),
    }


def camera_record(camera: pycolmap.Camera) -> dict[str, Any]:
    return {
        "camera_id": camera.camera_id,
        "model": camera.model.name,
        "width": camera.width,
        "height": camera.height,
        "params": camera.params.tolist(),
    }


def pose_record(pose: pycolmap.Rigid3d) -> dict[str, Any]:
    return {
        "rotation": pose.rotation.matrix().tolist(),
        "quaternion_xyzw": pose.rotation.quat.tolist(),
        "translation": pose.translation.tolist(),
        "center": pose.inverse().translation.tolist(),
    }


def read_geometry(
    model: pycolmap.Reconstruction, directory: Path, samples: dict
) -> dict:
    """Summarize model metadata and project supplied samples from the stored poses."""
    images = []
    for image_id, image in sorted(model.images.items()):
        pose = image.cam_from_world()
        camera = model.cameras[image.camera_id]
        row = {
            "image_id": image_id,
            "name": image.name,
            "camera_id": image.camera_id,
            **pose_record(pose),
            "image_projection_center": image.projection_center().tolist(),
            "num_points2D": image.num_points2D(),
        }
        xyz = samples.get(image.name, samples.get(Path(image.name).name))
        if xyz is not None:
            row["projection"] = camera.img_from_cam(pose * np.asarray(xyz)).tolist()
        images.append(row)
    return {
        "files": sorted(file.name for file in directory.iterdir() if file.is_file()),
        "num_rigs": model.num_rigs(),
        "num_frames": model.num_frames(),
        "num_reg_images": model.num_reg_images(),
        "num_points3D": model.num_points3D(),
        "num_observations": model.compute_num_observations(),
        "cameras": [
            camera_record(camera) for _, camera in sorted(model.cameras.items())
        ],
        "images": images,
    }


def model_roundtrip(path: str, samples: dict, write_dirs: dict) -> dict[str, Any]:
    """Read the source using PyCOLMAP and optionally rewrite/reload text and binary."""
    root = Path(path)
    model = pycolmap.Reconstruction(root)
    results = {"input": read_geometry(model, root, samples)}
    for mode, destination in write_dirs.items():
        if mode not in ("text", "binary"):
            raise ValueError(f"Unknown model format {mode}.")
        folder = Path(destination)
        folder.mkdir(parents=True, exist_ok=True)
        getattr(model, f"write_{mode}")(folder)
        results[mode] = read_geometry(pycolmap.Reconstruction(folder), folder, samples)
    return results


def test_geometry(request: dict) -> dict[str, Any]:
    """Exercise the installed camera and pose API on externally supplied samples."""
    cameras = {
        row["camera_id"]: pycolmap.Camera(model="PINHOLE", **row)
        for row in request["cameras"]
    }
    results = []
    for row in request["images"]:
        camera = cameras[row["camera_id"]]
        rotation = pycolmap.Rotation3d(np.asarray(row["quaternion_xyzw"], dtype=float))
        negative = pycolmap.Rotation3d(-np.asarray(row["quaternion_xyzw"], dtype=float))
        pose = pycolmap.Rigid3d(rotation, np.asarray(row["translation"], dtype=float))
        camera_xyz = pose * np.asarray(row["xyz"], dtype=float)
        normal = camera.cam_from_img(np.asarray(row["uv"], dtype=float))
        rays = np.column_stack((normal, np.ones(len(normal)))) @ rotation.matrix()
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        results.append(
            {
                "image_id": row["image_id"],
                **pose_record(pose),
                "opposite_sign_rotation": negative.matrix().tolist(),
                "camera_xyz": camera_xyz.tolist(),
                "projection": camera.img_from_cam(camera_xyz).tolist(),
                "normalized_from_img": normal.tolist(),
                "world_rays": rays.tolist(),
                "rejects_zero_depth": camera.img_from_cam([0.0, 0.0, 0.0]) is None,
                "rejects_negative_depth": camera.img_from_cam([0.0, 0.0, -1.0]) is None,
            }
        )
    return {
        "images": results,
        "cameras": [camera_record(camera) for camera in cameras.values()],
    }


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    action = request["action"]
    report = audit_api()
    if report["status"] == "passed":
        try:
            if action == "geometry":
                report["geometry"] = test_geometry(request)
            elif action != "audit" and action != "model":
                raise ValueError(f"Unknown action {action}.")
            if "model_path" in request:
                report["models"] = model_roundtrip(
                    request["model_path"],
                    request.get("samples", {}),
                    request.get("write_dirs", {}),
                )
        except (
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            report.update(status="failed", reason=f"{type(error).__name__}: {error}")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
