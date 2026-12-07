"""Numerical camera diagnostics and an isolated synthetic OpenMVS fixture."""

from pathlib import PurePosixPath
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from .camera_colmap import (
    ColmapPose,
    KnownImage,
    PinholeIntrinsics,
    export_known_camera_model,
    in_sensor,
    project_pinhole,
)


def record(tests, name, status, domain="numerical", **metrics):
    """Record one validation outcome and its measured quantities."""
    tests.append(dict(test=name, status=status, domain=domain, **metrics))


def bounded(tests, name, measured, limit, domain="numerical"):
    """Check a finite discrepancy against an absolute limit."""
    value = float(measured)
    passed = np.isfinite(value) and value <= limit
    record(
        tests,
        name,
        "passed" if passed else "failed",
        domain,
        value=value if np.isfinite(value) else None,
        limit=limit,
    )


def flag(tests, name, condition, domain="numerical"):
    """Record the result of a Boolean validation condition."""
    record(tests, name, "passed" if condition else "failed", domain)


def mesh_xy(columns, rows):
    """Return the pixel coordinates on a rectangular sampling grid."""
    return np.column_stack([axis.ravel() for axis in np.meshgrid(columns, rows)])


def projection_statistics(group):
    """Summarize projection discrepancies in pixels."""
    return dict(
        n=len(group),
        rmse_col_px=np.sqrt(np.mean(group.delta_col_px**2)),
        rmse_row_px=np.sqrt(np.mean(group.delta_row_px**2)),
        rmse_2d_px=np.sqrt(np.mean(group.delta_2d_px**2)),
        max_2d_px=group.delta_2d_px.max(),
    )


def max_vector_error(actual, expected):
    """Return the maximum Euclidean discrepancy across a sample."""
    return float(
        np.linalg.norm(np.asarray(actual) - np.asarray(expected), axis=-1).max()
    )


def compare_models(
    snapshot, expected_images, expected_camera, samples, *, require_same_ids, tolerances
):
    """Compare the read-back poses, intrinsics and projections against the known model."""
    actual = {PurePosixPath(row["name"]).name: row for row in snapshot["images"]}
    cameras = {row["camera_id"]: row for row in snapshot["cameras"]}
    diagnostics = []
    identity_ok = (
        len(actual) == len(expected_images) == snapshot["num_reg_images"]
        and len(cameras) == 1
    )
    for image in expected_images:
        retrieved = actual.get(image.name)
        if retrieved is None:
            diagnostics.append(
                dict(ideal_filename=image.name, matched_name=False, passed=False)
            )
            continue
        calibration = cameras[retrieved["camera_id"]]
        expected = samples[image.name]
        row = dict(
            ideal_filename=image.name,
            recovered_name=retrieved["name"],
            matched_name=True,
            image_id=image.image_id,
            recovered_image_id=retrieved["image_id"],
            camera_id=image.camera_id,
            recovered_camera_id=retrieved["camera_id"],
            dimensions_match=(calibration["width"], calibration["height"])
            == (expected_camera.width, expected_camera.height),
            model_match=calibration["model"] == "PINHOLE",
            exact_name_match=image.name == retrieved["name"],
            intrinsics_max_px=float(
                np.abs(
                    np.asarray(calibration["params"]) - expected_camera.parameters
                ).max()
            ),
            rotation_max=float(
                np.abs(np.asarray(retrieved["rotation"]) - image.pose.rotation).max()
            ),
            translation_error_m=max_vector_error(
                retrieved["translation"], image.pose.translation
            ),
            center_error_m=max(
                max_vector_error(retrieved[field], expected["center"])
                for field in ("center", "image_projection_center")
            ),
            projection_max_px=max_vector_error(retrieved["projection"], expected["uv"]),
        )
        id_match = (
            row["image_id"] == row["recovered_image_id"]
            and row["camera_id"] == row["recovered_camera_id"]
        )
        row["passed"] = bool(
            identity_ok
            and row["model_match"]
            and row["dimensions_match"]
            and (not require_same_ids or (id_match and row["exact_name_match"]))
            and row["intrinsics_max_px"] <= tolerances["intrinsics_px"]
            and row["rotation_max"] <= tolerances["rotation"]
            and row["translation_error_m"] <= tolerances["translation_m"]
            and row["center_error_m"] <= tolerances["center_m"]
            and row["projection_max_px"] <= tolerances["projection_px"]
        )
        diagnostics.append(row)
    return diagnostics


def synthetic_fixture(folder):
    """Generate the two-camera synthetic model and an empty-camera control."""
    camera = PinholeIntrinsics(
        96,
        72,
        75.12345678912345,
        80.23456789123456,
        47.12345678912345,
        33.23456789123456,
    )
    other_rotation = Rotation.from_euler("xyz", [0.035, -0.073, 0.017]).as_matrix()
    other_center = np.array([0.3132456789123456, 0.0625, 0.0212345678912345])
    images = [
        KnownImage(1, "synthetic_a.png", 1, ColmapPose(np.eye(3), np.zeros(3))),
        KnownImage(
            2,
            "synthetic_b.png",
            1,
            ColmapPose(other_rotation, -other_rotation @ other_center),
        ),
    ]
    points = np.array(
        [[0.0, 0.0, 4.0], [-0.375, 0.5, 4.5], [0.625, -0.25, 5.25], [0.125, 0.125, 6.0]]
    )
    colors = [(228, 109, 74), (64, 187, 223), (141, 211, 102), (239, 207, 101)]
    raw = export_known_camera_model(folder / "empty/sparse", {1: camera}, images)
    files = folder / "synthetic_images"
    files.mkdir()
    source = folder / "seed"
    source.mkdir()
    copyfile(raw / "cameras.txt", source / "cameras.txt")
    headers = [
        line
        for line in (raw / "images.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    rows, samples = [], {}
    for header, image in zip(headers, images, strict=True):
        uv = project_pinhole(image.pose.world_to_camera(points), camera)
        if not in_sensor(uv, camera).all():
            raise ValueError("Amostra sintética fora do sensor.")
        samples[image.name] = dict(xyz=points, uv=uv, center=image.pose.center)
        raster = Image.new("RGB", (camera.width, camera.height), "#20242b")
        draw = ImageDraw.Draw(raster)
        observations = []
        for point_id, ((u, v), color) in enumerate(
            zip(uv, colors, strict=True), start=1
        ):
            x, y = u - 0.5, v - 0.5
            draw.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=color)
            observations.append(f"{u:.17g} {v:.17g} {point_id}")
        rows.extend([header, " ".join(observations)])
        raster.save(files / image.name)
    (source / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    point_rows = []
    for index, (point, color) in enumerate(zip(points, colors, strict=True)):
        xyz = " ".join(f"{coordinate:.17g}" for coordinate in point)
        rgb = " ".join(map(str, color))
        point_rows.append(f"{index + 1} {xyz} {rgb} 0 1 {index} 2 {index}")
    (source / "points3D.txt").write_text("\n".join(point_rows) + "\n", encoding="utf-8")
    return camera, images, samples, len(points)
