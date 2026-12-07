"""Numerical camera conversions and optional real PyCOLMAP integration."""

from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from camera_colmap import (
    MIN_DEPTH_M,
    PHOTOGRAMMETRIC_TO_COLMAP,
    ColmapPose,
    KnownImage,
    PinholeIntrinsics,
    colmap_to_ideal_pixels,
    export_known_camera_model,
    ideal_pixels_to_colmap,
    ideal_to_observed_pixels,
    in_sensor,
    matrix_from_quaternion_xyzw,
    observed_to_ideal_pixels,
    pinhole_from_calibration,
    pose_from_orientation,
    project_pinhole,
    quaternion_wxyz,
    quaternion_xyzw,
)
from fotogrametria import CAM, ground_to_pixels, orientation, pixel_rays
from sfm_environment import CondaSettings, run_pycolmap

ROTATION_TOL = 1e-12
CENTRE_TOL_M = 1e-9
RAY_TOL = 1e-10
PROJECTION_TOL_PX = 1e-6


class CameraColmapTests(unittest.TestCase):
    def setUp(self):
        self.eop = pd.DataFrame(
            [[1350.25, 1025.75, 589.9, 0.041, -0.069, 1.323]],
            columns=["X0", "Y0", "Z0", "omega", "phi", "kappa"],
            index=["synthetic"],
        )
        self.center, self.matrix = orientation(self.eop, "synthetic")
        self.pose = pose_from_orientation(self.center, self.matrix)
        self.camera = pinhole_from_calibration()
        self.ideal = np.array(
            [
                [0.0, 0.0],
                [CAM.width - 1.0, 0.0],
                [0.0, CAM.height - 1.0],
                [CAM.width - 1.0, CAM.height - 1.0],
                [CAM.width / 2, CAM.height / 2],
                [CAM.width * 1.05, CAM.height * 0.2],
                [-25.0, CAM.height * 0.5],
            ]
        )
        self.references = pixel_rays(
            self.eop, "synthetic", *self.ideal.T, mode="direct", lens=False
        )
        self.world = (
            self.center
            + np.linspace(300, 700, len(self.ideal))[:, None] * self.references
        )

    def test_frame_change_is_a_proper_rotation_and_preserves_optical_axis(self):
        change = PHOTOGRAMMETRIC_TO_COLMAP
        assert_array_equal(change, np.diag([1, -1, -1]))
        assert_array_equal(change @ change.T, np.eye(3))
        self.assertEqual(np.linalg.det(change), 1.0)
        assert_allclose(
            self.pose.rotation, change @ self.matrix, rtol=0, atol=ROTATION_TOL
        )
        assert_allclose(
            self.pose.rotation[2], -self.matrix[2], rtol=0, atol=ROTATION_TOL
        )

    def test_translation_center_and_world_to_camera(self):
        expected = (
            (self.world - self.center) @ self.matrix.T @ PHOTOGRAMMETRIC_TO_COLMAP.T
        )
        assert_allclose(
            self.pose.translation,
            -self.pose.rotation @ self.center,
            rtol=0,
            atol=CENTRE_TOL_M,
        )
        assert_allclose(self.pose.center, self.center, rtol=0, atol=CENTRE_TOL_M)
        assert_allclose(
            self.pose.world_to_camera(self.world), expected, rtol=0, atol=CENTRE_TOL_M
        )
        assert_allclose(
            self.pose.world_to_camera(self.center), 0, rtol=0, atol=CENTRE_TOL_M
        )

    def test_quaternion_roundtrip_unit_norm_sign_and_order(self):
        matrix = self.pose.rotation
        xyzw = quaternion_xyzw(matrix)
        wxyz = quaternion_wxyz(matrix)
        self.assertGreaterEqual(xyzw[-1], 0)
        assert_allclose(np.linalg.norm(xyzw), 1, rtol=0, atol=ROTATION_TOL)
        assert_array_equal(wxyz, xyzw[[3, 0, 1, 2]])
        for sign in (1, -1):
            recovered = matrix_from_quaternion_xyzw(sign * xyzw)
            assert_allclose(recovered, matrix, rtol=0, atol=ROTATION_TOL)
            assert_allclose(
                -recovered.T @ self.pose.translation,
                self.center,
                rtol=0,
                atol=CENTRE_TOL_M,
            )
        assert_array_equal(quaternion_xyzw(PHOTOGRAMMETRIC_TO_COLMAP), [1, 0, 0, 0])

    def test_intrinsics_are_derived_from_original_calibration(self):
        self.assertEqual(
            (self.camera.width, self.camera.height), (CAM.width, CAM.height)
        )
        assert_allclose(
            self.camera.parameters,
            [10869.565217391304, 10869.565217391304, 5758.782608695652, 4344.0],
            atol=1e-9,
            rtol=0,
        )
        other = pinhole_from_calibration(
            replace(CAM, width=11, height=9, f_mm=8, pixel_mm=0.5, xp_mm=1, yp_mm=-0.25)
        )
        assert_array_equal(other.matrix, [[16, 0, 7.5], [0, 16, 5], [0, 0, 1]])

    def test_half_pixel_conversion_and_sensor_limits(self):
        w, h = self.camera.width, self.camera.height
        original = [[0, 0], [w - 1, h - 1]]
        uv = ideal_pixels_to_colmap(original)
        assert_array_equal(uv, [[0.5, 0.5], [w - 0.5, h - 0.5]])
        assert_array_equal(colmap_to_ideal_pixels(uv), original)
        boundaries = [
            [0, 0],
            [w, h / 2],
            [w / 2, h],
            [-0.01, 0.5],
            [w - 0.01, h - 0.01],
            [np.nan, np.nan],
        ]
        assert_array_equal(
            in_sensor(boundaries, self.camera), [True, False, False, False, True, False]
        )

    def test_pinhole_equivalence_inside_and_outside_the_sensor(self):
        ref, legacy_mask = ground_to_pixels(
            self.eop, "synthetic", self.world, mode="direct", lens=False
        )
        camera_xyz = self.pose.world_to_camera(self.world)
        self.assertTrue((camera_xyz[:, 2] > 0).all())
        projected = project_pinhole(camera_xyz, self.camera)
        assert_allclose(
            projected, ideal_pixels_to_colmap(ref), rtol=0, atol=PROJECTION_TOL_PX
        )
        self.assertTrue(legacy_mask[4])
        self.assertFalse(legacy_mask[-1])
        assert_array_equal(
            in_sensor(projected, self.camera), [True] * 5 + [False, False]
        )

    def test_projection_masks_nonpositive_and_near_zero_depth(self):
        points = np.array([[0, 0, 0], [0, 1, -1], [1, 1, MIN_DEPTH_M / 2], [0, 0, 2]])
        uv = project_pinhole(points, self.camera)
        self.assertTrue(np.isnan(uv[:3]).all())
        assert_array_equal(uv[-1], self.camera.parameters[2:])
        assert_array_equal(in_sensor(uv, self.camera), [False, False, False, True])

    def test_ideal_rays_are_equivalent_and_unit_length(self):
        obtained = self.pose.world_rays(ideal_pixels_to_colmap(self.ideal), self.camera)
        assert_allclose(obtained, self.references, atol=RAY_TOL, rtol=0)
        assert_allclose(np.linalg.norm(obtained, axis=1), 1, atol=RAY_TOL, rtol=0)
        dot = np.einsum("ij,ij->i", obtained, self.references)
        angle = np.arctan2(
            np.linalg.norm(np.cross(obtained, self.references), axis=1), dot
        )
        assert_allclose(dot, 1, atol=RAY_TOL, rtol=0)
        assert_allclose(angle, 0, atol=RAY_TOL, rtol=0)

    def test_brown_corrected_projection_and_observed_rays(self):
        observed, _ = ground_to_pixels(
            self.eop, "synthetic", self.world, mode="direct", lens=True
        )
        ideal = observed_to_ideal_pixels(observed)
        self.assertGreater(np.linalg.norm(ideal - observed, axis=1).max(), 1)
        uv = ideal_pixels_to_colmap(ideal)
        assert_allclose(
            uv,
            project_pinhole(self.pose.world_to_camera(self.world), self.camera),
            rtol=0,
            atol=PROJECTION_TOL_PX,
        )
        reference = pixel_rays(
            self.eop, "synthetic", *observed.T, mode="direct", lens=True
        )
        assert_allclose(
            self.pose.world_rays(uv, self.camera), reference, rtol=0, atol=RAY_TOL
        )

    def test_brown_mapping_roundtrip_over_sensor(self):
        col, row = np.meshgrid(
            np.linspace(0, CAM.width - 1, 13), np.linspace(0, CAM.height - 1, 9)
        )
        observations = np.stack((col, row), axis=-1)
        recovered = ideal_to_observed_pixels(observed_to_ideal_pixels(observations))
        assert_allclose(recovered, observations, rtol=0, atol=PROJECTION_TOL_PX)
        self.assertEqual(ideal_to_observed_pixels(np.empty((0, 2))).shape, (0, 2))

    def test_crop_retains_scale_and_translates_projection(self):
        clipped = self.camera.cropped(125, 75, 4200, 3800)
        self.assertEqual((clipped.width, clipped.height), (4200, 3800))
        self.assertEqual(clipped.parameters[:2], self.camera.parameters[:2])
        xyz = self.pose.world_to_camera(self.world)
        assert_allclose(
            project_pinhole(xyz, clipped),
            project_pinhole(xyz, self.camera) - [125, 75],
            rtol=0,
            atol=PROJECTION_TOL_PX,
        )

    def test_invalid_camera_inputs(self):
        for camera in (
            lambda: PinholeIntrinsics(0, 10, 3, 4, 5, 6),
            lambda: PinholeIntrinsics(10, 10, -3, 4, 5, 6),
            lambda: pinhole_from_calibration(replace(CAM, pixel_mm=0)),
            lambda: self.camera.cropped(-1, 0, 1, 1),
            lambda: self.camera.cropped(0, 0, self.camera.width + 1, 1),
            lambda: self.camera.cropped(0.5, 0, 2, 2),
            lambda: pose_from_orientation(np.zeros(3), np.diag([1, 1, -1])),
            lambda: pose_from_orientation(np.zeros((1, 3)), np.eye(3)),
            lambda: ColmapPose(np.eye(3), np.array([0, 0, np.inf])),
            lambda: matrix_from_quaternion_xyzw([0, 0, 0, 0]),
            lambda: ideal_pixels_to_colmap([1, 2, 3]),
            lambda: project_pinhole([np.nan, 1, 2], self.camera),
        ):
            with self.subTest(call=camera), self.assertRaises(ValueError):
                camera()

    def test_text_export_is_deterministic_and_readable(self):
        images = [
            KnownImage(4, "synthetic_4_ideal.png", 1, self.pose),
            KnownImage(2, "synthetic_2_ideal.png", 1, self.pose),
        ]
        with TemporaryDirectory() as directory:
            first = export_known_camera_model(
                Path(directory) / "first", {1: self.camera}, images
            )
            second = export_known_camera_model(
                Path(directory) / "second", {1: self.camera}, reversed(images)
            )
            self.assertEqual(
                export_known_camera_model(first, {1: self.camera}, images), first
            )
            for name in ("cameras.txt", "images.txt", "points3D.txt"):
                self.assertEqual(
                    (first / name).read_bytes(), (second / name).read_bytes()
                )
            line = (first / "cameras.txt").read_text().splitlines()[1].split()
            self.assertEqual(
                line[:4], ["1", "PINHOLE", str(CAM.width), str(CAM.height)]
            )
            assert_array_equal(np.array(line[4:], dtype=float), self.camera.parameters)
            entries = (first / "images.txt").read_text().splitlines()[2:]
            self.assertEqual(entries[1::2], ["", ""])
            self.assertEqual([row.split()[0] for row in entries[::2]], ["2", "4"])
            entry = entries[0].split()
            self.assertEqual(entry[-2:], ["1", images[1].name])
            qw, qx, qy, qz, tx, ty, tz = map(float, entry[1:8])
            pose = ColmapPose(
                matrix_from_quaternion_xyzw([qx, qy, qz, qw]), np.array([tx, ty, tz])
            )
            assert_allclose(
                pose.rotation, self.pose.rotation, rtol=0, atol=ROTATION_TOL
            )
            assert_allclose(pose.center, self.center, rtol=0, atol=CENTRE_TOL_M)
            self.assertTrue(
                all(
                    line.startswith("#")
                    for line in (first / "points3D.txt").read_text().splitlines()
                )
            )

    def test_export_rejects_inconsistent_ids_names_and_existing_model(self):
        image = KnownImage(1, "synthetic_ideal.png", 1, self.pose)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model"
            for images in (
                [image, image],
                [replace(image, camera_id=2)],
                [replace(image, name="../source.jpg")],
            ):
                with self.subTest(images=images), self.assertRaises(ValueError):
                    export_known_camera_model(path, {1: self.camera}, images)
            self.assertFalse(path.exists())
            export_known_camera_model(path, {1: self.camera}, [image])
            original = (path / "images.txt").read_bytes()
            with self.assertRaises(FileExistsError):
                export_known_camera_model(
                    path, {1: self.camera}, [replace(image, name="other.png")]
                )
            self.assertEqual((path / "images.txt").read_bytes(), original)

    def test_unavailable_conda_marks_external_probe_not_run(self):
        with TemporaryDirectory() as directory:
            settings = CondaSettings(executable=str(Path(directory) / "missing-conda"))
            result = run_pycolmap(settings, {"action": "audit"})
        self.assertEqual(result["status"], "not_run")
        self.assertIsNone(result["command"]["returncode"])


class PycolmapIntegrationTests(unittest.TestCase):
    def test_native_camera_pose_and_model_roundtrip(self):
        camera = pinhole_from_calibration()
        rotation = matrix_from_quaternion_xyzw([0.5, 0.5, 0.5, 0.5])
        translation = np.array([1000.125, -200.375, 300.625])
        pose = ColmapPose(rotation, translation)
        image = KnownImage(7, "synthetic_ideal.png", 3, pose)
        xyz = np.array([[2.0, 34.0, 8.0], [4.0, 10.0, -50.0], [300.0, -200.0, 160.0]])
        uv = project_pinhole(pose.world_to_camera(xyz), camera)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            model = export_known_camera_model(work / "known", {3: camera}, [image])
            report = run_pycolmap(
                CondaSettings(),
                dict(
                    action="geometry",
                    model_path=str(model),
                    samples={image.name: xyz.tolist()},
                    write_dirs={mode: str(work / mode) for mode in ("text", "binary")},
                    cameras=[
                        dict(
                            camera_id=3,
                            width=camera.width,
                            height=camera.height,
                            params=camera.parameters,
                        )
                    ],
                    images=[
                        dict(
                            image_id=7,
                            camera_id=3,
                            quaternion_xyzw=quaternion_xyzw(rotation).tolist(),
                            translation=translation.tolist(),
                            xyz=xyz.tolist(),
                            uv=uv.tolist(),
                        )
                    ],
                ),
            )
        if report["status"] == "not_run":
            self.skipTest(
                report.get("reason") or "Conda environment colmap-test is unavailable."
            )
        self.assertEqual(
            report["status"], "passed", report.get("reason") or report["command"]
        )
        actual = report["geometry"]["images"][0]
        self.assertTrue(
            actual["rejects_zero_depth"] and actual["rejects_negative_depth"]
        )
        self.assertEqual(report["rotation3d_quaternion_order"], "xyzw")
        assert_allclose(actual["center"], pose.center, rtol=0, atol=CENTRE_TOL_M)
        assert_allclose(actual["projection"], uv, rtol=0, atol=PROJECTION_TOL_PX)
        assert_allclose(
            actual["world_rays"], pose.world_rays(uv, camera), rtol=0, atol=RAY_TOL
        )
        for mode, model in report["models"].items():
            with self.subTest(mode=mode):
                restored = model["images"][0]
                self.assertEqual(
                    (restored["image_id"], restored["camera_id"], restored["name"]),
                    (7, 3, image.name),
                )
                self.assertEqual(model["num_frames"], 1)
                self.assertEqual(model["num_rigs"], 1)
                self.assertEqual(model["num_points3D"], 0)
                self.assertEqual(model["num_observations"], 0)
                self.assertEqual(
                    (model["cameras"][0]["width"], model["cameras"][0]["height"]),
                    (CAM.width, CAM.height),
                )
                assert_allclose(
                    restored["rotation"], rotation, rtol=0, atol=ROTATION_TOL
                )
                assert_allclose(
                    restored["translation"], translation, rtol=0, atol=CENTRE_TOL_M
                )
                assert_allclose(
                    restored["image_projection_center"],
                    pose.center,
                    rtol=0,
                    atol=CENTRE_TOL_M,
                )
                assert_allclose(
                    restored["projection"], uv, rtol=0, atol=PROJECTION_TOL_PX
                )
                assert_allclose(
                    model["cameras"][0]["params"], camera.parameters, rtol=0, atol=1e-9
                )


if __name__ == "__main__":
    unittest.main()
