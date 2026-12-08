"""Synthetic checks for 08C without published plans, originals or external tools."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import box

from photogrammetry_lab.camera_colmap import (
    pinhole_from_calibration,
    pose_from_orientation,
    project_pinhole,
    quaternion_wxyz,
)
from photogrammetry_lab.fotogrametria import Camera, orientation
from photogrammetry_lab.paths import module_path
from photogrammetry_lab.preparacao_imagens import (
    MANIFEST,
    PILOT,
    Crop,
    PhotoPlan,
    PreparationPlan,
    PreparationSettings,
    _photo_cache_key,
    map_ideal_pixels,
    plan_crop,
    project_volume,
    projection_diagnostics,
    remap_crop,
    run_preparation,
)
from photogrammetry_lab.reconstrucao_telhados import XYZ, file_hash

CAMERA = Camera(width=17, height=13, pixel_mm=0.5, f_mm=6, xp_mm=0.09,
                yp_mm=-0.11, k1=0, k2=0, k3=0, p1=0, p2=0)
SECOND = "I_TEST"
EXTERIOR = pd.DataFrame(
    [[0., 0., 12., 0., 0., 0.], [1., -.2, 10., .08, -.03, .12]],
    index=[PILOT, SECOND], columns=["X0", "Y0", "Z0", "omega", "phi", "kappa"],
)


class GeometricTests(unittest.TestCase):
    def test_half_open_crop_rounding_and_clipping(self):
        points = [[1.32, -1.3], [7., 4.99], [2.4, 2.9]]
        requested, crop = plan_crop(points, width=8, height=6, margin=1)
        self.assertEqual(requested, Crop(0, -3, 9, 6))
        self.assertEqual(crop, Crop(0, 0, 8, 6))
        self.assertEqual(plan_crop([[3., 2.]], 8, 6, 0)[1], Crop(3, 2, 4, 3))
        with self.assertRaisesRegex(ValueError, "não intersecta"):
            plan_crop([[25., 31.]], 8, 6, 1)
        with self.assertRaisesRegex(ValueError, "finitas"):
            plan_crop([[np.nan, 2.]], 8, 6, 1)

    def test_volume_extremes_enclose_projections_between_caps(self):
        pose = pose_from_orientation(*orientation(EXTERIOR, SECOND))
        region = box(-2, -1, 3, 2)
        volume = project_volume(region, (0, 3), EXTERIOR, SECOND, pose, CAMERA)
        camera = pinhole_from_calibration(CAMERA)
        xyz = np.array([(x, y, z) for x in (-2, 0, 3) for y in (-1, 0.5, 2) for z in (0, 1.5, 3)])
        pixels = project_pinhole(pose.world_to_camera(xyz), camera)
        self.assertGreater(volume.min_depth_m, 0)
        np.testing.assert_allclose(volume.min_depth_m, pose.world_to_camera(xyz)[:, 2].min())
        self.assertTrue((pixels >= volume.uv.min(axis=0) - 1e-12).all())
        self.assertTrue((pixels <= volume.uv.max(axis=0) + 1e-12).all())
        np.testing.assert_allclose(volume.silhouette.bounds, (*volume.uv.min(axis=0), *volume.uv.max(axis=0)))
        with self.assertRaisesRegex(ValueError, "atrás da câmera"):
            project_volume(region, (0, 12), EXTERIOR, SECOND, pose, CAMERA)

    def test_cropping_translates_principal_point_at_constant_scale(self):
        full = pinhole_from_calibration(CAMERA)
        crop = full.cropped(3, 4, 11, 9)
        self.assertEqual((crop.width, crop.height), (11, 9))
        self.assertEqual(crop.parameters, (full.fx, full.fy, full.cx - 3, full.cy - 4))


class RemapTests(unittest.TestCase):
    def setUp(self):
        row, col = np.indices((CAMERA.height, CAMERA.width))
        self.gray = (3 * col + 9 * row).astype(np.uint8)
        self.rgb = np.stack((self.gray, 255 - self.gray, self.gray // 2), axis=-1)

    def test_zero_brown_identity_and_black_pixel_validity(self):
        crop = Crop(0, 0, CAMERA.width, CAMERA.height)
        ideal, mask, stats = remap_crop(self.gray, crop, CAMERA, 5)
        np.testing.assert_array_equal(ideal, self.gray)
        self.assertEqual(ideal[0, 0], 0)
        np.testing.assert_array_equal(mask, np.full(mask.shape, 255))
        self.assertEqual(stats["invalid_pixels"], 0)

    def test_bilinear_ramp_at_known_fractional_observation(self):
        # With xp=0 and k1 as chosen, observed x=1.8 mm has ideal x=2 mm.
        # For this sensor the corresponding columns are 11.6 and 12, with y=0.
        coefficient = (1.8 - 2.) / 1.8**3
        camera = replace(CAMERA, xp_mm=0., yp_mm=0., k1=coefficient)
        ideal, mask, stats = remap_crop(self.gray, Crop(12, 6, 13, 7), camera, 1)
        self.assertEqual(ideal[0, 0], 89)  # round(3 * 11.6 + 9 * 6) = 89
        self.assertEqual(mask[0, 0], 255)
        self.assertLess(stats["max_finite_brown_cycle_px"], 1e-6)

    def test_blocks_match_single_block_with_brown_distortion(self):
        camera = replace(CAMERA, k1=-0.001, p1=0.00005)
        crop = Crop(1, 1, 16, 12)
        whole = remap_crop(self.rgb, crop, camera, crop.height)
        blocks = remap_crop(self.rgb, crop, camera, 3)
        for a, b in zip(whole[:2], blocks[:2]):
            np.testing.assert_array_equal(a, b)
        first, second = (result[2] for result in (whole, blocks))
        self.assertAlmostEqual(first.pop("max_finite_brown_cycle_px"), second.pop("max_finite_brown_cycle_px"),
                               delta=1e-10)
        self.assertEqual(first, second)

    def test_nonfinite_outside_and_missing_interpolation_support(self):
        uv = [[0., 0.], [-0.25, 2.], [-0.6, 2.], [np.inf, 2.], [CAMERA.width - 1, CAMERA.height - 1]]
        result = map_ideal_pixels(uv, CAMERA)
        self.assertEqual(result.observed.dtype, np.float64)
        np.testing.assert_array_equal(result.valid, [True, False, False, False, True])
        np.testing.assert_array_equal(result.nonfinite, [False, False, False, True, False])
        np.testing.assert_array_equal(result.outside_sensor, [False, False, True, False, False])
        np.testing.assert_array_equal(result.unsupported, [False, True, False, False, False])

    def test_failed_brown_cycle_does_not_require_an_intensity_test(self):
        def inverse_with_bad_pixel(uv, camera):
            warnings.warn("Distorção direta: não convergiu", RuntimeWarning)
            observed = uv.copy()
            observed[0, 0, 0] += 0.2
            return observed

        with patch("photogrammetry_lab.preparacao_imagens.ideal_to_observed_pixels",
                   side_effect=inverse_with_bad_pixel):
            image, mask, stats = remap_crop(self.gray, Crop(7, 5, 9, 6), CAMERA, 1)
        np.testing.assert_array_equal(mask, [[0, 255]])
        self.assertEqual(image[0, 0], 0)
        self.assertEqual(stats["brown_unconverged"], 1)
        self.assertEqual(stats["brown_warning_blocks"], 1)
        self.assertEqual(stats["nonfinite"], 0)

    def test_mask_counts_invalid_pixels_inside_regions_independently(self):
        camera = replace(CAMERA, k1=0.0008, xp_mm=0., yp_mm=0.)
        crop = Crop(0, 5, 7, 8)
        regions = {"main": box(2, 5, 7, 8), "context": box(0, 5, 7, 8)}
        _, mask, stats = remap_crop(self.gray, crop, camera, 1, regions)
        self.assertGreater(stats["unsupported"], 0)
        self.assertEqual(stats["main_pixels"], 15)
        self.assertEqual(stats["main_invalid_pixels"], int((mask[:, 2:] == 0).sum()))
        self.assertEqual(stats["context_invalid_pixels"], int((mask == 0).sum()))


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.method = {"png_compress_level": 3}
        self.probe = self.enterContext(patch(
            "photogrammetry_lab.preparacao_imagens.run_pycolmap",
            return_value={"status": "not_run", "reason": "test fixture", "command": {}},
        ))
        self.region = box(-2., -1., 2., 1.)
        for module in ("preparacao_imagens", "fotogrametria", "camera_colmap"):
            path = self.root / module_path(module)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(module)
        row, col = np.indices((CAMERA.height, CAMERA.width), dtype=np.uint8)
        self.originals = {PILOT: np.stack((col, row, col + row), axis=-1), SECOND: col * 2 + row}
        exif = Image.Exif()
        exif[274] = 6
        for name, pixels in self.originals.items():
            Image.fromarray(pixels).save(self.root / f"{name}.png", exif=exif)

    def plan(self, settings=None):
        settings = settings or PreparationSettings(z_min_m=0, z_max_m=1, pixel_margin=1, context_buffer_m=1)
        context = self.region.buffer(settings.context_buffer_m)
        photos, inputs, obs = {}, {}, []
        for module in ("preparacao_imagens", "fotogrametria", "camera_colmap"):
            path = module_path(module)
            inputs[path] = file_hash(self.root / path)
        full = pinhole_from_calibration(CAMERA)
        for image_id, (name, pixels) in enumerate(self.originals.items(), 1):
            pose = pose_from_orientation(*orientation(EXTERIOR, name))
            z = (settings.z_min_m, settings.z_max_m)
            main, expanded = (project_volume(g, z, EXTERIOR, name, pose, CAMERA) for g in (self.region, context))
            requested, crop = plan_crop(expanded.uv, CAMERA.width, CAMERA.height, settings.pixel_margin)
            intrinsics = full.cropped(crop.u0, crop.v0, crop.width, crop.height)
            source = self.root / f"{name}.png"
            digest = file_hash(source)
            inputs[source.name] = digest
            key = _photo_cache_key(digest, CAMERA, settings, crop, intrinsics, self.region,
                                   context, pose, self.method, {}, inputs)
            photos[name] = PhotoPlan(name, source, image_id, f"{name}_ideal.png", pose, requested, crop,
                                     intrinsics, main, expanded, "RGB" if pixels.ndim == 3 else "L", digest, key)
            obs.append(dict(image=name, building_id="E01", vertex_id="V01", status="medido",
                            col_obs=8., row_obs=6.))
        return PreparationPlan(
            self.root, settings, CAMERA, EXTERIOR, self.region, context, self.region.area,
            photos, (dict(experiment_id="C01", configuration_id="K02_001", images=(PILOT, SECOND)),),
            pd.DataFrame([dict(building_id="E01", vertex_id="V01")]), pd.DataFrame(obs),
            pd.DataFrame([["E01", "V01", 0., 0., .5]], columns=["building_id", "vertex_id", *XYZ]),
            pd.DataFrame(columns=["image", "point_id", "col_obs", "row_obs"]), inputs, {}, self.method, {}, 0.,
        )

    def test_exported_png_orientation_channels_intrinsics_and_fixed_poses(self):
        plan = self.plan()
        result = run_preparation(plan, mode="full", figures=False)
        self.assertEqual(self.probe.call_count, 1)
        for name, photo in plan.photos.items():
            with Image.open(result / "images" / photo.filename) as raster:
                self.assertEqual(raster.size, (photo.crop.width, photo.crop.height))
                self.assertEqual(raster.mode, photo.mode)
                self.assertNotIn(274, raster.getexif())
                c = photo.crop
                np.testing.assert_array_equal(raster, self.originals[name][c.v0:c.v1, c.u0:c.u1])
            with Image.open(result / "masks" / photo.filename) as raster:
                self.assertEqual(raster.mode, "L")
                np.testing.assert_array_equal(raster, 255)
        model = result / "camera_model"
        records = [row.split() for row in (model / "cameras.txt").read_text().splitlines() if not row.startswith("#")]
        self.assertEqual(len(records), 2)
        self.assertNotEqual(records[0][2:], records[1][2:])
        poses = [row.split() for row in (model / "images.txt").read_text().splitlines() if row and not row.startswith("#")]
        for camera, pose, photo in zip(records, poses, plan.photos.values(), strict=True):
            self.assertEqual(camera[:4], [str(photo.image_id), "PINHOLE", str(photo.crop.width), str(photo.crop.height)])
            np.testing.assert_array_equal(np.asarray(camera[4:], float), photo.intrinsics.parameters)
            self.assertEqual((pose[0], pose[8:]), (str(photo.image_id), [str(photo.image_id), photo.filename]))
            np.testing.assert_allclose(np.asarray(pose[1:5], float), quaternion_wxyz(photo.pose.rotation))
            np.testing.assert_array_equal(np.asarray(pose[5:8], float), photo.pose.translation)
        self.assertTrue(all(row.startswith("#") for row in (model / "points3D.txt").read_text().splitlines()))

    def test_reuse_across_modes_and_reject_corrupt_pair(self):
        plan = self.plan()
        first = run_preparation(plan, figures=False)
        full = run_preparation(plan, mode="full", figures=False)
        manifest = json.loads((full / MANIFEST).read_text())
        self.assertEqual(manifest["rasters"][PILOT]["reused_from"], first.name)
        self.assertIsNone(manifest["rasters"][SECOND]["reused_from"])
        filename = plan.photos[PILOT].filename
        self.assertEqual(file_hash(first / "images" / filename), file_hash(full / "images" / filename))
        (first / "masks" / filename).write_bytes(b"truncated")
        (full / "images" / filename).write_bytes(b"corrupt")
        second = run_preparation(plan, figures=False)
        new = json.loads((second / MANIFEST).read_text())
        self.assertIsNone(new["rasters"][PILOT]["reused_from"])
        self.assertEqual(file_hash(second / "masks" / filename), manifest["products"][f"masks/{filename}"]["sha256"])
        self.assertEqual((first / "masks" / filename).read_bytes(), b"truncated")

    def test_changing_crop_parameters_or_source_bytes_invalidates_cache(self):
        plan = self.plan()
        original = run_preparation(plan, figures=False)
        revised = self.plan(replace(plan.settings, pixel_margin=2))
        self.assertNotEqual(plan.photos[PILOT].cache_key, revised.photos[PILOT].cache_key)
        manifest = json.loads((run_preparation(revised, figures=False) / MANIFEST).read_text())
        self.assertIsNone(manifest["rasters"][PILOT]["reused_from"])
        Image.fromarray(self.originals[PILOT] + 1).save(plan.photos[PILOT].source)
        new_source = self.plan()
        self.assertNotEqual(plan.photos[PILOT].cache_key, new_source.photos[PILOT].cache_key)
        self.assertTrue((original / MANIFEST).is_file())

    def test_export_without_rasters_in_plan_mode(self):
        plan = self.plan()
        result = run_preparation(plan, mode="plan", figures=False)
        self.probe.assert_not_called()
        self.assertEqual(list((result / "images").iterdir()), [])
        manifest = json.loads((result / MANIFEST).read_text())
        self.assertEqual(manifest["summary"]["prepared_images"], 0)
        self.assertIsNone(manifest["summary"]["mask_valid_fraction"])
        self.assertTrue(pd.read_csv(result / "08c_coverage_diagnostics.csv").mask_valid.isna().all())

    def test_incompatible_backend_readback_leaves_previous_publication_intact(self):
        plan = self.plan()
        previous = run_preparation(plan, figures=False)
        photo = plan.photos[PILOT]
        _, samples = projection_diagnostics(plan)
        pinned = photo.intrinsics
        pose = photo.pose
        model = dict(
            num_reg_images=1, num_points3D=0, num_observations=0,
            images=[dict(
                image_id=photo.image_id, name=photo.filename, camera_id=photo.image_id,
                num_points2D=0, rotation=pose.rotation.tolist(), translation=pose.translation.tolist(),
                center=pose.center.tolist(), image_projection_center=pose.center.tolist(),
                projection=samples[photo.filename]["uv"].tolist(),
            )],
            cameras=[dict(
                camera_id=photo.image_id, model="PINHOLE", width=pinned.width, height=pinned.height,
                params=list(pinned.parameters),
            )],
        )
        self.probe.return_value = dict(status="passed", versions={}, models=dict(input=model))
        verified = run_preparation(plan, figures=False)
        checked = json.loads((verified / MANIFEST).read_text())
        self.assertEqual(checked["validation"]["pycolmap"]["verified_images"], 1)
        model["cameras"][0]["params"][2] += .01
        with self.assertRaisesRegex(ValueError, "discrepância"):
            run_preparation(plan, figures=False)
        self.assertCountEqual(previous.parent.iterdir(), [previous, verified])


if __name__ == "__main__":
    unittest.main()
