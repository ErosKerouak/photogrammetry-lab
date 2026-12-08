"""Geometry, publication and isolated PyCOLMAP integration tests for 08D."""

import ast
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import shapely
from PIL import Image

from photogrammetry_lab.camera_colmap import ColmapPose, KnownImage, PinholeIntrinsics, project_pinhole
from photogrammetry_lab.preparacao_imagens import MANIFEST as PREPARATION_MANIFEST, PREPARATION, PreparationSettings
from photogrammetry_lab.reconstrucao_sfm import (
    STAGES, SparsePhoto, SparseRun, SparseSettings, _current_preparation_manifest,
    _export_seed, _file_record, _products, _reprojection_diagnostics, _run_worker, _samples, _write_json,
    configuration_inventory, essential_matrix, fundamental_matrix, inspect_pycolmap, intersection_angles_deg,
    load_sparse_plan, relative_pose, reprojection_residuals, run_synthetic, sampson_squared, spatial_coverage,
    verify_epipolar, verify_preparation,
)
from photogrammetry_lab.sfm_environment import CondaSettings


class GeometryTests(unittest.TestCase):
    def setUp(self):
        theta = 0.12
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        self.first = ColmapPose(np.eye(3), np.array([-1., .5, -.2]))
        self.second = ColmapPose(rotation, np.array([-2., .25, 0.]))
        self.xyz = np.array([[2., 1., 5.], [2.5, .7, 6.], [4., 1.5, 8.]])
        self.k1 = PinholeIntrinsics(450, 300, 640., 615., -32., 105.)
        self.k2 = PinholeIntrinsics(440, 330, 601., 623., 68., 47.)

    def test_relative_transform_essential_and_fundamental(self):
        transform = relative_pose(self.first, self.second)
        np.testing.assert_allclose(transform.world_to_camera(self.first.world_to_camera(self.xyz)),
                                   self.second.world_to_camera(self.xyz), atol=1e-12, rtol=0)
        e = essential_matrix(transform)
        singular = np.linalg.svd(e, compute_uv=False)
        np.testing.assert_allclose(singular, [np.linalg.norm(transform.translation)] * 2 + [0.], atol=1e-12)
        q1, q2 = (pose.world_to_camera(self.xyz) for pose in (self.first, self.second))
        np.testing.assert_allclose(np.einsum("ni,ij,nj->n", q2, e, q1), 0., atol=1e-12)
        f = fundamental_matrix(e, self.k1, self.k2)
        np.testing.assert_allclose(self.k2.matrix.T @ f @ self.k1.matrix, e, atol=1e-12)
        uv1, uv2 = project_pinhole(q1, self.k1), project_pinhole(q2, self.k2)
        np.testing.assert_allclose(sampson_squared(f, uv1, uv2), 0, atol=1e-22)

    def test_sampson_scale_and_invalid_correspondences(self):
        f = np.array([[0., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        a, b = [[7, 12], [np.nan, 10], [9, 10]], [[18, 16], [6, 1], [9, 10]]
        np.testing.assert_allclose(sampson_squared(f, a, b), [8., np.nan, 0.])
        np.testing.assert_allclose(sampson_squared(f * 1e-180, a, b), [8., np.nan, 0.])
        self.assertTrue(np.isnan(sampson_squared(np.zeros((3, 3)), a, b)).all())
        self.assertTrue(np.isnan(sampson_squared(np.diag([1., 0., 0.]), [[0, 7]], [[0, 8]])).all())

    def test_epipolar_filter_needs_ransac_and_known_poses(self):
        camera = PinholeIntrinsics(100, 100, 110, 100, 50, 50)
        photos = tuple(
            SparsePhoto(str(i), KnownImage(i, f"{i}.png", i, ColmapPose(np.eye(3), np.array([-i, 0., 0.]))),
                        camera, Path("image"), Path("mask"), "", "", 1.)
            for i in (1, 2)
        )
        table = pd.DataFrame([
            [1, 2, 0, 0, 46, 25, 13, 25, 1],
            [1, 2, 1, 1, 46, 25, 13, 30, 1],
            [1, 2, 2, 2, 46, 25, 13, 25, 0],
            [1, 2, 3, 3, 46, 25, -1, 25, 1],
        ], columns=["image_id1", "image_id2", "index1", "index2", "u1_px", "v1_px",
                    "u2_px", "v2_px", "ransac_inlier"])
        rows, _, summary = verify_epipolar(table, photos, 2.)
        np.testing.assert_array_equal(rows.accepted, [1, 0, 0, 0])
        self.assertEqual(summary.invalid_sampson.iloc[0], 1)
        self.assertEqual(summary.known_compatible.iloc[0], 2)
        self.assertEqual(summary.accepted_at_4px.iloc[0], 2)

    def test_reprojection_depth_and_acute_intersection_angles(self):
        uv = project_pinhole(self.first.world_to_camera(self.xyz), self.k1)
        residual, depth = reprojection_residuals(self.first, self.k1, self.xyz, uv + (2, -1))
        np.testing.assert_allclose(residual, np.tile([-2, 1], (3, 1)))
        self.assertTrue((depth > 0).all())
        invalid, depth = reprojection_residuals(self.first, self.k1, [[1, 0, -2]], [[0, 0]])
        self.assertLess(depth[0], 0)
        self.assertTrue(np.isnan(invalid).all())
        np.testing.assert_allclose(intersection_angles_deg([[1, 1, 0], [1, 0, 0]],
                                                           np.zeros(3), np.array([2., 0, 0])), [90., 0.])
        self.assertTrue(np.isnan(intersection_angles_deg([[0, 0, 0]], np.zeros(3), np.ones(3))).all())

    def test_reprojection_validation_rejects_duplicate_and_nonpositive_depth(self):
        camera = self.k1
        photo = SparsePhoto("A", KnownImage(1, "a.png", 1, self.first), camera, Path("a"), Path("m"), "", "", 1.)
        second = replace(photo, label="B", known=KnownImage(2, "b.png", 2, self.second))
        points = pd.DataFrame([[1, 1., 1., -5., 0.]], columns=["point_id", "x_m", "y_m", "z_m", "colmap_mean_error_px"])
        observations = pd.DataFrame([[1, 1, 0, 50., 50.], [1, 2, 0, 50., 50.]],
                                    columns=["point_id", "image_id", "point2d_idx", "u_px", "v_px"])
        photos, settings = (photo, second), SparseSettings()
        with self.assertRaisesRegex(ValueError, "profundidade"):
            _reprojection_diagnostics(points, observations, photos, settings)
        with self.assertRaisesRegex(ValueError, "duplicadas"):
            _reprojection_diagnostics(points, pd.concat([observations, observations]), photos, settings)

    def test_coverage_does_not_count_an_outside_point_as_main_occupation(self):
        plan = SimpleNamespace(
            references=pd.DataFrame(columns=["building_id", "vertex_id"]),
            vertices=pd.DataFrame(columns=["building_id", "vertex_id", "ordem"]),
            region=shapely.box(0, 0, 2, 2), context=shapely.box(0, 0, 5, 5),
            settings=PreparationSettings(),
        )
        points = pd.DataFrame({"x_m": [3.], "y_m": [3.], "z_m": [25.]})
        coverage, grid, _, _ = spatial_coverage(points, plan, 5.)
        self.assertEqual(grid.loc[grid.in_main, "main_points"].sum(), 0)
        self.assertEqual(grid.loc[grid.in_context, "context_points"].sum(), 1)
        self.assertEqual(coverage.set_index("region").points["planning_height_range"], 0)


class PreparationContractTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("code", "data", "paper"):
            (self.root / name).mkdir()
        self.composition = [
            dict(experiment_id="C01", configuration_id="K02_001", images=["I_1", "I_2"]),
            dict(experiment_id="C02", configuration_id="K03_001", images=["I_5", "I_6", "I_7"]),
        ]
        self.plan = SimpleNamespace(
            root=self.root, photos={}, settings=PreparationSettings(), upstream={"plan_07c": "fixture"},
            configurations=self.composition, input_hashes={"code/08c-preparacao_imagens.ipynb": "current notebook"},
        )
        self.path = self.make_publication("a" * 32, approved=True)

    def make_publication(self, identifier, *, approved):
        directory = self.root / PREPARATION / "full" / identifier
        for name in ("images", "masks"):
            (directory / name).mkdir(parents=True)
        expected, rasters, rows = [], {}, []
        for i in range(1, 9):
            label = f"I_{i}"
            name = f"synthetic_{i}.png"
            camera = PinholeIntrinsics(20, 15, 62., 60., -4., 6.)
            pose = ColmapPose(np.eye(3), np.array([-i, 0., 0.]))
            known = KnownImage(i, name, i, pose)
            pixels, mask = (directory / place / name for place in ("images", "masks"))
            Image.new("RGB", (20, 15), (0, 0, 0)).save(pixels)
            Image.new("L", (20, 15), 255).save(mask)
            self.plan.photos[label] = SimpleNamespace(
                image_id=i, filename=name, pose=pose, mode="RGB",
                source_sha256="original", intrinsics=camera,
            )
            expected.append(SparsePhoto(label, known, camera, pixels, mask, "", "", 1.))
            rasters[label] = dict(mask_stats=dict(total_pixels=300, valid_pixels=300, invalid_pixels=0, valid_fraction=1.))
            rows.append(dict(
                image=label, image_id=i, camera_id=i, ideal_filename=name, original_sha256="original", channels="RGB",
                raster_prepared=True, image_path=f"images/{name}", mask_path=f"masks/{name}",
            ))
        pd.DataFrame(rows).to_csv(directory / "08c_image_mapping.csv", index=False)
        _export_seed(directory / "camera_model", expected)
        path = directory / PREPARATION_MANIFEST
        _write_json(path, dict(
            schema=1, run_id=identifier, mode="full", run_path=directory.relative_to(self.root).as_posix(),
            request_id="a" * 64, upstream=self.plan.upstream, settings={"context_buffer_m": 10},
            configurations=self.composition, rasters=rasters, products=_products(directory),
            input_sha256={"code/08c-preparacao_imagens.ipynb": "publication notebook"},
            method=dict(world_coordinates="cartesian local, metres", resolution_scale=1, mask_values={"valid": 255, "invalid": 0}),
            summary=dict(prepared_images=8, confirmed_observations=12, confirmed_mask_valid=12,
                         mask_invalid_pixels_in_main=0, visual_approval_recorded=approved, inputs_ready_for_08d=approved),
            validation=dict(numerical_projection="passed",
                            pycolmap=dict(status="passed", points3D=0, verified_images=8)),
        ))
        return path

    def test_verified_inventory_and_configuration_isolation(self):
        with patch("photogrammetry_lab.reconstrucao_sfm.plan_preparation", return_value=self.plan):
            a = load_sparse_plan(self.root, "C01")
            b = load_sparse_plan(self.root, "C02")
        self.assertTrue(a.ready)
        self.assertFalse(a.notebook_hash_matches)
        self.assertEqual(list(configuration_inventory(a).image_id), [1, 2])
        self.assertEqual(list(configuration_inventory(b).image_id), [5, 6, 7])

    def test_latest_unapproved_blocks_even_if_an_older_run_was_approved(self):
        latest = self.make_publication("b" * 32, approved=False)
        os.utime(self.path, (1, 1))
        staging = latest.parent.parent / ".staging-test"
        staging.mkdir()
        (staging / PREPARATION_MANIFEST).write_text("{}", encoding="utf-8")
        self.assertEqual(_current_preparation_manifest(self.root), latest)
        with patch("photogrammetry_lab.reconstrucao_sfm.plan_preparation", return_value=self.plan):
            plan = load_sparse_plan(self.root)
        self.assertFalse(plan.ready)
        with self.assertRaisesRegex(ValueError, "aprovação visual"):
            SparseRun(plan)

    def test_manifest_detects_tampered_product_and_identity(self):
        verify_preparation(self.root, self.path)
        damaged = self.path.parent / "images/synthetic_1.png"
        damaged.write_bytes(bytes(damaged.stat().st_size))
        with self.assertRaisesRegex(ValueError, "Produto ausente, alterado"):
            verify_preparation(self.root, self.path)
        manifest = json.loads(self.path.read_text())
        _write_json(self.path, {**manifest, "run_id": "b" * 32})
        with self.assertRaisesRegex(ValueError, "Identidade"):
            verify_preparation(self.root, self.path)

    def test_rechecks_mask_semantics_and_membership(self):
        mask_path = self.path.parent / "masks/synthetic_1.png"
        Image.new("L", (20, 15), 0).save(mask_path)
        manifest = json.loads(self.path.read_text())
        manifest["products"]["masks/synthetic_1.png"] = _file_record(mask_path)
        _write_json(self.path, manifest)
        with patch("photogrammetry_lab.reconstrucao_sfm.plan_preparation", return_value=self.plan):
            with self.assertRaisesRegex(ValueError, "contagens de validade"):
                load_sparse_plan(self.root)
            manifest["configurations"][0]["images"] = ["I_1", "I_7"]
            _write_json(self.path, manifest)
            with self.assertRaisesRegex(ValueError, "diverge do plano"):
                load_sparse_plan(self.root)


class InfrastructureTests(unittest.TestCase):
    def test_checkpoint_dependencies_compatibility_and_namespace(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)

            def make_run(experiment, settings):
                run = SparseRun.__new__(SparseRun)
                run.plan = SimpleNamespace(configuration={"experiment_id": experiment}, manifest_sha256="08c")
                run.base = base / experiment
                run.settings = settings
                run.api = {"backend_sha256": "backend", "versions": {"pycolmap": "4.2.1"}}
                run.versions, run.source_hashes, run.completed = {}, {}, {}
                run.inventory = pd.DataFrame({"image_id": [4, 8]})

                def build(stage, work, options):
                    _write_json(work / "output.json", {"stage": stage, "options": options})
                    return {"complete": True}

                run._build = build
                return run

            original = make_run("C01", SparseSettings())
            for stage in STAGES:
                self.assertFalse(original.execute(stage).reused)
            identical = make_run("C01", SparseSettings())
            self.assertTrue(all(identical.execute(stage).reused for stage in STAGES))
            changed_angle = make_run("C01", SparseSettings(min_angle_deg=2.))
            self.assertEqual([changed_angle.execute(s).reused for s in STAGES], [True] * 4 + [False] * 2)
            changed_sift = make_run("C01", SparseSettings(max_features=4000))
            self.assertEqual([changed_sift.execute(s).reused for s in STAGES], [True] + [False] * 5)
            other = make_run("C02", SparseSettings())
            self.assertTrue(all(not other.execute(stage).reused for stage in STAGES))
            (original.completed["features"].directory / "output.json").write_text("corrupted", encoding="utf-8")
            self.assertFalse(original.execute("features").reused)
            self.assertTrue(list((base / "C01/.failures/features-invalid-cache").iterdir()))

    def test_worker_errors_and_missing_environment(self):
        self.assertEqual(inspect_pycolmap(CondaSettings(executable="/nopath/conda"))["status"], "not_run")
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            executable = directory / "fake-conda"
            executable.write_text("#!/bin/sh\nprintf 'invalid camera\\n' >&2\nexit 13\n", encoding="utf-8")
            executable.chmod(0o755)
            settings = CondaSettings(executable=str(executable))
            with self.assertRaisesRegex(RuntimeError, "código 13.*invalid camera"):
                _run_worker(directory, "prepare", {}, settings, 3.)
            failure = json.loads((directory / "logs/prepare.command.json").read_text())
            self.assertEqual(failure["returncode"], 13)
            executable.write_text("#!/bin/sh\nsleep 20\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Tempo limite"):
                _run_worker(directory, "prepare", {}, settings, .1)
            timeout = json.loads((directory / "logs/prepare.command.json").read_text())
            self.assertEqual(timeout["returncode"], -9)

    def test_approval_is_bound_to_verified_products(self):
        run = SparseRun.__new__(SparseRun)
        run.completed = {}
        with self.assertRaisesRegex(ValueError, "validação numérica"):
            run.publish()
        run.completed["validate"] = SimpleNamespace(record={"key": "validation", "products": {"cloud": {}}})
        with self.assertRaisesRegex(ValueError, "identificador de aprovação"):
            run.publish(approved_review_id="another-review")

    def test_notebook_is_definition_free_and_passes_researcher_approval_to_publication(self):
        path = Path(__file__).resolve().parents[1] / "code/08d-reconstrucao_esparsa.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
        tree = ast.parse(code)
        self.assertFalse(any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in ast.walk(tree)))
        self.assertIn("run.publish(approved_review_id=APPROVED_REVIEW_ID)", code)


class PyCOLMAPIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conda = CondaSettings()
        cls.api = inspect_pycolmap(cls.conda)
        if cls.api["status"] == "not_run":
            raise unittest.SkipTest(cls.api["reason"])
        if cls.api["status"] != "passed":
            raise RuntimeError(f"Auditoria PyCOLMAP falhou: {cls.api}")

    def test_two_view_export_with_centered_and_external_principal_points(self):
        with TemporaryDirectory() as temporary:
            report = run_synthetic(self.conda, destination=temporary, api=self.api)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["centered"]["method"], "triangulate_points")
            outside = report["outside"]
            self.assertEqual(outside["method"], "estimate_triangulation")
            self.assertEqual(outside["native_control_points"], 0)
            self.assertTrue(all(c["principal_point_outside"] and c["focal_ratios_accepted"]
                                for c in outside["camera_heuristics"]))
            for case in ("centered", "outside"):
                result = report[case]
                self.assertEqual(result["points"], 50)
                self.assertEqual(result["observations"], 100)
                self.assertEqual(result["geometry_matches"], 50)
                self.assertLess(result["max_xyz_error_m"], 1.e-5)
                self.assertLess(result["cameras"]["projection_px"], 1.e-6)
                self.assertEqual([i["image_id"] for i in result["database_identities"]], [4, 8])
                self.assertTrue((Path(temporary) / case / "sparse_model/points3D.bin").is_file())
            self.assertEqual(outside["solver"]["num_parameters_reduced"], 150)

    def test_masked_extraction_preserves_ids_and_pinhole_before_matching(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "images").mkdir()
            noise = np.random.default_rng(123).integers(0, 256, size=(192, 256), dtype=np.uint8)
            mask = np.full_like(noise, 255)
            mask[:, :128] = 0
            Image.fromarray(mask).save(root / "mask.png")
            photos = []
            for i, pixels in ((4, noise), (8, np.roll(noise, 6, axis=1))):
                name = f"synthetic_{i}.png"
                raster = root / "images" / name
                Image.fromarray(pixels).save(raster)
                camera = PinholeIntrinsics(256, 192, 280 + i, 265., 70., 110.)
                pose = ColmapPose(np.eye(3), np.array([-i / 5, 0., 0.]))
                photos.append(SparsePhoto(name, KnownImage(i, name, i, pose), camera,
                                          raster, root / "mask.png", "", "", .5))
            _export_seed(root / "known_model", photos)
            prepared = _run_worker(root, "prepare", {"samples": _samples(photos)}, self.conda, 90)
            self.assertEqual([row["frame_id"] for row in prepared["identities"]], [4, 8])
            opts = dict(
                threads=2, max_image_size=5000, max_features=2048, images="images",
                photos={p.known.name: dict(mask="mask.png", all_valid=False) for p in photos},
            )
            extracted = _run_worker(root, "features", opts, self.conda, 90)
            for row in extracted["photos"]:
                self.assertEqual(row["mask"], "applied")
                self.assertEqual(row["features"], row["descriptors"])
                self.assertGreater(row["features"], 0)
                csv = pd.read_csv(root / f"keypoints_{row['image_id']}.csv")
                self.assertGreaterEqual(float(csv.u_px.min()), 128.)
            matched = _run_worker(root, "matches", dict(threads=2, seed=0, max_ratio=.8, max_distance=.7), self.conda, 90)
            self.assertEqual(len(matched["pairs"]), 1)
            self.assertGreater(matched["pairs"][0]["descriptor_matches"], 0)


if __name__ == "__main__":
    unittest.main()
