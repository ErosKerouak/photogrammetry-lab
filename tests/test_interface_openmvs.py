"""Independent 08E contracts and OpenMVS/PyCOLMAP integration controls."""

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
from PIL import Image
from scipy.spatial.transform import Rotation

from photogrammetry_lab.camera_colmap import KnownImage, PinholeIntrinsics, project_pinhole, quaternion_xyzw
from photogrammetry_lab.colmap_interchange_probe import COLMAP_FILES, COUNT, POINT_HEADER, TRACK_ELEMENT, point_record_positions
from photogrammetry_lab.interface_openmvs import (
    ARCHIVE, InterfaceOptions, ModelImage, OpenMVSRun, _discrepancies, _interface, associate_points,
    compare_cameras, inspect_openmvs, load_openmvs_plan, locate_sparse_manifest, mvs_intrinsics_in_colmap, mvs_pose,
    prepare_workspace, run_synthetic, verify_scene_paths, verify_workspace, view_geometry,
)
from photogrammetry_lab.reconstrucao_sfm import (
    BINARY_MODEL_FILES, MANIFEST as SPARSE_MANIFEST, SPARSE, SparsePhoto, _products, _sha256, _write_json,
    configuration_inventory,
)
from photogrammetry_lab.sfm_environment import CommandResult, CondaSettings

XYZ = ["x_m", "y_m", "z_m"]


def cloud(points, ids=None, views=None, rgb=None):
    n = len(points)
    ids = ids if ids is not None else range(n)
    data = pd.DataFrame(points, columns=XYZ)
    data["point_id"] = ids
    data["binary_position"] = np.arange(n)
    data["views"] = views if views is not None else [("a", "b")] * n
    data[["red", "green", "blue"]] = rgb if rgb is not None else np.full((n, 3), 17)
    return data


class GeometryTests(unittest.TestCase):
    def test_excentric_intrinsics_and_half_pixel_projection(self):
        r = Rotation.from_euler("xyz", [170.4, .2, 13.], degrees=True).as_matrix()
        c = np.array([1501.52, 853.4, 589.7])
        points = c + np.array([[121., -112., 512.], [132., -135., 540.]]) @ r
        pose = mvs_pose(r, c)
        np.testing.assert_allclose(pose.world_to_camera(points), (points - c) @ r.T, atol=1e-11, rtol=0)
        k = np.array([[1086.9, 0., -175.9], [0., 1092.1, 407.8], [0., 0., 1.]])
        result = mvs_intrinsics_in_colmap(k, 401, 308)
        self.assertEqual((result.width, result.height), (401, 308))
        self.assertEqual(result.parameters, (1086.9, 1092.1, -175.4, 408.3))
        mvs_camera = PinholeIntrinsics(401, 308, 1086.9, 1092.1, -175.9, 407.8)
        q = pose.world_to_camera(points)
        np.testing.assert_allclose(project_pinhole(q, result) - project_pinhole(q, mvs_camera),
                                   np.full((2, 2), .5), atol=1e-13, rtol=0)
        with self.assertRaises(ValueError):
            mvs_intrinsics_in_colmap(k, 0, 0)

    def test_equivalent_quaternion_and_unauthorized_change_of_center(self):
        r = Rotation.from_euler("z", 7, degrees=True).as_matrix()
        camera = PinholeIntrinsics(20, 30, 37., 39., -3., 11.)
        source = ModelImage(17, (32,), mvs_pose(r, [1.2, 3., 0.]), camera, quaternion_xyzw(r))
        converted = replace(source, image_id=2, camera_key=(0, 0), quaternion=-source.quaternion)
        samples = {"a": np.array([[2., 5., 20.], [3., 8., 24.]])}
        check = compare_cameras({"a": source}, {"a": converted}, samples, "synthetic")
        self.assertTrue(check.passed.all())
        moved = replace(converted, pose=mvs_pose(r, [1.200001, 3., 0.]))
        altered = compare_cameras({"a": source}, {"a": moved}, samples, "synthetic")
        self.assertFalse(altered.passed.all())
        self.assertGreater(altered.center_m.iloc[0], 1e-9)

    def test_shared_support_and_depth_use_camera_frame(self):
        camera = PinholeIntrinsics(100, 130, 150, 165, 52, 68)
        r = np.diag([1., -1., -1.])
        first = ModelImage(1, (1,), mvs_pose(r, [0., 0., 15.]), camera, quaternion_xyzw(r))
        second = replace(first, image_id=2, camera_key=(2,), pose=mvs_pose(r, [2., 0., 15.]))
        data = cloud([[1., 3., 1.], [1., 4., 3.]])
        depths, pair, fraction = view_geometry(data, {"a": first, "b": second}, {"a": "A", "b": "B"})
        self.assertEqual(fraction, 1.)
        self.assertEqual(list(depths.depth_m_min), [12., 12.])
        self.assertEqual(list(depths.depth_m_max), [14., 14.])
        self.assertEqual(pair.baseline_m.iloc[0], 2.)
        self.assertEqual(pair.shared_points.iloc[0], 2)
        self.assertEqual(pair.optical_axis_angle_deg.iloc[0], 0.)


class IdentityTests(unittest.TestCase):
    def test_spatial_mapping_with_permuted_points_and_view_sets(self):
        source = cloud([[1400.1234, 900.0935, 1.01], [1399.1125, 901.9125, 2.3],
                        [1400.1234, 900.0935, 1.01]], ids=[71, 38, 9876],
                       views=[("a", "b"), ("a", "b"), ("a", "c")])
        target = cloud(source[XYZ].to_numpy().astype(np.float32)[[2, 0, 1]], ids=[6, 1, 0],
                       views=[("a", "c"), ("a", "b"), ("a", "b")])
        mapping, counts = associate_points(source, target)
        self.assertEqual(mapping.converted_point_id.tolist(), [1, 0, 6])
        self.assertEqual(counts["matched"], 3)
        rows, result = _discrepancies(source, target, mapping)
        self.assertTrue(result["passed"])
        self.assertTrue(rows.within_half_ulp.all())
        self.assertEqual(result["associations_preserved"], 6)
        self.assertGreater(result["max_m"], 0.)
        self.assertLess(result["max_m"], 0.001)

    def test_duplicate_points_need_provenance_for_individual_mapping(self):
        source = cloud([[1400.1234, 900.9, 1.], [1400.1234, 900.9, 1.], [1400.22, 900.99, 2.]],
                       ids=[8, 641, 34])
        target = cloud(source[XYZ].to_numpy().astype(np.float32)[[2, 0, 1]], ids=[2, 0, 1])
        _, unresolved = associate_points(source, target)
        self.assertEqual(unresolved["original_xyz_repetitions"], 1)
        self.assertEqual(unresolved["ambiguous"], 2)
        mapping, verified = associate_points(source, target, stored_order=True)
        self.assertEqual(mapping.converted_point_id.tolist(), [0, 1, 2])
        self.assertEqual(verified["matched_by_binary_position"], 2)
        target.loc[target.point_id.eq(2), "red"] = 71
        _, contradicted = associate_points(source, target, stored_order=True)
        self.assertEqual(contradicted["ambiguous"], 2)
        self.assertFalse(contradicted["exact_binary_order_verified"])

    def test_missing_colliding_and_shifted_points(self):
        source = cloud([[10.1, 3.2, 1.3], [10.1, 3.2, 1.3], [19.2, 4.1, 2.0]])
        target = cloud([[10.1, 3.2, 1.3], [80., 86., 2.]])
        _, counts = associate_points(source, target, stored_order=True)
        self.assertEqual((counts["matched"], counts["missing_source"], counts["collisions"]), (0, 3, 2))
        one = cloud([[1400.12345, 950.3836, 2.7]])
        shifted = cloud([[1400.12385, 950.3836, 2.7]])
        mapping, counts = associate_points(one, shifted)
        self.assertEqual(counts["matched"], 1)
        rows, metrics = _discrepancies(one, shifted, mapping)
        self.assertFalse(metrics["passed"])
        self.assertFalse(rows.within_half_ulp.iloc[0])

    def test_changing_an_observing_view_is_detected(self):
        source = cloud([[1600.12345, 900.3322, 8.78]])
        target = cloud(source[XYZ].to_numpy().astype(np.float32), views=[("a", "c")])
        mapping, counts = associate_points(source, target)
        self.assertEqual(counts["matched"], 1)
        rows, metrics = _discrepancies(source, target, mapping)
        self.assertFalse(metrics["passed"])
        self.assertFalse(rows.views_match.iloc[0])
        self.assertEqual(metrics["associations_preserved"], 0)

    def test_colmap_record_order_and_truncation_guard(self):
        payload = COUNT.pack(2)
        track = TRACK_ELEMENT.pack(5, 0)
        offsets = []
        for i in (87, 24):
            start = len(payload)
            payload += POINT_HEADER.pack(i, 0, 1, 2, 3, 4, 5, 0, 1) + track
            offsets.append((i, start, len(payload)))
        with TemporaryDirectory() as temporary:
            binary = Path(temporary) / "points3D.bin"
            binary.write_bytes(payload)
            self.assertEqual(list(point_record_positions(binary)), offsets)
            binary.write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, "truncado"):
                list(point_record_positions(binary))


class InfrastructureTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for folder in ("data", "paper", "code", "prepared"):
            (self.root / folder).mkdir()
        photos = []
        for i, label in ((4, "A"), (8, "B")):
            name = f"{label}.png"
            image, mask = (self.root / "prepared" / n for n in (name, f"mask_{name}"))
            Image.new("RGB", (15, 12), (3, 4, 5)).save(image)
            Image.new("L", (15, 12), 255).save(mask)
            pose = mvs_pose(np.eye(3), [i, 4., 3.])
            photos.append(SparsePhoto(
                label, KnownImage(i, name, i, pose), PinholeIntrinsics(15, 12, 55., 57., -4.5, 6.2),
                image, mask, _sha256(image), _sha256(mask), 1.,
            ))
        self.sparse = SimpleNamespace(
            experiment="C01", ready=True, photos=tuple(photos), publication=self.root / "prepared",
            manifest={"run_id": "c"}, manifest_sha256="08c",
            preparation=SimpleNamespace(upstream={"plan_07c": "07c"}),
            configuration={"experiment_id": "C01", "configuration_id": "K02_test", "images": ["A", "B"]},
        )
        self.plan_sparse = self.enterContext(patch(
            "photogrammetry_lab.interface_openmvs.load_sparse_plan", return_value=self.sparse,
        ))
        self.enterContext(patch("photogrammetry_lab.interface_openmvs.candidate_options", return_value={"validated": False}))

    def publish_sparse_fixture(self, run_id, approved, *, mismatched_review=False):
        folder = self.root / SPARSE / "C01" / run_id
        model = folder / "sparse_model"
        model.mkdir(parents=True)
        for name in BINARY_MODEL_FILES:
            (model / name).write_bytes(name.encode())
        photos = configuration_inventory(self.sparse).to_dict(orient="records")
        for row, p in zip(photos, self.sparse.photos, strict=True):
            row.update(image_path=p.pixels.relative_to(self.root).as_posix(), mask_path=p.mask.relative_to(self.root).as_posix())
        manifest = dict(
            schema=1, execution_id=run_id, run_path=folder.relative_to(self.root).as_posix(),
            request_id="a" * 64, review_id="b" * 64,
            world_coordinates="cartesian local, metres", configuration=self.sparse.configuration,
            approved_review_id=("e" if mismatched_review else "b") * 64 if approved else None,
            visual_approval_recorded=approved, inputs_ready_for_08e=approved,
            validation=dict(numerical="passed", synthetic="passed", binary_roundtrip="passed", products="passed",
                            coverage_reviewed=approved),
            upstream=dict(plan_07c="07c", preparation_08c="c", preparation_manifest="prepared/08c_preparation_manifest.json",
                          preparation_manifest_sha256="08c", preparation_approved=True),
            photos=photos, products=_products(folder),
        )
        path = folder / SPARSE_MANIFEST
        _write_json(path, manifest)
        return path

    def test_latest_manifest_and_approval_gate(self):
        old = self.publish_sparse_fixture("a" * 32, True)
        self.assertTrue(load_openmvs_plan(self.root).ready)
        latest = self.publish_sparse_fixture("b" * 32, False)
        os.utime(old, (1, 1))
        staging = latest.parent.parent / ".staging-ignore"
        staging.mkdir()
        (staging / SPARSE_MANIFEST).write_text("{}", encoding="utf-8")
        self.assertEqual(locate_sparse_manifest(self.root, "C01"), latest)
        pending = load_openmvs_plan(self.root)
        self.assertFalse(pending.ready)
        with self.assertRaisesRegex(ValueError, "exige aprovação visual"):
            OpenMVSRun(pending)
        self.assertFalse((self.root / "data/processed/08_sfm/openmvs").exists())
        inconsistent = self.publish_sparse_fixture("c" * 32, True, mismatched_review=True)
        os.utime(latest, (2, 2))
        self.assertEqual(load_openmvs_plan(self.root).manifest_path, inconsistent)
        self.assertFalse(load_openmvs_plan(self.root).ready)

    def test_manifest_product_hash_and_membership(self):
        path = self.publish_sparse_fixture("d" * 32, True)
        target = path.parent / "sparse_model/points3D.bin"
        original = target.read_bytes()
        target.write_bytes(b"x" * len(original))
        with self.assertRaisesRegex(ValueError, "Produto ausente, alterado"):
            load_openmvs_plan(self.root)
        target.write_bytes(original)
        manifest = json.loads(path.read_text())
        manifest["configuration"]["images"] = ["A", "C"]
        _write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "Identidade ou configuração"):
            load_openmvs_plan(self.root)

    def test_relative_workspace_and_paths_after_relocation(self):
        manifest = self.publish_sparse_fixture("f" * 32, True)
        model = manifest.parent / "sparse_model"
        staging = self.root / "staging"
        records = prepare_workspace(staging, model, self.sparse.photos, self.root)
        self.assertIn("workspace/masks/A.mask.png", records)
        self.assertEqual(sorted((staging / "workspace/sparse").iterdir()),
                         [staging / "workspace/sparse" / name for name in sorted(COLMAP_FILES)])
        self.assertTrue((model / "rigs.bin").is_file())
        published = self.root / "published"
        staging.rename(published)
        self.assertEqual(verify_workspace(published, model, self.sparse.photos, self.root), records)
        paths = pd.DataFrame({"path": ["workspace/images/A.png", "workspace/images/B.png"], "mask_path": ["", ""]})
        verify_scene_paths(published, paths, self.sparse.photos)
        paths.loc[0, "path"] = str(self.sparse.photos[0].pixels)
        with self.assertRaisesRegex(ValueError, "caminhos relativos"):
            verify_scene_paths(published, paths, self.sparse.photos)
        self.sparse.photos[0].mask.write_bytes(b"now-invalid")
        with self.assertRaisesRegex(ValueError, "Hash 08C"):
            verify_workspace(published, model, self.sparse.photos, self.root)

    def test_converter_error_and_missing_outputs_are_rejected(self):
        with patch("photogrammetry_lab.interface_openmvs.conda_command",
                   return_value=CommandResult(("test",), returncode=9, stderr="invalid archive")):
            with self.assertRaisesRegex(RuntimeError, "código 9.*invalid archive"):
                _interface(self.root, "import", CondaSettings(), InterfaceOptions(), 5)
            self.assertEqual(json.loads((self.root / "logs/interface_import.command.json").read_text())["returncode"], 9)
        with patch("photogrammetry_lab.interface_openmvs.conda_command",
                   return_value=CommandResult(("test",), returncode=0)):
            with self.assertRaisesRegex(ValueError, "produtos completos"):
                _interface(self.root, "import", CondaSettings(), InterfaceOptions(), 5)

    def test_conversion_reuses_hashed_products_and_invalidates_parameters(self):
        def new_run(threads):
            run = OpenMVSRun.__new__(OpenMVSRun)
            run.base = self.root / "cache"
            run.work = self.root / f"staging-{len(list(self.root.glob('staging-*')))}"
            (run.work / "logs").mkdir(parents=True)
            run.workspace = {"images": "verified"}
            run.plan = SimpleNamespace(sparse=self.sparse, manifest_sha256="08d")
            run.backend = {"executable_sha256": "openmvs", "package": {"version": "2.4.0"}}
            run.conda, run.timeout, run.code = CondaSettings(), 5, {}
            run.options = InterfaceOptions(threads=threads)
            return run

        def convert(work, direction, conda, options, timeout):
            (work / ARCHIVE).write_text(str(options.threads))
            return {"wall_seconds": .1, "returncode": 0}

        with patch("photogrammetry_lab.interface_openmvs._interface", side_effect=convert) as external:
            original = new_run(1)
            self.assertFalse(original._convert()["reused"])
            self.assertTrue(new_run(1)._convert()["reused"])
            self.assertFalse(new_run(2)._convert()["reused"])
            (original.import_checkpoint.directory / ARCHIVE).write_text("corrupted")
            self.assertFalse(new_run(1)._convert()["reused"])
        self.assertEqual(external.call_count, 3)

    def test_08e_notebook_modes_and_definition_count(self):
        path = Path(__file__).resolve().parents[1] / "code/08e-conversao_openmvs.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
        nodes = ast.walk(ast.parse(source))
        self.assertFalse(any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in nodes))
        self.assertIn('if MODE not in {"plan", "synthetic", "pilot"}:', source)


class OpenMVSIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conda = CondaSettings()
        cls.backend = inspect_openmvs(cls.conda)
        if cls.backend["status"] == "not_run":
            raise unittest.SkipTest(cls.backend["reason"])

    def test_binary_roundtrip_eccentric_cameras_and_verified_file_order(self):
        with TemporaryDirectory() as directory:
            report = run_synthetic(self.conda, backend=self.backend, destination=directory)
            if report["status"] == "not_run":
                self.skipTest(report["reason"])
            res = report["results"]
            exact = res["points_audit"]["binary_roundtrip"]
            self.assertEqual((res["images"], res["cameras"], res["points"], res["associations"]), (2, 2, 6, 12))
            self.assertEqual((exact["matched_by_binary_position"], exact["ambiguous"], exact["colors_preserved"]), (2, 0, 6))
            self.assertGreater(exact["max_m"], 0)
            self.assertLess(exact["max_m"], .001)
            self.assertLess(res["camera_max"]["projection_px"], 1.e-6)
            self.assertEqual(report["paths_after_move"], "passed")
            mapping = pd.read_csv(Path(directory) / "relocated/diagnostics/08e_image_identity_mapping.csv")
            self.assertEqual(set(mapping.colmap_image_id), {17, 61})
            self.assertEqual(set(mapping.colmap_camera_id), {42, 105})
            self.assertEqual(set(mapping.reexported_camera_id), {0, 1})
            if self.backend["reader"]:
                self.assertEqual(res["inspection"]["direct_status"], "passed")
                self.assertEqual(res["inspection"]["metadata"]["coordinate_bytes"], 4)
                self.assertEqual(res["inspection"]["metadata"]["camera_scalar_bytes"], 8)
                np.testing.assert_allclose(list(res["archive_principal_point_shift_px"].values()), [[.5, .5], [.5, .5]])

    def test_indirect_roundtrip_when_direct_reader_is_unavailable(self):
        with TemporaryDirectory() as directory:
            result = run_synthetic(self.conda, backend=self.backend | {"reader": None}, destination=directory)
            if result["status"] == "not_run":
                self.skipTest(result["reason"])
            self.assertEqual(result["results"]["inspection"]["direct_status"], "not_run")
            self.assertEqual(result["paths_after_move"], "passed")
            self.assertEqual(result["results"]["points_audit"]["binary_roundtrip"]["matched"], 6)


if __name__ == "__main__":
    unittest.main()
