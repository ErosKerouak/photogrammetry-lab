"""Independent 08F numerical, infrastructure and small real CPU integration tests."""

import ast
import json
import os
import struct
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import shapely
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

from photogrammetry_lab import reconstrucao_densa as f
from photogrammetry_lab.analise_densa import (
    PointCloud, camera_readback, coverage_grid, pointcloud_diagnostics, read_dense_ply,
)
from photogrammetry_lab.camera_colmap import KnownImage, colmap_to_ideal_pixels, project_pinhole, quaternion_xyzw
from photogrammetry_lab.interface_openmvs import (
    COLMAP_FILES, ModelImage, mvs_intrinsics_in_colmap, mvs_pose, prepare_workspace,
)
from photogrammetry_lab.mapas_profundidade import (
    DepthMap, backproject, depth_diagnostics, read_depthmap, reciprocal_depths, resize_calibration, sample_depth,
)
from photogrammetry_lab.reconstrucao_sfm import SparsePhoto, _file_record, _sha256, _write_json
from photogrammetry_lab.sfm_environment import CondaSettings, run_command


def camera(name, image_id, k, center, size=(199, 157), rotation=np.eye(3)):
    intrinsics = mvs_intrinsics_in_colmap(k, *size)
    pose = mvs_pose(rotation, center)
    return name, ModelImage(image_id, (image_id,), pose, intrinsics, quaternion_xyzw(rotation))


def _write_depthmap_fixture(path, depth, *, ids=(17, 42), all_channels=True):
    """Construct a documented little-endian audit fixture, independent of the reader."""
    height, width = depth.shape
    k = np.array([[5., 0., -1.25], [0., 6., 2.], [0., 0., 1.]])
    name = b"workspace/images/left.png"
    flags = 15 if all_channels else 1
    data = struct.pack("<2sBB4I2f", b"DR", flags, 0, width, height, width, height, 1., 9.)
    data += struct.pack("<H", len(name)) + name + struct.pack(f"<I{len(ids)}I", len(ids), *ids)
    data += np.r_[k.ravel(), np.eye(3).ravel(), [2., 3., 4.]].astype("<f8").tobytes()
    data += depth.astype("<f4").tobytes()
    if all_channels:
        data += np.broadcast_to([0., 0., -1.], (height, width, 3)).astype("<f4").tobytes()
        data += np.full((height, width), .25, dtype="<f4").tobytes()
        data += np.tile(np.array([0, 255, 255, 255], dtype="u1"), (height, width, 1)).tobytes()
    path.write_bytes(data)


class DenseNumericalTests(unittest.TestCase):
    def test_camera_z_not_range_and_world_to_other_camera(self):
        k = np.array([[8., 0., -2.5], [0., 7., 11.], [0., 0., 1.]])
        r = Rotation.from_euler("zyx", [31., 70., -19.], degrees=True).as_matrix()
        c = np.array([1201., 950., 511.])
        uv = np.array([[4.1, 5.2], [7., 6.], [0., 0.]])
        z = np.array([5., 17., 32.])
        world = backproject(uv, z, k, r, c)
        first = mvs_pose(r, c).world_to_camera(world)
        np.testing.assert_allclose(first[:, 2], z, atol=1e-11)
        self.assertTrue(np.all(np.linalg.norm(first, axis=1) > z))
        result = colmap_to_ideal_pixels(project_pinhole(first, mvs_intrinsics_in_colmap(k, 19, 21)))
        np.testing.assert_allclose(result, uv, atol=1.e-10)
        second = mvs_pose(r, c + r.T @ [1., -2., 3.]).world_to_camera(world)
        np.testing.assert_allclose(second - first, np.tile([-1., 2., -3.], (3, 1)), atol=1.e-10)
        self.assertTrue(np.isnan(backproject(uv, [0, -1, np.nan], k, r, c)).all())

    def test_half_pixel_resize_uses_longest_side_and_preserves_excentric_camera(self):
        k = np.array([[185., 0., -51.25], [0., 183., 170.3], [0., 0., 1.]])
        name, original = camera("left.png", 17, k, [1., 5., 7.])
        output = resize_calibration(k, (199, 157), (144, 114))
        scale = 144 / 199
        np.testing.assert_allclose(output[[0, 1], [2, 2]], (k[[0, 1], [2, 2]] + .5) * scale - .5)
        self.assertAlmostEqual(output[1, 1], 183 * scale)
        fixed_points = {name: [[1.2, 4., 20.], [4., 5., 21.]]}
        preserved = camera_readback({name: original}, name, output, np.eye(3), [1., 5., 7.],
                                    (144, 114), fixed_points, "synthetic")
        self.assertTrue(preserved.passed.iloc[0])
        shifted = camera_readback({name: original}, name, output, np.eye(3), [1.00001, 5., 7.],
                                  (144, 114), fixed_points, "synthetic")
        self.assertFalse(shifted.passed.iloc[0])

    def test_binary_depthmap_layout_and_rejections(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "depth0017.dmap"
            expected = np.array([[0, 2, 3], [np.nan, np.inf, -1], [2, 3, 4]])
            _write_depthmap_fixture(path, expected)
            dmap = read_depthmap(path)
            np.testing.assert_array_equal(dmap.depth, expected)
            self.assertEqual(dmap.size, (3, 3))
            self.assertEqual(dmap.image_ids, (17, 42))
            self.assertEqual(dmap.image_path, "workspace/images/left.png")
            self.assertEqual(dmap.stored_range, (1, 9))
            np.testing.assert_equal(dmap.views[1, 1], [0, 255, 255, 255])
            np.testing.assert_equal(dmap.normals[1, 1], [0, 0, -1])
            mask = np.indices(expected.shape)[0] == 0
            report = depth_diagnostics(dmap, {"overlap": mask})
            self.assertEqual((report["valid"], report["finite"], report["overlap_valid"]), (5, 7, 2))
            self.assertEqual(report["confidence_raw_median"], .25)
            self.assertEqual(report["depth_m_median"], 3)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "Comprimento"):
                read_depthmap(path)
            _write_depthmap_fixture(path, expected, ids=(17, 17), all_channels=False)
            with self.assertRaisesRegex(ValueError, "Identificadores"):
                read_depthmap(path)

    def test_consistency_two_directions_and_bilinear_exclusions(self):
        k = np.array([[30., 0., 15.], [0., 30., 14.], [0., 0., 1.]])
        a = DepthMap(Path("a"), "a.png", (32, 30), (17, 42), k, np.eye(3), np.zeros(3),
                     (4., 6.), np.full((30, 32), 5.))
        b = replace(a, image_ids=(42, 17), center=np.array([.6, 0, 0]))
        for first, second in ((a, b), (b, a)):
            samples = reciprocal_depths(first, second)
            self.assertGreater(samples.status.eq("consistent").sum(), 600)
            np.testing.assert_allclose(samples.delta_m.dropna(), 0, atol=1.e-12)
        d = np.full((8, 8), 5.)
        d[0, 0] = 0.
        d[2, 2] = 6.
        value, status = sample_depth(d, [[.5, .5], [7., 7.], [-1., 2.], [2., 2.], [4., 4.], [np.nan, 1.]], .01)
        np.testing.assert_equal(status, ["invalid_depth", "no_bilinear_support", "outside",
                                         "discontinuity", "sampled", "nonfinite"])
        self.assertEqual(value[4], 5.)

    def test_native_ply_mixed_lists_and_repeated_indices(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scene_dense.ply"
            header = ("ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float32 x\n"
                      "property float32 y\nproperty float32 z\nproperty list uint8 uint32 view_indices\nend_header\n").encode()
            path.write_bytes(header + struct.pack("<fffB2IfffBI", 0, 2, 5, 2, 0, 1, 3, 4, 5, 1, 1))
            pointcloud = read_dense_ply(path, 2)
            np.testing.assert_array_equal(pointcloud.views, [3, 2])
            path.write_bytes(header + struct.pack("<fffB2IfffBI", 0, 2, 5, 2, 1, 1, 3, 4, 5, 1, 1))
            with self.assertRaisesRegex(ValueError, "repete"):
                read_dense_ply(path, 2)

    def test_integral_density_clipped_cells_boundaries_and_repetitions(self):
        points = np.array([[.25, .25, 1.], [.25, .25, 1.], [.25, .25, 3.],
                           [1., 1., 4.], [2., .8, 5.], [np.nan, .8, 5.]])
        shape = shapely.box(.2, .2, 1., 1.)
        first, small = coverage_grid(points, shape, 1., block_size=2)
        second, big = coverage_grid(points, shape, 1., block_size=100)
        self.assertEqual(first, second)
        pd.testing.assert_frame_equal(small, big)
        self.assertEqual(first["points"], 4)
        self.assertEqual(first["boundary_points_reassigned"], 1)
        self.assertEqual(first["occupied_cells"], 1)
        self.assertAlmostEqual(first["density_per_m2"], 4 / .64)
        self.assertEqual(small.z_median_m[0], 2.)
        _, sensor = camera("left.png", 17, np.eye(3), [0., 0., 0.])
        stats, support = pointcloud_diagnostics(PointCloud(points, np.array([3, 3, 3, 1, 2, 0], dtype="u1")),
                                                {"left": sensor, "right": sensor}, block_size=1)
        self.assertEqual((stats["unique_coordinates"], stats["exact_duplicate_records"], stats["nonfinite_points"]),
                         (4, 1, 1))
        self.assertEqual(support.points.tolist(), [1, 2, 3])


class DenseInfrastructureTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix="08f-unit-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_untrusted_tools_are_not_run_in_plan(self):
        path = Path(__file__).resolve().parents[1] / "code/08f-reconstrucao_densa_piloto.ipynb"
        notebook = json.loads(path.read_text())
        source = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        nodes = list(ast.walk(ast.parse(source)))
        self.assertFalse(any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in nodes))
        mode = [node.value.value for node in nodes if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "MODE" for target in node.targets)]
        self.assertEqual(len(mode), 1)
        self.assertIn(mode[0], {"plan", "pilot", "inspect", "diagnostic"})
        self.assertIn('if MODE in {"pilot", "diagnostic"}:', source)

    def test_conversion_manifest_and_all_linked_input_hashes(self):
        config = {"experiment_id": "C01", "images": ["left", "right"]}
        conv = self.root / f.OPENMVS / "C01" / ("e" * 32)
        sparse_model = self.root / "sparse"
        sparse_model.mkdir()
        for name in COLMAP_FILES:
            (sparse_model / name).write_bytes(name.encode())
        _, model = camera("left.png", 17, np.eye(3), [1., 5., 7.], (4, 5))
        image, mask = self.root / "left.png", self.root / "mask.png"
        Image.new("RGB", (4, 5)).save(image)
        Image.new("L", (4, 5), 255).save(mask)
        photo = SparsePhoto("left", KnownImage(17, image.name, 17, model.pose), model.intrinsics,
                            image, mask, _sha256(image), _sha256(mask), 1.)
        conv.mkdir(parents=True)
        records = prepare_workspace(conv, sparse_model, (photo,), self.root)
        relatives = [f.ARCHIVE, f.CANDIDATE, *(f"{f.SCENE_TABLES}/scene_{key}.csv"
                                               for key in ("images", "metadata", "points"))]
        for relative in relatives:
            path = conv / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(relative)
        source = SimpleNamespace(root=self.root, model=sparse_model, ready=True,
            manifest={"execution_id": "d", "approved_review_id": "approved", "upstream": {"preparation_manifest": "c.json"}},
            manifest_path=self.root / "d.json", manifest_sha256="dhash",
            sparse=SimpleNamespace(configuration=config, preparation=SimpleNamespace(upstream={"plan_07c": "plan"}),
                                   manifest={"run_id": "c"}, manifest_sha256="chash", photos=(photo,)))
        path = conv / f.INTERFACE_MANIFEST
        publication = dict(schema=1, execution_id=conv.name, run_path=conv.relative_to(self.root).as_posix(),
                           configuration=config, inputs_ready_for_08f=True, eop_fixed=True, iop_fixed=True,
                           coordinate_normalization=False, world_coordinates_unit="metre",
                           archive={"requested_archive_type": -1}, input_inventories=records,
                           validation=dict.fromkeys(("synthetic", "conversion", "geometry", "links_after_move", "product_hashes"), "passed"),
                           products={name: _file_record(conv / name) for name in relatives},
                           upstream=dict(plan_07c="plan", sparse_08d="d", sparse_manifest="d.json", sparse_manifest_sha256="dhash",
                                         preparation_08c="c", preparation_manifest="c.json", preparation_manifest_sha256="chash",
                                         approved_review_id="approved"))
        _write_json(path, publication)
        self.assertEqual(f.verify_conversion_manifest(source, path), publication)
        _write_json(path, publication | dict(inputs_ready_for_08f=False))
        with self.assertRaisesRegex(ValueError, "prontidão"):
            f.verify_conversion_manifest(source, path)
        _write_json(path, publication)
        image.write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "Hash 08C"):
            f.verify_conversion_manifest(source, path)

    def test_record_effective_arguments_cache_and_isolation(self):
        source = self.root / "original.mvs"
        source.write_bytes(b"mock-original")
        inputs = {f.INPUT: dict(source=source.name, **_file_record(source))}
        options = f.DenseOptions()
        conda = CondaSettings(executable=sys.executable)
        args = options.arguments(True)
        defaults = {key: "1" for keys in f.CRITERIA.values() for key in keys} | {"Min Pixels Fuse": "5"}
        backend = SimpleNamespace(conda=conda, flags=tuple(sorted(args)), executable=Path("/bin/true"),
                                  defaults=defaults, help_text="mock", default_ini="Min Pixels Fuse = 5",
                                  provenance={"package": "synthetic"})
        base = self.root / f.DENSE / "C01"
        config = {"experiment_id": "C01", "images": ["a", "b"]}

        def fake_external(work, command, limits, **kwargs):
            self.assertIn("--no-capture-output", command)
            self.assertEqual(command[command.index("--working-folder") + 1], str(work) + os.sep)
            self.assertEqual(command[command.index("--ignore-mask-label") + 1], "0")
            self.assertEqual(f.parse_ini((work / f.INI).read_text())["Min Pixels Fuse"], "5")
            self.assertEqual((work / f.CFG).read_text(), "")
            self.assertEqual((work / f.INPUT).read_bytes(), b"mock-original")
            (work / f.SCENE).write_bytes(b"mock-output")
            return dict(returncode=1, stages=[], status="external_failure")

        with patch.object(f, "run_external", side_effect=fake_external) as runner:
            results = []
            variants = (options, options, replace(options, max_resolution=1800), replace(options, patchmatch_iterations=4))
            for variant in variants:
                results.append(f._run_native(self.root, base, backend, config, {}, inputs, variant,
                                             variant.arguments(True), f.ResourceLimits(), progress=None))
            self.assertEqual(runner.call_count, 3)
            self.assertEqual(results[0].directory, results[1].directory)
            self.assertEqual(len({entry.manifest["depthmaps_request_id"] for entry in results}), 3)
            self.assertEqual(source.read_bytes(), b"mock-original")
            self.assertEqual((results[0].directory / f.SCENE).read_bytes(), b"mock-output")
            (results[0].directory / f.SCENE).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Produto ausente"):
                f._run_native(self.root, base, backend, config, {}, inputs, options, args, f.ResourceLimits())
            self.assertEqual(runner.call_count, 3)

    def test_nonzero_exit_timeout_preflight_and_interrupt(self):
        work = self.root
        fast = f.ResourceLimits(0, 0, timeout_seconds=5, interval_seconds=.01)
        result = f.run_external(work, [sys.executable, "-c", "print('external error'); raise SystemExit(3)"],
                                fast, progress=None)
        self.assertEqual(result["returncode"], 3)
        self.assertIn("external error", (work / "logs/densify.log").read_text())
        with self.assertRaises(f.DenseFailure):
            f.run_external(work, [sys.executable, "-c", ""], replace(fast, minimum_disk_gib=10**9), progress=None)
        with self.assertRaisesRegex(f.DenseFailure, "Tempo limite"):
            f.run_external(work, [sys.executable, "-c", "import time; time.sleep(60)"],
                           replace(fast, timeout_seconds=.03), progress=None)
        code = "import os,time; print(os.getpid(), flush=True); time.sleep(60)"

        def interrupt(_):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            f.run_external(work, [sys.executable, "-c", code], fast, progress=interrupt)
        pid = int((work / "logs/densify.log").read_text().splitlines()[0])
        self.assertFalse(Path(f"/proc/{pid}").exists())
        self.assertEqual(json.loads((work / "logs/08f_external.json").read_text())["status"], "interrupted")

    def test_article_promotion_keeps_existing_macros_and_builds_the_aggregate(self):
        review = self.root / "reviewed"
        paper = self.root / "paper"
        filenames = ("variables/08f_c01_points.tex", "figures/08f-c01-fig.png")
        for name, content in zip(filenames, (r"\newcommand{\sfmDensePilotPoints}{9}" + "\n", "fixture"), strict=True):
            path = review / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        (paper / "variables").mkdir(parents=True)
        (paper / "variables/existing.tex").write_text(r"\newcommand{\existing}{7}" + "\n")
        (review / "review").mkdir()
        run = SimpleNamespace(directory=review, processing=SimpleNamespace(root=self.root, directory=review),
                              manifest=dict(processing_purpose="computational_viability_pilot",
                                            products={name: _file_record(review / name) for name in filenames}))
        with (patch.object(f, "_verified_review", return_value=run),
              patch.object(f, "readiness", return_value={"pilot_visually_approved": True})):
            self.assertEqual(f.publish_article_artifacts(run, "a" * 64), [paper / name for name in filenames])
        aggregate = (paper / "variables_all.tex").read_text()
        self.assertIn(r"\sfmDensePilotPoints", aggregate)
        self.assertIn(r"\existing", aggregate)

    def test_diagnostic_can_follow_a_preserved_resource_abort(self):
        execution_id = "a" * 32
        directory = self.root / f.DENSE / "C01" / f".failed-{execution_id}"
        directory.mkdir(parents=True)
        source = self.root / "source.json"
        _write_json(source, {})
        upstream = {stage: dict(manifest=source.name, manifest_sha256=_sha256(source))
                    for stage in ("sparse", "preparation")}
        configuration = dict(experiment_id="C01", images=["left", "right"])
        backend = SimpleNamespace(provenance={"build": "fixture"})
        options = f.DenseOptions()
        plan = SimpleNamespace(root=self.root, manifest_path=source, manifest_sha256=_sha256(source),
                               manifest={"configuration": configuration}, use_masks=False,
                               candidate=f.CANDIDATE_08E, inventory=None)
        _write_json(directory / "08f_failure.json", dict(
            category="resources", stage="native", execution_id=execution_id, request_id="initial",
            configuration=configuration, upstream=upstream, inputs={}, backend=backend.provenance,
            options=asdict(options),
        ))
        with (patch.object(f, "_upstream_records", return_value=upstream),
              patch.object(f, "_input_records", return_value={}),
              patch.object(f, "resolution_plan", return_value=pd.DataFrame()),
              patch.object(f, "_run_native") as launch):
            f.process_pilot(plan, backend, replace(options, max_resolution=1500), mode="diagnostic",
                            source_execution_id=execution_id, reason="Redução localizada após o limite de memória.")
            self.assertEqual(launch.call_args.kwargs["diagnostic_origin"], execution_id)
            self.assertIsNone(launch.call_args.kwargs["replay"])
            with self.assertRaisesRegex(f.DenseFailure, "mapas finais"):
                f.process_pilot(plan, backend, replace(options, fusion_filter=1), mode="diagnostic",
                                source_execution_id=execution_id, reason="Tentativa com outro filtro.")
            self.assertEqual(launch.call_count, 1)


PLANE_SCENE = r"""
#include <opencv2/core/types.hpp>
#define _USE_OPENCV
#include <OpenMVS/MVS/Interface.h>
int main(int argc, char** argv) {
    MVS::Interface scene;
    for (unsigned index = 0; index < 2; ++index) {
        MVS::Interface::Platform platform;
        MVS::Interface::Platform::Camera camera;
        camera.name = "PINHOLE";
        camera.width = 199;
        camera.height = 157;
        camera.K = MVS::Interface::Mat33d(185, 0, -8.25-index, 0, 183, 70.3, 0, 0, 1);
        camera.R = MVS::Interface::Mat33d::eye();
        camera.C = MVS::Interface::Pos3d(0, 0, 0);
        platform.cameras.push_back(camera);
        MVS::Interface::Platform::Pose pose(MVS::Interface::Mat33d::eye(),
                                            MVS::Interface::Pos3d(-2. + .6*index, 3., -4.5));
        platform.poses.push_back(pose);
        scene.platforms.push_back(platform);
        MVS::Interface::Image image;
        image.name = index ? "workspace/images/right.png" : "workspace/images/left.png";
        image.ID = index ? 42 : 17;
        image.platformID = index;
        image.cameraID = 0;
        image.poseID = 0;
        scene.images.push_back(image);
    }
    for (int v = 8; v < 151; v += 6) {
        for (int u = 29; u < 192; u += 6) {
            MVS::Interface::Vertex point;
            point.X = MVS::Interface::Pos3f(-2.+(u+8.25)*5./185, 3.+(v-70.3)*5./183, .5);
            point.views.push_back({0, 1.f});
            point.views.push_back({1, 1.f});
            scene.vertices.push_back(point);
            scene.verticesColor.push_back({{70, 121, 185}});
        }
    }
    return MVS::ARCHIVE::SerializeSave(scene, argv[1]) ? 0 : 1;
}
"""


def plane_fixture(root, backend):
    for name in ("code", "data", "paper", "images", "masks"):
        (root / name).mkdir()
    source, binary = root / "fixture.cpp", root / "fixture"
    source.write_text(PLANE_SCENE, encoding="utf-8")
    sdk = backend.reader
    result = run_command([sdk["compiler"], "-std=c++17", "-O2", "-I", sdk["include"], "-I", sdk["opencv_include"],
                          str(source), "-o", str(binary)], cwd=root)
    if not result.ok:
        raise AssertionError(result.stderr)
    (root / "prepared").mkdir()
    archive = root / f.ARCHIVE
    if not run_command([str(binary), str(archive)], cwd=root).ok:
        raise AssertionError("Falha ao serializar a cena sintética.")
    pattern = 128 + 235 * gaussian_filter(np.random.default_rng(450).standard_normal((195, 280)), .9)
    v, u = np.indices((157, 199), dtype=float)
    cameras, photos, rows, inputs = {}, [], [], {}
    for i, (label, image_id) in enumerate((("left", 17), ("right", 42))):
        pixels, mask = root / "images" / f"{label}.png", root / "masks" / f"{label}.png"
        rgb = map_coordinates(pattern, [v + 8, u + 8 + i * (.6 * 185 / 5 + 1)], order=1)
        Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).convert("RGB").save(pixels)
        Image.new("L", (199, 157), 255).save(mask)
        k = np.array([[185., 0., -8.25 - i], [0., 183., 70.3], [0., 0., 1.]])
        name, model = camera(pixels.name, image_id, k, [-2. + .6 * i, 3., -4.5])
        cameras[name] = model
        photos.append(SparsePhoto(label, KnownImage(image_id, name, image_id, model.pose), model.intrinsics,
                                  pixels, mask, _sha256(pixels), _sha256(mask), 1.))
        rows.append(dict(mvs_index=i, mvs_image_id=image_id, mvs_platform_id=i, mvs_camera_id=0, mvs_pose_id=0,
                         width=199, height=157, path=f"workspace/images/{name}"))
        for link, file in ((f"workspace/images/{name}", pixels), (f"workspace/masks/{label}.mask.png", mask)):
            inputs[link] = dict(source=file.relative_to(root).as_posix(), **_file_record(file))
    inputs[f.INPUT] = dict(source=archive.name, **_file_record(archive))
    xyz = [(-2. + (u + 8.25) * 5. / 185, 3. + (v - 70.3) * 5. / 183, .5)
           for v in range(8, 151, 6) for u in range(29, 192, 6)]
    points = pd.DataFrame(xyz, columns=["x_m", "y_m", "z_m"]).assign(point_id=np.arange(len(xyz)), views="0 1")
    references, vertices = [], []
    for i in range(5):
        for order, (x, y) in enumerate(((0, 0), (.4, 0), (.4, .4), (0, .4))):
            keys = dict(building_id=f"E0{i+1}", vertex_id=order)
            vertices.append(keys | dict(ordem=order))
            references.append(keys | dict(adjusted_x_m=x - .8 + i * .65, adjusted_y_m=y + 1.7))
    prep = SimpleNamespace(
        photos={label: SimpleNamespace(crop=SimpleNamespace(offset=(0, 0)),
                                       main=SimpleNamespace(silhouette=shapely.box(4, 4, 195, 153)))
                for label in ("left", "right")}, settings=SimpleNamespace(z_min_m=0., z_max_m=1.),
        region=shapely.box(-1.2, 1.4, 3.2, 5.), context=shapely.box(-2, 1, 4, 5.6),
        references=pd.DataFrame(references), vertices=pd.DataFrame(vertices),
    )
    config = dict(experiment_id="C01", configuration_id="synthetic_plane", images=["left", "right"])
    prepared = root / "prepared"
    pd.DataFrame(dict(experiment_id=["C01"] * 3, point_id=[33, 35, 36])).to_csv(
        prepared / "08c_check_point_configurations.csv", index=False)
    c, d, e = (root / n for n in ("c.json", "d.json", f.INTERFACE_MANIFEST))
    for path in (c, d, e):
        _write_json(path, {})
    lineage = dict(plan_07c="synthetic", sparse_08d="d", sparse_manifest=d.name, sparse_manifest_sha256=_sha256(d),
                   preparation_08c="c", preparation_manifest=c.name, preparation_manifest_sha256=_sha256(c))
    sparse = SimpleNamespace(photos=photos, preparation=prep, publication=prepared)
    plan = f.DensePlan(SimpleNamespace(root=root, sparse=sparse), e, dict(configuration=config, upstream=lineage,
                       execution_id="e"), _sha256(e), f.CANDIDATE_08E, pd.DataFrame(rows), cameras, points,
                       f._raster_inventory(photos, cameras))
    return plan, config, inputs


class DenseOpenMVSIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conda = CondaSettings()
        if not cls.conda.resolve():
            raise unittest.SkipTest("Conda indisponível.")
        listing = run_command([cls.conda.resolve(), "list", "-n", cls.conda.openmvs, "^openmvs$", "--json"])
        if not listing.ok or not listing.json_output():
            raise unittest.SkipTest("OpenMVS indisponível no ambiente auxiliar.")
        cls.backend = f.audit_densifier(cls.conda)

    def test_two_textured_views_failed_dense_fusion_and_verified_refusion(self):
        with TemporaryDirectory(prefix="08f-plane-integration-") as folder:
            root = Path(folder)
            plan, config, inputs = plane_fixture(root, self.backend)
            base, upstream = root / f.DENSE / "C01", f._upstream_records(plan)
            options = f.DenseOptions(max_threads=2, max_resolution=144, min_resolution=64)
            limits = f.ResourceLimits(0, 0, timeout_seconds=40., interval_seconds=.05)
            first = f._run_native(root, base, self.backend, config, upstream, inputs, options,
                                  options.arguments(False), limits, progress=None, purpose="synthetic_control")
            review = f.analyze_pilot(plan, first, self.backend, cell_metres=.25)
            self.assertTrue(review.manifest["validation"]["depthmaps_valid"])
            self.assertTrue(review.manifest["validation"]["neighbors_verified"])
            self.assertFalse(review.manifest["validation"]["dense_cloud_produced"])
            for row in review.manifest["statistics"]["depthmaps"]:
                self.assertEqual((row["width"], row["height"]), (144, 114))
            for row in review.manifest["statistics"]["depth_diagnostics"]:
                self.assertGreater(row["valid_fraction"], .6)
                self.assertAlmostEqual(row["depth_m_median"], 5., delta=.05)
            conventional = replace(options, fusion_filter=1)
            replay = f._replay_source(review, config, upstream, inputs, self.backend, conventional.arguments(False))
            second = f._run_native(root, base, self.backend, config, upstream, inputs, conventional,
                                   conventional.arguments(False), limits, replay=replay, progress=None,
                                   purpose="synthetic_control")
            for name, record in replay["maps"].items():
                self.assertEqual(_file_record(second.directory / name), record)
                self.assertEqual(_file_record(first.directory / name), record)
            reviewed = f.analyze_pilot(plan, second, self.backend, cell_metres=.25)
            self.assertEqual(reviewed.manifest["statistics"]["depthmaps"], review.manifest["statistics"]["depthmaps"])
            self.assertTrue(reviewed.manifest["validation"]["pilot_technically_valid"])
            self.assertTrue(reviewed.manifest["validation"]["two_view_support_verified"])
            self.assertGreater(reviewed.manifest["statistics"]["dense_points"], 10_000)
            z = reviewed.manifest["statistics"]["pointcloud"]["z_m_median"]
            self.assertAlmostEqual(z, .5, delta=.05)
            self.assertFalse(f.readiness(reviewed)["inputs_ready_for_08g"])
            with self.assertRaisesRegex(ValueError, "outros produtos"):
                f.record_visual_review(reviewed, review.review_id, useful=True, notes="Plano sintético confirmado.")
            f.record_visual_review(reviewed, reviewed.review_id, useful=True, notes="Plano sintético confirmado.")
            self.assertTrue(f.readiness(reviewed)["two_view_dense_viability_demonstrated"])
            self.assertFalse(f.readiness(reviewed)["inputs_ready_for_08g"])
            policy = f.ProductionPolicy(144, 64, 1, 3, 2, 2, "Escolha explícita para testar o registro.")
            f.select_production_policy(reviewed, reviewed.review_id, policy)
            self.assertTrue(f.readiness(reviewed)["inputs_ready_for_08g"])
            f.record_visual_review(reviewed, reviewed.review_id, useful=False, notes="Revogação explícita no teste.")
            self.assertFalse(f.readiness(reviewed)["inputs_ready_for_08g"])
            self.assertFalse(f.readiness(review)["pilot_visually_approved"])

            # Check the ignored label in the real backend and show that the mode
            # 1 PLY contains the original sparse structure.
            mask = np.full((157, 199), 255, dtype=np.uint8)
            mask[:, :95] = 0
            mask_path = root / "masks/left_nontrivial.png"
            Image.fromarray(mask).save(mask_path)
            photos = [replace(plan.photos[0], mask=mask_path, mask_sha256=_sha256(mask_path),
                              valid_fraction=float((mask == 255).mean())), plan.photos[1]]
            sparse = SimpleNamespace(**(vars(plan.upstream.sparse) | dict(photos=photos)))
            masked_plan = replace(plan, upstream=SimpleNamespace(root=root, sparse=sparse),
                                  inventory=f._raster_inventory(photos, plan.cameras))
            masked_inputs = inputs | {"workspace/masks/left.mask.png":
                                      dict(source=mask_path.relative_to(root).as_posix(), **_file_record(mask_path))}
            maps_only = replace(options, fusion_mode=1)
            third = f._run_native(root, base, self.backend, config, upstream, masked_inputs, maps_only,
                                  maps_only.arguments(True), limits, progress=None, purpose="synthetic_control")
            self.assertEqual(len(f._depth_paths(third.directory, third.manifest["products"])), 2)
            masked_depth = read_depthmap(third.directory / "depth0017.dmap")
            self.assertFalse(masked_depth.valid[:, :60].any())
            self.assertTrue(masked_depth.valid[:, -65:].any())
            stages = [record["stage"] for record in third.manifest["runtime"]["stages"]]
            self.assertEqual(stages.count("geometric_refinement"), 2)
            self.assertNotIn("fusion", stages)
            self.assertEqual(len(read_dense_ply(third.directory / f.PLY, 2).xyz), len(plan.sparse_points))
            directory = root / "maps-only-analysis"
            directory.mkdir()
            summary, flags, *_ = f._diagnose(masked_plan, third, directory, self.backend, .25, f.ConsistencySettings())
            self.assertTrue(flags["depthmaps_valid"])
            self.assertTrue(flags["camera_geometry_preserved"])
            self.assertFalse(flags["dense_cloud_produced"])
            self.assertEqual(summary["ply_role"], "sparse_export_in_maps_only_mode")


if __name__ == "__main__":
    unittest.main()
