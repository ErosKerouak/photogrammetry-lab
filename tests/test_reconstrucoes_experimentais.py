"""08G state, publication and three-view fixed-pose integration controls."""

import ast
import json
import struct
import unittest
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import shapely
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from photogrammetry_lab import reconstrucoes_experimentais as g
from photogrammetry_lab import reconstrucao_sfm as d
from photogrammetry_lab import interface_openmvs as e
from photogrammetry_lab import reconstrucao_densa as f
from photogrammetry_lab.analise_densa import height_extremes, pointcloud_diagnostics, read_dense_ply
from photogrammetry_lab.camera_colmap import KnownImage, project_pinhole
from photogrammetry_lab.mapas_profundidade import DepthMap, ConsistencySettings
from photogrammetry_lab.sfm_environment import CondaSettings


class MultiviewTests(unittest.TestCase):
    def test_native_ply_with_two_to_six_distinct_views(self):
        with TemporaryDirectory() as workspace:
            path = Path(workspace) / "native.ply"
            header = (b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float32 x\n"
                      b"property float32 y\nproperty float32 z\nproperty list uint8 uint32 view_indices\n"
                      b"property list uint8 float32 view_weights\nend_header\n")
            for n in range(2, 7):
                with self.subTest(n=n):
                    rows = [struct.pack(f"<3fB{count}IB{count}f", 1., 2., 3., count,
                                        *range(count), count, *([1.] * count)) for count in (2, n, n)]
                    path.write_bytes(header + b"".join(rows))
                    cloud = read_dense_ply(path, n)
                    model = SimpleNamespace(pose=e.mvs_pose(np.eye(3), [0., 0., 0.]),
                                            intrinsics=e.mvs_intrinsics_in_colmap(np.eye(3), 30, 30))
                    report, support = pointcloud_diagnostics(cloud, {str(i): model for i in range(n)}, block_size=2)
                    self.assertEqual(report["exact_duplicate_records"], 2)
                    self.assertEqual(support.points.sum(), 3)
                    self.assertEqual(support.points.iat[n], 3 if n == 2 else 2)
                    self.assertEqual(report["points_behind_associated_views"], 0)
            invalid = struct.pack("<3fB2IB2f", 1., 2., 3., 2, 0, 6, 2, 1., 1.)
            path.write_bytes(header + invalid * 3)
            with self.assertRaisesRegex(ValueError, "fora da cena"):
                read_dense_ply(path, 6)

    def test_reciprocal_comparisons_only_for_the_effective_neighborhood(self):
        k = np.array([[40., 0., 16.], [0., 40., 14.], [0., 0., 1.]])
        maps = {i: DepthMap(Path("test"), f"{i}.png", (32, 30), (i,), k, np.eye(3),
                            np.array([i / 50., 0., 0.]), (4., 6.), np.full((30, 32), 5.)) for i in (17, 42, 56)}
        edges = pd.DataFrame(dict(reference_id=[17, 42, 17, 56], neighbor_id=[42, 56, 56, 42],
                                  used_for_dmap=[True, True, False, True]))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "samples.csv.gz"
            pairs, previews = f._compare_maps(maps, edges, ConsistencySettings(sample_limit=150), path, preview_limit=10)
            self.assertEqual({(row["reference_id"], row["target_id"]) for row in pairs},
                             {(17, 42), (42, 17), (42, 56), (56, 42)})
            self.assertTrue(all(row["consistent"] > 0 for row in pairs))
            self.assertEqual(len(pd.read_csv(path)), 600)
            self.assertTrue(all(len(preview) == 10 for preview in previews))

    def test_extreme_heights_are_counted_without_altering_the_cloud(self):
        points = np.column_stack([np.arange(101) / 2, np.zeros(101), np.arange(101, dtype=float)])
        intact = points.copy()
        heights, grid = height_extremes(points, block_size=7)
        self.assertEqual((heights["z_p01_m"], heights["z_p25_m"], heights["z_p99_m"], heights["z_range_m"]),
                         (1., 25., 99., 100.))
        self.assertEqual(dict(zip(grid["tail"], grid.points, strict=True)), {"below_p01": 1, "above_p99": 1})
        np.testing.assert_array_equal(points, intact)


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix="08g-test-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in ("code", "data", "paper"):
            (self.root / name).mkdir()
        self.batch = SimpleNamespace(root=self.root, configurations=pd.DataFrame({"experiment_id": ["C01", "C02", "C03"]}),
                                     policy=None, policy_blocker="política indisponível")

    def test_modes_default_to_read_only_and_unapproved_policy_blocks_even_sparse(self):
        path = Path(__file__).resolve().parents[1] / "code/08g-reconstrucoes_experimentais.ipynb"
        notebook = json.loads(path.read_text())
        code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        self.assertIn('MODE = "plan"', code)
        self.assertIn("PUBLISH_ARTICLE = True", code)
        self.assertFalse(any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                             for node in ast.walk(ast.parse(code))))
        with patch.object(g, "_Processors") as workers:
            with self.assertRaisesRegex(ValueError, "política indisponível"):
                g.run_batch(self.batch, mode="sparse", experiments=("C02",))
            workers.assert_not_called()
        with self.assertRaisesRegex(ValueError, "07C"):
            g.select_experiments(self.batch, ("C09",))
        self.assertFalse((self.root / g.EXPERIMENTS).exists())

    def test_batch_order_failure_resume_and_global_shortage(self):
        requested = ("C03", "C02")
        method = SimpleNamespace(options=f.DenseOptions(), sparse_settings=d.SparseSettings())
        budget = pd.DataFrame(dict(experiment_id=list(requested)))
        called = []

        def phase(batch, worker, name, mode, budget, limits, **kwargs):
            called.append((name, mode))
            if name == "C03":
                raise ValueError("problema local")

        def state(batch, experiment):
            return g.ExperimentState(experiment, event=g._latest_event(batch, experiment))

        with (patch.object(g, "_require_policy", return_value=method), patch.object(g, "resource_plan", return_value=budget),
              patch.object(g, "_process_experiment", side_effect=phase), patch.object(g, "inspect_experiment", side_effect=state)):
            result = g.run_batch(self.batch, mode="resume", experiments=requested, progress=None)
        self.assertEqual(called, [("C03", "resume"), ("C02", "resume")])
        self.assertEqual(result.state.tolist(), ["failed", "pending"])
        with (patch.object(g, "_require_policy", return_value=method), patch.object(g, "resource_plan", return_value=budget),
              patch.object(g, "_process_experiment", side_effect=g.ResourceShortage("disco")),
              patch.object(g, "inspect_experiment", side_effect=state)):
            result = g.run_batch(self.batch, mode="dense", experiments=requested, progress=None)
        self.assertEqual(result.experiment_id.tolist(), ["C03"])
        self.assertEqual(g._latest_event(self.batch, "C03")["category"], "resources")

    def test_resource_limits_prevent_launch_and_preserve_previous_outputs(self):
        budget = dict(sparse_workspace_estimate_bytes=100, dense_workspace_estimate_bytes=500,
                      sparse_ram_estimate_bytes=50, dense_ram_estimate_bytes=150, analysis_ram_estimate_bytes=80)
        previous = self.root / "preserved.json"
        previous.write_text("old")
        with (patch.object(f, "resource_snapshot", return_value={"disk_free_bytes": 0, "ram_available_bytes": 1000}),
              patch.object(g, "_event"), patch.object(g, "_failure_artifacts"),
              patch.object(g, "perf_counter", return_value=0)):
            with self.assertRaisesRegex(g.ResourceShortage, "Disco"):
                g._run_phase(self.batch, "C02", "dense", budget, g.BatchLimits(), lambda: previous.unlink(), progress=None)
        with patch.object(f, "resource_snapshot", return_value={"disk_free_bytes": 10**12, "ram_available_bytes": 20}):
            with self.assertRaisesRegex(g.ResourceShortage, "RAM"):
                g._check_resources(self.root, budget, g.BatchLimits(), "sparse")
        self.assertEqual(previous.read_text(), "old")

    def test_review_binds_the_ids_and_keeps_previous_manifests_immutable(self):
        folder = self.root / d.SPARSE / "C02" / ("1" * 32)
        folder.mkdir(parents=True)
        (folder / "audit.csv").write_text("points\n4\n")
        path = folder / d.MANIFEST
        manifest = dict(configuration={"experiment_id": "C02"}, execution_id=folder.name, review_id="a" * 64,
                        statistics={"points": 4}, products={"audit.csv": d._file_record(folder / "audit.csv")})
        d._write_json(path, manifest)
        digest = d._sha256(path)
        openmvs_plan = e.OpenMVSPlan(self.root, SimpleNamespace(ready=True), path,
                                    manifest | {"visual_approval_recorded": False}, digest, {})
        state = g.ExperimentState("C02", sparse=openmvs_plan)
        item = g.ReviewItem("C02", "sparse", path, digest, "a" * 64, (), {})
        with patch.object(g, "inspect_experiment", return_value=state):
            with self.assertRaisesRegex(ValueError, "Identificador"):
                g.record_reviews(self.batch, (item,), {"C02": dict(review_id="b" * 64, status="approved", notes="Revisado.")})
            records = g.record_reviews(self.batch, (item,),
                                       {"C02": dict(review_id=item.review_id, status="approved_with_limitations",
                                                    notes="Cobertura localizada.")})
            self.assertTrue(records["C02"].is_file())
        actual_path, record = g.latest_decision(path, manifest, "sparse")
        approved = e.OpenMVSPlan(self.root, openmvs_plan.sparse, path, manifest, digest, {}, (actual_path, record))
        self.assertTrue(approved.ready)
        self.assertEqual(approved.approved_review_id, item.review_id)
        self.assertEqual(d._sha256(path), digest)

    def test_incompatible_input_or_settings_cannot_reuse_sparse_snapshot(self):
        path = self.root / d.SPARSE / "C02" / ("a" * 32) / d.MANIFEST
        path.parent.mkdir(parents=True)
        baseline = d.SparseSettings()
        self.batch.policy = SimpleNamespace(sparse_settings=baseline, sparse=SimpleNamespace(manifest={"backend_sha256": "cpu"}))
        inputs = {"preparation_manifest_sha256": "current"}
        plan = SimpleNamespace(experiment="C02", manifest_sha256="current")
        record = dict(upstream=inputs, settings=asdict(baseline), backend_sha256="cpu")
        with patch.object(e, "load_openmvs_plan", return_value=object()) as read:
            d._write_json(path, record | dict(settings=asdict(baseline) | {"threads": 7}))
            self.assertIsNone(g._sparse_input(self.batch, plan)[0])
            d._write_json(path, record | dict(upstream={"preparation_manifest_sha256": "other"}))
            self.assertIsNone(g._sparse_input(self.batch, plan)[0])
            read.assert_not_called()
            d._write_json(path, record)
            self.assertIsNotNone(g._sparse_input(self.batch, plan)[0])
            read.assert_called_once()

    def test_adopted_native_c01_never_enters_any_processing_stage(self):
        adoption = g.ExperimentState("C01", adopted=True, policy_verified=True)
        with (patch.object(g, "inspect_experiment", return_value=adoption),
              patch.object(g, "_run_phase") as stage):
            self.assertIs(g._process_experiment(self.batch, None, "C01", "resume", {}, g.BatchLimits(),
                                                progress=None, rerun=True), adoption)
            stage.assert_not_called()

    def test_consolidation_verifies_products_and_references(self):
        path = self.root / "approved.json"
        path.write_text("approved")
        execution_id = "e" * 32
        directory = self.root / g.EXPERIMENTS / execution_id
        directory.mkdir(parents=True)
        entry = g._reference(self.root, path)
        pd.DataFrame([entry]).to_csv(directory / "08g_product_inventory.csv", index=False)
        request = dict(planning_sources={}, publications={"C01": {"dense": entry}}, policy_sources={})
        d._write_json(directory / g.MANIFEST, dict(
            schema=1, execution_id=execution_id, run_path=directory.relative_to(self.root).as_posix(),
            request=request, request_id=g.identity(request), products=d._products(directory),
        ))
        verified = g.load_consolidation(self.root, execution_id)
        self.assertEqual(verified.table("product_inventory").path.tolist(), ["approved.json"])
        self.assertFalse((directory / path.name).exists())
        path.write_text("altered")
        with self.assertRaisesRegex(ValueError, "alterada"):
            g.load_consolidation(self.root, execution_id)

    def test_partial_macros_use_only_the_approved_experiment(self):
        self.batch.policy = SimpleNamespace(options=f.DenseOptions(fusion_filter=1),
                                            arguments={"--number-views-fuse": 2})
        cases = ["C01", "C02"]
        tables = {
            "view_support": pd.DataFrame(dict(experiment_id=cases, distinct_views=[2, 2], fraction=[1., 1.])),
            "resource_summary": pd.DataFrame(dict(experiment_id=cases, sparse_seconds=[1., 2.], dense_seconds=[6., 7.],
                                                   total_recorded_seconds=[8., 9.], dense_peak_rss_bytes=[10, 11],
                                                   native_bytes=[12, 13])),
            "sparse_summary": pd.DataFrame(dict(experiment_id=cases, points=[21, 23], rmse_px=[.3, .5], median_px=[.2, .4])),
            "dense_summary": pd.DataFrame(dict(experiment_id=cases, nominal_images=[2, 2],
                                               effective_images=[2, 2], dense_points=[34, 37])),
            "coverage_summary": pd.DataFrame(dict(experiment_id=cases, region=["main", "main"],
                                                  density_per_m2=[.8, .9], cell_occupancy_fraction=[.5, .6])),
        }
        g._write_macros(self.root, self.batch, tables, dict(completed_ids=["C01"], expected_experiments=8,
                                                           completed_experiments=1, inputs_ready_for_08h=False))
        self.assertIn("Parcial", (self.root / "variables/08g_result_status.tex").read_text())
        self.assertIn(r"\sfmExperimentsCOneDensePoints", (self.root / "variables/08g_c01_dense_points.tex").read_text())
        self.assertFalse(list((self.root / "variables").glob("08g_c02_*.tex")))


def three_view_fixture(folder):
    width, height = 199, 157
    images, masks = folder / "images", folder / "masks"
    images.mkdir()
    masks.mkdir()
    texture = 128 + 230 * gaussian_filter(np.random.default_rng(859).standard_normal((194, 285)), .8)
    y, x = np.indices((height, width), dtype=float)
    xyz = np.array([((u + 8.25) * 5. / 185, (v - 70.3) * 5. / 183, .5)
                    for u in range(53, 190, 6) for v in range(8, 151, 6)])
    photos, keypoints, rows, pairs = [], {}, [], []
    for j, key in enumerate((17, 42, 56)):
        label = f"synthetic_{key}"
        image, mask = images / (label + ".png"), masks / (label + ".png")
        shifted = map_coordinates(texture, [y + 8, x + 8 + j * (.6 * 185 / 5 + 1)], order=1)
        Image.fromarray(np.clip(shifted, 0, 255).astype("uint8")).convert("RGB").save(image)
        Image.new("L", (width, height), 255).save(mask)
        k = np.array([[185., 0., -8.25 - j], [0., 183., 70.3], [0., 0., 1.]])
        intrinsics = e.mvs_intrinsics_in_colmap(k, width, height)
        pose = e.mvs_pose(np.eye(3), [.6 * j, 0., -4.5])
        photos.append(d.SparsePhoto(label, KnownImage(key, image.name, key, pose), intrinsics, image, mask,
                                    d._sha256(image), d._sha256(mask), 1.))
        keypoints[image.name] = project_pinhole(pose.world_to_camera(xyz), intrinsics).astype("float32").tolist()
    for first, second in combinations(photos, 2):
        a, b = first.known.image_id, second.known.image_id
        # The transitive AB–BC path is the only connection to several of the
        # three-view tracks. The remaining points belong to AB only.
        step = 1 if b == 42 else 2 if a == 42 else 4
        pair = [(i, i) for i in range(0, len(xyz), step)]
        rows.extend((a, b, i, j, *keypoints[first.known.name][i], *keypoints[second.known.name][j], 1) for i, j in pair)
        pairs.append(dict(image_id1=a, image_id2=b, matches=pair))
    matches = pd.DataFrame(rows, columns=[*d.PAIRS, *d.INDICES, "u1_px", "v1_px", "u2_px", "v2_px", "ransac_inlier"])
    return photos, keypoints, matches, pairs


class ExternalMultiviewIntegration(unittest.TestCase):
    def test_three_textured_views_with_variable_tracks_conversion_and_dense_support(self):
        conda = CondaSettings()
        colmap = d.inspect_pycolmap(conda)
        interop = e.inspect_openmvs(conda)
        if colmap["status"] == "not_run" or interop["status"] == "not_run":
            self.skipTest("O ambiente auxiliar PyCOLMAP ou OpenMVS está indisponível.")
        if interop["reader"] is None:
            self.skipTest("O leitor SDK OpenMVS é necessário para a inspeção de visibilidade.")
        self.assertEqual(colmap["status"], "passed")
        backend = f.audit_densifier(conda)
        with TemporaryDirectory(prefix="08g-three-views-") as workspace:
            root = Path(workspace)
            photos, keypoints, matches, pairs = three_view_fixture(root)
            settings = d.SparseSettings(threads=2)
            samples = d._samples(photos)
            d._export_seed(root / "known_model", photos)
            d._run_worker(root, "prepare", {"samples": samples}, conda, 45)
            d._run_worker(root, "synthetic_matches", dict(keypoints=keypoints, pairs=pairs), conda, 45)
            diagnostics, known, _ = d.verify_epipolar(matches, photos, settings.sampson_px)
            diagnostics.to_csv(root / "08d_epipolar_diagnostics.csv", index=False)
            d._run_worker(root, "verify", dict(known_pairs=known), conda, 45)
            result = d._run_worker(root, "triangulate", dict(samples=samples, images="images",
                                                            **d._triangulation_request(settings)), conda, 45)
            self.assertEqual(result["method"], "estimate_triangulation")
            self.assertTrue(d.camera_preservation(result["model"], photos, samples).passed.all())
            tracks = pd.read_csv(root / "observations.csv")
            self.assertEqual(set(tracks.groupby("point_id").size()), {2, 3})
            self.assertFalse(tracks.duplicated(["point_id", "image_id"]).any())
            duplicated = pd.concat([tracks, tracks.iloc[[0]]], ignore_index=True)
            with self.assertRaisesRegex(ValueError, "duplicadas"):
                d._reprojection_diagnostics(pd.read_csv(root / "08d_sparse_points.csv"), duplicated, photos, settings)

            work = root / "conversion"
            work.mkdir()
            links = e.prepare_workspace(work, root / "sparse_model", photos, root)
            options = e.InterfaceOptions()
            (work / "diagnostics").mkdir()
            source = e._inspect_colmap(work, root / "sparse_model", "source", conda, 45)
            e._interface(work, "import", conda, options, 45)
            scene = e._inspect_scene(work, interop, 45)
            e._interface(work, "export", conda, options, 45)
            returned = e._inspect_colmap(work, work / e.ROUNDTRIP / "sparse", "exported", conda, 45)
            audit = e.validate_conversion(work, source, returned, scene, photos, stored_order=True)
            self.assertEqual(audit["associations"], len(tracks))
            self.assertEqual(set(audit["track_lengths"]), {"2", "3"})

            rows, cameras = e._scene_images(work, photos, scene)
            small_points = pd.read_csv(work / f.SCENE_TABLES / "scene_points.csv")
            prep = SimpleNamespace(
                photos={p.label: SimpleNamespace(crop=SimpleNamespace(offset=(0, 0)),
                       main=SimpleNamespace(silhouette=shapely.box(5, 5, 193, 151))) for p in photos},
                settings=SimpleNamespace(z_min_m=0., z_max_m=1.),
                region=shapely.box(1.8, -1.6, 5., 1.7), context=shapely.box(1.3, -2., 5.4, 2.),
                references=pd.DataFrame(columns=["building_id", "vertex_id", "adjusted_x_m", "adjusted_y_m"]),
                vertices=pd.DataFrame(columns=["building_id", "vertex_id", "ordem"]),
            )
            config = dict(experiment_id="C03", configuration_id="synthetic_three", images=[p.label for p in photos])
            pd.DataFrame(dict(experiment_id=["C03"] * 3, point_id=[33, 35, 36])).to_csv(
                root / "08c_check_point_configurations.csv", index=False)
            model = work / e.ARCHIVE
            records = {name: entry for name, entry in links.items() if not name.startswith("workspace/sparse")}
            records[f.INPUT] = g._reference(root, model)
            records[f.INPUT]["source"] = records[f.INPUT].pop("path")
            manifest_path = work / e.MANIFEST
            d._write_json(manifest_path, {})
            dense_input = f.DensePlan(
                SimpleNamespace(root=root, sparse=SimpleNamespace(photos=photos, preparation=prep, publication=root)),
                manifest_path, dict(statistics=audit, configuration=config), d._sha256(manifest_path), f.CANDIDATE_08E,
                rows, cameras, small_points, f._raster_inventory(photos, cameras),
            )
            dense_options = f.DenseOptions(max_threads=2, max_resolution=144, min_resolution=64, fusion_filter=1)
            native = f._run_native(root, root / f.DENSE / "C03", backend, config, {}, records, dense_options,
                                   dense_options.arguments(False), f.ResourceLimits(0, 0, 40., .05),
                                   progress=None, purpose="synthetic_control")
            analysis = root / "diagnostics_08g"
            analysis.mkdir()
            summary, flags, *_ = f._diagnose(dense_input, native, analysis, backend, .25, ConsistencySettings(sample_limit=6000))
            self.assertTrue(flags["camera_geometry_preserved"])
            self.assertTrue(flags["minimum_view_support_verified"])
            self.assertTrue(flags["dense_technically_valid"])
            self.assertEqual(summary["effective_images"], 3)
            support = pd.read_csv(analysis / "diagnostics/08f_view_support.csv")
            self.assertGreater(support.loc[support.distinct_views.eq(3), "points"].sum(), 0)
            self.assertEqual(support.loc[support.distinct_views.lt(2), "points"].sum(), 0)
            self.assertEqual(len(pd.read_csv(analysis / "diagnostics/08f_reserved_checks.csv")), 3)


if __name__ == "__main__":
    unittest.main()
