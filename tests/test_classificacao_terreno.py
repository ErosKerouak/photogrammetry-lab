"""Exercise the real PDAL stages and the 09B record, review and catalog contracts."""

from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, SkipTest
from unittest.mock import patch

import numpy as np
import shapely

import test_terreno_09a as fixture
from photogrammetry_lab import catalogo_produtos as catalog
from photogrammetry_lab import classificacao_terreno as stage
from photogrammetry_lab import diagnosticos_classificacao as diag
from photogrammetry_lab import interface_pdal as pdal
from photogrammetry_lab import revisao_classificacao as review
from photogrammetry_lab import sementes_terreno as seeds
from photogrammetry_lab import etapa_09a as characterization
from photogrammetry_lab.caracterizacao_terreno import MetricGrid
from photogrammetry_lab.visualizacao_terreno import Profile


def surface(slope=(0, 0)):
    rng = np.random.default_rng(37)
    x, y = np.meshgrid(np.arange(45) + 0.3, np.arange(45) + 0.3)
    z = 2 + slope[0] * x + slope[1] * y + rng.normal(0, 0.004, x.shape)
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))


def local_grid_fixture(xyz, *, side=15):
    polygon = shapely.box(0, 0, side, side)
    grid = MetricGrid(1.0, (0.0, 0.0), polygon, polygon)
    arrays, _, _, _ = fixture.characterize_points(xyz, grid)
    _, keys = grid.point_cells(xyz[:, :2], arrays["context_area"])
    points = pdal.point_records(xyz, np.arange(len(xyz), dtype=np.uint64) + (1 << 32))
    return grid, points, keys, arrays


def dense_low_fixture():
    grade, elevation = (0.40, -0.18), 3.0
    base = np.vstack([fixture.patch_surface(i, j, grade, elevation) for i in range(15) for j in range(15)])
    dense = np.tile(fixture.patch_surface(7, 7, grade, elevation - 35), (4, 1))
    moderate = np.tile(fixture.patch_surface(4, 4, grade, elevation - 7), (4, 1))
    edge = np.tile(fixture.patch_surface(0, 0, grade, elevation - 40), (2, 1))
    return base, dense, moderate, edge


class PDALIntegrationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.backend = pdal.inspect_pdal(os.environ.get("PHOTOGRAMMETRY_PDAL_ENV", "pdal-test"))
        except RuntimeError as failure:
            if any(message in str(failure) for message in ("EnvironmentNameNotFound", "No module named 'pdal'",
                                                            "Conda executable not found")):
                raise SkipTest(str(failure)) from failure
            raise

    def run_pdal(self, xyz, candidate):
        with TemporaryDirectory() as folder:
            source, result = Path(folder) / "source.npy", Path(folder) / "classes.npy"
            points = pdal.point_records(xyz, np.arange(len(xyz), dtype=np.uint64) + (1 << 32))
            np.save(source, points, allow_pickle=False)
            evidence = self.backend.classify(source, result, stage.CANDIDATES[candidate])
            self.assertEqual(evidence["points"], len(xyz))
            self.assertTrue(evidence["point_identity_verified"])
            np.testing.assert_array_equal(np.load(source), points)
            return np.load(result)

    def test_flat_inclined_and_duplicate_records(self):
        for slope in ((0.0, 0.0), (0.13, 0.08)):
            with self.subTest(slope=slope):
                base = surface(slope)
                xyz = np.vstack((base, base[[0, 12, 3]]))
                classes = self.run_pdal(xyz, "A")
                self.assertGreater((classes == 2).mean(), 0.97)
                np.testing.assert_array_equal(classes[-3:], classes[[0, 12, 3]])

    def test_roof_walls_and_missing_ground_under_building(self):
        xyz = surface()
        roof = ((xyz[:, :2] >= 16) & (xyz[:, :2] < 25)).all(axis=1)
        xyz[roof, 2] += 8
        wall = np.column_stack((np.full(40, 16.), np.full(40, 17.7), np.linspace(2.1, 9.9, 40)))
        classes = self.run_pdal(np.vstack((xyz, wall)), "B")
        self.assertGreater((classes[:len(xyz)][roof] == 1).mean(), 0.9)
        self.assertGreater((classes[-40:] == 1).mean(), 0.8)
        self.assertGreater((classes[:len(xyz)][~roof] == 2).mean(), 0.9)

    def test_isolated_low_point_and_limitation_for_dense_low_group(self):
        base = surface()
        isolated = (4.9, 4.1, -10.0)
        cluster = [(6.1, 16.1, -14.0), (6.11, 16.2, -14.01), (6.12, 16.2, -14.02)]
        xyz = np.vstack((base, isolated, cluster))
        labels = self.run_pdal(xyz, "B")
        self.assertEqual(labels[len(base)], 7)
        self.assertTrue(np.all(labels[-3:] != 7))
        self.assertGreater((labels[:len(base)] == 2).mean(), 0.9)
        self.assertTrue(self.backend.report["synthetic_probe"]["matches_smrf_without_noise"])

    def test_local_populations_keep_native_labels_but_are_excluded_from_the_real_pipeline(self):
        base, dense, moderate, edge = dense_low_fixture()
        grid, points, keys, arrays = local_grid_fixture(np.vstack((base, dense, moderate, edge)))
        prepared = points, keys, keys, None, arrays
        plan = SimpleNamespace(terrain=SimpleNamespace(grid=grid), backend=self.backend)
        for candidate, expected in (("E", len(dense)), ("F", len(dense) + len(moderate))):
            with self.subTest(candidate=candidate), TemporaryDirectory() as folder:
                work = Path(folder)
                np.save(work / "points.npy", points)
                request = dict(method=stage._method(candidate), pipeline=stage.CANDIDATES[candidate])
                labels, worker, supplement, layers = stage._run_pdal(plan, work, request, prepared)
                self.assertTrue(worker["point_identity_verified"])
                self.assertEqual(worker["points"], len(points) - expected)
                self.assertEqual(supplement["excluded_points"], expected)
                self.assertTrue(np.all(labels[len(base):len(base) + expected] == stage.LOCAL_NOISE))
                self.assertFalse(np.any(labels[:len(base)] == stage.LOCAL_NOISE))
                self.assertFalse(np.any(labels[-len(edge):] == stage.LOCAL_NOISE))
                self.assertTrue(np.isnan(layers["local_reference_m"][keys[-1]]))
                np.testing.assert_array_equal(np.load(work / "points.npy"), points)


class PointContractTests(TestCase):
    def test_restores_reordered_ids_and_rejects_duplicate_missing_or_changed_records(self):
        data = pdal.point_records(np.array([(1.0, 2.0, 3.0), (1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]), [3, 10, 11])
        output = data.copy()
        output["Classification"] = [2, 7, 1]
        classes, same_order = pdal.restore_classes(data, [output[[2, 0]], output[[1]]], (1, 2, 7))
        self.assertFalse(same_order)
        np.testing.assert_array_equal(classes, [2, 7, 1])
        for bad_outputs in ([output[:2]], [output[[0, 0, 1]]], [output[:2], output[1:]]):
            with self.subTest(bad_outputs=bad_outputs), self.assertRaises(ValueError):
                pdal.restore_classes(data, bad_outputs, (1, 2, 7))
        output["Z"][1] += 0.01
        with self.assertRaisesRegex(ValueError, "alterou coordenadas"):
            pdal.restore_classes(data, [output], (1, 2, 7))

    def test_preserves_rejections_and_nonprocessed_records(self):
        keep = np.array([True, False, True, True, False, True])
        labels = stage.native_labels(keep, np.array([0, 3, 5]), np.array([2, 7, 1], dtype=np.uint8))
        np.testing.assert_array_equal(labels, [2, 255, 0, 7, 255, 1])
        with self.assertRaises(ValueError):
            stage.native_labels(keep, np.array([1]), np.array([2], dtype=np.uint8))

    def test_metrics_count_gaps_without_fill_and_flag_low_terrain(self):
        polygon = shapely.box(0.0, 0.0, 9.0, 9.0)
        grid = MetricGrid(1.0, (0.0, 0.0), shapely.box(1, 1, 8, 8), polygon)
        points = surface()
        points = points[(points[:, :2] < 9).all(axis=1)]
        points = np.vstack((points, (3.6, 3.6, -10.0)))
        arrays, _, _, _ = fixture.characterize_points(points, grid)
        rows, context = grid.point_cells(points[:, :2], arrays["context_area"])
        in_main, main_keys = grid.point_cells(points[rows, :2], arrays["main_area"], grid.main)
        main = np.full(len(points), -1)
        main[in_main] = main_keys
        labels = np.full(len(points), 2, dtype=np.uint8)
        labels[:-1][((points[:-1, :2] > 5) & (points[:-1, :2] < 8)).all(axis=1)] = 1
        results, layers = stage.classification_metrics(grid, pdal.point_records(points), context, main, labels,
                                                       arrays, bin_metres=0.25, max_threads=1)
        self.assertGreater(results["main"]["coverage"]["largest_gap_m2"], 0)
        self.assertEqual(results["context"]["classes"]["2"]["heights"]["min"], -10.0)
        self.assertGreater(results["main"]["lower_alert_points"], 0)
        self.assertEqual(layers["context_class_2"].sum(), np.count_nonzero(labels == 2))

    def test_local_reference_preserves_a_lower_corridor_under_elevated_surfaces(self):
        base = np.vstack([fixture.patch_surface(i, j, elevation=2.0 if j == 7 else 16.0)
                          for i in range(15) for j in range(15)])
        elevated = np.vstack([fixture.patch_surface(i, 7, elevation=16.0)[:5] for i in range(5, 10)])
        xyz = np.vstack((base, elevated))
        grid, points, keys, arrays = local_grid_fixture(xyz)
        low = (xyz[:, 2] == 2.0) & (xyz[:, 0] >= 2) & (xyz[:, 0] < 13)
        for candidate, tolerance in stage.LOCAL_TOLERANCES.items():
            with self.subTest(candidate=candidate):
                layers = stage.local_reference(grid, arrays, tolerance)
                self.assertTrue(np.all(layers["local_median_p10_m"][keys[low]] > 2 + tolerance))
                np.testing.assert_allclose(layers["local_reference_m"][keys[low]], 2.0)
                self.assertFalse(np.any(layers["local_reference_m"][keys] - points["Z"] > tolerance))

    def test_local_reference_abstains_in_a_neighborhood_with_separated_medians(self):
        base = np.vstack([np.vstack((fixture.patch_surface(i, j, elevation=2.0)[:5],
                                     fixture.patch_surface(i, j, elevation=16.0)))
                          for i in range(15) for j in range(15)])
        grid, _, keys, arrays = local_grid_fixture(np.vstack((base, (7.4, 7.6, -19.0))))
        for tolerance in stage.LOCAL_TOLERANCES.values():
            layers = stage.local_reference(grid, arrays, tolerance)
            self.assertTrue(layers["local_reference_ambiguous"][keys[-1]])
            self.assertTrue(np.isnan(layers["local_reference_m"][keys[-1]]))


class WorkflowTests(TestCase):
    def setUp(self):
        self.fixture = fixture.TerrainWorkflowTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.terrain = self.fixture.plan
        self.paths = self.terrain.paths

    def plan(self):
        class Backend:
            environment = "synthetic-io"
            signature = {"pdal": "synthetic-io"}
            report = {"pipeline_validated": True}

            def classify(self, points_path, output_path, stages):
                points = np.load(points_path)
                np.save(output_path, np.full(len(points), 2, dtype=np.uint8))
                return dict(points=len(points), point_identity_verified=True, elapsed_seconds=0, peak_rss_bytes=0)

        analyses, _ = characterization.run_characterizations(self.terrain, stage.EXPERIMENTS, progress=None)
        return stage.ClassificationPlan(self.terrain, analyses, Backend(), (), 1)

    def test_characterization_readiness_is_independent_of_seed_reviews(self):
        plan = self.plan()
        _, summary, _ = seeds.stage_status(self.terrain)
        self.assertTrue(summary["inputs_ready_for_09b_automatic"])
        self.assertFalse(summary["inputs_ready_for_09b_seed_based"])
        self.assertFalse(summary["inputs_ready_for_09b"])
        self.assertTrue(plan.inputs_ready)
        with patch.object(stage, "plan_characterization", return_value=self.terrain), patch.object(
            pdal, "inspect_pdal", side_effect=RuntimeError("missing PDAL"),
        ):
            blocked = stage.plan_classification(self.paths.root)
        with self.assertRaisesRegex(ValueError, "missing PDAL"):
            stage.classify_experiments(blocked, ("C01",), ("B",), progress=None)
        self.assertFalse(plan.data.exists())

    def test_reuse_independence_original_attributes_and_diagnostic_separation(self):
        plan = self.plan()
        results, _ = stage.classify_experiments(plan, ("C01", "C02"), ("A", "B"), progress=None)
        with patch.object(stage, "_prepare", side_effect=AssertionError("unexpected full scan")):
            reused, _ = stage.classify_experiments(plan, ("C01",), ("A", "B"), progress=None)
        self.assertEqual(results["C01", "B"].id, reused["C01", "B"].id)
        self.assertNotEqual(results["C01", "B"].id, results["C02", "B"].id)
        ground = results["C01", "B"].directory / stage.CLASS_FILE
        blocks = list(stage.iter_ground_points(self.terrain, "C01", product=ground))
        indices = np.concatenate([block.indices for block in blocks])
        self.assertEqual(len(indices), 499)
        self.assertEqual(indices[-1], 498)
        self.assertIn("view_weights", blocks[0].attributes)
        profile = Profile("trecho", (0.1, 0.2), (4.5, 0.2), 0.5, "synthetic")
        report = diag.classification_report(plan, {("C01", "B"): results["C01", "B"]}, profiles=(profile,))
        self.assertTrue(report.directory.is_relative_to(plan.diagnostics))
        self.assertTrue((report.directory / "figures/09b-trecho.pdf").is_file())
        self.assertTrue((report.directory / "tables/trecho.csv").is_file())
        self.assertTrue(ground.is_relative_to(plan.data))
        with self.assertRaisesRegex(ValueError, "aprovadas"):
            diag.publish_classification(plan)

    def test_known_historical_fingerprint_preserves_exact_a_to_d_products(self):
        plan = self.plan()
        method = stage._method
        with patch.object(stage, "_method", side_effect=lambda candidate=None: method(candidate) | stage.HISTORICAL_METHOD_HASHES):
            historical, _ = stage.classify_experiments(plan, ("C01",), ("A", "B", "C", "D"), progress=None)
        before = {run.path: run.path.read_bytes() for run in historical.values()}
        new, _ = stage.classify_experiments(plan, ("C01",), ("E", "F"), progress=None)
        self.assertEqual(set(new), {("C01", "E"), ("C01", "F")})
        for (_, candidate), saved in historical.items():
            self.assertEqual(stage.load_classification(plan, "C01", candidate).id, saved.id)
            self.assertEqual(saved.path.read_bytes(), before[saved.path])
        data = historical["C01", "B"].directory / stage.CLASS_FILE
        altered = np.load(data)
        altered[0] = 1
        np.save(data, altered)
        with self.assertRaises(ValueError):
            stage.load_classification(plan, "C01", "B")

    def test_an_unknown_fingerprint_cannot_be_loaded_as_historical(self):
        plan = self.plan()
        method = stage._method
        with patch.object(stage, "_method", side_effect=lambda candidate=None: method(candidate) | {"analysis_sha256": "0" * 64}):
            stage.classify_experiments(plan, ("C01",), ("B",), progress=None)
        self.assertIsNone(stage.load_classification(plan, "C01", "B"))

    def test_consolidated_review_catalog_and_publication_require_current_approval(self):
        plan = self.plan()
        results, _ = stage.classify_experiments(plan, stage.EXPERIMENTS, ("B",), progress=None)
        ids = {name: results[name, "B"].id for name in stage.EXPERIMENTS}
        decision = {name: "approved" for name in ids}
        with self.assertRaises(ValueError):
            review.select_policy(plan, candidate="B", pilot_runs={}, reviewer="R", notes="teste",
                                 minimum_main_ground_area_fraction=0.2)
        review.select_policy(plan, candidate="B", pilot_runs={name: ids[name] for name in stage.PILOT_EXPERIMENTS},
                             reviewer="R", notes="Pilotos sintéticos.", minimum_main_ground_area_fraction=0.2)
        with self.assertRaisesRegex(ValueError, "pendência científica"):
            review.record_review(plan, reviewed_runs=ids, decisions=decision, reviewer="R", notes="teste",
                                 unresolved={"C02": "Depressão artificial."}, refresh_catalog=False)

        def data(paths, *, include_ground_seeds=True):
            snapshot = deepcopy(self.fixture.snapshot)
            if include_ground_seeds:
                review.add_classification_products(paths, snapshot)
            return snapshot

        with patch.object(catalog, "_catalog_data", side_effect=data):
            review.record_review(plan, reviewed_runs=ids, decisions=decision, reviewer="R", notes="Revisão sintética.")
            published = catalog.ProductCatalog(self.paths.root)
            self.assertTrue(published.resolve("C01", "ground_classification").is_symlink())
            self.assertTrue(published.resolve("C01", "ground_classification_support").is_file())
            published.validate()
            self.assertNotIn("ground_classification", published.validate(include_ground_seeds=False)["experiments"]["C01"]["products"])
            self.assertTrue(review.classification_status(plan)[1]["inputs_ready_for_09c"])
            stage.classify_experiments(plan, ("C02",), ("B",), rerun=True, progress=None)
            with self.assertRaises(ValueError):
                published.resolve("C01", "ground_classification")
            self.assertTrue(published.resolve("C01", "dense").is_symlink())
            published.refresh()
            with self.assertRaises(FileNotFoundError):
                published.resolve("C01", "ground_classification")
        self.assertFalse(review.classification_status(plan)[1]["inputs_ready_for_09c"])
