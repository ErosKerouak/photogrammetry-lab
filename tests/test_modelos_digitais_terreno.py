"""Deterministic 09C TIN, raster, cross-validation and release tests."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import shapely

import test_classificacao_terreno as classification_fixture
from photogrammetry_lab import catalogo_produtos as catalog
from photogrammetry_lab import classificacao_terreno as classification
from photogrammetry_lab import diagnosticos_mdt as diagnostics
from photogrammetry_lab import interpolacao_terreno as method
from photogrammetry_lab import modelos_digitais_terreno as stage
from photogrammetry_lab import revisao_classificacao as classification_review
from photogrammetry_lab import revisao_mdt as review
from photogrammetry_lab.armazenamento import file_record, json_text
from photogrammetry_lab.caracterizacao_terreno import MetricGrid
from photogrammetry_lab.visualizacao_terreno import Profile


def grid(step, polygon=None):
    polygon = shapely.box(0, 0, 10, 10) if polygon is None else polygon
    return MetricGrid(step, (0.0, 0.0), polygon, polygon)


def lattice(side=10, offset=0.25):
    x, y = np.meshgrid(np.arange(side) + offset, np.arange(side) + offset)
    return np.column_stack((x.ravel(), y.ravel()))


def plane(xy):
    return 2.5 + 0.4 * xy[:, 0] - 0.3 * xy[:, 1]


class InterpolationTests(TestCase):
    def test_flat_and_inclined_surfaces_at_queries(self):
        xy = lattice()
        queries = np.array([[0.8, 4], [2.4, 5.2], [9, 7.1], [-0.01, 4.]])
        for z, expected in ((np.full(len(xy), 8.0), np.array([8.0] * 3)),
                            (plane(xy), plane(queries[:3]))):
            tin = method.TerrainTIN(np.column_stack((xy, z)))
            values = tin.evaluate(queries)
            np.testing.assert_allclose(values[:3], expected, atol=1.e-12)
            self.assertTrue(np.isnan(values[-1]))
            self.assertEqual(tin.simplex_indices(queries)[-1], -1)

    def test_coordinate_medians_on_a_plane_and_asymmetric_cell(self):
        xy = lattice()
        samples = np.vstack([xy - 0.1, xy, xy + 0.1])
        points = np.column_stack((samples, plane(samples)))
        metric = grid(1)
        keys = method.cell_keys(points, metric)
        reduced = method.median_representatives(points, keys, metric.size)
        np.testing.assert_allclose(reduced[:, 2], plane(reduced[:, :2]), atol=1.e-12)
        query = np.array([[2.13, 3.59]])
        np.testing.assert_allclose(method.TerrainTIN(reduced).evaluate(query), plane(query), atol=1.e-12)

        xy = np.array([[0.1, 0.9], [0.9, 0.1], [0.9, 0.9]])
        reduced = method.median_representatives(np.column_stack((xy, xy.sum(axis=1))), np.zeros(3, int), 1)
        np.testing.assert_allclose(reduced, [[0.9, 0.9, 1.0]])

    def test_isolated_extreme_and_dominant_cluster(self):
        points = np.array([[0.3, 0.4, 3.], [1.1, 0.2, -30.], [0.2, 0.3, 2.],
                           [1.2, 0.3, 2.], [0.4, 0.35, -30.], [1.3, 0.4, -31.]])
        original = np.array([1, 3, 9, 17, 19, 82], dtype=np.uint32)
        metric = grid(1)
        cells = method.aggregate_terrain(points, method.cell_keys(points, metric), metric, original)
        np.testing.assert_array_equal(cells["xyz"][:, 2], [2, -30])
        np.testing.assert_array_equal(cells["count"], [3, 3])
        np.testing.assert_array_equal(cells["minimum"], [-30, -31])
        np.testing.assert_array_equal(cells["maximum"], [3, 2])
        np.testing.assert_array_equal(cells["q1"], [-14, -30.5])
        np.testing.assert_array_equal(cells["q3"], [2.5, -14])
        np.testing.assert_array_equal(cells["iqr"], [16.5, 16.5])
        np.testing.assert_array_equal(cells["mad"], [1, 1])
        np.testing.assert_array_equal(cells["member_starts"], [0, 3, 6])
        np.testing.assert_array_equal(cells["original_indices"], original[[0, 2, 4, 1, 3, 5]])

    def test_gap_is_interpolated_but_has_limited_support(self):
        xy = lattice()
        xy = xy[~((xy >= 3) & (xy < 7)).all(axis=1)]
        points = np.column_stack((xy, plane(xy)))
        aggregation = grid(1)
        keys = method.cell_keys(points, aggregation)
        raster = method.RasterGrid(grid(0.5))
        regions = {name: raster.clipped_areas(raster.context) for name in ("main", "context")}
        tin = method.TerrainTIN(points)
        layers, edges = method.interpolate_raster(tin, raster, regions, aggregation, np.unique(keys))
        gap, observed, outside = (11, 8), (17, 2), (0, 19)
        self.assertTrue(layers["valid"][gap])
        self.assertTrue(layers["hull"][gap])
        self.assertFalse(layers["direct"][gap])
        self.assertGreater(layers["distance"][gap], 1.5)
        self.assertGreater(layers["max_edge"][gap], 3)
        self.assertGreater(layers["triangle_area"][gap], layers["triangle_area"][observed])
        self.assertTrue(layers["direct"][observed])
        self.assertFalse(layers["valid"][outside])
        self.assertTrue(np.isnan(layers["elevation"][outside]))
        self.assertAlmostEqual(layers["elevation"][gap], plane(raster.centers())[
            np.ravel_multi_index(gap, raster.shape)])
        self.assertAlmostEqual(edges.max(), layers["max_edge"][gap], delta=1.5)
        east, north = method.surface_gradients(layers["elevation"], raster.resolution)
        self.assertAlmostEqual(east[gap], 0.4)
        self.assertAlmostEqual(north[gap], -0.3)

    def test_invalid_triangulation_is_explicit(self):
        for xy in ([[0, 0], [0, 0], [1, 1]], [[0, 0], [1, 0], [2, 0]], [[0, 0], [0, np.nan], [1, 1]]):
            with self.subTest(xy=xy), self.assertRaises(ValueError):
                method.TerrainTIN(np.column_stack((xy, np.zeros(3))))


class RasterTests(TestCase):
    def test_north_up_alignment_and_exact_overlap_areas(self):
        context = shapely.box(-1.0, 1.2, 1.0, 2.0)
        main = shapely.box(-0.45, 1.2, 0.45, 1.9)
        raster = method.RasterGrid(MetricGrid(0.5, (0., 0.), main, context))
        self.assertEqual(raster.bounds, (-1., 1., 1., 2.))
        self.assertEqual(raster.shape, (2, 4))
        self.assertEqual(raster.transform, (0.5, 0., -1., 0., -0.5, 2.))
        np.testing.assert_array_equal(raster.centers()[[0, 3, 4, 7]],
                                      [[-0.75, 1.75], [0.75, 1.75], [-0.75, 1.25], [0.75, 1.25]])
        self.assertAlmostEqual(raster.clipped_areas(context).sum(), context.area)
        self.assertAlmostEqual(raster.clipped_areas(main).sum(), main.area)
        self.assertTrue(np.all(raster.clipped_areas(context)[0] > raster.clipped_areas(context)[1]))
        for spacing in stage.CANDIDATES.values():
            occupied = grid(spacing, context)
            self.assertEqual(occupied.origin, raster.metric.origin)
            self.assertEqual(raster.record(), method.RasterGrid(raster.metric).record())

    def test_geotiff_values_masks_and_bilinear_sampling(self):
        import rasterio

        raster = method.RasterGrid(grid(0.5, shapely.box(0, 0, 2, 2)))
        values = plane(raster.centers()).reshape(raster.shape)
        values[0, 0] = np.nan
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mdt.tif"
            errors = stage.write_geotiff(path, raster, {"elevation": values}, ("m",))
            self.assertGreater(errors["elevation"], 0)
            self.assertLess(errors["elevation"], 2e-7)
            with rasterio.open(path) as data:
                self.assertIsNone(data.crs)
                self.assertEqual(data.nodata, -9999)
                self.assertEqual(data.xy(0, 0), (0.25, 1.75))
                self.assertEqual(data.xy(1, 0), (0.25, 1.25))
                saved = data.read(1, masked=True).astype(float).filled(np.nan)
        queries = np.array([[1.0, 1.0], [0.75, 1.75], [0.5, 1.5], [-0.01, 1.6]])
        sample = method.bilinear_at_centers(saved, raster, queries)
        np.testing.assert_allclose(sample[:2], plane(queries[:2]), atol=2e-7)
        self.assertTrue(np.isnan(sample[2:]).all())


class CrossValidationTests(TestCase):
    def test_split_precedes_aggregation_and_residuals_are_pooled(self):
        xy = np.vstack((lattice(25), lattice(25, 0.4)))
        points = np.column_stack((xy, plane(xy)))
        polygon = shapely.box(0, 0, 25, 25)
        blocks = method.spatial_folds(points, grid(5, polygon), 5, 42)
        repeated = method.spatial_folds(points[::2], grid(5, polygon), 5, 42)
        np.testing.assert_array_equal(blocks.point_folds[::2], repeated.point_folds)
        evaluation = grid(1, polygon)
        target = method.cell_keys(points, evaluation)
        first_samples = None
        for spacing in stage.CANDIDATES.values():
            aggregation = grid(spacing, polygon)
            keys = method.cell_keys(points, aggregation)
            with patch.object(method, "TerrainTIN", wraps=method.TerrainTIN) as build:
                result, samples = method.spatial_cross_validation(
                    points, keys, aggregation.size, target, evaluation.size, blocks)
            for fold, call in enumerate(build.call_args_list):
                train = blocks.point_folds != fold
                self.assertFalse(set(blocks.keys[train]) & set(blocks.keys[~train]))
                np.testing.assert_array_equal(call.args[0], method.median_representatives(
                    points[train], keys[train], aggregation.size))
            if first_samples is not None:
                np.testing.assert_array_equal(samples[:, :4], first_samples[:, :4])
            first_samples = samples
            self.assertTrue(result["completed"])
            self.assertEqual(result["pooled"]["samples"], 625)
            self.assertGreater(result["pooled"]["invalid_predictions"], 0)
            self.assertLess(result["pooled"]["rmse"], 1.e-12)
            self.assertEqual(result["pooled"]["predictions"], sum(row["predictions"] for row in result["partitions"]))
        pooled = method.residual_metrics(np.array([1, -3, np.nan, 2]))
        self.assertEqual(pooled["predictions"], 3)
        self.assertAlmostEqual(pooled["rmse"], np.sqrt(14 / 3))
        self.assertAlmostEqual(pooled["valid_fraction"], 0.75)


class WorkflowTests(TestCase):
    def test_official_inputs_pilot_reuse_consolidated_release_and_tampering(self):
        fixture = classification_fixture.WorkflowTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        paths = fixture.paths
        snapshot = fixture.fixture.snapshot
        outlines = {f"E0{i}": shapely.box(i / 2, 1.0, i / 2 + 0.3, 1.3).wkt for i in range(1, 6)}
        policy_path = paths.path(snapshot["filtering"]["policy"]["path"])
        policy_path.write_text(json_text(dict(geometry=dict(building_wkt=outlines))))
        policy_ref = fixture.fixture.ref(policy_path)
        snapshot["filtering"]["policy"] = policy_ref
        paths.catalog.write_text(json_text(snapshot))
        fixture.terrain = replace(fixture.terrain, upstream=fixture.terrain.upstream | {"policy": policy_ref})
        classified = fixture.plan()
        results, failures = classification.classify_experiments(classified, stage.EXPERIMENTS, ("E",), progress=None)
        self.assertFalse(failures)
        approvals = {name: "approved" for name in stage.EXPERIMENTS}
        reviewed_ids = {name: results[name, "E"].id for name in stage.EXPERIMENTS}
        reference_data = paths.path(diagnostics.CHECK_POINTS)
        reference_data.parent.mkdir(parents=True, exist_ok=True)
        reference_data.write_text(
            "point_id,reference_available,ref_x_m,ref_y_m,ref_z_m\n33,True,3.4,3.4,3.115\n35,True,8,3,1\n36,True,1,12,1\n"
        )

        def catalog_data(paths, *, include_ground_seeds=True):
            entries = deepcopy(snapshot)
            if include_ground_seeds:
                classification_review.add_classification_products(paths, entries)
                review.add_mdt_products(paths, entries)
            return entries

        def quick_save(fig, directory, name):
            directory.mkdir(exist_ok=True)
            for extension in ("png", "pdf"):
                fig.savefig(directory / f"{name}.{extension}", dpi=26)
            plt.close(fig)

        with patch.object(stage, "plan_characterization", return_value=fixture.terrain), patch.object(
            catalog, "_catalog_data", side_effect=catalog_data
        ), patch.object(diagnostics, "_save", side_effect=quick_save):
            classification_review.select_policy(
                classified, candidate="E", pilot_runs={n: reviewed_ids[n] for n in stage.PILOT_EXPERIMENTS},
                reviewer="Teste", notes="Somente dados sintéticos.", minimum_main_ground_area_fraction=0.2,
            )
            classification_review.record_review(
                classified, reviewed_runs=reviewed_ids, decisions=approvals, reviewer="Teste", notes="Revisão sintética.",
            )
            product_catalog = catalog.ProductCatalog(paths.root)
            plan = stage.plan_interpolation(paths.root, stage.MDTSettings(block_size=1, splits=3, max_threads=1))
            self.assertTrue(plan.ready, plan.issues)
            with self.assertRaisesRegex(ValueError, "política"):
                stage.run_mdts(plan, "production", progress=None)
            before = {ref["path"]: ref["sha256"] for source in plan.sources.values()
                      for ref in (source["cloud"], source["keep"], source["classification"])}
            pilots, failures = stage.run_mdts(plan, "pilot", progress=None)
            self.assertFalse(failures)
            self.assertEqual(len(pilots), 6)
            with patch.object(stage, "_build_mdt", side_effect=AssertionError("unexpected rebuild")):
                again, _ = stage.run_mdts(plan, "pilot", experiments=("C01",), progress=None)
            self.assertEqual(again["C01", "09c-050"].id, pilots["C01", "09c-050"].id)
            for pair, run in pilots.items():
                with np.load(run.directory / stage.CELL_FILE) as cells:
                    np.testing.assert_array_equal(np.sort(cells["original_indices"]), np.arange(499))
                self.assertEqual(stage.read_mdt_rasters(run)["elevation"].shape, plan.raster.shape)
                self.assertEqual(run.manifest["request"]["source"], plan.sources[pair[0]])
            self.assertNotEqual(pilots["C01", "09c-050"].id, pilots["C02", "09c-050"].id)
            with self.assertRaises(FileNotFoundError):
                product_catalog.resolve("C01", "mdt")

            profiles = (Profile("teste", (0.2, 2.5), (4.8, 2.5), 0.8, "synthetic"),)
            with patch.object(diagnostics, "_independent_checks", side_effect=AssertionError("verification before choice")):
                pilot_report = diagnostics.mdt_report(plan, "pilot", profiles=profiles)
            review.select_policy(plan, candidate="09c-050", report_id=pilot_report.id, reviewer="Teste", notes="Pilotos.")
            production, failures = stage.run_mdts(plan, "production", progress=None)
            self.assertFalse(failures)
            self.assertEqual(len(production), 8)
            for name in stage.PILOT_EXPERIMENTS:
                self.assertEqual(production[name, "09c-050"].id, pilots[name, "09c-050"].id)
            report = diagnostics.mdt_report(plan, "production", profiles=profiles)
            checks = report.table("tables/verificacao-independente")
            self.assertEqual(set(checks.loc[checks.inside_context, "point_id"]), {33})
            self.assertFalse(checks.loc[checks.point_id != 33, "raster_valid"].any())
            self.assertTrue(checks.loc[checks.point_id != 33, "tin_z_m"].isna().all())
            self.assertEqual(set(report.table("tables/diferencas").scope), {"pair", "all_eight"})
            with self.assertRaises(FileNotFoundError):
                product_catalog.resolve("C01", "mdt")
            details = dict(report_id=report.id, reviewer="Teste", notes="Revisão sintética.",
                           reviewed_runs={name: production[name, "09c-050"].id for name in stage.EXPERIMENTS})
            review.record_review(plan, decisions=approvals | {"C02": "rejected"}, limitations={"C02": "Teste."}, **details)
            self.assertTrue(product_catalog.resolve("C01", "mdt").is_symlink())
            with self.assertRaises(FileNotFoundError):
                product_catalog.resolve("C02", "mdt")
            self.assertFalse(review.mdt_status(plan)[0]["inputs_ready_for_10"])
            with self.assertRaises(ValueError):
                review.publish_article(plan)
            review.record_review(plan, decisions=approvals, **details)
            self.assertTrue(review.mdt_status(plan)[0]["inputs_ready_for_10"])
            self.assertNotIn("mdt", product_catalog.validate(include_ground_seeds=False)["experiments"]["C01"]["products"])
            self.assertIn("mdt_validity", product_catalog.validate()["experiments"]["C01"]["products"])
            review.publish_article(plan, publish=True)
            self.assertIn(r"\mdtResolutionMetres", paths.paper_variables_all.read_text())
            for path, digest in before.items():
                self.assertEqual(file_record(paths.path(path))["sha256"], digest)
            corrupted = product_catalog.resolve("C01", "mdt", physical=True)
            with corrupted.open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaises(ValueError):
                product_catalog.resolve("C01", "mdt")
            with self.assertRaises(ValueError):
                stage.load_mdt(plan, "C01", "09c-050")
