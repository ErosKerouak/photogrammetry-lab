"""Verificações da orquestração da 07D e das adjacências dos contornos."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely import from_wkt

from photogrammetry_lab.fotogrametria import ground_to_pixels
from photogrammetry_lab.intersecao_fotogrametrica import DEFAULT_OPTIMALITY_TOLERANCE_PX
from photogrammetry_lab.reconstrucao_telhados import (
    COVARIANCES, FIT_KEY, READY, RUN_OPTIONS, XYZ, assemble_execution,
    build_reference_solutions, build_roof_contour, collect_vertex_observations,
    execution_parameters, identity, index_observations, intersect_point, process_intersection, read_checkpoint,
    run_intersection_batch,
)


class ContourTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[1., 2., 3.], [3., 2., 4.], [3., 4., 5.], [1., 4., 6.]])

    def test_closed_contour_preserves_xyz_order_and_metrics(self):
        result = build_roof_contour(self.xyz, [True] * 4, True)
        self.assertTrue(result["closed_contour"])
        self.assertEqual(result["segment_count"], 4)
        self.assertEqual(result["horizontal_perimeter_m"], 8)
        self.assertEqual(result["projected_area_m2"], 4)
        self.assertAlmostEqual(result["edge_length_3d_m"], 3 * np.sqrt(5) + np.sqrt(13))
        encoded = from_wkt(result["geometry_wkt"])
        self.assertTrue(encoded.has_z)
        np.testing.assert_array_equal(encoded.coords, np.vstack((self.xyz, self.xyz[0])))

    def test_missing_middle_vertex_keeps_only_original_edges(self):
        points = self.xyz.copy()
        points[1] = np.nan
        result = build_roof_contour(points, [True, False, True, True], True)
        self.assertEqual(result["contour_status"], "incomplete")
        self.assertFalse(result["closed_contour"])
        self.assertEqual(result["segment_count"], 2)
        paths = list(from_wkt(result["geometry_wkt"]).geoms)
        np.testing.assert_array_equal(paths[0].coords, self.xyz[[2, 3]])
        np.testing.assert_array_equal(paths[1].coords, self.xyz[[3, 0]])

    def test_open_and_isolated_vertices_keep_their_status(self):
        open_contour = build_roof_contour(self.xyz, [True] * 4, False)
        self.assertEqual(open_contour["segment_count"], 3)
        self.assertFalse(open_contour["closed_contour"])
        isolated = build_roof_contour(self.xyz, [True, False, True, False], True)
        self.assertIsNone(isolated["geometry_wkt"])
        self.assertEqual(isolated["isolated_vertex_count"], 2)

    def test_xy_topology_does_not_change_numerical_completeness(self):
        result = build_roof_contour(self.xyz[[0, 2, 1, 3]], [True] * 4, True)
        self.assertTrue(result["closed_contour"])
        self.assertFalse(result["simple_xy"])
        self.assertFalse(result["valid_polygon_xy"])
        self.assertTrue(np.isnan(result["projected_area_m2"]))


class BatchTests(unittest.TestCase):
    def setUp(self):
        images = ("A", "B", "C")
        self.eop = pd.DataFrame(
            {"X0": [0., 0., 35.], "Y0": [0.] * 3, "Z0": [100.] * 3,
             "omega": [0.] * 3, "phi": [0.] * 3, "kappa": [0.] * 3}, index=images,
        )
        self.point = np.array([7., 10., 5.])
        observed = []
        for image in images:
            pixels, _ = ground_to_pixels(self.eop, image, self.point)
            observed.append(("E01", "V01", image, *pixels[0], "medido", "synthetic"))
        self.observations = pd.DataFrame(observed, columns=[
            "building_id", "vertex_id", "image", "col_obs", "row_obs", "status", "origem",
        ])

    def test_observation_order_and_independence(self):
        original = index_observations(self.observations)
        shuffled = index_observations(self.observations.iloc[::-1])
        key = ("E01", "V01")
        photos = ("C", "A")
        values = collect_vertex_observations(original, key, photos)
        pd.testing.assert_frame_equal(values, collect_vertex_observations(shuffled, key, photos))
        self.assertIsNone(collect_vertex_observations(original, key, ("A", "D")))
        with self.assertRaisesRegex(ValueError, "duplicadas"):
            collect_vertex_observations(original, key, ("A", "A"))
        with patch("photogrammetry_lab.reconstrucao_telhados.intersect_point", wraps=intersect_point) as engine:
            result = process_intersection(self.eop, photos, values)
            args, kwargs = engine.call_args
        self.assertEqual(len(args), 3)
        self.assertEqual(args[1], photos)
        np.testing.assert_array_equal(args[2], values[["col_obs", "row_obs"]])
        self.assertEqual(kwargs, RUN_OPTIONS)
        self.assertEqual([row["image"] for row in result["residuals"]], list(photos))
        self.assertTrue(result["solutions"][0]["valid_solution"])
        np.testing.assert_allclose([result["solutions"][0][name] for name in XYZ], self.point, atol=1e-9)

    def test_failed_fit_checkpoint_resume_and_compatibility(self):
        bad = ("E01", "V01", "K02_001")
        good = ("E01", "V01", "K02_002")
        plan = dict(
            inventory=pd.DataFrame([(*bad, READY, ""), (*good, READY, "")],
                                   columns=[*FIT_KEY, "planning_status", "impediment"]),
            compositions={"K02_001": ("A", "B"), "K02_002": ("A", "C")},
            observation_index=index_observations(self.observations), exterior=self.eop,
            manifest={"plan_version": "test", "inputs": {"confirmed": {"sha256": "test-input"}}},
            planning_hashes={"catalog": "test-plan"},
        )
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint.sqlite3"
            self.assertEqual(run_intersection_batch(plan, checkpoint, keys=[bad], batch_size=1)["committed"], 1)
            resumed = run_intersection_batch(plan, checkpoint, batch_size=1)
            self.assertEqual(resumed["newly_processed"], 1)
            self.assertEqual(resumed["committed"], 2)
            self.assertEqual(run_intersection_batch(plan, checkpoint)["newly_processed"], 0)
            parameters = execution_parameters(plan)
            tables = read_checkpoint(checkpoint, parameters)
            self.assertEqual(parameters["adjustment"]["optimality_tolerance_px"], DEFAULT_OPTIMALITY_TOLERANCE_PX)
            defaulted = RUN_OPTIONS.copy()
            defaulted.pop("optimality_tolerance_px")
            self.assertEqual(execution_parameters(plan, defaulted), parameters)
            self.assertEqual(run_intersection_batch(plan, checkpoint, options=defaulted)["newly_processed"], 0)
            strict = RUN_OPTIONS | {"optimality_tolerance_px": 1e-6}
            self.assertNotEqual(identity(execution_parameters(plan, strict)), identity(parameters))
            with self.assertRaisesRegex(ValueError, "Checkpoint incompatível"):
                run_intersection_batch(plan, checkpoint, options=strict)
            with patch("photogrammetry_lab.reconstrucao_telhados.intersect_point", wraps=intersect_point) as engine:
                run_intersection_batch(plan, Path(tmp) / "strict.sqlite3", options=strict, keys=[good])
            self.assertEqual(engine.call_args.kwargs["optimality_tolerance_px"], strict["optimality_tolerance_px"])
            with self.assertRaisesRegex(ValueError, "Checkpoint incompatível"):
                run_intersection_batch(plan, checkpoint, options=RUN_OPTIONS | {"max_iterations": 10})
            altered = plan | {"manifest": {"plan_version": "test", "inputs": {"confirmed": {"sha256": "different"}}}}
            with self.assertRaisesRegex(ValueError, "Checkpoint incompatível"):
                run_intersection_batch(altered, checkpoint)
        solutions = assemble_execution(plan["inventory"], tables).set_index(FIT_KEY)
        self.assertEqual(solutions.loc[bad, "execution_status"], "linear_failure")
        self.assertTrue(solutions.loc[bad, XYZ].isna().all())
        self.assertFalse(solutions.loc[bad, "valid_solution"])
        self.assertTrue(solutions.loc[good, "valid_solution"])
        self.assertEqual(set(tables["covariances"].configuration_id), {good[-1]})
        self.assertIn("K02_001", set(tables["residuals"].configuration_id))
        self.assertEqual(build_roof_contour(np.full((1, 3), np.nan), [False], False)["contour_status"], "unavailable")
        for field in COVARIANCES:
            self.assertTrue(np.isfinite(tables["covariances"][field]).all())

        reference_plan = pd.DataFrame({
            "building_id": ["E01"], "vertex_id": ["V01"], "vertex_order": [1],
            "reference_configuration_id": ["K02_001"], "reference_type": ["eight_rays"],
        })
        references = build_reference_solutions(reference_plan, solutions.reset_index(), tables["covariances"])
        self.assertFalse(references.reference_valid.iloc[0])
        self.assertEqual(references.reference_status.iloc[0], "linear_failure")
        self.assertEqual(references.reference_configuration_id.iloc[0], "K02_001")


if __name__ == "__main__":
    unittest.main()
