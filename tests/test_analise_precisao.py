"""Testes da agregação e das associações analíticas da 07E."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
from photogrammetry_lab.analise_precisao import (
    COMPONENTS, DELTAS, FIT_KEY, XYZ, compare_roofs, coordinate_discrepancies,
    covariance_metrics, internal_discrepancies, match_paired_solutions,
    pair_definitions, relative_gain, rmse_summary, summarize, validate_analysis_inputs,
)
from photogrammetry_lab.reconstrucao_telhados import RUN_OPTIONS, execution_parameters, identity


class AnalysisTests(unittest.TestCase):
    def test_validation_rejects_inconsistent_stationarity_tolerance(self):
        method = dict(sigma_px=RUN_OPTIONS["sigma_px"], projection_mode="direct",
                      distortion_enabled=True, rotation_order="R(kappa) @ R(phi) @ R(omega)",
                      eop_fixed=True, iop_fixed=True)
        plan = dict(manifest=dict(plan_version="test", inputs={}, method=method), planning_hashes={})
        params = execution_parameters(plan)
        finished = dict(execution_status="finished", products_current=True, execution_id=identity(params))
        reconstruction = finished | dict(parameters=params, plan_version="test",
                                         residual_sign="observed minus reprojected")
        state = finished | dict(expected=1, committed=1)
        external = method | dict(execution_status="finished", products_current=True, native_pixels_zero_based=True,
                                 adjustment=RUN_OPTIONS | {"optimality_tolerance_px": 1e-6},
                                 residual_sign=reconstruction["residual_sign"])
        with patch("photogrammetry_lab.analise_precisao.load_experiment_plan", return_value=plan), \
                patch("photogrammetry_lab.analise_precisao._json", side_effect=[reconstruction, state, external]):
            with self.assertRaisesRegex(ValueError, "tolerâncias de estacionariedade"):
                validate_analysis_inputs(ROOT)

    def test_pair_uses_intersection_of_valid_vertices(self):
        frame = pd.DataFrame([
            ("E", "V1", "A", True, 2.), ("E", "V2", "A", True, 100.),
            ("E", "V1", "B", True, 1.), ("E", "V2", "B", False, np.nan),
            ("E", "V3", "B", True, 100.),
        ], columns=[*FIT_KEY, "valid_solution", "sigma"])
        pair, balance = match_paired_solutions(frame, "A", "B", ["sigma"])
        self.assertEqual(pair.vertex_id.tolist(), ["V1"])
        self.assertEqual(pair.sigma_before.median(), 2.)
        self.assertEqual(pair.sigma_after.median(), 1.)
        self.assertEqual(balance["valid_before"], 2)
        self.assertEqual(balance["valid_after"], 2)
        self.assertEqual(balance["lost_from_planned"], 2)
        duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with self.assertRaises(pd.errors.MergeError):
            match_paired_solutions(duplicated, "A", "B", ["sigma"])

    def test_equal_vertex_summary_and_rmse(self):
        point = np.array([[0., 0., 0.], [0., 0., 0.], [4., -3., -12.]])
        frame = pd.DataFrame([("E", "V1", "A"), ("E", "V1", "B"), ("E", "V2", "C")], columns=FIT_KEY)
        frame["n_images"] = 2
        frame[DELTAS] = coordinate_discrepancies(point, np.zeros_like(point))
        np.testing.assert_array_equal(frame.iloc[-1][DELTAS].to_numpy(dtype=float), [4, -3, -12, 5, 13])
        individual = summarize(frame, ["n_images"], ["delta_3d_m"], scope="synthetic")
        equal = summarize(frame, ["n_images"], ["delta_3d_m"], scope="synthetic", aggregation="vertex")
        self.assertEqual(individual.iloc[0]["median"], 0)
        self.assertEqual(equal.iloc[0]["median"], 6.5)
        result = rmse_summary(frame, ["n_images"], True).iloc[0]
        result_cols = [f"rmse_{c}_m" for c in COMPONENTS]
        np.testing.assert_allclose(result[result_cols].to_numpy(dtype=float), [4 / np.sqrt(2), 3 / np.sqrt(2),
                                   12 / np.sqrt(2), 5 / np.sqrt(2), 13 / np.sqrt(2)])
        self.assertAlmostEqual(result.rmse_horizontal_m**2, result.rmse_x_m**2 + result.rmse_y_m**2)
        self.assertAlmostEqual(result.rmse_3d_m**2, result.rmse_horizontal_m**2 + result.rmse_z_m**2)

    def test_relative_gain_sign_and_zero_denominator(self):
        np.testing.assert_allclose(relative_gain([2, 2, 0, 2], [1, 3, 0, 2]), [50, -50, np.nan, 0])

    def test_reference_identity_and_no_fallback(self):
        universe = pd.DataFrame([
            ("E", "V1", "FULL", 8, True, True, 0., 0., 0.),
            ("E", "V1", "SUB", 3, True, True, 3., 4., -12.),
            ("E", "V2", "ALT", 4, True, False, 0., 0., 1.),
            ("E", "V2", "SUB", 3, True, False, 0., 0., 2.),
            ("E", "V3", "FULL", 8, False, True, np.nan, np.nan, np.nan),
            ("E", "V3", "SUB", 3, True, True, 0., 0., 1.),
        ], columns=[*FIT_KEY, "n_images", "valid_solution", "in_common_sample", *XYZ])
        refs = pd.DataFrame([
            ("E", "V1", "FULL", True, "eight_rays", 8, 0., 0., 0.),
            ("E", "V2", "ALT", True, "all_available_rays", 4, 0., 0., 1.),
            ("E", "V3", "FULL", False, "eight_rays", 8, np.nan, np.nan, np.nan),
        ], columns=["building_id", "vertex_id", "reference_configuration_id", "reference_valid",
                    "reference_type", "n_reference_images", *XYZ])
        result = internal_discrepancies(universe, refs)
        self.assertEqual(result.self_comparison.tolist(), [True, False, True, False, False, False])
        self.assertEqual(result.comparable.tolist(), [False, True, False, True, False, False])
        self.assertEqual(result.delta_3d_m.iloc[1], 13.)
        self.assertEqual(result.delta_z_m.iloc[3], 1.)
        self.assertTrue(result.iloc[-2:][DELTAS].isna().all().all())

    def test_covariance_scaling_and_undefined_direction(self):
        fit = dict(zip(FIT_KEY, ("E", "V", "K")))
        prior = np.array([1., 2., 3.])
        valid, cov = fit | {"variance_factor": 0.}, fit.copy()
        for kind, factor in (("prior", 1.), ("posterior", 0.)):
            for axis, value in zip(COMPONENTS, [*prior, np.linalg.norm(prior[:2]), np.linalg.norm(prior)]):
                valid[f"{kind}_sigma_{axis}_m"] = value * factor
            for term, value in zip(("xx", "yy", "zz", "xy", "xz", "yz"), [1, 4, 9, 0, 0, 0]):
                cov[f"{kind}_{term}_m2"] = value * factor
        result = covariance_metrics(pd.DataFrame([valid]), pd.DataFrame([cov])).iloc[0]
        self.assertEqual(result.prior_major_direction_z, 1.)
        self.assertEqual(result.prior_major_minor_ratio, 3.)
        self.assertEqual(result.prior_rho_xz, 0.)
        self.assertTrue(np.isnan(result.posterior_rho_xz))
        self.assertTrue(np.isnan(result.posterior_major_direction_z))

    def test_nested_and_leave_one_out_membership(self):
        full = tuple("ABCDEFGH")
        composed = {"MIN": ("A", "B"), "NEXT": ("A", "B", "C"), "FULL": full}
        composed.update({f"WITHOUT_{im}":tuple(x for x in full if x!=im) for im in full})
        selected = pd.DataFrame([("C01", "MIN", 2, "A"),("C03", "NEXT", 3, "A")],
                                columns=["experiment_id","configuration_id","n_images","sequence"])
        nested = pd.DataFrame([("C03","C01","NEXT","C","A")],
                              columns=["experiment_id","predecessor","configuration_id","added_image","sequence"])
        plan = {"images":full,"compositions":composed}
        full_id,pairs = pair_definitions(plan,selected,nested)
        self.assertEqual(full_id,"FULL")
        self.assertEqual(pairs[0]["added_image"],"C")
        leave = [p for p in pairs if p["pair_type"]=="leave_one_out"]
        self.assertEqual({p["omitted_image"] for p in leave},set(full))
        self.assertTrue(all(len(set(full)-set(composed[p["after"]]))==1 for p in leave))
        with self.assertRaises(ValueError):
            pair_definitions(plan,selected,nested.assign(added_image="D"))

    def test_metrics_require_closed_valid_homologous_contours(self):
        base = dict(building_id="E", closed_contour=True, valid_polygon_xy=True, simple_xy=True,
                    zero_length_edges_xy=0, expected_vertices=3, horizontal_perimeter_m=5.,
                    edge_length_3d_m=6., projected_area_m2=2., z_mean_m=1., z_range_m=.5)
        contours = pd.DataFrame([
            base | {"configuration_id": "FULL"}, base | {"configuration_id": "OK", "projected_area_m2": 3.},
            base | {"configuration_id": "PART", "closed_contour": False},
            base | {"configuration_id": "BOW", "simple_xy": False},
        ])
        edges = pd.DataFrame([
            ("E", "FULL", 1, "V1", "V2", 2.), ("E", "OK", 1, "V1", "V2", 3.),
            ("E", "PART", 1, "V1", "V2", 2.), ("E", "BOW", 1, "V1", "V3", 3.),
        ], columns=["building_id","configuration_id","edge_order","from_vertex","to_vertex","edge_length_3d_m"])
        outlines, segments = compare_roofs(contours, edges, "FULL", [])
        self.assertEqual(outlines.after.tolist(), ["OK"])
        self.assertEqual(outlines.delta_projected_area_m2.tolist(), [1.])
        self.assertEqual(set(segments.after), {"OK", "PART"})
        wrong_size = contours.assign(expected_vertices=[3,4,3,3])
        with self.assertRaises(ValueError):
            compare_roofs(wrong_size, edges, "FULL", [])


if __name__ == "__main__":
    unittest.main()
