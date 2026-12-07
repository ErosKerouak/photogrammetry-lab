"""Regressões rápidas da interseção multivista com câmeras sintéticas."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

from fotogrametria import CAM, ground_to_pixels, orientation, pixel_rays
from intersecao_fotogrametrica import (
    DEFAULT_OPTIMALITY_TOLERANCE_PX, build_normal_system, build_rays, compute_jacobian, compute_residuals,
    coordinate_precision, covariance_to_correlation, estimate_covariances,
    gauss_newton, gauss_newton_step, global_variance_test, intersect_point,
    linear_intersection, normalized_residuals, orthogonal_projectors,
    predict_observations, ray_distances, reprojection_metrics, residual_covariance,
    search_gauss_newton_update, solve_normal_system,
)


class LinearIntersectionTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.array([15., 21., 7.])
        self.centers = np.array([[0., 0., 60.], [60., 5., 55.], [8., 60., 52.]])
        self.directions = self.truth - self.centers
        self.directions /= np.linalg.norm(self.directions, axis=1, keepdims=True)

    def test_projectors_are_symmetric_idempotent_and_remove_parallel_component(self):
        projectors = orthogonal_projectors(self.directions)
        np.testing.assert_allclose(projectors.swapaxes(1, 2), projectors, rtol=0, atol=1e-12)
        np.testing.assert_allclose(projectors @ projectors, projectors, rtol=0, atol=1e-12)
        np.testing.assert_allclose(projectors @ self.directions[..., None], 0, rtol=0, atol=1e-12)

    def test_exact_rays(self):
        point, diagnostics = linear_intersection(self.centers, self.directions)
        np.testing.assert_allclose(point, self.truth, rtol=0, atol=1e-10)
        self.assertEqual(diagnostics["rank"], 3)
        self.assertEqual(diagnostics["projectors"].shape, (3, 3, 3))

    def test_perturbed_rays_and_stacked_solution(self):
        rays = self.directions + np.random.default_rng(7004).normal(0, 1e-4, (3, 3))
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        point, diagnostics = linear_intersection(self.centers, rays)
        distances = ray_distances(point, self.centers, rays)["distances_m"]
        self.assertTrue(np.all(np.isfinite(point)))
        self.assertTrue(np.all(distances > 1e-10))
        projectors = diagnostics["projectors"]
        right_hand_side = (projectors @ self.centers[..., None]).ravel()
        stacked_point, _, rank, _ = np.linalg.lstsq(projectors.reshape(-1, 3),
                                                    right_hand_side, rcond=None)
        self.assertEqual(rank, 3)
        np.testing.assert_allclose(point, stacked_point, rtol=0, atol=1e-10)

    def test_parallel_rays_have_rank_two(self):
        rays = np.array([[0., 0., -1.], [0., 0., -1.]])
        with self.assertRaisesRegex(ValueError, "posto 2/3"):
            linear_intersection(self.centers[:2], rays)

    def test_nearly_parallel_rays_fail_condition_limit(self):
        rays = np.array([[0., 0., -1.], [1e-5, 0., -1.]])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        normal, vector = build_normal_system(orthogonal_projectors(rays), self.centers[:2])
        self.assertEqual(np.linalg.matrix_rank(normal), 3)
        with self.assertRaisesRegex(ValueError, "mal condicionada"):
            solve_normal_system(normal, vector)

    def test_ray_direction_and_front_of_camera_are_distinct(self):
        diagnostic = ray_distances([0., 0., 1.], [[0., 0., 0.], [0., 0., 2.]],
                                   [[0., 0., 1.], [0., 0., 1.]], np.repeat([np.eye(3)], 2, axis=0))
        np.testing.assert_array_equal(diagnostic["positive_t"], [True, False])
        np.testing.assert_array_equal(diagnostic["in_front"], [False, True])
        np.testing.assert_array_equal(diagnostic["valid_geometry"], [False, False])
        self.assertIsNone(ray_distances(self.truth, self.centers, self.directions)["in_front"])

    def test_linear_input_validation(self):
        projectors = orthogonal_projectors(self.directions)
        cases = (
            (orthogonal_projectors, ([0., 0., -1.],)),
            (orthogonal_projectors, ([[0., 0., -2.]],)),
            (orthogonal_projectors, ([[0., np.nan, -1.]],)),
            (linear_intersection, (self.centers[:2], self.directions)),
            (linear_intersection, (self.centers[:1], self.directions[:1])),
            (build_normal_system, (projectors[:, :2], self.centers)),
            (build_normal_system, (projectors, np.full((3, 3), np.inf))),
            (solve_normal_system, (np.eye(3), [1., 2.])),
        )
        for function, arguments in cases:
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(*arguments)


class MultiViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exterior = pd.DataFrame(
            [
                (-25., -18., 120., 0.005, -0.01, 0.03),
                (27., -16., 121., -0.008, 0.006, -0.04),
                (-26., 20., 118., 0.012, -0.007, 0.06),
                (25., 22., 119., -0.009, 0.01, -0.03),
                (-8., -29., 122., 0.015, 0., -0.02),
                (4., 26., 125., -0.01, -0.006, 0.025),
                (-14., 8., 117., -0.004, 0.007, 0.03),
                (30., 6., 123., 0.005, -0.005, -0.03),
            ],
            columns=["X0", "Y0", "Z0", "omega", "phi", "kappa"],
            index=[f"C{i}" for i in range(8)],
        )
        cls.images = ("C3", "C0", "C2", "C1", "C6", "C4", "C7", "C5")
        cls.truth = np.array([3., 2., 8.])
        cls.start = cls.truth + np.array([2.5, -3., 4.])
        cls.pixels = cls.direct_pixels(cls.truth)
        cls.observations = cls.pixels.ravel()
        cls.noisy_pixels = cls.pixels + np.random.default_rng(7005).normal(0, 0.5, cls.pixels.shape)

    @classmethod
    def direct_pixels(cls, point):
        return np.vstack([ground_to_pixels(cls.exterior, image, point, mode="direct", lens=True)[0][0]
                          for image in cls.images])

    def test_projection_and_rays_preserve_photo_order(self):
        projected, depths, in_frame = predict_observations(self.truth, self.exterior, self.images)
        np.testing.assert_array_equal(projected, self.observations)
        self.assertEqual(projected.shape, (16,))
        self.assertEqual(depths.shape, (8,))
        self.assertTrue(np.all(depths < 0) and np.all(in_frame))
        centers, directions = build_rays(self.exterior, self.images, self.pixels)
        np.testing.assert_array_equal(centers, self.exterior.loc[list(self.images), ["X0", "Y0", "Z0"]])
        expected_rays = self.truth - centers
        expected_rays /= np.linalg.norm(expected_rays, axis=1, keepdims=True)
        np.testing.assert_allclose(directions, expected_rays, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(compute_residuals(projected + 1, projected), np.ones(16))

    def test_out_of_frame_behind_camera_and_singularity(self):
        image = self.images[0]
        center, rotation = orientation(self.exterior, image)
        outside = center + 110 * pixel_rays(self.exterior, image, CAM.width + 2, CAM.height / 2)
        pixels, depths, in_frame = predict_observations(outside, self.exterior, [image])
        self.assertGreater(pixels[0], CAM.width)
        self.assertLess(depths[0], 0)
        self.assertFalse(in_frame[0])
        behind = center + rotation.T @ np.array([0., 0., 100.])
        _, depths, in_frame = predict_observations(behind, self.exterior, [image])
        self.assertGreater(depths[0], 0)
        self.assertTrue(in_frame[0])
        with self.assertRaisesRegex(ValueError, "horizonte"):
            predict_observations(center, self.exterior, [image])
        with self.assertRaisesRegex(ValueError, "semiespaço"):
            compute_jacobian(behind, self.exterior, [image])

    def test_distortion_warning_invalidates_projection(self):
        def failed_projection(*args, **kwargs):
            warnings.warn("Distorção direta: não convergiu", RuntimeWarning)
        with patch("intersecao_fotogrametrica.ground_to_pixels", side_effect=failed_projection):
            with self.assertRaisesRegex(ValueError, "Distorção direta"):
                predict_observations(self.truth, self.exterior, self.images)

    def test_central_derivatives_and_linear_prediction(self):
        step = 1e-3
        jacobian = compute_jacobian(self.truth, self.exterior, self.images)
        manual = np.column_stack([
            ((self.direct_pixels(self.truth + step * axis)
              - self.direct_pixels(self.truth - step * axis)) / (2 * step)).ravel()
            for axis in np.eye(3)
        ])
        self.assertEqual(jacobian.shape, (16, 3))
        np.testing.assert_array_equal(jacobian, manual)
        finer = compute_jacobian(self.truth, self.exterior, self.images, step / 10)
        self.assertLess(np.linalg.norm(jacobian - finer) / np.linalg.norm(finer), 1e-6)
        offset = np.array([0.0005, -0.0004, 0.0003])
        linear = self.observations + jacobian @ offset
        np.testing.assert_allclose(linear, self.direct_pixels(self.truth + offset).ravel(),
                                   rtol=0, atol=1e-6)

    def test_exact_observations_recover_xyz(self):
        point, history, status = gauss_newton(self.start, self.observations, self.exterior, self.images)
        self.assertEqual(status, "converged")
        self.assertEqual(history.iloc[0]["iteration"], 0)
        np.testing.assert_allclose(point, self.truth, rtol=0, atol=1e-6)

    def test_noisy_adjustment_reduces_objective(self):
        point, history, status = gauss_newton(
            self.start, self.noisy_pixels.ravel(), self.exterior, self.images,
        )
        self.assertEqual(status, "converged")
        self.assertTrue(np.all(np.diff(history["objective"]) <= 0))
        self.assertLess(history["objective"].iloc[-1], history["objective"].iloc[0])
        self.assertTrue(np.isfinite(point).all())

    def test_default_optimality_tolerance_and_explicit_override(self):
        start = self.truth + np.array([2e-8, 0., 0.])
        args = (start, self.observations, self.exterior, self.images)
        point, history, status = gauss_newton(*args, max_iterations=0)
        explicit, explicit_history, explicit_status = gauss_newton(
            *args, max_iterations=0, optimality_tolerance_px=DEFAULT_OPTIMALITY_TOLERANCE_PX,
        )
        self.assertEqual(status, "converged")
        self.assertEqual(status, explicit_status)
        np.testing.assert_array_equal(point, explicit)
        pd.testing.assert_frame_equal(history, explicit_history)

        _, strict_history, strict_status = gauss_newton(
            *args, max_iterations=0, optimality_tolerance_px=1e-6,
        )
        self.assertGreater(strict_history.loc[0, "optimality_px"], 1e-6)
        self.assertEqual(strict_status, "max_iterations")

    def test_degenerate_adjustment_and_linear_failure(self):
        images = ("A", "B")
        exterior = self.exterior.loc[["C0", "C0"]].set_axis(list(images))
        observations, _, _ = predict_observations(self.truth, exterior, images)
        _, history, status = gauss_newton(self.start, observations, exterior, images)
        self.assertEqual(status, "rank_deficient")
        self.assertEqual(history.iloc[0]["jacobian_rank"], 2)
        jacobian = compute_jacobian(self.start, exterior, images)
        with self.assertRaisesRegex(ValueError, "posto pleno"):
            estimate_covariances(jacobian, np.zeros(4))
        result = intersect_point(exterior, images, observations.reshape(-1, 2))
        self.assertEqual(result["status"], "linear_failure")
        self.assertIsNone(result["point_initial"])
        self.assertIsNone(result["covariance_prior"])
        self.assertFalse(result["converged"])

    def test_invalid_projection_linearization_and_condition_have_explicit_states(self):
        center, _ = orientation(self.exterior, self.images[0])
        _, history, status = gauss_newton(center, self.observations, self.exterior, self.images)
        self.assertEqual(status, "invalid_projection")
        self.assertIn("horizonte", history.iloc[-1]["detail"])
        with patch("intersecao_fotogrametrica.compute_jacobian", side_effect=ValueError("derivada")):
            _, history, status = gauss_newton(self.start, self.observations, self.exterior, self.images)
        self.assertEqual(status, "invalid_linearization")
        self.assertIn("derivada", history.iloc[-1]["detail"])
        _, _, status = gauss_newton(self.start, self.observations, self.exterior, self.images,
                                    condition_limit=1.0)
        self.assertEqual(status, "ill_conditioned")

    def test_backtracking_and_line_search_failure(self):
        def quadratic(candidate):
            return None, {"objective": (candidate[0] - 1)**2}

        status, trial, decrease, _ = search_gauss_newton_update(
            np.zeros(3), [5., 0., 0.], quadratic, 1.0, 0.5, 12, False, 1e-10,
        )
        self.assertEqual(status, "accepted")
        self.assertEqual(trial[-1], 0.25)
        self.assertGreater(decrease, 0)
        with patch("intersecao_fotogrametrica.search_gauss_newton_update",
                   return_value=("line_search_failed", None, None, "falha de teste")):
            result = intersect_point(self.exterior, self.images, self.noisy_pixels)
        self.assertEqual(result["status"], "line_search_failed")
        self.assertFalse(result["converged"])
        self.assertIsNone(result["point_adjusted"])

    def test_max_iterations_keeps_only_last_approximation(self):
        result = intersect_point(self.exterior, self.images, self.noisy_pixels, max_iterations=0)
        self.assertEqual(result["status"], "max_iterations")
        self.assertFalse(result["converged"])
        self.assertIsNone(result["point_adjusted"])
        self.assertIsNone(result["covariance_prior"])
        self.assertIsNone(result["covariance_posterior"])
        self.assertIsNotNone(result["point_last"])
        self.assertEqual(result["iteration_history"].iloc[0]["state"], "max_iterations")

    def test_uniform_weight_and_covariance_scaling(self):
        results = [intersect_point(self.exterior, self.images, self.noisy_pixels, sigma_px=sigma)
                   for sigma in (0.25, 0.5, 1.0)]
        reference = results[1]
        for sigma, result in zip((0.25, 0.5, 1.0), results):
            with self.subTest(sigma=sigma):
                self.assertTrue(result["converged"], result["message"])
                np.testing.assert_allclose(result["point_adjusted"], reference["point_adjusted"],
                                           rtol=0, atol=1e-6)
                np.testing.assert_allclose(result["precision_prior"],
                                           reference["precision_prior"] * (sigma / 0.5), rtol=1e-6)
                np.testing.assert_allclose(result["covariance_posterior"],
                                           reference["covariance_posterior"], rtol=1e-6, atol=1e-12)

    def test_covariance_degrees_of_freedom_correlation_and_residual_trace(self):
        result = intersect_point(self.exterior, self.images, self.noisy_pixels)
        self.assertTrue(result["converged"], result["message"])
        prior, posterior = result["covariance_prior"], result["covariance_posterior"]
        np.testing.assert_allclose(prior, prior.T, rtol=0, atol=1e-14)
        np.testing.assert_allclose(posterior, posterior.T, rtol=0, atol=1e-14)
        self.assertTrue(np.all(np.linalg.eigvalsh(prior) > 0))
        self.assertTrue(np.all(np.linalg.eigvalsh(posterior) >= 0))
        self.assertEqual(result["degrees_of_freedom"], 13)
        np.testing.assert_allclose(posterior, result["variance_factor"] * prior)
        correlation = result["correlation"]
        np.testing.assert_allclose(correlation.diagonal(), 1., rtol=0, atol=1e-12)
        self.assertTrue(np.all(np.abs(correlation) <= 1 + 1e-12))
        self.assertAlmostEqual(np.trace(result["residual_covariance"]), 0.5**2 * 13)
        sigma = np.sqrt(np.diag(prior))
        np.testing.assert_allclose(coordinate_precision(prior),
                                   [*sigma, np.linalg.norm(sigma[:2]), np.linalg.norm(sigma)])

    def test_zero_variances_mark_undefined_diagnostics(self):
        correlations = covariance_to_correlation(np.diag([1., 0., 2.]))
        self.assertTrue(np.isnan(correlations[1]).all())
        np.testing.assert_array_equal(coordinate_precision(np.zeros((3, 3))), np.zeros(5))
        covariance = residual_covariance(np.eye(4)[:, :3])
        covariance[2, 2] = 1e-16
        normalized, valid = normalized_residuals([1., 2., 3., 4.], covariance)
        np.testing.assert_array_equal(valid, [False, False, False, True])
        self.assertTrue(np.isnan(normalized[:3]).all())
        self.assertEqual(normalized[-1], 8.)
        with self.assertRaises(ValueError):
            covariance_to_correlation(np.diag([1., -1., 2.]))

    def test_independent_scipy_solution(self):
        try:
            from scipy.optimize import least_squares
        except ImportError:
            self.skipTest("SciPy ausente")
        observations = self.noisy_pixels.ravel()
        estimate, history, status = gauss_newton(self.start, observations, self.exterior, self.images)
        self.assertEqual(status, "converged")

        def weighted_residuals(point):
            return (observations - self.direct_pixels(point).ravel()) / 0.5

        reference = least_squares(weighted_residuals, self.start, jac="3-point", method="trf",
                                  ftol=1e-12, xtol=1e-12, gtol=1e-12)
        self.assertTrue(reference.success)
        np.testing.assert_allclose(estimate, reference.x, rtol=0, atol=1e-6)
        np.testing.assert_allclose(history["objective"].iloc[-1], 2 * reference.cost, rtol=1e-10)

    def test_interface_matches_individual_functions_for_two_to_eight_views(self):
        for count in (2, 3, 8):
            with self.subTest(count=count):
                photos, pixels = self.images[:count], self.noisy_pixels[:count]
                centers, directions = build_rays(self.exterior, photos, pixels)
                linear, _ = linear_intersection(centers, directions)
                point, history, status = gauss_newton(linear, pixels.ravel(), self.exterior, photos)
                result = intersect_point(self.exterior, photos, pixels)
                self.assertTrue(result["converged"], result["message"])
                self.assertEqual(result["status"], status)
                self.assertEqual(result["image_ids"], photos)
                np.testing.assert_array_equal(result["point_initial"], linear)
                np.testing.assert_array_equal(result["point_adjusted"], point)
                pd.testing.assert_frame_equal(result["iteration_history"], history, check_exact=True)
                projected, _, _ = predict_observations(point, self.exterior, photos)
                residuals = compute_residuals(pixels.ravel(), projected)
                jacobian = compute_jacobian(point, self.exterior, photos)
                prior, posterior, _, _, _ = estimate_covariances(jacobian, residuals)
                np.testing.assert_array_equal(result["residuals_px"], residuals)
                np.testing.assert_array_equal(result["jacobian"], jacobian)
                np.testing.assert_array_equal(result["covariance_prior"], prior)
                np.testing.assert_array_equal(result["covariance_posterior"], posterior)

    def test_invalid_observations_steps_weights_and_photo_identifiers(self):
        cases = (
            (build_rays, (self.exterior, self.images, self.pixels[:2]), {}),
            (build_rays, (self.exterior, self.images, np.full((8, 2), np.nan)), {}),
            (build_rays, (self.exterior, self.images, np.full((8, 2), -1.)), {}),
            (predict_observations, ([1., np.inf, 3.], self.exterior, self.images), {}),
            (predict_observations, (self.truth, self.exterior, ["unknown"]), {}),
            (compute_residuals, ([1., 2.], [1.]), {}),
            (compute_jacobian, (self.truth, self.exterior, self.images, 0), {}),
            (compute_jacobian, (self.truth, self.exterior, self.images, np.nan), {}),
            (gauss_newton, (self.start, self.observations, self.exterior, self.images), {"sigma_px": 0}),
            (gauss_newton, (self.start, self.observations, self.exterior, self.images), {"max_iterations": 1.25}),
            (gauss_newton, (self.start, self.observations[:2], self.exterior, self.images[:1]), {}),
            (gauss_newton_step, (np.zeros((5, 3)), np.zeros(5)), {}),
            (reprojection_metrics, (np.zeros(4), np.inf), {}),
            (estimate_covariances, (np.zeros((4, 3)), np.zeros(4), -0.5), {}),
            (estimate_covariances, (np.zeros((2, 3)), np.zeros(2)), {}),
            (intersect_point, (self.exterior, self.images[:1] * 2, self.pixels[:2]), {}),
            (intersect_point, (self.exterior, self.images[:2], self.pixels[:3]), {}),
        )
        for function, arguments, kwargs in cases:
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(*arguments, **kwargs)


class ModuleBoundaryTests(unittest.TestCase):
    def test_optional_global_test(self):
        with patch.dict(sys.modules, {"scipy.stats": None}):
            self.assertIsNone(global_variance_test(13., 13))
        result = global_variance_test(13., 13)
        if result is None:
            self.skipTest("SciPy ausente")
        self.assertLess(result["lower"], result["statistic"])
        self.assertLess(result["statistic"], result["upper"])
        self.assertEqual(result["status"], "nao_rejeitado")
        rejected = global_variance_test(100., 13)
        self.assertEqual(rejected["status"], "rejeitado")
        self.assertLess(rejected["p_value"], 0.05)

    def test_independent_import_has_no_file_or_rng_side_effects(self):
        code = """
import sys
import numpy as np
import pandas
sys.path.insert(0, sys.argv[1])
sys.modules["scipy"] = None
before = np.random.get_state()
import intersecao_fotogrametrica
after = np.random.get_state()
np.testing.assert_array_equal(before[1], after[1])
assert before[0] == after[0] and before[2:] == after[2:]
assert "IPython.display" not in sys.modules and "matplotlib.pyplot" not in sys.modules
"""
        with TemporaryDirectory() as folder:
            subprocess.run([sys.executable, "-B", "-c", code, str(CODE)], cwd=folder, check=True)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()

