"""Deterministic numerical checks for cell-wise ray intersections."""

from unittest import TestCase

import numpy as np
import pandas as pd

from photogrammetry_lab import mosaicos
from photogrammetry_lab.fotogrametria import Camera, ground_to_pixels, pixel_rays
from photogrammetry_lab.intersecao_raio_mdt import BilinearTerrain, validate_intersection


class RayTerrainTests(TestCase):
    grid = mosaicos.LocalGrid((0., 0., 4., 4.), 1.)

    @staticmethod
    def unit(*components):
        return np.array(components, float) / np.linalg.norm(components)

    def test_horizontal_surface_vertical_and_nearly_vertical(self):
        terrain = BilinearTerrain(self.grid, np.full(self.grid.shape, 2.))
        center = np.array([2., 2., 33.])
        for direction in ([0., 0., -1.], self.unit(1e-9, -2e-9, -1), self.unit(.01, .02, -1)):
            with self.subTest(direction=direction):
                found = terrain.intersect(center, direction)
                t = (2 - center[2]) / direction[2]
                self.assertEqual(found.state, "unique")
                self.assertAlmostEqual(found.hits[0].distance_m, t)
                np.testing.assert_allclose(found.hits[0].xyz, center + t * np.array(direction), atol=1e-9)

    def test_inclined_surface_uses_analytical_plane_solution(self):
        xy = self.grid.centers(next(self.grid.windows(16)))
        a, b, c = 0.4, -0.2, 2.1
        terrain = BilinearTerrain(self.grid, (a * xy[:, 0] + b * xy[:, 1] + c).reshape(self.grid.shape))
        center, direction = np.array([.9, 2.4, 9.]), self.unit(.18, -.03, -1)
        t = (a * center[0] + b * center[1] + c - center[2]) / (direction[2] - a * direction[0] - b * direction[1])
        self.assertAlmostEqual(terrain.intersect(center, direction).hits[0].distance_m, t, places=10)

    def test_cross_term_tangency_and_two_roots_in_one_cell(self):
        grid = mosaicos.LocalGrid((0., 0., 2., 2.), 1.)
        terrain = BilinearTerrain(grid, [[0., 1.], [0., 0.]])
        # z = (x - .5) * (y - .5) inside this cell.
        for altitude, fractions in ((.16, [.2, .8]), (.25, [.5]), (.2501, [])):
            with self.subTest(altitude=altitude):
                hits = terrain.intersect([.5, 1.5, altitude], self.unit(1, -1, 0)).hits
                np.testing.assert_allclose([r.distance_m for r in hits], np.sqrt(2) * np.array(fractions), atol=1e-8)
                for hit in hits:
                    x, y, z = hit.xyz
                    self.assertAlmostEqual(z, (x - .5) * (y - .5), places=10)
        self.assertTrue(validate_intersection())

    def test_roots_in_separate_cells_and_shared_line_deduplication(self):
        terrain = BilinearTerrain(self.grid, np.tile([0., 2., 0., 2.], (4, 1)))
        multiple = terrain.intersect([.5, 2., 1.], [1., 0., 0.])
        self.assertEqual(multiple.state, "multiple")
        np.testing.assert_allclose([r.distance_m for r in multiple.hits], [.5, 1.5, 2.5])
        boundary = terrain.intersect([.5, 2., 2.], [1., 0., 0.])
        np.testing.assert_allclose([r.distance_m for r in boundary.hits], [1., 3.])

    def test_nodata_gaps_and_supported_cell_edge(self):
        terrain = BilinearTerrain(self.grid, np.tile([0., np.nan, 2., 3.], (4, 1)))
        result = terrain.intersect([.5, 2., 1.], [1., 0., 0.])
        self.assertFalse(result.hits)
        self.assertEqual(result.nodata_intervals, 2)
        edge = terrain.intersect([.5, 2., 2.], [1., 0., 0.])
        self.assertEqual(len(edge.hits), 1)
        self.assertAlmostEqual(edge.hits[0].xyz[0], 2.5)
        self.assertEqual(terrain.intersect([1.5, 2., 4.], [0., 0., -1.]).state, "nodata")

    def test_outside_behind_missing_and_coincident(self):
        terrain = BilinearTerrain(self.grid, np.ones(self.grid.shape))
        for center, direction, state in (
            ([4., 2., 6.], [0., 0., -1.], "outside_domain"),
            ([2., 2., 6.], [0., 0., 1.], "no_intersection"),
            ([2., 2., 1.], [0., 0., -1.], "no_intersection"),
            ([.5, 2., 2.], [1., 0., 0.], "no_intersection"),
            ([.5, 2., 1.], [1., 0., 0.], "coincident"),
        ):
            with self.subTest(center=center, direction=direction):
                result = terrain.intersect(center, direction)
                self.assertEqual(result.state, state)
                self.assertFalse(result.hits)
                if state == "coincident":
                    self.assertEqual(len(result.coincident_intervals), 3)
        with self.assertRaisesRegex(ValueError, "unitário"):
            terrain.intersect([2., 2., 6.], [0., 0., -2.])

    def test_inverse_rectification_and_known_relief_displacement(self):
        camera = Camera(width=61, height=61, f_mm=10, pixel_mm=.25, xp_mm=0, yp_mm=0)
        eop = pd.DataFrame([[2.75, 3.75, 10., 0., 0., 0.]], index=["I_264"],
                           columns=["X0", "Y0", "Z0", "omega", "phi", "kappa"])
        grid = mosaicos.LocalGrid((0., 0., 8., 8.), .5)
        terrain = BilinearTerrain(grid, np.zeros(grid.shape))
        observed, inside = ground_to_pixels(eop, "I_264", [[4.75, 3.75, 5.]], camera=camera)
        self.assertTrue(inside[0])
        ray = pixel_rays(eop, "I_264", *observed[0], camera=camera)
        hit, = terrain.intersect([2.75, 3.75, 10.], ray).hits
        np.testing.assert_allclose(hit.xyz, [6.75, 3.75, 0.], atol=1e-8)
        mapped, valid, _, _ = mosaicos.project_observed(eop, "I_264", np.array([hit.xyz]), camera)
        self.assertTrue(valid[0])
        np.testing.assert_allclose(mapped.observed, observed, atol=1e-8)
        yy, xx = np.indices((camera.height, camera.width))
        image = np.stack((2 * xx, 2 * yy, xx + yy), axis=-1).astype(np.uint8)
        heights = mosaicos.terrain_heights(terrain.values, grid, grid, np.ones(grid.shape, bool), 7)
        rectified, angles, _ = mosaicos.rectify_photo(image, eop, "I_264", heights, grid, 7, camera)
        row, col = grid.pixel(*hit.xyz[:2])
        self.assertTrue(np.isfinite(angles[row, col]))
        np.testing.assert_array_equal(rectified[row, col], mosaicos.bilinear_samples(image, mapped)[0])
