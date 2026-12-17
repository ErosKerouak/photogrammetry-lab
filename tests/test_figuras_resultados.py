"""Exercise display-only sampling and independent generation of result figures."""

from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from photogrammetry_lab.figuras_resultados import (
    CONFIGS,
    _configs,
    _terrain_differences,
    draw_results,
    raster_window,
)
from photogrammetry_lab.paths import ProjectPaths


class ResultFiguresTests(unittest.TestCase):
    def test_configs_orders_and_rejects_duplicates(self):
        data = pd.DataFrame({"experiment": CONFIGS[::-1]})
        self.assertEqual(tuple(_configs(data).index), CONFIGS)
        data.loc[0, "experiment"] = "C01"
        with self.assertRaisesRegex(ValueError, "C01–C08"):
            _configs(data)

    def test_height_window_combines_native_nodata_and_validity(self):
        options = dict(driver="GTiff", width=4, height=3, count=1,
                       transform=from_origin(10, 25, .5, .5), dtype="int16")
        heights = np.array([[0, 1, 2, 3], [4, -9999, 6, 7], [8, 9, -2, 11]], dtype="int16")
        valid = np.ones_like(heights)
        valid[1, 2] = 0
        with (
            MemoryFile() as height_file,
            MemoryFile() as mask_file,
            height_file.open(**options, nodata=-9999) as terrain,
            mask_file.open(**options) as mask,
        ):
            terrain.write(heights, 1)
            mask.write(valid, 1)
            mask.set_band_description(1, "valid")
            data, extent, spacing = raster_window(
                terrain, mask, (10.5, 23.5, 12, 24.5), pixel_size=.5
            )
        np.testing.assert_array_equal(data, [[np.nan, np.nan, 7], [9, -2, 11]])
        self.assertEqual(extent, (10.5, 12, 23.5, 24.5))
        self.assertEqual(spacing, (.5, .5))

    def test_rgb_preview_keeps_extent_samples_and_mask(self):
        options = dict(driver="GTiff", width=4, height=4,
                       transform=from_origin(10, 25, .05, .05), dtype="uint8")
        scene = np.arange(48, dtype="uint8").reshape(3, 4, 4)
        valid = np.ones((4, 4), dtype="uint8")
        valid[3, 1] = 0
        domain = (10, 24.8, 10.2, 25)
        with (
            MemoryFile() as rgb_file,
            MemoryFile() as mask_file,
            rgb_file.open(**options, count=3) as raster,
            mask_file.open(**options, count=1) as mask,
        ):
            raster.write(scene)
            mask.write(valid, 1)
            mask.set_band_description(1, "valid")
            _, native_extent, _ = raster_window(raster, mask, domain, pixel_size=.05)
            data, extent, spacing = raster_window(
                raster, mask, domain, pixel_size=.05, preview_limit=2
            )
        self.assertEqual(extent, native_extent)
        np.testing.assert_allclose(spacing, (.1, .1))
        np.testing.assert_array_equal(data[:, :, :3], scene[:, 1::2, 1::2].transpose(1, 2, 0))
        np.testing.assert_array_equal(data[:, :, 3], [[255, 255], [0, 255]])

    def test_difference_requires_common_grid_and_both_valid_cells(self):
        extent, spacing = (0, 1, 0, 1), (.5, .5)
        reference = (np.array([[5, 3], [np.nan, 0]]), extent, spacing)
        other = (np.array([[3, np.nan], [2, 8]]), extent, spacing)
        data, = _terrain_differences([other], reference)
        np.testing.assert_array_equal(data, [[-2, np.nan], [np.nan, 8]])
        with self.assertRaisesRegex(ValueError, "Grades distintas"):
            _terrain_differences([(other[0], (0, 2, 0, 1), spacing)], reference)

    def test_missing_input_does_not_skip_next_selected_figure(self):
        with TemporaryDirectory() as root:
            paths = ProjectPaths(root)
            names = ("distortion-fields", "intersection-geometry")
            figure = object()
            with patch("photogrammetry_lab.figuras_resultados.draw_result",
                       side_effect=[FileNotFoundError("calibration.csv"), figure]) as draw:
                available, missing = draw_results(paths, names)
            self.assertEqual(available, [figure])
            self.assertEqual(missing, {"13-results-distortion-fields": "calibration.csv"})
            self.assertEqual([item.args[1] for item in draw.call_args_list], list(names))
