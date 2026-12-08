"""Verify image bytes, publishing paths and static output in a real notebook kernel."""

from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

import nbformat
from PIL import Image, ImageChops

from photogrammetry_lab import notebook_display as previews


class ImagePreviewTests(unittest.TestCase):
    def test_large_landscape_and_portrait_respect_the_maximum_and_aspect(self):
        for size, expected in [((1800, 1200), (1000, 667)), ((800, 1600), (500, 1000))]:
            with self.subTest(size=size), BytesIO() as raster:
                Image.new("RGB", size, "blue").save(raster, "PNG")
                preview = previews.make_image_preview(raster.getvalue())
                self.assertEqual(preview.size, expected)
                with Image.open(BytesIO(preview.data)) as decoded:
                    self.assertEqual(decoded.size, expected)

    def test_small_rgb_rgba_and_grayscale_keep_their_pixels_and_size(self):
        for mode, color in [("RGB", "navy"), ("RGBA", (100, 90, 20, 72)), ("L", 82)]:
            with self.subTest(mode=mode), BytesIO() as raster:
                original = Image.new(mode, (23, 38), color)
                original.save(raster, "PNG")
                preview = previews.make_image_preview(raster.getvalue())
                self.assertEqual(preview.format, "png")
                with Image.open(BytesIO(preview.data)) as decoded:
                    self.assertEqual(decoded.mode, mode)
                    self.assertEqual(decoded.size, original.size)
                    self.assertEqual(decoded.tobytes(), original.tobytes())

    def test_jpeg_uses_white_for_transparent_pixels(self):
        with BytesIO() as raster:
            Image.new("RGBA", (31, 27), (200, 0, 0, 0)).save(raster, "PNG")
            jpeg = previews.make_image_preview(raster.getvalue(), format="jpeg")
        with Image.open(BytesIO(jpeg.data)) as decoded:
            self.assertEqual(decoded.format, "JPEG")
            self.assertEqual(decoded.mode, "RGB")
            self.assertEqual(decoded.getpixel((15, 13)), (255, 255, 255))

    def test_png_optimization_preserves_pixels_and_leaves_the_source_alone(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "mask.png"
            original = Image.new("L", (256, 128), 240)
            original.save(path, compress_level=0)
            initial = path.read_bytes()
            preview = previews.make_image_preview(path)
            self.assertLess(len(preview.data), len(initial) / 10)
            with Image.open(BytesIO(preview.data)) as decoded:
                self.assertEqual(decoded.format, "PNG")
                self.assertIsNone(ImageChops.difference(original, decoded).getbbox())
            self.assertEqual(sha256(path.read_bytes()).digest(), sha256(initial).digest())
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_photographic_exports_reduce_encoded_notebook_size(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            source = directory / "08d-test-nuvem-3d.png"
            Image.effect_noise((1800, 1200), 65).convert("RGB").save(source)
            original = source.read_bytes()
            thumbnail = previews.make_image_preview(source)
            self.assertEqual(thumbnail.format, "jpeg")
            with Image.open(BytesIO(thumbnail.data)) as decoded:
                self.assertEqual(decoded.format, "JPEG")
                self.assertEqual(decoded.size, (1000, 667))

            notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("show()")])
            before, after = directory / "original.ipynb", directory / "preview.ipynb"
            for destination, encoding, raster in (
                (before, "png", original), (after, "jpeg", thumbnail.data),
            ):
                notebook.cells[0].outputs = [nbformat.v4.new_output(
                    "display_data", data={f"image/{encoding}": b64encode(raster).decode("ascii")},
                )]
                nbformat.write(notebook, destination)
            self.assertLess(after.stat().st_size, before.stat().st_size / 4)
            self.assertEqual(sha256(source.read_bytes()).digest(), sha256(original).digest())

    def test_quality_and_size_defaults_can_be_overridden(self):
        with BytesIO() as stream:
            Image.effect_noise((420, 420), 60).save(stream, "PNG")
            raster = stream.getvalue()
        with patch.object(previews, "PREVIEW_MAX_SIZE", 240), patch.object(previews, "PREVIEW_JPEG_QUALITY", 25):
            low_quality = previews.make_image_preview(raster, format="jpeg")
            high_quality = previews.make_image_preview(raster, format="jpeg", max_size=240, jpeg_quality=90)
        self.assertEqual(low_quality.size, (240, 240))
        self.assertLess(len(low_quality.data), len(high_quality.data))

    def test_invalid_input_has_a_readable_error(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.png"
            path.write_bytes(b"unreadable raster")
            with self.assertRaisesRegex(OSError, "invalid.png"):
                previews.make_image_preview(path)
            with self.assertRaisesRegex(ValueError, "dimensão máxima"):
                previews.make_image_preview(path, max_size=0)


class NotebookDisplayTests(unittest.TestCase):
    def test_display_uses_compressed_bytes_and_a_local_link(self):
        with TemporaryDirectory() as folder, patch.object(previews, "display") as display:
            path = Path(folder) / "photo & map.jpg"
            Image.new("RGB", (150, 300), "navy").save(path)
            previews.display_image_preview(path, max_size=100)
            image, link = (call.args[0] for call in display.call_args_list)
            self.assertIn(path.as_uri(), link.data)
            self.assertIn("photo &amp; map.jpg", link.data)
            with Image.open(BytesIO(image.data)) as decoded:
                self.assertEqual(decoded.size, (50, 100))

    def test_gallery_lists_omitted_originals_after_priority_limit(self):
        with TemporaryDirectory() as folder, patch.object(previews, "display") as display:
            paths = [Path(folder) / f"08d-c01-{name}.png" for name in ("feicoes", "ocupacao", "nuvem-3d")]
            for path in paths:
                Image.new("RGB", (305, 100), "blue").save(path)
            previews.display_image_gallery(paths, limit=1, priority=("ocupacao",), max_size=120)
            html = display.call_args.args[0].data
            self.assertIn('alt="08d-c01-ocupacao.png"', html)
            rasters = re.findall(r"data:image/\w+;base64,([A-Za-z0-9+/=]+)", html)
            self.assertEqual(len(rasters), 1)
            with Image.open(BytesIO(b64decode(rasters[0]))) as decoded:
                self.assertEqual(decoded.size, (120, 39))
            self.assertIn("Figuras sem miniatura (2)", html)
            for path in paths:
                self.assertIn(path.as_uri(), html)

    def test_hidden_figures_only_list_paths_without_reading_pixels(self):
        path = Path("/example/figures/document.png")
        with (
            patch.object(previews, "SHOW_PREVIEWS", False),
            patch.object(previews, "make_image_preview") as encode,
            patch.object(previews, "display") as display,
        ):
            previews.display_image_preview(path)
            self.assertIn(path.as_uri(), display.call_args.args[0].data)
            previews.display_image_gallery([path])
            html = display.call_args.args[0].data
            self.assertIn("Figuras sem miniatura (1)", html)
            self.assertIn(path.as_uri(), html)
            self.assertNotIn("data:image", html)
            encode.assert_not_called()

    def test_inline_previews_close_figures_and_legacy_exports_keep_full_resolution(self):
        with TemporaryDirectory() as folder:
            # The in-process kernel runs the inline post-cell hooks without a network socket.
            script = dedent('''
                from base64 import b64decode
                from io import BytesIO
                from pathlib import Path
                from IPython.utils.capture import capture_output
                from ipykernel.inprocess.manager import InProcessKernelManager
                from PIL import Image

                kernel = InProcessKernelManager()
                kernel.start_kernel()
                try:
                    shell = kernel.kernel.shell
                    with capture_output() as static:
                        shell.run_cell("""%matplotlib inline
                import matplotlib.pyplot as plt
                from photogrammetry_lab.notebook_display import display_figure_preview
                fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
                ax.plot([0, 1], [0, 1])
                display_figure_preview(fig, max_size=220)
                assert not plt.fignum_exists(fig.number)""").raise_error()
                    with capture_output() as legacy:
                        shell.run_cell("""from pathlib import Path
                from photogrammetry_lab.plotting import publish_article_figure, publish_titled_figure
                from photogrammetry_lab import notebook_display
                assert publish_article_figure is notebook_display.publish_article_figure
                assert publish_titled_figure is notebook_display.publish_titled_figure
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot([0, 1], [0, 1])
                publish_article_figure(fig, Path(".07c-test/paper/figures"), "diagnostic")
                assert not plt.fignum_exists(fig.number)""").raise_error()
                finally:
                    kernel.shutdown_kernel()

                for captured, limit in ((static, 220), (legacy, 1000)):
                    images = [item.data["image/png"] for item in captured.outputs if "image/png" in item.data]
                    assert len(images) == 1, len(images)
                    with Image.open(BytesIO(b64decode(images[0]))) as decoded:
                        assert max(decoded.size) <= limit, decoded.size
                directory = Path(".07c-test/paper/figures")
                with Image.open(directory / "diagnostic.png") as original:
                    assert max(original.size) > 2000
                    assert abs(original.info["dpi"][0] - 300) < .1
                assert (directory / "diagnostic.pdf").read_bytes().startswith(b"%PDF")
                final = Path("paper/figures/diagnostic.png").resolve()
                assert final.as_uri() in legacy.outputs[-1].data["text/html"]
            ''')
            directory = Path(folder)
            result = subprocess.run(
                [sys.executable, "-Xfrozen_modules=off", "-c", script], cwd=directory,
                env=dict(os.environ, IPYTHONDIR=str(directory / "ipython"), MPLCONFIGDIR=str(directory / "matplotlib")),
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
