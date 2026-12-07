"""Check the package boundary and the helpers shared by the notebooks."""

import ast
from contextlib import chdir
import importlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from IPython.core.inputtransformer2 import TransformerManager
import nbformat

from photogrammetry_lab.configuracoes_experimentais import generate_configurations
from photogrammetry_lab.interface_revisao_observacoes import ReviewLauncher
from photogrammetry_lab.latex_utils import scientific_tex
from photogrammetry_lab.paths import find_repository_root, module_path
from photogrammetry_lab.plotting import save_figure_pair, save_publication_figure
from photogrammetry_lab.rodadas_revisao import _recorded_geometry_hashes

ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def test_package_import_is_light_even_outside_repository(self):
        code = """
import sys
loaded = set(sys.modules)
import photogrammetry_lab
new = set(sys.modules) - loaded
assert all(
    not name.startswith(("numpy", "pandas", "scipy", "matplotlib", "pycolmap", "photogrammetry_lab."))
    for name in new
), new
"""
        with TemporaryDirectory() as folder:
            subprocess.run([sys.executable, "-B", "-c", code], cwd=folder, check=True)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_root_discovery_uses_current_directory_and_ancestors(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for marker in ("code", "data", "paper"):
                (root / marker).mkdir()
            nested = root / "code/nested/work"
            nested.mkdir(parents=True)
            for directory in (root, root / "code", nested):
                with self.subTest(directory=directory), chdir(directory):
                    self.assertEqual(find_repository_root(), root)
                    self.assertEqual(find_repository_root(directory), root)
            self.assertEqual(list(nested.iterdir()), [])
        self.assertEqual(module_path("fotogrametria"), "code/photogrammetry_lab/fotogrametria.py")
        self.assertTrue((ROOT / module_path("fotogrametria")).is_file())

    def test_missing_repository_is_a_read_only_error(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            with self.assertRaises(FileNotFoundError):
                find_repository_root(directory)
            self.assertEqual(list(directory.iterdir()), [])

    def test_active_notebooks_have_valid_cells_and_package_imports(self):
        notebooks = sorted((ROOT / "code").glob("*.ipynb"))
        self.assertTrue(notebooks)
        self.assertEqual(list((ROOT / "code").glob("*.py")), [])
        transform = TransformerManager().transform_cell
        for path in notebooks:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            for index, cell in enumerate(notebook.cells, 1):
                if cell.cell_type != "code":
                    continue
                with self.subTest(notebook=path.name, cell=index):
                    tree = ast.parse(transform(cell.source))
                    self.assertFalse(
                        any(
                            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                            for node in ast.walk(tree)
                        )
                    )
                    self.assertNotIn("sys.path", cell.source)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("photogrammetry_lab"):
                            imported = importlib.import_module(node.module)
                            for name in node.names:
                                self.assertNotEqual(name.name, "*")
                                self.assertTrue(hasattr(imported, name.name), name.name)


class ExtractedHelperTests(unittest.TestCase):
    def test_configuration_ids_follow_the_original_canonical_order(self):
        groups = generate_configurations(
            ("D", "B", "A", "C"), ("A", "B", "C", "D"), min_rays=2
        )
        self.assertEqual(len(groups), 11)
        self.assertEqual(groups["K02_001"], ("A", "B"))
        self.assertEqual(groups["K02_006"], ("C", "D"))
        self.assertEqual(groups["K03_004"], ("B", "C", "D"))
        self.assertEqual(groups["K04_001"], ("A", "B", "C", "D"))

    def test_scientific_tex_keeps_the_stage_precision_and_zero_format(self):
        self.assertEqual(scientific_tex(0.0), r"\ensuremath{0}")
        self.assertEqual(scientific_tex(-1.559601e-5), r"\ensuremath{-1.5596010\times10^{-5}}")
        self.assertEqual(scientific_tex(1e-5, decimals=3), r"\ensuremath{1.000\times10^{-5}}")
        self.assertEqual(
            scientific_tex(0.0, decimals=3, zero_as_integer=False),
            r"\ensuremath{0.000\times10^{0}}",
        )
        with self.assertRaises(ValueError):
            scientific_tex(float("inf"))

    def test_pdf_and_png_keep_each_export_convention(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            fig = MagicMock()
            paths = save_figure_pair(fig, directory, "stage", transparent=False)
            self.assertEqual(paths, (directory / "stage.pdf", directory / "stage.png"))
            self.assertEqual(fig.savefig.call_count, 2)
            for recorded, path in zip(fig.savefig.call_args_list, paths, strict=True):
                self.assertEqual(recorded.args, (path,))
                self.assertEqual(
                    recorded.kwargs, dict(dpi=300, bbox_inches="tight", facecolor="white", transparent=False)
                )
            fig.reset_mock()
            stem = save_publication_figure(fig, "calibration", dpi=180, directory=directory)
            self.assertEqual(stem, directory / "calibration")
            self.assertEqual(fig.savefig.call_args_list[0].kwargs, dict(bbox_inches="tight"))
            self.assertEqual(fig.savefig.call_args_list[1].kwargs, dict(dpi=180, bbox_inches="tight"))

    def test_review_callback_keeps_state_per_launcher(self):
        output = MagicMock()
        first, second, other = MagicMock(), MagicMock(), MagicMock()
        session = SimpleNamespace()
        launcher = ReviewLauncher(session, {}, {}, output)
        another = ReviewLauncher(session, {}, {}, output)
        with patch(
            "photogrammetry_lab.interface_revisao_observacoes.ObservationReviewer",
            side_effect=[SimpleNamespace(show=reviewer) for reviewer in (first, other, second)],
        ):
            launcher(None)
            another(None)
            launcher(None)
        first.return_value.close.assert_called_once_with()
        other.return_value.close.assert_not_called()
        self.assertIs(launcher.reviewer, second.return_value)
        self.assertIs(another.reviewer, other.return_value)

    def test_history_comparison_uses_recorded_digests_in_both_layouts(self):
        legacy = {"source_hashes": {
            "data/raw/Pa_exte_trabalho.txt": "eop",
            "code/fotogrametria.py": "camera",
            "code/intersecao_fotogrametrica.py": "intersection",
        }}
        current = {"source_hashes": {
            "data/raw/Pa_exte_trabalho.txt": "eop",
            module_path("fotogrametria"): "camera",
            module_path("intersecao_fotogrametrica"): "intersection",
        }}
        self.assertEqual(_recorded_geometry_hashes(legacy), ("eop", "camera", "intersection"))
        self.assertEqual(_recorded_geometry_hashes(legacy), _recorded_geometry_hashes(current))
        current["source_hashes"][module_path("intersecao_fotogrametrica")] = "different intersection"
        self.assertNotEqual(_recorded_geometry_hashes(legacy), _recorded_geometry_hashes(current))


if __name__ == "__main__":
    unittest.main()
