"""Regression tests for the bounded ChatGPT source exporter (stdlib only)."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "export_chatgpt_sources.py"
spec = importlib.util.spec_from_file_location("export_chatgpt_sources", SCRIPT)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "code").mkdir()
        (self.root / "data").mkdir()
        self.output = self.root / "chatgpt_sources"

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def run_export(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), "--root", str(self.root), *args],
                              capture_output=True, text=True)

    def test_full_summary_inventory_and_override(self):
        critical = self.put("data/processed/06_selection/observacoes_confirmadas.csv", "x\n1.2345678901234567\n")
        large = self.put("data/processed/07_stage/diagnostics.csv", "x,y\n" + "1.25,2\n" * 2000)
        historic = self.put("data/processed/07_stage/rounds/round_abcdef/old.csv", "SECRET_OLD\n")
        groups = export.collect_sources(self.root)
        doc = export.render_group(self.root, "26", groups["26"], max_file=1024, sample_rows=2).decode()
        self.assertIn("Registros de dados: 2000", doc)
        self.assertIn('"min": 1.25', doc)
        self.assertIn("Primeiros 2 registros", doc)
        self.assertIn(historic.relative_to(self.root).as_posix(), doc)
        self.assertNotIn("SECRET_OLD", doc)
        forced = export.render_group(self.root, "26", groups["26"], full_patterns=["*/old.csv"]).decode()
        self.assertIn("SECRET_OLD", forced)
        # Critical data bypass the optional file threshold.
        self.assertIn("1.2345678901234567", export.render_group(self.root, "21", [critical], max_file=1).decode())
        self.assertIn(export.file_metadata(large)[1], doc)

    def test_group_budget_fails_for_mandatory_content(self):
        path = self.put("data/processed/06_selection/observacoes_confirmadas.csv", "x\n" + "1\n" * 3000)
        with self.assertRaisesRegex(ValueError, "obrigatória"):
            export.render_group(self.root, "21", [path], max_group=2048)

    def test_optional_budget_downgrades(self):
        paths = [self.put(f"data/results/07_stage/{i}.csv", "x\n" + "1\n" * 600)
                 for i in range(5)]
        doc = export.render_group(self.root, "26", paths, max_group=3500)
        self.assertLessEqual(len(doc), 3500)
        self.assertIn("inventário (orçamento)", doc.decode())
        for path in paths:
            self.assertIn(export.file_metadata(path)[1], doc.decode())

    def test_notebook_outputs_removed_and_macros_deduplicated(self):
        self.put("code/07-example.ipynb", json.dumps({"cells": [{"cell_type": "code", "source": ["print(1)"], "outputs": ["BIG_OUTPUT"]}]}))
        self.put("paper/variables/a.tex", "individual")
        agg = self.put("paper/variables_all.tex", "aggregate")
        groups = export.collect_sources(self.root)
        self.assertEqual(groups["23"], [agg])
        doc = export.render_group(self.root, "25", groups["25"]).decode()
        self.assertIn("print(1)", doc)
        self.assertNotIn("BIG_OUTPUT", doc)
        agg.unlink()
        self.assertEqual(len(export.collect_sources(self.root)["23"]), 1)

    def test_dry_run_total_budget_and_stale_group(self):
        original = self.put("data/processed/07_stage/small.csv", "x\n2\n")
        result = self.run_export("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.output.exists())
        result = self.run_export("--max-total-mib", "0.0001")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        result = self.run_export()
        self.assertEqual(result.returncode, 0, result.stderr)
        target = self.output / export.GROUPS["26"][0]
        previous = target.read_bytes()
        result = self.run_export("--max-group-mib", "0.0001")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(target.read_bytes(), previous)
        original.unlink()
        self.assertEqual(self.run_export().returncode, 0)
        self.assertIn("0 arquivo(s)", target.read_text())

    def test_csv_multiline_and_json_structure(self):
        p = self.put("data/processed/07_stage/table.csv", 'x,note\n1,"a\nb"\n2,c\nNaN,d\n')
        self.assertIn("Registros de dados: 3", export.csv_summary(p, 2))
        self.assertIn('"finite_numeric": 2', export.csv_summary(p, 2))
        q = self.put("data/processed/07_stage/config.json", '{"values": [1, 2, 3]}')
        self.assertIn('"length": 3', export.json_summary(q, q.stat().st_size))


if __name__ == "__main__":
    unittest.main()
