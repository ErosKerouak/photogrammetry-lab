"""Regression tests for the storage and publication interfaces on synthetic data."""

from contextlib import chdir
from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from photogrammetry_lab.armazenamento import file_record, read_json
from photogrammetry_lab.build_variables_tex import consolidated_tex, macro_names
from photogrammetry_lab.catalogo_produtos import ProductCatalog
from photogrammetry_lab.paths import ProjectPaths, find_repository_root
from photogrammetry_lab.proveniencia_armazenamento import COMPATIBLE_SOURCES, checkpoint_source_hash, source_matches
from photogrammetry_lab.publicacao import AmbiguousPublication, ArticlePublisher, report_outputs
from test_filtragem_nuvens import fixture_08g, write_json


class ProductCatalogTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name) / "repo"
        self.root.mkdir()
        self.manifest = fixture_08g(self.root)
        self.catalog = ProductCatalog(self.root)

    def test_relocatable_relative_links_and_idempotent_scientific_inventory(self):
        first = self.catalog.refresh()
        link = self.catalog.resolve("C01", "dense")
        original = self.catalog.resolve("C01", "dense", physical=True)
        content = file_record(original)
        self.assertTrue(link.is_symlink())
        self.assertFalse(link.readlink().is_absolute())
        self.assertEqual(os.stat(link).st_ino, original.stat().st_ino)
        self.assertEqual(len(first["experiments"]), 8)
        self.assertEqual(self.catalog.list_products("C01")["filter_mask"]["technical_state"], "not_produced")
        self.assertTrue(first["reconstruction"]["readiness"]["inputs_ready_for_08h"])
        timestamp = self.catalog.paths.catalog.stat().st_mtime_ns
        self.assertEqual(self.catalog.refresh(), first)
        self.assertEqual(self.catalog.paths.catalog.stat().st_mtime_ns, timestamp)
        moved = self.root.rename(self.root.with_name("relocated"))
        with chdir(moved / "code"):
            self.assertEqual(find_repository_root(), moved)
            moved_catalog = ProductCatalog()
            self.assertEqual(moved_catalog.validate(), first)
            self.assertEqual(file_record(moved_catalog.resolve("C01", "dense")), content)

    def test_corruption_and_ambiguity_preserve_previous_catalog(self):
        self.catalog.refresh()
        catalog_file = self.catalog.paths.catalog
        content = catalog_file.read_bytes()
        original = self.catalog.resolve("C01", "dense", physical=True)
        with original.open("ab") as stream:
            stream.write(b"altered")
        with self.assertRaisesRegex(ValueError, "alterado"):
            self.catalog.refresh()
        self.assertEqual(catalog_file.read_bytes(), content)
        original.write_bytes(original.read_bytes()[:-7])

        late_id = uuid4().hex
        destination = self.manifest.parent.with_name(late_id) / self.manifest.name
        older = read_json(self.manifest)
        shutil.copytree(self.manifest.parent, destination.parent)
        write_json(destination, older | {"execution_id": late_id, "run_path": destination.parent.relative_to(self.root).as_posix()})
        os.utime(self.manifest, (10, 10))
        with self.assertRaises(AmbiguousPublication):
            self.catalog.refresh()
        os.utime(destination, (1, 1))
        with self.assertRaises(AmbiguousPublication):
            self.catalog.refresh()
        self.assertEqual(catalog_file.read_bytes(), content)

    def test_broken_links_cycles_and_real_file_collisions(self):
        paths = self.catalog.paths
        link = paths.experiments / "C01/dense.ply"
        link.parent.mkdir(parents=True)
        link.write_bytes(b"arquivo do pesquisador")
        with self.assertRaises(FileExistsError):
            self.catalog.refresh()
        self.assertEqual(link.read_bytes(), b"arquivo do pesquisador")
        self.assertFalse(paths.catalog.exists())

        link.unlink()
        self.catalog.refresh()
        relative = link.readlink()
        link.unlink()
        link.symlink_to("missing.ply")
        with self.assertRaises(FileNotFoundError):
            self.catalog.validate()
        link.unlink()
        link.symlink_to(link.name)
        with self.assertRaisesRegex(ValueError, "Ciclo"):
            self.catalog.validate()
        link.unlink()
        link.symlink_to(relative)
        paths.raw.symlink_to("/tmp", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "fora do repositório"):
            paths.path(paths.raw / "source")
        self.assertFalse(paths.path("data/missing").exists())
        with self.assertRaises(FileNotFoundError):
            paths.path("data/missing", strict=True)

    def test_stale_review_cannot_be_used_by_the_resolver(self):
        self.catalog.refresh()
        manifest = read_json(self.manifest)
        original_review = self.root / manifest["request"]["publications"]["C03"]["dense_visual"]["path"]
        (original_review.parent / "new.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "decisões"):
            self.catalog.resolve("C03", "dense")

    def test_pinned_storage_revisions_do_not_accept_other_code_or_scientific_input(self):
        path, (before, after) = next(iter(COMPATIBLE_SOURCES.items()))
        self.assertTrue(source_matches(path, before, after))
        self.assertEqual(checkpoint_source_hash(path, after), before)
        self.assertFalse(source_matches(path, before, "0" * 64))
        self.assertFalse(source_matches("data/raw/photo.jpg", before, after))


class ArticlePublisherTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.publisher = ArticlePublisher(self.root)
        self.paper = self.publisher.paths.paper
        (self.paper / "variables").mkdir(parents=True)
        (self.paper / "variables/baseline.tex").write_text(r"\newcommand{\baseline}{7}" + "\n")

    def candidate(self, name, value, macro="sfmCount"):
        directory = self.root / "diagnostics" / name
        files = {}
        for part, content in (
            ("figures/08h-count.pdf", f"figure {value}"),
            ("variables/08h_count.tex", rf"\newcommand{{\{macro}}}{{{value}}}"),
        ):
            path = directory / part
            path.parent.mkdir(parents=True)
            path.write_text(content)
            files[part] = file_record(path)
        manifest = write_json(directory / "manifest.json", {"products": files})
        return self.publisher.prepare("08h", directory, files, manifest=manifest)

    def test_prepare_publish_gate_and_idempotence(self):
        draft = self.candidate("first", 9)
        self.assertFalse((self.paper / "figures").exists())
        with self.assertRaisesRegex(ValueError, "aprovação exigida"):
            self.publisher.publish(draft, approval_check=lambda: "technically_valid")
        outputs = self.publisher.publish(draft, approval_check=lambda: "approved_with_limitations")
        self.assertEqual(self.publisher.current("08h")["approval"], "approved_with_limitations")
        self.assertEqual([path.name for path in outputs], ["08h-count.pdf", "08h_count.tex"])
        for path in outputs:
            self.assertFalse(path.is_symlink())
            self.assertNotEqual(path.stat().st_ino, (draft.directory / path.relative_to(self.paper)).stat().st_ino)
        aggregate = self.paper / "variables_all.tex"
        self.assertEqual(set(macro_names(aggregate.read_text())), {"baseline", "sfmCount"})
        age = aggregate.stat().st_mtime_ns
        self.publisher.publish(draft, approval_check=lambda: "approved_with_limitations")
        self.assertEqual(aggregate.stat().st_mtime_ns, age)

    def test_candidate_mutation_and_duplicate_preserve_last_published_bundle(self):
        approved = self.candidate("first", 8)
        outputs = self.publisher.publish(approved, approval_check=lambda: "approved")
        saved = {path: path.read_bytes() for path in (*outputs, self.paper / "variables_all.tex")}
        duplicate = self.candidate("duplicate", 5, macro="baseline")
        with self.assertRaisesRegex(ValueError, "Duplicate|macro publicado mudou"):
            self.publisher.publish(duplicate, approval_check=lambda: "approved")
        altered = self.candidate("altered", 7)
        (altered.directory / "figures/08h-count.pdf").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "alterado"):
            self.publisher.publish(altered, approval_check=lambda: "approved")
        self.assertEqual({path: path.read_bytes() for path in saved}, saved)

    def test_partial_replacement_is_rolled_back(self):
        first = self.candidate("first", 8)
        self.publisher.publish(first, approval_check=lambda: "approved")
        original_receipt = self.publisher.current("08h")
        second = self.candidate("second", 9)
        replace = Path.replace

        def interrupt(path, target):
            if target == self.paper / "variables_all.tex" and path.name == "variables_all.tex":
                raise KeyboardInterrupt
            return replace(path, target)

        with patch.object(Path, "replace", interrupt), self.assertRaises(KeyboardInterrupt):
            self.publisher.publish(second, approval_check=lambda: "approved")
        self.assertEqual(self.publisher.current("08h"), original_receipt)
        self.assertEqual((self.paper / "figures/08h-count.pdf").read_text(), "figure 8")
        self.assertIn("{8}", (self.paper / "variables/08h_count.tex").read_text())
        self.assertIn("{8}", (self.paper / "variables_all.tex").read_text())

    def test_consolidation_names_collisions_and_shared_diagnostics_files(self):
        snippets = {"b.tex": r"\newcommand*{\oldName}{2}", "a.tex": "% \\def\\oldName{0}\n\\def\\first{4}"}
        self.assertEqual(consolidated_tex(snippets), consolidated_tex(dict(reversed(list(snippets.items())))))
        with self.assertRaisesRegex(ValueError, "oldName"):
            consolidated_tex(snippets | {"c.tex": r"\providecommand\oldName{3}"})
        candidate = self.candidate("first", 8)
        (self.paper / "figures").mkdir()
        (self.paper / "figures/08h-COUNT.pdf").write_text("pesquisador")
        with self.assertRaisesRegex(ValueError, "Colisão"):
            self.publisher.publish(candidate, approval_check=lambda: "approved")
        working = self.root / "data/run"
        working.mkdir(parents=True)
        with report_outputs(self.root, "08c", working) as report:
            (report / "figures").mkdir()
            (report / "figures/08c-full.pdf").write_bytes(b"figure")
        physical, = ProjectPaths(self.root).diagnostic_stage("08_sfm/preparation").glob("runs/*/figures/*.pdf")
        self.assertEqual(physical.stat().st_ino, (working / "figures/08c-full.pdf").stat().st_ino)
