"""Exercise sequential verification with temporary GeoTIFFs and review records."""

from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import rasterio
import shapely

from photogrammetry_lab import catalogo_produtos, revisao_ortofotos
from photogrammetry_lab import verificacao_ortofotos as checks
from photogrammetry_lab.armazenamento import file_record, json_text, read_json
from photogrammetry_lab.interface_verificacao_ortofotos import CheckPointWidget
from photogrammetry_lab.mosaicos import LocalGrid
from photogrammetry_lab.ortorretificacao import PRODUCTS, STAGE
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.revisao_classificacao import _reference


class CheckPointTests(TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.paths = ProjectPaths(workspace.name)
        self.grid = LocalGrid((1372, 873, 1374, 875), .25)
        domain = shapely.box(*self.grid.bounds)
        self.plan = SimpleNamespace(
            paths=self.paths, grid=self.grid, regions=dict(main=domain, context=domain),
            diagnostics=self.paths.diagnostic_stage(STAGE), data=self.paths.processed / STAGE,
            sources=dict.fromkeys(catalogo_produtos.EXPERIMENTS, {}), settings=SimpleNamespace(origin=(0, 0)),
            require_ready=Mock(),
        )
        self.runs = {name: self._raster_run(name, "original") for name in catalogo_produtos.EXPERIMENTS}
        references = revisao_ortofotos.run_references(self.paths, self.runs)
        review = dict(runs=references, decisions=dict.fromkeys(self.runs, "approved"))
        self._patch(revisao_ortofotos, "_current_review", return_value=(review, None, {"pilot": references["C01"]}, None))
        self._patch(checks, "load_orthophoto", side_effect=lambda plan, name, reference: self.runs[name])
        self._patch(checks, "read_terrain", return_value=(self.grid, np.full(self.grid.shape, 2.5), {}))
        self.paths.catalog.parent.mkdir(parents=True)
        entries = {name: {"products": {"orthophoto": {"available": True, "manifest": ref}}}
                   for name, ref in references.items()}
        self.paths.catalog.write_text(json_text(dict(schema=catalogo_produtos.SCHEMA, experiments=entries)))
        self.xy = self.grid.transform @ (4.5, 2.5)

    def _patch(self, module, attribute, **kwargs):
        patcher = patch.object(module, attribute, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _raster_run(self, name, run_id):
        directory = self.plan.data / name / run_id
        directory.mkdir(parents=True)
        path = directory / "manifest.json"
        manifest = {"request": {"photographs": {"I_264": {"code": 1}}}}
        path.write_text(json_text(manifest))
        (directory.parent / "current.json").write_text(json_text(_reference(self.paths, path)))
        height, width = self.grid.shape
        profile = dict(driver="GTiff", width=width, height=height, transform=self.grid.transform)
        with rasterio.open(directory / PRODUCTS["orthophoto"], "w", count=3, dtype="uint8", **profile) as raster:
            raster.write(np.zeros((3, height, width), dtype=np.uint8))
            mask = np.full(self.grid.shape, 255, np.uint8)
            mask[0, 0] = 0
            raster.write_mask(mask)
        with rasterio.open(directory / PRODUCTS["orthophoto_source"], "w", count=1, dtype="uint8", **profile) as raster:
            source = np.ones(self.grid.shape, np.uint8)
            source[0, 1] = 255
            raster.write(source, 1)
        with rasterio.open(directory / PRODUCTS["orthophoto_angle"], "w", count=1, dtype="float32",
                           nodata=-9999, **profile) as raster:
            angle = np.full(self.grid.shape, 10, np.float32)
            angle[0, 2] = -9999
            raster.write(angle, 1)
        return SimpleNamespace(id=run_id, path=path, directory=directory, manifest=manifest)

    def _session(self):
        return checks.CheckPointSession(self.plan, self.runs)

    @staticmethod
    def _measure(session):
        return session.confirm(status="measured", reviewer="Revisor de teste", notes=checks.DEFAULT_NOTES)

    def test_restores_record_then_opens_first_pending(self):
        session = self._session()
        session.capture(self.xy)
        self.assertTrue(self._measure(session))
        reopened = self._session()
        self.assertEqual(reopened.current["experiment"], "C02")
        self.assertEqual([row["experiment"] for row in reopened.queue], list(catalogo_produtos.EXPERIMENTS))
        self.assertEqual(len(reopened.rows), 24)
        self.assertEqual({(row["point_id"], row["status"]) for row in reopened.rows if not row["inside_context"]},
                         {(35, "outside_domain"), (36, "outside_domain")})
        reopened.select(0)
        self.assertEqual(reopened.current["status"], "measured")
        self.assertEqual((reopened.current["x_m"], reopened.current["y_m"]), self.xy)
        with self.assertRaisesRegex(ValueError, "Corrigir"):
            reopened.capture(self.xy)
        self.assertEqual(checks.check_point_progress(reopened.rows), dict(
            expected_in_domain_measurements=8, measured=1, not_identifiable=0, pending=7, outside_domain=16,
            independent_check_point_ids_measured=1, all_check_points_reviewed=False,
            all_in_domain_check_points_measured=False,
        ))

    def test_navigation_defers_and_keeps_each_draft(self):
        session = self._session()
        session.capture(self.xy)
        session.select(7)
        self.assertIsNone(session.draft)
        self.assertTrue(session.next_pending())
        self.assertEqual(session.index, 0)
        self.assertEqual(session.draft, self.xy)
        session.capture((self.xy[0] + .01, self.xy[1]))
        self.assertNotEqual(session.draft, self.xy)
        self.assertTrue(session.next_pending())
        self.assertEqual(session.current["status"], "pending")
        session.select(0)
        session.clear()
        self.assertIsNone(session.draft)
        self.assertEqual(checks.check_point_progress(session.rows)["pending"], 8)

    def test_failed_readback_keeps_position_and_retry_uses_same_record(self):
        session = self._session()
        session.capture(self.xy)
        with patch.object(checks, "_observation", side_effect=[None, None]):
            with self.assertRaisesRegex(ValueError, "releitura"):
                self._measure(session)
        self.assertEqual(session.index, 0)
        self.assertEqual(session.current["status"], "pending")
        self.assertEqual(session.draft, self.xy)
        self.assertTrue(self._measure(session))
        self.assertEqual(session.index, 1)
        folder = self.plan.diagnostics / "check_points/C01/original/P33"
        self.assertEqual(len(list(folder.glob("*.json"))), 2)

    def test_positions_use_raster_affine_and_radiometric_provenance(self):
        session = self._session()
        xy = self.xy[0] + .04, self.xy[1] - .02
        session.capture(xy)
        self._measure(session)
        session.select(0)
        record = read_json(self.paths.path(session.current["observation_manifest"]))
        self.assertEqual((record["row"], record["col"]), (2, 4))
        self.assertEqual((record["x_m"], record["y_m"]), xy)
        self.assertEqual(record["nominal_half_pixel_reading_m"], .125)
        self.assertAlmostEqual(record["delta_x_m"], 1373.022 - xy[0])
        self.assertAlmostEqual(record["delta_y_m"], 873.959 - xy[1])
        self.assertAlmostEqual(record["distance_m"], np.hypot(record["delta_x_m"], record["delta_y_m"]))
        self.assertEqual((record["image"], record["view_angle_deg"], record["terrain_z_m"]), ("I_264", 10, 2.5))

    def test_invalid_clicks_and_outside_domain_do_not_write(self):
        session = self._session()
        with self.assertRaisesRegex(ValueError, "duas coordenadas"):
            session.capture((self.xy[0],))
        with self.assertRaisesRegex(ValueError, "finitas"):
            session.capture((np.nan, self.xy[1]))
        with self.assertRaisesRegex(ValueError, "posição clicada"):
            self._measure(session)
        for xy, message in [
            ((1374, 874), "fora do raster"), ((1373, 873), "fora do raster"),
            (self.grid.transform @ (.5, .5), "validade radiométrica"),
            (self.grid.transform @ (1.5, .5), "fotografia de origem"),
            (self.grid.transform @ (2.5, .5), "ângulo de visada"),
        ]:
            with self.subTest(xy=xy):
                session.capture(xy)
                with self.assertRaisesRegex(ValueError, message):
                    self._measure(session)
                self.assertEqual(session.index, 0)
                self.assertEqual(session.draft, xy)
        with self.assertRaisesRegex(ValueError, "fora do domínio"):
            checks.record_check_point(self.plan, "C01", 35, xy=self.xy, status="measured", reviewer="Teste",
                                      notes=checks.DEFAULT_NOTES, published_run=self.runs["C01"])
        self.assertFalse(self.plan.diagnostics.exists())

    def test_explicit_correction_keeps_revision_and_rejects_stale_session(self):
        first = self._session()
        first.capture(self.xy)
        self._measure(first)
        first.select(0)
        path = self.paths.path(first.current["observation_manifest"])
        before = file_record(path)
        concurrent = self._session()
        concurrent.select(0)
        for session in (first, concurrent):
            session.toggle_correction()
        first.capture((self.xy[0] - .01, self.xy[1]))
        self._measure(first)
        first.select(0)
        after = self.paths.path(first.current["observation_manifest"])
        self.assertNotEqual(after, path)
        self.assertEqual(file_record(path), before)
        self.assertEqual(read_json(after)["supersedes"], _reference(self.paths, path))
        concurrent.capture((self.xy[0] + .02, self.xy[1]))
        with self.assertRaisesRegex(ValueError, "outro registro vigente"):
            self._measure(concurrent)
        self.assertEqual(concurrent.index, 0)
        self.assertEqual(self._session().queue[0]["observation_manifest"], self.paths.relative(after))

    def test_replacement_has_its_own_queue_and_rejects_stale_commit(self):
        session = self._session()
        session.capture(self.xy)
        self._measure(session)
        session.capture(self.xy)
        self.runs["C02"] = self._raster_run("C02", "replacement")
        with self.assertRaisesRegex(ValueError, "mudou"):
            self._measure(session)
        self.assertEqual(session.index, 1)
        self.assertEqual(session.draft, self.xy)
        replacement = self._raster_run("C01", "replacement")
        rows = checks.point_inventory(self.plan, {"C01": replacement})
        self.assertEqual(rows[0]["status"], "pending")
        self.assertEqual(self._session().queue[0]["status"], "measured")

    def test_reviewed_queue_is_distinct_from_all_measured(self):
        session = self._session()
        for _ in range(7):
            session.capture(self.xy)
            self.assertTrue(self._measure(session))
        for notes in ("  ", checks.DEFAULT_NOTES):
            with self.assertRaisesRegex(ValueError, "justificativa específica"):
                session.confirm(status="not_identifiable", reviewer="Teste", notes=notes)
        absent = session.confirm(status="not_identifiable", reviewer="Teste", notes="A sombra encobre a feição.")
        self.assertFalse(absent)
        self.assertEqual(session.current["status"], "not_identifiable")
        self.assertIsNone(session.current["distance_m"])
        progress = checks.check_point_progress(self._session().rows)
        self.assertEqual((progress["measured"], progress["not_identifiable"], progress["pending"]), (7, 1, 0))
        self.assertTrue(progress["all_check_points_reviewed"])
        self.assertFalse(progress["all_in_domain_check_points_measured"])
        session.toggle_correction()
        session.capture(self.xy)
        self.assertFalse(self._measure(session))
        self.assertTrue(checks.check_point_progress(session.rows)["all_in_domain_check_points_measured"])
        self.assertEqual(checks.check_point_progress(session.rows)["independent_check_point_ids_measured"], 1)

    def test_ipympl_events_preview_save_and_block_navigation_tools(self):
        backend = plt.get_backend()
        plt.switch_backend("module://ipympl.backend_nbagg")
        self.addCleanup(plt.switch_backend, backend)
        self.paths.raw.mkdir()
        Image.new("RGB", (20, 20), "green").save(self.paths.raw / "i_264.jpg")
        path = self.paths.processed / "02_orientacao_exterior" / "medidas_pontos_verificacao.csv"
        path.parent.mkdir()
        path.write_text("image,point_id,col_obs,row_obs\nI_264,33,5.25,12.5\n")
        session = self._session()
        view = CheckPointWidget(session, reviewer="Autora do teste")
        self.addCleanup(plt.close, view.figure)
        np.testing.assert_allclose(view.photo_axis.lines[0].get_data(), [[5.25], [12.5]])
        self.assertEqual(view.ortho_axis.images[0].get_array().shape[:2], self.grid.shape)
        self.assertEqual(len(view.saved_marker.get_xdata()), 0)
        self.assertTrue(view.save.disabled)

        def click(axis, xy, button=0):
            view.canvas.draw()
            px, py = axis.transData.transform(xy)
            for kind, pressed in (("button_press", 1 << button), ("button_release", 0)):
                view.canvas.handle_event(dict(type=kind, x=px, y=view.canvas.get_renderer().height - py,
                                              button=button, buttons=pressed, modifiers=[]))

        click(view.photo_axis, (5.25, 12.5))
        click(view.ortho_axis, self.xy, button=1)
        for mode in ("zoom", "pan"):
            view.tool.value = mode
            click(view.ortho_axis, self.xy)
        self.assertIsNone(session.draft)
        view.restore.click()
        self.assertEqual(view.tool.value, "none")
        click(view.ortho_axis, self.xy)
        np.testing.assert_allclose(session.draft, self.xy, atol=1e-10)
        self.assertFalse(view.save.disabled)
        self.assertIn("Clique capturado", view.position_label.value)
        view.forward.click()
        self.assertTrue(view.save.disabled)
        view.back.click()
        self.assertFalse(view.save.disabled)
        view.close.click()
        self.assertFalse(view.closed)
        view.save.click()
        self.assertEqual(session.index, 1)
        self.assertEqual(view.progress.value, 1)
        view.back.click()
        np.testing.assert_allclose(view.saved_marker.get_xdata(), [self.xy[0]], atol=1e-10)
        self.assertIn("Medição salva", view.position_label.value)
