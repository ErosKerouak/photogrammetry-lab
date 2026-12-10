"""Review contracts and ipympl events on temporary synthetic scientific products."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from affine import Affine
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import rasterio

from photogrammetry_lab import interface_digitalizacao as ui
from photogrammetry_lab import revisao_digitalizacao as stage
from photogrammetry_lab.armazenamento import file_record, json_text, read_json
from photogrammetry_lab.mosaicos import LocalGrid
from photogrammetry_lab.ortorretificacao import PRODUCTS
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.propostas_digitalizacao import ProposalSettings
from photogrammetry_lab.revisao_classificacao import _reference


V1, V2, V4, V7 = "V01", "V02", "V04", "V07"
SIMPLE = ("C01", "E02")
MIXED = ("C01", "E01")
LAST = ("C02", "E01")
CONTROL = (*MIXED, V2)


class ReviewTests(TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.paths = ProjectPaths(workspace.name)
        self.inputs = self._inputs()
        self.store = stage.ReviewStore(self.inputs)
        self.session = stage.DigitizationSession(self.store)

    def _raster(self, path, data, *, labels=(), mask=None, nodata=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        bands = np.asarray(data)
        if bands.ndim == 2:
            bands = bands[None]
        with rasterio.open(path, "w", driver="GTiff", count=len(bands), dtype=bands.dtype, height=8, width=8,
                           transform=Affine(1, 0, 0, 0, -1, 8), nodata=nodata) as raster:
            raster.write(bands)
            for i, name in enumerate(labels, 1):
                raster.set_band_description(i, name)
            if mask is not None:
                raster.write_mask(np.asarray(mask, dtype=np.uint8) * 255)

    def _ortho(self, experiment):
        directory = self.paths.processed / "orthos" / experiment / f"ortho-{experiment}"
        rgb = np.full((3, 8, 8), 110, dtype=np.uint8)
        codes = np.tile([1, 1, 1, 1, 2, 2, 2, 2], (8, 1)).astype(np.uint8)
        codes[0, 0] = 0
        valid = codes > 0
        rasters = {key: directory / name for key, name in PRODUCTS.items()}
        self._raster(rasters["orthophoto"], rgb, mask=valid)
        self._raster(rasters["orthophoto_source"], codes)
        self._raster(rasters["orthophoto_validity"], valid.astype(np.uint8), labels=("valid",))
        self._raster(rasters["orthophoto_angle"], np.where(valid, 17.5, -9999).astype(np.float32))
        self._raster(rasters["orthophoto_view_count"], valid.astype(np.uint8))
        for image in ("I_264", "I_265"):
            self._raster(directory / image / "ortoimagem.tif", rgb, mask=np.ones((8, 8), dtype=bool))
        manifest = dict(request={"photographs": {"I_264": {"code": 1}, "I_265": {"code": 2}}},
                        products={p.name: file_record(p) for p in rasters.values()})
        path = directory / "manifest.json"
        path.write_text(json_text(manifest))
        (directory.parent / "current.json").write_text(json_text(_reference(self.paths, path)))
        return SimpleNamespace(id=directory.name, directory=directory, path=path, manifest=manifest)

    def _terrain(self, experiment):
        directory = self.paths.processed / "terrain" / f"mdt-{experiment}"
        altitude = directory / "mdt.tif"
        validity = directory / "mdt_validity.tif"
        support = directory / "mdt_support.tif"
        self._raster(altitude, np.full((8, 8), 3.5, np.float32), nodata=-9999)
        self._raster(validity, np.ones((5, 8, 8), np.uint8), labels=("valid", "hull", "direct", "main", "context"))
        self._raster(support, np.ones((3, 8, 8), np.float32), labels=("distance", "max_edge", "triangle_area"))
        return {"mdt": _reference(self.paths, altitude), "mdt_validity": _reference(self.paths, validity),
                "mdt_support": _reference(self.paths, support)}

    def _inputs(self):
        self.paths.raw.mkdir(parents=True)
        for image in ("i_264.jpg", "i_265.jpg"):
            Image.new("RGB", (48, 48), "#3a5260").save(self.paths.raw / image)
        runs = {name: self._ortho(name) for name in ("C01", "C02")}
        terrain = {name: self._terrain(name) for name in runs}
        grid = LocalGrid((0., 0., 8., 8.), 1.)
        base = self.paths.processed / "11_digitalizacao" / "proposals"
        batch = SimpleNamespace(id=sha256(b"synthetic production").hexdigest(), path=base / "fixture.json")
        base.mkdir(parents=True)
        batch.path.write_text("{}")
        reference = _reference(self.paths, batch.path)
        (base / "production_current.json").write_text(json_text(reference))
        configuration = dict(paths=self.paths, sources=terrain, grid=grid, settings=SimpleNamespace(origin=(0., 0.)),
                             authority={"eop": reference})
        poses = [(2.25, 2.37), (5.28, 2.5), (5.25, 5.5), (2.25, 5.5)]
        obs = {e: [dict(image=image, vertex_id=vertex, col_obs=float(i*7+7), row_obs=float(8+i*5))
                   for image in ("I_264", "I_265") for i, vertex in enumerate((V1, V2, V4, V7))]
               for e in ("E01", "E02")}
        plan = SimpleNamespace(paths=self.paths, base=base, runs=runs, ortho=SimpleNamespace(**configuration),
                               settings=ProposalSettings(), observations=obs, sources={"confirmed": reference},
                               review=dict.fromkeys(("current", "catalog", "policy_current"), reference))
        tasks, proposals, candidates = {}, {}, {}
        for task in (MIXED, SIMPLE, LAST):
            experiment, building = task
            products = dict(proposal_run_id=batch.id, proposal_case_id=f"{experiment}-{building}",
                            orthophoto_id=runs[experiment].id, mdt_id=f"mdt-{experiment}", configuration_id=experiment)
            tasks[task] = stage.ReviewTask(task, (V1, V2, V4, V7), ("I_264", "I_265"), (0., 0., 8., 8.),
                                           (0., 0., 8., 8.), products, ("Atenção sintética",) if task == MIXED else (), "")
            for i, (vertex, (x, y)) in enumerate(zip(tasks[task].vertices, poses, strict=True), 1):
                key = (*task, vertex)
                image = "I_265" if x >= 4 else "I_264"
                cid = "-".join(key)
                compatible = not (task == MIXED and vertex == V7)
                ambiguous = task == MIXED and vertex == V4
                candidates[cid] = dict(candidate_id=cid, x_ortho_m=x, y_ortho_m=y, terrain_z_m=3.5,
                                       image=image, mosaic_image=image, compatible=compatible, root_index=1, roots_on_ray=1)
                ids = [cid]
                if ambiguous:
                    bad = cid + "-bad"
                    candidates[bad] = candidates[cid] | dict(candidate_id=bad, image="I_264", compatible=False,
                                                           root_index=2, roots_on_ray=2)
                    ids.append(bad)
                main = cid if compatible and not ambiguous else None
                proposals[key] = dict(vertex_order=i, main_candidate_id=main, candidate_ids=tuple(ids),
                                      compatible_ids=(cid,) if compatible else (), ambiguous=ambiguous, near_seamline=False,
                                      manual_required=not compatible, proposed_x_m=x if main else None,
                                      proposed_y_m=y if main else None, proposed_image=image if main else None,
                                      geometric_state="ray_ambiguity_review" if ambiguous else
                                      "unique_candidate" if main else "source_mismatch")
        return stage.ReviewInputs(plan, batch, reference, tasks, proposals, candidates, (CONTROL,), 11)

    def _sample(self, xy=(6.123, 6.25)):
        state = self.session
        state.select("control", CONTROL)
        state.capture(xy)
        state.save_vertex("Teste", notes="Medição do controle.")
        return state

    def test_first_pending_and_reviewed_snapshot_roundtrip(self):
        self.assertEqual(self.session.key, CONTROL)
        self.assertFalse(self.store.directory.exists())
        state = self._sample()
        resumed = stage.DigitizationSession(self.store)
        self.assertEqual((resumed.phase, resumed.key), ("assisted", MIXED))
        self.assertIn(CONTROL, resumed.snapshot.records["control"])
        self.assertNotIn(CONTROL, resumed.records)
        self.assertEqual(state.snapshot.records["control"][CONTROL]["x_m"], 6.123)
        tables = stage.review_tables(self.inputs, resumed.snapshot)
        self.assertEqual(len(tables["observacoes_controle"]), 1)
        self.assertTrue(tables["observacoes_ortofotos"].empty)
        self.assertEqual(len(tables["estado_revisao"]), 13)
        self.assertEqual(self.inputs.control_seed, 11)

    def test_bulk_excludes_unresolved_control_ambiguity_invalid_candidates_and_draft(self):
        state = self.session
        state.select("assisted", MIXED)
        state.select_vertex(V2)
        with self.assertRaisesRegex(ValueError, "amostra de controle"):
            state.capture((5.3, 2.5))
        state.select_vertex(V1)
        state.capture((2.24, 2.45))
        self.assertEqual(state.principal_choices("Teste"), {})
        with self.assertRaisesRegex(ValueError, "pendências"):
            state.confirm_contour("Teste", notes="Inspeção.")
        state.clear()
        saved, remaining, advanced = state.confirm_contour("Teste", notes="Inspeção.")
        self.assertEqual((saved, remaining, advanced), (1, (V2, V4, V7), False))
        state.select_vertex(V4)
        with self.assertRaisesRegex(ValueError, "compatível"):
            state.choose("-".join((*MIXED, V4)) + "-bad", notes="Teste")
        state.select_vertex(V7)
        with self.assertRaisesRegex(ValueError, "compatível"):
            state.choose("-".join((*MIXED, V7)), notes="Teste")
        self.assertEqual(stage.review_status(self.inputs, state.snapshot)["partially_reviewed_tasks"], 1)

    def test_explicit_alternative_manual_correction_and_non_identifiable(self):
        state = self._sample()
        state.select("assisted", MIXED)
        state.select_vertex(V4)
        state.choose("-".join((*MIXED, V4)), notes="Confirmação visual da alternativa.", reason="Reconheci a ponta da cumeeira.")
        self.assertEqual(state.confirm_contour("Teste", notes="Inspeção."), (3, (V7,), False))
        alt = state.records[(*MIXED, V4)]
        self.assertEqual(alt["status"], "confirmed_alternative")
        state.select_vertex(V7)
        with self.assertRaisesRegex(ValueError, "descrição"):
            state.mark_unidentifiable("Teste", notes="Inspeção.", reason="Outro motivo")
        state.mark_unidentifiable("Teste", notes="Inspeção.", reason=stage.REASONS[0], detail="Copa sobre a esquina.")
        status = stage.review_status(self.inputs, state.snapshot)
        self.assertEqual(status["completed_tasks"], 1)
        self.assertEqual(status["complete_contours"], 0)
        self.assertEqual(status["not_identifiable"], 1)
        first = state.records[(*MIXED, V1)]
        state.select_vertex(V1)
        state.capture((2.45, 2.37))
        state.save_vertex("Teste", notes="Correção.", reason="Extremidade do beiral.")
        saved = state.records[(*MIXED, V1)]
        self.assertEqual(saved["status"], "manually_corrected")
        self.assertAlmostEqual(saved["correction_distance_m"], .2)
        self.assertEqual(saved["proposed_x_m"], first["proposed_x_m"])
        self.assertEqual(stage.review_status(self.inputs, self.store.read())["manually_corrected"], 1)
        self.assertTrue(any(first in event["records"] for event, _ in self.store.read().events))
        self.assertTrue(self.store.manifest_path.is_file())

    def test_bulk_advances_after_good_readback_and_keeps_saved_records(self):
        state = self.session
        state.select("assisted", SIMPLE)
        self.assertEqual(state.confirm_contour("Teste", notes="Correto."), (4, (), True))
        self.assertEqual(state.key, LAST)
        state.select("assisted", SIMPLE)
        self.assertFalse(state.principal_choices("Teste"))
        self.assertEqual(stage.review_status(self.inputs, state.snapshot)["complete_contours"], 1)
        self.assertEqual(len(read_json(self.store.manifest_path)["events"]), 1)

    def test_manual_without_proposal_and_subpixel_provenance(self):
        state = self.session
        state.select("assisted", MIXED)
        state.select_vertex(V7)
        for xy in ((8., 4.), (.3, 7.6)):
            with self.subTest(xy=xy):
                state.capture(xy)
                with self.assertRaises(ValueError):
                    state.save_vertex("Teste", notes="Clique inválido.")
                self.assertEqual(state.current_drafts()[V7], xy)
                self.assertFalse(self.store.manifest_path.exists())
        state.capture((4.55, 5.327))
        state.save_vertex("Teste", notes="Clique identificado.")
        row = self.store.read().records["assisted"][(*MIXED, V7)]
        self.assertEqual(row["status"], "manually_digitized")
        self.assertEqual((row["x_m"], row["y_m"], row["image"], row["view_angle_deg"]), (4.55, 5.327, "I_265", 17.5))
        self.assertAlmostEqual(row["mdt_z_m"], 3.5)
        self.assertAlmostEqual(row["col_ortho"], 4.05)
        self.assertAlmostEqual(row["row_ortho"], 2.173)
        self.assertEqual((row["pixel_col"], row["pixel_row"]), (4, 2))

    def test_deferral_and_navigation_keep_edits_without_counting_them(self):
        state = self.session
        state.select("assisted", MIXED)
        state.capture((2.3, 2.4))
        state.defer("Teste")
        self.assertEqual(state.key, SIMPLE)
        state.select("assisted", MIXED)
        self.assertEqual(state.current_drafts(), {V1: (2.3, 2.4)})
        self.assertEqual(stage.review_status(self.inputs, state.snapshot)["pending"], 12)
        self.assertEqual(state.snapshot.events[-1][0]["action"], "defer")

    def test_atomic_rollback_keeps_prior_tables_and_draft(self):
        state = self._sample()
        initial = self.store.read()
        state.select("assisted", SIMPLE)
        state.capture((2.25, 2.35))
        replace = Path.replace

        def interrupt(source, target):
            if source.name == "estado_revisao.csv" and source.parent.name.startswith("work-"):
                raise OSError("falha sintética durante a troca")
            return replace(source, target)

        with patch.object(Path, "replace", new=interrupt):
            with self.assertRaisesRegex(OSError, "falha sintética"):
                state.confirm_contour("Teste", notes="Não avançar.")
        self.assertEqual(state.key, SIMPLE)
        self.assertEqual(state.current_drafts(), {V1: (2.25, 2.35)})
        self.assertEqual(self.store.read().manifest, initial.manifest)

    def test_readback_failure_then_idempotent_retry(self):
        state = self.session
        state.select("assisted", SIMPLE)
        original = self.store._read_verified
        with patch.object(self.store, "_read_verified", side_effect=[original(), OSError("releitura sintética")]):
            with self.assertRaisesRegex(OSError, "releitura sintética"):
                state.confirm_contour("Teste", notes="Inspeção.")
        self.assertEqual(state.key, SIMPLE)
        self.assertEqual(len(self.store.read().events), 1)
        self.assertEqual(state.confirm_contour("Teste", notes="Inspeção."), (4, (), True))
        self.assertEqual(len(self.store.read().events), 1)

    def test_stale_session_or_product_cannot_overwrite_current_decisions(self):
        stale = stage.DigitizationSession(self.store)
        stale.select("assisted", SIMPLE)
        stale.capture((2.26, 2.39))
        state = self.session
        state.select("assisted", SIMPLE)
        state.confirm_contour("Teste", notes="Conjunto revisado.")
        with self.assertRaisesRegex(ValueError, "outra sessão"):
            stale.save_vertex("Teste", notes="Outro clique")
        self.assertTrue(stale.current_drafts())
        self.assertEqual(len(self.store.read().events), 1)
        pointer = self.inputs.plan.base / "production_current.json"
        pointer.write_text(json_text(self.inputs.batch_reference | {"sha256": "stale"}))
        with self.assertRaisesRegex(ValueError, "lote da 11A mudou"):
            state.defer("Teste")

    def test_control_exposure_is_separate_and_explicit_nonidentification_counts(self):
        state = self.session
        state.mark_unidentifiable("Teste", notes="Controle.", reason=stage.REASONS[1])
        state.select("assisted", MIXED)
        state.note_exposure("Teste")
        self.assertIn(CONTROL, self.store.read().exposures)
        self.assertFalse(state.records)
        self.assertEqual(self.store.read().events[-1][0]["action"], "exposure")
        info = stage.review_status(self.inputs, self.store.read())
        self.assertTrue(info["all_control_cases_reviewed"])
        self.assertEqual(info["control_not_identifiable"], 1)
        self.assertFalse(info["inputs_ready_for_11c"])

    def test_ready_accepts_explicit_nonidentification_without_inventing_contours(self):
        state = self.session
        state.mark_unidentifiable("Teste", notes="Controle.", reason=stage.REASONS[0])
        state.select("assisted", MIXED)
        state.confirm_contour("Teste", notes="Inspeção.")
        for vertex in (V4, V7):
            state.select_vertex(vertex)
            state.mark_unidentifiable("Teste", notes="Inspeção.", reason=stage.REASONS[1])
        for task in (SIMPLE, LAST):
            state.select("assisted", task)
            state.confirm_contour("Teste", notes="Inspeção.")
        reloaded = self.store.read()
        result = stage.review_status(self.inputs, reloaded)
        self.assertEqual((result["completed_tasks"], result["complete_contours"], result["pending"]), (3, 2, 0))
        self.assertEqual(result["not_identifiable"], 2)
        self.assertTrue(result["inputs_ready_for_11c"])
        self.assertTrue(stage.review_tables(self.inputs, reloaded)["observacoes_controle"].empty)

    def test_ipympl_capture_tools_borders_and_phase_separation(self):
        backend = plt.get_backend()
        plt.switch_backend("module://ipympl.backend_nbagg")
        self.addCleanup(plt.switch_backend, backend)
        state = self.session
        widget = ui.DigitizationWidget(state, reviewer="Teste")
        self.addCleanup(plt.close, widget.figure)
        self.assertEqual(widget.product.options, (("Mosaico final", "mosaic"),))
        self.assertEqual(widget.candidate.options, (("Escolha para inspecionar", None),))
        self.assertEqual(widget.targets, {})

        def click(xy, button=0):
            widget.canvas.draw()
            px, py = widget.ortho_axis.transData.transform(xy)
            for kind, pressed in (("button_press", 1 << button), ("button_release", 0)):
                widget.canvas.handle_event({
                    "type": kind, "x": px, "y": widget.canvas.get_renderer().height - py,
                    "button": button, "buttons": pressed, "modifiers": [],
                })

        for mode in ("zoom", "pan"):
            widget.tool.value = mode
            click((6.7, 6.4))
        self.assertEqual(state.drafts, {})
        widget.restore.click()
        click((6.7, 6.4))
        self.assertFalse(widget.save_vertex.disabled)
        widget.save_vertex.click()
        stored = state.snapshot.records["control"][CONTROL]
        widget.phase.value = "assisted"
        self.assertEqual(state.key, MIXED)
        self.assertEqual(widget.targets[V2][0], (5.28, 2.5))
        self.assertGreater(abs(stored["x_m"] - widget.targets[V2][0][0]), 1.)
        click((5.28, 2.5))
        self.assertEqual(state.vertex_id, V2)
        self.assertFalse(state.drafts)
        widget.product.value = "source"
        widget.tool.value = "measure"
        click((5.9, 2.1))
        self.assertFalse(state.drafts)
        self.assertTrue(widget.bulk.disabled)
        widget.product.value = "mosaic"
        click((5.9, 2.1))
        self.assertTrue(state.drafts)
        widget.close.click()
        self.assertFalse(widget.closed)
        widget.clear.click()
        widget.toggle.click()
        self.assertFalse(widget.targets)
        self.assertTrue(widget.bulk.disabled)
        widget.phase.value = "control"
        self.assertEqual(widget.candidate.options, (("Escolha para inspecionar", None),))
        self.assertNotIn("Proposta compatível", widget.status_table.value)
        self.assertIn("já estiveram disponíveis", widget.alerts.value)
