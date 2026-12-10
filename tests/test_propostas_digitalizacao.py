"""Check task contracts and provenance on small synthetic published rasters."""

from contextlib import ExitStack
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd
import rasterio
from shapely import LineString

from photogrammetry_lab import propostas_digitalizacao as stage
from photogrammetry_lab.armazenamento import file_record, json_text
from photogrammetry_lab.catalogo_produtos import MDT_LINKS, ORTHOPHOTO_LINKS
from photogrammetry_lab.fotogrametria import ground_to_pixels
from photogrammetry_lab.mosaicos import LocalGrid
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.reconstrucao_telhados import identity
from photogrammetry_lab.revisao_classificacao import _reference


class ProposalTests(TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.paths = ProjectPaths(workspace.name)
        self.grid = LocalGrid((0., 0., 8., 8.), 1.)
        self.settings = stage.ProposalSettings(seam_search_m=3., recognition_radius_m=3.)
        self.source = np.where(np.indices(self.grid.shape)[1] < 4, 1, 2).astype(np.uint8)
        self.source[0, 3] = 0

    def write_raster(self, path, values, descriptions=(), *, mask=None, nodata=None):
        bands = np.asarray(values)
        if bands.ndim == 2:
            bands = bands[None]
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", transform=self.grid.transform, count=len(bands),
                           width=self.grid.shape[1], height=self.grid.shape[0], dtype=bands.dtype, nodata=nodata) as raster:
            raster.write(bands)
            for i, name in enumerate(descriptions, 1):
                raster.set_band_description(i, name)
            if mask is not None:
                raster.write_mask(mask.astype(np.uint8) * 255)

    def create_ortho(self, name, photos, sources=None):
        folder = self.paths.processed / "orthos" / name / f"ortho-{name}"
        source = self.source if sources is None else sources
        rgb = np.zeros((3, *self.grid.shape), dtype=np.uint8)
        for image in photos:
            self.write_raster(folder / image / "ortoimagem.tif", rgb, mask=np.ones_like(source))
        products = {role: folder / value for role, value in ORTHOPHOTO_LINKS.items()}
        self.write_raster(products["orthophoto"], rgb, mask=source > 0)
        self.write_raster(products["orthophoto_source"], source)
        self.write_raster(products["orthophoto_validity"], (source > 0).astype(np.uint8), ("valid",))
        self.write_raster(products["orthophoto_angle"], np.where(source, 12., -9999.).astype(np.float32))
        self.write_raster(products["orthophoto_view_count"], (source > 0).astype(np.uint8))
        manifest = {"request": {"photographs": {image: {"code": code} for code, image in enumerate(photos, 1)}}}
        path = folder / "manifest.json"
        path.write_text(json_text(manifest))
        (folder.parent / "current.json").write_text(json_text(_reference(self.paths, path)))
        return SimpleNamespace(id=folder.name, directory=folder, path=path, manifest=manifest)

    def create_terrain(self, name, altitude):
        folder = self.paths.processed / "terrain" / f"mdt-{name}"
        products = {role: folder / value for role, value in MDT_LINKS.items()}
        self.write_raster(products["mdt"], np.full(self.grid.shape, altitude, np.float32), nodata=-9999)
        self.write_raster(products["mdt_validity"], np.ones((5, *self.grid.shape), np.uint8),
                          ("valid", "hull", "direct", "main", "context"))
        self.write_raster(products["mdt_support"], np.ones((3, *self.grid.shape), np.float32),
                          ("distance", "max_edge", "triangle_area"))
        path = folder / "manifest.json"
        path.write_text(json_text({"experiment": name, "altitude": altitude}))
        return {key: _reference(self.paths, file) for key, file in products.items()} | {
            "mdt_manifest": _reference(self.paths, path),
        }

    def test_categorical_provenance_masks_and_continuous_seam_distance(self):
        run = self.create_ortho("C01", ("I_264", "I_265"))
        with ExitStack() as stack:
            audit = stage.MosaicAudit(stack, run, self.grid, self.settings)
            matching = audit.sample("I_264", 3.75, 3.1)
            different = audit.sample("I_265", 3.75, 3.1)
            seam = audit.sample("I_265", 4., 3.1)
            gap = audit.sample("I_264", 3.5, 7.5)
            outside = audit.sample("I_264", 8., 3.1)
        self.assertTrue(matching["compatible"])
        self.assertEqual(matching["mosaic_image"], "I_264")
        self.assertEqual(different["coverage_state"], "source_mismatch")
        self.assertAlmostEqual(matching["col_ortho"], 3.25)
        self.assertAlmostEqual(matching["row_ortho"], 4.4)
        self.assertAlmostEqual(matching["seam_distance_m"], .25)
        self.assertAlmostEqual(seam["seam_distance_m"], 0)
        self.assertTrue(seam["near_seamline"])
        self.assertEqual(seam["mosaic_image"], "I_265")
        self.assertEqual(seam["local_photo_count"], 2)
        self.assertEqual(gap["coverage_state"], "invalid_coverage")
        self.assertGreater(gap["local_invalid_fraction"], 0)
        self.assertIsNone(outside.get("mosaic_image"))

    def test_multiple_candidates_preserve_alternatives_and_manual_case(self):
        ray = dict(intersection_state="unique", ray_view_angle_deg=4.)
        a = dict(candidate_id="a", compatible=True, near_seamline=False, near_invalid_coverage=False)
        b = a | dict(candidate_id="b", near_seamline=True)
        proposal = stage._vertex_proposal({"vertex_id": "V03"}, [a, b], [ray, ray])
        self.assertEqual(proposal["geometric_state"], "multiple_candidates")
        self.assertTrue(proposal["ambiguous"] and proposal["near_seamline"])
        self.assertEqual(json.loads(proposal["compatible_ids"]), ["a", "b"])
        self.assertIsNone(proposal["main_candidate_id"])
        self.assertEqual(proposal["review_status"], "pending")
        absent = stage._vertex_proposal({"vertex_id": "V01"}, [], [])
        self.assertTrue(absent["manual_required"])
        self.assertEqual(absent["geometric_state"], "no_observation")

    def test_contour_diagnostics_keep_original_edges_and_crossings(self):
        points = [dict(vertex_id=f"V{i:02d}", proposed_x_m=x, proposed_y_m=y)
                  for i, (x, y) in enumerate(((0, 0), (2, 2), (0, 2), (2, 0)), 1)]
        seams = [LineString([(1, -1), (1, 3)])]
        result = stage._contour_diagnostics(points, seams)
        self.assertTrue(result["contour_complete"])
        self.assertFalse(result["contour_diagnostically_valid"])
        self.assertEqual(result["self_intersections"], 1)
        self.assertEqual(result["edges_crossing_seams"], 4)
        points[1].update(proposed_x_m=None, proposed_y_m=None)
        result = stage._contour_diagnostics(points, seams)
        self.assertFalse(result["contour_complete"])
        self.assertIsNone(result["area_m2"])
        self.assertEqual(result["suggested_edges"], 2)

    def _plan(self):
        runs = {"C01": self.create_ortho("C01", ("I_264", "I_265")),
                "C02": self.create_ortho("C02", ("I_265", "I_266"))}
        terrain = {"C01": self.create_terrain("C01", 0.), "C02": self.create_terrain("C02", .5)}
        exterior = pd.DataFrame([[3., 3., 20., 0., 0., 0.], [6., 3., 20., 0., 0., 0.], [4., 3., 20., 0., 0., 0.]],
                                index=["I_264", "I_265", "I_266"],
                                columns=["X0", "Y0", "Z0", "omega", "phi", "kappa"])
        ref = self.paths.processed / "fixture.json"
        ref.write_text("{}")
        reference = _reference(self.paths, ref)
        ortho = SimpleNamespace(paths=self.paths, sources=terrain, grid=self.grid, exterior=exterior,
                                authority={"eop": reference}, settings=SimpleNamespace(origin=(0., 0.)),
                                inputs_valid=True, ready=True, pipeline_validated=True)
        vertices = [{"vertex_id": vertex, "vertex_order": order} for vertex, order in (("V01", 1), ("V03", 3), ("V07", 7))]
        obs = []
        for image, xy in [("I_264", (2., 3.)), ("I_265", (5., 3.))]:
            pixels, visible = ground_to_pixels(exterior, image, [[*xy, 0.]])
            self.assertTrue(visible[0])
            observation = dict(building_id="E01", vertex_id="V01", image=image, col_obs=float(pixels[0, 0]),
                               row_obs=float(pixels[0, 1]), origem="manual", status="medido_revisado",
                               history_action="corrigir", history_event_id=None)
            obs.append(observation | {"observation_id": identity(observation)})
        return stage.ProposalPlan(
            ortho, runs, {"E01": vertices, "E02": vertices}, {"E01": obs, "E02": []},
            {"E01": (4., 4.), "E02": (5., 5.)}, {"confirmed": reference}, {"mode": "direct"},
            dict.fromkeys(("manifest", "current", "catalog", "policy_current"), reference), self.settings, True,
        )

    def test_batches_preserve_order_coverage_and_scoped_cache(self):
        plan = self._plan()
        original, failures = stage.run_proposals(plan, "production", progress=None)
        self.assertFalse(failures)
        self.assertEqual(stage.load_proposals(plan, "production").id, original.id)
        proposals = original.table("propostas")
        self.assertEqual(list(proposals.vertex_id), ["V01", "V03", "V07"] * 4)
        self.assertEqual(proposals.loc[proposals.building_id == "E02", "manual_required"].sum(), 6)
        self.assertEqual(proposals.geometric_state.iloc[0], "multiple_candidates")
        self.assertTrue(proposals.review_status.eq("pending").all())
        self.assertFalse(any("measured" in name for name in proposals))
        self.assertEqual(set(original.table("raios").query("experiment == 'C02'").image), {"I_265"})
        self.assertTrue(stage.proposal_status(plan, production=original)["inputs_ready_for_11b"])
        cases = original.manifest["request"]["cases"]
        again, _ = stage.run_proposals(plan, "production", progress=None)
        self.assertEqual(original.id, again.id)
        self.assertEqual(original.table("amostra_controle").show_proposals.sum(), 0)
        self.assertEqual(original.table("amostra_controle").experiment.nunique(), 2)

        obs = plan.observations["E01"][0] | {"col_obs": 6001.}
        obs["observation_id"] = identity(obs)
        changed = replace(plan, observations=plan.observations | {"E01": [obs, plan.observations["E01"][1]]})
        self.assertIsNone(stage.load_proposals(changed, "production"))
        new, _ = stage.run_proposals(changed, "production", progress=None)
        newer = new.manifest["request"]["cases"]
        self.assertEqual({key for key in cases if cases[key] != newer[key]}, {"C01/E01"})
        path = changed.paths.path(cases["C01/E01"]["path"])
        self.assertEqual(file_record(path)["sha256"], cases["C01/E01"]["sha256"])

    def test_selection_uses_only_the_current_original_observations(self):
        base = self.paths.path(stage.SELECTION)
        base.mkdir(parents=True)
        result = self.paths.results / stage.SELECTION.name
        result.mkdir(parents=True)
        stage07 = self.paths.results / "07_intersecao_fotogrametrica/07d_roof_vertices.csv"
        stage07.parent.mkdir()
        stage07.write_text("unusable XYZ\n")
        vertices = [("E01", v, "I_264", 3., 4., "", i, v != "V02", True)
                    for i, v in enumerate(("V01", "V02", "V07", "V03"), 1)]
        pd.DataFrame(vertices, columns=stage.VERTEX_COLUMNS).to_csv(base / "vertices_referencia.csv", index=False)
        rows = [("E01", "V01", "I_264", 3., 4., "medido", "", "referencia")]
        cols = stage.PLAN_COLUMNS
        pd.DataFrame(rows, columns=cols).to_csv(base / "observacoes_confirmadas.csv", index=False)
        pd.DataFrame(rows + [("E01", "V07", "I_264", None, None, "pendente", "", "")], columns=cols).to_csv(
            base / "plano_medicoes_vertices.csv", index=False,
        )
        (base / "historico_revisao.json").write_text("[]")
        (base / "edificacoes_candidatas.csv").write_text("building_id,x_aprox_m,y_aprox_m\nE01,1,2\n")
        (result / "edificacoes_aprovadas.csv").write_text("building_id,approved,contorno_concluido,vertex_count\nE01,True,True,3\n")
        orders, obs, _, sources = stage._load_selection(self.paths, ("I_264",))
        self.assertEqual([r["vertex_id"] for r in orders["E01"]], ["V01", "V07", "V03"])
        self.assertEqual([r["vertex_id"] for r in obs["E01"]], ["V01"])
        self.assertTrue(all("07_intersecao" not in ref["path"] for ref in sources.values()))
