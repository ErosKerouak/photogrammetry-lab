"""Testes da etapa 06 com dados sintéticos e formatos legados reproduzíveis."""
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd


from photogrammetry_lab.dados_selecao import KEY, SUGGESTION_COLUMNS, save_table
from photogrammetry_lab.fotogrametria import CAM, IMAGE_IDS, ground_to_pixels, plane_intersection
from photogrammetry_lab.medicao_pontos import load_observations, save_observation
from photogrammetry_lab.prontidao_intersecao import ray_diagnostics
from photogrammetry_lab.selecao_edificacoes import SelecaoEdificacoes, SequentialMatchReviewer

FOUR = [(5800, 4370), (5820, 4370), (5820, 4390), (5800, 4390)]
SIX = [(5900, 4370), (5920, 4370), (5920, 4380), (5910, 4380), (5910, 4390), (5900, 4390)]


class Notebook06Tests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for folder in ("code", "paper/variables", "data/raw", "data/processed/05_recobrimentos"):
            (self.root / folder).mkdir(parents=True)
        eop = self.root / "data/raw/Pa_exte_trabalho.txt"
        eop.write_text(
            "IMAGEM XO(METROS) YO(METROS) ZO(METROS) OMEGA(RADIANOS) PHI(RADIANOS) KAPPA(RADIANOS)\n"
            + "".join(f"{image} {10 * k} 0 120 0 0 0\n" for k, image in enumerate(IMAGE_IDS)),
            encoding="utf8",
        )
        zone = self.root / "data/processed/05_recobrimentos/zona_triagem_com_margem.wkt"
        zone.write_text("POLYGON((-100 -100,100 -100,100 100,-100 100,-100 -100))")
        self.selection = SelecaoEdificacoes(self.root)
        self.selection.save_candidate("E01", 5810, 4380)
        self.selection.save_candidate("E02", 5910, 4380)

    def add(self, bid, points):
        for xy in points:
            self.selection.add_vertex(bid, *xy)

    def seed_proposals(self, coords=(5750, 4390)):
        rows = [
            dict(building_id=v.building_id, vertex_id=v.vertex_id, image="I_264",
                 col_suggested=coords[0], row_suggested=coords[1], epipolar_distance_px=1.0,
                 feature_matches=20, inliers=12, reproj_rmse_px=1.2, method="teste sintético",
                 status="revisar", col_ref=v.col_obs, row_ref=v.row_obs)
            for v in self.selection.vertices_df().itertuples()
        ]
        save_table(pd.DataFrame(rows, columns=SUGGESTION_COLUMNS), self.selection.suggestion_file)

    def test_quatro_vertices(self):
        s = self.selection
        self.add("E01", FOUR)
        s.finish_contour("E01")
        verts = s._vertices("E01")
        self.assertEqual(list(verts.vertex_id), ["V01", "V02", "V03", "V04"])
        self.assertTrue(verts.contorno_concluido.all())
        self.assertEqual(len(s.confirmed_observations()), len(FOUR))

    def test_seis_vertices_concavos(self):
        s = self.selection
        self.add("E02", SIX)
        s.finish_contour("E02")
        self.assertEqual(list(s._vertices("E02").ordem), list(range(1, 7)))
        self.assertTrue(s._vertices("E02").contorno_concluido.all())

    def test_adicao_exclusao_e_ordem(self):
        s = self.selection
        self.add("E01", FOUR)
        s.record_confirmed_point("E01", "V02", "I_264", 5750, 4390)
        s.record_confirmed_point("E01", "V03", "I_264", 5752, 4390)
        new = s.add_vertex("E01", 5810, 4370, after="V01")
        self.assertEqual(new["vertex_id"], "V05")
        self.assertEqual(list(s._vertices("E01").vertex_id), ["V01", "V05", "V02", "V03", "V04"])
        s.delete_vertex("E01", "V02")
        self.assertFalse(s.plan_df().vertex_id.eq("V02").any())
        self.assertEqual(s._decisions()[("E01", "V02", "I_264")]["col_obs"], 5750)
        self.assertEqual(s._decisions()[("E01", "V03", "I_264")]["col_obs"], 5752)
        new = s.add_vertex("E01", 5820, 4380, after="V05")
        self.assertEqual(new["vertex_id"], "V06")
        s.reorder_vertices("E01", ["V04", "V03", "V06", "V05", "V01"])
        s.finish_contour("E01")
        self.assertEqual(list(s._vertices("E01").vertex_id), ["V04", "V03", "V06", "V05", "V01"])

    def test_contorno_rejeita_duplicatas_e_autointersecao(self):
        s = self.selection
        self.add("E01", [FOUR[i] for i in (0, 2, 1, 3)])
        with self.assertRaisesRegex(ValueError, "duplicad|já existe|Já existe"):
            s.add_vertex("E01", *FOUR[0])
        with self.assertRaisesRegex(ValueError, "inválido"):
            s.finish_contour("E01")
        with self.assertRaisesRegex(ValueError, "fora"):
            s.save_vertex("E01", "V01", np.nan, 1, replace=True)
        s.reorder_vertices("E01", ["V01", "V03", "V02", "V04"])
        s.finish_contour("E01")

    def test_migra_csvs_legados_e_mantem_visibilidade(self):
        s = self.selection
        s.vertex_file.write_text(
            "building_id,vertex_id,image,col_obs,row_obs,observacoes\n"
            "E01,V02,I_357,5800.123456789123,4370,canto medido\n"
            "E01,V01,I_357,5820,4370,\n",
            encoding="utf8",
        )
        s.plan_file.write_text(
            "building_id,vertex_id,image,col_obs,row_obs,status,observacoes\n"
            "E01,V02,I_357,5800.123456789123,4370,medido,canto medido\n"
            "E01,V02,I_264,5801.25,4376.5,medido_revisado,verificado\n"
            "E01,V02,I_265,,,pendente,\n",
            encoding="utf8",
        )
        s.suggestion_file.write_text(
            "building_id,vertex_id,image,col_suggested,row_suggested,epipolar_distance_px,feature_matches,inliers,reproj_rmse_px,method,status\n"
            "E01,V02,I_264,5802,4377,2,20,10,1,SIFT,revisar\n"
            "E01,V02,I_265,5803,4377,2,20,10,1,SIFT,rejeitada_usuario\n",
            encoding="utf8",
        )
        s.record_visibility("E01", "I_264", "duvida", "sombra")
        original_vertices = s.vertex_file.read_bytes()
        _, plan = s.build_summary_and_plan()
        self.assertEqual(s.vertex_file.read_bytes(), original_vertices)
        self.assertEqual(list(s._vertices("E01").vertex_id), ["V02", "V01"])
        self.assertFalse(s._vertices("E01").contorno_concluido.any())
        observation = plan.loc[plan.vertex_id.eq("V02") & plan.image.eq("I_264")].iloc[0]
        self.assertEqual((observation.col_obs, observation.row_obs, observation.origem, observation.observacoes),
                         (5801.25, 4376.5, "medicao_legada", "verificado"))
        self.assertEqual(s.suggestions_df().query("image == 'I_265'").iloc[0].status, "rejeitada_usuario")
        self.assertEqual(s.visibility_df().query("building_id == 'E01' and image == 'I_264'").iloc[0].status, "duvida")
        self.assertEqual(len(s.confirmed_observations()), 3)

    def test_retomada_por_edificacao_foto_e_vertice(self):
        self.add("E01", FOUR)
        self.add("E02", SIX)
        reviewer = SequentialMatchReviewer(self.selection)
        for _ in range(len(IMAGE_IDS)):
            reviewer.next()
        reviewer.select("V06")
        resumed = SequentialMatchReviewer(SelecaoEdificacoes(self.root))
        self.assertEqual((resumed.slot, resumed.selected), (reviewer.slot, "V06"))
        self.assertEqual(len(resumed.vertex_ids), 6)
        resumed.previous()
        self.assertEqual(resumed.slot, ("E02", "I_264"))
        self.assertEqual(SequentialMatchReviewer(self.selection, resume=False).slot, ("E01", "I_264"))

    def test_decisoes_individuais_corrigir_e_desfazer(self):
        s = self.selection
        self.add("E01", FOUR)
        self.seed_proposals()
        reviewer = SequentialMatchReviewer(s, image_ids=["I_264", "I_265"])
        reviewer.accept("V01")
        self.assertEqual(reviewer.status("V02"), "proposta")
        self.assertEqual(reviewer.status("V01"), "confirmado")
        with self.assertRaises(ValueError):
            reviewer.reject("V01")
        reviewer.reject("V02")
        resumed = SequentialMatchReviewer(SelecaoEdificacoes(self.root), image_ids=["I_264", "I_265"])
        self.assertEqual(resumed.status("V02"), "rejeitada")
        resumed.undo("V02")
        self.assertEqual(resumed.status("V02"), "proposta")
        resumed.correct(5754, 4387, "V01")
        self.assertEqual(s.confirmed_observations().query("image == 'I_264'").iloc[0].origem, "manual")
        resumed.undo("V01")
        row = s.confirmed_observations().query("image == 'I_264'").iloc[0]
        self.assertEqual((row.col_obs, row.origem), (5750, "proposta_aceita"))
        resumed.next()
        resumed.previous()
        self.assertEqual(resumed.status("V02"), "proposta")
        self.assertEqual(len(s.confirmed_observations()), len(FOUR) + 1)

    def test_correcao_de_referencia_invalida_so_as_propostas_dependentes(self):
        s = self.selection
        self.add("E01", FOUR)
        self.seed_proposals()
        reviewer = SequentialMatchReviewer(s, image_ids=["I_264"])
        reviewer.accept("V01")
        reviewer.correct(5748, 4371, "V02")
        s.save_vertex("E01", "V01", 5799, 4370, replace=True)
        proposals = s.suggestions_df().set_index("vertex_id")
        self.assertEqual(proposals.loc["V01", "status"], "desatualizada")
        self.assertEqual(proposals.loc["V03", "status"], "revisar")
        self.assertEqual(s._raw_suggestions().query("vertex_id == 'V01'").iloc[0].col_suggested, 5750)
        obs = s.confirmed_observations().set_index(["vertex_id", "image"])
        self.assertEqual(obs.at[("V01", "I_357"), "col_obs"], 5799)
        self.assertEqual(obs.at[("V01", "I_264"), "col_obs"], 5750)
        self.assertEqual(obs.at[("V02", "I_264"), "col_obs"], 5748)
        with self.assertRaises(ValueError):
            s.record_confirmed_point("E01", "V01", "I_264", 123, 456)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV ausente")
    def test_sift_incremental_preserva_medicoes_e_propostas(self):
        s = self.selection
        self.add("E01", FOUR)
        self.seed_proposals()
        original = s._raw_suggestions()
        reviewer = SequentialMatchReviewer(s, image_ids=["I_264"])
        reviewer.accept("V01")
        s.add_vertex("E01", 5790, 4380)
        s.jpeg_paths["I_264"] = self.root / "I_264.jpg"
        grey = np.zeros((40, 40), np.uint8)
        with patch.object(s, "_crop", return_value=(grey, (0, 0, 40, 40))), patch("photogrammetry_lab.selecao_edificacoes.warnings.warn"):
            s.suggest_correspondences("E01")
            before = s.suggestion_file.read_bytes()
            s.suggest_correspondences("E01")
            self.assertEqual(s.suggestion_file.read_bytes(), before)
            pd.testing.assert_frame_equal(s._raw_suggestions().iloc[:len(FOUR)], original, check_dtype=False)
            self.assertEqual(len(s._raw_suggestions()), len(FOUR) + 1)
            s.suggest_correspondences("E01", overwrite=True)
        self.assertEqual(s.confirmed_observations().query("image == 'I_264'").iloc[0].col_obs, 5750)
        self.assertTrue((s.processed_dir / "propostas_anteriores.csv").is_file())

    def test_plano_dinamico_e_reexecucao_sem_duplicatas(self):
        s = self.selection
        self.add("E01", FOUR)
        self.add("E02", SIX)
        s.record_visibility("E02", "I_264", "nao")
        _, plan = s.build_summary_and_plan()
        self.assertEqual(len(plan), len(IMAGE_IDS) * (len(FOUR) + len(SIX)))
        self.assertFalse(plan.duplicated(KEY).any())
        _, repeated = SelecaoEdificacoes(self.root).build_summary_and_plan()
        pd.testing.assert_frame_equal(plan, repeated)

    def test_triagem_intersecao_e_epipolar(self):
        s = self.selection
        self.add("E01", FOUR)
        vertex = s._vertices("E01").iloc[0]
        xyz = plane_intersection(s.eop, s.ref, vertex.col_obs, vertex.row_obs, z=10)
        pixel, visible = ground_to_pixels(s.eop, "I_264", xyz)
        self.assertTrue(visible[0])
        band = s._vertex_epipolar_band("I_264", vertex.col_obs, vertex.row_obs)
        np.testing.assert_allclose(pixel[0], band[len(band) // 2], atol=1e-9)
        s.record_confirmed_point("E01", "V01", "I_264", *pixel[0])
        obs = s.confirmed_observations()
        report = s.intersection_diagnostics(obs).set_index("vertex_id")
        self.assertEqual(report.at["V01", "status"], "apto_para_intersecao")
        self.assertEqual(report.at["V01", "n_fotos_confirmadas"], 2)
        self.assertAlmostEqual(report.at["V01", "distancia_entre_raios_m"], 0.0, places=9)
        self.assertEqual(report.at["V02", "status"], "observacoes_insuficientes")
        parallel = obs.copy()
        ref_pixels = obs.query("vertex_id == 'V01' and image == 'I_357'").iloc[0]
        parallel.loc[parallel.image.eq("I_264"), ["col_obs", "row_obs"]] = [ref_pixels.col_obs, ref_pixels.row_obs]
        report = ray_diagnostics(s.eop, s.vertices_df(), parallel, 1.0).set_index("vertex_id")
        self.assertEqual(report.at["V01", "status"], "geometria_inadequada")

    def test_medicao_ponto_verificacao_rele_coordenada_subpixel_na_borda(self):
        path = self.root / "ponto_verificacao.csv"
        col, row = CAM.width - 1e-7, CAM.height - 0.5
        save_observation("I_264", 33, col, row, path)
        obs = load_observations(path).iloc[0]
        self.assertEqual((obs.col_obs, obs.row_obs), (col, row))
        with self.assertRaises(ValueError):
            save_observation("I_264", 33, CAM.width, row, path)

    def test_exporta_figuras_tabelas_e_macros(self):
        s = self.selection
        self.add("E01", FOUR)
        s.finish_contour("E01")
        old_macro = s.variables_dir / "01_teste.tex"
        old_macro.write_text(r"\newcommand{\calibracaoExistente}{123}" + "\n")
        s.jpeg_paths[s.ref] = self.root / "imagem-sintetica"
        left, top = 5700, 4300
        with patch.object(s, "_crop", return_value=(np.zeros((150, 150, 3), np.uint8), (left, top, 5850, 4450))):
            summary, plan = s.export_outputs()
        for figure in ("06-building-candidates", "06-roof-visibility", "06-roof-e01-vertices"):
            self.assertTrue((s.figures_dir / f"{figure}.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((s.figures_dir / f"{figure}.png").read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(len(pd.read_csv(s.confirmed_file)), len(FOUR))
        self.assertEqual(len(pd.read_csv(s.readiness_file)), len(FOUR))
        self.assertEqual(len(pd.read_csv(s.summary_file)), len(summary))
        self.assertIn(f"\\selectionMeasurementPlanCount}}{{{len(plan)}}}",
                      (s.root / "paper/variables_all.tex").read_text())
        self.assertIn(r"\calibracaoExistente", (s.root / "paper/variables_all.tex").read_text())
        config = json.loads((s.processed_dir / "configuracao.json").read_text())
        self.assertEqual(config["nominal_measurement_sigma_px"], 0.5)
        self.assertEqual(CAM.width, 11608)


if __name__ == "__main__":
    unittest.main()
