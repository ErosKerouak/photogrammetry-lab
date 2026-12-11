"""Verify new scientific synthesis operations with temporary, deterministic fixtures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from photogrammetry_lab.armazenamento import json_text
from photogrammetry_lab.auditoria_sintese import ASSIGNMENT, LEGACY_ASSIGNMENT
from photogrammetry_lab.build_variables_tex import consolidated_tex, macro_names
from photogrammetry_lab.catalogo_produtos import SCHEMA, ProductCatalog
from photogrammetry_lab.diagnosticos_sintese import inspect_article, write_synthesis_macros
from photogrammetry_lab.filtragem_nuvens import _publish_artifact
from photogrammetry_lab.metricas_comparacao import POINT_I, SAMPLES, STRATEGIES, VECTOR
from photogrammetry_lab.metricas_relevo import POINT_T, add_vector_diagnostics
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.revisao_classificacao import _reference
from photogrammetry_lab.sintese_resultados import (
    MAIN, PRODUCTS_12C, RUN_STAGE, STAGE, building_sensitivity, control_sensitivity, hierarchical_decomposition,
    load_current_synthesis, planimetric_summary, reference_method_comparison, synthesis_catalog_entry,
)


def pair(experiment, building, number, dx, dy, *, strategy=MAIN):
    return dict(experiment=experiment, building_id=building, vertex_id=f"V{number:02}", delta_x_m=dx, delta_y_m=dy,
                strategy=strategy, n_photos=2, x_i_m=float(dx), y_i_m=float(dy), z_i_m=1.0, x_o_m=0.0, y_o_m=0.0,
                **dict.fromkeys(SAMPLES, True))


def model(frame):
    result = frame.assign(x_t_m=frame.x_i_m / 2, y_t_m=frame.y_i_m / 2, z_t_m=0.0,
                          model_eligible=frame.vertex_id.ne("V02"),
                          plane_available=False, x_plane_m=np.nan, y_plane_m=np.nan)
    result.loc[~result.model_eligible, POINT_T] = np.nan
    return add_vector_diagnostics(result)


class SynthesisMathTests(unittest.TestCase):
    def test_hierarchy_weights_roofs_by_pairs_and_separates_between_roof_variation(self):
        data = pd.DataFrame([
            pair("C01", "E01", 1, 4, 0), pair("C01", "E01", 2, 2, 0), pair("C01", "E02", 1, -1, 0),
        ])
        summary, local = hierarchical_decomposition(data)
        row = summary.loc[summary.scope.eq("global")].iloc[0]
        self.assertAlmostEqual(row.sum_squared_discrepancies_m2, 21)
        self.assertAlmostEqual(row.sum_squared_shift_m2, 19)
        self.assertAlmostEqual(row.sum_squared_shape_m2, 2)
        self.assertAlmostEqual(row.shift_fraction, 19/21)
        self.assertAlmostEqual(row.pooled_shift_m, 5/3)
        self.assertAlmostEqual(row.sum_squared_between_roofs_m2+row.sum_squared_pooled_mean_m2, 19)
        self.assertAlmostEqual(row.mse_m2, 7)
        np.testing.assert_allclose(local.shift_fraction + local.shape_fraction, 1)
        again, _ = hierarchical_decomposition(data.iloc[::-1])
        pd.testing.assert_frame_equal(again, summary)

    def test_hierarchy_handles_empty_samples_and_zero_mse(self):
        data = pd.DataFrame([pair("C01", "E01", 1, 0, 0)])
        zero, _ = hierarchical_decomposition(data)
        self.assertEqual(zero.iloc[0].mse_m2, 0)
        self.assertTrue(np.isnan(zero.iloc[0].shift_fraction))
        empty, local = hierarchical_decomposition(data.iloc[:0])
        self.assertEqual(len(local), 0)
        self.assertEqual(empty.iloc[0].n_pairs, 0)
        self.assertTrue(np.isnan(empty.iloc[0].mse_m2))

    def test_weighting_means_mses_before_root_and_retains_original_flags(self):
        data = pd.DataFrame([
            pair("C01", "E01", 1, 4, 0), pair("C01", "E01", 2, 2, 0), pair("C01", "E02", 1, -1, 0),
        ])
        preserved = data.copy(deep=True)
        stats = planimetric_summary(data).loc[lambda f: f.scope.eq("global")].iloc[0]
        self.assertAlmostEqual(stats.rmse_xy_m, np.sqrt(21/3))
        self.assertAlmostEqual(stats.equal_building_rmse_xy_m, np.sqrt((10+1)/2))
        pd.testing.assert_frame_equal(data, preserved)

    def test_excludes_every_building_and_keeps_full_and_modeled_denominators(self):
        data = pd.DataFrame([pair("C01", f"E{i:02}", n, i+n, n) for i in range(1, 6) for n in (1, 2)])
        predicted = model(data)
        intact = data.copy(deep=True)
        results = building_sensitivity(data, predicted, data.assign(strategy=STRATEGIES[1])).set_index("subset")
        self.assertEqual(results.index.tolist(), ["all", *(f"without_E{i:02}" for i in range(1, 6)), "without_E02_E04"])
        self.assertEqual(results.loc["all", "n_pairs"], 10)
        self.assertEqual(results.loc["all", "relief_modeled_pairs"], 5)
        self.assertEqual(results.loc["without_E02_E04", "relief_modeled_pairs"], 3)
        self.assertEqual(results.loc["without_E02_E04", "n_buildings"], 3)
        self.assertNotEqual(results.loc["all", "rmse_xy_m"], results.loc["all", "relief_observed_rmse_m"])
        pd.testing.assert_frame_equal(data, intact)

    def test_comparison_of_methods_requires_exact_homologous_keys(self):
        a = pd.DataFrame([pair("C01", "E01", 1, 2., 0.)])
        c = a.assign(strategy=STRATEGIES[2], x_i_m=1.)
        data = pd.concat([a, c], ignore_index=True)
        products = reference_method_comparison(data).set_index("method")
        self.assertAlmostEqual(products.loc["orthophoto", "rmse_xy_m"], 2.)
        self.assertAlmostEqual(products.loc["experimental_intersection", "rmse_xy_m"], 1.)
        with self.assertRaisesRegex(ValueError, "mesmas chaves"):
            reference_method_comparison(pd.concat([a, c.assign(vertex_id="V99")], ignore_index=True))


class ControlTests(unittest.TestCase):
    def test_nested_post_inspection_samples_and_existing_predictions(self):
        control = pd.DataFrame([
            dict(experiment="C01", building_id="E01", vertex_id=f"V{i:02}", orthophoto_id="ortho", mdt_id="mdt",
                 pair_valid=True, manual_x_m=float(i), manual_y_m=0., final_x_m=0., final_y_m=0., delta_x_m=float(i), delta_y_m=0.,
                 distance_m=float(i), delta_x_px=10.*i, delta_y_px=0., distance_px=10.*i,
                 manual_radiometric_image="I_264")
            for i in range(1, 4)
        ])
        old = control.copy(deep=True)
        cases = control.iloc[[2, 1]]
        model = pd.DataFrame([
            dict(strategy=STRATEGIES[1], experiment="C01", building_id="E01", vertex_id=f"V{i:02}", orthophoto_id="ortho",
                 mdt_id="mdt", radiometric_image=image, model_eligible=True, x_t_m=.5, y_t_m=0., z_t_m=0.)
            for i, image in [(1, "I_264"), (2, "I_265")]
        ])
        summary, individual = control_sensitivity(control, cases, model)
        self.assertEqual(summary.n_pairs.tolist(), [3, 2, 1])
        self.assertAlmostEqual(summary.rmse_xy_m.iloc[0], np.sqrt(14/3))
        self.assertAlmostEqual(summary.iloc[1].excluded_sum_squares_fraction, 9/14)
        self.assertEqual(summary.n_prediction_control_pairs.tolist(), [1, 1, 1])
        self.assertEqual(json.loads(summary.prediction_case_keys.iloc[0]), [["C01", "E01", "V01"]])
        self.assertTrue(individual.loc[individual.vertex_id.eq("V02"), "prediction_to_control_m"].isna().all())
        pd.testing.assert_frame_equal(control, old)


class ProductTests(unittest.TestCase):
    def test_current_catalog_requires_upstream_artifact_identity(self):
        with TemporaryDirectory() as tmp:
            p = ProjectPaths(tmp)
            for path in (p.paper, p.processed, p.results, p.root/"code"):
                path.mkdir(parents=True, exist_ok=True)
            refs = {}
            for name in ("consolidation", "comparison", "relief", "control_review", "reconstruction", "filtering"):
                file = p.processed/f"{name}.json"
                file.write_text("{}")
                refs[name] = _reference(p, file)
            p.catalog.write_text(json_text(dict(schema=SCHEMA, diagnostics={}, experiments={},
                                               reconstruction={"manifest": refs["reconstruction"]},
                                               filtering={"policy": refs["filtering"]})))
            assignment = p.path(ASSIGNMENT)
            assignment.parent.mkdir()
            assignment.write_text("course assignment")
            refs["files"] = {LEGACY_ASSIGNMENT: _reference(p, assignment) | {"path": LEGACY_ASSIGNMENT}}
            manuscript = p.paper / "content.tex"
            manuscript.write_text("initial article")
            refs["manuscript_at_audit"] = {"content.tex": _reference(p, manuscript)}

            def products(work, _):
                for name in set(PRODUCTS_12C.values()) - {"manifest.json"}:
                    (work/name).write_text("synthetic\n")
                return {"readiness": {"inputs_ready_for_13": True}}

            request = dict(stage=RUN_STAGE, sources=refs, versions={"relief_12b": "test"})
            artifact = _publish_artifact(p.processed/STAGE, request, products)
            (artifact.directory.parent/"current.json").write_text(json_text(_reference(p, artifact.path)))
            current = {"products": {"manifest": refs["relief"]}}
            with patch("photogrammetry_lab.auditoria_sintese.relief_catalog_entry", return_value=current):
                catalog = ProductCatalog(p.root)
                catalog.refresh(synthesis_only=True)
                self.assertEqual(load_current_synthesis(p.root).id, artifact.id)
                assignment.write_text("course ASSIGNMENT")
                with self.assertRaisesRegex(ValueError, "alterado"):
                    catalog.resolve_synthesis("manifest")
                assignment.write_text("course assignment")
                manuscript.write_text("stage 13 edits")
                self.assertEqual(load_current_synthesis(p.root).id, artifact.id)
                self.assertTrue(_publish_artifact(p.processed/STAGE, request, products).reused)
                current["products"]["manifest"] = {"path": "superseded"}
                with self.assertRaisesRegex(ValueError, "outra execução"):
                    catalog.resolve_synthesis("manifest")
                catalog.refresh(synthesis_only=True)
                self.assertIsNone(synthesis_catalog_entry(p))
                self.assertTrue(artifact.path.is_file())

    def test_macros_match_values_and_are_deterministic(self):
        fields = dict(synthesis_available_rays_contour_shift_mse_percent=(19/21)*100,
                      synthesis_control_without_both_reviewed_pairs=10)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a, b = folder/"a.tex", folder/"b.tex"
            write_synthesis_macros(fields, a)
            write_synthesis_macros(fields, b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            raw = a.read_text()
            self.assertIn(r"\newcommand{\synthesisAvailableRaysContourShiftMsePercent}{90.4762}", raw)
            self.assertIn(r"\newcommand{\synthesisControlWithoutBothReviewedPairs}{10}", raw)
            self.assertEqual(len(macro_names(consolidated_tex({"a.tex": raw}))), 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                consolidated_tex({"a.tex": raw, "b.tex": raw})

    def test_editorial_scan_follows_active_includes_and_ignores_comments(self):
        with TemporaryDirectory() as tmp:
            paths = ProjectPaths(tmp)
            paths.paper.mkdir()
            paths.paper_figures.mkdir()
            (paths.paper/"article.tex").write_text(r"\input{content}")
            (paths.paper/"content.tex").write_text(
                r"\includegraphics{figures/found}" "\n"
                r"% \includegraphics{ignored}" "\n"
                r"\ref{missing-label}" "\n")
            (paths.paper_figures/"found.pdf").write_text("synthetic")
            found = inspect_article(paths).set_index("reference")
            self.assertEqual(found.index.tolist(), ["figures/found", "missing-label"])
            self.assertTrue(found.loc["figures/found", "exists"])
            self.assertFalse(found.loc["missing-label", "exists"])


if __name__ == "__main__":
    unittest.main()
