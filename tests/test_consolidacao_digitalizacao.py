"""Exercise stage 11C with synthetic observations, rasters and product directories."""

import json
from math import hypot, sqrt
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from shapely import Point, Polygon

from photogrammetry_lab.armazenamento import json_text, read_json
from photogrammetry_lab.auditoria_digitalizacao import audit_records
from photogrammetry_lab.build_variables_tex import macro_names
from photogrammetry_lab.catalogo_produtos import ProductCatalog, _check_reference
from photogrammetry_lab.consolidacao_digitalizacao import (
    CONSOLIDATION, PRODUCT_FILES, RUN_STAGE, control_statistics, evaluate_control,
    load_current_consolidation, summarize_assistance,
)
from photogrammetry_lab.filtragem_nuvens import _publish_artifact
from photogrammetry_lab.geometria_digitalizacao import SeamWindow, outline_geometry
from photogrammetry_lab.mosaicos import LocalGrid, seam_segments
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.reconstrucao_telhados import identity
from photogrammetry_lab.relatorio_digitalizacao import publish_consolidation, write_macros
from photogrammetry_lab.revisao_classificacao import _reference
from photogrammetry_lab.vetores_digitalizacao import GPKG, export_geopackage, vector_features, verify_geopackage

KEY = ("C99", "E42", "V01")
PRODUCTS = dict(proposal_run_id="proposal-run", proposal_case_id="case-run",
                orthophoto_id="ortho-run", mdt_id="terrain-run", configuration_id="K03")
NAMES = ("experiment", "building_id", "vertex_id")
REVIEWED = "2026-12-10T15:31:00-03:00"


def keys(key=KEY):
    return dict(zip(NAMES, key, strict=True))


def measurement(key=KEY, *, status="confirmed_proposal", xy=(100.125, 15.789), phase="assisted"):
    return keys(key) | PRODUCTS | dict(
        vertex_order=1, x_m=xy[0], y_m=xy[1], phase=phase, status=status,
        acquisition=status if phase == "assisted" else "unassisted_control",
        col_ortho=10.4, row_ortho=20.2, image="I_010", radiometric_image="I_010",
        reviewer="Researcher", notes="Test observation", view_angle_deg=18.3, seam_distance_m=None,
        valid_raster_pixel=True, review_event_id="final-example", timestamp=REVIEWED,
        candidate_id=None, proposed_candidate_id=None, prior_exposure_declared=False,
    )


def review_fixture():
    evidence = keys() | dict(image="I_010", col_obs=112.45, row_obs=111.2, status="confirmed", origem="manual")
    obs = evidence | dict(observation_id=identity(evidence), history_action=None, history_event_id=None)
    cid = identity(dict(execution_id=PRODUCTS["proposal_case_id"], observation_id=obs["observation_id"], root=1))
    record = measurement() | dict(candidate_id=cid, proposed_candidate_id=cid, proposed_x_m=100.125, proposed_y_m=15.789)
    candidate = keys() | PRODUCTS | dict(
        candidate_id=cid, root_index=1, image="I_010", mosaic_image="I_010", mosaic_valid=True, individual_valid=True,
        compatible=True, coverage_state="compatible", observation_id=obs["observation_id"], observation_status=obs["status"],
        observation_origin=obs["origem"], history_event_id=None, history_action=None,
        col_obs=obs["col_obs"], row_obs=obs["row_obs"], x_ortho_m=100.125, y_ortho_m=15.789, col_ortho=10.4, row_ortho=20.2,
    )
    proposal = dict(vertex_order=1, compatible_ids=(cid,), main_candidate_id=cid, proposed_image="I_010",
                    proposed_x_m=100.125, proposed_y_m=15.789, proposed_col=10.4, proposed_row=20.2)
    task = SimpleNamespace(products=PRODUCTS, images=("I_010", "I_020"))
    review = SimpleNamespace(control=(), proposals={KEY: proposal}, tasks={KEY[:2]: task},
                             plan=SimpleNamespace(observations={"E42": [obs]}), candidates={cid: candidate})
    return review, record


class ObservationAuditTests(unittest.TestCase):
    def test_accepts_persisted_confirmation_at_round_trip_precision(self):
        review, record = review_fixture()
        checked = audit_records(review, [record | {"x_m": record["x_m"] + 2e-13}], phase="assisted")
        self.assertEqual(set(checked), {KEY})

    def test_duplicate_missing_inactive_and_incompatible_configuration(self):
        review, record = review_fixture()
        cases = [([record, record], "duplicadas"),
                 ([], "ausentes"),
                 ([record, record | {"vertex_id": "V99"}], "fora do plano"),
                 ([record, record | {"experiment": "C00"}], "C00/E42/V01")]
        for records, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                audit_records(review, records, phase="assisted")

    def test_nonfinite_pending_version_order_and_shifted_proposal(self):
        review, record = review_fixture()
        cases = [({"x_m": float("nan")}, "coordenadas não finitas"),
                 ({"status": "pending"}, "pendentes"),
                 ({"orthophoto_id": "wrong"}, "versão"),
                 ({"vertex_order": 2}, "ordem"),
                 ({"x_m": record["x_m"] + 1e-6}, "coordenadas confirmadas"),
                 ({"image": "I_900"}, "fotografia medida fora")]
        for change, message in cases:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                audit_records(review, [record | change], phase="assisted")

    def test_bad_observation_lineage_and_invented_coordinate(self):
        review, record = review_fixture()
        review.candidates[record["candidate_id"]]["observation_id"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "sem proveniência"):
            audit_records(review, [record], phase="assisted")
        with self.assertRaisesRegex(ValueError, "feição não identificável"):
            audit_records(review, [record | {"status": "not_identifiable", "reason": "Oclusão pela vegetação"}],
                          phase="assisted")


def outline_rows(points):
    return [dict(experiment="C99", building_id="E42", vertex_id=f"V{3 * index + 1:02d}", vertex_order=10 * index,
                 x_m=xy[0] if xy is not None else None, y_m=xy[1] if xy is not None else None,
                 radiometric_image="I_010", digitized=xy is not None)
            for index, xy in enumerate(points)]


class GeometryTests(unittest.TestCase):
    def test_square_rectangle_concave_and_reversed(self):
        square = [(1100, 800), (1102, 800), (1102, 802), (1100, 802)]
        rectangle = [(0, 0), (3, 0), (3, 2), (0, 2)]
        concave = [(0, 0), (2, 0), (2, 2), (1, 1), (0, 2)]
        for points, area, length, orientation in (
            (square, 4, 8, "counterclockwise"), (rectangle, 6, 10, "counterclockwise"),
            (concave, 3, 6 + 2 * sqrt(2), "counterclockwise"), (rectangle[::-1], 6, 10, "clockwise"),
        ):
            with self.subTest(points=points):
                result, edges, polygon, _ = outline_geometry(outline_rows(points))
                self.assertTrue(result["valid"])
                self.assertEqual(result["area_m2"], area)
                self.assertAlmostEqual(result["perimeter_m"], length)
                self.assertEqual(result["ring_orientation"], orientation)
                self.assertEqual(list(polygon.exterior.coords), [*points, points[0]])
                self.assertEqual(edges[-1]["end_vertex_id"], "V01")

    def test_duplicate_zero_edge_and_self_intersection_are_preserved(self):
        for points, key in (
            ([(0, 0), (1, 0), (1, 0), (0, 1)], "zero_length_edges"),
            ([(0, 0), (2, 2), (2, 0), (0, 2)], "self_intersection"),
            ([(0, 0), (2, 1), (2, 0), (2, 1), (0, 2)], "duplicate_vertices"),
        ):
            with self.subTest(points=points):
                result, _, polygon, path = outline_geometry(outline_rows(points))
                self.assertEqual(result["geometry_status"], "invalid")
                self.assertTrue(result[key])
                self.assertIsNone(result["area_m2"])
                self.assertIsNone(polygon)
                self.assertEqual(list(path.geoms[0].coords), [*points, points[0]])
                self.assertAlmostEqual(result["trajectory_m"], path.length)

    def test_incomplete_leaves_gap_and_does_not_force_closure(self):
        summary, edges, polygon, path = outline_geometry(outline_rows([(0, 0), (2, 0), None, (0, 2)]))
        self.assertIsNone(polygon)
        self.assertEqual(summary["geometry_status"], "incomplete")
        self.assertEqual(summary["trajectory_m"], 2)
        self.assertEqual([e["available"] for e in edges], [True, False, False, False])
        self.assertEqual(list(path.geoms[0].coords), [(0, 0), (2, 0)])


def seam_window(values):
    source = np.array(values, dtype=np.uint8)
    grid = LocalGrid((0, 0, source.shape[1], source.shape[0]), 1)
    return SeamWindow(grid, source, source > 0, seam_segments(grid, source), {1: "I_001", 2: "I_002"})


class SeamTests(unittest.TestCase):
    def test_no_contact_single_crossing_and_reentry_with_equal_end_sources(self):
        straight = seam_window([[1, 2], [1, 2]])
        self.assertEqual(straight.edge((.2, .25), (.7, 1.5))["seam_relation"], "none")
        crossing = straight.edge((.2, .25), (1.7, 1.2))
        self.assertEqual(crossing["crossings"], 1)
        self.assertEqual(crossing["radiometric_transitions"], 1)
        self.assertAlmostEqual(json.loads(crossing["seam_contacts"])[0]["x_m"], 1)
        reentry = seam_window([[1, 2, 1], [1, 2, 1]]).edge((.1, .7), (2.9, .7))
        self.assertEqual(reentry["crossings"], 2)
        self.assertEqual([r["images"] for r in json.loads(reentry["radiometric_segments"])],
                         [["I_001"], ["I_002"], ["I_001"]])

    def test_tangent_endpoint_and_overlap(self):
        window = seam_window([[1, 1, 1], [1, 2, 1], [1, 1, 1]])
        tangent = window.edge((.4, 1.4), (1.6, 2.6))
        self.assertEqual(tangent["seam_relation"], "tangent")
        self.assertEqual(tangent["crossings"], 0)
        contact = window.edge((1, 2), (.4, 2.5))
        self.assertEqual(contact["endpoint_contacts"], 1)
        self.assertEqual(contact["crossings"], 0)
        overlap = window.edge((1, 1.15), (1, 1.85))
        self.assertEqual(overlap["seam_relation"], "overlap")
        self.assertAlmostEqual(overlap["seam_overlap_m"], .7)
        self.assertEqual(overlap["crossings"], 0)

    def test_nodata_does_not_form_a_seam(self):
        window = seam_window([[1, 0, 2], [1, 0, 2]])
        edge = window.edge((.5, 1.5), (2.5, 1.5))
        self.assertEqual(edge["seam_relation"], "none")
        self.assertEqual(edge["crossings"], 0)
        self.assertAlmostEqual(edge["invalid_length_m"], 1)
        self.assertAlmostEqual(edge["no_terrain_support_length_m"], 1)
        diagonal = seam_window([[1, 0], [0, 2]]).edge((.5, 1.5), (1.5, .5))
        self.assertEqual(diagonal["crossings"], 0)

    def test_only_seams_in_the_interior_count_and_shares_sum_to_area(self):
        window = seam_window([[1, 2], [1, 2]])
        interior, shares = window.interior(Polygon([(.2, .3), (1.8, .3), (1.8, 1.6), (.2, 1.6)]))
        self.assertAlmostEqual(interior["interior_seam_length_m"], 1.3)
        self.assertAlmostEqual(sum(r["area_m2"] for r in shares), 1.6 * 1.3)
        border, _ = window.interior(Polygon([(.2, .3), (1, .3), (1, 1.6), (.2, 1.6)]))
        self.assertEqual(border["interior_seam_length_m"], 0)


def control_fixture():
    key2, key3 = KEY[:2] + ("V09",), KEY[:2] + ("V21",)
    selection = (KEY, key2, key3)
    controls = [
        measurement(KEY, phase="control", status="manually_digitized", xy=(6, 8)),
        measurement(key2, phase="control", status="manually_digitized", xy=(1, 1)),
        measurement(key3, phase="control", status="manually_digitized", xy=(0, 3)),
    ]
    final = [measurement(KEY, xy=(3, 4)), measurement(key2, status="manually_digitized", xy=(1, 1)),
             measurement(key3, status="manually_corrected", xy=(0, 1))]
    proposals = {
        KEY: dict(proposed_x_m=2, proposed_y_m=4, proposed_image="I_010", main_candidate_id="main"),
        key2: dict(proposed_x_m=None, proposed_y_m=None, proposed_image=None, main_candidate_id=None),
        key3: dict(proposed_x_m=0, proposed_y_m=1, proposed_image="I_020", main_candidate_id="main3"),
    }
    return selection, controls, final, proposals


class ControlTests(unittest.TestCase):
    def _evaluate(self, selection, manual, final, proposals):
        return evaluate_control(selection, manual, final, proposals, {KEY[0]: 2}, {KEY: REVIEWED},
                                {KEY: REVIEWED}, {("control", KEY): "control-event"})

    def test_join_zero_pixel_conversion_and_control_statistics(self):
        selection, manual, final, proposals = control_fixture()
        frame = self._evaluate(selection, manual[::-1], final[::-1], proposals)
        self.assertEqual(list(frame.vertex_id), [key[2] for key in selection])
        np.testing.assert_allclose(frame.delta_x_m, [3, 0, 0])
        np.testing.assert_allclose(frame.delta_y_m, [4, 0, 2])
        np.testing.assert_allclose(frame.final_y_m, [4, 1, 1])
        np.testing.assert_allclose(frame.distance_m, [5, 0, 2])
        np.testing.assert_allclose(frame.distance_px, [2.5, 0, 1])
        self.assertTrue(frame.iloc[0].exposed_before_or_at_control)
        self.assertTrue(pd.isna(frame.iloc[1].raw_distance_m))
        sums = control_statistics(frame).set_index("group")
        all_final = sums.loc["all_final"]
        self.assertEqual(all_final.valid_pairs, 3)
        self.assertAlmostEqual(all_final.mean_vector_m, hypot(1, 2))
        self.assertAlmostEqual(all_final.mean_m, 7 / 3)
        self.assertAlmostEqual(all_final.rmse_x_m, sqrt(3))
        self.assertAlmostEqual(all_final.rmse_y_m, sqrt(20 / 3))
        self.assertAlmostEqual(all_final.rmse_xy_m, sqrt(29 / 3))
        self.assertAlmostEqual(all_final.rmse_xy_m, hypot(all_final.rmse_x_m, all_final.rmse_y_m))
        self.assertEqual(all_final.within_one_pixel_count, 2)
        self.assertEqual(all_final.within_two_pixel_count, 2)
        self.assertEqual(sums.loc["assisted_final", "valid_pairs"], 2)
        self.assertEqual(sums.loc["manual_final", "rmse_xy_m"], 0)
        self.assertEqual(sums.loc["raw_main", "valid_pairs"], 2)
        self.assertTrue(all_final.rmse_identity_verified)

    def test_missing_duplicate_or_incompatible_pairs(self):
        selection, manual, final, proposals = control_fixture()
        cases = [(manual[:-1], final, "ausentes"), (manual * 2, final, "duplicadas"),
                 (manual, final + final[:1], "duplicadas"),
                 (manual, [final[0] | {"orthophoto_id": "other"}] + final[1:], "Versões de ortofoto")]
        for selected, definitive, failure in cases:
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, failure):
                self._evaluate(selection, selected, definitive, proposals)

    def test_empty_control_and_non_identifiable_final_keep_expected_rows(self):
        stats = control_statistics(self._evaluate((), [], [], {})).set_index("group")
        self.assertEqual(stats.loc["all_final", "valid_pairs"], 0)
        selection, manual, final, proposals = control_fixture()
        final[0] |= dict(x_m=None, y_m=None, status="not_identifiable")
        frame = self._evaluate(selection, manual, final, proposals)
        self.assertEqual(len(frame), 3)
        self.assertFalse(frame.iloc[0]["pair_valid"])
        self.assertFalse(pd.isna(frame.iloc[0]["raw_distance_m"]))

    def test_assistance_denominators_distinguish_compatibility_and_main_suggestions(self):
        rows = pd.DataFrame([keys(key) | dict(status=state, digitized=True, main_candidate_id=main,
                             compatible_candidates_11a=count) for key, state, main, count in (
            (KEY, "confirmed_proposal", "main", 1), (KEY[:2] + ("V02",), "confirmed_alternative", None, 1),
            (KEY[:2] + ("V03",), "manually_digitized", None, 1), (KEY[:2] + ("V04",), "manually_digitized", None, 0),
        )])
        global_row = summarize_assistance(rows).loc[lambda t: t.scope.eq("global")].iloc[0]
        self.assertEqual((global_row.compatible_cases, global_row.direct_confirmations, global_row.principal_available), (3, 2, 1))
        self.assertEqual((global_row.assistance_pct, global_row.direct_confirmation_pct, global_row.principal_uptake_pct), (75, 50, 100))


class ExportTests(unittest.TestCase):
    def test_geopackage_preserves_xy_attributes_and_distinct_geometry_layers(self):
        first = keys() | dict(status="confirmed_proposal", digitized=True, x_m=1377.0725583655576,
                              y_m=961.5307212819126, mdt_z_aux_m=2.34, near_invalid_coverage=False)
        bowtie = [(1301, 970), (1303, 972), (1303, 970), (1301, 972)]
        bad, segments, _, trajectory = outline_geometry(outline_rows(bowtie))
        good, _, polygon, _ = outline_geometry(outline_rows([(1, 1), (2, 1), (2, 2), (1, 2)]))
        control = pd.DataFrame([keys() | dict(
            pair_valid=True, manual_x_m=1.43, manual_y_m=9.3, final_x_m=1.43, final_y_m=9.3, distance_m=0,
        )])
        group, different = KEY[:2], ("C99", "E43")
        contours = pd.DataFrame([keys() | bad, keys((*different, KEY[-1])) | good])
        layers = vector_features(pd.DataFrame([first]), pd.DataFrame([keys() | e for e in segments]), contours, control,
                                 {group: (None, trajectory), different: (polygon, None)})
        with TemporaryDirectory() as directory:
            path = Path(directory) / GPKG
            proof = export_geopackage(path, layers)
            self.assertEqual(proof, verify_geopackage(path, layers))
            self.assertIsNone(proof["epsg"])
            self.assertEqual(proof["layers"]["vertices"]["features"], 1)
            self.assertEqual(proof["layers"]["contornos_invalidos"]["geometry"], "MULTILINESTRING")
            self.assertEqual(proof["layers"]["contornos"]["features"], 1)
            self.assertEqual(proof["layers"]["discrepancias_controle"]["null_geometries"], 1)
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute("SELECT vertex_id, x_m, y_m FROM vertices").fetchone(),
                                 ("V01", first["x_m"], first["y_m"]))
            changed = dict(layers) | {"vertices": [(first | {"x_m": 0}, Point(first["x_m"], first["y_m"]))]}
            with self.assertRaisesRegex(ValueError, "Atributos divergentes"):
                verify_geopackage(path, changed)


def fake_snapshot(paths):
    pointer = paths.processed / CONSOLIDATION / "current.json"
    review_path = paths.processed / "review.json"
    review_path.parent.mkdir(parents=True)
    review_path.write_text(json_text({"snapshot_id": "original"}))
    review = dict(manifest=_reference(paths, review_path), snapshot_id="original", tables={}, events=[])
    witness = _reference(paths, review_path)
    sources = dict(review=review, selection={}, authority={}, approvals={}, configurations={},
                   proposals=dict(manifest=witness, current=witness, tables={}, cases={}))
    request = dict(stage=RUN_STAGE, sources=sources)
    readiness = dict.fromkeys(("expected_vertices", "digitized_vertices", "complete_contours", "valid_contours",
                               "invalid_contours", "confirmed_proposals", "confirmed_alternatives", "manually_digitized",
                               "manually_corrected", "not_identifiable_vertices", "control_measured", "control_valid_pairs"), 0)
    readiness["inputs_ready_for_12"] = True

    def build(work, _):
        for name, file in PRODUCT_FILES.items():
            if name != "manifest":
                (work / file).write_text(name)
        return dict(readiness=readiness)

    run = _publish_artifact(pointer.parent, request, build)
    pointer.write_text(json_text(_reference(paths, run.path)))
    return run, request, review_path


class ProvenanceTests(unittest.TestCase):
    def test_catalog_reuse_hashes_and_invalidation_after_new_decision(self):
        with TemporaryDirectory() as directory:
            paths = ProjectPaths(directory)
            run, request, review_path = fake_snapshot(paths)
            paths.results.mkdir()
            paths.catalog.write_text(json_text(dict(schema=1, experiments={}, diagnostics={})))
            catalog = ProductCatalog(paths.root)
            catalog.refresh(digitization_only=True)
            self.assertEqual(load_current_consolidation(paths.root).id, run.id)
            self.assertTrue(catalog.resolve_digitization("vertices").is_symlink())
            self.assertEqual(catalog.resolve_digitization("vertices", physical=True), run.directory / "vertices.csv")

            def unexpected_build(*_):
                self.fail("The verified immutable checkpoint should be reused.")

            self.assertTrue(_publish_artifact(run.directory.parent, request, unexpected_build).reused)
            source = catalog.resolve_digitization("vertices", physical=True)
            self.assertEqual(_check_reference(paths, catalog.status()["digitization"]["products"]["vertices"]), source)
            review_path.write_text(json_text({"snapshot_id": "modified"}))
            with self.assertRaisesRegex(ValueError, "alterado"):
                catalog.resolve_digitization("vertices")
            catalog.refresh(digitization_only=True)
            self.assertFalse((paths.results / "11_digitalizacao" / "vertices.csv").exists())
            self.assertTrue((run.directory / "vertices.csv").is_file())

    def test_publication_round_trip_macro_determinism_and_no_redefinitions(self):
        with TemporaryDirectory() as directory:
            paths = ProjectPaths(directory)
            run, _, _ = fake_snapshot(paths)
            assistance = pd.DataFrame([dict(scope="global", assistance_pct=90.75, direct_confirmation_pct=89,
                                            principal_uptake_pct=100)])
            tables = {"assistencia": assistance, "contornos": pd.DataFrame([dict(edges_crossing_seams=3, affected_by_seams=True)]),
                      "controle-estatisticas": control_statistics(evaluate_control((), [], [], {}, {}, {}, {}, {}))}

            def build(work, _):
                first, second = work / "variables" / "11c_digitization.tex", work / "comparison.tex"
                write_macros(run, tables, first)
                write_macros(run, tables, second)
                self.assertEqual(first.read_bytes(), second.read_bytes())
                names = macro_names(first.read_text())
                self.assertEqual(len(names), len(set(names)))
                self.assertGreater(len(names), 20)
                second.unlink()
                return {}

            report = _publish_artifact(paths.diagnostics / CONSOLIDATION / "reports",
                                       dict(consolidation=_reference(paths, run.path)), build)
            outcome = publish_consolidation(paths.root, run, report)
            self.assertTrue(outcome["article_products_published"])
            self.assertTrue(publish_consolidation(paths.root, run, report)["article_products_published"])
            snippet = paths.paper_variables / "11c_digitization.tex"
            names = macro_names(paths.paper_variables_all.read_text())
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(names, macro_names(snippet.read_text()))
            self.assertEqual(read_json(run.path)["request"]["stage"], RUN_STAGE)


if __name__ == "__main__":
    unittest.main()
