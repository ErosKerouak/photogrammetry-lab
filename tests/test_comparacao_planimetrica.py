"""Verify 12A comparisons using deterministic observations and temporary artifacts."""

import json
from math import sqrt
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely import Polygon

from photogrammetry_lab.armazenamento import json_text
from photogrammetry_lab.build_variables_tex import macro_names
from photogrammetry_lab.catalogo_produtos import SCHEMA, ProductCatalog
from photogrammetry_lab.comparacao_planimetrica import (
    GPKG, PRODUCT_FILES, RUN_STAGE, STAGE, _export_vectors, load_current_comparison, planimetric_catalog_entry,
)
from photogrammetry_lab.diagnosticos_comparacao import FIGURES, MACROS, REPORT_STAGE, publish_comparison, write_macros
from photogrammetry_lab.filtragem_nuvens import _publish_artifact
from photogrammetry_lab.metricas_comparacao import (
    CASE_KEY, POINT_I, POINT_O, SAMPLES, STRATEGIES, VERTEX_KEY, compare_outline, comparison_inventory,
    discrepancy_statistics, edge_metrics, grouped_discrepancies, pair_definitions, paired_comparisons,
    polygon_overlap, sample_inventory, vertex_discrepancies,
)
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.revisao_classificacao import _reference
from photogrammetry_lab.vetores_digitalizacao import _read_geometry

A, B, C = STRATEGIES
AVAILABLE, COMMON, STRICT = SAMPLES
RING = [(0, 0), (2, 0), (2, 2), (0, 2)]


def association_inputs():
    vertices = pd.DataFrame([("E01", "V01", 1), ("E01", "V02", 2), ("E01", "V03", 3), ("E02", "V01", 1)],
                            columns=[*VERTEX_KEY, "vertex_order"])
    photos = [("I_01", "I_02"), ("I_02", "I_03"), ("I_01", "I_02", "I_03")]
    configs = pd.DataFrame([
        dict(experiment=f"C{i:02}", ortho_configuration_id=f"K{i}", n_photos=len(images),
             orthophoto_id=f"ortho{i}", mdt_id=f"mdt{i}", official_images=json.dumps(images), resolution_m=.25)
        for i, images in enumerate(photos, 1)
    ])
    plan = configs.merge(vertices, how="cross")
    measured = plan[[*CASE_KEY, "vertex_order", "ortho_configuration_id", "orthophoto_id", "mdt_id"]].assign(
        x_o_m=5.0, y_o_m=10.0, digitized=True, digitization_status="confirmed_proposal",
    )
    measured = measured.loc[~(measured.experiment.eq("C03") & measured.building_id.eq("E02"))]
    fixed = vertices.assign(x_i_m=8.0, y_i_m=6.0, z_i_m=33.0, reference_valid=True, reference_execution_status="converged",
                            reference_configuration_id="K08", reference_type="eight_rays")
    is_complement = fixed.vertex_id.eq("V03")
    fixed.loc[is_complement, "reference_type"] = "all_available_rays"
    fixed.loc[is_complement, "reference_configuration_id"] = "K06"
    same = plan[[*CASE_KEY, "vertex_order"]].assign(
        reference_configuration_id=plan.ortho_configuration_id, reference_images=plan.official_images.map(
            lambda value: " ".join(reversed(json.loads(value)))),
        x_i_m=9.0, y_i_m=12.0, z_i_m=33.0, reference_valid=True, reference_execution_status="converged",
        reference_type="same_image_configuration",
    )
    same = same.loc[~(same.experiment.eq("C02") & same.building_id.eq("E01") & same.vertex_id.eq("V01"))]
    return vertices, configs, measured, fixed, same


def outline(reference=RING, ortho=RING):
    rows = []
    for idx, (r, o) in enumerate(zip(reference, ortho, strict=True), 1):
        rows.append(dict(building_id="E01", vertex_id=f"V{idx:02}", vertex_order=idx, experiment="C01",
                         radiometric_image="I_01", reference_valid=r is not None, digitization_available=o is not None,
                         eligible=r is not None and o is not None, resolution_m=.25,
                         **dict(zip(POINT_I[:2], r if r is not None else (np.nan, np.nan), strict=True)),
                         **dict(zip(POINT_O, o if o is not None else (np.nan, np.nan), strict=True))))
    return pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)


class AssociationTests(unittest.TestCase):
    def test_inventory_samples_many_to_one_and_signs(self):
        inventory = comparison_inventory(*association_inputs())
        self.assertEqual(len(inventory), 36)
        sizes = sample_inventory(inventory).set_index(["strategy", "sample"]).n_pairs.to_dict()
        self.assertEqual(sizes, {(A, AVAILABLE): 8, (A, COMMON): 6, (A, STRICT): 3, (B, AVAILABLE): 11,
                                 (B, COMMON): 9, (B, STRICT): 3, (C, AVAILABLE): 10, (C, COMMON): 6, (C, STRICT): 3})
        expected = inventory.loc[inventory[STRICT], VERTEX_KEY].drop_duplicates().iloc[0]
        self.assertEqual(tuple(expected), ("E01", "V02"))
        absent = inventory.loc[inventory.experiment.eq("C03") & inventory.building_id.eq("E02")]
        self.assertTrue(absent.digitization_reason.eq("digitization_record_unavailable").all())
        self.assertTrue(absent.orthophoto_id.eq("ortho3").all())
        pairs = vertex_discrepancies(inventory)
        fixed = pairs.loc[pairs.strategy.eq(B) & pairs.building_id.eq("E01") & pairs.vertex_id.eq("V01")]
        self.assertEqual(len(fixed), 3)
        self.assertTrue(fixed.reference_configuration_id.eq("K08").all())
        self.assertTrue(fixed[["delta_x_m", "delta_y_m", "distance_m", "distance_px"]].eq([3, -4, 5, 20]).all().all())
        same = pairs.loc[pairs.strategy.eq(C)]
        self.assertTrue(same.reference_configuration_id.eq(same.ortho_configuration_id).all())
        self.assertTrue(same[["delta_x_m", "delta_y_m"]].eq([4, 2]).all().all())
        empty = grouped_discrepancies(inventory, pairs)["metricas_edificacoes"].set_index(["strategy", "building_id", "sample"])
        self.assertEqual(empty.loc[(A, "E02", STRICT), "n_pairs"], 0)

    def test_duplicate_keys_mismatched_photos_and_configuration_are_rejected(self):
        for index in range(5):
            inputs = list(association_inputs())
            inputs[index] = pd.concat([inputs[index], inputs[index].iloc[:1]], ignore_index=True)
            with self.subTest(input_index=index), self.assertRaisesRegex(ValueError, "duplicad"):
                comparison_inventory(*inputs)
        for index, field, value in ((2, "ortho_configuration_id", "K99"), (2, "orthophoto_id", "other_ortho"),
                                    (4, "reference_configuration_id", "K99"), (4, "reference_images", "I_01 I_99")):
            inputs = list(association_inputs())
            inputs[index].loc[inputs[index].index[0], field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                comparison_inventory(*inputs)

    def test_unavailable_solutions_preserve_cases_but_not_their_coordinates(self):
        vertices, configs, measured, fixed, same = association_inputs()
        first = same.index[0]
        same.loc[first, POINT_I] = np.nan
        same.loc[first, ["reference_valid", "reference_execution_status"]] = (False, "missing_observations")
        inventory = comparison_inventory(vertices, configs, measured, fixed, same)
        row = inventory.loc[inventory.strategy.eq(C) & inventory.experiment.eq("C01") & inventory.vertex_id.eq("V01")].iloc[0]
        self.assertTrue(row.reference_solution_recorded)
        self.assertFalse(row.eligible)
        self.assertEqual(row.reference_reason, "missing_observations")
        same.loc[first, "reference_valid"] = True
        with self.assertRaisesRegex(ValueError, "XYZ"):
            comparison_inventory(vertices, configs, measured, fixed, same)


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([("C01", "E01", "V01", 3, 4), ("C01", "E01", "V02", 0, 0), ("C02", "E02", "V01", 0, -12)],
                                  columns=[*CASE_KEY, "delta_x_m", "delta_y_m"])

    def test_descriptive_statistics_weights_and_identities(self):
        s = discrepancy_statistics(self.frame)
        self.assertAlmostEqual(s["rmse_x_m"], sqrt(3))
        self.assertAlmostEqual(s["rmse_y_m"], sqrt(160/3))
        self.assertAlmostEqual(s["rmse_xy_m"], sqrt(169/3))
        self.assertAlmostEqual(s["equal_building_rmse_xy_m"], sqrt((12.5 + 144)/2))
        self.assertAlmostEqual(s["mean_distance_m"], 17/3)
        self.assertEqual(s["median_distance_m"], 5)
        self.assertEqual(s["mad_distance_m"], 5)
        self.assertAlmostEqual(s["q95_distance_m"], 11.3)
        self.assertEqual(s["iqr_distance_m"], 6)
        self.assertAlmostEqual(s["rmse_xy_m"]**2, s["rmse_x_m"]**2 + s["rmse_y_m"]**2)
        self.assertAlmostEqual(s["rmse_xy_m"]**2, s["mean_shift_m"]**2 + s["dispersion_m"]**2)
        self.assertAlmostEqual(s["mse_shift_fraction"] + s["mse_dispersion_fraction"], 1)

    def test_empty_singleton_and_zero_denominators(self):
        empty = discrepancy_statistics(self.frame.iloc[:0])
        self.assertEqual(empty["n_pairs"], 0)
        self.assertTrue(np.isnan(empty["rmse_xy_m"]))
        singleton = discrepancy_statistics(self.frame.iloc[:1])
        self.assertTrue(np.isnan(singleton["sd_distance_m"]))
        self.assertEqual(singleton["mean_shift_m"], 5)
        self.assertEqual(singleton["dispersion_m"], 0)
        self.assertEqual(singleton["mse_shift_fraction"], 1)
        zero = discrepancy_statistics(self.frame.iloc[1:2])
        self.assertEqual(zero["rmse_xy_m"], 0)
        self.assertTrue(np.isnan(zero["mse_shift_fraction"]))


class ContourTests(unittest.TestCase):
    def test_identical_and_two_translated_squares(self):
        for shift, expected_iou in [(0, 1), (1, 1/3), (3, 0)]:
            with self.subTest(shift=shift):
                group = outline(ortho=[(x + shift, y) for x, y in RING])
                original = group.copy(deep=True)
                data, i, o, shapes = compare_outline(group)
                pd.testing.assert_frame_equal(group, original)
                self.assertTrue(data["polygon_comparable"])
                self.assertAlmostEqual(data["rmse_xy_m"], shift)
                self.assertAlmostEqual(data["mean_delta_x_m"], -shift)
                self.assertAlmostEqual(data["shape_rmse_m"], 0)
                self.assertEqual((data["delta_area_m2"], data["delta_perimeter_m"]), (0, 0))
                self.assertAlmostEqual(data["iou"], expected_iou)
                self.assertAlmostEqual(data["iou_translated"], 1)
                self.assertAlmostEqual(data["union_area_m2"], 8 - data["intersection_area_m2"])
                self.assertAlmostEqual(data["symmetric_difference_area_m2"], 8 - 2 * data["intersection_area_m2"])
                self.assertAlmostEqual(shapes[1].bounds[0], shift)
                for a, b in zip(i, o, strict=True):
                    self.assertAlmostEqual(edge_metrics(a, b)["delta_length_m"], 0)

    def test_rotation_scale_and_nonrigid_deformation(self):
        deform = [(0, 0), (3, 0), (2, 2), (0, 2)]
        scaled = [(x*2, y*2) for x, y in RING]
        rotated = [(-y, x) for x, y in RING]
        scale, *_ = compare_outline(outline(ortho=scaled))
        self.assertAlmostEqual(scale["delta_area_pct"], 300)
        self.assertAlmostEqual(scale["delta_perimeter_pct"], 100)
        self.assertAlmostEqual(scale["iou_translated"], .25)
        self.assertGreater(scale["shape_rmse_m"], 0)
        rotation, i, o, _ = compare_outline(outline(ortho=rotated))
        self.assertGreater(rotation["shape_rmse_m"], 0)
        self.assertAlmostEqual(rotation["iou_translated"], 1)
        self.assertAlmostEqual(edge_metrics(i[0], o[0])["delta_azimuth_deg"], -90)
        bends, *_ = compare_outline(outline(ortho=deform))
        self.assertAlmostEqual(bends["delta_area_m2"], 1)
        self.assertGreater(bends["shape_rmse_m"], 0)
        self.assertLess(bends["iou_translated"], 1)

    def test_incomplete_self_intersecting_duplicate_and_zero_length(self):
        cases = [([(0, 0), None, (2, 2), (0, 2)], "incomplete"),
                 ([(0, 0), (2, 2), (0, 2), (2, 0)], "invalid"),
                 ([(0, 0), (0, 0), (2, 2), (0, 2)], "invalid")]
        for ring, status in cases:
            with self.subTest(ring=ring):
                data, i, o, shapes = compare_outline(outline(ortho=ring))
                self.assertEqual(data["geometry_status_o"], status)
                self.assertFalse(data["polygon_comparable"])
                self.assertTrue(np.isnan(data["iou_translated"]))
                self.assertIsNone(shapes[1])
                self.assertIsNotNone(shapes[3])
                self.assertGreater(data["n_vertices_compared"], 0)
                if status == "incomplete":
                    self.assertFalse(o[-1]["available"])
                    self.assertEqual(len(shapes[3].geoms), 1)
                    self.assertEqual(list(shapes[3].geoms[0].coords), [(2, 2), (0, 2)])
                if ring[0] == ring[1]:
                    self.assertEqual(data["duplicate_vertices_o"], 1)
                    self.assertTrue(edge_metrics(i[0], o[0])["zero_length_o"])
                    self.assertTrue(np.isnan(edge_metrics(i[0], o[0])["delta_length_pct"]))
        with self.assertRaises(ValueError):
            polygon_overlap(Polygon(RING), Polygon([(0, 0), (2, 2), (0, 2), (2, 0)]))

    def test_azimuth_difference_wraps_at_the_north_boundary(self):
        _, i, o, _ = compare_outline(outline())
        self.assertEqual(edge_metrics(i[0] | {"azimuth_deg": 359}, o[0] | {"azimuth_deg": 1})["delta_azimuth_deg"], 2)
        self.assertEqual(edge_metrics(i[0] | {"azimuth_deg": 1}, o[0] | {"azimuth_deg": 359})["delta_azimuth_deg"], -2)


class PairedTests(unittest.TestCase):
    def test_matched_keys_nested_transitions_and_zero_initial_rmse(self):
        _, configs, *_ = association_inputs()
        official = pd.DataFrame([dict(before="K1", after="K3", pair_type="nested", pair_id="next",
                                      added_image="I_03", sequence="chain")])
        definitions = pair_definitions(configs, official)
        by_pair = {(r["before"], r["after"]): r for r in definitions}
        self.assertTrue(by_pair[("C01", "C02")]["same_photo_count"])
        self.assertFalse(by_pair[("C01", "C02")]["nested"])
        self.assertTrue(by_pair[("C01", "C03")]["official_transition"])
        self.assertTrue(by_pair[("C02", "C03")]["nested"])
        self.assertFalse(by_pair[("C02", "C03")]["official_transition"])
        with self.assertRaisesRegex(ValueError, "Transição oficial"):
            pair_definitions(configs, official.assign(added_image="I_99"))
        measurements = pd.DataFrame([
            ("C01", "E01", "V01", 6), ("C01", "E01", "V02", 100), ("C01", "E01", "V03", 0),
            ("C02", "E01", "V01", 3), ("C02", "E02", "V01", 300), ("C03", "E01", "V03", 4),
        ], columns=[*CASE_KEY, "distance_m"]).assign(strategy=A, available=True, common_configurations=False,
                                                     strict_common_strategies=False)
        result = paired_comparisons(measurements, definitions).set_index(["strategy", "sample", "before", "after"])
        decreased = result.loc[(A, AVAILABLE, "C01", "C02")]
        self.assertEqual(json.loads(decreased.vertex_keys), [["E01", "V01"]])
        self.assertEqual(decreased.rmse_reduction_pct, 50)
        self.assertEqual(decreased.n_reduced, 1)
        self.assertEqual(decreased.rmse_abs_change_m, 3)
        increased = result.loc[(A, AVAILABLE, "C01", "C03")]
        self.assertEqual(increased.rmse_change_m, 4)
        self.assertEqual(increased.n_increased, 1)
        self.assertTrue(np.isnan(increased.rmse_reduction_pct))
        self.assertEqual(result.loc[(A, COMMON, "C01", "C02"), "n_vertices"], 0)


def snapshot(paths):
    for directory in (paths.results, paths.processed, paths.paper, paths.root / "code"):
        directory.mkdir(parents=True, exist_ok=True)
    paths.catalog.write_text(json_text(dict(schema=SCHEMA, diagnostics={}, experiments={})))
    prior = paths.processed / "07E.json"
    digitized = paths.processed / "11C.json"
    prior.write_text("official intersections\n")
    digitized.write_text("consolidated observations\n")
    sources = dict(files={paths.relative(prior): _reference(paths, prior)}, digitization=_reference(paths, digitized))
    request = dict(stage=RUN_STAGE, versions={"version": "synthetic"}, sources=sources)

    def build(work, _):
        for name in set(PRODUCT_FILES.values()) - {"manifest.json"}:
            (work / name).write_text("synthetic\n")
        return dict(readiness={"inputs_ready_for_12b": True, "expected_buildings": 1})

    run = _publish_artifact(paths.processed / STAGE, request, build)
    (run.directory.parent / "current.json").write_text(json_text(_reference(paths, run.path)))
    return run, prior, digitized


class ProvenanceAndExportTests(unittest.TestCase):
    def test_scoped_catalog_rejects_changed_intersections_and_digitizations(self):
        with TemporaryDirectory() as directory:
            paths = ProjectPaths(directory)
            run, prior, digitized = snapshot(paths)
            current_digitization = {"manifest": _reference(paths, digitized)}
            with patch("photogrammetry_lab.comparacao_planimetrica.digitization_catalog_entry", return_value=current_digitization):
                catalog = ProductCatalog(paths.root)
                catalog.refresh(planimetric_only=True)
                self.assertEqual(catalog.resolve_planimetric("manifest", physical=True), run.path)
                self.assertEqual(load_current_comparison(paths.root).id, run.id)
                current_digitization["manifest"] = {"path": "superseded.json"}
                with self.assertRaisesRegex(ValueError, "outra consolidação"):
                    catalog.resolve_planimetric("discrepancias_vertices")
                current_digitization["manifest"] = _reference(paths, digitized)
                prior.write_text("updated inputs\n")
                with self.assertRaisesRegex(ValueError, "alterado"):
                    catalog.resolve_planimetric("discrepancias_vertices")
                self.assertIsNone(planimetric_catalog_entry(paths))
                catalog.refresh(planimetric_only=True)
                self.assertFalse((paths.results / "12_comparacao" / "manifest.json").is_symlink())
                self.assertTrue(run.path.is_file())

    def test_vector_readback_crs_attributes_and_direction(self):
        group = outline(ortho=[(x + 1, y + .25) for x, y in RING]).assign(
            strategy=B, z_i_m=32.0, mdt_z_aux_m=5.0, n_reference_rays=8.0, reference_configuration_id="K8",
            reference_type="eight_rays", orthophoto_id="o1", **{sample: True for sample in SAMPLES},
        )
        data, i, o, features = compare_outline(group)
        contours = pd.DataFrame([data | dict(strategy=B, experiment="C01", building_id="E01")])
        edges = pd.DataFrame([edge_metrics(a, b) | dict(strategy=B, experiment="C01", building_id="E01")
                              for a, b in zip(i, o, strict=True)])
        with TemporaryDirectory() as directory:
            path = Path(directory) / GPKG
            result = _export_vectors(path, group, vertex_discrepancies(group), contours, edges, {(B, "C01", "E01"): features})
            self.assertEqual(len(result["layers"]), 7)
            self.assertEqual(result["layers"]["vetores_discrepancias"]["features"], 4)
            self.assertEqual(result["layers"]["contornos_invalidos"]["features"], 0)
            with sqlite3.connect(path) as db:
                srs, = db.execute("SELECT srs_id FROM gpkg_geometry_columns LIMIT 1").fetchone()
                authority, = db.execute("SELECT organization FROM gpkg_spatial_ref_sys WHERE srs_id=?", (srs,)).fetchone()
                self.assertEqual(authority, "NONE")
                blob, dx, dy, distance = db.execute(
                    "SELECT geom, delta_x_m, delta_y_m, distance_m FROM vetores_discrepancias WHERE vertex_id='V01'"
                ).fetchone()
                self.assertEqual(list(_read_geometry(blob, srs).coords), [(1, .25), (0, 0)])
                self.assertEqual((dx, dy), (-1, -.25))
                self.assertAlmostEqual(distance, np.hypot(dx, dy))

    def test_deterministic_macros_and_transactional_publication(self):
        with TemporaryDirectory() as directory:
            paths = ProjectPaths(directory)
            run, _, digitized = snapshot(paths)
            inventory = comparison_inventory(*association_inputs())
            tables = grouped_discrepancies(inventory, vertex_discrepancies(inventory))
            valid, *_ = compare_outline(outline())
            tables["metricas_contornos"] = pd.DataFrame([valid | {"strategy": strategy} for strategy in STRATEGIES])
            readiness = dict(eight_ray_reference_vertices=3, complementary_reference_vertices=1)
            numbers = SimpleNamespace(manifest={"result": {"readiness": readiness}})

            def build(work, _):
                first, second = work / "variables" / MACROS, work / "second.tex"
                write_macros(numbers, tables, first)
                write_macros(numbers, tables, second)
                self.assertEqual(first.read_bytes(), second.read_bytes())
                names = macro_names(first.read_text())
                self.assertEqual(len(names), len(set(names)))
                self.assertIn("planimetricEightRaysCommonConfigurationsConfigurationOnePerPairRmseXyMetres", names)
                second.unlink()
                for stem in [*FIGURES, "12a-e01-contornos"]:
                    for ext in ("pdf", "png"):
                        path = work / "figures" / f"{stem}.{ext}"
                        path.parent.mkdir(exist_ok=True)
                        path.write_bytes(b"synthetic figure")
                return {}

            report = _publish_artifact(paths.diagnostics / STAGE / "reports",
                                       dict(stage=REPORT_STAGE, comparison=_reference(paths, run.path)), build)
            paths.paper_variables.mkdir()
            (paths.paper_variables / "other.tex").write_text(r"\newcommand{\unrelatedMacro}{0}")
            with patch("photogrammetry_lab.comparacao_planimetrica.digitization_catalog_entry",
                       return_value={"manifest": _reference(paths, digitized)}):
                for _ in range(2):
                    self.assertTrue(publish_comparison(paths.root, run, report)["article_products_published"])
                incompatible = _publish_artifact(report.directory.parent,
                                                 dict(stage=REPORT_STAGE, comparison={"path": "other"}), build)
                with self.assertRaisesRegex(ValueError, "corresponder"):
                    publish_comparison(paths.root, run, incompatible)
            names = macro_names(paths.paper_variables_all.read_text())
            self.assertEqual(len(names), len(set(names)))
            self.assertIn("unrelatedMacro", names)
            self.assertEqual(sorted(set(names) - {"unrelatedMacro"}),
                             sorted(macro_names((paths.paper_variables / MACROS).read_text())))


if __name__ == "__main__":
    unittest.main()
