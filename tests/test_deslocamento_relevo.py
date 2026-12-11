"""Exercise the relief model with synthetic geometry, provenance and product snapshots."""

from contextlib import ExitStack, closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
from shapely import Polygon

from photogrammetry_lab.armazenamento import json_text
from photogrammetry_lab.catalogo_produtos import SCHEMA, ProductCatalog
from photogrammetry_lab.deslocamento_relevo import (
    GPKG, PRODUCTS_12B, RUN_STAGE, STAGE, export_relief_vectors, horizontal_prediction, load_current_relief,
    model_reference, relief_catalog_entry, select_prediction, trace_ray, validate_configuration,
)
from photogrammetry_lab.filtragem_nuvens import _publish_artifact
from photogrammetry_lab.fotogrametria import CAM
from photogrammetry_lab.intersecao_raio_mdt import BilinearTerrain
from photogrammetry_lab.metricas_comparacao import CASE_KEY, POINT_I, POINT_O, SAMPLES, STRATEGIES
from photogrammetry_lab.metricas_relevo import (
    KEY, MODEL_SAMPLES, POINT_T, VECTORS, add_vector_diagnostics, attach_model_samples, contour_displacement,
    directional_metrics, edge_displacement, magnitude_metrics, vector_components,
)
from photogrammetry_lab.mosaicos import LocalGrid
from photogrammetry_lab.ortorretificacao import PRODUCTS
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.propostas_digitalizacao import MosaicAudit, ProposalSettings
from photogrammetry_lab.revisao_classificacao import _reference
from photogrammetry_lab.vetores_digitalizacao import _read_geometry

GRID = LocalGrid((0., 0., 4., 4.), 1.)
RING = np.array([(0., 0.), (2., 0.), (2., 2.), (0., 2.)])
A, B, C = STRATEGIES


def unit(values):
    return np.asarray(values, dtype=float) / np.linalg.norm(values)


def eop():
    return pd.DataFrame([(1.5, 2.5, 10., 0., 0., 0.)], index=["I_264"], columns=["X0", "Y0", "Z0", "omega", "phi", "kappa"])


class GeometryTests(unittest.TestCase):
    def test_horizontal_plane_at_above_below_and_vertical(self):
        center = np.array([1., 2., 12.])
        terrain = BilinearTerrain(GRID, np.full(GRID.shape, 2.))
        for direction in (unit((.1, .02, -1)), np.array([0., 0., -1.])):
            for h in (-1, 0, 3):
                with self.subTest(direction=direction, h=h):
                    reference = center + (2 + h - center[2])/direction[2] * direction
                    forward, backward = trace_ray(terrain, center, direction)
                    self.assertIsNone(backward)
                    self.assertEqual(forward.state, "unique")
                    hit, = forward.hits
                    predicted = horizontal_prediction(reference, direction, 2.)
                    np.testing.assert_allclose(predicted, hit.xyz[:2], atol=1e-12)
                    self.assertAlmostEqual(np.linalg.norm(predicted-reference[:2]), abs(h)*np.linalg.norm(direction[:2])/-direction[2])
                    if h and direction[0]:
                        self.assertEqual(np.sign(predicted[0]-reference[0]), np.sign(h))
        self.assertIsNone(horizontal_prediction(center, [1., 0., 0.], 2.))
        self.assertIsNone(horizontal_prediction(center, [0., 0., -1.], np.nan))

    def test_inclined_and_bilinear_exact_height(self):
        xy = GRID.centers(next(GRID.windows(16)))
        c = np.array([.8, 2.4, 8.])
        v = unit((.18, -.03, -1))
        terrain = BilinearTerrain(GRID, (.4*xy[:,0]-.2*xy[:,1]+2.1).reshape(GRID.shape))
        exact = (2.1 + .4*c[0] - .2*c[1] - c[2]) / (v[2]-.4*v[0]+.2*v[1])
        self.assertAlmostEqual(trace_ray(terrain, c, v)[0].hits[0].distance_m, exact)
        small = LocalGrid((0., 0., 2., 2.), 1.)
        bilinear = BilinearTerrain(small, [[0., 1.], [0., 0.]])
        found = trace_ray(bilinear, [.5, 1.5, .16], unit([1., -1., 0.]))[0]
        self.assertEqual(found.state, "multiple")
        np.testing.assert_allclose([hit.distance_m for hit in found.hits], np.sqrt(2.)*np.array([.2, .8]))

    def test_coincident_nodata_outside_and_behind_are_distinct(self):
        terrain = BilinearTerrain(GRID, np.ones(GRID.shape))
        cases = [([.5, 2., 1.], [1., 0., 0.], "coincident"),
                 ([.5, 2., 3.], [1., 0., 0.], "no_intersection"),
                 ([4., 2., 3.], [0., 0., -1.], "outside_domain")]
        for center, direction, state in cases:
            result, _ = trace_ray(terrain, np.asarray(center), np.asarray(direction))
            self.assertEqual(result.state, state)
            self.assertFalse(result.hits)
            if state == "coincident":
                self.assertEqual(len(result.coincident_intervals), 3)
        nodata = BilinearTerrain(GRID, np.tile([0., np.nan, 2., 3.], (4, 1)))
        self.assertEqual(trace_ray(nodata, [1.5, 2., 8.], [0., 0., -1.])[0].state, "nodata")
        forward, backward = trace_ray(terrain, np.array([2., 2., 0.]), np.array([0., 0., -1.]))
        self.assertFalse(forward.hits)
        self.assertEqual(backward.hits[0].distance_m, 1.)


def raster_fixture(directory):
    settings = ProposalSettings(source_neighborhood_pixels=1)
    source = np.tile([1, 1, 2, 0], (4, 1)).astype("uint8")
    coverage = (source > 0).astype("uint8")
    angle = np.where(coverage, 12., -9999.).astype("float32")
    for key, values in (("orthophoto", np.repeat(coverage[None], 3, axis=0)), ("orthophoto_source", source[None]),
                        ("orthophoto_validity", coverage[None]), ("orthophoto_angle", angle[None]),
                        ("orthophoto_view_count", coverage[None]), ("I_264/ortoimagem.tif", np.ones((3, 4, 4), "uint8")),
                        ("I_265/ortoimagem.tif", np.ones((3, 4, 4), "uint8")), ("support.tif", np.ones((3, 4, 4), "float32"))):
        file = directory / PRODUCTS.get(key, key)
        file.parent.mkdir(exist_ok=True)
        with rasterio.open(file, "w", driver="GTiff", height=4, width=4, count=len(values), dtype=values.dtype,
                           transform=GRID.transform) as raster:
            raster.write(values)
            if key == "orthophoto":
                raster.write_mask(coverage*255)
            if key == "orthophoto_validity":
                raster.set_band_description(1, "valid")
    return SimpleNamespace(directory=directory, manifest={"request": {"photographs": {"I_264": {"code": 1}, "I_265": {"code": 2}}}}), settings


class RadiometryTests(unittest.TestCase):
    def test_pixel_source_seam_invalid_and_exact_reference_ray(self):
        with TemporaryDirectory() as folder, ExitStack() as stack:
            run, settings = raster_fixture(Path(folder))
            audit = MosaicAudit(stack, run, GRID, settings)
            compatible = audit.sample("I_264", 1.85, 2.5)
            mismatch = audit.sample("I_264", 2.15, 2.5)
            invalid = audit.sample("I_264", 3.10, 2.5)
            self.assertTrue(compatible["compatible"])
            self.assertTrue(compatible["near_seamline"])
            self.assertAlmostEqual(compatible["seam_distance_m"], .15)
            self.assertEqual(mismatch["coverage_state"], "source_mismatch")
            self.assertEqual(mismatch["mosaic_image"], "I_265")
            self.assertTrue(mismatch["individual_valid"])
            self.assertEqual(invalid["coverage_state"], "invalid_coverage")
            self.assertTrue(invalid["near_invalid_coverage"])
            h = BilinearTerrain(GRID, np.zeros(GRID.shape))
            flags = {k: np.ones(GRID.shape, dtype=bool) for k in ("valid", "direct", "hull", "main", "context")}
            support = stack.enter_context(rasterio.open(Path(folder)/"support.tif"))
            data, roots = model_reference(np.array([1.6, 2.5, 4.]), "I_264", (h, flags, support, audit), eop())
            self.assertEqual(data["model_state"], "selected")
            self.assertEqual(data["relative_to_reference"], "after_reference")
            self.assertEqual(len(roots), 1)
            self.assertTrue(roots[0]["is_selected"])
            self.assertAlmostEqual(data["x_t_m"], 1.5+.1*10/6, places=10)
            self.assertAlmostEqual(data["h_t_m"], 4.)
            self.assertLess(roots[0]["reprojection_consistency_px"], 1e-8)
            data, roots = model_reference(np.array([2.1, 2.5, 3.]), "I_264", (h, flags, support, audit), eop())
            self.assertEqual(data["model_state"], "radiometric_mismatch")
            self.assertEqual(data["incompatible_root_count"], 1)
            self.assertFalse(roots[0]["is_selected"])
            self.assertTrue(data["plane_available"])

    def test_selection_uses_compatible_root_and_preserves_ambiguity(self):
        def root(identifier, compatible=True, forward=True):
            return dict(root_id=identifier, forward=forward, compatible=compatible, individual_valid=True, mosaic_valid=True)

        near = root("first", False)
        far = root("second")
        for order in ([near, far], [far, near]):
            self.assertEqual(select_prediction(order, "multiple"), ("second", "selected"))
        self.assertEqual(select_prediction([root("first"), far], "multiple"), (None, "ambiguous"))
        self.assertEqual(select_prediction([far], "coincident"), (None, "ambiguous"))
        self.assertEqual(select_prediction([root("other", forward=False)], "no_intersection"), (None, "behind_camera_only"))


def displacement(reference=RING, ortho=RING, predicted=RING):
    cases = []
    for idx, (i, o, t) in enumerate(zip(reference, ortho, predicted, strict=True), 1):
        t = [np.nan, np.nan] if t is None else t
        cases.append(dict(strategy=A, experiment="C01", building_id="E01", vertex_id=f"V{idx}", vertex_order=idx,
                          radiometric_image="I_264", z_i_m=12., z_t_m=2., model_state="selected",
                          model_eligible=np.isfinite(t).all(), plane_available=False, x_plane_m=np.nan, y_plane_m=np.nan,
                          x_i_m=i[0], y_i_m=i[1], x_o_m=o[0], y_o_m=o[1], x_t_m=t[0], y_t_m=t[1],
                          delta_x_m=i[0]-o[0], delta_y_m=i[1]-o[1]))
    return add_vector_diagnostics(pd.DataFrame(cases))


class VectorAndOutlineTests(unittest.TestCase):
    def test_signed_chain_and_nonzero_cross_term(self):
        o, t, i = [[0., 0.]], [[1., 3.]], [[3., 4.]]
        obs, pred, res = vector_components(i, o, t)
        np.testing.assert_array_equal(obs, [[3, 4]])
        np.testing.assert_array_equal(pred, [[2, 1]])
        np.testing.assert_array_equal(res, [[1, 3]])
        row = pd.DataFrame([dict(experiment="C01", building_id="E01", vertex_id="V01")] )
        for key, vector in zip(VECTORS, (obs, pred, res), strict=True):
            row[VECTORS[key]] = vector
        s = magnitude_metrics(row)
        self.assertEqual(s["obs_mse_xy_m2"], 25)
        self.assertAlmostEqual(s["cross_term_m2"], 10)
        self.assertAlmostEqual(s["pred_mse_xy_m2"]+s["res_mse_xy_m2"]+s["cross_term_m2"], 25)
        self.assertAlmostEqual(s["mse_gain_pct"], 60)

    def test_residual_zero_opposite_orthogonal_and_undefined_angles(self):
        obs = [[2., 0.], [-1., 0.], [0., 2.], [2., 0.], [0., 0.]]
        pred = [[2., 0.], [1., 0.], [1., 0.], [0., 0.], [1., 0.]]
        result = directional_metrics(obs, pred, np.asarray(obs)-pred)
        np.testing.assert_array_equal(result["direction_difference_deg"][:3], [0, 180, 90])
        np.testing.assert_array_equal(result["residual_parallel_m"][:3], [0, -2, -1])
        np.testing.assert_array_equal(result["residual_transverse_m"][:3], [0, 0, 2])
        self.assertTrue(np.isnan(result["direction_difference_deg"][3:]).all())
        self.assertTrue(np.isnan(result["residual_transverse_m"][3]))
        frame = displacement(ortho=RING+1., predicted=RING-3.)
        stats = magnitude_metrics(frame)
        self.assertLess(stats["mse_gain_pct"], 0)
        self.assertEqual(magnitude_metrics(displacement())["obs_rmse_xy_m"], 0)
        self.assertTrue(np.isnan(magnitude_metrics(displacement())["mse_gain_pct"]))

    def test_shapes_uniform_affine_incomplete_and_invalid(self):
        complete, polygons, _ = contour_displacement(displacement(ortho=RING+1., predicted=RING+1.))
        self.assertTrue(complete["all_polygons_valid"])
        self.assertAlmostEqual(complete["res_rmse_xy_m"], 0)
        self.assertAlmostEqual(complete["iou_t_o"], 1)
        self.assertAlmostEqual(complete["obs_dispersion_m"], 0)
        self.assertEqual(polygons["t"].bounds, (1, 1, 3, 3))
        irregular = np.array([(0., 0.), (3., 0.), (2., 2.), (0., 2.)])
        distorted, *_ = contour_displacement(displacement(predicted=irregular))
        self.assertGreater(distorted["pred_dispersion_m"], 0)
        self.assertAlmostEqual(distorted["delta_area_m2_t_minus_i"], 1)
        partial, shapes, tracks = contour_displacement(displacement(predicted=[RING[0], None, RING[2], RING[3]]))
        self.assertTrue(partial["partial_modeled_vertices"])
        self.assertIsNone(shapes["t"])
        self.assertEqual(len(tracks["t"].geoms), 1)
        invalid, shapes, _ = contour_displacement(displacement(predicted=RING[[0, 2, 1, 3]]))
        self.assertEqual(invalid["geometry_status_t"], "invalid")
        self.assertIsNone(shapes["t"])

    def test_differential_length_and_preservation_of_source_information(self):
        row = dict(edge_comparable=True, start_image="I_264", end_image="I_264", crossings=2)
        for method, endpoints in (("i", [(0, 0), (2, 0)]), ("o", [(1, 0), (2, 0)]), ("t", [(.75, 0), (2, 0)])):
            for side, pt in zip(("start", "end"), endpoints, strict=True):
                for coord, number in zip(("x", "y"), pt, strict=True):
                    row[f"{side}_{coord}_m_{method}"] = number
        data = edge_displacement(row)
        self.assertFalse(data["endpoints_different_images"])
        self.assertAlmostEqual(data["delta_delta_pred_m"], .75)
        self.assertAlmostEqual(data["delta_length_obs_m"], -1)
        self.assertAlmostEqual(data["delta_length_pred_m"], -.75)
        self.assertAlmostEqual(data["delta_length_res_m"], -.25)
        self.assertFalse(edge_displacement(row | {"end_x_m_t": np.nan})["prediction_endpoints_available"])


class ContractTests(unittest.TestCase):
    def test_existing_samples_and_common_model_keys_remain_separate(self):
        source = pd.DataFrame([
            dict(zip(KEY, (s, c, "E01", v), strict=True)) | dict(eligible=True, **{key: True for key in SAMPLES})
            for s in STRATEGIES for c in ("C01", "C02") for v in ("V01", "V02")
        ])
        result = source.assign(model_eligible=~(source.strategy.eq(C) & source.experiment.eq("C02") & source.vertex_id.eq("V01")))
        audited = attach_model_samples(source, result)
        pd.testing.assert_frame_equal(audited[list(SAMPLES)], source[list(SAMPLES)])
        self.assertEqual(int(audited[MODEL_SAMPLES[0]].sum()), 10)
        self.assertEqual(set(audited.loc[audited[MODEL_SAMPLES[1]], "vertex_id"]), {"V02"})
        with self.assertRaisesRegex(ValueError, "duplicad"):
            attach_model_samples(source, pd.concat([result, result.iloc[:1]]))
        with self.assertRaises(AssertionError):
            attach_model_samples(source, result.assign(strict_common_strategies=False))

    def test_configuration_rejects_same_counts_but_different_authorities(self):
        from dataclasses import asdict
        camera = eop()
        image = "I_264"
        composition = {"configuration_id": "K01", "images": [image]}
        mdt = {"mdt_manifest": {"path": "mdt/manifest.json"}}
        row = dict(experiment="C01", official_images=json.dumps([image]), n_photos=1, orthophoto_id="orto",
                   mdt_id="mdt", ortho_configuration_id="K01", resolution_m=1.)
        binding = dict(mdt=mdt, configuration=composition, photographs={image: {}})
        request = dict(experiment_id="C01", source=mdt, authority={}, fixed_eops=camera.to_dict("index"),
                       photographs={image: {}}, method={"camera": asdict(CAM), "grid": GRID.record()})
        manifest = SimpleNamespace(id="orto", manifest={"request": request})
        self.assertEqual(validate_configuration(row, binding, manifest, {}, camera), GRID)
        for changed in ({"mdt_id": "other"}, {"orthophoto_id": "other"}, {"ortho_configuration_id": "K02"}):
            with self.assertRaisesRegex(ValueError, "incompatível"):
                validate_configuration(row | changed, binding, manifest, {}, camera)
        with self.assertRaisesRegex(ValueError, "incompatível"):
            validate_configuration(row, binding | {"photographs": {"I_265": {}}}, manifest, {}, camera)

    def test_verified_catalog_rejects_modified_raster_and_12a(self):
        with TemporaryDirectory() as base:
            paths = ProjectPaths(base)
            for p in (paths.results, paths.processed, paths.paper, paths.root/"code"):
                p.mkdir(parents=True, exist_ok=True)
            paths.catalog.write_text(json_text(dict(schema=SCHEMA, diagnostics={}, experiments={})))
            sources = {}
            for name in ("comparison", "digitization", "rasters"):
                file = paths.processed / f"{name}.txt"
                file.write_text(name)
                sources[name] = _reference(paths, file)
            raster = paths.path(sources["rasters"]["path"])
            sources["rasters"] = {"mosaico": sources["rasters"]}
            sources.update(files={}, configurations={})

            def build(work, _):
                for name in set(PRODUCTS_12B.values())-{"manifest.json"}:
                    (work/name).write_text("synthetic\n")
                return dict(readiness={"inputs_ready_for_12c": True})

            run = _publish_artifact(paths.processed/STAGE, dict(stage=RUN_STAGE, sources=sources, versions={}), build)
            (run.directory.parent/"current.json").write_text(json_text(_reference(paths, run.path)))
            active = {"products": {"manifest": sources["comparison"]}}
            with patch("photogrammetry_lab.deslocamento_relevo.planimetric_catalog_entry", return_value=active):
                catalog = ProductCatalog(base)
                catalog.refresh(relief_only=True)
                self.assertEqual(load_current_relief(base).id, run.id)
                self.assertEqual(catalog.resolve_relief("manifest", physical=True), run.path)
                raster.write_text("modified")
                with self.assertRaisesRegex(ValueError, "alterado"):
                    catalog.resolve_relief("geopackage")
                raster.write_text("rasters")
                active["products"]["manifest"] = {"path": "later"}
                with self.assertRaisesRegex(ValueError, "outra execução"):
                    catalog.resolve_relief("geopackage")
                catalog.refresh(relief_only=True)
                self.assertIsNone(relief_catalog_entry(paths))
                self.assertTrue(run.path.is_file())

    def test_gpkg_preserves_coordinates_and_vector_directions(self):
        frame = displacement(ortho=RING+2, predicted=RING+1)
        content, polygons, lines = contour_displacement(frame)
        contours = pd.DataFrame([content | dict(strategy=A, experiment="C01", building_id="E01")])
        with TemporaryDirectory() as folder:
            p = Path(folder) / GPKG
            verification = export_relief_vectors(p, frame, contours, {(A, "C01", "E01"): (polygons, lines)})
            self.assertEqual(len(verification["layers"]), 7)
            self.assertEqual(verification["layers"]["contornos_previstos"]["features"], 1)
            with closing(sqlite3.connect(p)) as db:
                srs, = db.execute("SELECT srs_id FROM gpkg_geometry_columns LIMIT 1").fetchone()
                authority, = db.execute("SELECT organization FROM gpkg_spatial_ref_sys WHERE srs_id=?", (srs,)).fetchone()
                self.assertEqual(authority, "NONE")
                for name, coords in (("vetores_observados", [(2, 2), (0, 0)]), ("vetores_previstos", [(1, 1), (0, 0)]),
                                     ("vetores_residuais", [(2, 2), (1, 1)])):
                    blob, = db.execute(f"SELECT geom FROM {name} WHERE vertex_id='V1'").fetchone()
                    self.assertEqual(list(_read_geometry(blob, srs).coords), coords)
                blob, = db.execute("SELECT geom FROM contornos_previstos").fetchone()
                self.assertTrue(_read_geometry(blob, srs).equals_exact(Polygon(RING+1), 0))


if __name__ == "__main__":
    unittest.main()
