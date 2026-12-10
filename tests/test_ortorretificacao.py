"""Exercise differential rectification, exact masks and the orthophoto release workflow."""

from copy import deepcopy
from dataclasses import asdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.windows import Window
import shapely

from photogrammetry_lab import camera_colmap, catalogo_produtos, diagnosticos_ortofotos, mosaicos
from photogrammetry_lab import ortorretificacao as stage
from photogrammetry_lab import revisao_ortofotos as review
from photogrammetry_lab.armazenamento import file_record, json_text
from photogrammetry_lab.filtragem_nuvens import _publish_artifact
from photogrammetry_lab.fotogrametria import CAM, CHECK_POINTS, IMAGE_IDS, Camera, ground_to_pixels, load_eop, orientation, pixel_rays
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.preparacao_imagens import bilinear_samples, map_ideal_pixels
from photogrammetry_lab.reconstrucao_telhados import identity
from photogrammetry_lab.revisao_classificacao import _reference
from photogrammetry_lab.verificacao_ortofotos import (
    CheckPointSession, approved_check_point_runs, point_inventory, record_check_point,
)


SMALL_CAMERA = Camera(width=48, height=40, pixel_mm=0.25, f_mm=10, xp_mm=0.1, yp_mm=-0.07)
POSE_COLUMNS = ["X0", "Y0", "Z0", "omega", "phi", "kappa"]


def exterior(rows):
    return pd.DataFrame.from_dict(rows, orient="index", columns=POSE_COLUMNS)


def surface_intersection(eop, image, pixels, z, camera):
    center, _ = orientation(eop, image)
    ray = pixel_rays(eop, image, *pixels.T, camera=camera)
    return center + ((z - center[2]) / ray[:, 2])[:, None] * ray


class GeometryTests(TestCase):
    def test_north_up_centers_and_fine_grid_with_identical_extent(self):
        bounds = (1318.5, 852.5, 1477., 1067.5)
        coarse = mosaicos.LocalGrid(bounds, 0.5)
        fine = mosaicos.LocalGrid(bounds, 0.05)
        self.assertEqual(coarse.shape, (430, 317))
        self.assertEqual(fine.shape, (4300, 3170))
        self.assertEqual(tuple(fine.transform)[:6], (0.05, 0, 1318.5, 0, -0.05, 1067.5))
        for row, col, expected in ((0, 0, (1318.525, 1067.475)), (4299, 3169, (1476.975, 852.525))):
            center = fine.centers(Window(col, row, 1, 1))[0]
            np.testing.assert_allclose(center, expected, atol=1e-12)
            self.assertEqual(fine.pixel(*center), (row, col))
        with self.assertRaises(ValueError):
            fine.pixel(1477., 1000.)
        with self.assertRaises(ValueError):
            mosaicos.LocalGrid(bounds, 0.06)

    def test_plane_interpolation_and_no_data_weights(self):
        coarse = mosaicos.LocalGrid((0., 0., 4., 4.), 1.)
        fine = mosaicos.LocalGrid(coarse.bounds, 0.5)
        xy = coarse.centers(Window(0, 0, 4, 4))
        flat = np.full(coarse.shape, 5.)
        inclined = (5. + 2. * xy[:, 0] - 3. * xy[:, 1]).reshape(coarse.shape)
        all_context = np.full(fine.shape, True)
        positions = fine.centers(Window(0, 0, 8, 8)).reshape((*fine.shape, 2))
        for values, expected in ((flat, np.full(fine.shape, 5.)),
                                 (inclined, 5 + 2 * positions[..., 0] - 3 * positions[..., 1])):
            first = mosaicos.terrain_heights(values, coarse, fine, all_context, 3)
            second = mosaicos.terrain_heights(values, coarse, fine, all_context, 8)
            np.testing.assert_array_equal(first, second)
            np.testing.assert_allclose(first[1:-1, 1:-1], expected[1:-1, 1:-1], atol=1e-12)
            self.assertTrue(np.isnan(first[[0, -1]]).all())
        flat[0, 1] = np.nan
        aligned = mosaicos.terrain_heights(flat, coarse, coarse, np.ones(coarse.shape, bool), 2)
        self.assertEqual(aligned[0, 0], 5.0)
        self.assertTrue(np.isnan(aligned[0, 1]))
        fine_heights = mosaicos.terrain_heights(flat, coarse, fine, all_context, 3)
        self.assertTrue(np.isnan(fine_heights[1, 1]))
        self.assertEqual(fine_heights[2, 5], 5.0)

    def test_partial_footprint_has_exact_area(self):
        grid = mosaicos.LocalGrid((0., 0., 4., 4.), 0.5)
        triangle = shapely.Polygon([(0.3, 0.25), (3.6, 1.16), (2.7, 3.9)])
        region = mosaicos.region_pixels(grid, triangle)
        self.assertAlmostEqual(region.area(), triangle.area, places=12)
        self.assertAlmostEqual(region.area(region.mask), triangle.area, places=12)
        self.assertEqual(region.area(~region.mask), 0)
        self.assertTrue((region.fraction > 0).any())

    def test_collinearity_and_brown_inverse_for_two_eops(self):
        eop = exterior({"A": [5., 8., 600., 0.02, -0.05, 0.10],
                        "B": [-35., 45., 565., -0.03, 0.07, -0.13]})
        pixels = np.array([[1.1, 2.9], [CAM.width - 2.1, 44.7],
                           [251., CAM.height - 3.2], [CAM.width / 2, CAM.height / 2]])
        for image in eop.index:
            xyz = surface_intersection(eop, image, pixels, 2., CAM)
            xyz = np.vstack((xyz, orientation(eop, image)[0], [np.nan, 0., 0.]))
            mapped, valid, angles, diag = mosaicos.project_observed(eop, image, xyz)
            expected, _ = ground_to_pixels(eop, image, xyz[:4], mode="direct", lens=True)
            np.testing.assert_allclose(mapped.observed, pixels, atol=1e-7)
            np.testing.assert_allclose(mapped.observed, expected, atol=1e-7)
            np.testing.assert_array_equal(valid, [True, True, True, True, False, False])
            self.assertEqual(diag["behind_or_horizon"], 1)
            self.assertEqual(diag["nonfinite_xyz"], 1)
            self.assertLess(diag["brown_max_cycle_px"], 1e-8)
            self.assertTrue((angles >= 0).all())

    def test_relief_displacement_preserves_the_ray_intersection(self):
        eop = exterior({"A": [0., 0., 10., 0., 0., 0.]})
        elevated = np.array([[2., 1., 4.]])
        pixels, valid = ground_to_pixels(eop, "A", elevated, camera=SMALL_CAMERA)
        self.assertTrue(valid[0])
        apparent = surface_intersection(eop, "A", pixels, 0., SMALL_CAMERA)
        expected = elevated[:, :2] * 10 / 6
        np.testing.assert_allclose(apparent[:, :2], expected, atol=1e-10)
        mapped, valid, theta, _ = mosaicos.project_observed(eop, "A", apparent, SMALL_CAMERA)
        self.assertTrue(valid[0])
        np.testing.assert_allclose(mapped.observed, pixels, atol=1e-9)
        self.assertAlmostEqual(np.linalg.norm(apparent[:, :2] - elevated[:, :2]),
                               4 * np.tan(np.deg2rad(theta[0])))


class RadiometryTests(TestCase):
    def test_float64_bilinear_rgb_and_original_sensor_centers(self):
        camera = Camera(width=5, height=4, k1=0, k2=0, k3=0, p1=0, p2=0)
        row, col = np.indices((camera.height, camera.width))
        photo = np.stack((3 + 4 * col + 2 * row, 10 + 3 * row, 21 + 5 * col), axis=-1).astype(np.uint8)
        queries = np.array([[1.25, 1.4], [4., 3.], [-0.25, 1.], [4.1, 2.], [1.2, np.nan]])
        mapping = map_ideal_pixels(queries, camera)
        np.testing.assert_array_equal(mapping.valid, [True, True, False, False, False])
        col, row = queries[:2].T
        reference = np.rint(np.column_stack((3 + 4 * col + 2 * row, 10 + 3 * row, 21 + 5 * col)))
        sampled = bilinear_samples(photo, mapping)
        np.testing.assert_array_equal(sampled[:2], reference)
        np.testing.assert_array_equal(sampled[2:], np.zeros((3, 3), np.uint8))

    def test_rectification_is_equivalent_across_tiles(self):
        grid = mosaicos.LocalGrid((-2., -2., 2., 2.), 0.25)
        rows, cols = np.indices((SMALL_CAMERA.height, SMALL_CAMERA.width))
        color = np.stack((1 + 3 * cols, 2 + 4 * rows, 2 * cols + rows), axis=-1).astype(np.uint8)
        eop = exterior({"A": [0.25, 0.1, 10., 0.025, -0.033, 0.15]})
        heights = np.full(grid.shape, 2.0)
        heights[2:4, 4:8] = np.nan
        full, full_angles, _ = mosaicos.rectify_photo(color, eop, "A", heights, grid, 50, SMALL_CAMERA)
        tiled, angles, _ = mosaicos.rectify_photo(color, eop, "A", heights, grid, 5, SMALL_CAMERA)
        np.testing.assert_array_equal(full, tiled)
        np.testing.assert_allclose(full_angles, angles, atol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(np.isfinite(angles), np.isfinite(heights))

    def test_view_selection_order_ties_and_seams(self):
        grid = mosaicos.LocalGrid((0., 0., 2., 2.), 1.)
        photo_a = np.broadcast_to([9, 19, 29], (2, 2, 3)).astype(np.uint8)
        photo_b = np.broadcast_to([31, 1, 2], (2, 2, 3)).astype(np.uint8)
        inputs = [(photo_a, np.array([[5., 12.], [np.nan, np.nan]]), 3),
                  (photo_b, np.array([[5., 9.], [4., np.nan]]), 7)]
        for order in (inputs, reversed(inputs)):
            rgb, best = np.zeros((2, 2, 3), np.uint8), np.full((2, 2), np.inf)
            source, views = np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.uint8)
            for color, angles, code in order:
                mosaicos.merge_photo(rgb, best, source, views, color, angles, code)
            np.testing.assert_array_equal(source, [[3, 7], [7, 0]])
            np.testing.assert_array_equal(views, [[2, 2], [1, 0]])
            np.testing.assert_array_equal(rgb[0, 0], photo_a[0, 0])
            seams = mosaicos.seam_segments(grid, source)
            self.assertEqual(len(seams), 2)
            np.testing.assert_allclose(shapely.length(shapely.linestrings(seams)), [1, 1])

    def test_geotiff_internal_mask_preserves_valid_black(self):
        grid = mosaicos.LocalGrid((0., 0., 2., 2.), 1.)
        mask = np.array([[True, False], [False, True]])
        rgb = np.zeros((*grid.shape, 3), np.uint8)
        rgb[1, 1] = [33, 44, 55]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ortofoto.tif"
            mosaicos.write_verified_tiff(path, grid, stage._rgb_layers(rgb), mask=mask, rgb=True)
            with rasterio.open(path) as dataset:
                self.assertEqual(dataset.files, [str(path)])
                self.assertEqual(dataset.xy(0, 0), (0.5, 1.5))
                np.testing.assert_array_equal(dataset.read()[:, 0, 0], [0, 0, 0])
                np.testing.assert_array_equal(dataset.dataset_mask(), mask.astype(np.uint8) * 255)


def _json(paths, name, value):
    path = paths.path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text(value), encoding="utf-8")
    return _reference(paths, path)


def _camera_fixture(paths, configurations):
    paths.raw.mkdir()
    eop_path = paths.path(stage.EOP_PATH)
    header = "IMAGEM XO(METROS) YO(METROS) ZO(METROS) OMEGA(RADIANOS) PHI(RADIANOS) KAPPA(RADIANOS)\n"
    eop_path.write_text(header + "".join(
        f"{name} {1372.4 + idx / 5:.6f} 874 12 0 0 0\n" for idx, name in enumerate(IMAGE_IDS)
    ))
    digest = file_record(eop_path)["sha256"]
    originals = {stage.EOP_PATH: digest}
    poses = []
    eop = load_eop(paths.raw)
    for idx, name in enumerate(IMAGE_IDS, start=1):
        filename = f"{name.lower()}.jpg"
        with Image.new("RGB", (SMALL_CAMERA.width, SMALL_CAMERA.height), (35 + idx, 105, 208)) as image:
            exif = Image.Exif()
            exif[274] = 6
            image.save(paths.raw / filename, exif=exif, quality=100)
        originals[f"data/raw/{filename}"] = file_record(paths.raw / filename)["sha256"]
        center, matrix = orientation(eop, name)
        rotation = camera_colmap.pose_from_orientation(center, matrix).rotation
        poses.append(dict(image=name, source_filename=filename, image_id=idx,
                          **{f"{axis}0_m": value for axis, value in zip("XYZ", center, strict=True)},
                          **{f"{angle}_rad": float(eop.at[name, angle]) for angle in ("omega", "phi", "kappa")},
                          **{f"r{r + 1}{c + 1}": rotation[r, c] for r in range(3) for c in range(3)}))
    camera = _json(paths, "data/processed/08_sfm/camera/08b_camera_manifest.json", dict(
        run_id="known", original_calibration=asdict(SMALL_CAMERA), states={"numerical_validation": "passed"},
        projection_mode="direct", eop_fixed=True, iop_fixed=True, world_coordinates_unit="metre",
        rotation_order="R(kappa) @ R(phi) @ R(omega)", poses=poses, inputs={stage.EOP_PATH: digest},
    ))
    originals[camera["path"]] = camera["sha256"]
    selected = [dict(experiment_id=name, shared_with_sfm=True, **config) for name, config in configurations.items()]
    manifest = _json(paths, "data/processed/07c_experiment_config.json", dict(
        plan_version="plan", inputs={"eop": {"path": stage.EOP_PATH, "sha256": digest}},
        selected_configurations=selected,
    ))
    csv_path = paths.results / "07c_selected_configurations.csv"
    pd.DataFrame(row | dict(images=" ".join(row["images"]), n_images=len(row["images"])) for row in selected).to_csv(
        csv_path, index=False
    )
    prepared = _json(paths, "data/processed/08c_preparation_manifest.json", dict(
        input_sha256=originals, upstream={"geometry_08b": "known", "plan_07c": "plan"},
        calibration=asdict(SMALL_CAMERA), mode="full", validation={"numerical_projection": "passed"},
        configurations=selected,
    ))
    return _json(paths, "data/processed/08g_manifest.json", dict(request=dict(
        planning_sources={"07c_experiment_config.json": manifest,
                          "07c_selected_configurations.csv": _reference(paths, csv_path)},
        policy_sources={"08c_preparation_manifest.json": prepared},
    )))


def _terrain_fixture(paths, configurations):
    bounds = (1371., 872., 1376., 877.)
    grid = mosaicos.LocalGrid(bounds, 1.)
    context = shapely.box(*bounds)
    main = context.buffer(-0.2)
    geometry = grid.record() | dict(main_wkt=main.wkt, context_wkt=context.wkt)
    shapes = {f"E{i + 1:02}": shapely.box(1371.4 + i * 0.75, 873.4, 1372.0 + i * 0.75, 874.2).wkt
              for i in range(5)}
    ptrs, entries = {}, {}
    for index, (name, config) in enumerate(configurations.items()):
        values = np.full(grid.shape, 2. + index / 10, dtype=np.float32)
        flags = np.ones(grid.shape, dtype=np.uint8)

        def build(work, _):
            mosaicos.write_verified_tiff(work / "mdt.tif", grid, {"elevation": values}, nodata=-9999.)
            mosaicos.write_verified_tiff(work / "mdt_support.tif", grid, {
                "distance": values * 0.5, "max_edge": values, "triangle_area": values * 0.2,
            }, nodata=-9999.)
            mosaicos.write_verified_tiff(work / "mdt_validity.tif", grid, dict.fromkeys(
                ("valid", "hull", "direct", "main", "context"), flags))
            return dict(geotiff_verified=True)

        terrain = _publish_artifact(paths.processed / "test-mdts" / name, dict(
            experiment_id=name, grid=geometry, candidate="09c-100",
        ), build)
        manifest = _reference(paths, terrain.path)
        ptrs[f"{name}/09c-100"] = manifest
        home = paths.experiments / name
        home.mkdir(parents=True)
        products = {}
        for product, filename in catalogo_produtos.MDT_LINKS.items():
            path = terrain.directory / filename
            alias = home / filename
            alias.symlink_to(os.path.relpath(path, home))
            products[product] = dict(available=True, technical_state="technically_valid", approval_state="approved",
                                     kind="file", manifest=manifest, stable_path=paths.relative(alias), **_reference(paths, path))
        entries[name] = dict(configuration=config, products=products, dependencies={}, decisions={})

    def evaluate_terrain(work, _):
        (work / "report.md").write_text("Synthetic 09C review.", encoding="utf-8")
        return dict(independent_check_points_evaluated=True, building_regions_evaluated=True)

    report = _publish_artifact(paths.diagnostics / "mdt-report", dict(
        stage="09c_interpolation_report", kind="production", runs=ptrs, grid=geometry, policy_id="terrain-policy",
        building_wkt=shapes,
    ), evaluate_terrain)
    approval = dict(decisions=dict.fromkeys(entries, "approved"), report=_reference(paths, report.path),
                    runs=ptrs, policy_id="terrain-policy", limitations={})
    decision = paths.path(_json(paths, "diagnostics/mdt-review.json", approval)["path"])
    for item in entries.values():
        for product in item["products"].values():
            product["decision"] = _reference(paths, decision)
    return entries, (approval, decision, {"candidate": "09c-100"}, decision)


class WorkflowTests(TestCase):
    def test_approved_input_audit_pilot_reuse_measurement_and_catalog_gate(self):
        with TemporaryDirectory() as folder:
            self._exercise_workflow(ProjectPaths(folder))

    def _exercise_workflow(self, paths):
        (paths.root / "code").mkdir()
        paths.paper.mkdir()
        paths.results.mkdir(parents=True)
        configs = {name: dict(configuration_id=f"TEST{idx}", images=list(IMAGE_IDS[idx % 3:idx % 3 + 2]),
                              selection_status="provisional") for idx, name in enumerate(stage.EXPERIMENTS)}
        authority = _camera_fixture(paths, configs)
        entries, terrain_review = _terrain_fixture(paths, configs)
        state = dict(schema=1, diagnostics={}, reconstruction={"manifest": authority}, filtering={}, experiments=entries)
        paths.catalog.write_text(json_text(state))

        def catalog_data(paths, *, include_ground_seeds=True):
            result = deepcopy(state)
            if include_ground_seeds:
                review.add_orthophoto_products(paths, result)
            return result

        def save_preview(fig, directory, name):
            directory.mkdir(exist_ok=True)
            for extension in ("png", "pdf"):
                fig.savefig(directory / f"{name}.{extension}", dpi=28)
            plt.close(fig)

        with patch.object(stage, "CAM", SMALL_CAMERA), patch.object(stage, "_current_review", return_value=terrain_review), patch.object(
            catalogo_produtos, "_catalog_data", side_effect=catalog_data
        ), patch.object(diagnosticos_ortofotos, "_save", side_effect=save_preview):
            plan = stage.plan_orthophotos(paths.root, stage.OrthoSettings(resolution=0.5, tile_size=3, geotiff_threads=1))
            self.assertTrue(plan.ready, plan.issues)
            self.assertEqual(plan.photos[IMAGE_IDS[0]]["exif_orientation"], 6)
            self.assertEqual(plan.sources["C01"]["configuration"], configs["C01"])
            with self.assertRaisesRegex(ValueError, "aprovação do piloto"):
                stage.run_orthophotos(plan, "production", progress=None)
            pilots, failures = stage.run_orthophotos(plan, "pilot", progress=None)
            self.assertFalse(failures)
            self.assertEqual(set(pilots), {"C01"})
            pilot = pilots["C01"]
            for image in configs["C01"]["images"]:
                self.assertTrue((pilot.directory / image / "ortoimagem.tif").is_file())
            catalog = catalogo_produtos.ProductCatalog(paths.root)
            with self.assertRaises(FileNotFoundError):
                catalog.resolve("C01", "orthophoto")
            with patch.object(stage, "_run_science", side_effect=AssertionError("unexpected recomputation")):
                cached, _ = stage.run_orthophotos(plan, "pilot", progress=None)
            self.assertEqual(cached["C01"].id, pilot.id)

            report = diagnosticos_ortofotos.orthophoto_report(plan, "pilot")
            self.assertEqual(report.table("tables/cobertura")["region"].str.endswith("_entorno").sum(), 5)
            with self.assertRaises(ValueError):
                record_check_point(plan, "C01", 33, xy=(1373.2, 874.), status="measured", reviewer="Teste", notes="Clique.")
            review.select_policy(plan, report_id=report.id, decision="approved", reviewer="Teste", notes="Piloto sintético.")
            production, failures = stage.run_orthophotos(plan, "production", progress=None)
            self.assertFalse(failures)
            self.assertEqual(len(production), 8)
            self.assertEqual(production["C01"].id, pilot.id)
            self.assertNotEqual(production["C02"].manifest["request"]["source"]["mdt"],
                                production["C01"].manifest["request"]["source"]["mdt"])
            points = point_inventory(plan, production)
            self.assertEqual({row["point_id"] for row in points if row["inside_context"]}, {33})
            self.assertTrue(all(row["status"] != "measured" for row in points))
            self.assertTrue(all(row["status"] == "outside_domain" for row in points if row["point_id"] != 33))

            production_report = diagnosticos_ortofotos.orthophoto_report(plan, "production")
            decided = dict.fromkeys(configs, "approved")
            evidence = dict(report_id=production_report.id, reviewed_runs={name: run.id for name, run in production.items()},
                            reviewer="Teste", notes="Revisão sintética.")
            review.record_review(plan, decisions=decided | {"C02": "rejected"}, limitations={"C02": "Teste."}, **evidence)
            self.assertTrue(catalog.resolve("C01", "orthophoto").is_symlink())
            with self.assertRaises(FileNotFoundError):
                catalog.resolve("C02", "orthophoto")
            self.assertFalse(review.orthophoto_status(plan)[0]["inputs_ready_for_11"])
            self.assertFalse(paths.paper_variables_all.exists())
            review.record_review(plan, decisions=decided, **evidence)
            readiness = review.orthophoto_status(plan)[0]
            self.assertTrue(readiness["inputs_ready_for_11"])
            self.assertFalse(readiness["independent_check_points_measured"])
            self.assertTrue(catalog.resolve("C01", "orthophoto_individuals").is_dir())

            reference = CHECK_POINTS.loc[CHECK_POINTS.id == 33].iloc[0]
            measured = record_check_point(plan, "C01", 33, xy=(reference.X + 0.2, reference.Y - 0.1),
                                          status="measured", reviewer="Teste", notes="Feição sintética clicada.")
            self.assertAlmostEqual(measured["delta_x_m"], -0.2)
            self.assertAlmostEqual(measured["delta_y_m"], 0.1)
            self.assertIn(measured["image"], configs["C01"]["images"])
            self.assertTrue(review.orthophoto_status(plan)[0]["independent_check_points_measured"])
            review.publish_article(plan, publish=True)
            self.assertIn(r"\orthoResolutionMetres", paths.paper_variables_all.read_text())
            self.assertIn(r"\orthoConfigurationOnePointThreeThreeDistanceMetres", paths.paper_variables_all.read_text())
            aggregate = file_record(paths.paper_variables_all)
            with self.assertRaisesRegex(ValueError, "Conclua a revisão"):
                review.publish_article(plan, publish=True, require_reviewed_checks=True)
            self.assertEqual(file_record(paths.paper_variables_all), aggregate)

            session = CheckPointSession(plan, approved_check_point_runs(plan))
            self.assertEqual(session.current["experiment"], "C02")
            session.capture((reference.X + .1, reference.Y - .1))
            session.confirm(status="measured", reviewer="Teste", notes="Clique confirmado.")
            for _ in range(6):
                session.confirm(status="not_identifiable", reviewer="Teste", notes="Feição encoberta.")
            session.select(0)
            session.toggle_correction()
            session.confirm(status="not_identifiable", reviewer="Teste", notes="A feição anterior era ambígua.")
            status = review.orthophoto_status(plan)[0]
            self.assertEqual((status["measured"], status["not_identifiable"], status["pending"]), (1, 7, 0))
            self.assertTrue(status["all_check_points_reviewed"])
            self.assertFalse(status["all_in_domain_check_points_measured"])
            bundle = review.publish_article(plan, publish=True, require_reviewed_checks=True)
            self.assertTrue((bundle.directory / "tables/pontos-verificacao.csv").is_file())
            self.assertTrue((paths.paper_figures / "10-verificacao-planimetrica.pdf").is_file())
            aggregate = paths.paper_variables_all.read_text()
            self.assertNotIn(r"\orthoConfigurationOnePointThreeThreeDistanceMetres", aggregate)
            self.assertIn(r"\orthoConfigurationTwoPointThreeThreeDistanceMetres", aggregate)
            for name, source in plan.sources.items():
                self.assertEqual(file_record(paths.path(source["mdt"]["path"]))["sha256"], source["mdt"]["sha256"])
                self.assertEqual(production[name].manifest["request"]["authority"]["eop"], plan.authority["eop"])
            path = catalog.resolve("C01", "orthophoto", physical=True)
            with path.open("ab") as stream:
                stream.write(b"tampering")
            with self.assertRaises(ValueError):
                catalog.resolve("C01", "orthophoto")
