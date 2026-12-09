"""Verify terrain statistics, retained-point associations and the review workflow."""

from copy import deepcopy
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import shapely

from photogrammetry_lab import (
    caracterizacao_terreno as terrain,
    etapa_09a as stage,
    sementes_terreno as seeds,
)
from photogrammetry_lab import produtos_filtragem as masks, visualizacao_terreno as figures
from photogrammetry_lab.armazenamento import file_record, json_text, read_json
from photogrammetry_lab.catalogo_produtos import ProductCatalog
from photogrammetry_lab.paths import ProjectPaths


def patch_surface(i, j, grade=(0.0, 0.0), elevation=3.115):
    x, y = np.meshgrid(np.linspace(i + 0.2, i + 0.8, 5), np.linspace(j + 0.2, j + 0.8, 4))
    return np.column_stack((x.ravel(), y.ravel(), (elevation + grade[0] * x + grade[1] * y).ravel()))


def write_native(path, points, *, variable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
        "property float32 x\nproperty float32 y\nproperty float32 z\n"
        "property uint8 red\nproperty uint8 green\nproperty uint8 blue\n"
        "property float32 nx\nproperty float32 ny\nproperty float32 nz\n"
        "property list uint8 uint32 view_indices\nproperty list uint8 float32 view_weights\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        for index, xyz in enumerate(points):
            views = (3, 0, 2, 1) if variable and index % 3 == 0 else (1, 0)
            weights = (0.5, 0.25, 0.125, 0.0625)[: len(views)]
            stream.write(pack("<fffBBBfff", *xyz, index % 255, 99, 111, 0.0, 0.0, 1.0))
            stream.write(pack(f"<B{len(views)}IB{len(views)}f", len(views), *views, len(views), *weights))
    count, fields = masks.ply_layout(path)
    return dict(point_count=count, fields=fields, n_images=4 if variable else 2, **file_record(path))


def characterize_points(points, grid, block_size=53):
    xyz = np.asarray(points)
    attributes = dict(zip(("x", "y", "z"), xyz.T, strict=True))
    indices = np.arange(len(xyz))
    blocks = (
        terrain.VertexBlock(
            indices[i : i + block_size],
            indices[i : i + block_size],
            {key: value[i : i + block_size] for key, value in attributes.items()},
            np.zeros(len(indices[i : i + block_size]), dtype="u1"),
        )
        for i in range(0, len(xyz), block_size)
    )
    return terrain.characterize_blocks(blocks, grid, len(points))


def fixture_file(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text(record), encoding="utf-8")
    return path


class CharacterizationTests(TestCase):
    def setUp(self):
        polygon = shapely.box(0, 0, 6, 6)
        self.grid = terrain.MetricGrid(1.0, (0.0, 0.0), polygon, polygon)

    def test_exact_aggregation_for_flat_and_sloping_surfaces(self):
        rng = np.random.default_rng(8)
        for grade in ((0.0, 0.0), (0.3, 0.1)):
            points = np.vstack([patch_surface(i, j, grade) for i in range(6) for j in range(6)])
            points[:, 2] += rng.normal(0, 0.005, len(points))
            arrays, hist, refs, result = characterize_points(points, self.grid)
            central = 2 + 2 * self.grid.shape[1]
            local = points[(points[:, :2].astype(int) == 2).all(axis=1), 2]
            self.assertEqual(arrays["count"][central], len(local))
            self.assertAlmostEqual(arrays["density"][central], 20)
            for percentile in terrain.PERCENTILES:
                self.assertAlmostEqual(
                    arrays[f"z_p{percentile:02}"][central], np.percentile(local, percentile)
                )
            self.assertAlmostEqual(arrays["z_sd"][central], local.std())
            self.assertAlmostEqual(arrays["z_mad"][central], np.median(np.abs(local - np.median(local))))
            self.assertAlmostEqual(arrays["local3_slope_x"][central], grade[0], delta=0.01)
            self.assertAlmostEqual(arrays["local5_slope_y"][central], grade[1], delta=0.01)
            self.assertTrue(seeds.propose(arrays, seeds.EXPLORATORY_CRITERIA["restrito"])[central])
            if grade[0]:
                self.assertGreater(
                    arrays["local3_relief_raw"][central], arrays["local3_relief_residual"][central]
                )
            self.assertEqual(hist["frequencies"].sum(), len(points))
            self.assertEqual(result["context"], len(points))
            np.testing.assert_array_equal(np.sort(refs[:, 0]), np.arange(len(points)))

    def test_low_clusters_roof_and_wall_create_reviewable_ambiguity(self):
        base = np.vstack([patch_surface(i, j) for i in range(6) for j in range(6)])
        roof_owners = (base[:, 0] >= 3) & (base[:, 1] >= 3)
        base[roof_owners, 2] += 4.0
        low = np.array([[1.2, 1.2, -30.0], [1.3, 1.4, -29.99]])
        wall = np.column_stack((np.full(24, 3.05), np.linspace(1.1, 1.9, 24), np.linspace(3.2, 7.0, 24)))
        points = np.vstack((base, low, wall))
        arrays, hist, _, result = characterize_points(points, self.grid)
        proposed = seeds.propose(arrays, seeds.EXPLORATORY_CRITERIA["intermediario"])
        low_cell = 1 + self.grid.shape[1]
        roof_cell = 4 + 4 * self.grid.shape[1]
        wall_cell = 3 + self.grid.shape[1]
        self.assertEqual(arrays["lower_separated_points"][low_cell], 2)
        self.assertGreater(arrays["z_p50"][low_cell], 3.0)
        self.assertFalse(proposed[low_cell])
        self.assertFalse(proposed[wall_cell])
        self.assertTrue(proposed[roof_cell])  # A flat roof still requires human rejection.
        self.assertEqual(result["integral_heights"]["min"], -30.0)
        self.assertEqual(hist["integral_counts"].sum(), len(points))

    def test_empty_and_boundary_cells_and_outside_counts(self):
        points = np.array([(0.1, 0.2, 4), (1.0, 1.0, 2), (6.0, 6.0, 3), (6.1, 6.1, -99.0)])
        arrays, _, _, result = characterize_points(points, self.grid)
        self.assertEqual(arrays["count"][0], 1)
        self.assertTrue(arrays["low_support"][0])
        self.assertEqual(arrays["count"][1], 0)
        self.assertTrue(np.isnan(arrays["z_p50"][1]))
        self.assertEqual(arrays["count"][1 + self.grid.shape[1]], 1)
        self.assertEqual(arrays["count"][5 + 5 * self.grid.shape[1]], 1)
        self.assertEqual(result["outside_context"], 1)
        self.assertEqual(result["integral_heights"]["min"], -99.0)

    def test_vector_and_record_readers_preserve_xyz_and_native_lists(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "cloud.ply"
            source = write_native(path, patch_surface(0, 0), variable=True)
            keep = np.arange(source["point_count"]) % 4 != 0
            mask = masks.write_keep_mask(path.parent, keep, source=source, policy_id="p", execution_id="m")
            recovered = masks.read_keep_mask(
                path.parent, mask, source=source, policy_id="p", execution_id="m"
            )
            old = list(masks.iter_selected_points(path, source, keep))
            actual = []
            for block in terrain.iter_filtered_blocks(path, source, recovered, block_size=4):
                for row, idx in enumerate(block.indices):
                    data = {}
                    for key, values in block.attributes.items():
                        value = values[row]
                        data[key] = tuple(value[: block.list_lengths[row]]) if values.ndim == 2 else value
                    actual.append((idx, data))
            self.assertEqual(old, actual)
            self.assertFalse(any(index % 4 == 0 for index, _ in actual))
            with self.assertRaisesRegex(ValueError, "Identidade"):
                masks.read_keep_mask(
                    path.parent,
                    mask | {"source_sha256": "other"},
                    source=source,
                    policy_id="p",
                    execution_id="m",
                )


class TerrainWorkflowTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix="terrain-09a-")
        self.addCleanup(folder.cleanup)
        self.paths = ProjectPaths(folder.name)
        for directory in (self.paths.root / "code", self.paths.paper, self.paths.results):
            directory.mkdir(parents=True)
        self.geometry = shapely.box(0, 0, 5, 5)
        policy_id = "a" * 64
        policy_path = fixture_file(self.paths.processed / "policy.json", {"policy": "synthetic"})
        policy_ref = self.ref(policy_path)
        self.snapshot = dict(
            schema=1,
            diagnostics={},
            reconstruction={},
            experiments={},
            filtering=dict(readiness={"inputs_ready_for_09": True}, policy=policy_ref),
        )
        for n, name in enumerate(stage.EXPERIMENTS):
            configuration = dict(
                configuration_id=f"K{n + 1}", images=["left", "right"], selection_status="approved"
            )
            points = np.vstack(
                [patch_surface(i, j, elevation=3.115 + n) for i in range(5) for j in range(5)]
            )
            cloud = self.paths.processed / name / "dense.ply"
            layout = write_native(cloud, points)
            keep_path = cloud.parent / "keep.bits"
            keep = np.ones(len(points), dtype=bool)
            keep[-1] = False
            mask = masks.write_keep_mask(
                cloud.parent, keep, source=layout, policy_id=policy_id, execution_id=name
            )
            manifest = fixture_file(
                cloud.parent / "mask_manifest.json", {"request": {"source": {"fields": layout["fields"]}}}
            )
            approval = fixture_file(cloud.parent / "review.json", {"status": "approved"})
            home = self.paths.experiments / name
            mask_record = fixture_file(home / "filter_mask.json", mask)
            (home / "dense.ply").symlink_to(Path("../../../processed") / name / "dense.ply")
            (home / "keep.bits").symlink_to(Path("../../../processed") / name / "keep.bits")
            available = {"available": True, "approval_state": "approved"}
            products = dict(
                dense=available
                | self.ref(cloud)
                | dict(
                    point_count=len(points),
                    stable_path=self.paths.relative(home / "dense.ply"),
                    kind="file",
                    execution_id=name,
                ),
                keep=available
                | self.ref(keep_path)
                | dict(stable_path=self.paths.relative(home / "keep.bits"), kind="file"),
                filter_mask=available
                | dict(
                    kind="metadata",
                    stable_path=self.paths.relative(mask_record),
                    mask=mask,
                    manifest=self.ref(manifest),
                    decision=self.ref(approval),
                ),
            )
            entry = dict(configuration=configuration, products=products, dependencies={}, decisions={})
            self.snapshot["experiments"][name] = entry
            fixture_file(home / "manifest.json", entry)
        fixture_file(self.paths.catalog, self.snapshot)
        grid = terrain.MetricGrid(1.0, (0.0, 0.0), self.geometry, self.geometry)
        sources = {
            name: stage._catalog_source(entry) for name, entry in self.snapshot["experiments"].items()
        }
        self.plan = stage.TerrainPlan(
            self.paths,
            stage.TerrainSettings(block_size=79),
            sources,
            {"policy_id": policy_id, "policy": policy_ref},
            grid,
            (),
        )

    def ref(self, path):
        return dict(path=self.paths.relative(path), **file_record(path))

    def pilot(self):
        return stage.run_characterizations(self.plan, stage.PILOT_EXPERIMENTS, progress=None)[0]

    def policy(self, pilot, fraction=0.5):
        return seeds.select_seed_policy(
            self.plan,
            combination="intermediario",
            reviewer="Pesquisador",
            notes="Verifiquei os três pilotos sintéticos.",
            pilot_analyses={name: run.id for name, run in pilot.items()},
            distance_metres=2.5,
            minimum_main_fraction=fraction,
        )

    def catalogue_data(self, paths, *, include_ground_seeds=True):
        result = deepcopy(self.snapshot)
        if include_ground_seeds:
            seeds.add_ground_products(paths, result)
        return result

    def test_plan_blocks_absent_catalog_and_false_readiness_without_writes(self):
        with TemporaryDirectory() as empty:
            plan = stage.plan_characterization(empty)
            self.assertFalse(plan.ready)
            self.assertTrue(plan.blockers)
            self.assertEqual(list(Path(empty).iterdir()), [])
        snapshot = deepcopy(self.snapshot)
        snapshot["filtering"]["readiness"] = {"inputs_ready_for_09": False, "all_masks_valid": False}
        fixture_file(self.paths.catalog, snapshot)
        plan = stage.plan_characterization(self.paths.root)
        self.assertFalse(plan.ready)
        self.assertIn("all_masks_valid", " ".join(plan.blockers))
        with self.assertRaisesRegex(ValueError, "indisponíveis"):
            stage.characterize(plan, "C01")
        self.assertFalse(plan.data.exists())

    def test_verified_reuse_and_sensitivity_require_no_second_vertex_scan(self):
        run = stage.characterize(self.plan, "C01")
        with patch.object(
            terrain, "iter_filtered_blocks", side_effect=AssertionError("recomputação indevida")
        ):
            self.assertEqual(stage.characterize(self.plan, "C01").id, run.id)
            sensitivity = seeds.sensitivity(run, stage.load_arrays(run))
            self.assertEqual(set(sensitivity.combination), set(seeds.EXPLORATORY_CRITERIA))
        other = stage.characterize(self.plan, "C02")
        self.assertNotEqual(run.id, other.id)
        self.assertAlmostEqual(
            run.manifest["result"]["integral_heights"]["median"] + 1,
            other.manifest["result"]["integral_heights"]["median"],
            places=5,
        )
        with self.assertRaisesRegex(ValueError, "desatualizada"):
            updated = stage.TerrainPlan(
                self.paths,
                stage.TerrainSettings(vertical_bin_metres=0.5),
                self.plan.sources,
                self.plan.upstream,
                self.plan.grid,
                (),
            )
            stage.load_analysis(updated, "C01")

    def test_regional_decisions_holdout_and_catalog_release(self):
        pilot = self.pilot()
        policy = self.policy(pilot)
        first = seeds.SeedReview(self.plan, pilot["C01"], policy=policy)
        second = seeds.SeedReview(self.plan, pilot["C02"], policy=policy)
        notes = dict(reviewer="Pesquisador", notes="Identifiquei visualmente as superfícies sintéticas.")
        first.record(self.geometry, decision="confirmed_ground", **notes)
        first.record((3, 3), decision="non_ground", **notes)
        first.record((0, 0), decision="confirmed_ground", purpose="validation", **notes)
        first.record((1, 1), decision="confirmed_ground", proposed_only=False, z_bounds=(3.0, 3.2), **notes)
        self.assertEqual(second.decisions(), [])
        resumed = seeds.SeedReview(self.plan, pilot["C01"], policy=policy)
        self.assertEqual(len(resumed.decisions()), 4)
        levels, counts = resumed.histogram(np.array([0]))
        self.assertEqual(counts.sum(), 20)
        self.assertAlmostEqual(levels[0], 3)
        profile = figures.Profile("teste", (0.0, 2.5), (5.0, 2.5), 1.0, "sintético")
        distance, height = figures.profile_points(resumed, profile)
        table = figures.profile_table(profile, distance, height, 1.0)
        self.assertEqual(int(table["count"].sum()), 100)
        self.assertTrue(np.allclose(height, 3.115))
        with patch("photogrammetry_lab.catalogo_produtos._catalog_data", side_effect=self.catalogue_data):
            run = seeds.finalize_seeds(resumed, status="approved_with_limitations", **notes)
            result = run.table("ground_seeds")
            self.assertEqual(set(result.experiment_id), {"C01"})
            self.assertFalse({"0,0", "3,3"} & set(result.cell_id))
            self.assertEqual(len(result.loc[result.cell_id.eq("1,1")]), 1)
            self.assertTrue(result.z.between(3.0, 3.2).all())
            catalog = ProductCatalog(self.paths.root)
            link = catalog.resolve("C01", "ground_seeds")
            self.assertTrue(link.is_symlink())
            self.assertEqual(
                catalog.resolve("C01", "ground_seed_regions", physical=True).parent, run.directory
            )
            self.assertIn("ground_seed_support", catalog.list_products("C01"))
            self.assertNotIn("ground_seeds", catalog.list_products("C02"))
            catalog.validate()
            self.assertFalse(seeds.stage_status(self.plan)[1]["inputs_ready_for_09b"])
            resumed.record((1, 1), decision="non_ground", **notes)
            with self.assertRaisesRegex(ValueError, "mudaram"):
                catalog.resolve("C01", "ground_seeds")
            catalog.refresh()
            self.assertFalse(link.is_symlink())
            self.assertTrue(catalog.resolve("C01", "dense").is_symlink())

    def test_ambiguous_bands_and_missing_coverage_block_finalization(self):
        pilot = self.pilot()
        policy = self.policy(pilot, fraction=1)
        review = seeds.SeedReview(self.plan, pilot["C01"], policy=policy)
        notes = dict(reviewer="Pesquisador", notes="Teste com uma única célula.")
        with self.assertRaisesRegex(ValueError, "intervalo"):
            review.record((0, 0), decision="confirmed_ground", proposed_only=False, **notes)
        review.record((0, 0), decision="confirmed_ground", **notes)
        with self.assertRaisesRegex(ValueError, "cobertura espacial"):
            seeds.finalize_seeds(review, status="approved", refresh_catalog=False, **notes)
        self.assertFalse((self.plan.data / "C01/seeds_current.json").exists())
        with self.assertRaisesRegex(ValueError, "oito revisões"):
            figures.seed_report(self.plan, for_article=True)

    def test_eight_independent_reviews_enable_the_central_publisher(self):
        pilot = self.pilot()
        policy = self.policy(pilot)
        remaining = set(stage.EXPERIMENTS) - pilot.keys()
        runs = pilot | stage.run_characterizations(self.plan, sorted(remaining), progress=None)[0]
        for name, analysis in runs.items():
            review = seeds.SeedReview(self.plan, analysis, policy=policy)
            notes = dict(reviewer="Pesquisador", notes=f"Superfície sintética observada em {name}.")
            review.record(self.geometry, decision="confirmed_ground", **notes)
            seeds.finalize_seeds(review, status="approved", refresh_catalog=False, **notes)
        _, readiness, blockers = seeds.stage_status(self.plan)
        self.assertFalse(blockers)
        self.assertTrue(readiness["inputs_ready_for_09b"])
        self.assertEqual(readiness["reviewed_experiments"], 8)
        report = figures.seed_report(self.plan, for_article=True)
        self.assertTrue(report.figures)
        self.assertFalse((self.paths.paper / "variables_all.tex").exists())
        figures.seed_report(self.plan, publish=True)
        figure = self.paths.paper / "figures/09a-cobertura-sementes.pdf"
        self.assertTrue(figure.is_file())
        self.assertFalse(figure.is_symlink())
        self.assertIn(
            r"\terrainCharacterizationExperimentCount", self.paths.paper_variables_all.read_text()
        )

    def test_diagnostic_outputs_are_separate_from_the_scientific_checkpoint(self):
        run = stage.characterize(self.plan, "C01")

        def save_small(fig, directory, name):
            paths = tuple(directory / f"{name}.{extension}" for extension in ("pdf", "png"))
            for path in paths:
                fig.savefig(path, dpi=45)
            return paths

        with patch.object(figures, "save_figure_pair", side_effect=save_small):
            report = figures.diagnostic_report(
                self.plan,
                {"C01": run},
                profiles=(figures.Profile("teste", (0.0, 2.5), (5.0, 2.5), 1.0, "sintético"),),
            )
        self.assertEqual(len(report.figures), 6)
        self.assertTrue(all(path.is_relative_to(self.paths.diagnostics) for path in report.figures))
        self.assertEqual(len(report.table("tables/C01-sensibilidade")), 3)
        self.assertEqual(
            run.manifest["products"].keys(), {"cells.npz", "vertical_histograms.npz", "point_refs.npy"}
        )
        self.assertFalse((self.paths.paper / "figures").exists())
