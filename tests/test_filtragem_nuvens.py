"""08H mathematics, immutable OpenMVS records and end-to-end approval gates."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import matplotlib
import numpy as np
import pandas as pd
import shapely

from photogrammetry_lab import filtragem_nuvens as filtering
from photogrammetry_lab import produtos_filtragem as products
from photogrammetry_lab import visualizacao_filtragem
from photogrammetry_lab import vizinhos_nuvens as neighbors
from photogrammetry_lab.analise_densa import PointCloud, coverage_grid
from photogrammetry_lab.diagnosticos_filtragem import SpatialDiagnostics, tail_clusters
from photogrammetry_lab.reconstrucao_sfm import _file_record, _products
from photogrammetry_lab.reconstrucao_telhados import identity
from photogrammetry_lab.reconstrucoes_experimentais import EXPERIMENTS, MANIFEST
from photogrammetry_lab.revisao_sfm import save_decision

matplotlib.use("Agg")


def brute_distances(xyz):
    distances = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    return np.sort(distances, axis=1)[:, :-1]


class NeighborhoodTests(unittest.TestCase):
    def test_exact_distance_rank_matches_radius_count_in_3d_with_ties_and_duplicates(self):
        points = np.array([(0., 0., 0.)] * 8 + [(0., 0., 1.), (0., 0., -1.), (1., 0., 0.), (0., 0., 2.)])
        brute = brute_distances(points)
        spec = neighbors.NeighborSpec((1, 3, 5, 10), (3, 10))
        whole, _ = neighbors.neighbor_statistics(points, spec, workers=1)
        blocked, _ = neighbors.neighbor_statistics(points, spec, block_size=3, workers=2)
        for name, k in spec.columns.items():
            expected = brute[:, k - 1] if name.startswith("distance_") else brute[:, :k].mean(axis=1)
            np.testing.assert_array_equal(whole[name], expected)
            np.testing.assert_array_equal(blocked[name], whole[name])
        for r in (np.nextafter(1., 0.), 1., np.nextafter(1., 2.), 2.):
            for m in spec.ranks:
                rule = neighbors.FilterRule("ror", r, m)
                keep, _, _ = neighbors.evaluate_rule(blocked, rule)
                np.testing.assert_array_equal(keep, (brute <= r).sum(axis=1) >= m)

    def test_statistical_thresholds_combination_and_near_limit(self):
        statistics = dict(mean_distance_03=np.array([1., 1.5, 2., 3., 4., 14.]),
                          distance_neighbor_02=np.array([1., 2., 1., 1., 2., 1.]))
        d = statistics["mean_distance_03"]
        for method, threshold in (
            ("sor", d.mean() + 2 * d.std(ddof=0)),
            ("robust_sor", np.median(d) + 2 * 1.4826 * np.median(np.abs(d - np.median(d)))),
        ):
            keep, near, details = neighbors.evaluate_rule(
                statistics, neighbors.FilterRule(method, k_neighbors=3, multiplier=2.),
            )
            np.testing.assert_array_equal(keep, d <= threshold)
            np.testing.assert_array_equal(near, np.abs(d - threshold) <= .05 * threshold)
            self.assertAlmostEqual(details["sor_threshold_m"], threshold)
        for method in ("union", "intersection"):
            one, _, _ = neighbors.evaluate_rule(statistics, neighbors.FilterRule("ror", 1.5, 2))
            other, _, _ = neighbors.evaluate_rule(statistics, neighbors.FilterRule("robust_sor", k_neighbors=3, multiplier=2.))
            keep, _, _ = neighbors.evaluate_rule(statistics, neighbors.FilterRule(method, 1.5, 2, 3, 2.))
            np.testing.assert_array_equal(keep, (one & other) if method == "union" else (one | other))

    def test_mad_degeneracy_and_unavailable_k_are_explicit(self):
        xyz = np.column_stack((np.arange(4.), np.zeros((4, 2))))
        stats, _ = neighbors.neighbor_statistics(xyz, neighbors.NeighborSpec((1, 9), (1, 4)), workers=1)
        self.assertEqual(set(stats), {"distance_neighbor_01", "mean_distance_01"})
        for k, status in ((1, "mad_degenerate"), (4, "insufficient_neighbors")):
            keep, _, record = neighbors.evaluate_rule(stats, neighbors.FilterRule("robust_sor", k_neighbors=k, multiplier=5.))
            self.assertIsNone(keep)
            self.assertEqual(record["status"], status)
        with self.assertRaisesRegex(ValueError, "finita"):
            neighbors.neighbor_statistics(np.full((5, 3), np.inf), workers=1)

    def test_real_edges_vertical_surfaces_and_coherent_cluster(self):
        x, y = np.meshgrid(np.arange(8) / 5, np.arange(8) / 5)
        flat = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        slope = flat + np.column_stack((np.full(len(flat), 4.), np.zeros(len(flat)), .4 * flat[:, 0] + .6))
        wall = np.column_stack((np.full(len(flat), 8.), flat[:, 0], flat[:, 1]))
        upper = flat + [0., 0., .8]
        sparse_edge = [[1.7, 0., 0.], [2.0, 0., 0.], [2.3, 0., 0.]]
        cluster = flat[:6] / 5 + [10., 10., 30.]
        xyz = np.vstack((flat, slope, wall, upper, sparse_edge, cluster, [[15., 15., 80.]]))
        stats, _ = neighbors.neighbor_statistics(xyz, neighbors.NeighborSpec((3,), (4,)), workers=1, block_size=13)
        keep, _, _ = neighbors.evaluate_rule(stats, neighbors.FilterRule("ror", .38, 3))
        self.assertTrue(keep[:len(flat) * 4].all())
        self.assertFalse(keep[-1])
        self.assertTrue(keep[-7:-1].all())  # coherent spatial clutter can survive ROR
        self.assertFalse(keep[len(flat) * 4 + 2])  # legitimate sparse ends can also be flagged

    def test_region_grid_matches_08g_boundary_counts_and_tail_components(self):
        xyz = np.array([[0., 0., 0.], [1., 1., 2.], [2., 2., 4.], [0.5, 2., 1.], [2.1, 2.1, 5.]])
        cloud = PointCloud(xyz, np.full(len(xyz), 3, dtype=np.uint8))
        region = shapely.box(0, 0, 2, 2)
        spatial = SpatialDiagnostics(cloud, region, region.buffer(.3), {}, 1., 2, 2)
        _, baseline = coverage_grid(xyz, region, 1., block_size=2)
        main = spatial.zones[1]
        observed = pd.DataFrame(dict(i=main.i, j=main.j, points=main.counts))
        matched = baseline.merge(observed, on=["i", "j"])
        np.testing.assert_array_equal(matched.points_x, matched.points_y)
        tails = pd.DataFrame({"tail": ["upper"] * 3, "i": [1, 2, 8], "j": [1, 2, 8], "kept": [4, 5, 1]})
        self.assertEqual(sorted((row["cells"], row["points"]) for row in tail_clusters(tails)), [(1, 1), (2, 9)])


PLY_FIELDS = """property float32 x
property float32 y
property float32 z
property uint8 red
property uint8 green
property uint8 blue
property float32 nx
property float32 ny
property float32 nz
property float32 confidence
property list uint8 uint32 view_indices
property list uint8 float32 view_weights
end_header
"""


def write_cloud(path, xyz, nominal_views=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (x, y, z) in enumerate(xyz):
        n = 2 + i % (nominal_views - 1)
        views = tuple(range(n - 1, -1, -1))
        weights = tuple((j + 1) / 8 for j in views)
        records.append(pack("<3f3B4f", x, y, z, i % 255, 45, 77, 0, 0, 1, .5)
                       + pack(f"<B{n}IB{n}f", n, *views, n, *weights))
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n{PLY_FIELDS}".encode()
    path.write_bytes(header + b"".join(records))
    return records


class ProductTests(unittest.TestCase):
    def test_non_aligned_mask_retains_indices_order_and_every_vertex_byte(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "native.ply"
            xyz = np.column_stack((np.arange(11.), np.zeros((11, 2))))
            raw = write_cloud(path, xyz)
            count, fields = products.ply_layout(path)
            source = _file_record(path) | dict(point_count=count, fields=fields, n_images=3)
            keep = np.array([True, False, True, True, False, True, True, False, False, True, False])
            binding = dict(source=source, policy_id="policy", execution_id="execution")
            record = products.write_keep_mask(root, keep, **binding)
            np.testing.assert_array_equal(products.read_keep_mask(root, record, **binding), keep)
            rows = list(products.iter_selected_points(path, source, keep, bounds=(1., -1., 6., 1.)))
            self.assertEqual([i for i, _ in rows], [2, 3, 5, 6])
            self.assertEqual(rows[1][1]["view_indices"], (2, 1, 0))
            self.assertEqual(rows[1][1]["view_weights"], (.375, .25, .125))
            self.assertEqual(rows[1][1]["confidence"], .5)
            for kept in (True, False):
                dest = products.export_selection(path, source, keep, root / f"{kept}.ply", kept=kept)
                body = dest.read_bytes().split(b"end_header\n", 1)[1]
                self.assertEqual(body, b"".join(bytes_ for bytes_, selected in zip(raw, keep) if selected == kept))
            with self.assertRaises(FileExistsError):
                products.export_selection(path, source, keep, path)
            self.assertEqual(_file_record(path), {key: source[key] for key in ("bytes", "sha256")})
            with self.assertRaisesRegex(ValueError, "identidade|Identidade"):
                products.read_keep_mask(root, record, **(binding | {"policy_id": "other"}))
            mask = root / products.MASK_NAME
            mask.write_bytes(mask.read_bytes()[:-1] + b"\xff")
            with self.assertRaisesRegex(ValueError, "hash"):
                products.read_keep_mask(root, record, **binding)
            with self.assertRaisesRegex(ValueError, "preenchimento"):
                products.read_keep_mask(root, record | {"sha256": sha256(mask.read_bytes()).hexdigest()}, **binding)
            with path.open("ab") as stream:
                stream.write(b"altered")
            with self.assertRaisesRegex(ValueError, "alterado"):
                list(products.iter_selected_points(path, source, keep))


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf8")
    return path


def reference(root, path):
    return dict(path=path.relative_to(root).as_posix(), **_file_record(path))


def fixture_08g(root):
    (root / "code").mkdir()
    (root / "paper").mkdir()
    region, context = shapely.box(0, 0, 12, 12), shapely.box(-1, -1, 13, 13)
    refs, vertices = [], []
    for i in range(1, 6):
        for j, (x, y) in enumerate(shapely.box(i, 2, i + .7, 4).exterior.coords[:-1], 1):
            common = dict(building_id=f"E{i:02}", vertex_id=f"V{j:02}")
            refs.append(dict(**common, adjusted_x_m=x, adjusted_y_m=y, adjusted_z_m=1., reference_valid=True))
            vertices.append(dict(**common, ordem=j, image="I_1", col_obs=2., row_obs=3.,
                                 observacoes="", ativo=True, contorno_concluido=True))
    for name, table in ((filtering.BUILDING_REFERENCES, refs), (filtering.BUILDING_VERTICES, vertices)):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(table).to_csv(path, index=False)
    preparation = write_json(root / "data/preparation.json", dict(input_sha256={
        name: _file_record(root / name)["sha256"] for name in (filtering.BUILDING_REFERENCES, filtering.BUILDING_VERTICES)
    }))
    original_policy = {"policy": "native"}
    original_policy_id = identity(original_policy)
    policy_path = write_json(root / "data" / (original_policy_id + ".json"), original_policy)
    publications, status, inventory, cloud_records, cover, heights = {}, [], [], [], [], []
    x, y = np.meshgrid(1. + np.arange(22) * .35, 1. + np.arange(13) * .4)
    for i, name in enumerate(filtering.EXPECTED, 1):
        n_views = 2 if i < 3 else 3
        images = [f"I_{j}" for j in range(n_views)]
        cfg = dict(experiment_id=name, configuration_id=f"K{i:02}", images=images, source_selection_status="provisional")
        xyz = np.vstack((np.column_stack((x.ravel(), y.ravel(), .2 * x.ravel() + .08 * y.ravel() + i)),
                         [[14, 12.5, 60 + i], [15, 13, -30 - i]])).astype("float32")
        directories = {stage: root / "data/fixture" / name / stage for stage in ("sparse", "conversion", "native", "dense")}
        cloud = directories["native"] / "scene_dense.ply"
        write_cloud(cloud, xyz, n_views)
        products_map = {cloud.name: _file_record(cloud)}
        ids = {stage: uuid4().hex for stage in directories}
        sparse = dict(configuration=cfg, execution_id=ids["sparse"], review_id=identity([name, "sparse"]))
        sparse_path = write_json(directories["sparse"] / "sparse.json", sparse)
        sparse_decision = save_decision(sparse_path, sparse, "sparse", "approved", "Referência sintética.")
        sparse_ref = reference(root, sparse_path)
        conversion = dict(configuration=cfg, execution_id=ids["conversion"], upstream=dict(
            sparse_manifest_sha256=sparse_ref["sha256"], approved_review_id=sparse["review_id"],
        ))
        conversion_path = write_json(directories["conversion"] / "conversion.json", conversion)
        conversion_ref = reference(root, conversion_path)
        native = dict(configuration=cfg, execution_id=ids["native"], products=products_map,
                      iop_fixed=True, eop_fixed=True, world_coordinates_unit="metre", coordinate_normalization=False,
                      upstream=dict(sparse=dict(manifest_sha256=sparse_ref["sha256"]),
                                    conversion=dict(manifest_sha256=conversion_ref["sha256"])))
        native_path = write_json(directories["native"] / "processing.json", native)
        native_ref = reference(root, native_path)
        dense = dict(configuration=cfg, execution_id=ids["native"], analysis_id=ids["dense"],
                     processing_manifest_sha256=native_ref["sha256"], statistics=dict(dense_points=len(xyz)),
                     native_products=products_map, review_id=identity([name, "dense"]))
        dense_path = write_json(directories["dense"] / "dense.json", dense)
        dense_decision = save_decision(dense_path, dense, "dense", "approved", "Referência sintética.")
        publications[name] = dict(sparse=sparse_ref, conversion=conversion_ref, native=native_ref,
                                  dense=reference(root, dense_path), sparse_visual=reference(root, sparse_decision),
                                  dense_visual=reference(root, dense_decision))
        status.append(dict(experiment_id=name, experiment_completed=True, common_policy_verified=True,
                           dense_visually_approved=True, camera_geometry_preserved=True, adopted_08f=False,
                           sparse_id=ids["sparse"], conversion_id=ids["conversion"], dense_id=ids["native"],
                           analysis_id=ids["dense"], dense_review_id=dense["review_id"], dense_visual_status="approved"))
        inventory.append(dict(experiment_id=name, configuration_id=cfg["configuration_id"], images=" ".join(images),
                              n_images=n_views, selection_status="provisional"))
        cloud_records.append(dict(experiment_id=name, stage="native", **reference(root, cloud)))
        cover.append(dict(experiment_id=name, region="main", density_per_m2=x.size / region.area))
        heights.append(dict(experiment_id=name, z_p05_m=float(np.percentile(xyz[:, 2], 5)),
                            z_p95_m=float(np.percentile(xyz[:, 2], 95))))

    execution_id = uuid4().hex
    directory = root / EXPERIMENTS / execution_id
    directory.mkdir(parents=True)
    for name, table in (("experiment_inventory", inventory), ("product_inventory", cloud_records),
                        ("coverage_summary", cover), ("dense_summary", heights)):
        pd.DataFrame(table).to_csv(directory / f"08g_{name}.csv", index=False)
    request = dict(planning_sources={"08c_preparation_manifest.json": reference(root, preparation)},
                   publications=publications, policy_sources={"production": reference(root, policy_path)},
                   cell_metres=1., grid_origin_m=[0., 0.], status=status)
    readiness = dict(inputs_ready_for_08h=True, expected_experiments=8, completed_experiments=8,
                     completed_ids=list(filtering.EXPECTED), failed_experiments=0, pending_experiments=0,
                     all_cameras_preserved=True, all_experiments_independent=True, common_production_policy_verified=True)
    record = dict(schema=1, execution_id=execution_id, run_path=directory.relative_to(root).as_posix(),
                  request_id=identity(request), request=request, products=_products(directory),
                  readiness=readiness, resolution_policy=dict(policy_id=original_policy_id),
                  spatial_support=dict(main_wkt=region.wkt, context_wkt=context.wkt, grid_origin_m=[0., 0.], cell_metres=1.))
    return write_json(directory / MANIFEST, record)


class FilteringIntegrationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="08h-synthetic-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.upstream = fixture_08g(self.root)
        self.settings = filtering.FilteringSettings(1, 43, reserve_ram_gib=0., reserve_disk_gib=0., sample_size=80)

    def test_plan_reads_complete_08g_and_blocks_changed_source_without_starting_queries(self):
        with patch.object(neighbors, "neighbor_statistics") as queries:
            plan = filtering.plan_filtering(self.root, settings=self.settings)
            self.assertEqual(tuple(plan.sources), filtering.EXPECTED)
            self.assertFalse(plan.base.exists())
            budget = filtering.resource_plan(plan).set_index("experiment_id")
            self.assertEqual(budget.at["C01", "mask_bytes"], (plan.sources["C01"]["point_count"] + 7) // 8)
            source = self.root / plan.sources["C01"]["path"]
            with source.open("ab") as stream:
                stream.write(b"change")
            with self.assertRaisesRegex(ValueError, "ausente ou alterado"):
                filtering.plan_filtering(self.root, settings=self.settings)
            queries.assert_not_called()

    def test_plan_blocks_incomplete_or_non_independent_publication(self):
        manifest = json.loads(self.upstream.read_bytes())
        manifest["readiness"]["all_experiments_independent"] = False
        write_json(self.upstream, manifest)
        with self.assertRaisesRegex(ValueError, "completa"):
            filtering.plan_filtering(self.root, settings=self.settings)

    def test_resource_shortage_stops_before_neighbor_queries(self):
        plan = filtering.plan_filtering(self.root, settings=self.settings)
        with (patch.object(filtering.dense, "resource_snapshot", return_value={
            "ram_available_bytes": 0, "disk_free_bytes": 10 * 2**30,
        }), patch.object(neighbors, "neighbor_statistics") as queries):
            pilot = filtering.run_pilot(plan, progress=None)
            self.assertEqual(pilot.manifest["result"]["completed"], [])
            self.assertEqual(pilot.table("failures").experiment_id.tolist(), ["C01"])
            queries.assert_not_called()

    def test_corrupt_checkpoint_is_rebuilt_and_new_neighbor_order_gets_its_own_checkpoint(self):
        plan = filtering.plan_filtering(self.root, settings=self.settings)
        source = plan.sources["C01"]
        native = filtering.read_dense_ply(self.root / source["path"], source["n_images"])
        standard = neighbors.NeighborSpec()
        extended = neighbors.NeighborSpec((3, 4, 5, 10), (16, 32))
        with patch.object(neighbors, "neighbor_statistics", wraps=neighbors.neighbor_statistics) as queries:
            first = filtering._neighborhood(plan, source, standard, lambda: native)
            again = filtering._neighborhood(plan, source, standard, lambda: native)
            self.assertTrue(again.reused)
            self.assertEqual(queries.call_count, 1)
            column = first.directory / "distance_neighbor_03.npy"
            initial = _file_record(column)
            with column.open("ab") as stream:
                stream.write(b"interrupted")
            rebuilt = filtering._neighborhood(plan, source, standard, lambda: native)
            self.assertEqual(first.id, rebuilt.id)
            self.assertEqual(_file_record(column), initial)
            other = filtering._neighborhood(plan, source, extended, lambda: native)
            self.assertNotEqual(other.id, rebuilt.id)
            self.assertEqual(queries.call_count, 3)
            self.assertTrue((other.directory / "distance_neighbor_04.npy").is_file())

    def test_pilot_review_production_resume_and_publication(self):
        def small_figure(fig, directory, name):
            for ext in ("pdf", "png"):
                fig.savefig(directory / f"{name}.{ext}", dpi=55)

        plan = filtering.plan_filtering(self.root, settings=self.settings)
        original_sha = {name: _file_record(self.root / src["path"]) for name, src in plan.sources.items()}
        first_rules = filtering.candidate_rules((.60,), (3,), (4,), (3.,), (5.,))
        rule = first_rules[0]
        with patch.object(visualizacao_filtragem, "save_figure_pair", side_effect=small_figure):
            pilot = filtering.run_pilot(plan, first_rules, progress=None)
            self.assertEqual(pilot.manifest["result"]["completed"], list(filtering.PILOT_EXPERIMENTS),
                             pilot.table("failures").to_string())
            self.assertIn("provisional", set(plan.inventory().selection_status))
            self.assertEqual(len(pilot.table("filter_candidates")), 9)
            with patch.object(neighbors, "neighbor_statistics", side_effect=AssertionError("reconsulta indevida")):
                again = filtering.run_pilot(plan, first_rules, progress=None)
                self.assertEqual(pilot.id, again.id)
                changed_rules = filtering.candidate_rules((.60,), (5,), (4,), (2.,), (7.,))
                subset = filtering.run_pilot(plan, changed_rules, experiments_requested=("C01",), progress=None)
                self.assertNotEqual(pilot.id, subset.id)
                self.assertTrue(subset.table("resource_summary").neighbor_reused.item())
            review = filtering.pilot_candidate_review(plan, pilot, rule)
            self.assertEqual(len(review.figures), 9)
            with self.assertRaisesRegex(ValueError, "divergem"):
                filtering.select_filtering_policy(plan, review, filtering.FilteringPolicy(rule, "a" * 64, "Sintético."))
            policy = filtering.select_filtering_policy(
                plan, review, filtering.FilteringPolicy(rule, review.review_id, "Controle sintético de bordas e pontos isolados."),
            )
            policy_id = policy["policy_id"]
            with self.assertRaises(FileNotFoundError):
                filtering.run_production(plan, "f" * 64, progress=None)
            first = filtering.run_production(plan, policy_id, experiments_requested=("C01", "C08"), progress=None)
            self.assertEqual(first.experiment_id.tolist(), ["C01", "C08"])
            self.assertIn("mask_sha256", first, first.to_string())
            partial = filtering.consolidate(plan, policy_id)
            self.assertFalse(partial.manifest["result"]["inputs_ready_for_09"])
            with self.assertRaisesRegex(ValueError, "revisadas"):
                filtering.publish_article(plan, partial)
            results = filtering.run_production(plan, policy_id, progress=None)
            self.assertEqual(len(results), 8)
            self.assertEqual(results.iloc[0].execution_id, first.iloc[0].execution_id)
            self.assertEqual(len(set(results.execution_id)), 8)
            queue = filtering.production_reviews(plan, policy_id)
            self.assertEqual(len(queue), 8)
            self.assertEqual(set(item.status for item in queue), {"pending"})
            with self.assertRaisesRegex(ValueError, "vínculo"):
                filtering.record_reviews(plan, policy_id, queue, {
                    "C01": dict(review_id=queue[1].review_id, status="approved", notes="Sintético."),
                })
            decisions = {
                item.experiment: dict(review_id=item.review_id, status="approved_with_limitations",
                                      notes="Controle sintético de perda & cobertura de 99%.")
                for item in queue
            }
            self.assertEqual(len(filtering.record_reviews(plan, policy_id, queue, decisions)), 8)
            exported = filtering.export_filtered_ply(plan, policy_id, "C01", kept=False)
            rejected = list(filtering.iter_filtered_points(plan, policy_id, "C01", kept=False))
            self.assertEqual(products.ply_layout(exported)[0], len(rejected))
            self.assertEqual(rejected[-1][1]["view_indices"], (1, 0))
            with redirect_stdout(StringIO()):
                complete = filtering.consolidate(plan, policy_id)
            self.assertTrue(complete.manifest["result"]["inputs_ready_for_09"])
            published = filtering.publish_article(plan, complete)
            self.assertTrue(any(path.name.startswith("08h_c01_building") for path in published))
            self.assertIn(r"99\%", (self.root / "paper/variables_all.tex").read_text())
            from photogrammetry_lab.catalogo_produtos import ProductCatalog

            catalog = ProductCatalog(self.root)
            self.assertTrue(catalog.refresh()["filtering"]["readiness"]["inputs_ready_for_09"])
            self.assertEqual(list(catalog.iter_filtered_points("C01", kept=False)), rejected)
            filtering.record_reviews(plan, policy_id, queue, {"C01": decisions["C01"] | {"status": "rejected"}})
            with self.assertRaisesRegex(ValueError, "vigente"):
                filtering.publish_article(plan, complete)
            _, readiness, _ = filtering.execution_status(plan, policy_id)
            self.assertFalse(readiness["inputs_ready_for_09"])
            with self.assertRaisesRegex(ValueError, "decisões"):
                catalog.resolve("C01", "filter_mask")
            self.assertFalse(catalog.refresh()["filtering"]["readiness"]["inputs_ready_for_09"])
            self.assertTrue(catalog.resolve("C01", "dense").is_file())
            self.assertFalse((catalog.paths.experiments / "C01/keep.bits").is_symlink())
        self.assertEqual({name: _file_record(self.root / src["path"]) for name, src in plan.sources.items()}, original_sha)


if __name__ == "__main__":
    unittest.main()
