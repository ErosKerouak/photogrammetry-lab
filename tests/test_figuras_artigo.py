"""Exercise editorial figures and publication with a synthetic data package."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib as mpl
import pandas as pd
from PIL import Image
from shapely.geometry import box

from photogrammetry_lab.armazenamento import file_record, json_text, read_json
from photogrammetry_lab.figuras_artigo import (
    ARTICLE_STYLE,
    BLOCK_FIGURE,
    ROOFS_FIGURE,
    crop_bounds,
    draw_block,
    draw_roofs,
    export_article_figures,
    load_block_data,
    load_roof_data,
    mm_to_inches,
    publish_article_figures,
    select_active_vertices,
    select_buildings,
)
from photogrammetry_lab.fotogrametria import CAM, IMAGE_IDS
from photogrammetry_lab.paths import ProjectPaths
from photogrammetry_lab.publicacao import ArticlePublisher

SELECTION = "data/processed/06_selecao_edificacoes"
COVERAGE = "data/processed/05_recobrimentos"
JPEG = "data/raw/i_357.jpg"
CANDIDATES = f"{SELECTION}/edificacoes_candidatas.csv"
APPROVED = "data/results/06_selecao_edificacoes/edificacoes_aprovadas.csv"
VERTICES = f"{SELECTION}/vertices_referencia.csv"
FOOTPRINTS = f"{COVERAGE}/pegadas_wkt.csv"


class FigureTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.paths = ProjectPaths(temporary.name)
        self.ids = [f"E{index:02d}" for index in range(1, 6)]
        self.candidates = pd.DataFrame(
            [
                dict(
                    building_id=key,
                    ref_image="I_357",
                    col_ref_px=100 + i * 145,
                    row_ref_px=150 + i * 80,
                    z_assumido_m=10,
                    x_aprox_m=1350 + i * 20,
                    y_aprox_m=900 + i * 10,
                    inside_triagem=True,
                )
                for i, key in enumerate(self.ids)
            ]
        ).iloc[::-1]
        self.approved = pd.DataFrame(
            [
                dict(
                    building_id=key,
                    approved=True,
                    inside_triagem=True,
                    vertex_count=3,
                    contorno_concluido=True,
                )
                for key in reversed(self.ids)
            ]
        )
        self.vertices = pd.DataFrame(
            [
                dict(
                    building_id=candidate.building_id,
                    vertex_id=vertex,
                    image="I_357",
                    col_obs=candidate.col_ref_px + dx,
                    row_obs=candidate.row_ref_px + dy,
                    observacoes="",
                    ordem=order,
                    ativo=active,
                    contorno_concluido=active,
                )
                for candidate in self.candidates.itertuples()
                for vertex, dx, dy, order, active in (
                    ("V09", -24, 25, 4, True),
                    ("V99", 0, 0, 3, False),
                    ("V01", 29, 21, 2, True),
                    ("V03", 10, -27, 1, True),
                )
            ]
        )
        self.write(CANDIDATES, self.candidates.to_csv(index=False))
        self.write(APPROVED, self.approved.to_csv(index=False))
        self.write(VERTICES, self.vertices.to_csv(index=False))
        self.write(
            f"{SELECTION}/configuracao.json",
            json_text({"reference_image": "I_357", "inspection_z_m": 10}),
        )
        for name in (
            "13-figuras_artigo.ipynb",
            "photogrammetry_lab/figuras_artigo.py",
            "photogrammetry_lab/fotogrametria.py",
        ):
            self.write(f"code/{name}", "Synthetic source record\n")

    def write(self, name, content):
        path = self.paths.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def block_inputs(self):
        centers = pd.DataFrame(
            [
                (photo, 1200 + i * 53, 810 + i * 48, 590)
                for i, photo in enumerate(IMAGE_IDS)
            ],
            columns=["image", "X0", "Y0", "Z0"],
        )
        self.write(
            "data/processed/00_conferencia_dados/eop_conferidos.csv",
            centers.to_csv(index=False),
        )
        common = box(1300, 840, 1500, 1075)
        triage = box(1320, 870, 1480, 1050)
        footprints = pd.DataFrame(
            [
                (photo, 3, box(800 + i * 48, 370 + i * 40, 1550 + i * 55, 1510).wkt)
                for i, photo in enumerate(IMAGE_IDS)
            ],
            columns=["image", "Z_m", "geometry_wkt"],
        )
        self.write(FOOTPRINTS, footprints.to_csv(index=False))
        self.write(f"{COVERAGE}/regiao_comum_zref.wkt", common.wkt)
        self.write(f"{COVERAGE}/zona_triagem_com_margem.wkt", triage.wkt)
        self.write(
            f"{COVERAGE}/configuracao.json",
            json_text(
                {
                    "coordinate_reference": "local XY in meters; CRS unspecified",
                    "z_ref_m": 3,
                    "z_candidate_m": [0, 3, 10, 20],
                    "margin_m": 10,
                    "reference_common_area_m2": common.area,
                    "triage_area_m2": triage.area,
                }
            ),
        )

    def test_approved_buildings_are_joined_by_id(self):
        extra = self.candidates.iloc[[0]].assign(building_id="E99")
        candidate_path = self.write(
            CANDIDATES, pd.concat([self.candidates, extra]).to_csv(index=False)
        )
        buildings = select_buildings(candidate_path, self.paths.path(APPROVED))
        self.assertEqual(buildings.index.tolist(), self.ids)
        self.assertEqual(buildings.loc["E03", "col_ref_px"], 390)
        self.assertEqual(buildings.loc["E05", "vertex_count"], 3)
        self.write(CANDIDATES, self.candidates.iloc[:-1].to_csv(index=False))
        with self.assertRaisesRegex(ValueError, "edificacoes_candidatas.csv.*E01"):
            select_buildings(candidate_path, self.paths.path(APPROVED))

    def test_active_vertices_follow_order_field_and_approval_count(self):
        buildings = select_buildings(
            self.paths.path(CANDIDATES), self.paths.path(APPROVED)
        )
        vertices = select_active_vertices(self.paths.path(VERTICES), buildings)
        self.assertTrue(vertices.ativo.all())
        self.assertEqual(len(vertices), 15)
        self.assertEqual(
            vertices.loc[vertices.building_id.eq("E01"), "vertex_id"].tolist(),
            ["V03", "V01", "V09"],
        )
        buildings.loc["E05", "vertex_count"] = 4
        with self.assertRaisesRegex(
            ValueError, "E05 tem 3 vértices ativos.*registra 4"
        ):
            select_active_vertices(self.paths.path(VERTICES), buildings)

    def test_crop_contains_fractional_points_and_clamps_at_sensor_edges(self):
        bounds = crop_bounds(
            [(1.2, 0.6), (98.5, 78.8)], (100, 80), fraction=0.1, minimum_px=0
        )
        self.assertEqual(bounds, (0, 0, 100, 80))
        bounds = crop_bounds(
            [(15.2, 18.1), (25.6, 20.4)], (100, 80), fraction=0.04, minimum_px=4
        )
        self.assertEqual(bounds, (11, 14, 31, 26))
        with self.assertRaisesRegex(ValueError, "coordenadas"):
            crop_bounds([(float("nan"), 5)], (100, 80), fraction=0, minimum_px=4)
        with self.assertRaisesRegex(ValueError, "margem"):
            crop_bounds([(12, 5)], (100, 80), fraction=0, minimum_px=-1)
        self.assertEqual(mm_to_inches((25.4, 50.8)), (1, 2))

    def test_invalid_footprint_id_and_unavailable_inputs_are_explained(self):
        with self.assertRaisesRegex(FileNotFoundError, r"eop_conferidos\.csv \(00\)"):
            load_block_data(self.paths)
        self.block_inputs()
        self.assertEqual(tuple(load_block_data(self.paths).centers.index), IMAGE_IDS)
        with self.assertRaisesRegex(FileNotFoundError, r"i_357\.jpg.*dados originais"):
            load_roof_data(self.paths)
        path = self.paths.path(FOOTPRINTS)
        path.write_text(
            path.read_text(encoding="utf-8").replace("I_264", "I_999"), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "IDs.*pegadas_wkt.csv"):
            load_block_data(self.paths)

    def test_export_and_local_publication_preserve_the_scientific_inputs_and_macros(
        self,
    ):
        self.block_inputs()
        jpeg = self.paths.path(JPEG)
        jpeg.parent.mkdir(parents=True)
        size = (960, 640)
        with Image.new("RGB", size, "#335c52") as original:
            original.save(jpeg, format="JPEG")

        block_data = load_block_data(self.paths)
        with patch(
            "photogrammetry_lab.figuras_artigo.CAM",
            replace(CAM, width=size[0], height=size[1]),
        ):
            roof_data = load_roof_data(self.paths)
            with mpl.rc_context(ARTICLE_STYLE):
                block = draw_block(block_data, size_mm=(172, 105))
                roofs = draw_roofs(roof_data, size_mm=(172, 124))
        self.assertEqual([axis.get_aspect() for axis in block.figure.axes], [1, 1])
        self.assertEqual(len(roofs.figure.axes), 6)
        detail = roofs.figure.axes[1]
        left, top, right, bottom = roofs.composition["recortes_px"]["b"]
        self.assertSequenceEqual(
            detail.images[0].get_extent(),
            (left - 0.5, right - 0.5, bottom - 0.5, top - 0.5),
        )
        self.assertGreater(detail.get_ylim()[0], detail.get_ylim()[1])
        self.assertEqual(len(detail.lines[-1].get_xdata()), 3)
        self.assertEqual(roof_data.checks["total_vertices_ativos"], 15)
        self.assertEqual(len(roof_data.checks["divergencias_planejamento"]), 5)

        snapshot, manifest = export_article_figures(
            self.paths,
            [block, roofs],
            formats=("pdf", "png"),
            dpi=90,
            style=ARTICLE_STYLE,
        )
        self.assertEqual(
            read_json(snapshot / "manifest.json"), json.loads(json_text(manifest))
        )
        self.assertEqual(set(manifest["figures"]), {BLOCK_FIGURE, ROOFS_FIGURE})
        for entry in manifest["figures"].values():
            self.assertEqual(entry["dimensoes_mm"][0], 172)
            for name, record in entry["produtos"].items():
                self.assertEqual(
                    record["sha256"], file_record(snapshot / name)["sha256"]
                )
        self.assertNotIn("fotografia", manifest["figures"][BLOCK_FIGURE]["entradas"])
        self.assertIn("fotografia", manifest["figures"][ROOFS_FIGURE]["entradas"])

        macro = self.write("paper/variables_all.tex", "Agregado de referência\n")
        snippet = self.write(
            "paper/variables/12c_fixture.tex", "Fragmento de referência\n"
        )
        old = self.write(
            "paper/figures/05-image-footprints.pdf", "Figura de referência\n"
        )
        records = {path: file_record(path) for path in (macro, snippet, old, jpeg)}
        outputs = publish_article_figures(self.paths, snapshot)
        self.assertEqual(len(outputs), 4)
        for output in outputs:
            self.assertEqual(
                file_record(output), file_record(snapshot / "figures" / output.name)
            )

        # Publishing the available block in a run without the JPEG retains the roof receipt.
        publisher = ArticlePublisher(self.paths.root)
        roof_slot = ROOFS_FIGURE.removeprefix("13-data-")
        previous = publisher.current("13", slot=roof_slot)
        block_snapshot, _ = export_article_figures(
            self.paths, [block], formats=("pdf", "png"), dpi=90, style=ARTICLE_STYLE
        )
        self.assertEqual(len(publish_article_figures(self.paths, block_snapshot)), 2)
        self.assertEqual(publisher.current("13", slot=roof_slot), previous)
        self.assertEqual({path: file_record(path) for path in records}, records)
        self.write(FOOTPRINTS, "Alteração de teste\n")
        with self.assertRaisesRegex(ValueError, "Entrada.*pegadas_wkt"):
            publish_article_figures(self.paths, block_snapshot)

    def test_figures_only_rejects_a_macro_candidate(self):
        macro = self.write(
            "candidate/variables/13_value.tex", r"\newcommand{\scalefactor}{2}"
        )
        publisher = ArticlePublisher(self.paths.root)
        candidate = publisher.prepare(
            "13", macro.parents[1], {"variables/13_value.tex": file_record(macro)}
        )
        with self.assertRaisesRegex(ValueError, "apenas arquivos em figures/"):
            publisher.publish(
                candidate, approval_check=lambda: "technically_valid", figures_only=True
            )
        self.assertFalse(self.paths.paper_variables_all.exists())
