"""Generate conventional orthophotos from the official 09C MDTs and original JPEGs."""

import csv
from dataclasses import asdict, dataclass
from functools import cached_property
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import PIL
from PIL import Image
import rasterio
import scipy
import shapely

from . import camera_colmap, fotogrametria, mosaicos, preparacao_imagens
from .armazenamento import file_record, locked_update, read_json
from .catalogo_produtos import EXPERIMENTS, MDT_LINKS, ORTHOPHOTO_LINKS, ProductCatalog, _check_reference
from .etapa_09a import _write_pointer
from .filtragem_nuvens import _artifact, _publish_artifact
from .fotogrametria import CAM, IMAGE_IDS, load_eop, orientation
from .interpolacao_terreno import describe
from .paths import ProjectPaths
from .reconstrucao_densa import monitor_analysis_memory, resource_snapshot
from .reconstrucao_telhados import identity
from .revisao_classificacao import _reference
from .revisao_mdt import _current_review
from .revisao_sfm import APPROVED

STAGE = Path("10_ortofotos")
PILOT_EXPERIMENT = "C01"
MODES = ("plan", "pilot", "review_pilot", "production", "review_production", "check_points", "inspect")
PRODUCTS = ORTHOPHOTO_LINKS
IMAGE_CODES = {name: code for code, name in enumerate(sorted(IMAGE_IDS), start=1)}
EOP_PATH = "data/raw/Pa_exte_trabalho.txt"


@dataclass(frozen=True)
class OrthoSettings:
    resolution: float = 0.05
    origin: tuple = (0.0, 0.0)
    tile_size: int = 512
    geotiff_threads: int = 8

    def __post_init__(self):
        if (not np.isfinite(self.resolution) or self.resolution <= 0
                or len(self.origin) != 2 or not np.isfinite(self.origin).all()
                or type(self.tile_size) is not int or self.tile_size < 1
                or type(self.geotiff_threads) is not int or self.geotiff_threads < 1):
            raise ValueError("Resolução, origem, bloco ou número de threads GeoTIFF inválidos.")


@dataclass(frozen=True)
class OrthoPlan:
    paths: ProjectPaths
    settings: OrthoSettings
    grid: mosaicos.LocalGrid | None
    terrain_grid: mosaicos.LocalGrid | None
    regions: dict
    buildings: dict
    sources: dict
    photos: dict
    exterior: object
    authority: dict
    limitations: dict
    gsd: dict
    dependencies: dict
    pipeline_validated: bool
    issues: tuple

    @property
    def data(self):
        return self.paths.path(self.paths.processed / STAGE)

    @property
    def diagnostics(self):
        return self.paths.diagnostic_stage(STAGE)

    @property
    def inputs_valid(self):
        return set(self.sources) == set(EXPERIMENTS) and self.grid is not None and self.terrain_grid is not None

    @property
    def ready(self):
        return self.inputs_valid and set(self.photos) == set(IMAGE_IDS) and self.pipeline_validated and not self.issues

    def require_ready(self):
        if not self.ready:
            raise ValueError("Entradas da etapa 10 pendentes. " + " | ".join(self.issues))

    @cached_property
    def areas(self):
        return {name: mosaicos.region_pixels(self.grid, polygon) for name, polygon in self.regions.items()}

    def inventory(self):
        return [dict(experiment=name, configuration=source["configuration"]["configuration_id"],
                     images=" ".join(source["configuration"]["images"]),
                     mdt=source["mdt"]["path"], limitation=self.limitations.get(name, ""))
                for name, source in self.sources.items()]

    def resources(self):
        return resource_snapshot(self.paths.root)


def _file_ref(product):
    return {name: product[name] for name in ("path", "bytes", "sha256")}


def terrain_source(entry):
    """Bind one configuration to its cataloged 09C products."""
    products = entry["products"]
    return {name: _file_ref(products[name]) for name in MDT_LINKS} | {
        "mdt_manifest": products["mdt"]["manifest"], "configuration": entry["configuration"],
    }


def _jpeg_metadata(image, camera):
    if image.format != "JPEG" or image.mode != "RGB" or image.size != (camera.width, camera.height):
        raise ValueError("O original deve ser JPEG RGB com as dimensões calibradas do sensor.")
    return dict(format="JPEG", mode="RGB", width=camera.width, height=camera.height,
                exif_orientation=image.getexif().get(274), apply_exif_orientation=False)


def _verified_camera_sources(paths, catalog, photo_records):
    """Audit the 07C composition and 08B/08C camera and JPEG lineage."""
    reconstruction = read_json(_check_reference(paths, catalog["reconstruction"]["manifest"]))
    request = reconstruction["request"]
    refs = request["planning_sources"] | request["policy_sources"]
    selected_ref, setup_ref, prepared_ref = (refs[name] for name in (
        "07c_selected_configurations.csv", "07c_experiment_config.json", "08c_preparation_manifest.json"
    ))
    selected_path = _check_reference(paths, selected_ref)
    setup = read_json(_check_reference(paths, setup_ref))
    prepared = read_json(_check_reference(paths, prepared_ref))
    camera_path = paths.path("data/processed/08_sfm/camera/08b_camera_manifest.json", strict=True)
    camera_ref = _reference(paths, camera_path)
    geometry = read_json(camera_path)
    camera_key = camera_ref["path"]
    if (prepared["input_sha256"][camera_key] != camera_ref["sha256"]
            or prepared["upstream"]["geometry_08b"] != geometry["run_id"]
            or prepared["upstream"]["plan_07c"] != setup["plan_version"]
            or prepared["mode"] != "full" or prepared["validation"]["numerical_projection"] != "passed"
            or prepared["calibration"] != asdict(CAM) or geometry["original_calibration"] != asdict(CAM)
            or geometry["states"]["numerical_validation"] != "passed"
            or geometry["projection_mode"] != "direct" or geometry["rotation_order"] != "R(kappa) @ R(phi) @ R(omega)"
            or geometry["eop_fixed"] is not True or geometry["iop_fixed"] is not True
            or geometry["world_coordinates_unit"] != "metre"):
        raise ValueError("As autoridades 07C, 08B e 08C divergem da calibração e das orientações fixas.")
    eop_path = paths.path(EOP_PATH, strict=True)
    eop = _reference(paths, eop_path)
    if (setup["inputs"]["eop"] != {"path": EOP_PATH, "sha256": eop["sha256"]}
            or geometry["inputs"][EOP_PATH] != eop["sha256"] or prepared["input_sha256"][EOP_PATH] != eop["sha256"]
            or sorted(paths.raw.glob("Pa_exte_trabalho*.txt"))[0] != eop_path):
        raise ValueError("O arquivo de orientações exteriores diverge dos manifestos.")
    exterior = load_eop(paths.raw)
    if not np.isfinite(exterior.to_numpy()).all():
        raise ValueError("Os EOPs originais contêm parâmetros não finitos.")
    records = {row["image"]: row for row in geometry["poses"]}
    if (set(records) != set(IMAGE_IDS) or len(geometry["poses"]) != len(IMAGE_IDS)
            or len({row["image_id"] for row in records.values()}) != len(IMAGE_IDS)):
        raise ValueError("IDs de imagem distintos são necessários na publicação 08B.")
    for name in IMAGE_IDS:
        pose = records[name]
        center, matrix = orientation(exterior, name)
        colmap_pose = camera_colmap.pose_from_orientation(center, matrix)
        recorded_matrix = [[pose[f"r{i}{j}"] for j in range(1, 4)] for i in range(1, 4)]
        recorded_angles = [pose[f"{angle}_rad"] for angle in ("omega", "phi", "kappa")]
        if (not np.allclose(center, [pose[f"{axis}0_m"] for axis in "XYZ"], atol=1e-9, rtol=0)
                or not np.allclose(colmap_pose.rotation, recorded_matrix, atol=1e-12, rtol=0)
                or not np.allclose(exterior.loc[name, ["omega", "phi", "kappa"]].astype(float), recorded_angles,
                                   atol=1e-12, rtol=0)):
            raise ValueError(f"O POE conferido na 08B diverge do original em {name}.")
        filename = pose["source_filename"]
        if Path(filename).name != filename:
            raise ValueError(f"Nome do JPEG original inválido em {name}.")
        path = paths.path(paths.raw / filename, strict=True)
        record = _reference(paths, path)
        if path.is_symlink() or record["sha256"] != prepared["input_sha256"].get(record["path"]):
            raise ValueError(f"O JPEG {name} diverge do hash original registrado na 08C.")
        with preparacao_imagens._open_image(path) as original:
            metadata = _jpeg_metadata(original, CAM)
            original.verify()
        photo_records[name] = dict(file=record, image_id=pose["image_id"], code=IMAGE_CODES[name], **metadata)

    with selected_path.open(newline="", encoding="utf-8") as stream:
        rows = {row["experiment_id"]: row for row in csv.DictReader(stream) if row["shared_with_sfm"] == "True"}
    selected = {item["experiment_id"]: item for item in setup["selected_configurations"] if item["shared_with_sfm"]}
    prepared_configs = {item["experiment_id"]: item for item in prepared["configurations"]}
    if set(rows) != set(selected) or set(rows) != set(prepared_configs) or set(rows) != set(EXPERIMENTS):
        raise ValueError("As oito configurações compartilhadas não coincidem entre 07C e 08C.")
    for name, row in rows.items():
        config = catalog["experiments"][name]["configuration"]
        planned, verified = selected[name], prepared_configs[name]
        images = row["images"].split()
        if (len(images) != len(set(images)) or not set(images) <= set(IMAGE_IDS) or len(images) != int(row["n_images"])
                or (row["configuration_id"], images) != (config["configuration_id"], config["images"])
                or (row["configuration_id"], images) != (planned["configuration_id"], planned["images"])
                or (row["configuration_id"], images) != (verified["configuration_id"], verified["images"])):
            raise ValueError(f"A composição oficial diverge entre 07C, 08C e catálogo em {name}.")
    return exterior, dict(eop=eop, configuration_07c=setup_ref, selection_07c=selected_ref,
                          camera_08b=camera_ref, preparation_08c=prepared_ref)


def read_terrain(paths, source, origin=(0.0, 0.0)):
    """Read the published Float32 terrain and its explicit 09C validity flags."""
    files = {name: _check_reference(paths, source[name]) for name in MDT_LINKS}
    with rasterio.open(files["mdt"]) as raster:
        grid = mosaicos.LocalGrid.from_dataset(raster, origin)
        if raster.count != 1 or raster.dtypes != ("float32",) or raster.nodata is None:
            raise ValueError("A cota aprovada deve ser Float32 de banda única com NoData explícito.")
        z = raster.read(1, masked=True).astype(np.float64).filled(np.nan)
    with rasterio.open(files["mdt_validity"]) as raster:
        if (mosaicos.LocalGrid.from_dataset(raster, origin) != grid
                or not {"valid", "hull", "direct", "main", "context"} <= set(raster.descriptions)):
            raise ValueError("A validade do MDT diverge da grade publicada.")
        flags = dict(zip(raster.descriptions, raster.read(), strict=True))
        if any(not np.isin(flags[key], (0, 1)).all() for key in ("valid", "hull", "direct", "main", "context")):
            raise ValueError("As bandas de validade do MDT precisam conter indicadores binários.")
        flags = {name: values.astype(bool) for name, values in flags.items()}
    if (not np.array_equal(flags["valid"], np.isfinite(z)) or np.any(flags["main"] & ~flags["context"])
            or np.any(flags["valid"] & ~(flags["context"] & flags["hull"]))):
        raise ValueError("A máscara de validade diverge das cotas ou dos domínios da 09C.")
    return grid, z, flags


def _verified_mdt_sources(catalog, status, sources, gsd, settings, exterior):
    """Check the 09C approval snapshot, aliases, file bytes and raster geometry."""
    paths = catalog.paths
    authority = _current_review(paths)
    if authority is None:
        raise ValueError("A revisão consolidada da 09C está indisponível.")
    review, decision, policy, _ = authority
    report = _artifact(_check_reference(paths, review["report"]).parent)
    request = report.manifest["request"]
    if (set(review["decisions"]) != set(EXPERIMENTS) or not set(review["decisions"].values()) <= APPROVED
            or request["stage"] != "09c_interpolation_report" or request["kind"] != "production"
            or request["runs"] != review["runs"] or request["policy_id"] != review["policy_id"]
            or not report.manifest["result"]["independent_check_points_evaluated"]
            or not report.manifest["result"]["building_regions_evaluated"]):
        raise ValueError("A revisão ou a avaliação dos oito MDTs não está completa.")
    record = request["grid"]
    if tuple(record["origin"]) != settings.origin:
        raise ValueError("A origem da ortofoto deve coincidir com a origem do MDT aprovado.")
    grid = mosaicos.LocalGrid(tuple(record["bounds"]), float(record["resolution_metres"]), settings.origin)
    if list(grid.shape) != record["shape"] or list(grid.transform)[:6] != record["transform"] or record["epsg"] is not None:
        raise ValueError("A geometria registrada no manifesto 09C diverge da grade local.")
    regions = {name: shapely.from_wkt(record[f"{name}_wkt"]) for name in ("main", "context")}
    buildings = {name: shapely.from_wkt(wkt) for name, wkt in request["building_wkt"].items()}
    if (not regions["context"].covers(regions["main"]) or len(buildings) != 5
            or any(not polygon.is_valid or polygon.area <= 0 for polygon in (*regions.values(), *buildings.values()))):
        raise ValueError("As regiões publicadas precisam conter os domínios e os cinco contornos válidos.")
    common_masks = None
    for name in EXPERIMENTS:
        entry = status["experiments"][name]
        source = terrain_source(entry)
        manifest = review["runs"][f'{name}/{policy["candidate"]}']
        if source["mdt_manifest"] != manifest:
            raise ValueError(f"O catálogo e a revisão da 09C divergem em {name}.")
        for key in MDT_LINKS:
            item = entry["products"][key]
            path = catalog.resolve(name, key, physical=True)
            if paths.relative(path) != source[key]["path"] or item["manifest"] != manifest or item["decision"] != _reference(paths, decision):
                raise ValueError(f"A autoridade ou o caminho de {key} diverge em {name}.")
        run = _artifact(_check_reference(paths, manifest).parent, verify=False)
        proof = run.manifest["request"]
        if (proof["experiment_id"] != name or proof["grid"] != record or proof["candidate"] != policy["candidate"]
                or not run.manifest["result"]["geotiff_verified"]
                or any(_file_ref(source[key]) != {"path": source[key]["path"], **run.manifest["products"][filename]}
                       or paths.relative(run.directory / filename) != source[key]["path"]
                       for key, filename in MDT_LINKS.items())):
            raise ValueError(f"O manifesto de terreno ou seus GeoTIFFs divergem em {name}.")
        native_grid, z, flags = read_terrain(paths, source, settings.origin)
        with rasterio.open(paths.path(source["mdt_support"]["path"])) as support:
            support_grid = mosaicos.LocalGrid.from_dataset(support, settings.origin)
            if support_grid != grid or support.descriptions != ("distance", "max_edge", "triangle_area"):
                raise ValueError(f"As bandas de suporte do MDT divergem em {name}.")
        masks = [flags["main"], flags["context"]]
        if native_grid != grid or (common_masks is not None and not np.array_equal(common_masks, masks)):
            raise ValueError(f"A grade ou as máscaras regionais do MDT divergem em {name}.")
        common_masks = masks
        values = z[flags["main"] & flags["valid"]]
        if not len(values):
            raise ValueError(f"O MDT de {name} está sem cotas válidas na região principal.")
        median_z = float(np.median(values))
        gsd[name] = {image: dict(median_terrain_z_m=median_z, camera_z_m=float(exterior.at[image, "Z0"]),
                                 gsd_metres=(float(exterior.at[image, "Z0"]) - median_z) * CAM.pixel_mm / CAM.f_mm)
                     for image in source["configuration"]["images"]}
        sources[name] = source
    if len({item["mdt_manifest"]["sha256"] for item in sources.values()}) != len(EXPERIMENTS):
        raise ValueError("Cada configuração requer seu próprio MDT.")
    return grid, regions, buildings, review["limitations"]


def _probe_pipeline():
    """Exercise center interpolation and the original Brown projection before any run."""
    from .fotogrametria import plane_intersection
    from rasterio.io import MemoryFile
    import pandas as pd

    grid = mosaicos.LocalGrid((0., 0., 2., 2.), 1.)
    fine = mosaicos.LocalGrid(grid.bounds, 0.5)
    heights = mosaicos.terrain_heights(np.array([[4., 6.], [3., 5.]]), grid, fine, np.ones(fine.shape, bool), 2)
    if not np.isclose(heights[1, 1], 4.25) or np.isfinite(heights[[0, -1]]).any():
        raise ValueError("A prova de centros do MDT e NoData falhou.")
    eop = pd.DataFrame([[0., 0., 100., 0., 0., 0.]],
                       columns=["X0", "Y0", "Z0", "omega", "phi", "kappa"], index=["synthetic"])
    pixels = np.array([[1., 2.], [CAM.width - 3., CAM.height - 4.]])
    xyz = plane_intersection(eop, "synthetic", *pixels.T, z=0)
    observed, valid, _, _ = mosaicos.project_observed(eop, "synthetic", xyz)
    if not valid.all() or not np.allclose(observed.observed, pixels, rtol=0, atol=1e-7):
        raise ValueError("A prova de colinearidade com distorção falhou.")
    with MemoryFile() as memory, rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with memory.open(driver="GTiff", height=2, width=2, count=3, dtype="uint8", transform=grid.transform,
                         compress="deflate", photometric="RGB") as dst:
            dst.write(np.zeros((3, 2, 2), dtype=np.uint8))
            dst.write_mask(np.array([[255, 0], [0, 255]], dtype=np.uint8))
        with memory.open() as observed:
            if not np.array_equal(observed.dataset_mask(), [[255, 0], [0, 255]]):
                raise ValueError("A prova da máscara interna do GeoTIFF RGB falhou.")


def plan_orthophotos(root=None, settings=OrthoSettings()):
    """Check the approved terrain, image lineage, geometry and runtime capabilities."""
    paths = ProjectPaths(root)
    catalog = ProductCatalog(paths.root)
    sources, photos, gsd, authority, limitations, regions, buildings = {}, {}, {}, {}, {}, {}, {}
    issues, terrain_grid, grid, exterior = [], None, None, None
    try:
        catalog_status = catalog.status()
        exterior, authority = _verified_camera_sources(paths, catalog_status, photos)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        issues.append(f"Fotografias e orientações · {error}")
    if exterior is not None:
        try:
            terrain_grid, regions, buildings, limitations = _verified_mdt_sources(
                catalog, catalog_status, sources, gsd, settings, exterior
            )
            grid = mosaicos.LocalGrid(terrain_grid.bounds, settings.resolution, settings.origin)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            issues.append(f"MDTs da 09C · {error}")
    dependencies = dict(numpy=np.__version__, scipy=scipy.__version__, shapely=shapely.__version__,
                        rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__,
                        pillow=PIL.__version__, jpeg_decoder=Image.core.jpeglib_version)
    validated = False
    try:
        _probe_pipeline()
        validated = True
    except (OSError, ValueError, RuntimeError) as error:
        issues.append(f"Prova de projeção e GeoTIFF · {error}")
    return OrthoPlan(paths, settings, grid, terrain_grid, regions, buildings, sources, photos, exterior, authority,
                     limitations, gsd, dependencies, validated, tuple(issues))


def policy_parameters(plan):
    return dict(
        grid=plan.grid.record(), camera=asdict(CAM), image_codes=IMAGE_CODES, versions=plan.dependencies,
        terrain_interpolation="bilinear in Float64 on approved masked pixel centers",
        radiometric_interpolation="08C bilinear in Float64, rounded to UInt8",
        geometry="fixed original EOPs, direct collinearity, checked inverse Brown distortion",
        mosaic="minimum angle to the local vertical, then lowest global image code",
        validity="positive pixel intersection with context, valid MDT and bilinear sensor support",
        depth_tolerance_metres=mosaicos.HORIZON_TOLERANCE_METRES,
        terrain_grid=plan.terrain_grid.record(), regions={name: polygon.wkt for name, polygon in plan.regions.items()},
        code={Path(module.__file__).name: file_record(Path(module.__file__))["sha256"]
              for module in (mosaicos, fotogrametria, preparacao_imagens, camera_colmap)}
              | {"ortorretificacao.py": file_record(Path(__file__))["sha256"],
                 "interpolacao_terreno.py": file_record(Path(__file__).with_name("interpolacao_terreno.py"))["sha256"]},
    )


def ortho_request(plan, name):
    source = plan.sources[name]
    return dict(
        stage="10_conventional_orthophoto", experiment_id=name, source=source, authority=plan.authority,
        photographs={image: plan.photos[image] for image in source["configuration"]["images"]},
        fixed_eops={image: {key: float(value) for key, value in plan.exterior.loc[image].items()}
                    for image in source["configuration"]["images"]},
        method=policy_parameters(plan),
    )


def _verify_inputs(plan, name):
    catalog = ProductCatalog(plan.paths.root)
    entry = catalog.status()["experiments"][name]
    if terrain_source(entry) != plan.sources[name]:
        raise ValueError(f"O MDT publicado ou a configuração de {name} mudou desde o planejamento.")
    for key in MDT_LINKS:
        catalog.resolve(name, key, physical=True)
    for ref in plan.authority.values():
        _check_reference(plan.paths, ref)
    for image in entry["configuration"]["images"]:
        _check_reference(plan.paths, plan.photos[image]["file"])


def _rgb_layers(rgb):
    return {name: rgb[..., index] for index, name in enumerate(("red", "green", "blue"))}


def area_metrics(regions, valid, terrain):
    """Measure exact polygon areas and counts of pixels intersecting each region."""
    records = {}
    for name, region in regions.items():
        area, coverage = region.area(), region.area(valid)
        records[name] = dict(
            area_m2=area, valid_area_m2=coverage, invalid_area_m2=max(0.0, area - coverage),
            coverage=coverage / area if area else None, total_pixels=int(np.count_nonzero(region.mask)),
            valid_pixels=int(np.count_nonzero(region.mask & valid)),
            invalid_pixels=int(np.count_nonzero(region.mask & ~valid)),
            no_terrain_pixels=int(np.count_nonzero(region.mask & ~terrain)),
            no_projection_pixels=int(np.count_nonzero(region.mask & terrain & ~valid)),
        )
    return records


def _run_science(plan, name, directory, execution_id):
    start = perf_counter()
    settings, grid = plan.settings, plan.grid
    _verify_inputs(plan, name)
    with monitor_analysis_memory() as memory:
        terrain_grid, z, _ = read_terrain(plan.paths, plan.sources[name], settings.origin)
        regions = plan.areas
        fine = mosaicos.terrain_heights(z, terrain_grid, grid, regions["context"].mask, settings.tile_size)
        terrain = np.isfinite(fine)
        terrain_seconds = perf_counter() - start
        rgb = np.zeros((*grid.shape, 3), dtype=np.uint8)
        best = np.full(grid.shape, np.inf)
        source = np.zeros(grid.shape, dtype=np.uint8)
        views = np.zeros(grid.shape, dtype=np.uint8)
        photos = {}
        tags = dict(ORTHOPHOTO_RUN=execution_id, EXPERIMENT=name,
                    MDT_SHA256=plan.sources[name]["mdt"]["sha256"],
                    SOURCE_CODES=json.dumps(IMAGE_CODES, sort_keys=True))
        for image in plan.sources[name]["configuration"]["images"]:
            photo_start = perf_counter()
            record = plan.photos[image]
            path = _check_reference(plan.paths, record["file"])
            with preparacao_imagens._open_image(path) as original:
                _jpeg_metadata(original, CAM)
                decoded = np.asarray(original)
            decode_seconds = perf_counter() - photo_start
            image_rgb, image_angles, counts = mosaicos.rectify_photo(
                decoded, plan.exterior, image, fine, grid, settings.tile_size, camera=CAM
            )
            del decoded
            code = record["code"]
            mosaicos.merge_photo(rgb, best, source, views, image_rgb, image_angles, code)
            valid = np.isfinite(image_angles)
            individual = directory / image / "ortoimagem.tif"
            individual.parent.mkdir()
            mosaicos.write_verified_tiff(individual, grid, _rgb_layers(image_rgb), mask=valid, rgb=True,
                                         threads=settings.geotiff_threads, tags=tags | {"PHOTO": image})
            metrics = area_metrics(regions, valid, terrain)
            for region_name, region in regions.items():
                metrics[region_name]["angles_degrees"] = describe(image_angles[region.mask & valid])
            photos[image] = counts | dict(
                regions=metrics, processing_seconds=perf_counter() - photo_start, decoding_seconds=decode_seconds,
                individual_bytes=individual.stat().st_size, nominal_gsd=plan.gsd[name][image],
            )
            del image_rgb, image_angles
        valid = source > 0
        if not valid.any() or not np.array_equal(valid, views > 0) or not (terrain[valid]).all():
            raise ValueError("O mosaico ficou sem cobertura ou com proveniência incompatível.")
        angle_float32 = np.where(valid, best, mosaicos.ANGLE_NODATA).astype(np.float32)
        max_rounding = float(np.max(np.abs(angle_float32[valid] - best[valid])))
        common = dict(threads=settings.geotiff_threads, tags=tags)
        mosaicos.write_verified_tiff(directory / PRODUCTS["orthophoto"], grid, _rgb_layers(rgb),
                                     mask=valid, rgb=True, **common)
        mosaicos.write_verified_tiff(directory / PRODUCTS["orthophoto_source"], grid, {"photo_code": source},
                                     nodata=0, **common)
        mosaicos.write_verified_tiff(directory / PRODUCTS["orthophoto_angle"], grid, {"view_angle": angle_float32},
                                     nodata=mosaicos.ANGLE_NODATA, units=("degree",), **common)
        mosaicos.write_verified_tiff(directory / PRODUCTS["orthophoto_validity"], grid, {
            key: value.astype(np.uint8) for key, value in zip(
                mosaicos.VALIDITY_BANDS, (valid, terrain, regions["main"].mask, regions["context"].mask), strict=True
            )
        }, **common)
        mosaicos.write_verified_tiff(directory / PRODUCTS["orthophoto_view_count"], grid, {"eligible_photos": views},
                                     **common)
        _verify_inputs(plan, name)
    return dict(
        geotiffs_verified=True, grid_verified=True, photos=photos, mosaic=area_metrics(regions, valid, terrain),
        max_angle_float32_rounding_degrees=max_rounding,
        resources=memory | dict(processing_seconds=perf_counter() - start, terrain_seconds=terrain_seconds,
                                tile_size=settings.tile_size, geotiff_threads=settings.geotiff_threads,
                                tiff_bytes=sum(path.stat().st_size for path in directory.rglob("*.tif"))),
    )


def _run_base(plan, name):
    return plan.data / name


def load_orthophoto(plan, name, *, reference=None):
    """Resolve the exact approved-input execution or an explicit pinned reference."""
    base = _run_base(plan, name)
    if reference is None:
        pointer = base / "current.json"
        if not pointer.is_file():
            return None
        reference = read_json(pointer)
    path = _check_reference(plan.paths, reference)
    if path.parent.parent != base:
        raise ValueError(f"Manifesto de ortofoto fora da configuração {name}.")
    run = _artifact(path.parent)
    if {key: value for key, value in run.manifest["request"].items() if key != "attempt"} != ortho_request(plan, name):
        raise ValueError(f"A ortofoto {name} usa entradas ou política diferentes.")
    return run


def _run_orthophoto(plan, name, rerun):
    request = ortho_request(plan, name)
    base = _run_base(plan, name)
    with locked_update(plan.paths, base / ".update") as update:
        if rerun:
            request["attempt"] = uuid4().hex
        else:
            try:
                existing = load_orthophoto(plan, name)
            except (ValueError, OSError, KeyError, TypeError):
                existing = None
            if existing is not None:
                _verify_inputs(plan, name)
                return existing
        run = _publish_artifact(base, request, lambda directory, execution_id: _run_science(plan, name, directory, execution_id))
        _write_pointer(update, base / "current.json", _reference(plan.paths, run.path))
    return run


def experiments_for(mode, requested=None):
    if mode not in MODES:
        raise ValueError("Selecione um modo documentado da etapa 10.")
    allowed = (PILOT_EXPERIMENT,) if mode in {"pilot", "review_pilot"} else EXPERIMENTS
    names = allowed if requested is None else tuple(requested)
    if not names or len(names) != len(set(names)) or not set(names) <= set(allowed):
        raise ValueError(f"Configurações permitidas em {mode} · {', '.join(allowed)}.")
    return names


def run_orthophotos(plan, mode, *, experiments=None, rerun=False, continue_on_error=True, progress=print):
    """Run C01 as a pilot, or the reviewed policy in the eight official configurations."""
    from .revisao_ortofotos import load_policy

    plan.require_ready()
    names = experiments_for(mode, experiments)
    policy = None
    if mode == "production":
        policy = load_policy(plan)
        if policy is None:
            raise ValueError("Registre a aprovação do piloto C01 antes da produção.")
    elif mode != "pilot":
        raise ValueError("A geração exige modo pilot ou production.")
    runs, failures = {}, {}
    for name in names:
        try:
            if policy and name == PILOT_EXPERIMENT:
                _verify_inputs(plan, name)
                runs[name] = load_orthophoto(plan, name, reference=policy["pilot"])
            else:
                runs[name] = _run_orthophoto(plan, name, rerun)
            if progress:
                progress(f"{name} · {runs[name].id}")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            failures[name] = str(error)
            folder = plan.diagnostics / "logs" / name
            request_id = identity(ortho_request(plan, name))
            with locked_update(plan.paths, folder / ".update") as update:
                _write_pointer(update, folder / f"{request_id}.json", {"failure": str(error)})
            if not continue_on_error:
                raise
            if progress:
                progress(f"{name} · {error}")
    return runs, failures
