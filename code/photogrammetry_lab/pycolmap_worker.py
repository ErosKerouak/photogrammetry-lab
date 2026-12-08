"""Run 08D operations in colmap-test using files and a small JSON request."""

from __future__ import annotations

import csv
import hashlib
import json
import resource
import shutil
import sys
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pycolmap as colmap

from pycolmap_probe import audit_api, camera_record, read_geometry

PAIR = ("image_id1", "image_id2", "index1", "index2")


def write_csv(path, columns, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value.name  # PyCOLMAP enum


def audit(_request):
    report = audit_api()
    methods = (
        colmap.Database.open, colmap.Database.write_camera, colmap.Database.write_rig,
        colmap.Database.write_frame, colmap.Database.write_image, colmap.Database.read_keypoints,
        colmap.Database.read_descriptors, colmap.Database.read_matches,
        colmap.Database.write_two_view_geometry, colmap.extract_features, colmap.match_exhaustive,
        colmap.verify_matches, colmap.triangulate_points, colmap.estimate_triangulation,
        colmap.create_default_bundle_adjuster, colmap.Reconstruction.write_binary,
        colmap.Reconstruction.write_text, colmap.Reconstruction.export_PLY,
    )
    with Path(colmap._core.__file__).open("rb") as stream:
        report["backend_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    report["api"] = {method.__name__: method.__doc__.splitlines()[0] for method in methods}
    report["defaults"] = {
        cls.__name__: cls().todict() for cls in (
            colmap.ImageReaderOptions, colmap.FeatureExtractionOptions, colmap.FeatureMatchingOptions,
            colmap.ExhaustivePairingOptions, colmap.TwoViewGeometryOptions,
            colmap.IncrementalPipelineOptions, colmap.EstimateTriangulationOptions,
        )
    }
    return report


def known_model():
    return colmap.Reconstruction("known_model")


def model_snapshot(model, directory, samples):
    result = read_geometry(model, directory, samples)
    for row in result["images"]:
        frame = model.frames[model.images[row["image_id"]].frame_id]
        row.update(frame_id=frame.frame_id, rig_id=frame.rig_id)
    return result


def database_identity(db, model):
    """Check all identities and exact PINHOLE values through the database API."""
    cameras = {camera.camera_id: camera_record(camera) for camera in db.read_all_cameras()}
    if cameras != {i: camera_record(camera) for i, camera in model.cameras.items()}:
        raise ValueError("As câmeras do banco divergem do modelo conhecido.")
    rigs = {rig.rig_id: rig.ref_sensor_id for rig in db.read_all_rigs()}
    if rigs != {i: rig.ref_sensor_id for i, rig in model.rigs.items()}:
        raise ValueError("Rigs do banco incompatíveis com o modelo conhecido.")
    frames = {frame.frame_id: (frame.rig_id, frame.data_ids) for frame in db.read_all_frames()}
    if frames != {i: (frame.rig_id, frame.data_ids) for i, frame in model.frames.items()}:
        raise ValueError("Frames do banco incompatíveis com o modelo conhecido.")
    images = {im.image_id: (im.name, im.camera_id, im.frame_id) for im in db.read_all_images()}
    if images != {i: (im.name, im.camera_id, im.frame_id) for i, im in model.images.items()}:
        raise ValueError("IDs ou nomes das imagens do banco divergentes do modelo conhecido.")
    return [
        dict(image_id=i, name=name, camera_id=camera, frame_id=frame, rig_id=frames[frame][0])
        for i, (name, camera, frame) in sorted(images.items())
    ]


def prepare(request):
    if Path("database.db").exists():
        raise FileExistsError("Use um diretório de saída vazio para preparar o banco.")
    model = known_model()
    if not model.is_valid() or model.num_points3D() or model.compute_num_observations():
        raise ValueError("O modelo conhecido deve conter somente as câmeras registradas.")
    with closing(colmap.Database.open("database.db")) as db:
        for objects, write in (
            (model.cameras, db.write_camera), (model.rigs, db.write_rig),
            (model.frames, db.write_frame), (model.images, db.write_image),
        ):
            for identifier, obj in sorted(objects.items()):
                if write(obj, True) != identifier:
                    raise ValueError(f"O banco modificou o ID {identifier}.")
        identities = database_identity(db, model)
    model.write_binary("known_model")
    return dict(identities=identities, model=model_snapshot(model, Path("known_model"), request["samples"]))


def extract(request):
    model = known_model()
    options = colmap.FeatureExtractionOptions(
        num_threads=request["threads"], max_image_size=request["max_image_size"], use_gpu=False,
    )
    options.sift.max_num_features = request["max_features"]
    diagnostics, reader_options = [], {}
    for image_id, image in sorted(model.images.items()):
        start = perf_counter()
        camera = model.cameras[image.camera_id]
        width, height = camera.width, camera.height
        if max(width, height) > options.max_image_size:
            raise ValueError(f"{image.name}: aumente max_image_size para manter a resolução nativa.")
        photo = request["photos"][image.name]
        reader = colmap.ImageReaderOptions(camera_model="PINHOLE", existing_camera_id=image.camera_id)
        if not photo["all_valid"]:
            destination = Path("reader_masks") / (image.name + ".png")
            destination.parent.mkdir(exist_ok=True)
            destination.symlink_to(Path(photo["mask"]).resolve())
            reader.mask_path = destination.parent
        reader_options[image.name] = reader.todict()
        colmap.extract_features(
            "database.db", request["images"], image_names=[image.name],
            camera_mode=colmap.CameraMode.AUTO, reader_options=reader,
            extraction_options=options, device=colmap.Device.cpu,
        )
        elapsed = perf_counter() - start
        with closing(colmap.Database.open("database.db")) as db:
            database_identity(db, model)
            if not db.exists_keypoints(image_id) or not db.exists_descriptors(image_id):
                raise ValueError(f"{image.name}: SIFT não gravou os dados no banco.")
            keys = db.read_keypoints(image_id)
            descriptors = db.read_descriptors(image_id)
        if (
            keys.ndim != 2 or keys.shape[1] not in (4, 6) or not np.isfinite(keys).all()
            or descriptors.type != colmap.FeatureExtractorType.SIFT
            or descriptors.data.shape != (len(keys), 128) or descriptors.data.dtype != np.uint8
        ):
            raise ValueError(f"{image.name}: feições ou descritores SIFT inconsistentes.")
        uv = keys[:, :2]
        if not ((uv >= 0) & (uv < (width, height))).all():
            raise ValueError(f"{image.name}: feições fora do recorte.")
        if not photo["all_valid"]:
            bitmap = colmap.Bitmap.read(photo["mask"], as_rgb=False)
            if bitmap is None or (bitmap.width, bitmap.height) != (width, height):
                raise ValueError(f"{image.name}: máscara ilegível ou com dimensões inválidas.")
            u, v = np.floor(uv).astype(int).T
            if not np.all(bitmap.to_array().reshape(height, width)[v, u] == 255):
                raise ValueError(f"{image.name}: feições em pixels inválidos.")
            destination.unlink()
            destination.parent.rmdir()
        # The DB uses the 2x2 affine matrix for SIFT. Its first column gives
        # the scale and orientation for the similarity transforms of this extractor.
        if keys.shape[1] == 6:
            scales = np.hypot(keys[:, 2], keys[:, 4])
            orientations = np.arctan2(keys[:, 4], keys[:, 2])
        else:
            scales, orientations = keys[:, 2:].T
        bins = np.floor(8 * uv / (width, height)).astype(int)
        diagnostics.append(dict(
            image_id=image_id, image=image.name, width_px=width, height_px=height,
            features=len(keys), descriptors=len(descriptors.data), occupied_cells_8x8=len(np.unique(bins, axis=0)),
            scale_median_px=float(np.median(scales)) if len(scales) else None,
            mask="all_valid" if photo["all_valid"] else "applied",
            native_resolution=True, elapsed_seconds=elapsed,
        ))
        write_csv(
            f"keypoints_{image_id}.csv", ("point2d_idx", "u_px", "v_px", "scale_px", "orientation_rad"),
            zip(range(len(keys)), *uv.astype(float).T, scales.astype(float), orientations.astype(float)),
        )
    write_csv("08d_feature_diagnostics.csv", diagnostics[0], (row.values() for row in diagnostics))
    return dict(options=options.todict(), reader_options=reader_options, photos=diagnostics, backend="CPU")


def match(request):
    options = colmap.FeatureMatchingOptions(num_threads=request["threads"], use_gpu=False)
    options.sift.max_ratio = request["max_ratio"]
    options.sift.max_distance = request["max_distance"]
    options.sift.cross_check = True
    pairing = colmap.ExhaustivePairingOptions()
    verification = colmap.TwoViewGeometryOptions(compute_relative_pose=False)
    verification.ransac.random_seed = request["seed"]
    colmap.match_exhaustive(
        "database.db", matching_options=options, pairing_options=pairing,
        verification_options=verification, device=colmap.Device.cpu,
    )
    summary = []
    with closing(colmap.Database.open("database.db")) as db:
        keys = {im.image_id: db.read_keypoints(im.image_id)[:, :2].astype(float) for im in db.read_all_images()}
        with Path("descriptor_matches.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((*PAIR, "u1_px", "v1_px", "u2_px", "v2_px", "ransac_inlier"))
            for a, b in combinations(sorted(keys), 2):
                pairs = db.read_matches(a, b)
                pair_set = set(map(tuple, pairs))
                geometry = db.read_two_view_geometry(a, b)
                inliers = set(map(tuple, geometry.inlier_matches))
                if (
                    len(pair_set) != len(pairs) or not inliers <= pair_set
                    or np.any(pairs >= (len(keys[a]), len(keys[b])))
                ):
                    raise ValueError(f"Correspondências brutas ou inliers inválidos para {a}, {b}.")
                writer.writerows(
                    (a, b, i, j, *keys[a][i], *keys[b][j], int((i, j) in inliers)) for i, j in pairs
                )
                summary.append(dict(
                    image_id1=a, image_id2=b, candidates_before_descriptor_filters=None,
                    descriptor_matches=len(pairs), ransac_inliers=len(inliers),
                    ransac_configuration=geometry.config, E=geometry.E, F=geometry.F, H=geometry.H,
                ))
    return dict(options=options.todict(), pairing=pairing.todict(), verification=verification.todict(), pairs=summary)


def write_verified_geometry(request):
    """Replace only two-view geometries. The descriptor matches remain available."""
    accepted = defaultdict(list)
    with Path("08d_epipolar_diagnostics.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["accepted"] == "1":
                a, b, i, j = (int(row[field]) for field in PAIR)
                accepted[a, b].append((i, j))
    with closing(colmap.Database.open("database.db")) as db:
        raw_count = db.num_matches()
        db.clear_two_view_geometries()
        for pair in request["known_pairs"]:
            a, b = pair["image_id1"], pair["image_id2"]
            matches = np.asarray(accepted.pop((a, b), []), dtype=np.uint32).reshape(-1, 2)
            if not len(matches):
                continue
            if not set(map(tuple, matches)) <= set(map(tuple, db.read_matches(a, b))):
                raise ValueError("O filtro epipolar retornou correspondências fora do banco.")
            geometry = colmap.TwoViewGeometry(
                config=colmap.TwoViewGeometryConfiguration.CALIBRATED.value,
                E=pair["E"], F=pair["F"], inlier_matches=matches,
            )
            db.write_two_view_geometry(a, b, geometry)
            if not np.array_equal(db.read_two_view_geometry(a, b).inlier_matches, matches):
                raise ValueError("Falha ao verificar as correspondências entregues à triangulação.")
        if accepted or db.num_matches() != raw_count:
            raise ValueError("Pares desconhecidos ou alteração nas correspondências brutas.")
        return dict(descriptor_matches=raw_count, geometry_matches=db.num_inlier_matches())


def seed_synthetic_matches(request):
    """Store controlled observations for isolated fixed-pose tests."""
    with closing(colmap.Database.open("database.db")) as db:
        images = sorted(db.read_all_images(), key=lambda image: image.image_id)
        if not 2 <= len(images) <= 6 or any(not image.name.startswith("synthetic_") for image in images):
            raise ValueError("As correspondências de controle exigem de duas a seis imagens sintéticas.")
        counts = {}
        for image in images:
            uv = np.asarray(request["keypoints"][image.name], dtype=np.float32)
            db.write_keypoints(image.image_id, uv)
            counts[image.image_id] = len(uv)
        if "pairs" not in request:
            if len(images) != 2 or len(set(counts.values())) != 1:
                raise ValueError("Informe as correspondências explícitas do controle multivista.")
            indices = np.arange(len(uv), dtype=np.uint32)
            db.write_matches(*counts, np.column_stack((indices, indices)))
        else:
            seen = set()
            for pair in request["pairs"]:
                a, b = pair["image_id1"], pair["image_id2"]
                indices = np.asarray(pair["matches"])
                if (a not in counts or b not in counts or a >= b or (a, b) in seen or indices.ndim != 2
                        or indices.shape[1] != 2 or not np.issubdtype(indices.dtype, np.integer)
                        or np.any(indices < 0) or np.any(indices >= [counts[a], counts[b]])):
                    raise ValueError("Par sintético ou índices de feições inválidos.")
                db.write_matches(a, b, indices.astype(np.uint32))
                seen.add((a, b))
    return dict(observations=sum(counts.values()))


def tracks_from_edges(edges):
    """Build tracks in residual order, declining joins with duplicate views."""
    groups, parents, adjacency = {}, {}, defaultdict(set)
    conflicts = 0
    for left, right in edges:
        for node in (left, right):
            if node not in parents:
                parents[node] = node
                groups[node] = {node[0]: node}
        first, second = parents[left], parents[right]
        if first != second:
            if groups[first].keys() & groups[second].keys():
                conflicts += 1
                continue
            merged = groups.pop(second)
            groups[first].update(merged)
            for member in merged.values():
                parents[member] = first
        adjacency[left].add(right)
        adjacency[right].add(left)
    tracks = [sorted(group.values()) for group in groups.values() if len(group) >= 2]
    return sorted(tracks), adjacency, conflicts


def connected(nodes, adjacency):
    remaining = set(nodes)
    frontier = [remaining.pop()]
    while frontier and remaining:
        neighbors = adjacency[frontier.pop()] & remaining
        remaining.difference_update(neighbors)
        frontier.extend(neighbors)
    return not remaining


def triangulate_tracks(model, keys, edges, request):
    tracks, adjacency, conflicts = tracks_from_edges(edges)
    for i, xy in keys.items():
        model.images[i].points2D = colmap.Point2DList([colmap.Point2D(xy=uv) for uv in xy])
    poses = {i: image.cam_from_world() for i, image in model.images.items()}
    cameras = {i: model.cameras[image.camera_id] for i, image in model.images.items()}
    options = colmap.EstimateTriangulationOptions(
        min_tri_angle=np.deg2rad(request["min_angle_deg"]),
        residual_type=colmap.TriangulationResidualType.REPROJECTION_ERROR,
    )
    options.ransac.max_error = request["max_reprojection_px"]
    options.ransac.random_seed = request["seed"]
    rejected = Counter()
    for track in tracks:
        estimate = colmap.estimate_triangulation(
            np.array([keys[i][j] for i, j in track]), [poses[i] for i, _ in track],
            [cameras[i] for i, _ in track], options,
        )
        if estimate is None or not np.isfinite(estimate["xyz"]).all():
            rejected["no_geometric_solution"] += 1
            continue
        inliers = [node for node, good in zip(track, estimate["inliers"], strict=True) if good]
        if len(inliers) < 2 or not connected(inliers, adjacency):
            rejected["disconnected_or_short"] += 1
            continue
        model.add_point3D(estimate["xyz"], colmap.Track([colmap.TrackElement(*node) for node in inliers]))

    ba_options = colmap.BundleAdjustmentOptions(
        refine_focal_length=False, refine_principal_point=False, refine_extra_params=False,
        refine_rig_from_world=False, refine_sensor_from_rig=False, refine_points3D=True,
    )
    ba_options.ceres.use_gpu = False
    ba_options.ceres.solver_options.num_threads = request["threads"]
    config = colmap.BundleAdjustmentConfig()
    for i in sorted(model.images):
        config.add_image(i)
    for i in sorted(model.cameras):
        config.set_constant_cam_intrinsics(i)
    for i in sorted(model.frames):
        config.set_constant_rig_from_world_pose(i)
    for rig in model.rigs.values():
        for sensor in rig.non_ref_sensors:
            config.set_constant_sensor_from_rig_pose(sensor)
    solver = None
    if model.num_points3D():
        result = colmap.create_default_bundle_adjuster(ba_options, config, model).solve()
        summary = result.ceres_summary
        solver = dict(
            termination=result.termination_type.name, num_residuals=result.num_residuals,
            num_parameters_reduced=summary.num_parameters_reduced, threads_used=summary.num_threads_used,
            iterations=summary.num_successful_steps + summary.num_unsuccessful_steps,
        )
        if "FAILURE" in solver["termination"] or summary.num_parameters_reduced != 3 * model.num_points3D():
            raise ValueError(f"Ajustamento exclusivo de XYZ não confirmado: {solver}")

    for point_id in sorted(model.points3D):
        point = model.points3D[point_id]
        observations = [(e.image_id, e.point2D_idx) for e in point.track.elements]
        for i, j in observations:
            q = poses[i] * point.xyz
            uv = cameras[i].img_from_cam(q) if np.isfinite(q).all() and q[2] > 1e-12 else None
            if uv is None or not np.linalg.norm(uv - keys[i][j]) <= request["max_reprojection_px"]:
                model.delete_point3D(point_id)
                rejected["reprojection_or_depth_after_refinement"] += 1
                break
        else:
            if not any(
                colmap.calculate_triangulation_angle(poses[a].inverse().translation,
                                                    poses[b].inverse().translation, point.xyz) >= options.min_tri_angle
                for (a, _), (b, _) in combinations(observations, 2)
            ):
                model.delete_point3D(point_id)
                rejected["angle_after_refinement"] += 1
    model.update_point_3d_errors()
    model.extract_colors_for_all_images(request["images"], num_threads=request["threads"])
    return dict(
        options=options.todict(), bundle_adjustment=ba_options.todict(), solver=solver,
        verified_tracks=len(tracks), conflicting_edges=conflicts, rejected=dict(rejected),
    )


def model_tracks(model):
    return {
        point_id: sorted((e.image_id, e.point2D_idx) for e in point.track.elements)
        for point_id, point in model.points3D.items()
    }


def export_model(model, samples, keys, edges):
    binary, plain, cloud = (Path(name) for name in ("sparse_model", "sparse_text", "pointcloud"))
    for path in (binary, plain, cloud):
        path.mkdir(exist_ok=True)
    model.write_binary(binary)
    model.write_text(plain)
    model.export_PLY(cloud / "sparse.ply")
    reload = colmap.Reconstruction(binary)
    text_model = colmap.Reconstruction(plain)
    tracks = model_tracks(reload)
    if not (
        reload.is_valid() and text_model.is_valid() and model_tracks(model) == tracks == model_tracks(text_model)
    ):
        raise ValueError("Modelo ou tracks inconsistentes após a exportação.")

    adjacency = defaultdict(set)
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    observations = []
    for point_id, track in sorted(tracks.items()):
        if len({i for i, _ in track}) != len(track) or len(track) < 2 or not connected(track, adjacency):
            raise ValueError(f"Track {point_id} inconsistente com as correspondências verificadas.")
        for i, j in track:
            point2d = reload.images[i].point2D(j)
            if point2d.point3D_id != point_id or not np.array_equal(point2d.xy, keys[i][j]):
                raise ValueError(f"Observação {i}/{j} divergente do banco ou do track {point_id}.")
            observations.append((point_id, i, j, *point2d.xy))
        original, reloaded = model.points3D[point_id], reload.points3D[point_id]
        if not (np.array_equal(reloaded.xyz, original.xyz) and np.array_equal(reloaded.color, original.color)):
            raise ValueError(f"Coordenadas do ponto {point_id} alteradas na releitura binária.")
    if len(observations) != reload.compute_num_observations():
        raise ValueError("Associações ponto-imagem incompletas na releitura.")
    write_csv(
        "08d_sparse_points.csv", ("point_id", "x_m", "y_m", "z_m", "red", "green", "blue", "colmap_mean_error_px"),
        ((i, *p.xyz, *p.color, p.error) for i, p in sorted(reload.points3D.items())),
    )
    write_csv("observations.csv", ("point_id", "image_id", "point2d_idx", "u_px", "v_px"), observations)
    return {
        "output": model_snapshot(model, binary, samples),
        "binary": model_snapshot(reload, binary, samples),
        "text": model_snapshot(text_model, plain, samples),
    }


def triangulate(request):
    model = known_model()
    snapshots = dict(input=model_snapshot(model, Path("known_model"), request["samples"]))
    with closing(colmap.Database.open("database.db")) as db:
        database_identity(db, model)
        keys = {i: db.read_keypoints(i)[:, :2].astype(float) for i in model.images}
        accepted = {
            ((a, int(i)), (b, int(j))) for a, b in combinations(sorted(keys), 2)
            for i, j in db.read_two_view_geometry(a, b).inlier_matches
        }
    matches = []
    with Path("08d_epipolar_diagnostics.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["accepted"] == "1":
                a, b, i, j = (int(row[field]) for field in PAIR)
                matches.append((float(row["sampson_px"]), (a, i), (b, j)))
    edges = [(a, b) for _, a, b in sorted(matches)]
    if len(edges) != len(accepted) or set(edges) != accepted:
        raise ValueError("O banco de triangulação diverge das correspondências aprovadas pelos POEs.")
    opt = colmap.IncrementalPipelineOptions(
        num_threads=request["threads"], random_seed=request["seed"],
        fix_existing_frames=True, constant_cameras=set(model.cameras), constant_rigs=set(model.rigs),
        ba_refine_focal_length=False, ba_refine_principal_point=False, ba_refine_extra_params=False,
        ba_refine_sensor_from_rig=False, ba_use_gpu=False, min_num_matches=1,
    )
    opt.triangulation.ignore_two_view_tracks = False
    opt.triangulation.min_angle = request["min_angle_deg"]
    opt.mapper.filter_min_tri_angle = request["min_angle_deg"]
    opt.mapper.filter_max_reproj_error = request["max_reprojection_px"]
    min_ratio, max_ratio, max_extra = opt.min_focal_length_ratio, opt.max_focal_length_ratio, opt.max_extra_param
    checks = []
    for i, camera in sorted(model.cameras.items()):
        ratio = camera.params[:2] / max(camera.width, camera.height)
        cx, cy = camera.params[2:]
        checks.append(dict(
            camera_id=i, focal_ratios=ratio, focal_ratios_accepted=bool(np.all((ratio >= min_ratio) & (ratio <= max_ratio))),
            principal_point_outside=bool(not (0 <= cx <= camera.width and 0 <= cy <= camera.height)),
            bogus=bool(camera.has_bogus_params(min_ratio, max_ratio, max_extra)),
        ))
        if not camera.verify_params() or not checks[-1]["focal_ratios_accepted"]:
            raise ValueError(f"Câmera PINHOLE fora dos limites numéricos adotados: {checks[-1]}")
    external_principal_point = any(row["principal_point_outside"] for row in checks)
    if any(row["bogus"] != row["principal_point_outside"] for row in checks):
        raise ValueError("A heurística de validade retornou uma rejeição diferente do ponto principal externo.")
    force_native = request.get("diagnose_native_rejection", False)
    if force_native or not external_principal_point:
        path = Path("sparse_model")
        path.mkdir()
        model = colmap.triangulate_points(
            model, "database.db", request["images"], path, clear_points=True, options=opt, refine_intrinsics=False,
        )
        report = dict(method="triangulate_points", options=opt.todict(), refine_intrinsics=False)
    else:
        report = dict(method="estimate_triangulation", **triangulate_tracks(model, keys, edges, request))
    snapshots.update(export_model(model, request["samples"], keys, edges))
    return dict(
        **report, camera_heuristics=checks, model=snapshots, cuda=colmap.has_cuda,
        focal_ratio_limits=[min_ratio, max_ratio], max_extra_param=max_extra,
    )


def main():
    start = perf_counter()
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    action = request["action"]
    if colmap.__version__ != "4.2.1":
        raise RuntimeError(f"Este protocolo foi verificado com PyCOLMAP 4.2.1. Encontrado {colmap.__version__}.")
    if "parent_db" in request:
        shutil.copyfile(request["parent_db"], "database.db")
    call = {
        "audit": audit, "prepare": prepare, "features": extract, "matches": match,
        "verify": write_verified_geometry, "triangulate": triangulate, "synthetic_matches": seed_synthetic_matches,
    }[action]
    result = call(request)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["resources"] = dict(
        python_worker_seconds=perf_counter() - start,
        worker_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
    )
    Path(request["response"]).write_text(
        json.dumps({"status": "passed", **result}, default=json_value, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
