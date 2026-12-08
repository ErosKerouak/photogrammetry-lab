"""Read binary COLMAP models for the OpenMVS interchange audit."""

from __future__ import annotations

import csv
import json
import struct
import sys
from pathlib import Path

COLMAP_FILES = ("cameras.bin", "images.bin", "points3D.bin")

# COLMAP 4.2.1 WritePoints3DBinary: ID, XYZ, RGB, error, track length,
# followed by (image_t, point2D_t) pairs. PyCOLMAP reads the semantic data.
COUNT = struct.Struct("<Q")
POINT_HEADER = struct.Struct("<Q3d3BdQ")
TRACK_ELEMENT = struct.Struct("<II")


def point_record_positions(path):
    """Yield (ID, start, end) in serialized order, independent of PyCOLMAP's map."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        count_bytes = stream.read(COUNT.size)
        if len(count_bytes) != COUNT.size:
            raise ValueError("Cabeçalho de pontos COLMAP truncado.")
        count, = COUNT.unpack(count_bytes)
        if count > (size - COUNT.size) // POINT_HEADER.size:
            raise ValueError("Contagem binária de pontos COLMAP incompatível com o tamanho do arquivo.")
        for _ in range(count):
            start = stream.tell()
            header = stream.read(POINT_HEADER.size)
            if len(header) != POINT_HEADER.size:
                raise ValueError("Registro binário de ponto COLMAP truncado.")
            point_id, *_, track_length = POINT_HEADER.unpack(header)
            end = stream.tell() + track_length * TRACK_ELEMENT.size
            if end > size:
                raise ValueError("Track binário COLMAP truncado.")
            stream.seek(end)
            yield point_id, start, end
        if stream.tell() != size:
            raise ValueError("Bytes inesperados após o último ponto COLMAP.")


def inspect_model(directory, output):
    import pycolmap
    from pycolmap_probe import read_geometry

    if pycolmap.__version__ != "4.2.1":
        raise RuntimeError(f"PyCOLMAP 4.2.1 esperado, encontrado {pycolmap.__version__}.")
    if not all((directory / name).is_file() for name in COLMAP_FILES):
        raise FileNotFoundError(f"Arquivos COLMAP binários incompletos em {directory}.")
    model = pycolmap.Reconstruction()
    model.read_binary(directory)
    if not model.is_valid() or model.num_images() != model.num_reg_images():
        raise ValueError(f"Modelo COLMAP incoerente ou com imagens sem pose: {directory}")
    geometry = read_geometry(model, directory, {})
    geometry["pycolmap_version"] = pycolmap.__version__
    for row in geometry["images"]:
        frame = model.frames[model.images[row["image_id"]].frame_id]
        row.update(frame_id=frame.frame_id, rig_id=frame.rig_id)

    output.mkdir(parents=True)
    (output / "model.json").write_text(json.dumps(geometry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    order = [i for i, _, _ in point_record_positions(directory / "points3D.bin")]
    if len(set(order)) != len(order) or set(order) != set(model.points3D):
        raise ValueError("IDs físicos de points3D.bin divergentes da leitura PyCOLMAP.")
    observations = 0
    with (output / "points.csv").open("w", encoding="utf-8", newline="") as points, (
        output / "observations.csv"
    ).open("w", encoding="utf-8", newline="") as obs:
        writer, links = csv.writer(points), csv.writer(obs)
        writer.writerow(("point_id", "binary_position", "x_m", "y_m", "z_m", "red", "green", "blue", "error_px"))
        links.writerow(("point_id", "image_id", "point2d_idx", "u_px", "v_px"))
        for position, i in enumerate(order):
            point = model.points3D[i]
            writer.writerow((i, position, *point.xyz, *point.color, point.error))
            visited = set()
            for item in point.track.elements:
                if item.image_id in visited:
                    raise ValueError(f"Vista duplicada no track de {i}.")
                visited.add(item.image_id)
                uv = model.images[item.image_id].point2D(item.point2D_idx)
                if uv.point3D_id != i:
                    raise ValueError(f"Track de {i} inconsistente com a observação.")
                links.writerow((i, item.image_id, item.point2D_idx, *uv.xy))
                observations += 1
            if len(visited) < 2:
                raise ValueError(f"Ponto {i} possui menos de duas vistas.")
    if observations != geometry["num_observations"]:
        raise ValueError("O modelo COLMAP contém associações não recíprocas.")


if __name__ == "__main__":
    inspect_model(Path(sys.argv[1]), Path(sys.argv[2]))
