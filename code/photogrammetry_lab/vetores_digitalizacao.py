"""Write GeoPackage layers with the GDAL already installed alongside Rasterio."""

from contextlib import closing
import csv
from pathlib import Path
import shutil
import sqlite3
from struct import unpack
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd
import shapely
from shapely import LineString, Point

from .propostas_digitalizacao import TASK_KEY, VERTEX_KEY

GPKG = "digitalizacao_ortofotos.gpkg"
LOCAL_CRS_NAME = "Photogrammetry Lab local Cartesian"
LOCAL_CRS = (f'LOCAL_CS["{LOCAL_CRS_NAME}",LOCAL_DATUM["Local origin",0],'
             'UNIT["metre",1],AXIS["X",EAST],AXIS["Y",NORTH]]')
TYPES = {
    "vertices": ("POINT", dict(
        text=(*VERTEX_KEY, "status", "radiometric_image", "proposal_image", "visual_reference_image",
              "candidate_id", "orthophoto_id", "mdt_id", "reviewer", "contour_geometry_status"),
        integer=("vertex_order", "source_code"),
        real=("x_m", "y_m", "col_ortho", "row_ortho", "view_angle_deg", "mdt_z_aux_m", "seam_distance_m",
              "support_distance_m", "support_max_edge_m", "support_triangle_area_m2"),
        boolean=("near_seamline", "near_invalid_coverage", "mdt_elevated_surface_alert"),
    )),
    "arestas": ("LINESTRING", dict(
        text=(*TASK_KEY, "start_vertex_id", "end_vertex_id", "start_image", "end_image", "seam_relation", "source_images"),
        integer=("edge_order", "radiometric_transitions", "tangencies", "endpoint_contacts"),
        real=("start_x_m", "start_y_m", "end_x_m", "end_y_m", "length_m", "azimuth_deg", "seam_overlap_m", "invalid_length_m"),
        boolean=("closure",),
    )),
    "contornos": ("POLYGON", dict(
        text=(*TASK_KEY, "geometry_status", "ring_orientation", "orthophoto_id", "mdt_id", "building_limitation"),
        integer=("expected_vertices", "digitized_vertices", "radiometric_photos", "edges_crossing_seams", "radiometric_transitions"),
        real=("area_m2", "perimeter_m", "interior_seam_length_m"),
        boolean=("affected_by_seams", "mdt_elevated_surface_alert"),
    )),
    "contornos_invalidos": ("MULTILINESTRING", dict(
        text=(*TASK_KEY, "geometry_status", "geometry_reason", "ring_orientation", "orthophoto_id", "mdt_id"),
        integer=("expected_vertices", "digitized_vertices", "duplicate_vertices", "zero_length_edges", "edges_crossing_seams"),
        real=("trajectory_m",), boolean=("complete",),
    )),
    "controle_manual": ("POINT", dict(
        text=(*VERTEX_KEY, "control_status", "final_status", "manual_radiometric_image", "orthophoto_id",
              "manual_reviewer", "manual_timestamp", "first_assistance_at"),
        real=("manual_x_m", "manual_y_m", "manual_view_angle_deg", "manual_seam_distance_m"),
        boolean=("prior_exposure_declared", "exposed_before_or_at_control", "pair_valid"),
    )),
    "discrepancias_controle": ("LINESTRING", dict(
        text=(*VERTEX_KEY, "final_status", "manual_radiometric_image", "final_radiometric_image",
              "orthophoto_id"),
        real=("manual_x_m", "manual_y_m", "final_x_m", "final_y_m", "delta_x_m", "delta_y_m",
              "distance_m", "delta_x_px", "delta_y_px", "distance_px"),
        boolean=("zero_vector", "above_two_pixels"),
    )),
}
_CSV_TYPES = dict(text="String", integer="Integer", real="Real", boolean="Integer(Boolean)")


def _ogr_command():
    in_environment = Path(sys.executable).parent / "ogr2ogr"
    command = str(in_environment) if in_environment.is_file() else shutil.which("ogr2ogr")
    if command is None:
        raise FileNotFoundError("ogr2ogr não está disponível no ambiente photogrammetry.")
    return command


def ogr_version():
    return subprocess.check_output([_ogr_command(), "--version"], text=True).strip()


def vector_features(vertices, edges, contours, control, geometry):
    """Assemble the six layers from the definitive tables and original trajectories."""
    outlines = [(r, *geometry[tuple(r[key] for key in TASK_KEY)]) for r in contours.to_dict("records")]
    pairs = control.loc[control.pair_valid].to_dict("records")
    return {
        "vertices": [(r, Point(r["x_m"], r["y_m"])) for r in vertices.loc[vertices.digitized].to_dict("records")],
        "arestas": [(r, LineString([(r["start_x_m"], r["start_y_m"]), (r["end_x_m"], r["end_y_m"])])
                    if r["length_m"] > 0 else None) for r in edges.loc[edges.available].to_dict("records")],
        "contornos": [(r, polygon) for r, polygon, _ in outlines if r["valid"]],
        "contornos_invalidos": [(r, path) for r, _, path in outlines if not r["valid"]],
        "controle_manual": [(r, Point(r["manual_x_m"], r["manual_y_m"]))
                            for r in control.loc[control.manual_x_m.notna()].to_dict("records")],
        "discrepancias_controle": [
            (r | {"zero_vector": not bool(r["distance_m"])},
             LineString([(r["final_x_m"], r["final_y_m"]), (r["manual_x_m"], r["manual_y_m"])])
             if r["distance_m"] else None)
            for r in pairs
        ],
    }


def _attributes(schema):
    return [(field, kind) for kind, fields in schema.items() for field in fields]


def _value(row, field, kind):
    value = row.get(field)
    if pd.isna(value):
        return None
    if kind in ("boolean", "integer"):
        if kind == "integer" and int(value) != value:
            raise ValueError(f"Valor não inteiro no campo {field}: {value}.")
        return int(value)
    return value


def _write_source(work, name, schema, rows):
    path = work / f"{name}.csv"
    attributes = _attributes(schema)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*(field for field, _ in attributes), "xy_wkt"])
        for row, geom in rows:
            values = [_value(row, field, kind) for field, kind in attributes]
            writer.writerow([*values, shapely.to_wkt(geom, rounding_precision=-1, output_dimension=2) if geom is not None else ""])
    with path.with_suffix(".csvt").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream, quoting=csv.QUOTE_ALL).writerow([*(_CSV_TYPES[kind] for _, kind in attributes), "String"])
    return path


def export_geopackage(path, layers, *, layer_types=TYPES):
    """Export typed local-coordinate features and verify every attribute on readback."""
    command = _ogr_command()
    with TemporaryDirectory(prefix="ogr-", dir=path.parent) as directory:
        work = Path(directory)
        temporary = work / path.name
        for name, (geometry_type, schema) in layer_types.items():
            source = _write_source(work, name, schema, layers[name])
            mode = ["-update"] if temporary.exists() else ["-dsco", "VERSION=1.3"]
            result = subprocess.run(
                [command, "-f", "GPKG", *mode, "-nln", name, "-nlt", geometry_type, "-a_srs", LOCAL_CRS,
                 "-oo", "GEOM_POSSIBLE_NAMES=xy_wkt", "-oo", "KEEP_GEOM_COLUMNS=NO",
                 "-oo", "EMPTY_STRING_AS_NULL=YES", "-lco", "GEOMETRY_NAME=geom", temporary, source],
                capture_output=True, text=True, check=False,
            )
            if result.returncode:
                raise ValueError(f"Falha do GDAL na camada {name}: {result.stderr.strip()}")
        verified = verify_geopackage(temporary, layers, layer_types=layer_types)
        temporary.replace(path)
    return verified


def _read_geometry(blob, srs_id):
    if blob is None:
        return None
    if blob[:3] != b"GP\0" or blob[3] & 0b11110000:
        raise ValueError("Cabeçalho geométrico inválido no GeoPackage.")
    flags = blob[3]
    endianness = "<" if flags & 1 else ">"
    if unpack(endianness + "i", blob[4:8])[0] != srs_id:
        raise ValueError("O referencial da feição diverge da camada do GeoPackage.")
    offset = 8 + (0, 32, 48, 48, 64)[(flags >> 1) & 7]
    return shapely.from_wkb(blob[offset:])


def verify_geopackage(path, layers, *, layer_types=TYPES):
    """Read every geometry and attribute, including empty layers and null vectors."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Falha de integridade SQLite no GeoPackage.")
        definitions = {row[0]: row[1:] for row in db.execute(
            "SELECT table_name, column_name, geometry_type_name, srs_id, z, m FROM gpkg_geometry_columns"
        )}
        if definitions.keys() != layer_types.keys() or len({row[2] for row in definitions.values()}) != 1:
            raise ValueError("Camadas ou referenciais incompatíveis no GeoPackage.")
        srs_id = next(iter(definitions.values()))[2]
        authority, definition = db.execute(
            "SELECT organization, definition FROM gpkg_spatial_ref_sys WHERE srs_id=?", (srs_id,)
        ).fetchone()
        if authority != "NONE" or LOCAL_CRS_NAME not in definition or 'UNIT["metre",1]' not in definition:
            raise ValueError("O GeoPackage precisa usar o referencial cartesiano local em metros.")
        products = {}
        for name, (geometry_type, schema) in layer_types.items():
            if definitions[name] != ("geom", geometry_type, srs_id, 0, 0):
                raise ValueError(f"Tipo geométrico ou dimensionalidade divergente em {name}.")
            attributes = _attributes(schema)
            columns = ", ".join(f'"{field}"' for field, _ in attributes)
            observed = db.execute(f'SELECT "geom", {columns} FROM "{name}" ORDER BY fid').fetchall()
            if len(observed) != len(layers[name]):
                raise ValueError(f"Contagem divergente na camada {name}.")
            for (blob, *values), (row, geometry) in zip(observed, layers[name], strict=True):
                actual = _read_geometry(blob, srs_id)
                if (actual is None) != (geometry is None) or (actual is not None and (
                        actual.geom_type.upper() != geometry_type or not actual.equals_exact(geometry, 0))):
                    raise ValueError(f"Coordenadas ou tipo divergentes na camada {name}.")
                expected = [_value(row, field, kind) for field, kind in attributes]
                if values != expected:
                    missing = [f for (f, _), a, b in zip(attributes, values, expected, strict=True) if a != b]
                    raise ValueError(f"Atributos divergentes na camada {name}: {', '.join(missing)}.")
            products[name] = dict(features=len(observed), geometry=geometry_type,
                                  null_geometries=sum(row[0] is None for row in observed))
    return dict(layers=products, spatial_reference=LOCAL_CRS_NAME, unit="metre", epsg=None)
