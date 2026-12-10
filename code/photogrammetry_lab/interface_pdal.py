"""Run PDAL on structured NumPy records in an isolated environment."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np


XYZ = ("X", "Y", "Z")
DIMENSIONS = (*XYZ, "OriginalIndex", "Classification", "ReturnNumber", "NumberOfReturns")
POINT_DTYPE = np.dtype([(name, "f8") for name in XYZ] + [
    ("OriginalIndex", "u8"), ("Classification", "u1"), ("ReturnNumber", "u1"), ("NumberOfReturns", "u1"),
])
ELM = {"cell": 10.0, "threshold": 1.0, "class": 7}
SMRF = {"cell": 1.0, "slope": 0.15, "window": 18.0, "threshold": 0.50, "scalar": 1.25, "cut": 0.0}
STAGES = ("filters.elm", "filters.smrf")
BLOCK_SIZE = 100_000


def pipeline_stages(elm, smrf):
    stages = [] if elm is None else [{"type": STAGES[0], **elm}]
    stages.append({"type": STAGES[1], **smrf, "returns": "only", "ground_class": 2,
                   "other_class": 1, "only_ground": False})
    if elm is not None:
        stages[-1].update(where="Classification != 7", where_merge="true")
    return stages


def point_records(xyz, indices=None):
    """Adapt photogrammetric XYZ records to PDAL's technical single-return format."""
    points = np.zeros(len(xyz), dtype=POINT_DTYPE)
    for name, values in zip(XYZ, np.asarray(xyz).T, strict=True):
        points[name] = values
    points["OriginalIndex"] = np.arange(len(points)) if indices is None else indices
    points["ReturnNumber"] = points["NumberOfReturns"] = 1
    return points


def restore_classes(points, outputs, allowed):
    """Check every record and scatter the returned classes into input order."""
    original = points["OriginalIndex"]
    if len(original) == 0 or np.any(original[1:] <= original[:-1]):
        raise ValueError("Os índices de entrada precisam ser distintos e crescentes.")
    result = np.full(len(original), 255, dtype=np.uint8)
    cursor, same_order = 0, True
    valid_codes = np.isin(np.arange(256), allowed)
    for output in outputs:
        if not set(DIMENSIONS) <= set(output.dtype.names or ()) or output["OriginalIndex"].dtype.kind != "u":
            raise ValueError("O PDAL perdeu dimensões ou a representação do índice original.")
        for start in range(0, len(output), BLOCK_SIZE):
            group = output[start:start + BLOCK_SIZE]
            indices = group["OriginalIndex"]
            stop = cursor + len(group)
            in_order = np.array_equal(indices, original[cursor:stop])
            same_order &= in_order
            positions = slice(cursor, stop) if in_order else np.searchsorted(original, indices)
            if not in_order and (np.any(positions >= len(original)) or np.unique(positions).size != len(group)
                                 or not np.array_equal(original[positions], indices)):
                raise ValueError("O PDAL devolveu índices desconhecidos ou duplicados.")
            if np.any(result[positions] != 255):
                raise ValueError("O PDAL devolveu índices duplicados em diferentes blocos.")
            if any(not np.array_equal(group[name], points[name][positions])
                   for name in (*XYZ, "ReturnNumber", "NumberOfReturns")):
                raise ValueError("O PDAL alterou coordenadas ou dimensões técnicas de retorno.")
            classes = group["Classification"]
            if classes.dtype != np.uint8 or not valid_codes[classes].all():
                raise ValueError("O PDAL devolveu códigos inesperados ou deixou pontos elegíveis sem classificação.")
            result[positions] = classes
            cursor = stop
    if cursor != len(original) or np.any(result == 255):
        raise ValueError("A quantidade de registros devolvidos pelo PDAL é incompatível.")
    return result, same_order


def _execute(points, stages, allowed):
    import pdal

    pipeline = pdal.Pipeline(json.dumps(stages), arrays=[points])
    if pipeline.execute() != len(points):
        raise ValueError("O pipeline alterou a quantidade de pontos.")
    return restore_classes(points, pipeline.arrays, allowed)


def _versions():
    from importlib.metadata import version

    import pdal

    return dict(pdal=pdal.info.version, build=pdal.info.sha1, python_pdal=version("pdal"),
                python=sys.version.split()[0], numpy=np.__version__)


def _audit():
    executable = shutil.which("pdal") or Path(sys.executable).with_name("pdal")
    options = {}
    for stage in STAGES:
        output = subprocess.check_output([executable, "--options", stage], text=True, timeout=15)
        options[stage] = re.findall(r"^  ([a-z_]+)(?: \[.*\])?$", output, re.MULTILINE)
    example = pipeline_stages(ELM, SMRF)
    for stage in example:
        missing = stage.keys() - {"type", *options[stage["type"]]}
        if missing:
            raise ValueError(f"Opções PDAL indisponíveis em {stage['type']}: {', '.join(sorted(missing))}.")
    x, y = np.meshgrid(np.arange(30) + 0.3, np.arange(30) + 0.3)
    xyz = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 3.0)))
    xyz = np.vstack((xyz, xyz[0], (4.7, 4.7, -7.0)))
    # Exercise a custom unsigned index above 32 bits and two records with identical XYZ.
    points = point_records(xyz, indices=np.arange(len(xyz), dtype=np.uint64) + (1 << 32))
    elm, _ = _execute(points, example[:1], (0, 7))
    combined, order = _execute(points, example, (1, 2, 7))
    eligible = elm != 7
    separated, _ = _execute(points[eligible], pipeline_stages(None, SMRF), (1, 2))
    if (elm[-1] != 7 or (elm == 7).sum() != 1 or not np.array_equal(combined == 7, elm == 7)
            or not np.array_equal(combined[eligible], separated) or not np.all(separated == 2)):
        raise ValueError("A prova sintética de exclusão do ELM e dos retornos únicos falhou.")
    return {"versions": _versions(), "options": options, "pipeline_validated": True,
            "synthetic_probe": {"points": len(points), "elm_points": 1, "ground_points": len(separated),
                                "matches_smrf_without_noise": True, "pdal_output_in_input_order": order}}


@dataclass(frozen=True)
class PdalBackend:
    environment: str | None
    report: dict
    conda: object = None

    @property
    def signature(self):
        return self.report["versions"]

    def classify(self, points_path, output_path, stages):
        return _worker(self.environment, self.conda, ["classify", str(points_path), str(output_path),
                                                      json.dumps(stages), json.dumps(self.signature)], 7200)


def _worker(environment, conda, args, timeout):
    from .sfm_environment import CondaSettings, conda_command, run_command

    command = [str(Path(__file__).resolve()), *args]
    if environment in (None, Path(sys.prefix).name):
        result = run_command([sys.executable, *command], timeout=timeout)
    else:
        result = conda_command(conda or CondaSettings(), ["python", *command], environment=environment,
                               timeout=timeout)
    response = result.json_output()
    if not isinstance(response, dict):
        message = result.stderr.strip() or result.error or result.stdout.strip()
        raise RuntimeError(f"Execução do PDAL em {environment or 'kernel atual'} falhou. {message[-2200:]}")
    return response


def inspect_pdal(environment="pdal-test", conda=None):
    """Verify the actual driver options and execute the small installation probe."""
    return PdalBackend(environment, _worker(environment, conda, ["audit"], 45), conda)


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        print(json.dumps(_audit(), allow_nan=False))
    elif sys.argv[1] == "classify":
        started = perf_counter()
        _, _, input_path, output_path, stages, signature = sys.argv
        if _versions() != json.loads(signature):
            raise ValueError("O ambiente PDAL mudou desde o planejamento.")
        points = np.load(input_path, mmap_mode="r", allow_pickle=False)
        if points.dtype != POINT_DTYPE or np.any(points["Classification"]):
            raise ValueError("A entrada PDAL precisa das dimensões esperadas e da classe inicial 0.")
        stages = json.loads(stages)
        allowed = (1, 2, 7) if stages[0]["type"] == STAGES[0] else (1, 2)
        labels, same_order = _execute(points, stages, allowed)
        np.save(output_path, labels, allow_pickle=False)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(dict(elapsed_seconds=perf_counter() - started,
                              peak_rss_bytes=peak * (1 if sys.platform == "darwin" else 1024),
                              points=len(labels), point_identity_verified=True,
                              pdal_output_in_input_order=same_order), allow_nan=False))
