"""Packed keep masks and lossless record access for native OpenMVS PLY files."""

from contextlib import contextmanager
from hashlib import sha256
from mmap import ACCESS_READ, mmap
from pathlib import Path
import re
from struct import Struct
from tempfile import NamedTemporaryFile

import numpy as np

from .analise_densa import _ply_header
from .reconstrucao_sfm import _file_record

_CODES = {"u1": "B", "<u4": "I", "<i4": "i", "<f4": "f", "<f8": "d"}
_VERTEX_LINE = re.compile(rb"(?m)^(element vertex )\d+(\r?)$")
MASK_NAME = "keep.bits"


def ply_layout(path):
    with Path(path).open("rb") as stream:
        count, fields = _ply_header(stream)
    return count, {name: list(field) if isinstance(field, tuple) else field for name, field in fields.items()}


def write_keep_mask(directory, keep, *, source, policy_id, execution_id):
    if keep.ndim != 1 or keep.dtype != np.bool_ or len(keep) != source["point_count"]:
        raise ValueError("A máscara deve ter um booleano por registro PLY.")
    encoded = np.packbits(keep, bitorder="little").tobytes()
    (directory / MASK_NAME).write_bytes(encoded)
    return dict(schema=1, path=MASK_NAME, meaning="true_kept_false_rejected", bitorder="little",
                point_count=len(keep), valid_bits=len(keep), kept=int(keep.sum()),
                source_sha256=source["sha256"], policy_id=policy_id, execution_id=execution_id,
                bytes=len(encoded), sha256=sha256(encoded).hexdigest())


def read_keep_mask(directory, record, *, source, policy_id, execution_id):
    expected = dict(schema=1, path=MASK_NAME, meaning="true_kept_false_rejected", bitorder="little",
                    point_count=source["point_count"], valid_bits=source["point_count"],
                    source_sha256=source["sha256"], policy_id=policy_id, execution_id=execution_id)
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("Identidade da máscara incompatível com a nuvem ou com a política.")
    path = directory / MASK_NAME
    if path.is_symlink():
        raise ValueError("A máscara precisa ser um arquivo regular.")
    raw = path.read_bytes()
    count = record["valid_bits"]
    if len(raw) != record["bytes"] or len(raw) != (count + 7) // 8 or sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Comprimento ou hash divergente da máscara.")
    if count % 8 and raw[-1] >> (count % 8):
        raise ValueError("Os bits de preenchimento da máscara devem ser zero.")
    keep = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=count, bitorder="little").view(np.bool_)
    if int(keep.sum()) != record["kept"]:
        raise ValueError("Contagem divergente de pontos mantidos.")
    return keep


def check_source(path, source):
    """Recheck the immutable bytes and header before returning records."""
    if path.is_symlink() or _file_record(path) != {key: source[key] for key in ("bytes", "sha256")}:
        raise ValueError(f"PLY de origem ausente ou alterado. {path}")
    if ply_layout(path) != (source["point_count"], source["fields"]):
        raise ValueError(f"Cabeçalho PLY incompatível com a publicação. {path}")


def _descriptor(fields, length):
    code = "<"
    slots, cursor = {}, 0
    for name, field in fields.items():
        if isinstance(field, tuple):
            code += f"B{length}{_CODES[field[1]]}"
            slots[name] = slice(cursor + 1, cursor + 1 + length)
            cursor += length + 1
        else:
            code += _CODES[field]
            slots[name] = cursor
            cursor += 1
    return Struct(code), slots


@contextmanager
def _records(path, nominal_views):
    # _ply_header checks that this is a little-endian, vertex-only PLY.
    with Path(path).open("rb") as stream:
        count, fields = _ply_header(stream)
        offset = stream.tell()
        prefix = 0
        for field in fields.values():
            if isinstance(field, tuple):
                break
            prefix += np.dtype(field).itemsize
        has_list = any(isinstance(field, tuple) for field in fields.values())
        descriptors = [_descriptor(fields, n) for n in range(nominal_views + 1 if has_list else 1)]
        with mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
            def records():
                position = offset
                for index in range(count):
                    if has_list and position + prefix >= len(data):
                        raise ValueError("Lista de visibilidade truncada no PLY.")
                    length = data[position + prefix] if has_list else 0
                    if length >= len(descriptors):
                        raise ValueError("Contagem de vistas inválida no PLY.")
                    parser, slots = descriptors[length]
                    end = position + parser.size
                    if end > len(data):
                        raise ValueError("Registro de vértice truncado no PLY.")
                    yield index, position, end, parser, slots
                    position = end
                if position != len(data):
                    raise ValueError("Dados excedentes após os vértices do PLY.")

            yield data, data[:offset], records()


def iter_selected_points(path, source, keep, *, kept=True, bounds=None):
    """Yield original record index and every named attribute, including both lists.

    Bounds, when supplied, are inclusive (xmin, ymin, xmax, ymax) in local metres.
    """
    check_source(path, source)
    if len(keep) != source["point_count"]:
        raise ValueError("Comprimento da máscara incompatível com o PLY.")
    if bounds is not None and (
        len(bounds) != 4 or not np.isfinite(bounds).all() or bounds[0] > bounds[2] or bounds[1] > bounds[3]
    ):
        raise ValueError("Limites espaciais inválidos.")
    with _records(path, source["n_images"]) as (data, _, records):
        for index, offset, _, parser, slots in records:
            if bool(keep[index]) != kept:
                continue
            row = parser.unpack_from(data, offset)
            if bounds is not None and not (
                bounds[0] <= row[slots["x"]] <= bounds[2] and bounds[1] <= row[slots["y"]] <= bounds[3]
            ):
                continue
            for name, slot in slots.items():
                if isinstance(slot, slice) and row[slot.start - 1] != slot.stop - slot.start:
                    raise ValueError(f"Contagem divergente na lista {name}.")
            yield index, {name: row[slot] for name, slot in slots.items()}


def export_selection(path, source, keep, destination, *, kept=True):
    """Copy original vertex records verbatim, with only the header count changed."""
    check_source(path, source)
    destination = Path(destination)
    if destination.resolve() == path.resolve() or destination.exists() or destination.is_symlink():
        raise FileExistsError(f"O destino precisa ser um novo arquivo. {destination}")
    if len(keep) != source["point_count"]:
        raise ValueError("Comprimento da máscara incompatível com o PLY.")
    count = int(np.count_nonzero(keep))
    count = count if kept else len(keep) - count
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=".ply-", delete=False) as output:
        work = Path(output.name)
        try:
            with _records(path, source["n_images"]) as (data, header, records):
                header, changed = _VERTEX_LINE.subn(lambda match: match[1] + str(count).encode("ascii") + match[2], header)
                if changed != 1:
                    raise ValueError("Contagem do cabeçalho PLY ausente.")
                output.write(header)
                first = last = None
                for index, offset, end, _, _ in records:
                    if bool(keep[index]) == kept:
                        first = offset if first is None else first
                        last = end
                        if last - first < 8 * 2**20:
                            continue
                    if first is not None:
                        output.write(data[first:last])
                        first = last = None
                if first is not None:
                    output.write(data[first:last])
            output.close()
            check_source(path, source)
            destination.hardlink_to(work)
        finally:
            work.unlink(missing_ok=True)
    return destination
