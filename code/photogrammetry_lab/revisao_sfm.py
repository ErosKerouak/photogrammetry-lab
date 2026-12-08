"""Immutable 08G visual decisions for previously published review artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .reconstrucao_telhados import file_hash, identity

STATES = {"pending", "rejected", "approved", "approved_with_limitations"}
APPROVED = {"approved", "approved_with_limitations"}


def review_identity(path, manifest, stage):
    return dict(stage=stage, experiment=manifest["configuration"]["experiment_id"],
                execution_id=manifest["execution_id"], analysis_id=manifest.get("analysis_id"),
                manifest_sha256=file_hash(path), review_id=manifest["review_id"])


def read_decision(path, expected):
    entry = json.loads(path.read_text(encoding="utf-8"))
    if (path.is_symlink() or identity(entry) != path.stem
            or entry.get("status") not in STATES or entry.get("schema") != 1
            or any(entry.get(key) != value for key, value in expected.items())):
        raise ValueError(f"Decisão visual incompatível com os produtos revisados. {path}")
    return entry


def latest_decision(path, manifest, stage):
    entries = []
    expected = review_identity(path, manifest, stage)
    for decision in (path.parent / "review/08g").glob("*.json"):
        record = read_decision(decision, expected)
        entries.append((record["recorded_at_utc"], decision, record))
    return max(entries, default=(None, None, None))[1:]


def save_decision(path, manifest, stage, status, notes):
    """Record an already authorized decision under the caller's publication lock."""
    if status not in STATES or not isinstance(notes, str) or not notes.strip():
        raise ValueError("Informe uma decisão visual válida e sua justificativa.")
    old_path, previous = latest_decision(path, manifest, stage)
    if previous and (previous["status"], previous["notes"]) == (status, notes.strip()):
        return old_path
    entry = dict(schema=1, **review_identity(path, manifest, stage), status=status, notes=notes.strip(),
                 recorded_at_utc=datetime.now(timezone.utc).isoformat())
    directory = Path(path).parent / "review/08g"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (identity(entry) + ".json")
    temporary = target.with_suffix(".part")
    temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    return target
