"""Prepare and publish verified copies of figures and LaTeX snippets."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from .armazenamento import file_record, json_text, locked_update, read_json
from .build_variables_tex import consolidated_tex, macro_names
from .paths import ProjectPaths

ARTICLE_STAGES = {
    "08b": "08_sfm/camera",
    "08c": "08_sfm/preparation",
    "08d": "08_sfm/sparse",
    "08e": "08_sfm/openmvs",
    "08f": "08_sfm/dense",
    "08g": "08_sfm/experiments",
    "08h": "08_sfm/filtering",
    "09a": "09_mdt/characterization",
    "09b": "09_mdt/classification",
    "09c": "09_mdt/interpolation",
    "10": "10_ortofotos",
    "11c": "11_digitalizacao/consolidation",
    "12a": "12_comparacao/planimetric",
    "12b": "12_comparacao/relief",
    "12c": "12_comparacao/synthesis",
    "13": "13_figuras_artigo",
}
TECHNICAL_PUBLICATIONS = {"08b", "08c", "08d", "08e", "13"}
APPROVED = {"approved", "approved_with_limitations"}


class AmbiguousPublication(ValueError):
    """More than one eligible scientific snapshot without a recorded selection."""


def article_files(products):
    return {name: record for name, record in products.items()
            if Path(name).parent in (Path("figures"), Path("variables"))}


@contextmanager
def report_outputs(root, stage, workspace):
    """Generate reports in diagnostics and retain regular-file names in a workspace manifest."""
    paths = ProjectPaths(root)
    base = paths.diagnostic_stage(ARTICLE_STAGES[stage]) / "runs"
    paths.diagnostics.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=paths.diagnostics, prefix=".report-") as temporary:
        draft = Path(temporary)
        yield draft
        groups = [draft / name for name in ("figures", "variables") if (draft / name).is_dir()]
        if groups:
            for group in groups:
                shutil.copytree(group, workspace / group.name, copy_function=os.link)
            base.mkdir(parents=True, exist_ok=True)
            draft.rename(base / uuid4().hex)


def published_matches(paths, products):
    """Recognize a legacy publication by the complete set of its physical copies."""
    files = article_files(products)
    return bool(files) and all(
        (path := paths.path(paths.paper / name)).is_file() and not path.is_symlink()
        and file_record(path) == record for name, record in files.items()
    )


def select_publication(root, stage, candidates):
    """Resolve competing snapshots only from the recorded or verified article bundle."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return next(iter(candidates))
    publisher = ArticlePublisher(root)
    receipt = publisher.current(stage)
    if receipt and receipt["origin"]:
        origin = receipt["origin"]
        path = publisher.paths.path(origin["path"])
        if (path in candidates and not path.is_symlink()
                and file_record(path) == {key: origin[key] for key in ("bytes", "sha256")}
                and article_files(candidates[path]) == receipt["files"]
                and published_matches(publisher.paths, candidates[path])):
            return path
    matches = [path for path, products in candidates.items() if published_matches(publisher.paths, products)]
    if len(matches) == 1:
        return matches[0]
    names = ", ".join(sorted(path.parent.name for path in candidates))
    raise AmbiguousPublication(f"Publicações candidatas {stage.upper()} sem seleção inequívoca: {names}.")


@dataclass(frozen=True)
class PreparedPublication:
    stage: str
    slot: str
    directory: Path
    files: dict
    origin: dict | None


class ArticlePublisher:
    def __init__(self, root=None):
        self.paths = ProjectPaths(root)
        self.journal = self.paths.paper / ".publication-update"

    def _area(self, stage, slot):
        if stage not in ARTICLE_STAGES or not re.fullmatch(r"[a-z][a-z0-9_-]*", slot):
            raise ValueError("Etapa ou grupo de publicação inválido.")
        return self.paths.path(self.paths.publication(ARTICLE_STAGES[stage]) / slot)

    def current(self, stage, slot="current"):
        receipt = self.paths.path(self._area(stage, slot) / "published.json")
        if not receipt.exists():
            return None
        record = read_json(receipt)
        if (record.get("schema"), record.get("stage"), record.get("slot")) != (1, stage, slot):
            raise ValueError(f"Registro de publicação inválido: {receipt}")
        return record

    def prepare(self, stage, directory, files, *, manifest=None, slot="current"):
        directory = self.paths.path(directory, strict=True)
        origin = None
        if manifest is not None:
            manifest = self.paths.path(manifest, strict=True)
            if manifest.is_symlink() or not manifest.is_file():
                raise ValueError(f"Manifesto candidato precisa ser um arquivo físico: {manifest}")
            origin = dict(path=self.paths.relative(manifest), **file_record(manifest))
        candidate = PreparedPublication(stage, slot, directory, dict(sorted(files.items())), origin)
        self.validate(candidate)
        record = self._record(candidate)
        content = json_text(record)
        key = sha256(content.encode("utf-8")).hexdigest()
        area = self._area(stage, slot)
        with locked_update(self.paths, area / ".prepare") as update:
            with TemporaryDirectory(dir=update.directory, prefix="work-") as temporary:
                staged = Path(temporary) / "candidate.json"
                staged.write_text(content, encoding="utf-8")
                update.replace({area / f"{key}.json": staged})
        return candidate

    def _record(self, candidate):
        return dict(schema=1, stage=candidate.stage, slot=candidate.slot,
                    source=self.paths.relative(candidate.directory), origin=candidate.origin, files=candidate.files)

    def validate(self, candidate):
        self._area(candidate.stage, candidate.slot)
        if not candidate.files:
            raise ValueError("A publicação está sem figuras ou macros.")
        if candidate.origin:
            path = self.paths.path(candidate.origin["path"], strict=True)
            if path.is_symlink() or file_record(path) != {
                key: candidate.origin[key] for key in ("sha256", "bytes")
            }:
                raise ValueError(f"Manifesto candidato alterado: {path}")
        names = set()
        for name, expected in candidate.files.items():
            relative = Path(name)
            kind = relative.parent.as_posix()
            suffixes = {"figures": {".png", ".pdf"}, "variables": {".tex"}}.get(kind, set())
            prefix = candidate.stage + ("-" if kind == "figures" else "_")
            if (relative.suffix not in suffixes or not relative.name.startswith(prefix)
                    or name != relative.as_posix() or name.casefold() in names):
                raise ValueError(f"Nome inválido ou colisão na publicação: {name}")
            names.add(name.casefold())
            path = self.paths.path(candidate.directory / relative, strict=True)
            if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(candidate.directory)
                    or expected["bytes"] <= 0 or file_record(path) != expected):
                raise ValueError(f"Produto candidato ausente ou alterado: {path}")
            if kind == "variables" and not macro_names(path.read_text(encoding="utf-8")):
                raise ValueError(f"Arquivo sem definição de macro: {path}")

    def recover(self):
        with locked_update(self.paths, self.journal):
            pass

    def publish(self, candidate, *, approval_check, retire=(), figures_only=False):
        """Promote a verified bundle, optionally limiting the transaction to figures."""
        paths = self.paths
        with locked_update(paths, self.journal) as update:
            approval = approval_check()
            if approval not in APPROVED and not (
                approval == "technically_valid" and candidate.stage in TECHNICAL_PUBLICATIONS
            ):
                raise ValueError(f"Publicação {candidate.stage} sem a aprovação exigida.")
            self.validate(candidate)
            previous = self.current(candidate.stage, candidate.slot)
            omitted = previous["files"].keys() - candidate.files.keys() if previous else set()
            if not omitted <= set(retire):
                raise ValueError("A publicação candidata omite arquivos da publicação vigente.")
            if figures_only and any(
                Path(name).parent != Path("figures") for name in candidate.files.keys() | omitted
            ):
                raise ValueError("O modo de publicação de figuras aceita apenas arquivos em figures/.")
            snippets = {}
            existing = {}
            directories = (paths.paper_figures,)
            if not figures_only:
                directories += (paths.paper_variables,)
            for directory in directories:
                paths.path(directory)
                if directory.is_symlink():
                    raise ValueError(f"O artigo requer um diretório físico: {directory}")
                for path in directory.iterdir() if directory.is_dir() else ():
                    if path.is_symlink():
                        raise ValueError(f"O artigo requer um arquivo físico: {path}")
                    if path.is_file():
                        name = path.relative_to(paths.paper).as_posix()
                        if name.casefold() in existing:
                            raise ValueError(f"Colisão no diretório do artigo: {name}")
                        existing[name.casefold()] = name
                        if directory == paths.paper_variables and path.suffix == ".tex":
                            snippets[path.name] = path.read_text(encoding="utf-8")
            changes = {}
            for name in omitted:
                target = paths.paper / name
                if existing.get(name.casefold()) != name or file_record(target) != previous["files"][name]:
                    raise ValueError(f"Arquivo a retirar diverge da publicação vigente: {name}")
                if target.parent == paths.paper_variables:
                    snippets.pop(target.name)
                changes[target] = None
            with TemporaryDirectory(dir=update.directory, prefix="work-") as temporary:
                work = Path(temporary)
                for name, expected in candidate.files.items():
                    if existing.get(name.casefold(), name) != name:
                        raise ValueError(f"Colisão com arquivo publicado: {name}")
                    target = paths.paper / name
                    staged = work / name
                    staged.parent.mkdir(exist_ok=True)
                    shutil.copyfile(candidate.directory / name, staged)
                    if file_record(staged) != expected:
                        raise ValueError(f"O produto mudou durante a preparação: {name}")
                    if staged.suffix == ".tex":
                        proposed = staged.read_text(encoding="utf-8")
                        earlier = snippets.get(staged.name)
                        if earlier and set(macro_names(earlier)) != set(macro_names(proposed)):
                            raise ValueError(f"O nome de macro publicado mudou: {name}")
                        snippets[staged.name] = proposed
                    changes[target] = staged
                if not figures_only:
                    if paths.paper_variables_all.is_symlink():
                        raise ValueError("O artigo requer um consolidado de macros físico.")
                    if snippets:
                        aggregate = work / "variables_all.tex"
                        aggregate.write_text(consolidated_tex(snippets), encoding="utf-8")
                        changes[paths.paper_variables_all] = aggregate
                    elif any(Path(name).parent == Path("variables") for name in omitted):
                        changes[paths.paper_variables_all] = None
                receipt = work / "published.json"
                receipt.write_text(json_text(self._record(candidate) | {"approval": approval}), encoding="utf-8")
                changes[self._area(candidate.stage, candidate.slot) / "published.json"] = receipt
                update.replace(changes)
            return [paths.paper / name for name in candidate.files]


def publish_camera_reports(root, reports, manifest, *, publish):
    """Prepare the 08B exports and apply the numerical and integration checks."""
    publisher = ArticlePublisher(root)
    evidence = read_json(manifest)
    files = {}
    for name, digest in evidence["products"].items():
        path = publisher.paths.path(name, strict=True)
        if path.parent in (reports / "figures", reports / "variables"):
            record = file_record(path)
            if record["sha256"] != digest:
                raise ValueError(f"Produto da 08B alterado: {path}")
            files[path.relative_to(reports).as_posix()] = record
    candidate = publisher.prepare("08b", reports, files, manifest=manifest)
    states = evidence["states"]
    if (publish and states["numerical_validation"] == "passed"
            and states["external_integration"] in {"completed", "completed_with_limitations"}):
        return publisher.publish(candidate, approval_check=lambda: "technically_valid")
    return []


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["recover"])
    parser.parse_args()
    ArticlePublisher().recover()
