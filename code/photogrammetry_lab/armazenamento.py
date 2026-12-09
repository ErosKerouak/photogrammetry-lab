"""File identities and recoverable updates used by the product interfaces."""

from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil


def file_record(path: Path) -> dict:
    with path.open("rb") as source:
        return {"bytes": os.fstat(source.fileno()).st_size, "sha256": file_digest(source, "sha256").hexdigest()}


def json_text(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sync_file(path: Path) -> None:
    if not path.is_symlink():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _link_entry(source: Path, target: Path) -> None:
    if source.is_symlink():
        target.symlink_to(source.readlink())
    else:
        os.link(source, target)


def _same_entry(first: Path, second: Path) -> bool:
    if first.is_symlink() or second.is_symlink():
        return first.is_symlink() and second.is_symlink() and first.readlink() == second.readlink()
    return first.is_file() and second.is_file() and file_record(first) == file_record(second)


def _entry_identity(path):
    if path.is_symlink():
        return {"link": path.readlink().as_posix()}
    return file_record(path) if path.exists() else None


class FileUpdate:
    """Replace a set of files with rollback under the caller's exclusive lock."""

    def __init__(self, paths, directory: Path):
        self.paths = paths
        self.directory = directory
        self.pending = directory / "pending"
        self.journal = self.pending / "journal.json"

    def _target(self, target: Path) -> Path:
        # The last component may be a broken link that the caller is repairing.
        return self.paths.path(target.parent) / target.name

    def recover(self) -> None:
        if self.pending.is_symlink() or self.journal.is_symlink():
            raise ValueError(f"Diário de recuperação precisa estar em armazenamento físico: {self.pending}")
        if self.journal.is_file():
            records = read_json(self.journal)
            for name, before, after in records:
                target = self._target(self.paths.root / name)
                if _entry_identity(target) not in (before, after):
                    raise ValueError(f"O produto mudou durante a recuperação. Backups em {self.pending}: {target}")
            for number, (name, before, _) in reversed(list(enumerate(records))):
                target = self._target(self.paths.root / name)
                if before is not None:
                    restored = self.pending / "restore"
                    restored.unlink(missing_ok=True)
                    _link_entry(self.pending / str(number), restored)
                    restored.replace(target)
                else:
                    target.unlink(missing_ok=True)
                _sync_directory(target.parent)
            self.journal.unlink()
            _sync_directory(self.pending)
        if self.pending.exists():
            shutil.rmtree(self.pending)

    def replace(self, changes: dict[Path, Path | None]) -> None:
        """Validate entries, keep the preceding bytes and apply in insertion order."""
        updates = {}
        for requested, staged in changes.items():
            target = self._target(requested)
            if target.exists() and not (target.is_file() or target.is_symlink()):
                raise FileExistsError(target)
            if staged is None:
                if target.exists() or target.is_symlink():
                    updates[target] = staged
            elif not _same_entry(target, staged):
                sync_file(staged)
                updates[target] = staged
        if not updates:
            return

        self.pending.mkdir()
        try:
            journal = []
            for number, (target, staged) in enumerate(updates.items()):
                target.parent.mkdir(parents=True, exist_ok=True)
                before = _entry_identity(target)
                if before is not None:
                    backup = self.pending / str(number)
                    _link_entry(target, backup)
                    sync_file(backup)
                journal.append([target.relative_to(self.paths.root).as_posix(), before,
                                _entry_identity(staged) if staged is not None else None])
            temporary = self.pending / "journal.part"
            temporary.write_text(json_text(journal), encoding="utf-8")
            sync_file(temporary)
            temporary.replace(self.journal)
            _sync_directory(self.pending)
            _sync_directory(self.directory)
            for target, staged in updates.items():
                if staged is None:
                    target.unlink()
                else:
                    staged.replace(target)
                _sync_directory(target.parent)
            self.journal.unlink()
            _sync_directory(self.pending)
        except BaseException:
            self.recover()
            raise
        self.recover()


@contextmanager
def locked_update(paths, directory: Path):
    directory = paths.path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = paths.path(directory / ".lock")
    with lock.open("a", encoding="utf-8") as stream:
        flock(stream, LOCK_EX)
        update = FileUpdate(paths, directory)
        update.recover()
        # A killed process can leave staging files after recovery of the targets.
        for workspace in directory.glob("work-*"):
            if workspace.is_dir() and not workspace.is_symlink():
                shutil.rmtree(workspace)
        yield update
