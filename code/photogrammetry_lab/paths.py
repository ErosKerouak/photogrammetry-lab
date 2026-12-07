"""Find repository paths without creating or modifying files."""

from pathlib import Path


def find_repository_root(start: str | Path | None = None) -> Path:
    """Find the repository from a working directory or one of its descendants."""
    directory = (Path.cwd() if start is None else Path(start)).resolve()
    for candidate in (directory, *directory.parents):
        if all((candidate / name).is_dir() for name in ("code", "data", "paper")):
            return candidate
    raise FileNotFoundError("Raiz do repositório não encontrada. Esperados code/, data/ e paper/.")


def module_path(name: str) -> str:
    """Return the repository-relative path of a module for provenance records."""
    return (Path("code") / "photogrammetry_lab" / f"{name}.py").as_posix()
