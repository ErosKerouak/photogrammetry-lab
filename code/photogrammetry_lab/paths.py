"""Find repository paths without creating or modifying files."""

from errno import ELOOP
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


class ProjectPaths:
    """Locate the project and describe its storage layout without creating it."""

    def __init__(self, root: str | Path | None = None):
        self.root = find_repository_root() if root is None else Path(root).resolve()
        self.data = self.root / "data"
        self.raw = self.data / "raw"
        self.processed = self.data / "processed"
        self.results = self.data / "results"
        self.experiments = self.results / "experiments"
        self.catalog = self.results / "catalog.json"
        self.diagnostics = self.root / "diagnostics"
        self.paper = self.root / "paper"
        self.paper_figures = self.paper / "figures"
        self.paper_variables = self.paper / "variables"
        self.paper_variables_all = self.paper / "variables_all.tex"
        self.observation_reviews = self.processed / "07_revisao_observacoes"

    def path(self, value: str | Path, *, strict: bool = False) -> Path:
        """Return the lexical path after checking both it and its target."""
        path = self.root / value
        if not path.is_relative_to(self.root) or ".." in path.parts:
            raise ValueError(f"Caminho fora do repositório: {value}")
        try:
            physical = path.resolve(strict=strict)
        except RuntimeError as error:
            raise ValueError(f"Ciclo de links simbólicos: {path}") from error
        except OSError as error:
            if error.errno == ELOOP:
                raise ValueError(f"Ciclo de links simbólicos: {path}") from error
            raise
        if not physical.is_relative_to(self.root):
            raise ValueError(f"Destino fora do repositório: {path}")
        return path

    def relative(self, path: str | Path) -> str:
        return self.path(path).relative_to(self.root).as_posix()

    def diagnostic_stage(self, stage: str | Path) -> Path:
        stage = Path(stage)
        if stage.is_absolute() or not stage.parts or ".." in stage.parts:
            raise ValueError(f"Etapa de diagnóstico inválida: {stage}")
        return self.path(self.diagnostics / stage)

    def publication(self, stage: str | Path) -> Path:
        return self.diagnostic_stage(stage) / "publication"

    def reviews(self, stage: str | Path) -> Path:
        return self.diagnostic_stage(stage) / "reviews"
