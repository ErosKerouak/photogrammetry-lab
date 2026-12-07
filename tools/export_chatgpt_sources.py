#!/usr/bin/env python3
"""Export textual snapshots of photogrammetry-lab for ChatGPT Project sources.

Install as tools/export_chatgpt_sources.py. Python 3.10+, standard library only.
Run with --help for options. The repository remains the authoritative source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


GEOMETRY_MODULES = {
    "build_variables_tex.py", "fotogrametria.py", "latex_utils.py",
    "medicao_pontos.py", "recobrimentos.py", "validacao_ampliada.py",
    "validacao_geometrica.py",
}
SELECTION_MODULES = {
    "dados_selecao.py", "interface_contornos.py", "prontidao_intersecao.py",
    "selecao_edificacoes.py",
}
GROUPS = {
    "15": ("15_codigo_atual_notebooks_00_a_05.md", "Código — notebooks 00–05", "Células na ordem original; não inclui saídas de execução nem metadados."),
    "16": ("16_codigo_atual_notebooks_06.md", "Código — notebooks 06", "Células na ordem original; não inclui saídas de execução nem metadados."),
    "17": ("17_codigo_atual_geometria_e_validacao.md", "Código — geometria e validação", "Módulos Python originais, sem alterações."),
    "18": ("18_codigo_atual_selecao_e_prontidao.md", "Código — seleção e prontidão", "Módulos Python originais, sem alterações."),
    "19": ("19_dados_entrada.md", "Dados textuais de entrada", "EOPs originais e README de dados. Não contém fotografias."),
    "20": ("20_dados_processados_00_a_05.md", "Dados processados e resultados — etapas 00–05", "Registros existentes no repositório; não são uma nova execução nem uma validação independente."),
    "21": ("21_dados_processados_06.md", "Dados processados e resultados — etapa 06", "Use observacoes_confirmadas.csv como entrada da interseção. Propostas automáticas não são observações. O plano e a prontidão são produtos derivados; vértices e histórico de revisão são preservados."),
    "22": ("22_artigo_atual.md", "Artigo — fontes LaTeX e bibliografia", "Manuscrito atual, não necessariamente compilado. Figuras binárias e macros geradas ficam fora deste grupo."),
    "23": ("23_macros_latex.md", "Artigo — macros LaTeX", "Macros geradas pelos notebooks e arquivo consolidado. Podem estar desatualizadas em relação aos dados."),
    "24": ("24_documentacao.md", "Documentação e ambiente", "Documentação textual, configuração de dependências e instruções de reprodução."),
    "25": ("25_codigo_atual_etapas_adicionais.md", "Código — etapas adicionais e novos módulos", "Notebooks posteriores ou não classificados e módulos adicionais. Células sem saídas de execução."),
    "26": ("26_dados_processados_etapas_adicionais.md", "Dados e resultados — etapas adicionais", "Arquivos textuais processados e resultados não pertencentes às etapas 00–06."),
}
ALIASES = {
    "code": ("15", "16", "17", "18", "25"),
    "data": ("19", "20", "21", "26"),
    "paper": ("22", "23"),
    "docs": ("24",),
    "future": ("25", "26"),
}
SKIP_DIRS = {"old", "backup", "backups", "archive", "archived", "__pycache__", "build", "dist", "node_modules"}
SKIP_NAMES = {"estado_editor_contornos.json", "estado_revisor_sequencial.json"}
# Previous proposal versions are retained as scientific provenance.
DATA_EXT = {".csv", ".tsv", ".json", ".wkt", ".txt", ".md", ".yaml", ".yml", ".geojson"}
PAPER_EXT = {".tex", ".bib", ".cls", ".sty", ".bst", ".md"}
DOC_EXT = {".md", ".rst", ".txt", ".yaml", ".yml", ".toml"}
LANGUAGES = {".py": "python", ".md": "markdown", ".csv": "csv", ".tsv": "text", ".json": "json", ".geojson": "json", ".tex": "latex", ".sty": "latex", ".cls": "latex", ".bib": "bibtex", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".rst": "rst", ".sh": "bash"}
ROOT_DOCS = {"README.md", "REPRODUCING.md", "CHANGELOG.md", "CONTRIBUTING.md", "Makefile", "pyproject.toml", "environment.yml", "environment.yaml", "requirements.txt"}
PACKAGE = "code/photogrammetry_lab"
STAGE_PATTERN = re.compile(r"^(\d{2})(?=[a-zA-Z]?[-_]|$)")


def find_root(start: Path) -> Path:
    """Locate the repository without depending on the current working directory."""
    start = start.resolve()
    for directory in (start, *start.parents):
        if all((directory / name).is_dir() for name in ("code", "data")):
            return directory
    raise FileNotFoundError("Raiz não encontrada: esperados code/ e data/. Use --root.")


def allowed(relative: Path) -> bool:
    """Exclude hidden files, caches, archived directories and UI cursors."""
    return (
        not any(part.startswith(".") for part in relative.parts)
        and not any(part.lower() in SKIP_DIRS for part in relative.parts[:-1])
        and relative.name not in SKIP_NAMES
    )


def files_under(root: Path, folder: str) -> list[Path]:
    """Walk without following symlinks or traversing excluded directories."""
    base = root / folder
    if not base.is_dir() or base.is_symlink():
        return []
    files = []
    for directory, dirs, names in os.walk(base, followlinks=False):
        parent = Path(directory)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")
                         and d.lower() not in SKIP_DIRS and not (parent / d).is_symlink())
        for name in sorted(names):
            path = parent / name
            if path.is_file() and not path.is_symlink() and allowed(path.relative_to(root)):
                files.append(path)
    return files


def stage(name: str) -> int | None:
    match = STAGE_PATTERN.match(name)
    return int(match[1]) if match else None


def collect_sources(root: Path) -> dict[str, list[Path]]:
    """Assign each selected source file to exactly one Markdown group."""
    groups: dict[str, list[Path]] = {key: [] for key in GROUPS}
    for path in (root / "code").iterdir():
        if not path.is_file() or path.is_symlink() or not allowed(path.relative_to(root)):
            continue
        if path.suffix == ".ipynb":
            number = stage(path.name)
            key = "15" if number is not None and number <= 5 else "16" if number == 6 else "25"
        elif path.suffix.lower() in DOC_EXT:
            key = "24"
        else:
            continue
        groups[key].append(path)
    for path in files_under(root, PACKAGE):
        if path.suffix == ".py":
            key = "17" if path.name in GEOMETRY_MODULES else "18" if path.name in SELECTION_MODULES else "25"
            groups[key].append(path)

    for path in files_under(root, "data"):
        parts = path.relative_to(root).parts
        if parts[1:] == ("README.md",) or (
            len(parts) == 3 and parts[1] == "raw" and path.match("Pa_exte_trabalho*.txt")
        ):
            groups["19"].append(path)
        elif len(parts) >= 3 and parts[1] in {"processed", "results"} and path.suffix.lower() in DATA_EXT:
            number = stage(parts[2])
            key = "20" if number is not None and number <= 5 else "21" if number == 6 else "26"
            groups[key].append(path)

    for path in files_under(root, "paper"):
        parts = path.relative_to(root / "paper").parts
        if path.suffix.lower() == ".tex" and (parts[0] == "variables" or parts == ("variables_all.tex",)):
            groups["23"].append(path)
        elif parts[0] not in {"figures", "variables"} and path.suffix.lower() in PAPER_EXT:
            groups["22"].append(path)

    groups["24"].extend(p for p in files_under(root, "docs") if p.suffix.lower() in DOC_EXT)
    groups["24"].extend(p for p in files_under(root, "envs") if p.suffix.lower() in {".yaml", ".yml"})
    tests_readme = root / "tests" / "README.md"
    if tests_readme.is_file() and not tests_readme.is_symlink():
        groups["24"].append(tests_readme)
    for path in root.iterdir():
        if path.is_file() and not path.is_symlink() and (
            path.name in ROOT_DOCS or re.fullmatch(r"(?:environment[-_].*\.ya?ml|requirements[-_].*\.txt)", path.name)
        ):
            groups["24"].append(path)
    return {key: sorted(set(paths), key=lambda p: p.relative_to(root).as_posix()) for key, paths in groups.items()}


def fenced(text: str, language: str = "text") -> str:
    """Choose a delimiter longer than any embedded backtick run."""
    longest = max((len(match.group()) for match in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{text}" + ("" if text.endswith("\n") else "\n") + f"{fence}\n"


def notebook_text(text: str) -> str:
    """Render original cell sources without executing or exporting outputs."""
    notebook = json.loads(text)
    language = notebook.get("metadata", {}).get("language_info", {}).get("name", "python")
    if not re.fullmatch(r"[A-Za-z0-9_+-]+", str(language)):
        language = "text"
    cells = []
    for i, cell in enumerate(notebook["cells"], 1):
        kind = cell["cell_type"]
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        lang = language if kind == "code" else "markdown" if kind == "markdown" else "text"
        cells.append(f"### Célula {i} — {kind}\n\n" + fenced(source, lang))
    return "\n".join(cells) if cells else "*Notebook sem células.*\n"


def render_group(root: Path, key: str, paths: list[Path]) -> bytes:
    """Preserve textual values without parsing or reserializing CSV/JSON/WKT."""
    _, title, notes = GROUPS[key]
    chunks = [f"# {title}\n\n", f"Espelho gerado automaticamente por `tools/export_chatgpt_sources.py`. {len(paths)} arquivo(s).\n\n",
              f"{notes}\n\n", "Os caminhos são relativos à raiz do repositório. O SHA-256 e o tamanho referem-se aos bytes originais. "
              "Os arquivos textuais são lidos em UTF-8 sem arredondamento ou reformatação; uma quebra de linha pode ser acrescentada antes do delimitador Markdown. "
              "Para reprodução byte a byte, use os originais. A presença de um arquivo não comprova que esteja atualizado.\n"]
    for path in paths:
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Arquivo não está em UTF-8: {path}. Nenhum dado foi substituído silenciosamente.") from exc
        if "\x00" in text:
            raise ValueError(f"Arquivo aparentemente binário com extensão textual: {path}")
        relative = path.relative_to(root).as_posix()
        chunks.append(f"\n---\n\n## `{relative}`\n\n- Bytes originais: {len(raw)}\n"
                      f"- SHA-256: `{hashlib.sha256(raw).hexdigest()}`\n"
                      f"- Último byte é LF: {str(raw.endswith(bytes([10]))).lower()}\n\n")
        chunks.append(notebook_text(text.lstrip("\ufeff")) if path.suffix == ".ipynb"
                      else fenced(text, LANGUAGES.get(path.suffix.lower(), "text")))
    return "".join(chunks).encode("utf-8")


def write_if_changed(path: Path, content: bytes) -> bool:
    """Atomically replace only generated files whose content changed."""
    if path.is_symlink():
        raise ValueError(f"Destino é um link simbólico: {path}")
    if path.is_file() and path.read_bytes() == content:
        return False
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temp_path = Path(stream.name)
            stream.write(content)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Raiz do repositório (code/ e data/).")
    parser.add_argument("--output", type=Path, default=Path("chatgpt_sources"),
                        help="Diretório de destino, relativo à raiz se não for absoluto.")
    parser.add_argument("--only", nargs="+", choices=[*ALIASES, *GROUPS],
                        help="Exportar somente grupos indicados, por exemplo data, paper ou 21.")
    parser.add_argument("--dry-run", action="store_true", help="Listar arquivos e tamanhos sem gravar nada.")
    args = parser.parse_args()
    try:
        if args.root is not None:
            root = args.root.resolve()
            if not all((root / name).is_dir() for name in ("code", "data")):
                raise ValueError("--root deve apontar para a raiz que contém code/ e data/.")
        else:
            try:
                root = find_root(Path(__file__).resolve().parent)
            except FileNotFoundError:
                root = find_root(Path.cwd())
        output = (root / args.output).resolve()
        if output == root or any(output.is_relative_to(root / folder) for folder in ("code", "data", "paper", "docs", ".git", "tools")):
            raise ValueError("Use um diretório de saída separado dos arquivos originais do projeto.")
        groups = collect_sources(root)
        keys = set(GROUPS) if args.only is None else {key for item in args.only for key in ALIASES.get(item, (item,))}
        # Render all selected groups before writing, so malformed inputs fail early.
        rendered = {key: render_group(root, key, groups[key]) for key in GROUPS if key in keys and groups[key]}
        print(f"Repositório: {root}\nDestino: {output}\n")
        if rendered and not args.dry_run:
            output.mkdir(parents=True, exist_ok=True)
        for key in GROUPS:
            if key not in keys:
                continue
            path = output / GROUPS[key][0]
            if key not in rendered:
                print(f"[SEM FONTES] {path.name}" + (" — versão anterior mantida; confira se está obsoleta." if path.exists() else ""))
                continue
            content = rendered[key]
            status = "SIMULAÇÃO" if args.dry_run else "ATUALIZADO" if write_if_changed(path, content) else "INALTERADO"
            print(f"[{status}] {path.name} | {len(groups[key])} arquivo(s) | {len(content) / 1024:.1f} KiB")
            if args.dry_run:
                for source in groups[key]:
                    print(f"    {source.relative_to(root).as_posix()}")
        print(f"\n{len(rendered)} documento(s), {sum(len(groups[key]) for key in rendered)} arquivo(s) de origem.")
        print("Fontes teóricas, índice, roteiro e instruções (00–14) não são modificados.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Erro: {exc}\n")


if __name__ == "__main__":
    main()
