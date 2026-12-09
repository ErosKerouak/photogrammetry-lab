from __future__ import annotations

import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .paths import ProjectPaths

COMMAND_RE = re.compile(
    r"\\(?:(?:newcommand|renewcommand|providecommand|DeclareRobustCommand)\*?\s*(?:{\s*)?"
    r"|(?:def|gdef|edef|xdef)\s+)\\([A-Za-z@]+)"
)
COMMENT_RE = re.compile(r"(?<!\\)(?:\\\\)*%[^\n]*")


def macro_names(content: str) -> list[str]:
    return COMMAND_RE.findall(COMMENT_RE.sub("", content))


def consolidated_tex(
    snippets: dict[str, str], *, source: str = "paper/variables", fail_on_duplicates: bool = True
) -> str:
    """Render the published snippets in a reproducible order."""
    if not snippets:
        raise FileNotFoundError(f"No .tex files found in: {source}")
    chunks = [
        "% ==========================================================\n"
        "% AUTO-GENERATED FILE. DO NOT EDIT.\n"
        f"% Source dir:   {source}\n"
        "% ==========================================================\n\n"
    ]
    definitions: dict[str, list[str]] = {}
    for name, content in sorted(snippets.items(), key=lambda item: (item[0].casefold(), item[0])):
        for macro in macro_names(content):
            definitions.setdefault(macro, []).append(name)
        chunks.append(f"% --- begin: {name} ---\n{content.strip()}\n% --- end:   {name} ---\n\n")
    duplicates = {name: files for name, files in definitions.items() if len(files) > 1}
    if duplicates and fail_on_duplicates:
        names = [f"  - \\{name}: {', '.join(files)}" for name, files in sorted(duplicates.items())]
        raise ValueError("Duplicate LaTeX macro definitions found:\n" + "\n".join(names))
    return "".join(chunks)


def build_variables_tex(
    variables_dir: str | Path | None = None,
    output_file: str | Path | None = None,
    glob_pattern: str = "*.tex",
    fail_on_duplicates: bool = True,
) -> Path:
    if variables_dir is None or output_file is None:
        try:
            paths = ProjectPaths()
        except FileNotFoundError:
            # Also allow a standalone article build directory containing paper/.
            paths = ProjectPaths(Path.cwd())
        variables_dir = paths.paper_variables if variables_dir is None else variables_dir
        output_file = paths.paper_variables_all if output_file is None else output_file
    variables_dir, output_file = Path(variables_dir), Path(output_file)
    if not variables_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {variables_dir}")
    files = [path for path in variables_dir.glob(glob_pattern) if path.is_file()]
    content = consolidated_tex(
        {path.name: path.read_text(encoding="utf-8") for path in files},
        source=variables_dir.as_posix() if variables_dir.name != "variables" else "paper/variables",
        fail_on_duplicates=fail_on_duplicates,
    )
    if output_file.is_file() and output_file.read_text(encoding="utf-8") == content:
        return output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_file.parent, prefix=".variables-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(output_file)
    finally:
        temporary.unlink(missing_ok=True)
    return output_file


if __name__ == "__main__":
    out = build_variables_tex()
    print(f"Wrote: {out}")
