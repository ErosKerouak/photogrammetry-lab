from __future__ import annotations

from pathlib import Path
import re
from datetime import datetime

# Detecta comandos do tipo: \newcommand{\maxX}{...}
NEWCOMMAND_RE = re.compile(
    r"""\\newcommand\s*{\s*\\(?P<name>[A-Za-z@]+)\s*}""",
    re.MULTILINE,
)

def build_variables_tex(
    variables_dir: str | Path = "paper/variables",
    output_file: str | Path = "paper/variables_all.tex",
    glob_pattern: str = "*.tex",
    fail_on_duplicates: bool = True,
) -> Path:
    variables_dir = Path(variables_dir)
    output_file = Path(output_file)

    if not variables_dir.exists():
        raise FileNotFoundError(f"Directory not found: {variables_dir}")

    tex_files = sorted(
        [p for p in variables_dir.glob(glob_pattern) if p.is_file()],
        key=lambda p: p.name.lower(),
    )

    if not tex_files:
        raise FileNotFoundError(f"No .tex files found in: {variables_dir}")

    seen: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}

    chunks: list[str] = []
    timestamp = datetime.now().isoformat(timespec="seconds")

    header = (
        "% ==========================================================\n"
        "% AUTO-GENERATED FILE. DO NOT EDIT.\n"
        f"% Generated at: {timestamp}\n"
        f"% Source dir:   {variables_dir.as_posix()}\n"
        "% ==========================================================\n\n"
    )
    chunks.append(header)

    for path in tex_files:
        text = path.read_text(encoding="utf-8").strip()

        # registra duplicatas de \newcommand{\X}
        for m in NEWCOMMAND_RE.finditer(text):
            name = m.group("name")
            if name in seen:
                duplicates.setdefault(name, [seen[name]]).append(path)
            else:
                seen[name] = path

        chunks.append(f"% --- begin: {path.name} ---\n")
        chunks.append(text + "\n")
        chunks.append(f"% --- end:   {path.name} ---\n\n")

    if duplicates and fail_on_duplicates:
        lines = ["Duplicate \\newcommand definitions found:"]
        for name, paths in sorted(duplicates.items()):
            where = ", ".join(p.name for p in paths)
            lines.append(f"  - \\{name}: {where}")
        raise ValueError("\n".join(lines))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("".join(chunks), encoding="utf-8")
    return output_file


if __name__ == "__main__":
    out = build_variables_tex()
    print(f"Wrote: {out}")
