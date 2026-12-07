"""Exportação de métricas para macros LaTeX do manuscrito."""
from __future__ import annotations

import math
from numbers import Integral, Real
from pathlib import Path

def _write_tex(path: str | Path, content: str) -> Path:
    """Escreve um arquivo .tex por substituição atômica."""
    path = Path(path)
    if path.suffix.lower() != ".tex":
        raise ValueError("O arquivo de destino deve ter extensão .tex")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporario = path.with_name(path.name + ".part")
    try:
        temporario.write_text(content, encoding="utf-8")
        temporario.replace(path)
    finally:
        temporario.unlink(missing_ok=True)

    return path

def save_variable_as_tex(
    var_name: str,
    value: object,
    path: str | Path,
    unit: str | None = None,
    decimal_sep: str = ".",
    *,
    precision: int = 4,
    rebuild: bool = True,
    output_file: str | Path | None = None,
) -> None:
    r"""Salva uma variável como ``\newcommand`` em arquivo LaTeX isolado.

    Números recebem separadores de milhar. Strings permanecem intactas.

    Parâmetros adicionais
    ---------------------
    rebuild : bool
        Quando True, atualiza também ``variables_all.tex`` com a função
        existente em ``build_variables_tex.py``. Em lotes, use False e chame
        ``build_variables_tex`` uma única vez ao final.
    output_file : str | Path | None
        Destino opcional do arquivo consolidado. Se None, salva em
        ``path.parent.parent / 'variables_all.tex'``.

    Exemplos
    --------
    decimal_sep=".":  21,350.0977
    decimal_sep=",":  21.350,0977
    """
    if isinstance(precision, bool) or not isinstance(precision, int) or precision < 0:
        raise ValueError("precision deve ser um inteiro não negativo.")

    if decimal_sep not in {".", ","}:
        raise ValueError("decimal_sep deve ser '.' ou ','.")

    if isinstance(value, Real) and not isinstance(value, bool):
        if isinstance(value, Integral):
            value_str = f"{int(value):,d}"
        else:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("O valor numérico deve ser finito.")
            value_str = f"{numeric:,.{precision}f}"
            if precision > 0:
                value_str = value_str.rstrip("0").rstrip(".")
            if value_str == "-0":
                value_str = "0"

        if decimal_sep == ",":
            value_str = value_str.translate(str.maketrans({",": ".", ".": ","}))

        # No modo matemático, evita espaçamento extra depois da vírgula.
        value_str = value_str.replace(",", "{,}")
    else:
        value_str = str(value)

    if unit is not None:
        value_str += unit

    parts = var_name.split("_")
    safe_name = parts[0] + "".join(part.capitalize() for part in parts[1:])

    if not safe_name.isascii() or not safe_name.isalpha():
        raise ValueError(
            "O nome da macro deve conter apenas letras ASCII "
            "após a conversão de snake_case para camelCase."
        )

    tex_command = rf"\newcommand{{\{safe_name}}}{{{value_str}}}" + "\n"
    output = _write_tex(path, tex_command)
    print(f"\\{safe_name} salvo em: {output}")

    if rebuild:
        # Reutiliza o script de consolidação fornecido pelo projeto.
        try:
            from .build_variables_tex import build_variables_tex
        except ImportError as erro:
            raise ImportError(
                "Não foi possível importar build_variables_tex. "
                "Coloque build_variables_tex.py no mesmo diretório de latex_utils.py "
                "ou torne-o importável no ambiente."
            ) from erro

        consolidado = (
            Path(output_file)
            if output_file is not None
            else output.parent.parent / "variables_all.tex"
        )
        build_variables_tex(variables_dir=output.parent, output_file=consolidado)



def scientific_tex(value, decimals=7, *, zero_as_integer=True):
    """Format a finite scalar in LaTeX scientific notation."""
    if not math.isfinite(value):
        raise ValueError("Valor não finito.")
    if value == 0 and zero_as_integer:
        return r"\ensuremath{0}"
    mantissa, exponent = f"{value:.{decimals}e}".split("e")
    return rf"\ensuremath{{{mantissa}\times10^{{{int(exponent)}}}}}"


def export_check_point_macro(directory, suffix, value, precision=4, scientific=False):
    """Write a check-point validation macro with its original formatting."""
    import numpy as np
    import pandas as pd

    if not pd.notna(value):
        return
    if scientific:
        value = scientific_tex(value, decimals=3, zero_as_integer=False)
    elif isinstance(value, str):
        value = value.translate(str.maketrans({
            "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}",
            "\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        }))
    elif precision == 3 and isinstance(value, (float, np.floating)):
        value = f"{value:,.3f}".replace(",", "{,}")
    name = f"check_point_validation_{suffix}"
    save_variable_as_tex(name, value, directory / f"07b_{name}.tex",
                         precision=precision, rebuild=False)


def write_analysis_metric(name, value, ndigits=5, *, staging, variables, macro_paths):
    """Write a finite stage 07E metric and record its relative path."""
    from contextlib import redirect_stdout
    from io import StringIO

    import numpy as np
    import pandas as pd

    if pd.isna(value) or not np.isfinite(value):
        return
    name = "analysis_" + name
    path = variables / f"07e_{name}.tex"
    with redirect_stdout(StringIO()):
        save_variable_as_tex(name, value, staging / path, precision=ndigits, rebuild=False)
    macro_paths.append(path)
