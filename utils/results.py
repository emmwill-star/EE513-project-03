"""Incremental YAML results and escaped LaTeX values for the project report."""

import argparse
import math
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import yaml

_LATEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\n": " ",
    "\r": " ",
})


def _plain_value(value: object) -> object:
    if isinstance(value, np.ndarray):
        return _plain_value(value.tolist())
    if isinstance(value, np.generic):
        return _plain_value(value.item())
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Result mapping keys must be nonempty strings")
            result[key] = _plain_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Result numbers must be finite; use None for unavailable values")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported result value type: {type(value).__name__}")


def _read_results(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        results = yaml.safe_load(file)
    if results is None:
        return {}
    if not isinstance(results, dict):
        raise ValueError("The YAML results document must be a mapping")
    _plain_value(results)
    return results


def write_result(path: str | Path, key: str, value: object) -> None:
    """Create/update one top-level YAML key, preserving unrelated result keys.

    No template is needed. A nonexistent or empty file starts a new mapping;
    an existing key is replaced. Nested mappings, sequences, NumPy values,
    strings, finite numbers, booleans, and None are supported. YAML comments
    and hand formatting are not preserved. Invalid data raises before writing.
    """
    if not isinstance(key, str) or not key.strip():
        raise ValueError("The result key must be a nonempty string")
    resultPath = Path(path)
    results = _read_results(resultPath) if resultPath.exists() else {}
    results[key] = _plain_value(value)
    text = yaml.safe_dump(results, sort_keys=False, allow_unicode=True)
    resultPath.write_text(text, encoding="utf-8")


def _latex_values(value: object, path: str = "") -> list[str]:
    lines = []
    if isinstance(value, dict):
        for key, item in value.items():
            if re.fullmatch(r"[A-Za-z0-9_-]+", key) is None:
                raise ValueError(
                    f"LaTeX result keys must use letters, digits, underscores or hyphens: {key!r}"
                )
            itemPath = f"{path}.{key}" if path else key
            lines.extend(_latex_values(item, itemPath))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            lines.extend(_latex_values(item, f"{path}[{index}]"))
    else:
        if value is None:
            text = "null"
        elif isinstance(value, bool):
            text = str(value).lower()
        else:
            text = str(value).translate(_LATEX_ESCAPES)
        lines.append(r"\expandafter\def\csname Result@" + path + r"\endcsname{" + text + "}")
    return lines


def export_latex(path: str | Path, outputPath: str | Path) -> None:
    """Export YAML scalars for the report's ResultValue/ResultNum/ResultPair macros.

    Nested fields use dotted paths; lists use zero-based [index] suffixes.
    Mapping keys used in LaTeX must contain only letters/digits/underscores/
    hyphens. Strings are escaped as text, never treated as executable TeX.
    Regenerate this file after changing the YAML; no TeX shell escape is used.
    """
    sourcePath = Path(path)
    targetPath = Path(outputPath)
    if sourcePath.resolve() == targetPath.resolve():
        raise ValueError("LaTeX output must not overwrite the YAML source")
    results = _read_results(sourcePath)
    lines = ["% Generated from YAML by utils.results; do not edit."]
    lines.extend(_latex_values(results))
    targetPath.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Generate report values from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Input YAML results file")
    parser.add_argument("--latex", type=Path, required=True, help="Output LaTeX values file")
    args = parser.parse_args()
    export_latex(args.results, args.latex)


if __name__ == "__main__":
    main()
