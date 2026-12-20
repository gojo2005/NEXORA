"""Readable plain-text math for ReportLab, with verbatim fallback for complex TeX."""

import re

from shared.markdown_math import normalize_table_breaks, segments

_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ",
    "theta": "θ", "pi": "π", "sigma": "σ", "lambda": "λ", "mu": "μ",
    "epsilon": "ε", "rho": "ρ", "omega": "ω", "phi": "φ", "tau": "τ",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "approx": "≈",
    "times": "×", "cdot": "·", "pm": "±", "infty": "∞", "to": "→",
    "sum": "∑", "prod": "∏", "int": "∫", "partial": "∂", "top": "⊤",
    "sin": "sin", "cos": "cos", "tan": "tan", "log": "log", "ln": "ln",
    "exp": "exp", "left": "", "right": "", "quad": " ", "qquad": "  ",
}
_SCRIPTS = {
    "^": str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"),
    "_": str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉₊₋"),
}


def _linear(tex: str) -> str:
    """Reduce nested groups from the inside out, without running a TeX engine."""
    value = re.sub(r"\\([a-zA-Z]+)", lambda m: _SYMBOLS.get(m[1], m[0]), tex)
    value = re.sub(r"\\[,;! ]", " ", value)
    for _ in range(12):
        previous = value
        value = re.sub(r"\\(?:text|mathrm|operatorname|mathbf)\{([^{}]*)\}", r"\1", value)
        value = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", value)
        value = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", value)
        value = re.sub(r"([_^])(?:\{([+\-0-9]+)\}|([0-9]))",
                       lambda m: (m[2] or m[3]).translate(_SCRIPTS[m[1]]), value)
        if previous == value:
            break
    if "\\" in value:
        return tex
    return value.replace("^⊤", "ᵀ")


def pdf_math_text(markdown: str) -> str:
    parts = []
    for kind, value in segments(normalize_table_breaks(markdown)):
        if kind == "display":
            parts.append("\n" + _linear(value) + "\n")
        elif kind == "inline":
            parts.append(_linear(value))
        else:
            parts.append(value)
    return "".join(parts)
