"""Canonical answer normalization and answer extraction from model outputs.

Canonical format (per competition rules):
- Integer without spaces or separators: 1220
- Decimal with a dot, no trailing zeros, no scientific notation: 17.7, 3.5, 0.001012
- Reduced fraction a/b in lowest terms: 9/10 (or integer if denominator == 1)
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction


_LATEX_FRAC_RE = re.compile(
    r"\\(?:d|t)?frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}"
)
_BOXED_RE = re.compile(r"\\boxed\s*\{")
_ANSWER_LINE_RE = re.compile(
    r"(?:фінальна\s+відповідь|остаточна\s+відповідь|відповідь|final\s+answer|answer|####)\s*[:=\-]?\s*(.+)",
    flags=re.IGNORECASE,
)
# Matches a numeric token: fraction (a/b), decimal (with . or ,), scientific notation, or integer (with optional thousands spaces)
_NUMBER_TOKEN_RE = re.compile(
    r"-?\d+(?:\s+\d{3})*(?:[.,]\d+)?(?:/\d+)?(?:[eE][+-]?\d+)?"
)


def _extract_last_boxed(text: str) -> str | None:
    """Extract content of the last \\boxed{...}, handling nested braces."""
    matches = list(_BOXED_RE.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def _format_decimal(d: Decimal) -> str:
    """Format Decimal without scientific notation and without trailing zeros."""
    if d == 0:
        return "0"
    # Normalize removes trailing zeros, but may produce scientific notation like 1E+3 or 1E-5
    d_norm = d.normalize()
    sign, digits, exp = d_norm.as_tuple()
    if exp >= 0:
        # Exact integer
        val = int(d_norm)
        return str(val)
    # Fixed-point formatting
    s = format(d_norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("", "-0"):
        return "0"
    return s


def _snap_float_artifact(s: str) -> str:
    """Fix IEEE-754 float64 representation noise such as 3.0799999999999983 -> 3.08."""
    if "." not in s or "e" in s.lower():
        return s
    frac_part = s.split(".", 1)[1]
    if len(frac_part) < 12:
        return s
    try:
        val = float(s)
        rounded = round(val, 10)
        if abs(val - rounded) < 1e-11:
            return format(Decimal(str(rounded)), "f")
    except (ValueError, InvalidOperation):
        pass
    return s


def normalize_answer(raw: object) -> str | None:
    """Normalize a candidate answer string/number into canonical competition format.

    Returns None if no valid numeric/fraction value can be parsed.
    """
    if raw is None:
        return None

    # Direct Python numeric types (e.g. from sandbox execution)
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, Fraction):
        if raw.denominator == 1:
            return str(raw.numerator)
        return f"{raw.numerator}/{raw.denominator}"
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            return None
        return _format_decimal(raw)
    if isinstance(raw, float):
        if raw != raw or raw in (float("inf"), float("-inf")):
            return None
        s = _snap_float_artifact(repr(raw))
        try:
            return _format_decimal(Decimal(s))
        except InvalidOperation:
            return None

    s = str(raw).strip()
    if not s:
        return None

    # Unwrap \boxed{...} if passed directly
    boxed = _extract_last_boxed(s)
    if boxed is not None:
        s = boxed

    # Strip markdown bold/code wrappers and LaTeX $ delimiters
    s = s.replace("$", "").replace("`", "").replace("**", "").strip()
    # Replace \text{...} / \mathrm{...} units
    s = re.sub(r"\\(?:text|mathrm|operatorname)\s*\{[^{}]*\}", "", s)
    # Replace \frac{a}{b} with a/b
    s = _LATEX_FRAC_RE.sub(r"\1/\2", s)
    # Normalize unicode minus and spaces
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("\u00a0", " ").replace("\u202f", " ").strip()
    # Strip trailing punctuation (periods, commas, semicolons, quotes)
    s = s.rstrip(".,;:!?\"'»«)")
    s = s.lstrip("\"'»«(")

    # Remove spaces around fraction slash: "1 / 2" -> "1/2"
    s = re.sub(r"\s*/\s*", "/", s)

    # Try exact match first after removing thousands separators (spaces between digit groups)
    s_no_sep = re.sub(r"(?<=\d)\s+(?=\d{3}(?!\d))", "", s).strip()

    # Check if there's an attached unit at the end, e.g. "54 км" or "600 хв" or "17.5 грн"
    m_lead = re.match(
        r"^(-?\d+(?:[.,]\d+)?(?:/\d+)?(?:[eE][+-]?\d+)?)(?:\s*[а-яА-ЯіїєґІЇЄҐa-zA-Z%°²³⁴⁵/\.\-]+)?$",
        s_no_sep,
    )
    candidate = m_lead.group(1) if m_lead else s_no_sep

    # 1. Fraction: a/b
    if re.fullmatch(r"-?\d+/-?\d+", candidate):
        num_s, den_s = candidate.split("/")
        den = int(den_s)
        if den == 0:
            return None
        frac = Fraction(int(num_s), den)
        if frac.denominator == 1:
            return str(frac.numerator)
        return f"{frac.numerator}/{frac.denominator}"

    # 2. Integer or decimal (comma or dot) or scientific notation
    if re.fullmatch(r"-?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?", candidate):
        cand_dot = candidate.replace(",", ".")
        cand_dot = _snap_float_artifact(cand_dot)
        try:
            d = Decimal(cand_dot)
        except InvalidOperation:
            return None
        if not d.is_finite():
            return None
        return _format_decimal(d)

    return None


def extract_answer_from_text(text: str) -> str | None:
    """Extract and normalize the final answer from free-form LLM output."""
    if not text or not isinstance(text, str):
        return None

    # 1. Last \boxed{...}
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        norm = normalize_answer(boxed)
        if norm is not None:
            return norm

    # 2. Last explicit "Відповідь: ..." / "Answer: ..." / "#### ..." line
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = _ANSWER_LINE_RE.search(ln)
        if m:
            tail = m.group(1).strip()
            # Try normalizing the entire tail first
            norm = normalize_answer(tail)
            if norm is not None:
                return norm
            # Otherwise take the last numeric/fraction token in that line
            # Replace \frac first so regex can match it
            tail_clean = _LATEX_FRAC_RE.sub(r"\1/\2", tail).replace("−", "-")
            tokens = _NUMBER_TOKEN_RE.findall(tail_clean)
            if tokens:
                # Prefer the first token right after "Відповідь:" if it's e.g. "54 км (перевірка: 27*2=54)"
                # Check if tail starts with a number
                m_start = _NUMBER_TOKEN_RE.match(tail_clean.lstrip("*$`("))
                tok = m_start.group(0) if m_start else tokens[-1]
                norm = normalize_answer(tok)
                if norm is not None:
                    return norm

    # 3. Check if last non-empty line is itself directly normalizable
    if lines:
        norm = normalize_answer(lines[-1])
        if norm is not None:
            return norm

    # 4. Fallback: last numeric/fraction token anywhere in text
    text_clean = _LATEX_FRAC_RE.sub(r"\1/\2", text).replace("−", "-")
    tokens = _NUMBER_TOKEN_RE.findall(text_clean)
    for tok in reversed(tokens):
        norm = normalize_answer(tok)
        if norm is not None:
            return norm

    return None
