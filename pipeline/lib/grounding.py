"""Deterministic gate 2: grounding post-check.

Every number and formula extracted from a generated note must be findable in
the source text (the ingested chunks) — the standardizer's prompt says
"formulas/numbers from source text only", this enforces it mechanically.
"""
from __future__ import annotations

import re

# structural numbers that never need grounding
_STRUCTURAL_CONTEXT = [
    r"##\s*\d+\.",            # section numbering
    r"^\s*\d+\.\s",           # numbered self-checks / list items
    r"\|[\s:|-]+\|",          # table separator rows
    r"Last Updated",
    r"^\s*\d{4}-\d{2}-\d{2}\s*$",  # dates
]

_NUM_RE = re.compile(r"(?<![\w.])(\d+\.\d+|\d+%|\d{2,})(?!\.?\d)(?!\w)")
_FORMULA_CHARS = re.compile(r"[α-ωΑ-ΩΣμσ√≤≥≈≠×÷→±]")
_FM_RE_STYLE = re.compile(r"\A---\n.*?\n---\n", re.S)  # front-matter block (structural)
_CODE_FENCE = re.compile(r"```.*?\n.*?```", re.S)  # synthesized code (design: allowed)


def _strip_structural(text: str) -> str:
    """Drop front-matter and fenced code: code may be synthesized by design,
    so only prose numbers/formulas are grounding-checked."""
    t = _FM_RE_STYLE.sub("", text) if _FM_RE_STYLE.match(text) else text
    return _CODE_FENCE.sub("", t)


def _numbers(text: str) -> list[str]:
    """Distinct numeric claims in reading order, structural numbers stripped."""
    kept_lines = []
    for line in text.splitlines():
        if re.match(r"^\s*\|[\s:|-]+\|\s*$", line):
            continue  # table separator row
        if re.match(r"^\*\*Last Updated\*\*", line):
            continue
        if re.match(r"^##\s+\d+\.", line):
            line = re.sub(r"^##\s+\d+\.", "## ", line)  # keep title, drop section number
        if re.match(r"^\s*\d+\.\s", line):
            line = re.sub(r"^\s*\d+\.\s", "", line)     # numbered list item
        kept_lines.append(line)
    cleaned = "\n".join(kept_lines)
    found = []
    seen = set()
    for m in _NUM_RE.finditer(cleaned):
        raw = m.group(1).rstrip(".")
        # skip years
        if re.fullmatch(r"20\d{2}", raw):
            continue
        norm = _norm_num(raw)
        if norm and norm not in seen:
            seen.add(norm)
            found.append(norm)
    return found


def _norm_num(s: str) -> str:
    """Normalize a numeric token: '95%' -> '95', '.05'/'0.05' -> '0.05'."""
    s = s.strip().rstrip("%")
    if s.startswith("."):
        s = "0" + s
    try:
        f = float(s)
    except ValueError:
        return ""
    if f == int(f) and "." not in s:
        return str(int(f))
    return ("%g" % f) if f == int(f) else str(f)


def _source_contains(source: str, token: str) -> bool:
    """Tolerant containment: allow thousand separators, trailing zeros, % suffix."""
    if not token:
        return False
    if token in source:
        return True
    # 1,000 style in either direction
    with_sep = f"{int(token):,}" if token.isdigit() and len(token) > 3 else token
    if with_sep != token and with_sep in source:
        return True
    if token.isdigit() and (token + "%") in source:
        return True
    # plain percentage in source (e.g. token '5' claimed as '5%')
    esc = re.escape(token)
    if re.search(rf"(?<![\d.]){esc}(\s*%|\\%)", source):
        return True
    # trivial rounding of a grounded number (e.g. note says 70.56, source -70.5595)
    try:
        want = float(token)
        decimals = len(token.split(".")[1]) if "." in token else 0
    except ValueError:
        return False
    if _rounding_hit(source, want, decimals):
        return True
    return _derivation_hit(source, want)


def _source_numbers(source: str) -> list[float]:
    return [float(m.group(0)) for m in re.finditer(r"-?\d+\.\d+", source)] + \
           [float(m.group(0)) for m in re.finditer(r"(?<![\d.])\d{2,}(?![\d.])", source)]


def _close(want: float, got: float, decimals: int) -> bool:
    return round(abs(got), decimals) == abs(want)


def _rounding_hit(source: str, want: float, decimals: int) -> bool:
    for src in _source_numbers(source):
        if _close(want, src, decimals):
            return True
        # token is a rounded (or slightly more precise) spelling of a source
        # number; the loose tolerance applies to decimal source numbers only
        # (integers demand near-exact spelling, else 999.99 == 1000 nonsense)
        if src != int(src) and abs(want - src) <= max(0.005, 0.004 * abs(src)):
            return True
        if src == int(src) and abs(want - src) <= 0.005:
            return True
    return False


def _derivation_hit(source: str, want: float) -> bool:
    """Trivial arithmetic derivations the standardizer's prompt explicitly allows:
    sums, differences, products, quotients and square roots of TWO source numbers."""
    nums = [abs(n) for n in _source_numbers(source) if n != 0]  # '000' paddings -> drop
    for a in nums:
        if abs(a ** 0.5 - want) <= tol_for(want, a, a):
            return True
        for b in nums:
            if b == 0:
                continue
            if (abs(a / b - want) <= tol_for(want, a, b)
                    or abs(a * b - want) <= tol_for(want, a, b)
                    or abs(a + b - want) <= tol_for(want, a, b)
                    or abs(a - b - want) <= tol_for(want, a, b)
                    or abs((a / b) ** 0.5 - want) <= tol_for(want, a, b)
                    or abs(a / (b ** 0.5) - want) <= tol_for(want, a, b)
                    or abs((a / b) * 100 - want) <= tol_for(want, a, b)):
                return True
    return False


def tol_for(want: float, *operands: float) -> float:
    """Tolerance tight enough that 999.99 can't pose as 1000-0 or similar:
    relative to the wanted value but capped by the smallest operand."""
    return min(0.005 * max(1.0, abs(want)),
               0.02 * max(1.0, min(abs(o) for o in operands if o)))


def extract_formulas(text: str) -> list[str]:
    """Lines/blocks that look like formulas (math chars, 'x = ...' patterns, LaTeX).

    Prose bullets with arrows (e.g. '- larger n -> smaller SE') are not formulas;
    a bullet only counts when it actually states an equation.
    """
    out = []
    for line in text.splitlines():
        s = line.strip().strip("`").strip()
        if not s or len(s) > 120:
            continue
        is_assign = re.match(r"^[A-Za-zα-ωΑ-Ω]\w*\s*(=|≈|≤|≥)\s*\S", s)
        has_math_char = bool(_FORMULA_CHARS.search(s))
        has_latex = bool(re.search(r"\$[^$]+\$|\\frac|\\sum|\\sqrt", s))
        is_bullet = s.startswith(("-", "*", "•"))
        if is_bullet and not re.search(r"(=|≈|≤|≥|\\frac|\\sum|\\sqrt|\$)", s):
            continue
        if (is_assign or has_math_char or has_latex) and not s.startswith(("#", "**Last", "|")):
            if not re.match(r"^https?://", s):
                out.append(s)
    return out


def _formula_present(source: str, formula: str) -> bool:
    """A formula counts as grounded if its NUMERIC/math tokens appear in source.
    Word tokens (SE, median, sqrt…) are prose/symbols, not grounding targets —
    they describe the math rather than assert facts; Judge A checks those."""
    tokens = re.findall(r"[A-Za-zα-ωΑ-ΩΣμσ√≤≥≈≠×÷→±]+|\d+\.\d+|\d+", formula)
    numeric = [t for t in tokens if re.search(r"\d", t)]
    mathsy = [t for t in tokens if not re.search(r"[A-Za-z]", t) and not re.search(r"\d", t)]
    req = numeric + [t for t in mathsy if t not in numeric]
    if not req:
        return True
    hit = sum(1 for t in req if _source_contains(source, t))
    return hit >= max(1, int(0.8 * len(req)))


def grounding_check(note_text: str, source_text: str) -> list[str]:
    """Deterministic gate 2. Returns a list of ungrounded claims (empty = pass)."""
    body = _strip_structural(note_text)
    issues = []
    for num in _numbers(body):
        if not _source_contains(source_text, num):
            issues.append(f"ungrounded number: {num}")
    for f in extract_formulas(body):
        if not _formula_present(source_text, f):
            issues.append(f"ungrounded formula: {f}")
    return issues
