"""Note standard: template rendering + deterministic schema validation.

The template (templates/note.md.j2) and validator encode his existing MD note
format: '# ML Notes: <Subtopic> — <key concepts>', Last Updated, Folder,
numbered H2 sections starting with Core Concept, a mental-model comparison
table, concept sections, a Worked Example and >=5 numbered self-check
questions.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import yaml
from jinja2 import Environment, BaseLoader, StrictUndefined

from .common import TEMPLATES_DIR, load_taxonomy, slugify, today

TEMPLATE_PATH = TEMPLATES_DIR / "note.md.j2"

SECTION_ORDER_HINT = [
    "Core Concept", "Mental Model", "Worked Example", "Self-Check Questions",
]

_MIN_SELF_CHECKS = 5


# ------------------------------------------------------------- rendering ---

def _jinja_env() -> Environment:
    env = Environment(loader=BaseLoader(), undefined=StrictUndefined, keep_trailing_newline=True)

    def dash(v):
        return "" if v is None else str(v)

    env.filters["dash"] = dash
    return env


def render_note(ctx: dict) -> str:
    """Render one subtopic note from the template. ctx keys must match the template."""
    ctx.setdefault("updated", today())
    tpl = TEMPLATE_PATH.read_text()
    return _jinja_env().from_string(tpl).render(**ctx)


# ------------------------------------------------------- front-matter IO ---

FM_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def parse_front_matter(text: str) -> dict | None:
    m = FM_RE.match(text)
    if not m:
        return None
    try:
        fm = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        return None
    return fm if isinstance(fm, dict) else None


def update_front_matter(text: str, fm: dict) -> str:
    """Replace the front-matter block of a note, leaving the body untouched."""
    block = "---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).rstrip("\n") + "\n---\n"
    m = FM_RE.match(text)
    if m:
        return block + text[m.end():]
    return block + text


# ------------------------------------------------------------ validation ---

def _numbered_items(section_text: str) -> list[str]:
    return re.findall(r"^\s*(\d+)[.)]\s+(.*)$", section_text, re.M)


def _sections(text: str) -> list[tuple[int, str]]:
    out = []
    for m in re.finditer(r"^##\s+(?:(\d+)\.)?\s*(.+?)\s*$", text, re.M):
        num = int(m.group(1)) if m.group(1) else -1
        out.append((num, m.group(2).strip()))
    return out


def validate_note(text: str, taxonomy=None) -> list[str]:
    """Deterministic gate 1. Returns a list of problems (empty = pass)."""
    errors: list[str] = []
    fm = parse_front_matter(text)
    if fm is None:
        return ["front-matter: missing or unparseable YAML block at the top"]

    for field in ("subject", "topic", "subtopics", "sources", "updated"):
        if field not in fm or fm[field] in (None, "", []):
            errors.append(f"front-matter: '{field}' is missing/empty")
    if errors:
        return errors

    tax = taxonomy or load_taxonomy()
    if fm["subject"] != tax.subject:
        errors.append(f"front-matter: subject '{fm['subject']}' != taxonomy '{tax.subject}'")
    if fm["topic"] not in tax.topic_ids:
        errors.append(f"front-matter: topic '{fm['topic']}' not in taxonomy")
    valid_sub_ids = {s.id for s in tax.subtopics()}
    subs = fm["subtopics"]
    if not isinstance(subs, list):
        errors.append("front-matter: subtopics must be a list")
    else:
        for sid in subs:
            if sid not in valid_sub_ids:
                errors.append(f"front-matter: subtopic '{sid}' not in taxonomy")
        if isinstance(fm["topic"], str) and subs:
            topic = tax.find_topic(fm["topic"])
            if topic:
                topic_sub_ids = {s.id for s in topic["subtopics"]}
                for sid in subs:
                    if sid not in topic_sub_ids:
                        errors.append(
                            f"front-matter: subtopic '{sid}' does not belong to topic '{fm['topic']}'")

    if not isinstance(fm.get("updated"), (date, str)) or not str(fm["updated"]):
        errors.append("front-matter: 'updated' must be a date")

    title = re.search(r"^#\s+(.+)$", text, re.M)
    if not title:
        errors.append("body: missing H1 title")
    elif not re.match(r"ML Notes: .+ — .+", title.group(1).strip()):
        errors.append("body: H1 must match '# ML Notes: <Subtopic> — <key concepts>'")

    for marker in ("**Last Updated**:", "**Folder**:"):
        if marker not in text:
            errors.append(f"body: missing '{marker}' header field")

    secs = _sections(text)
    if not secs:
        errors.append("body: no numbered H2 sections")
        return errors
    nums = [n for n, _ in secs]
    if nums != list(range(1, len(nums) + 1)):
        errors.append(f"body: H2 sections must be numbered 1..N in order, got {nums}")
    titles = [t for _, t in secs]
    if not titles or "Core Concept" not in titles[0]:
        errors.append("body: section 1 must be 'Core Concept'")
    if not any("Mental Model" in t for t in titles):
        errors.append("body: missing 'Mental Model Comparison' section")
    if not any("Worked Example" in t for t in titles):
        errors.append("body: missing 'Worked Example' section")
    sc_titles = [t for t in titles if "Self-Check" in t]
    if not sc_titles:
        errors.append("body: missing 'Self-Check Questions' section")
    else:
        idx = titles.index(sc_titles[0])
        after = "\n".join(text.split(f"## {nums[idx]}.", 1)[1:2])
        items = _numbered_items(after)
        if len(items) < _MIN_SELF_CHECKS:
            errors.append(f"body: self-check questions must be >= {_MIN_SELF_CHECKS} numbered items, got {len(items)}")
        else:
            want = [str(i) for i in range(1, len(items) + 1)]
            got = [n for n, _ in items[:len(want)][: len(want)]]
            got = [n for n, _ in items]
            if got[: len(want)] != want:
                errors.append("body: self-check questions must be numbered 1..N")

    tables = re.findall(r"^\|.*\|\s*$\n^\|[\s:|-]+\|\s*$", text, re.M)
    if not tables:
        errors.append("body: missing mental-model comparison table")
    return errors


def note_is_valid(text: str, taxonomy=None) -> bool:
    return not validate_note(text, taxonomy)
