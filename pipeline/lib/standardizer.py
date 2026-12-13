"""Standardizer: source text -> his exact MD note format via the LLM.

Hard rules encoded in the prompt and enforced downstream:
- Formulas/numbers come from the source text only (grounding gate verifies).
- His notes take priority: his words/phrasing/diagram-as-description win on
  any conflict with the book text.
- Same subtopic = one file, forever: run_book refuses a new file when an
  existing note covers the same title_key (merge-plan flow, not this module).
"""
from __future__ import annotations

import json

from .common import Taxonomy, today
from .llm import chat_json
from .standard import render_note
from .segmenter import TopicUnit

SYSTEM = """You write a study note in the user's EXACT house format. Return STRICT JSON only.

Schema:
{"subtopic_name": str, "key_concepts": str, "core_concept": str,
 "mental_model": {"intro": str, "left_header": str, "right_header": str,
                  "rows": [[str, str], ...]},
 "concept_sections": [{"title": str, "body": str, "code": str|null,
                       "code_lang": str|null, "bullets": [str, ...]}],
 "worked_example": str,
 "self_checks": [str, ...]}

Rules:
- core_concept: 2-5 sentences in plain prose, no bullets.
- mental_model: a comparison table in the style "frequentist | Bayesian",
  "sklearn | PyTorch", or "data distribution | sampling distribution" —
  whichever contrast the material itself draws. 4-7 rows, concise cells.
- concept_sections: 2-5 sections, each with a short body (prose + optional
  bullets) and optionally one small code block (python only).
- worked_example: a full line-by-line worked example with actual numbers.
- self_checks: EXACTLY 6 numbered self-check questions.
- ⚠️ pitfalls go as emphasized bullets inside concept sections.
- GROUNDING (hard rule): every formula, number and technical claim must come
  from the SOURCE MATERIAL verbatim or be a trivial derivation of it. Do not
  invent statistics, constants or examples with made-up numbers.
- USER'S HANDWRITTEN NOTES TAKE PRIORITY: keep his wording, his phrasing, his
  mental models and describe his diagrams in words (e.g. "his sketch of a
  bootstrap loop") where present. Where his notes and the book disagree, the
  notes win; note the conflict in a bullet if it matters.
- Code style: numpy/pandas/statsmodels, small and idiomatic.
- STATISTICAL PRECISION (Judge B checks these hard):
  * The CLT and SE = s/sqrt(n) apply to the sample MEAN (and sums/proportions
    via normal approximation) — never claim them for "any statistic" without
    qualification; bootstrap exists precisely for statistics where no formula
    like s/sqrt(n) exists (medians, percentiles).
  * Standard deviation describes the spread of individuals/values; standard
    error describes the spread of a sample statistic across samples. Never mix.
  * Never reference "Figure 2-N" or a diagram the reader cannot see — describe
    the idea in words instead.
  * Any code that simulates data must NOT contradict the worked example's real
    numbers; prefer quoting the source's example outputs verbatim in comments.
- Do not mention "the book says" or "page N" — write the content directly."""


def generate_note(unit: TopicUnit, tax: Taxonomy, user_material: str,
                  book_slug: str, sources: list[dict], chain: str = "text",
                  on_call=None, feedback: list[str] | None = None,
                  prior_note: str | None = None) -> str:
    """One LLM generation of the standardized note (raw markdown).

    user_material is the full grounding corpus for this unit (book OCR text +
    the user's own notes transcription), already assembled by the orchestrator.
    feedback/prior_note carry the previous attempt's gate failures into the
    regeneration so the fix is targeted, not a fresh roll of the dice.
    """
    sub = tax.find_subtopic(unit.subtopic_id)
    if sub is None:
        raise ValueError(f"subtopic '{unit.subtopic_id}' not in taxonomy")
    # deterministic grounding aid: the ONLY numbers the note may use
    from .grounding import _numbers
    allowed = sorted(set(_numbers(user_material)), key=lambda x: float(x))[:150]
    allowed_txt = ", ".join(allowed)
    user = (
        f"SOURCE MATERIAL (book text + user's handwritten notes transcription):\n\n"
        f"--- BEGIN SOURCE MATERIAL ---\n{user_material}\n--- END SOURCE MATERIAL ---\n\n"
        f"ALLOWED NUMBERS (every number in your note MUST be in this list, or a "
        f"trivial arithmetic derivation of two numbers from it — e.g. means, "
        f"sums, differences, s/sqrt(n) with s and n from the list; do NOT invent "
        f"new data values): {allowed_txt}\n\n"
        f"WORKED EXAMPLE RULE: reuse the source's own worked example(s) — "
        f"do not invent a fresh dataset with new values.\n\n"
        f'Write the note for subtopic "{sub.id}" ({sub.gloss}), '
        f'topic unit titled "{unit.title}".')
    if feedback and prior_note:
        user += (
            f"\n\nREGENERATION — the previous attempt FAILED these mechanical "
            f"grounding checks:\n" + "\n".join(f"- {f}" for f in feedback) +
            f"\n\n--- PREVIOUS ATTEMPT (fix it; keep everything that passed, "
            f"replace/remove every flagged invented number or formula, prefer "
            f"reusing the source's own worked example verbatim) ---\n{prior_note}")
    parsed, model_used = chat_json(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": user}],
        chain_name=chain, max_tokens=6000)
    on_call and on_call(model_used)

    mm = parsed.get("mental_model") or {}
    # strip the model's own list numbering — the template numbers items itself
    import re as _re
    self_checks = [_re.sub(r"^\s*\d+\s*[.)]\s*", "", str(q)).strip()
                   for q in parsed.get("self_checks", [])]
    self_checks = [q for q in self_checks if q]
    ctx = {
        "subject": tax.subject,
        "topic_id": sub.topic_id,
        "subtopic_ids": [sub.id],
        "sources": sources,
        "updated": sources[0].get("updated") if sources else None,
        "folder": f"{tax.subject}/{book_slug}",
        "subtopic_name": parsed.get("subtopic_name") or sub.id,
        "key_concepts": parsed.get("key_concepts") or "",
        "core_concept": parsed.get("core_concept") or "",
        "mental_model_intro": mm.get("intro", ""),
        "mental_model_left_header": mm.get("left_header", "Concept A"),
        "mental_model_right_header": mm.get("right_header", "Concept B"),
        "mental_model_rows": mm.get("rows", []),
        "concept_sections": parsed.get("concept_sections", []),
        "worked_example": parsed.get("worked_example") or "",
        "self_checks": self_checks,
    }
    if not ctx["updated"]:
        from .common import today
        ctx["updated"] = today()
    return render_note(ctx)
