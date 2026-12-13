"""Quality gates: deterministic checks first, then two LLM judges.

Protocol (design section 7):
- deterministic gates: note schema + formula/number grounding (code here);
  notebook execution is gated in lib/notebooks.py.
- Judge A (grounding) + Judge B (pedagogy): two LLM judges from different
  model families. Routing is config-only: each judge role names a chain in
  config.yaml (`judges.roles.<role>.chain`); the chain's own fallback steps
  keep the gate from stalling. No model names in code.
- Verdicts are cached by content hash (state/verdict-cache/) so re-runs and
  resumes never re-spend free-tier quota on identical input.
- verdicts {pass, issues[]}; any fail -> ONE regeneration -> still failing ->
  approvals/ queue; judge disagreement -> human review. Never auto-land.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .common import APPROVALS_DIR, STATE_DIR, load_config, read_json, sha1, today, write_json
from .llm import chat_json

JUDGE_A_SYSTEM = """You are JUDGE A (grounding) for a study-note pipeline. You receive:
1. A generated study note.
2. The SOURCE text it must be grounded in (book OCR + the user's handwritten notes).

Verify every formula, number, technical claim and code claim in the note against
the source. A claim counts as grounded if it appears in the source or is a
trivial derivation of it. The user's notes take priority on conflicts.
Return STRICT JSON only: {"pass": bool, "issues": [{"where": str, "claim": str, "why": str}]}.
Minor wording issues are NOT defects. Only factual/grounding mismatches are."""

JUDGE_B_SYSTEM = """You are JUDGE B (pedagogy) for a learning-material pipeline. You receive
a study note (and optionally quiz questions or notebook exercises).

Do ALL of these, independently and rigorously:
1. SOLVE every quiz question yourself before reading its claimed answer; a
   mismatch with the keyed answer = reject that question.
2. Rate distractor plausibility in quizzes (one weak joke-of-a-distractor is OK;
   obviously absurd options are not).
3. Check self-check questions are answerable from the note itself.
4. Check notebook exercises are well-posed (verifiable by the assertions given).
Return STRICT JSON only: {"pass": bool, "issues": [{"where": str, "claim": str, "why": str}]}."""


# ------------------------------------------------------ config lookups ---

def judge_models() -> dict[str, dict]:
    """Judge role -> {chain, family} from config. No model names in code."""
    return load_config()["judges"]["roles"]


VERDICT_CACHE_DIR = STATE_DIR / "verdict-cache"


def _cache_path(role: str, system: str, user: str) -> Path:
    return VERDICT_CACHE_DIR / f"{sha1(f'{role}\x00{system}\x00{user}')}.json"


def _chain_judge(role: str, system: str, user: str) -> tuple[dict, str]:
    """Judge via the role's configured free-tier chain; verdict cached by hash."""
    path = _cache_path(role, system, user)
    if path.exists():
        cached = read_json(path)
        return cached["parsed"], cached["model"]
    chain = judge_models()[role]["chain"]
    # max_tokens is part of the Groq per-minute token budget (8k TPM on the free tier):
    # the verdict JSON is small, so reserve little.
    parsed, model = chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        chain_name=chain, max_tokens=2000)
    write_json(path, {"role": role, "model": model, "parsed": parsed})
    return parsed, model


# A judge backend: (role, system, user) -> (parsed verdict dict, model used).
JudgeRunner = Callable[[str, str, str], tuple[dict, str]]


# ------------------------------------------------------- verdicts ---

@dataclass
class Verdict:
    judge: str
    model: str
    passed: bool
    issues: list = field(default_factory=list)
    raw: str = ""

    @property
    def ok(self) -> bool:
        return self.passed


def _verdict(judge: str, model: str, parsed: dict, raw: str = "") -> Verdict:
    passed = bool(parsed.get("pass"))
    issues = parsed.get("issues") or []
    return Verdict(judge=judge, model=model, passed=passed, issues=issues, raw=raw)


def _both(user_a: str, user_b: str, runner: JudgeRunner) -> tuple[Verdict, Verdict]:
    """Judge A gets the artifact + source (grounding). Judge B gets the artifact only:
    pedagogy checks (solve quiz, answerable self-checks) need no source, and the full
    source would blow the free-tier per-minute token cap of the Judge B chain."""
    a_parsed, a_model = runner("grounding", JUDGE_A_SYSTEM, user_a)
    b_parsed, b_model = runner("pedagogy", JUDGE_B_SYSTEM, user_b)
    return (_verdict("grounding", a_model, a_parsed),
            _verdict("pedagogy", b_model, b_parsed))


# --------------------------------------------------- artifact prompts ---

def note_user_prompt(note_text: str, source_text: str | None = None) -> str:
    if source_text is None:
        return f"GENERATED NOTE:\n\n{note_text}"
    return f"GENERATED NOTE:\n\n{note_text}\n\nSOURCE TEXT:\n\n{source_text}"


def quiz_user_prompt(quiz: dict, source_text: str | None = None) -> str:
    body = (f"QUIZ (JSON, 'answer' is the 0-based index of the correct option):\n\n"
            f"{json.dumps(quiz, indent=1, ensure_ascii=False)}")
    return body if source_text is None else f"{body}\n\nSOURCE TEXT the quiz teaches:\n\n{source_text}"


def notebook_user_prompt(notebook_json: dict, source_text: str | None = None) -> str:
    body = (f"EXERCISE NOTEBOOK (JSON; 'starter' is the student TODO cell, "
            f"'solution' the reference, 'checks' the grader):\n\n"
            f"{json.dumps(notebook_json, indent=1, ensure_ascii=False)}")
    return body if source_text is None else f"{body}\n\nSOURCE TEXT the notebook teaches:\n\n{source_text}"


def judge_note(note_text: str, source_text: str,
               runner: JudgeRunner = _chain_judge) -> tuple[Verdict, Verdict]:
    """Run both judges on a generated note. (Judge A, Judge B) verdicts."""
    return _both(note_user_prompt(note_text, source_text), note_user_prompt(note_text), runner)


def judge_quiz(quiz: dict, source_text: str,
               runner: JudgeRunner = _chain_judge) -> tuple[Verdict, Verdict]:
    """Both judges on a quiz; Judge B must independently solve every question."""
    return _both(quiz_user_prompt(quiz, source_text), quiz_user_prompt(quiz), runner)


def judge_notebook(notebook_json: dict, source_text: str,
                   runner: JudgeRunner = _chain_judge) -> tuple[Verdict, Verdict]:
    """Both judges on an exercise notebook; Judge B checks exercises are
    well-posed and the grader cells would validate a correct solution."""
    return _both(notebook_user_prompt(notebook_json, source_text),
                 notebook_user_prompt(notebook_json), runner)


# ----------------------------------------------------- approvals ---

def route_to_approval(name: str, artifact_text: str, verdicts: list[Verdict],
                      extra: str = "") -> Path:
    """Human-review queue — never auto-lands failing artifacts."""
    APPROVALS_DIR.mkdir(parents=True, exist_ok=True)
    p = APPROVALS_DIR / f"{today()}-{name}"
    lines = [f"# {name} — routed to human review ({today()})", ""]
    for v in verdicts:
        lines.append(f"- {v.judge} judge ({v.model}): "
                     f"{'PASS' if v.passed else 'FAIL'}")
        for i in v.issues:
            lines.append(f"  - {json.dumps(i, ensure_ascii=False)[:300]}")
    if extra:
        lines.append("")
        lines.append(extra)
    lines.extend(["", "---", artifact_text])
    p.write_text("\n".join(lines))
    return p


def judges_agree(a: Verdict, b: Verdict) -> bool:
    return a.passed == b.passed
