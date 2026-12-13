"""Derivative: per-subtopic Python exercise notebooks (LLM-authored).

The book may not contain exercises — the LLM creates them; the book only
grounds the concepts. Structure per exercise:
  statement (md) -> TODO cell (starter + YOUR CODE HERE) -> hidden solution
  -> grader cell (assertions; skipped-not-failed when unattempted, and the
  hidden reference solution is self-tested at execution).
Dependencies: numpy/pandas/scipy/statsmodels only. Offline-runnable.
HARD GATE: nbconvert --execute in a venv — a failing notebook never ships.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .llm import chat_json

SYSTEM = """You author self-contained Python exercise notebooks for ONE statistics subtopic.

Return STRICT JSON only:
{"title": str,
 "intro": str,
 "exercises": [{"statement": str,
                "starter": str,
                "solution": str,
                "checks": str}]}

Rules:
- 4-6 graded exercises, easy -> hard, each strictly about the subtopic.
- intro: a short markdown recap of the subtopic grounded in the provided source
  text (formulas/numbers from the source only). 6-12 lines max.
- statement: markdown; precise task, mentions the expected result/shape/types.
- starter: the TODO cell body — imports/scaffolding the student fills in, MUST
  define the function(s) the checks call, with `pass` placeholders (never
  `raise NotImplementedError` — the notebook must execute end to end).
- solution: a complete reference implementation defining the SAME function(s),
  self-contained (its own imports if needed). Correct, runnable, deterministic.
- checks: grader code calling the student function(s) and comparing against the
  solution with numpy assertions. Must handle the unattempted case:
  got = fn(); if got is None: print not-attempted; else assert.
- The solution itself is executed during the build gate, so `checks` must also
  assert properties of the solution output (shape/dtype/invariants).
- numpy/pandas/scipy/statsmodels only; small inline data; NO internet access,
  NO matplotlib display, NO file I/O, NO randomness without a fixed seed.
- Every cell must run top-to-bottom offline."""


def author_notebook_exercises(subtopic_name: str, note_text: str,
                              source_text: str, chain: str = "text",
                              on_call=None) -> dict:
    user = (
        f"SUBTOPIC: {subtopic_name}\n\n"
        f"=== THE NOTE (his own standardized note — teaching style to match) ===\n"
        f"{note_text}\n\n"
        f"=== SOURCE TEXT (grounding; formulas/numbers come from here) ===\n"
        f"{source_text}\n\n"
        "Author the exercise notebook JSON now.")
    parsed, model_used = chat_json(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": user}],
        chain_name=chain, max_tokens=8000)
    on_call and on_call(model_used)
    if not parsed.get("exercises"):
        raise ValueError("author returned no exercises")
    return parsed


COLAB_BADGE = ("[![Open In Colab](https://colab.research.google.com/assets/"
               "colab-badge.svg)](https://colab.research.google.com/github/"
               "pparitoshh/studium-exercises/blob/main/{path})")


def build_notebook(author: dict, subtopic_name: str, repo_path: str) -> dict:
    """Assemble the notebook JSON (nbformat 4)."""
    cells = []

    def md(source):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": source})

    def code(source):
        cells.append({"cell_type": "code", "metadata": {}, "source": source,
                      "execution_count": None, "outputs": []})

    md(f"# {author['title']} — {subtopic_name}\n\n"
       + COLAB_BADGE.format(path=repo_path) + "\n\n"
       "*Generated from the user's own notes (Studium pipeline). Solve the TODO "
       "cells; the grader cells below each exercise validate your attempt. "
       "Reference solutions are hidden but execute, so everything runs "
       "top-to-bottom offline.*")
    md(author.get("intro", ""))
    code("# Core deps for every exercise in this notebook\n"
         "import numpy as np\nimport pandas as pd\nfrom scipy import stats\n"
         "import statsmodels.api as sm")
    for i, ex in enumerate(author["exercises"], 1):
        md(f"## Exercise {i}\n\n{ex['statement']}")
        starter = ex.get("starter", "").rstrip() or "pass"
        code(f"# TODO — Exercise {i}\n# YOUR CODE HERE\n{starter}\n")
        md(f"### 🔒 Solution {i} (hidden — expand only after attempting)")
        code(f"# Reference solution {i} — executed and self-tested by the grader below\n"
             f"{ex['solution'].rstrip()}")
        checks = ex.get("checks", "").rstrip()
        code(f"# 🧪 Grader — Exercise {i}\n{checks}")
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def save_notebook(nb: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    return path


# --------------------------------------------------- execution gate ---

def execute_notebook(path: Path, python_bin: str, timeout: int = 600) -> tuple[bool, str]:
    """HARD GATE: nbconvert --execute. Returns (ok, log)."""
    cmd = [python_bin, "-m", "nbconvert", "--to", "notebook", "--execute",
           "--inplace", "--ExecutePreprocessor.timeout=180",
           str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s"
    ok = proc.returncode == 0
    log = (proc.stdout or "") + (proc.stderr or "")
    return ok, log[-4000:]
