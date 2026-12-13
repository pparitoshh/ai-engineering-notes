"""Derivative orchestrator: readout quizzes per subtopic -> MLQuest qsets.

usage: generate_quizzes.py --notes statistics/psds/<subtopic>.md ...
       --source-text state/ingest/full-source.txt --out <mlquest>/data/questions

Schema mirrors MLQuest's hand-authored qsets (data/questions/ab-testing-readout.json):
{kind:'quiz', title, subtitle, tables:{Tn: markdown}, questions:[{id, topic,
style, table, prompt, options[4], answer(0-based), explanation}], _source}.
Both judges run; Judge B independently SOLVES every question (mismatch = reject).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from lib import judges
from lib.common import ensure_state_dirs, load_taxonomy, slugify, today
from lib.llm import chat_json
from lib.standard import parse_front_matter

SYSTEM = """You write a readout quiz for ONE statistics subtopic, in an interview-prep style.

Return STRICT JSON only:
{"title": str, "subtitle": str,
 "tables": {"T1": "<markdown table string>"},
 "questions": [{"id": int, "topic": str, "style": str, "table": "T1"|null,
                "prompt": str, "options": [str, str, str, str],
                "answer": 0, "explanation": str}]}

Rules:
- EXACTLY 5 questions, mixed difficulty (2 easy, 2 medium, 1 hard).
- Prefer at least one table-based question when the material has numbers —
  build the table from source numbers ONLY (grounded; no invented statistics).
- options: exactly 4, plausible; distractors must be tempting, not absurd.
- 'answer' is the 0-based index into options; it must be defensibly correct —
  a separate judge will solve each question independently.
- 'explanation': 1-3 sentences justifying the answer and killing the distractors.
- 'topic': a short label for the concept tested; 'style': 'readout'.
- Ground everything in the provided note + source text; no invented formulas."""


def _qset_question(q: dict) -> dict:
    """Normalize one generated question to the strict MLQuest qset shape:
    {id, topic, style, table, prompt, options[4], answer, explain} (key 'explain')."""
    return {
        "id": q.get("id"),
        "topic": str(q.get("topic") or ""),
        "style": "readout",
        "table": q.get("table") or None,
        "prompt": str(q.get("prompt") or "").strip(),
        "options": [str(o) for o in (q.get("options") or [])],
        "answer": q.get("answer"),
        "explain": str(q.get("explanation") or q.get("explain") or "").strip(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", nargs="+", required=True)
    ap.add_argument("--source-text", required=True)
    ap.add_argument("--out", required=True, help="mlquest data/questions dir")
    ap.add_argument("--chain", default="text")
    args = ap.parse_args()

    tax = load_taxonomy()
    ensure_state_dirs()
    repo_root = Path(__file__).resolve().parent.parent
    source_text = Path(args.source_text).read_text()
    out_dir = Path(args.out)

    report = []
    for note_rel in args.notes:
        note_path = repo_root / note_rel
        note = note_path.read_text()
        fm = parse_front_matter(note)
        sub_id = (fm.get("subtopics") or [""])[0]
        slug = tax.find_subtopic(sub_id).file_slug
        q_title = note.splitlines()[0].replace("# ML Notes: ", "")
        print(f"[quiz] {sub_id}")

        quiz, verdicts = None, []
        for attempt in (1, 2):
            parsed, model = chat_json(
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content":
                     f"=== THE NOTE ===\n{note}\n\n=== SOURCE TEXT ===\n{source_text}\n\n"
                     f"Write the quiz for subtopic {sub_id} now."}],
                chain_name=args.chain, max_tokens=6000)
            print(f"[quiz] model: {model}")
            candidate = {
                "kind": "quiz",
                "title": parsed.get("title") or f"{q_title} Readout Quiz",
                "subtitle": parsed.get("subtitle") or "5 interview-style questions · from your own notes",
                "tables": parsed.get("tables") or {},
                "questions": [_qset_question(q) for q in (parsed.get("questions") or [])],
                "_source": f"studium pipeline — generated from your notes ({today()}), judge-gated",
            }
            # strict schema validation (MLQuest sanitizeQuizQset expectations)
            problems = []
            for q in candidate["questions"]:
                if len(q.get("options") or []) != 4:
                    problems.append(f"q{q.get('id')}: options != 4")
                if not isinstance(q.get("answer"), int) or not 0 <= q["answer"] < 4:
                    problems.append(f"q{q.get('id')}: bad answer index")
                if q.get("table") and q["table"] not in candidate["tables"]:
                    problems.append(f"q{q.get('id')}: dangling table ref")
            if len(candidate["questions"]) != 5:
                problems.append(f"question count = {len(candidate['questions'])} != 5")
            if problems:
                print(f"[quiz] schema problems: {problems[:3]}")
                continue  # regen
            verdicts = list(judges.judge_quiz(candidate, source_text))
            va, vb = verdicts
            print(f"[judge] A={va.passed} B={vb.passed} "
                  f"issues={len(va.issues)}+{len(vb.issues)}")
            if va.passed and vb.passed and judges.judges_agree(va, vb):
                quiz = candidate
                break
            if not judges.judges_agree(va, vb):
                judges.route_to_approval(f"quiz-disagreement-{slug}.json",
                                         json.dumps(candidate, indent=1), verdicts)
                print("[judge] disagreement -> approvals/")
                break  # never auto-land
            if attempt == 2:
                judges.route_to_approval(f"quiz-fail-{slug}.json",
                                         json.dumps(candidate, indent=1), verdicts)
                print("[judge] still failing after regen -> approvals/")
        if quiz is None:
            report.append({"subtopic": sub_id, "status": "approvals"})
            continue

        out_file = out_dir / f"statistics-{slug}-readout.json"
        out_file.write_text(json.dumps(quiz, indent=1, ensure_ascii=False) + "\n")
        print(f"[quiz] wrote {out_file}")
        report.append({"subtopic": sub_id, "status": "ok", "file": str(out_file)})
        time.sleep(2)  # free-tier throttle

    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
