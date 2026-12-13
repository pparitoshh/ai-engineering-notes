"""Derivative orchestrator: LLM-authored Python exercise notebooks per subtopic.

usage: generate_notebooks.py --note statistics/psds/bootstrap.md ... 
             --source-text state/ingest/full-source.txt
             --exercises-repo ../../studium-exercises
             --python ~/.venv-ex-path/bin/python (execution gate venv)

Flow per note: LLM authors exercises -> both judges -> (fail: ONE regen ->
still fail: approvals/) -> build notebook -> nbconvert --execute HARD GATE
(fail: ONE fix round -> still fail: report, never ships).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from lib import judges, notebooks
from lib.common import ensure_state_dirs, load_config, load_taxonomy, today
from lib.standard import parse_front_matter

EXERCISES_REPO_NAME = "studium-exercises"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", nargs="+", required=True,
                    help="note paths relative to the ai-engineering-notes repo")
    ap.add_argument("--source-text", required=True)
    ap.add_argument("--chain", default="text")
    ap.add_argument("--python", required=True, help="venv python for nbconvert")
    ap.add_argument("--exercises-repo", required=True,
                    help="local clone of the studium-exercises repo")
    args = ap.parse_args()

    cfg = load_config()
    tax = load_taxonomy()
    ensure_state_dirs()
    repo_root = Path(__file__).resolve().parent.parent
    source_text = Path(args.source_text).read_text()
    ex_repo = Path(args.exercises_repo).resolve()

    report = []
    for note_rel in args.notes:
        note_path = repo_root / note_rel
        note = note_path.read_text()
        fm = parse_front_matter(note)
        sub_id = (fm.get("subtopics") or [""])[0]
        sub = tax.find_subtopic(sub_id)
        sub_name = note.splitlines()[0].replace("# ML Notes: ", "")
        slug = sub.file_slug
        repo_path = f"{fm.get('subject')}/{fm.get('topic', '')}/{slug}.ipynb"
        print(f"[nb] {sub_id} -> {repo_path}")

        author, verdicts = None, []
        for attempt in (1, 2):
            author = notebooks.author_notebook_exercises(
                sub_name.split("—")[0].strip(), note, source_text,
                chain=args.chain, on_call=lambda m: print(f"[nb] model: {m}"))
            verdicts = list(judges.judge_notebook(author, source_text))
            va, vb = verdicts
            print(f"[judge] A={va.passed} B={vb.passed}")
            if va.passed and vb.passed and judges.judges_agree(va, vb):
                break
            if not judges.judges_agree(va, vb):
                judges.route_to_approval(f"nb-disagreement-{slug}.md",
                                         json.dumps(author, indent=1), verdicts)
                print("[judge] disagreement -> approvals/")
                author = None
                break
            if attempt == 1:
                print("[judge] agreed failure -> one regen")
            else:
                judges.route_to_approval(f"nb-fail-{slug}.md",
                                         json.dumps(author, indent=1), verdicts)
                print("[judge] still failing after regen -> approvals/")
                author = None
        if author is None:
            report.append({"note": note_rel, "status": "approvals"})
            continue

        nb = notebooks.build_notebook(author, sub_name, repo_path)
        out = ex_repo / repo_path
        notebooks.save_notebook(nb, out)
        ok, log = notebooks.execute_notebook(out, args.python)
        if not ok:  # ONE fix round: regenerate + re-execute
            print(f"[gate] execution failed — one fix round")
            author2 = notebooks.author_notebook_exercises(
                sub_name.split("—")[0].strip(), note, source_text,
                chain=args.chain)
            nb2 = notebooks.build_notebook(author2, sub_name, repo_path)
            out2 = ex_repo / repo_path
            notebooks.save_notebook(nb2, out2)
            ok, log2 = notebooks.execute_notebook(out2, args.python)
            if ok:
                out = out2
        if not ok:
            (Path("approvals") / f"{today()}-nb-execution-{slug}.txt").write_text(log)
            print(f"[gate] notebook still failing -> approvals/ + report")
            report.append({"note": note_rel, "status": "execution-gate-failed"})
            continue
        print(f"[gate] executed clean: {out}")
        report.append({"note": note_rel, "status": "ok", "path": str(out),
                       "repo_path": repo_path})
        time.sleep(2)  # free-tier throttle between generations

    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
