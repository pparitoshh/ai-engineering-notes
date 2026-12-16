"""Re-judge pass: run the strong judge pair over ALREADY-LANDED notes and quizzes.

usage: run_book.py --rejudge strong_pair [--dry-run]

- Pair = config `judges.strong_pair` (OpenCode Go CLI models; disabled by default
  so routine runs never touch it). Passing --rejudge <name> is the explicit opt-in.
- Read-only on artifacts: verdicts are written to state/verdicts/<name>/<kind>-<stem>.json.
  Disagreement or failure routes a review item to approvals/ — nothing is edited or
  deleted, nothing auto-lands.
- Resumable: a target whose verdict file already matches the artifact's content
  hash is skipped, so a run cut off by the OpenCode 5h/weekly window continues later.
- --dry-run lists targets offline (no model calls).
"""
from __future__ import annotations

import json
from pathlib import Path

from . import judges
from .common import (PIPELINE_DIR, REPO_ROOT, STATE_DIR, load_config, read_json,
                     sha1, write_json)
from .judges import VERDICT_CACHE_DIR
from .llm import _extract_json, chat_json, cli_run
from .standard import parse_front_matter

INGEST_SOURCE = STATE_DIR / "ingest" / "full-source.txt"


def _targets(pair: dict) -> list[tuple[str, str, Path]]:
    """(kind, label, path) for every landed note and quiz covered by the pair."""
    out: list[tuple[str, str, Path]] = []
    notes_root = REPO_ROOT / load_config()["notes_dir"]
    for md in sorted(notes_root.rglob("*.md")):
        if md.name == "INDEX.md":
            continue
        if parse_front_matter(md.read_text()):
            out.append(("note", md.relative_to(REPO_ROOT).as_posix(), md))
    quiz_glob = pair.get("quiz_glob")
    if quiz_glob:
        base = (PIPELINE_DIR / Path(quiz_glob).parent).resolve()
        for q in sorted(base.glob(Path(quiz_glob).name)):
            out.append(("quiz", q.relative_to(q.parents[2]).as_posix(), q))
    return out


def _runner_for(pair: dict, name: str = "strong_pair"):
    """Judge backend for the pair. Each role either names a config chain
    (roles.<role>.chain — API models, cached by content hash, no OpenCode Go)
    or keeps the legacy OpenCode CLI fields (model + opencode_bin)."""

    def chain_runner(role: str, system: str, user: str) -> tuple[dict, str]:
        chain_name = pair["roles"][role]["chain"]
        cache = VERDICT_CACHE_DIR / f"rejudge-{name}\x00{sha1(f'{role}\x00{system}\x00{user}')}.json"
        if cache.exists():
            cached = read_json(cache)
            return cached["parsed"], cached["model"]
        parsed, model = chat_json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            chain_name=chain_name, max_tokens=2000)
        write_json(cache, {"role": role, "model": model, "parsed": parsed})
        return parsed, model

    def cli_runner(role: str, system: str, user: str) -> tuple[dict, str]:
        model = pair["roles"][role]["model"]
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        raw = cli_run({"model": model, "bin": pair.get("opencode_bin", "~/.opencode/bin/opencode")}, messages)
        return _extract_json(raw), model

    roles = pair["roles"]
    if all("chain" in r for r in roles.values()):
        return chain_runner
    return cli_runner


def run_rejudge(name: str, dry_run: bool = False) -> int:
    judges_cfg = load_config()["judges"]
    pair = judges_cfg.get(name)
    if not isinstance(pair, dict) or "roles" not in pair:
        raise SystemExit(f"--rejudge {name}: no such judge pair in config judges.{name}")
    if not dry_run and set(pair["roles"]) != {"grounding", "pedagogy"}:
        raise SystemExit(f"--rejudge {name}: pair must define grounding + pedagogy roles")

    targets = _targets(pair)
    models = {r: (v.get("model") or f"chain:{v['chain']}") for r, v in pair["roles"].items()}
    if dry_run:
        print(json.dumps({"pair": name, "models": models,
                          "targets": [f"{k}:{l}" for k, l, _ in targets]}, indent=1))
        return 0

    source = INGEST_SOURCE.read_text()
    runner = _runner_for(pair)
    out_dir = STATE_DIR / "verdicts" / name
    report = []
    for kind, label, path in targets:
        text = path.read_text()
        digest = sha1(text)
        out_file = out_dir / f"{kind}-{path.stem}.json"
        if out_file.exists() and read_json(out_file).get("content_sha1") == digest:
            print(f"[rejudge] {label}: verdict current, skipped")
            report.append({"target": label, "status": "cached"})
            continue
        if kind == "quiz":
            va, vb = judges.judge_quiz(json.loads(text), source, runner=runner)
        else:
            va, vb = judges.judge_note(text, source, runner=runner)
        agree = judges.judges_agree(va, vb)
        ok = va.passed and vb.passed and agree
        write_json(out_file, {
            "target": label, "kind": kind, "pair": name, "content_sha1": digest,
            "judges": [{"judge": v.judge, "model": v.model, "pass": v.passed,
                        "issues": v.issues} for v in (va, vb)],
            "agree": agree, "all_pass": ok,
        })
        status = "pass" if ok else ("disagree" if not agree else "fail")
        print(f"[rejudge] {label}: A={va.passed}({va.model}) "
              f"B={vb.passed}({vb.model}) -> {status}")
        if not ok:
            judges.route_to_approval(
                f"rejudge-{name}-{kind}-{path.stem}.md", text, [va, vb],
                extra=f"Landed artifact {label} failed/disputed by re-judge pass "
                      f"'{name}'. Nothing was edited; human decision required.")
        report.append({"target": label, "status": status})
    print(json.dumps(report, indent=1))
    return 0
