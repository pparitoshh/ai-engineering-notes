"""Studium upload runner: non-interactive wrapper over pipeline/lib for ML.Quest uploads.

usage:
  run_upload.py --source statistics/psds --images-dir DIR [--chapter 'hint']
  run_upload.py --source statistics/psds --pdf FILE
  run_upload.py --source statistics/psds --text 'raw text (or a .txt/.md file path)'
  run_upload.py --images-dir DIR --pdf FILE --text '...'   (all three combine in one job)
  run_upload.py --source statistics/psds --apply PLAN.json [--dry-run]
  [--book NAME] [--job-id ID] [--dry-run] [--skip-judges] [--out OUTCOME.json]

Stages are the same as run_book.py and reuse the same lib functions (no second
implementation of OCR / segment / standardize / judge / index):
  OCR (vision chain via adapters.ocr_images) -> segmenter.segment -> standardizer.generate_note
  -> deterministic gates (standard.validate_note + grounding.grounding_check)
  -> two-judge gate (judges.judge_note) with ONE regeneration on failure
  -> write to <subject>/<slug>/<subtopic>.md or a pending approval plan.

Rules (same as run_book):
- same subtopic = ONE note file: new material for an existing note becomes an
  approval plan (dated-section merge + diff), never an auto-merge;
- low-confidence units are listed in outcome["flagged"] and NOT placed;
- judge fail after one regen -> approvals/ file + a pending approval plan;
- --dry-run computes the same plan without writing note files.

Outcome (written with --out, also printed without the bulky content fields):
  {status: landed|needs_approval|failed, notes: [{path,title,subtopic}], flagged,
   approvals: [{kind, subtopic, title, path, existing, summary, issues, content,
                diff?, base_hash?}], error, summary, dry_run, ...}

--apply applies a stored approval plan (single plan, a list, or {approvals:[...]}):
- merge plans only write when the existing note still has the base_hash the plan
  was made from (never overwrites a user-edited note);
- plans are idempotent: re-applying the same content is a no-op, not an error.

Progress: with --job-id and MLQUEST_APP_URL + MLQUEST_CRON_SECRET in the env,
each stage transition PATCHes <app>/api/notes/jobs/<id> {status, stage_detail}.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlreq

sys.path.insert(0, str(Path(__file__).parent))

from lib import adapters, grounding, indexer, judges, segmenter, standard, standardizer  # noqa: E402
from lib.common import (APPROVALS_DIR, MANIFESTS_DIR, PIPELINE_DIR, ensure_state_dirs,  # noqa: E402
                        load_config, load_taxonomy, read_json, sha1, today, write_json)
from lib.llm import LLMError  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

_FM_RE = re.compile(r"\A---\n.*?\n---\n?", re.S)


class UploadError(Exception):
    """Plain-English, user-presentable failure (message is shown to the user)."""


# ------------------------------------------------------------- progress ---

class Progress:
    """Stage reporter: prints a line and (when configured) PATCHes the ML.Quest job."""

    def __init__(self, job_id: str = "", app_url: str | None = None, secret: str | None = None):
        self.job_id = job_id or ""
        self.app_url = (app_url if app_url is not None else os.environ.get("MLQUEST_APP_URL", "")).rstrip("/")
        self.secret = secret if secret is not None else os.environ.get("MLQUEST_CRON_SECRET", "")
        self._last = None

    @property
    def enabled(self) -> bool:
        return bool(self.job_id and self.app_url and self.secret)

    def __call__(self, status: str, detail: str = "") -> None:
        print(f"[{status}] {detail}", flush=True)
        if not self.enabled or self._last == (status, detail):
            return
        self._last = (status, detail)
        payload = {"status": status, "stage_detail": detail}
        req = urlreq.Request(
            f"{self.app_url}/api/notes/jobs/{self.job_id}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.secret}",
                     "User-Agent": "studium-notes-upload/1.0"},
            method="PATCH",
        )
        try:
            with urlreq.urlopen(req, timeout=15) as resp:
                resp.read()
        except Exception as e:  # noqa: BLE001 - progress must never kill the run
            print(f"[progress] PATCH failed: {type(e).__name__}", flush=True)


# --------------------------------------------------------------- errors ---

def human_error(err: BaseException) -> str:
    """Plain-English failure reason (never echoes a key; llm.py never puts keys in errors)."""
    if isinstance(err, UploadError):
        return str(err)
    msg = str(err)
    low = msg.lower()
    if isinstance(err, LLMError) or "all models failed" in low:
        return ("The free AI service is unavailable right now (every model in the chain failed). "
                "Your files are kept for 7 days — try again in a few minutes.")
    if "no key found" in low:
        return "The upload worker is missing an AI key — the pipeline owner needs to check the repo secrets."
    if isinstance(err, urlerror.URLError) or "timed out" in low:
        return "A network call during processing timed out — try again in a few minutes."
    return f"Processing failed: {msg[:200]}" if msg else f"Processing failed: {type(err).__name__}"


# ---------------------------------------------------------------- inputs ---

def collect_chunks(*, images_dir=None, pdf=None, text=None, book: str = "", chapter: str = "",
                   progress=None, cfg: dict | None = None) -> list[dict]:
    """Raw upload (images dir and/or PDF and/or pasted text) -> validated chunks."""
    cfg = cfg or load_config()
    chunks: list[dict] = []
    if images_dir:
        d = Path(images_dir)
        imgs = sorted(str(p) for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS) if d.is_dir() else []
        if not imgs:
            raise UploadError("No image files were found in the upload.")

        def on_page(i, n, cached):
            if progress:
                progress("ocr", f"Reading pages (OCR) {i + 1}/{n}")

        page_chunks = adapters.ocr_images(imgs, book, chapter, cache_dir=None, on_page=on_page)
        g = max(1, int(cfg.get("chunk_pages", 6)))
        for i in range(0, len(page_chunks), g):
            grp = page_chunks[i:i + g]
            txt = "\n\n".join(c["text"] for c in grp)
            chunks.append(adapters.make_chunk("scanned", book, chapter,
                                              grp[0]["page_from"], grp[-1]["page_to"], txt))
    if pdf:
        pdf_chunks = adapters.chunk_pdf(str(pdf), book)
        for c in pdf_chunks:
            chunks.append(adapters.make_chunk(c["source_type"], c["book"], chapter or c["chapter"],
                                              c["page_from"], c["page_to"], c["text"]))
    if text and str(text).strip():
        t = str(text)
        try:
            p = Path(t)
            if "\n" not in t and p.is_file():
                t = p.read_text()
        except OSError:
            pass
        chunks.extend(adapters.chunk_text(t, book, chapter or "pasted"))
    return chunks


# ---------------------------------------------------------- approval plans ---

def _demote_body(note_text: str) -> str:
    """Note body without front-matter/H1, with H2 demoted to H3 for a dated section."""
    body = _FM_RE.sub("", note_text, count=1).strip()
    out = []
    for line in body.splitlines():
        if re.match(r"^#\s+", line):
            continue  # H1 title is already in the merged note
        m = re.match(r"^##\s+(.+)$", line)
        if m:
            out.append(f"### {m.group(1).strip()}")
        else:
            out.append(line)
    return "\n".join(out).strip()


def build_merge(existing_text: str, new_note: str, rel_path: str, date: str | None = None):
    """Proposed merged file (existing + dated section) and its unified diff. Pure."""
    date = date or today()
    section = _demote_body(new_note)
    merged = (existing_text.rstrip()
              + f"\n\n---\n\n## Update {date} (from uploaded material)\n\n{section}\n")
    diff = "".join(difflib.unified_diff(
        existing_text.splitlines(keepends=True), merged.splitlines(keepends=True),
        fromfile="a/" + rel_path, tofile="b/" + rel_path, n=2))
    return merged, diff


def _judge_issues(verdicts) -> list[str]:
    out = []
    for v in verdicts:
        for i in (v.issues or [])[:6]:
            out.append(f"{v.judge} judge ({v.model}): {json.dumps(i, ensure_ascii=False)[:300]}")
    return out


def _verdict_text(verdicts) -> str:
    return " / ".join(f"{v.judge}: {'PASS' if v.passed else 'FAIL'} ({v.model})" for v in verdicts)


# ---------------------------------------------------------------- runner ---

def run_upload(source_slug: str, *, images_dir=None, pdf=None, text=None, chapter: str = "",
               book: str | None = None, job_id: str = "", dry_run: bool = False,
               skip_judges: bool = False, repo_root: Path | str | None = None,
               progress=None, cfg: dict | None = None) -> dict:
    """Run the pipeline stages for one upload job. Never raises: returns the outcome."""
    cfg = cfg or load_config()
    root = Path(repo_root) if repo_root else REPO_ROOT
    progress = progress or Progress(job_id=job_id)
    outcome: dict = {
        "status": "failed", "job_id": job_id, "source_slug": source_slug, "notes": [],
        "flagged": [], "approvals": [], "error": None, "summary": "", "dry_run": bool(dry_run),
        "units": 0, "chapter_hint": chapter,
    }
    t0 = time.time()
    try:
        subject, _, book_slug = (source_slug or "").partition("/")
        if not subject or not book_slug:
            raise UploadError("Pick a source (subject/book) for this upload.")
        tax_path = PIPELINE_DIR / "taxonomy" / f"{subject}.yaml"
        if not tax_path.exists():
            raise UploadError(
                f"No note taxonomy exists for subject '{subject}' yet — choose a source under "
                "a subject the pipeline knows (statistics).")
        tax = load_taxonomy(tax_path)
        ensure_state_dirs()
        book = book or f"{subject}/{book_slug}"
        threshold = float(cfg["segment_confidence_threshold"])
        max_units = int(cfg.get("max_units_per_source", 20))

        progress("ocr", "Reading pages (OCR)")
        chunks = collect_chunks(images_dir=images_dir, pdf=pdf, text=text, book=book,
                                chapter=chapter, progress=progress, cfg=cfg)
        if not chunks:
            raise UploadError("No readable text was found in the upload — try clearer photos or paste the text.")

        progress("segment", "Finding topics")
        units, manifest = segmenter.segment(chunks, tax, chain="text", max_units=max_units,
                                            on_call=lambda m: print(f"[segment] model: {m}", flush=True))
        write_json(MANIFESTS_DIR / f"{manifest['source_hash']}.json",
                   json.loads(json.dumps(manifest, indent=1, ensure_ascii=False)))
        print(f"[segment] {len(units)} units -> {[u.subtopic_id for u in units]}", flush=True)

        flagged = [u for u in units if u.confidence < threshold]
        outcome["flagged"] = [
            {"title": u.title, "subtopic_id": u.subtopic_id, "confidence": round(float(u.confidence), 2)}
            for u in flagged
        ]
        for u in flagged:
            print(f"[segment] LOW CONFIDENCE {u.title} ({u.confidence:.2f}) — flagged, not placed", flush=True)
        units = [u for u in units if u.confidence >= threshold]
        outcome["units"] = len(units)
        if not units and not flagged:
            raise UploadError("Couldn't find any topics from the notes taxonomy in this material.")

        full_source = "\n\n".join(c["text"] for c in chunks)
        sources = [{"title": book,
                    "detail": f"Uploaded {today()} via ML.Quest" + (f" — {chapter}" if chapter else "")}]
        approvals: list[dict] = []

        for idx, u in enumerate(units):
            sub = tax.find_subtopic(u.subtopic_id)
            if sub is None:
                print(f"[note] skipping unknown subtopic {u.subtopic_id}", flush=True)
                continue
            slug = sub.file_slug
            rel = f"{subject}/{book_slug}/{slug}.md"
            out = root / rel
            existing_text = out.read_text() if out.exists() else None
            progress("write", f"Writing notes ({idx + 1}/{len(units)}): {u.title}")
            print(f"[note] {u.subtopic_id} -> {rel}", flush=True)

            final_note, verdicts, det_issues, judge_issues = None, [], [], []
            note = None
            for attempt in (1, 2):  # ONE regeneration allowed on failure
                if attempt == 2:
                    print("[note] regenerating once after gate failure", flush=True)
                note = standardizer.generate_note(
                    u, tax, full_source, book_slug, sources, chain="text",
                    on_call=lambda m: print(f"[note] model: {m}", flush=True),
                    feedback=(det_issues + judge_issues) if attempt == 2 else None,
                    prior_note=note if attempt == 2 else None)
                det_issues = (standard.validate_note(note, tax)
                              + grounding.grounding_check(note, full_source))
                if det_issues:
                    print(f"[gate] deterministic issues: {det_issues[:5]}", flush=True)
                    continue
                if skip_judges:
                    final_note, verdicts = note, []
                    break
                progress("judging", f"Checking with 2 judges: {u.title}")
                va, vb = judges.judge_note(note, full_source)
                verdicts = [va, vb]
                print(f"[judge] A={va.passed} B={vb.passed} "
                      f"issues={len(va.issues)}+{len(vb.issues)}", flush=True)
                if va.passed and vb.passed and judges.judges_agree(va, vb):
                    final_note = note
                    break
                judge_issues = [
                    f"{v.judge}: {json.dumps(i, ensure_ascii=False)[:200]}"
                    for v in verdicts for i in v.issues[:6]]
                if not judges.judges_agree(va, vb):
                    break  # disagreement -> human review, never auto-land

            if final_note is not None:
                if existing_text is not None:
                    merged, diff = build_merge(existing_text, final_note, rel)
                    approvals.append({
                        "kind": "merge", "subtopic": u.subtopic_id, "title": u.title,
                        "path": rel, "existing": True, "issues": [], "verdicts": _verdict_text(verdicts),
                        "summary": (f"{rel} already covers '{u.subtopic_id}'. Proposed: append a dated "
                                    f"section 'Update {today()} (from uploaded material)' at the end. "
                                    "Nothing changes until you approve."),
                        "content": merged, "diff": diff, "base_hash": sha1(existing_text),
                    })
                    print(f"[note] {rel} exists -> merge-plan approval", flush=True)
                else:
                    if not dry_run:
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_text(final_note)
                    outcome["notes"].append({"path": rel, "title": u.title, "subtopic": u.subtopic_id})
                    print(f"[note] {'would write' if dry_run else 'wrote'} {rel}", flush=True)
                continue

            # gate failed after one regeneration (or judges disagreed) -> approval queue + plan
            issues = _judge_issues(verdicts) or list(det_issues[:6]) or ["quality gate failed"]
            agree = bool(verdicts) and judges.judges_agree(*verdicts)
            name = f"{'fail' if agree or not verdicts else 'disagreement'}-{slug}.md"
            try:
                if verdicts:
                    judges.route_to_approval(name, note or "", verdicts,
                                             extra=f"Upload job {job_id or '(local)'} — never auto-landed.")
                else:
                    judges.route_to_approval(
                        name, note or "",
                        [judges.Verdict(judge="deterministic", model="code", passed=False,
                                        issues=det_issues)],
                        extra=f"Upload job {job_id or '(local)'} — never auto-landed.")
            except Exception as e:  # noqa: BLE001 - approvals/ is local scratch in the cloud runner
                print(f"[approvals] could not write approvals file: {type(e).__name__}", flush=True)
            note_text = note or ""
            if existing_text is not None and note_text.strip():
                merged, diff = build_merge(existing_text, note_text, rel)
                approvals.append({
                    "kind": "merge", "subtopic": u.subtopic_id, "title": u.title,
                    "path": rel, "existing": True, "issues": issues, "verdicts": _verdict_text(verdicts),
                    "summary": (f"The quality gate did not pass the generated note for '{u.title}' "
                                f"({len(issues)} issue(s)). Approving appends it to {rel} as a dated "
                                "section anyway; discarding drops it."),
                    "content": merged, "diff": diff, "base_hash": sha1(existing_text),
                })
            else:
                approvals.append({
                    "kind": "judge", "subtopic": u.subtopic_id, "title": u.title,
                    "path": rel, "existing": False, "issues": issues, "verdicts": _verdict_text(verdicts),
                    "summary": (f"The quality gate did not pass the generated note for '{u.title}' "
                                f"({len(issues)} issue(s)). Approving writes it to {rel} anyway; "
                                "discarding drops it."),
                    "content": note_text,
                })
            print(f"[gate] {u.subtopic_id} needs approval ({len(issues)} issue(s))", flush=True)

        outcome["approvals"] = approvals
        if outcome["notes"]:
            if not dry_run:
                indexer.write_subject_index(root / subject)
                try:
                    n = indexer.register_notes(root, [root / n["path"] for n in outcome["notes"]])
                    print(f"[supabase] {n} notes_index rows", flush=True)
                except Exception as e:  # noqa: BLE001 - the app sync route is the backstop
                    print(f"[supabase] registration skipped: {str(e)[:160]}", flush=True)
            outcome["status"] = "landed"
        elif approvals or flagged:
            outcome["status"] = "needs_approval"
        else:
            raise UploadError("Nothing to place: no notes were produced from this material.")
        outcome["summary"] = summarize(outcome)
        outcome["seconds"] = round(time.time() - t0, 1)
        progress(outcome["status"], outcome["summary"])
        return outcome
    except Exception as err:  # noqa: BLE001 - always return a structured outcome
        outcome["status"] = "failed"
        outcome["error"] = human_error(err)
        outcome["summary"] = outcome["error"]
        outcome["seconds"] = round(time.time() - t0, 1)
        print(f"[error] {type(err).__name__}: {str(err)[:300]}", flush=True)
        progress("failed", outcome["error"])
        return outcome


def summarize(outcome: dict) -> str:
    notes = outcome.get("notes") or []
    approvals = outcome.get("approvals") or []
    flagged = outcome.get("flagged") or []
    bits = []
    if notes:
        titles = ", ".join(n.get("title") or n.get("path") for n in notes)
        bits.append(f"{len(notes)} note(s) added: {titles}")
    if approvals:
        bits.append(f"{len(approvals)} item(s) need your review")
    if flagged:
        bits.append(f"{len(flagged)} low-confidence topic(s) not placed")
    return " · ".join(bits) or "Nothing landed."


def public_outcome(outcome: dict) -> dict:
    """Outcome without the bulky approval content (for stdout/logs)."""
    out = dict(outcome)
    out["approvals"] = [
        {k: v for k, v in a.items() if k not in ("content", "diff")}
        for a in (outcome.get("approvals") or [])
    ]
    return out


# ----------------------------------------------------------- apply plans ---

def apply_plans(plans, repo_root: Path | str | None = None) -> dict:
    """Apply stored approval plans. Idempotent; never overwrites a changed note."""
    root = (Path(repo_root) if repo_root else REPO_ROOT).resolve()
    applied, refused = [], []
    for plan in plans or []:
        if not isinstance(plan, dict):
            refused.append({"path": "", "reason": "malformed plan"})
            continue
        rel = str(plan.get("path") or "")
        parts = Path(rel).parts
        target = (root / rel).resolve()
        valid = (rel.endswith(".md") and ".." not in parts and not Path(rel).is_absolute()
                 and str(target).startswith(str(root) + os.sep))
        if not valid:
            refused.append({"path": rel, "reason": "invalid note path"})
            continue
        content = str(plan.get("content") or "")
        if not content.strip():
            refused.append({"path": rel, "reason": "the plan has no note content"})
            continue
        title = plan.get("title") or rel
        if plan.get("existing"):
            if not target.exists():
                refused.append({"path": rel, "reason": "the existing note is gone — nothing written"})
                continue
            current = target.read_text()
            if current == content:
                applied.append({"path": rel, "title": title, "unchanged": True})
                continue
            if plan.get("base_hash") and sha1(current) != plan["base_hash"]:
                refused.append({"path": rel,
                                "reason": "the note changed since the plan was made — nothing overwritten; "
                                          "re-upload to get a fresh plan"})
                continue
        else:
            if target.exists():
                if target.read_text() == content:
                    applied.append({"path": rel, "title": title, "unchanged": True})
                    continue
                refused.append({"path": rel,
                                "reason": "a note with this name already exists — nothing overwritten"})
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        applied.append({"path": rel, "title": title})
    return {"ok": bool(applied) and not refused, "applied": applied, "refused": refused}


def finalize(repo_root: Path | str | None, paths: list[str]) -> None:
    """Rebuild per-subject INDEX.md + register the written notes in Supabase (best effort)."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    for subject in sorted({p.split("/")[0] for p in paths if p}):
        indexer.write_subject_index(root / subject)
    try:
        n = indexer.register_notes(root, [root / p for p in paths])
        print(f"[supabase] {n} notes_index rows", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[supabase] registration skipped: {str(e)[:160]}", flush=True)


def run_apply(plans, *, dry_run: bool = False, repo_root: Path | str | None = None,
              job_id: str = "", progress=None) -> dict:
    """Apply approval plans and return an outcome in the same shape as run_upload."""
    progress = progress or Progress(job_id=job_id)
    progress("write", "Applying your approved change")
    res = apply_plans(plans, repo_root=repo_root)
    paths = [a["path"] for a in res["applied"]]
    outcome = {
        "status": "landed" if res["ok"] else "failed", "job_id": job_id, "notes": res["applied"],
        "flagged": [], "approvals": [], "applied": res["applied"], "refused": res["refused"],
        "error": None, "summary": "", "dry_run": bool(dry_run),
    }
    if res["ok"] and not dry_run:
        finalize(repo_root, paths)
    if res["ok"]:
        outcome["summary"] = f"{len(paths)} note(s) updated: " + ", ".join(a.get("title", a["path"]) for a in res["applied"])
        outcome["notes"] = [{"path": a["path"], "title": a.get("title") or a["path"]} for a in res["applied"]]
    else:
        outcome["error"] = "; ".join(r.get("reason", "refused") for r in res["refused"]) \
            or "nothing could be applied"
        outcome["summary"] = outcome["error"]
    progress(outcome["status"], outcome["summary"])
    return outcome


# ------------------------------------------------------------------ CLI ---

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Studium upload runner (non-interactive)")
    ap.add_argument("--source", default="", help="<subject>/<book-slug>, e.g. statistics/psds")
    ap.add_argument("--images-dir", default="")
    ap.add_argument("--pdf", default="")
    ap.add_argument("--text", default="", help="literal text or a path to a .txt/.md file")
    ap.add_argument("--chapter", default="")
    ap.add_argument("--book", default="")
    ap.add_argument("--job-id", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-judges", action="store_true")
    ap.add_argument("--out", default="", help="write the full outcome JSON to this file")
    ap.add_argument("--apply", default="", help="apply a stored approval plan JSON")
    args = ap.parse_args(argv)

    if args.apply:
        data = read_json(Path(args.apply))
        if isinstance(data, dict):
            plans = data.get("approvals") if isinstance(data.get("approvals"), list) else (
                data.get("plans") if isinstance(data.get("plans"), list) else [data])
        elif isinstance(data, list):
            plans = data
        else:
            plans = []
        outcome = run_apply(plans, dry_run=args.dry_run, job_id=args.job_id)
    else:
        if not (args.images_dir or args.pdf or args.text):
            ap.error("one of --images-dir / --pdf / --text (or --apply) is required")
        outcome = run_upload(
            args.source, images_dir=args.images_dir or None, pdf=args.pdf or None,
            text=args.text or None, chapter=args.chapter, book=args.book or None,
            job_id=args.job_id, dry_run=args.dry_run, skip_judges=args.skip_judges)

    if args.out:
        write_json(Path(args.out), outcome)
    print(json.dumps(public_outcome(outcome), ensure_ascii=False, indent=1))
    return 0 if outcome.get("status") in ("landed", "needs_approval") else 1


if __name__ == "__main__":
    raise SystemExit(main())
