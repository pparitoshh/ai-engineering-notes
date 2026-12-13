"""Studium orchestrator (notes phase): raw material -> standardized MD notes.

usage: run_book.py --book-images <dir-or-glob> --user-notes-images <dir>
                   [--book 'Practical Statistics for Data Scientists (2e)']
                   [--chapter 'ch-02 Data and Sampling Distributions']
                   [--book-slug psds] [--subject statistics]
                   [--chain text] [--skip-judges] [--dry-run]

Steps: adapters (OCR, cached) -> segmenter (taxonomy classification)
-> standardizer (his format, his notes priority) -> deterministic gates
(schema + grounding) -> two-judge gate -> one regen on fail -> approvals/
-> INDEX.md -> Supabase notes_index. Same-subtopic collisions route to an
LLM merge-plan approval (never a duplicate file).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from lib.common import (ensure_state_dirs, load_config, load_taxonomy,
                        new_source_id, sha1, title_key, today)
from lib import adapters, indexer, judges, grounding, standard, standardizer
from lib.segmenter import segment

REPO_ROOT = Path(__file__).resolve().parent.parent


def _glob_images(spec: str) -> list[str]:
    p = Path(spec)
    if p.is_dir():
        return sorted(str(f) for f in p.iterdir()
                      if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    import glob as g
    return sorted(g.glob(spec))


def _manifest_images(path: str) -> list[str]:
    return [l.strip() for l in Path(path).read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--book-images", default="")
    ap.add_argument("--user-notes-images", default="")
    ap.add_argument("--rejudge", default="", metavar="PAIR",
                    help="re-run the judge stage on already-landed notes/quizzes "
                         "with config judges.<PAIR> (e.g. strong_pair); no generation")
    ap.add_argument("--book", default="Practical Statistics for Data Scientists (2nd ed)")
    ap.add_argument("--chapter", default="")
    ap.add_argument("--book-slug", default="psds")
    ap.add_argument("--subject", default="statistics")
    ap.add_argument("--chain", default="text")
    ap.add_argument("--source-label", default="PSDS 2nd ed ch.2 (+ personal notes ")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip subtopics whose note file already exists")
    ap.add_argument("--only", default="",
                    help="comma-separated subtopic ids to process (e.g. the "
                         "acceptance scope); empty = all units")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-judges", action="store_true")
    args = ap.parse_args()

    if args.rejudge:
        from lib.rejudge import run_rejudge
        return run_rejudge(args.rejudge, dry_run=args.dry_run)
    if not args.book_images or not args.user_notes_images:
        ap.error("--book-images and --user-notes-images are required (unless --rejudge)")

    cfg = load_config()
    tax = load_taxonomy()
    ensure_state_dirs()
    threshold = cfg["segment_confidence_threshold"]
    max_units = cfg["max_units_per_source"]

    book_imgs = _manifest_images(args.book_images) \
        if args.book_images.endswith(".txt") else _glob_images(args.book_images)
    user_imgs = _manifest_images(args.user_notes_images) \
        if args.user_notes_images.endswith(".txt") else _glob_images(args.user_notes_images)
    if not book_imgs or not user_imgs:
        print("ERROR: no images found", file=sys.stderr)
        return 2

    print(f"[ocr] {len(book_imgs)} book pages, {len(user_imgs)} handwritten pages")
    t0 = time.time()

    def _progress(kind):
        def cb(i, n, cached):
            print(f"[ocr] {kind} page {i + 1}/{n}" + (" (cached)" if cached else ""), flush=True)
        return cb

    book_chunks = adapters.ocr_images(
        book_imgs, args.book, args.chapter,
        cache_dir=Path("state/ingest") / "book-ocr", on_page=_progress("book"))
    user_chunks = adapters.ocr_images(
        user_imgs, f"{args.book} — personal notes", "personal notes",
        cache_dir=Path("state/ingest") / "user-notes-ocr", on_page=_progress("user notes"))

    # group book pages into ~chunk_pages-page chunks (deterministic fallback)
    g = int(cfg["chunk_pages"])
    grouped = []
    for i in range(0, len(book_chunks), g):
        grp = book_chunks[i:i + g]
        text = "\n\n".join(c["text"] for c in grp)
        grouped.append(adapters.make_chunk(
            "scanned", args.book, args.chapter, grp[0]["page_from"],
            grp[-1]["page_to"], text))

    all_chunks = grouped + user_chunks
    print(f"[segment] {len(all_chunks)} chunks in ({time.time() - t0:.0f}s)")
    units, manifest = segment(all_chunks, tax, chain=args.chain,
                              max_units=max_units)
    (Path("state/manifests") / f"{manifest['source_hash']}.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"[segment] {len(units)} units -> "
          f"{[u.subtopic_id for u in units]}")
    for u in units:
        if u.confidence < threshold:
            print(f"[segment] LOW CONFIDENCE {u.title} ({u.confidence:.2f}) "
                  f"— flagged for chat confirmation")

    user_text = "\n\n".join(c["text"] for c in user_chunks)
    full_source = "\n\n".join(c["text"] for c in all_chunks)
    sources = [{"title": args.book, "detail": args.source_label + f"{today()})"}]

    skipped_low_conf = [u for u in units if u.confidence < threshold]
    for u in skipped_low_conf:
        print(f"[segment] SKIPPED low-confidence unit '{u.title}' "
              f"({u.confidence:.2f} < {threshold}) — flagged for chat confirmation, "
              "never silently placed")
    units = [u for u in units if u.confidence >= threshold]

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    if only:
        unknown = [s for s in only if not tax.find_subtopic(s)]
        if unknown:
            print(f"ERROR: --only ids not in taxonomy: {unknown}", file=sys.stderr)
            return 2
        dropped = [u.subtopic_id for u in units if u.subtopic_id not in only]
        units = [u for u in units if u.subtopic_id in only]
        print(f"[segment] --only {sorted(only)}: processing {len(units)}, "
              f"out of scope now: {dropped}")

    results = []
    for u in units:
        slug = tax.find_subtopic(u.subtopic_id).file_slug
        out = REPO_ROOT / args.subject / args.book_slug / f"{slug}.md"
        if args.skip_existing and out.exists():
            print(f"[note] {out.name} exists — skipped (--skip-existing)")
            continue
        corpus = full_source
        print(f"[note] {u.subtopic_id} -> {out.name}")

        final_note, det_issues, verdicts = None, [], []
        judge_issues: list[str] = []
        note = None
        for attempt in (1, 2):  # ONE regeneration allowed on failure
            if attempt == 2:
                print("[note] regenerating once after gate failure")
            note = standardizer.generate_note(
                u, tax, corpus, args.book_slug, sources, chain=args.chain,
                on_call=lambda m: print(f"[note] model: {m}"),
                feedback=(det_issues + judge_issues) if attempt == 2 else None,
                prior_note=note if attempt == 2 else None)
            det_issues = (standard.validate_note(note, tax)
                          + grounding.grounding_check(note, full_source))
            if det_issues:
                print(f"[gate] deterministic issues: {det_issues[:5]}")
                continue  # regen (attempt 2), else leave failing
            if args.skip_judges:
                final_note, verdicts = note, []
                break
            va, vb = judges.judge_note(note, full_source)
            verdicts = [va, vb]
            print(f"[judge] A={va.passed} B={vb.passed} "
                  f"issues={len(va.issues)}+{len(vb.issues)}")
            if va.passed and vb.passed and judges.judges_agree(va, vb):
                final_note = note
                break
            if not judges.judges_agree(va, vb):  # disagreement -> human review
                judges.route_to_approval(f"disagreement-{slug}.md", note, verdicts)
                print("[judge] judge disagreement -> approvals/")
                break  # never auto-land
            # agreed failure -> regen (attempt 2), carrying judge feedback
            judge_issues = [
                f"{v.judge}: {json.dumps(i, ensure_ascii=False)[:200]}"
                for v in verdicts for i in v.issues[:6]]
            if attempt == 2:
                break
        else:
            print("[gate] still failing after regen -> approvals/")

        if final_note is None:
            if verdicts and judges.judges_agree(*verdicts):
                judges.route_to_approval(f"fail-{slug}.md", note, verdicts)
            elif verdicts:
                judges.route_to_approval(f"disagreement-{slug}.md", note, verdicts)
            else:
                judges.route_to_approval(
                    f"fail-{slug}.md", note, [
                        judges.Verdict(judge="deterministic", model="code",
                                       passed=False, issues=det_issues)])
            continue

        if out.exists():
            # same subtopic = one file forever -> merge-plan approval
            judges.route_to_approval(
                f"merge-plan-{slug}.md", final_note, [],
                extra=f"Existing note: {out}\nNew material proposes content for "
                      "the same subtopic. Human merge-plan approval required.")
            print(f"[note] {out.name} exists -> merge-plan routed to approvals/")
            continue
        if not args.dry_run:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(final_note)
        results.append({"subtopic": u.subtopic_id,
                        "path": str(out.relative_to(REPO_ROOT)),
                        "confidence": u.confidence})

    if not args.dry_run and results:
        idx = indexer.write_subject_index(REPO_ROOT / args.subject)
        if idx:
            print(f"[index] {idx}")
        try:
            paths = [REPO_ROOT / r["path"] for r in results]
            n = indexer.register_notes(REPO_ROOT, paths)
            print(f"[supabase] {n} notes_index rows")
        except Exception as e:  # noqa: BLE001
            print(f"[supabase] registration FAILED: {str(e)[:200]}", file=sys.stderr)

    print(json.dumps({"notes": results, "units": len(units),
                      "manifest": manifest["source_hash"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
