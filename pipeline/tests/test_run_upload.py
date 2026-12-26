"""Offline tests for pipeline/run_upload.py (no network, faked OCR/LLM/models)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(PIPELINE.parent))

import run_upload  # noqa: E402
from lib import adapters, judges, segmenter, standard, standardizer  # noqa: E402
from lib.common import sha1  # noqa: E402
from lib.llm import LLMError  # noqa: E402
from lib.segmenter import TopicUnit  # noqa: E402

SOURCE = ("The standard error of the mean is SE = s / sqrt(n). It describes how much the "
          "sample mean varies from sample to sample. With s = 10 and n = 25 the standard "
          "error is 2.")


# ------------------------------------------------------------------ helpers ---

def sample_note(subtopic_name="Standard error", subtopic="standard-error",
                topic="sampling-distribution", sources=None):
    """A valid note rendered with the real template."""
    return standard.render_note({
        "subject": "statistics", "topic_id": topic, "subtopic_ids": [subtopic],
        "sources": sources or [{"title": "statistics/psds", "detail": "Uploaded via ML.Quest"}],
        "updated": "2026-12-26", "folder": "statistics/psds",
        "subtopic_name": subtopic_name, "key_concepts": "SE = s / sqrt(n)",
        "core_concept": ("The standard error of the mean is SE = s / sqrt(n). It describes how "
                         "much the sample mean varies from sample to sample."),
        "mental_model_intro": "spread of individuals vs spread of the sample mean",
        "mental_model_left_header": "Standard deviation",
        "mental_model_right_header": "Standard error",
        "mental_model_rows": [["spread of values", "spread of the sample mean"],
                              ["s", "s / sqrt(n)"]],
        "concept_sections": [{"title": "Formula", "body": "SE = s / sqrt(n) with s = 10 and n = 25.",
                              "code": None, "code_lang": None,
                              "bullets": ["His sketch of the sampling distribution."]}],
        "worked_example": "With s = 10 and n = 25 the standard error is 2.",
        "self_checks": [f"Self-check question {i}?" for i in range(1, 7)],
    })


def unit(subtopic_id="standard-error", title="Standard error", confidence=0.95):
    return TopicUnit(title=title, subtopic_id=subtopic_id, confidence=confidence,
                     chunk_hashes=["abc123def456"], pages=[1])


def verdicts(a_pass=True, b_pass=True, issues=None):
    issues = issues or []
    return (
        judges.Verdict(judge="grounding", model="fake-a", passed=a_pass, issues=issues),
        judges.Verdict(judge="pedagogy", model="fake-b", passed=b_pass, issues=issues),
    )


class Harness:
    def __init__(self):
        self.events = []
        self.calls = {"ocr": [], "segment": 0, "generate": [], "judge": 0, "register": []}
        self.units = [unit()]
        self.note_fn = lambda u, attempt, feedback, prior, sources: sample_note(sources=sources)
        self.verdicts_fn = lambda note, attempt: verdicts()


def install(monkeypatch, tmp_path, harness):
    """Patch the shared lib functions used by run_upload (and run_book)."""
    monkeypatch.setattr(run_upload, "MANIFESTS_DIR", tmp_path / "manifests")
    monkeypatch.setattr(judges, "APPROVALS_DIR", tmp_path / "approvals")

    def fake_ocr(image_paths, book, chapter="", cache_dir=None, page_start=1, on_page=None):
        harness.calls["ocr"].append(list(image_paths))
        out = []
        for i, img in enumerate(image_paths):
            if on_page:
                on_page(i, len(image_paths), False)
            out.append(adapters.make_chunk("scanned", book, chapter, page_start + i,
                                           page_start + i, f"page {i + 1}: {SOURCE}"))
        return out

    def fake_segment(chunks, tax, chain="text", max_units=20, on_call=None):
        harness.calls["segment"] += 1
        harness.calls["chunks"] = chunks
        units = [u for u in harness.units if tax.find_subtopic(u.subtopic_id)]
        manifest = {
            "source_hash": sha1("|".join(c["hash"] for c in chunks))[:16],
            "book": chunks[0]["book"], "chapter": chunks[0]["chapter"], "model_used": "fake",
            "chunk_count": len(chunks),
            "units": [{"title": u.title, "subtopic_id": u.subtopic_id,
                       "confidence": u.confidence, "pages": u.pages,
                       "chunk_hashes": u.chunk_hashes} for u in units],
            "low_confidence": [u.title for u in units if u.confidence < 0.7],
        }
        return units, manifest

    def fake_generate(u, tax, corpus, book_slug, sources, chain="text", on_call=None,
                      feedback=None, prior_note=None):
        harness.calls["generate"].append({"subtopic": u.subtopic_id, "attempt": len(harness.calls["generate"]) + 1,
                                          "feedback": feedback, "prior_note": prior_note,
                                          "sources": sources})
        return harness.note_fn(u, len(harness.calls["generate"]), feedback, prior_note, sources)

    def fake_judge(note_text, source_text):
        harness.calls["judge"] += 1
        return harness.verdicts_fn(note_text, harness.calls["judge"])

    monkeypatch.setattr(adapters, "ocr_images", fake_ocr)
    monkeypatch.setattr(segmenter, "segment", fake_segment)
    monkeypatch.setattr(standardizer, "generate_note", fake_generate)
    monkeypatch.setattr(judges, "judge_note", fake_judge)

    def fake_register(repo_root, note_paths):
        harness.calls["register"].append([str(p) for p in note_paths])
        return len(note_paths)

    monkeypatch.setattr(run_upload.indexer, "register_notes", fake_register)

    def progress(status, detail=""):
        harness.events.append((status, detail))

    return progress


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "statistics" / "psds").mkdir(parents=True)
    (r / "statistics" / "psds" / "keep.md").write_text(
        "---\nsubject: statistics\ntopic: sampling-distribution\nsubtopics: ['bootstrap']\n"
        "sources:\n  - title: t\n    detail: d\nupdated: 2026-12-13\n---\n\n"
        "# ML Notes: bootstrap — Bootstrap sample\n\n## 1. Core Concept\n\nExisting.\n")
    return r


@pytest.fixture
def images(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    for name in ("page-01.jpg", "page-02.jpg"):
        (d / name).write_bytes(b"\xff\xd8\xff\xd9")  # faked bytes: OCR is patched
    return d


@pytest.fixture
def harness(monkeypatch, tmp_path):
    h = Harness()
    h.progress = install(monkeypatch, tmp_path, h)
    h.approvals = tmp_path / "approvals"
    return h


# ------------------------------------------------------------------- tests ---

def test_landed_writes_note_indexes_and_reports_progress(harness, repo, images):
    out = run_upload.run_upload("statistics/psds", images_dir=str(images), chapter="Sampling",
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "landed", out
    assert out["notes"] == [{"path": "statistics/psds/standard-error.md",
                             "title": "Standard error", "subtopic": "standard-error"}]
    note = (repo / "statistics/psds/standard-error.md").read_text()
    assert standard.validate_note(note) == []
    idx = (repo / "statistics/INDEX.md").read_text()
    assert "psds/standard-error.md" in idx and "psds/keep.md" in idx
    assert harness.calls["ocr"] == [[str(images / "page-01.jpg"), str(images / "page-02.jpg")]]
    assert harness.calls["segment"] == 1 and harness.calls["judge"] == 1
    statuses = [s for s, _ in harness.events]
    assert statuses[:2] == ["ocr", "ocr"] and "segment" in statuses and "write" in statuses
    assert "judging" in statuses and statuses[-1] == "landed"
    assert harness.calls["register"] == [[str(repo / "statistics/psds/standard-error.md")]]
    assert "1 note(s) added" in out["summary"]


def test_low_confidence_unit_flagged_not_placed(harness, repo, images):
    harness.units = [unit(confidence=0.42, title="Bootstrap maybe")]
    out = run_upload.run_upload("statistics/psds", images_dir=str(images),
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "needs_approval"
    assert out["notes"] == [] and out["approvals"] == []
    assert out["flagged"] == [{"title": "Bootstrap maybe", "subtopic_id": "standard-error",
                               "confidence": 0.42}]
    assert not (repo / "statistics/psds/standard-error.md").exists()
    assert harness.calls["generate"] == []


def test_existing_note_gets_merge_plan_never_auto_merged(harness, repo, images):
    existing = repo / "statistics/psds/standard-error.md"
    existing.write_text(sample_note() + "\n<!-- my own edit -->\n")
    before = existing.read_text()
    out = run_upload.run_upload("statistics/psds", images_dir=str(images),
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "needs_approval"
    assert out["notes"] == []
    assert existing.read_text() == before  # never auto-merged
    plan = out["approvals"][0]
    assert plan["kind"] == "merge" and plan["existing"] is True
    assert plan["path"] == "statistics/psds/standard-error.md"
    assert plan["base_hash"] == sha1(before)
    assert "<!-- my own edit -->" in plan["content"]
    assert "## Update " in plan["content"] and "(from uploaded material)" in plan["content"]
    assert "### 1. Core Concept" in plan["content"]  # H2 demoted inside the dated section
    assert plan["diff"].startswith("--- a/statistics/psds/standard-error.md")
    assert "+## Update " in plan["diff"] and "already covers" in plan["summary"]
    assert "need your review" in out["summary"]


def test_judge_failure_needs_approval_and_approvals_file(harness, repo, images):
    harness.verdicts_fn = lambda note, attempt: verdicts(
        a_pass=False, b_pass=False, issues=["ungrounded claim: SE always halves"])
    out = run_upload.run_upload("statistics/psds", images_dir=str(images), job_id="job-1",
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "needs_approval"
    assert out["notes"] == []
    assert len(harness.calls["generate"]) == 2  # one regeneration only
    assert harness.calls["judge"] == 2
    plan = out["approvals"][0]
    assert plan["kind"] == "judge" and plan["existing"] is False
    assert any("ungrounded claim" in i for i in plan["issues"])
    assert standard.validate_note(plan["content"]) == []
    assert "did not pass" in plan["summary"]
    files = list(harness.approvals.glob("*-fail-standard-error.md"))
    assert len(files) == 1 and "job-1" in files[0].read_text()
    assert not (repo / "statistics/psds/standard-error.md").exists()


def test_judge_disagreement_never_auto_lands(harness, repo, images):
    harness.verdicts_fn = lambda note, attempt: verdicts(a_pass=True, b_pass=False,
                                                         issues=["pedagogy: confusing example"])
    out = run_upload.run_upload("statistics/psds", images_dir=str(images),
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "needs_approval" and out["notes"] == []
    assert len(harness.calls["generate"]) == 1  # disagreement -> human review, no regen loop
    assert list(harness.approvals.glob("*-disagreement-standard-error.md"))
    assert out["approvals"][0]["kind"] == "judge"


def test_regeneration_once_fixes_deterministic_gate(harness, repo, images):
    bad = sample_note().replace("6. Self-check question 6?\n", "").replace("5. Self-check question 5?\n", "")
    assert any("self-check" in i for i in standard.validate_note(bad))

    def note_fn(u, attempt, feedback, prior, sources):
        return bad if attempt == 1 else sample_note(sources=sources)

    harness.note_fn = note_fn
    out = run_upload.run_upload("statistics/psds", images_dir=str(images),
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "landed"
    assert len(harness.calls["generate"]) == 2
    assert harness.calls["generate"][1]["feedback"], "gate feedback passed into regeneration"
    assert harness.calls["generate"][1]["prior_note"] == bad
    assert harness.calls["judge"] == 1


def test_text_mode_offline_chunks_text(harness, repo):
    out = run_upload.run_upload("statistics/psds", text=f"Pasted notes. {SOURCE}",
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "landed"
    chunks = harness.calls["chunks"]
    assert chunks and all(c["source_type"] == "text" for c in chunks)
    assert chunks[0]["chapter"] == "pasted"
    assert SOURCE[:20] in chunks[0]["text"]


def test_pdf_mode_uses_chunk_pdf(monkeypatch, harness, repo, tmp_path):
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(b"%PDF-fake")

    def fake_pdf(pdf_path, book, chapters=None, chunk_chars=9000):
        return [adapters.make_chunk("pdf", book, "ch 1", 1, 2, f"PDF text. {SOURCE}")]

    monkeypatch.setattr(adapters, "chunk_pdf", fake_pdf)
    out = run_upload.run_upload("statistics/psds", pdf=str(pdf), chapter="Ch 1 hint",
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "landed"
    chunks = harness.calls["chunks"]
    assert chunks[0]["source_type"] == "pdf" and chunks[0]["chapter"] == "Ch 1 hint"
    assert chunks[0]["page_from"] == 1 and chunks[0]["page_to"] == 2


def test_ai_down_returns_plain_failure(monkeypatch, harness, repo, images):
    def boom(*a, **k):
        raise LLMError("all models failed -> HTTP 429")

    monkeypatch.setattr(adapters, "ocr_images", boom)
    out = run_upload.run_upload("statistics/psds", images_dir=str(images), job_id="j9",
                                repo_root=repo, progress=harness.progress)
    assert out["status"] == "failed"
    assert "free AI service is unavailable" in out["error"]
    assert out["notes"] == [] and out["approvals"] == []
    assert harness.events[-1][0] == "failed"


def test_unknown_subject_taxonomy_fails_plainly(harness, repo):
    out = run_upload.run_upload("sql/queries", text="SELECT 1", repo_root=repo,
                                progress=harness.progress)
    assert out["status"] == "failed"
    assert "No note taxonomy" in out["error"]


def test_empty_images_dir_fails(harness, repo, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    out = run_upload.run_upload("statistics/psds", images_dir=str(empty), repo_root=repo,
                                progress=harness.progress)
    assert out["status"] == "failed" and "No image files" in out["error"]


def test_apply_plans_refuses_changed_note_and_is_idempotent(harness, repo, images):
    existing = repo / "statistics/psds/standard-error.md"
    existing.write_text(sample_note())
    out = run_upload.run_upload("statistics/psds", images_dir=str(images), repo_root=repo,
                                progress=harness.progress)
    plan = out["approvals"][0]
    assert plan["kind"] == "merge"

    # user edits the note after the plan was made -> refuse, never overwrite
    edited = existing.read_text() + "\n<!-- edited later -->\n"
    existing.write_text(edited)
    res = run_upload.apply_plans([plan], repo_root=repo)
    assert res["ok"] is False and res["applied"] == []
    assert "changed since the plan was made" in res["refused"][0]["reason"]
    assert existing.read_text() == edited

    # fresh plan -> applies, and re-applying is a no-op
    out2 = run_upload.run_upload("statistics/psds", images_dir=str(images), repo_root=repo,
                                 progress=harness.progress)
    plan2 = out2["approvals"][0]
    res2 = run_upload.apply_plans([plan2], repo_root=repo)
    assert res2["ok"] is True and res2["applied"][0]["path"] == plan2["path"]
    merged = existing.read_text()
    assert merged == plan2["content"]
    res3 = run_upload.apply_plans([plan2], repo_root=repo)
    assert res3["ok"] is True and res3["applied"][0]["unchanged"] is True
    assert existing.read_text() == merged


def test_run_apply_writes_note_and_indexes(harness, repo, tmp_path):
    harness.verdicts_fn = lambda note, attempt: verdicts(
        a_pass=False, b_pass=False, issues=["judge: weak worked example"])
    out = run_upload.run_upload("statistics/psds", text=f"Pasted. {SOURCE}", repo_root=repo,
                                progress=harness.progress)
    plan = out["approvals"][0]
    res = run_upload.run_apply([plan], repo_root=repo, progress=harness.progress)
    assert res["status"] == "landed", res
    target = repo / plan["path"]
    assert target.read_text() == plan["content"]
    assert "psds/standard-error.md" in (repo / "statistics/INDEX.md").read_text()
    # a second apply of the same plan is idempotent (not "already exists" failure)
    again = run_upload.run_apply([plan], repo_root=repo, progress=harness.progress)
    assert again["status"] == "landed"
    # a different note for the same path is refused
    other = dict(plan, content=plan["content"] + "\n<!-- different -->\n")
    refused = run_upload.run_apply([other], repo_root=repo, progress=harness.progress)
    assert refused["status"] == "failed" and "already exists" in refused["error"]


def test_apply_plans_rejects_path_traversal(harness, repo):
    res = run_upload.apply_plans([{"path": "../evil.md", "content": "x", "existing": False}],
                                 repo_root=repo)
    assert res["ok"] is False and res["refused"][0]["reason"] == "invalid note path"
    assert not (repo.parent / "evil.md").exists()


def test_safe_hint_removes_yaml_breakers():
    assert run_upload.safe_hint("E2E text: peeking") == "E2E text - peeking"
    assert run_upload.safe_hint("  Chapter 3:\nPeeking  #2  ") == "Chapter 3 - Peeking - 2"
    assert run_upload.safe_hint(None) == ""
    assert run_upload.safe_hint("x" * 200, 20) == "x" * 20


def test_chapter_hint_with_colon_still_lands_valid_note(harness, repo, images):
    """A user chapter hint like 'Chapter 3: Peeking' must not break the note front-matter."""
    out = run_upload.run_upload("statistics/psds", images_dir=str(images),
                                chapter="Chapter 3: Peeking", repo_root=repo,
                                progress=harness.progress)
    assert out["status"] == "landed", out
    note = (repo / "statistics/psds/standard-error.md").read_text()
    assert standard.validate_note(note) == []
    assert "Chapter 3 - Peeking" in note and "Chapter 3: Peeking" not in note
    # the same sanitized hint reached the generator's source detail
    assert harness.calls["generate"][0]["sources"][0]["detail"].endswith("— Chapter 3 - Peeking")


def test_dry_run_matches_run_book_plan(monkeypatch, harness, repo, images, tmp_path, capsys):
    """The same material -> the same plan (note path + unit count) as run_book --dry-run."""
    import run_book

    # a subtopic with no note file in the real repo (so run_book's same-dry-run gate sees a new note)
    harness.units = [unit(subtopic_id="peeking", title="Peeking")]
    harness.note_fn = lambda u, attempt, feedback, prior, sources: sample_note(
        subtopic_name="Peeking", subtopic="peeking", topic="hypothesis-testing", sources=sources)
    d = run_upload.run_upload("statistics/psds", images_dir=str(images), chapter="Sampling",
                              repo_root=repo, dry_run=True, progress=harness.progress)
    assert d["status"] == "landed" and d["dry_run"] is True
    assert not (repo / "statistics/psds/peeking.md").exists()

    # run_book.main with the same fakes, cwd pinned so its relative state/ writes stay in tmp
    work = tmp_path / "work"
    (work / "state" / "manifests").mkdir(parents=True)
    monkeypatch.chdir(work)
    monkeypatch.setattr(run_book, "segment", segmenter.segment)
    monkeypatch.setattr(sys, "argv", ["run_book.py", "--book-images", str(images),
                                      "--user-notes-images", str(images),
                                      "--subject", "statistics", "--book-slug", "psds",
                                      "--chapter", "Sampling", "--dry-run"])
    assert run_book.main() == 0
    captured = capsys.readouterr().out
    out = json.loads(captured[captured.rindex('{\n "notes"'):])
    rb_notes = [n["path"] for n in out["notes"]]
    assert rb_notes == [n["path"] for n in d["notes"]] == ["statistics/psds/peeking.md"]
    assert out["units"] == d["units"] == 1
    assert out["manifest"]
