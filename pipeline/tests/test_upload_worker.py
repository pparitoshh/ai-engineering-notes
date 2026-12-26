"""Offline tests for the worker helpers: job_progress.py and fetch_uploads.py."""
from __future__ import annotations

import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent
sys.path.insert(0, str(PIPELINE))

import fetch_uploads  # noqa: E402
import job_progress  # noqa: E402


# ------------------------------------------------------------ job_progress ---

@pytest.fixture
def receiver():
    """Tiny local HTTP server capturing PATCH requests (no external network)."""
    seen: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_PATCH(self):  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            seen.append({"method": "PATCH", "path": self.path,
                         "auth": self.headers.get("Authorization"),
                         "body": json.loads(body or b"{}")})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format, *args):  # noqa: A002 - keep test output quiet
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", seen
    srv.shutdown()


def test_progress_patch_sends_bearer_and_payload(receiver):
    url, seen = receiver
    p = job_progress.Progress("job-1", app_url=url, secret="s3cret")
    assert p.enabled
    p("ocr", "Reading pages (OCR) 1/2")
    p("ocr", "Reading pages (OCR) 1/2")  # identical consecutive -> deduped
    p("write", "Writing notes (1/1): Standard error")
    assert [s["path"] for s in seen] == ["/api/notes/jobs/job-1"] * 2
    assert all(s["auth"] == "Bearer s3cret" for s in seen)
    assert seen[0]["body"] == {"status": "ocr", "stage_detail": "Reading pages (OCR) 1/2"}
    assert seen[1]["body"]["status"] == "write"


def test_progress_disabled_without_config(monkeypatch):
    monkeypatch.delenv("MLQUEST_APP_URL", raising=False)
    monkeypatch.delenv("MLQUEST_CRON_SECRET", raising=False)
    p = job_progress.Progress("job-1")
    assert p.enabled is False
    p("ocr", "x")  # no-op, no exception
    assert job_progress.patch_job("job-1", {"status": "ocr"}) is False


def test_patch_job_never_raises_on_dead_host():
    assert job_progress.patch_job("job-1", {"status": "ocr"},
                                  app_url="http://127.0.0.1:9", secret="s", timeout=2) is False


def test_report_outcome_includes_full_result(monkeypatch):
    captured = {}
    monkeypatch.setattr(job_progress, "patch_job",
                        lambda job_id, payload, **k: captured.update(job=job_id, payload=payload) or True)
    outcome = {"status": "needs_approval", "summary": "1 item(s) need your review", "error": None,
               "approvals": [{"kind": "merge", "path": "statistics/psds/bootstrap.md",
                              "content": "full markdown", "diff": "+x"}]}
    assert job_progress.report_outcome(outcome, job_id="job-7") is True
    assert captured["job"] == "job-7"
    body = captured["payload"]
    assert body["status"] == "needs_approval"
    assert body["stage_detail"] == "1 item(s) need your review"
    assert body["result"]["approvals"][0]["content"] == "full markdown"
    assert body["error"] is None

    outcome_failed = {"status": "failed", "summary": "boom", "error": "boom"}
    job_progress.report_outcome(outcome_failed, job_id="job-8", status="failed")
    assert captured["payload"]["error"] == "boom"


def test_job_progress_cli_reports_missing_outcome(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(job_progress, "patch_job",
                        lambda job_id, payload, **k: captured.update(job=job_id, payload=payload) or True)
    monkeypatch.chdir(tmp_path)
    rc = job_progress.main(["--outcome", "outcome.json", "--job-id", "job-3"])
    assert rc == 0
    assert captured["payload"]["status"] == "failed"
    assert "could not read your files" in captured["payload"]["error"] or "before it could read your files" in captured["payload"]["error"]


def test_job_progress_cli_require_push_overrides_landed(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(job_progress, "patch_job",
                        lambda job_id, payload, **k: captured.update(job=job_id, payload=payload) or True)
    (tmp_path / "outcome.json").write_text(json.dumps(
        {"status": "landed", "summary": "1 note(s) added: X", "notes": [{"path": "statistics/psds/x.md"}]}))
    (tmp_path / "push_status.txt").write_text("failed")
    monkeypatch.chdir(tmp_path)
    job_progress.main(["--outcome", "outcome.json", "--job-id", "job-4", "--require-push"])
    assert captured["payload"]["status"] == "failed"
    assert "could not be pushed" in captured["payload"]["error"]
    (tmp_path / "push_status.txt").write_text("ok")
    job_progress.main(["--outcome", "outcome.json", "--job-id", "job-4", "--require-push"])
    assert captured["payload"]["status"] == "landed"


# ----------------------------------------------------------- fetch_uploads ---

def test_download_object_url_encodes_and_authenticates(monkeypatch):
    seen = {}

    class FakeResp:
        status = 200

        def read(self):
            return b"bytes"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        seen["url"] = req.full_url
        seen["auth"] = req.headers.get("Authorization")
        return FakeResp()

    monkeypatch.setattr(fetch_uploads.urlreq, "urlopen", fake_urlopen)
    data = fetch_uploads.download_object("https://proj.supabase.co", "service-key",
                                         "uid/jid/My Page (1).jpg")
    assert data == b"bytes"
    assert seen["url"] == ("https://proj.supabase.co/storage/v1/object/notes-uploads/"
                           "uid/jid/My%20Page%20%281%29.jpg")
    assert seen["auth"] == "Bearer service-key"


def test_fetch_maps_images_pdf_and_text(monkeypatch, tmp_path):
    calls = []

    def fake_dl(base_url, key, path, timeout=120):
        calls.append(path)
        return f"content:{path}".encode()

    monkeypatch.setattr(fetch_uploads, "download_object", fake_dl)
    payload = {
        "job_id": "job-1",
        "source_slug": "statistics/psds",
        "chapter_hint": "Ch 2",
        "text": "pasted notes",
        "files": [
            {"path": "u/j/page one.jpg", "name": "page one.jpg", "type": "image/jpeg", "size": 10},
            {"path": "u/j/page two.png", "name": "page two.png", "type": "image/png", "size": 10},
            {"path": "u/j/book.pdf", "name": "book.pdf", "type": "application/pdf", "size": 10},
            {"path": "u/j/extra.pdf", "name": "extra.pdf", "type": "application/pdf", "size": 10},
        ],
    }
    counts = fetch_uploads.fetch(payload, tmp_path / "uploads", "https://x", "k")
    assert counts == {"images": 2, "pdf": 1, "text": 1, "skipped": 1}
    assert (tmp_path / "uploads/images/page-01.jpg").read_bytes() == b"content:u/j/page one.jpg"
    assert (tmp_path / "uploads/images/page-02.png").exists()
    assert (tmp_path / "uploads/book.pdf").read_bytes() == b"content:u/j/book.pdf"
    assert (tmp_path / "uploads/text.txt").read_text() == "pasted notes"
    assert not (tmp_path / "uploads/extra.pdf").exists()
    assert len(calls) == 3


def test_fetch_text_only(monkeypatch, tmp_path):
    monkeypatch.setattr(fetch_uploads, "download_object",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no download expected")))
    counts = fetch_uploads.fetch({"text": "hello notes", "files": []}, tmp_path / "u", "https://x", "k")
    assert counts["text"] == 1 and (tmp_path / "u/text.txt").read_text() == "hello notes"


def test_fetch_uploads_cli_requires_payload(monkeypatch):
    monkeypatch.delenv("PAYLOAD", raising=False)
    assert fetch_uploads.main(["--dest", "uploads"]) == 2
