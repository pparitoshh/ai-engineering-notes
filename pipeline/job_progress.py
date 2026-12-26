"""ML.Quest job progress + result reporting for the notes-upload worker.

PATCH <MLQUEST_APP_URL>/api/notes/jobs/<job_id>
  Authorization: Bearer <MLQUEST_CRON_SECRET>   (worker-only; the app holds CRON_SECRET)
  body: {status?, stage_detail?, result?, error?}

The secret is read from the environment and NEVER printed. A failed PATCH only
prints its exception type — progress must never kill a pipeline run.

CLI (used by the workflow's final step, `if: always()`):
  job_progress.py --outcome outcome.json --job-id ID [--require-push] [--status S]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlreq


def configured(job_id: str = "", app_url: str | None = None, secret: str | None = None) -> bool:
    url = (app_url if app_url is not None else os.environ.get("MLQUEST_APP_URL", "")).rstrip("/")
    sec = secret if secret is not None else os.environ.get("MLQUEST_CRON_SECRET", "")
    return bool(job_id and url and sec)


def patch_job(job_id: str, payload: dict, app_url: str | None = None,
              secret: str | None = None, timeout: int = 20) -> bool:
    """PATCH one job row. Returns True on 2xx; never raises."""
    url = (app_url if app_url is not None else os.environ.get("MLQUEST_APP_URL", "")).rstrip("/")
    sec = secret if secret is not None else os.environ.get("MLQUEST_CRON_SECRET", "")
    if not (job_id and url and sec):
        return False
    req = urlreq.Request(
        f"{url}/api/notes/jobs/{job_id}",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {sec}",
                 "User-Agent": "studium-notes-upload/1.0"},
        method="PATCH",
    )
    try:
        with urlreq.urlopen(req, timeout=timeout) as resp:
            resp.read()
            return 200 <= resp.status < 300
    except Exception as e:  # noqa: BLE001 - progress must never kill the run
        print(f"[progress] PATCH failed: {type(e).__name__}", flush=True)
        return False


class Progress:
    """Stage reporter: prints a line and (when configured) PATCHes the ML.Quest job."""

    def __init__(self, job_id: str = "", app_url: str | None = None, secret: str | None = None):
        self.job_id = job_id or ""
        self.app_url = app_url
        self.secret = secret
        self._last = None

    @property
    def enabled(self) -> bool:
        return configured(self.job_id, self.app_url, self.secret)

    def __call__(self, status: str, detail: str = "") -> None:
        print(f"[{status}] {detail}", flush=True)
        if not self.enabled or self._last == (status, detail):
            return
        self._last = (status, detail)
        patch_job(self.job_id, {"status": status, "stage_detail": detail},
                  app_url=self.app_url, secret=self.secret)


def report_outcome(outcome: dict, job_id: str = "", status: str | None = None,
                   detail: str | None = None) -> bool:
    """Send the final job state (with the full result for the app's approval card)."""
    final = status or outcome.get("status") or "failed"
    payload: dict = {
        "status": final,
        "stage_detail": detail if detail is not None else (outcome.get("summary") or ""),
        "result": outcome,
        "error": outcome.get("error") if final == "failed" else None,
    }
    return patch_job(job_id, payload)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Report a notes-upload job outcome to ML.Quest")
    ap.add_argument("--outcome", default="outcome.json")
    ap.add_argument("--job-id", default=os.environ.get("JOB_ID", ""))
    ap.add_argument("--status", default="", help="override status")
    ap.add_argument("--stage-detail", default="", help="override stage detail")
    ap.add_argument("--require-push", action="store_true",
                    help="if push_status.txt is not 'ok', a landed outcome is reported failed")
    ap.add_argument("--push-status", default="push_status.txt")
    args = ap.parse_args(argv)

    job_id = args.job_id or os.environ.get("JOB_ID", "")
    if not job_id:
        print("[progress] no job id — nothing to report", flush=True)
        return 0
    p = Path(args.outcome)
    if not p.exists():
        msg = ("The upload worker stopped before it could read your files — "
               "the storage download failed. Try uploading again.")
        patch_job(job_id, {"status": "failed", "stage_detail": msg, "error": msg})
        print(f"[progress] reported failed: {msg}", flush=True)
        return 0
    outcome = json.loads(p.read_text())
    status = args.status or outcome.get("status") or "failed"
    detail = args.stage_detail or outcome.get("summary") or ""
    if args.require_push and status == "landed":
        sp = Path(args.push_status)
        pushed = sp.exists() and sp.read_text().strip() == "ok"
        if not pushed:
            detail = ("Your notes were written but could not be pushed to GitHub "
                      "(conflict or push limit) — try again.")
            patch_job(job_id, {"status": "failed", "stage_detail": detail,
                               "result": outcome, "error": detail})
            print(f"[progress] reported failed: {detail}", flush=True)
            return 0
    ok = report_outcome(outcome, job_id=job_id, status=status, detail=detail)
    print(f"[progress] reported {status} -> {'ok' if ok else 'not sent'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
