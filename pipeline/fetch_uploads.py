"""Worker helper: download an upload job's files from Supabase Storage.

usage: fetch_uploads.py --dest uploads --payload-env PAYLOAD

PAYLOAD (env) holds the repository_dispatch client_payload JSON:
  {job_id, files: [{path, name, type, size}], source_slug, chapter_hint, text}

Writes:
  <dest>/images/<safe name>   image files (jpg/jpeg/png/webp), in payload order
  <dest>/book.pdf             the PDF (at most one per job)
  <dest>/text.txt             pasted text

Bucket: notes-uploads (private). Auth: SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY
from the environment; values are NEVER printed. Files are downloaded via the
Storage REST API with the service-role key (the worker has no user session).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib import parse as urlparse
from urllib import request as urlreq

BUCKET = "notes-uploads"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def download_object(base_url: str, key: str, storage_path: str, timeout: int = 120) -> bytes:
    url = f"{base_url.rstrip('/')}/storage/v1/object/{BUCKET}/" + \
        "/".join(urlparse.quote(seg) for seg in storage_path.split("/"))
    req = urlreq.Request(url, headers={
        "Authorization": f"Bearer {key}", "apikey": key,
        "User-Agent": "studium-notes-upload/1.0"})
    with urlreq.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch(payload: dict, dest: Path, base_url: str, key: str) -> dict:
    """Download payload files into dest. Returns counts per kind."""
    dest.mkdir(parents=True, exist_ok=True)
    counts = {"images": 0, "pdf": 0, "text": 0, "skipped": 0}
    img_i = 0
    for f in payload.get("files") or []:
        path = str(f.get("path") or "")
        name = str(f.get("name") or path.split("/")[-1])
        ctype = str(f.get("type") or "")
        ext = Path(name).suffix.lower()
        if not path:
            counts["skipped"] += 1
            continue
        if ext in IMG_EXTS or ctype.startswith("image/"):
            data = download_object(base_url, key, path)
            img_i += 1
            (dest / "images").mkdir(parents=True, exist_ok=True)
            (dest / "images" / f"page-{img_i:02d}{ext if ext in IMG_EXTS else '.jpg'}").write_bytes(data)
            counts["images"] += 1
        elif ext == ".pdf" or ctype == "application/pdf":
            if counts["pdf"]:
                counts["skipped"] += 1
                continue
            data = download_object(base_url, key, path)
            (dest / "book.pdf").write_bytes(data)
            counts["pdf"] += 1
        else:
            counts["skipped"] += 1
    text = payload.get("text") or ""
    if isinstance(text, str) and text.strip():
        (dest / "text.txt").write_text(text)
        counts["text"] = 1
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download upload job files from Supabase Storage")
    ap.add_argument("--dest", default="uploads")
    ap.add_argument("--payload-env", default="PAYLOAD",
                    help="env var holding the dispatch client_payload JSON")
    args = ap.parse_args(argv)
    raw = os.environ.get(args.payload_env, "")
    if not raw:
        print(f"ERROR: env {args.payload_env} is empty", file=sys.stderr)
        return 2
    payload = json.loads(raw)
    base_url = os.environ.get("SUPABASE_URL") or os.environ.get("NEXT_PUBLIC_SUPABASE_URL") or ""
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not base_url or not key:
        print("ERROR: SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY missing", file=sys.stderr)
        return 2
    counts = fetch(payload, Path(args.dest), base_url, key)
    print(f"[fetch] {counts['images']} image(s), {counts['pdf']} pdf, {counts['text']} text"
          + (f", {counts['skipped']} skipped" if counts["skipped"] else ""), flush=True)
    if counts["images"] == 0 and counts["pdf"] == 0 and counts["text"] == 0:
        print("ERROR: the job payload had no downloadable files", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
