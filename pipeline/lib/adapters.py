"""Ingest adapters: turn raw material into validated chunks with metadata.

Every run emits chunks: {source_type, book, chapter, page_from, page_to,
hash, text}. The content hash is the cache key — re-feeding processed
material is a no-op (checked in run_book).
"""
from __future__ import annotations

import re
from pathlib import Path

from .common import sha1, validate_chunks
from .llm import transcribe_image


def make_chunk(source_type: str, book: str, chapter: str, page_from: int,
               page_to: int, text: str) -> dict:
    return {
        "source_type": source_type,
        "book": book,
        "chapter": chapter,
        "page_from": page_from,
        "page_to": page_to,
        "hash": sha1(text),
        "text": text,
    }


# ------------------------------------------------------------- images ---

def load_image_manifest(path: Path) -> list[dict]:
    """Image files + their cache file paths, in the given order."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in exts) if path.is_dir() else [path]
    return [{"path": p} for p in files]


def ocr_images(image_paths: list[str], book: str, chapter: str = "",
               cache_dir: Path | None = None, page_start: int = 1,
               on_page=None) -> list[dict]:
    """Vision-chain OCR of page photos -> one chunk per image (cached).

    on_page(i, total, cached) is called per page for progress reporting.
    """
    chunks = []
    n = len(image_paths)
    for i, img in enumerate(image_paths):
        cache_file = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / f"{sha1(img)[:12]}.txt"
        if cache_file and cache_file.exists():
            text = cache_file.read_text()
            on_page and on_page(i, n, True)
        else:
            text, _model = transcribe_image(img)
            if cache_file:
                cache_file.write_text(text)
            on_page and on_page(i, n, False)
        if text.strip():
            chunks.append(make_chunk("scanned", book, chapter, page_start + i,
                                     page_start + i, text))
    errors = validate_chunks(chunks)
    if errors:
        raise ValueError(f"image OCR produced invalid chunks: {errors}")
    return chunks


# --------------------------------------------------------------- text ---

def chunk_text(text: str, book: str, chapter: str = "pasted",
               source_type: str = "text", page_start: int = 1,
               chunk_chars: int = 6000) -> list[dict]:
    """Split raw text into ~chunk_chars blocks on paragraph boundaries."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf, size = [], [], 0
    page = page_start
    for p in paras:
        buf.append(p)
        size += len(p) + 2
        if size >= chunk_chars:
            t = "\n\n".join(buf)
            chunks.append(make_chunk(source_type, book, chapter, page, page, t))
            page += 1
            buf, size = [], 0
    if buf:
        t = "\n\n".join(buf)
        chunks.append(make_chunk(source_type, book, chapter, page, page, t))
    return chunks


# ---------------------------------------------------------------- pdf ---

def chunk_pdf(pdf_path: str, book: str, chapters: dict[int, str] | None = None,
              chunk_chars: int = 9000) -> list[dict]:
    """Text-layer PDF -> chunks grouped by chapter (from the page map)."""
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    chapters = chapters or {}
    chunks = []
    page = 0
    chapter = ""
    for pg in reader.pages:
        page += 1
        txt = (pg.extract_text() or "").strip()
        if not txt:
            continue
        chapter = chapters.get(page, chapter)
        # crude page-grouped chunking; the segmenter re-splits by topic anyway
        chunks.append(make_chunk("pdf", book, chapter, page, page, txt))
    # merge into target-size groups within the same chapter
    merged = []
    for c in chunks:
        if merged and merged[-1]["chapter"] == c["chapter"] and \
                len(merged[-1]["text"]) + len(c["text"]) < chunk_chars:
            prev = merged[-1]
            merged[-1] = make_chunk(prev["source_type"], prev["book"],
                                    prev["chapter"], prev["page_from"],
                                    c["page_to"], prev["text"] + "\n\n" + c["text"])
        else:
            merged.append(c)
    errors = validate_chunks(merged)
    if errors:
        raise ValueError(f"pdf chunking produced invalid chunks: {errors}")
    return merged
