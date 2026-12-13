"""Segmenter: LLM pass over chunks -> topic units classified into the taxonomy.

The LLM only classifies; the taxonomy itself is deterministic (taxonomy/*.yaml).
Output: an ingest manifest {source_hash -> topic units + page refs + confidence}.
Low-confidence units are flagged — never silently placed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .common import (MANIFESTS_DIR, Taxonomy, new_source_id, read_json,
                     sha1, write_json)
from .llm import chat_json

SYSTEM = """You segment study material into self-contained topic units and classify them into a fixed taxonomy.

Return STRICT JSON only: {"units": [{"title": str, "subtopic_id": str, "confidence": 0..1, "chunk_hashes": [str], "pages": [int]}]}.

Rules:
- A topic unit is one teachable concept (e.g. "sampling distribution", "standard error").
- subtopic_id MUST be a verbatim id from the provided taxonomy list — never invent ids.
- confidence reflects how sure you are of the classification AND that the material
  substantively teaches it (>=0.9 for explicit treatments, lower for passing mentions).
- chunk_hashes: which provided chunk hashes contain this unit.
- Merge content about the same concept into ONE unit; do not create one unit per page."""


@dataclass
class TopicUnit:
    title: str
    subtopic_id: str
    confidence: float
    chunk_hashes: list[str]
    pages: list[int]
    text: str = ""
    source_hash: str = ""


def _pick_taxonomy_list(tax: Taxonomy) -> str:
    lines = []
    for t in tax.topics:
        lines.append(f"topic {t['id']} ({t['name']}):")
        for s in t["subtopics"]:
            lines.append(f"  - {s.id} = {s.gloss}")
    return "\n".join(lines)


def _units_text(unit_json: dict, chunks_by_hash: dict[str, dict], max_chars: int = 9000) -> str:
    """Concatenate the raw chunk text this unit covers (its grounding corpus)."""
    out, seen = [], 0
    for h in unit_json.get("chunk_hashes", []):
        c = chunks_by_hash.get(h)
        if not c:
            continue
        if seen + len(c["text"]) <= max_chars:
            out.append(c["text"])
            seen += len(c["text"])
        else:
            out.append(c["text"][: max(0, max_chars - seen)])
            break
    return "\n\n".join(out)


def segment(chunks: list[dict], tax: Taxonomy, chain: str = "text",
            max_units: int = 20, on_call=None) -> tuple[list[TopicUnit], dict]:
    """Classify chunk content into taxonomy topic units. Returns (units, manifest)."""
    source_hash = new_source_id(chunks[0]["source_type"], chunks[0]["book"],
                                chunks[0]["text"])
    cache_file = MANIFESTS_DIR / f"{source_hash}-segments.json"
    if cache_file.exists():
        parsed, model_used = read_json(cache_file)["llm_reply"], "cached"
        on_call and on_call("cached segmentation")
    else:
        listing = "\n\n".join(
            f"CHUNK {c['hash'][:12]} (pages {c['page_from']}-{c['page_to']}, "
            f"source_type={c['source_type']}):\n{c['text']}"
            for c in chunks
        )
        user = f"TAXONOMY ({tax.subject}):\n{_pick_taxonomy_list(tax)}\n\nMATERIAL:\n{listing}"
        parsed, model_used = chat_json(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": user}],
            chain_name=chain, max_tokens=4000)
        on_call and on_call(model_used)
        write_json(cache_file, {"llm_reply": parsed})

    valid = {s.id: s for s in tax.subtopics()}
    chunks_by_hash = {c["hash"][:12]: c for c in chunks}
    units, seen = [], set()
    for u in parsed.get("units", []):
        sid = (u.get("subtopic_id") or "").strip()
        if sid not in valid or sid in seen:
            continue  # invented / duplicate ids are dropped, never stored
        unit = TopicUnit(
            title=(u.get("title") or sid).strip(),
            subtopic_id=sid,
            confidence=float(u.get("confidence") or 0),
            chunk_hashes=list(u.get("chunk_hashes", [])),
            pages=[int(p) for p in u.get("pages", [])],
            text=_units_text(u, chunks_by_hash),
            source_hash=source_hash,
        )
        units.append(unit)
        seen.add(sid)
    units = units[:max_units]

    manifest = {
        "source_hash": source_hash,
        "book": chunks[0]["book"],
        "chapter": chunks[0]["chapter"],
        "model_used": model_used,
        "chunk_count": len(chunks),
        "units": [
            {"title": u.title, "subtopic_id": u.subtopic_id,
             "confidence": u.confidence, "pages": u.pages,
             "chunk_hashes": u.chunk_hashes}
            for u in units
        ],
        "low_confidence": [u.title for u in units if u.confidence < 0.7],
    }
    return units, manifest
