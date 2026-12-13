"""Shared plumbing for the learning pipeline: paths, config, hashing, taxonomy."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

PIPELINE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PIPELINE_DIR.parent
CONFIG_PATH = PIPELINE_DIR / "config.yaml"

TAXONOMY_DIR = PIPELINE_DIR / "taxonomy"
TEMPLATES_DIR = PIPELINE_DIR / "templates"
STATE_DIR = PIPELINE_DIR / "state"
MANIFESTS_DIR = STATE_DIR / "manifests"
INGEST_DIR = STATE_DIR / "ingest"
CACHE_FILE = STATE_DIR / "cache.json"
APPROVALS_DIR = PIPELINE_DIR / "approvals"
MIGRATIONS_DIR = PIPELINE_DIR / "supabase" / "migrations"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def sha1(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha1(data).hexdigest()


def title_key(title: str) -> str:
    """Cheap similarity key, mirroring Horarium's titleKey."""
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def slugify(text: str) -> str:
    """Filename-safe slug from a subtopic id (mlquest ids may contain '/')."""
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s or "unnamed"


# ---------------------------------------------------------------- taxonomy ---

@dataclass(frozen=True)
class Subtopic:
    id: str
    gloss: str
    aliases: tuple[str, ...] = ()
    topic_id: str = ""
    topic_name: str = ""

    @property
    def file_slug(self) -> str:
        return slugify(self.id)


@dataclass
class Taxonomy:
    subject: str
    topics: list = field(default_factory=list)   # [{id, name, subtopics: [Subtopic]}]

    @property
    def topic_ids(self) -> list[str]:
        return [t["id"] for t in self.topics]

    def subtopics(self) -> list[Subtopic]:
        out = []
        for t in self.topics:
            out.extend(t["subtopics"])
        return out

    def find_subtopic(self, subtopic_id: str) -> Subtopic | None:
        for s in self.subtopics():
            if s.id == subtopic_id:
                return s
        return None

    def find_topic(self, topic_id: str):
        for t in self.topics:
            if t["id"] == topic_id:
                return t
        return None

    def match_text(self, text: str) -> list[tuple[Subtopic, float]]:
        """Deterministic keyword matcher used as a low-confidence fallback."""
        t = (text or "").lower()
        out = []
        for s in self.subtopics():
            terms = [s.id.replace("/", " "), s.id] + list(s.aliases)
            for term in terms:
                if term and re.search(r"\b" + re.escape(term) + r"\b", t):
                    out.append((s, 0.5))
                    break
        return out


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    path = path or TAXONOMY_DIR / "statistics.yaml"
    with open(path) as f:
        data = yaml.safe_load(f)
    topics = []
    for t in data.get("topics", []):
        subs = [
            Subtopic(
                id=s["id"],
                gloss=s.get("gloss", ""),
                aliases=tuple(s.get("aliases", [])),
                topic_id=t["id"],
                topic_name=t.get("name", t["id"]),
            )
            for s in t.get("subtopics", [])
        ]
        topics.append({"id": t["id"], "name": t.get("name", t["id"]), "subtopics": subs})
    tax = Taxonomy(subject=data.get("subject", ""), topics=topics)
    ids = [s.id for s in tax.subtopics()]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate subtopic ids in taxonomy: {dupes}")
    return tax


# ------------------------------------------------------------- chunk schema ---

def validate_chunks(chunks: list[dict]) -> list[str]:
    """Chunks must carry: source_type, book, chapter, page_from, page_to, hash, text."""
    errors = []
    required = ["source_type", "book", "chapter", "page_from", "page_to", "hash", "text"]
    for i, c in enumerate(chunks):
        missing = [k for k in required if k not in c]
        if missing:
            errors.append(f"chunk {i}: missing {missing}")
            continue
        if not isinstance(c["text"], str) or not c["text"].strip():
            errors.append(f"chunk {i}: empty text")
        if c["hash"] != sha1(c["text"]):
            errors.append(f"chunk {i}: hash mismatch")
        if c["page_from"] > c["page_to"]:
            errors.append(f"chunk {i}: page_from > page_to")
    return errors


def new_source_id(source_type: str, book: str, first_chunk_text: str) -> str:
    """Deterministic source hash used for manifests and cache keys."""
    return sha1(f"{source_type}|{book}|{first_chunk_text}")[:16]


def today() -> str:
    return date.today().isoformat()


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def ensure_state_dirs() -> None:
    for d in (STATE_DIR, MANIFESTS_DIR, INGEST_DIR, APPROVALS_DIR):
        d.mkdir(parents=True, exist_ok=True)
