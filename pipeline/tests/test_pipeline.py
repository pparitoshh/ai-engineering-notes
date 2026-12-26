"""Pipeline tests (offline, no network). Run: .venv/bin/python -m pytest tests/ -q"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import yaml

from lib import adapters, grounding, standard
from lib.common import (load_config, load_taxonomy, sha1, slugify, title_key,
                        validate_chunks)


# ---------------------------------------------------------------- config ---

def test_config_model_routing_is_complete():
    cfg = load_config()
    # every chain has steps with models; no chain step is modelless
    for chain in ("text", "vision", "judge_grounding", "judge_pedagogy"):
        steps = cfg["llm"][chain]
        assert steps, chain
        for s in steps:
            assert s.get("model"), f"{chain} step without model"
    # no OpenCode Go in the default (free-tier) routing
    for chain in cfg["llm"].values():
        for s in chain:
            assert not s.get("cli") and not s["model"].startswith("opencode-go/")
    roles = cfg["judges"]["roles"]
    assert set(roles) == {"grounding", "pedagogy"}
    for role in roles.values():
        assert role["chain"] in cfg["llm"]
    # strong pair exists for --rejudge: free NVIDIA nemotron chains with thinking enabled
    sp = cfg["judges"]["strong_pair"]
    assert sp["enabled"] is True
    assert set(sp["roles"]) == {"grounding", "pedagogy"}
    for role in sp["roles"].values():
        assert role["chain"] in cfg["llm"]
        first = cfg["llm"][role["chain"]][0]
        assert first["extra"]["chat_template_kwargs"]["enable_thinking"] is True
    # different families for the two default judges (shared blind spots cancel)
    assert roles["grounding"]["family"] != roles["pedagogy"]["family"]


def test_no_model_names_hardcoded_in_code():
    models = set()
    for chain in load_config()["llm"].values():
        models |= {s["model"].split("/")[-1] for s in chain}
    models |= {"qwen4-max", "glm-5.4"}
    for f in Path(__file__).resolve().parent.parent.glob("lib/*.py"):
        src = f.read_text()
        for m in models:
            assert m not in src, f"{f.name} hardcodes model '{m}'"


# --------------------------------------------------------------- common ---

def test_taxonomy_loads_unique_ids():
    tax = load_taxonomy()
    assert tax.subject == "statistics"
    ids = [s.id for s in tax.subtopics()]
    assert len(ids) == len(set(ids))
    assert {"sampling-distribution", "central-limit-theorem", "standard-error",
            "bootstrap"} <= set(ids)


def test_slugify_and_title_key():
    assert slugify("precision/recall") == "precision-recall"
    assert title_key("Hello World!") == "helloworld"


def test_validate_chunks_hash_and_fields():
    good = {"source_type": "text", "book": "b", "chapter": "c", "page_from": 1,
            "page_to": 1, "hash": sha1("hello"), "text": "hello"}
    assert validate_chunks([good]) == []
    bad = dict(good, hash="nope")
    assert "chunk 0: hash mismatch" in validate_chunks([bad])


# ---------------------------------------------------------------- gates ---

def _sample_note(tmp_path):
    fm = yaml.safe_dump({
        "subject": "statistics", "topic": "sampling-distribution",
        "subtopics": ["sampling-distribution"],
        "sources": [{"title": "T", "detail": "d"}], "updated": "2026-12-13",
    }, sort_keys=False)
    return f"""---
{fm}---

# ML Notes: Sampling Distribution — parameter vs statistic

**Last Updated**: 2026-12-13
**Folder**: `statistics/psds/`

---

## 1. Core Concept

A sampling distribution is the distribution of a statistic across repeated samples.

---

## 2. Mental Model Comparison

| data distribution | sampling distribution |
|---|---|
| about individuals | about statistics |

---

## 3. Worked Example

With 30 samples the SE shrinks. See the number 500 in the source.

---

## 4. Self-Check Questions

1. Q1?
2. Q2?
3. Q3?
4. Q4?
5. Q5?
6. Q6?
"""


def test_validate_note_passes_minimal():
    tax = load_taxonomy()
    assert standard.validate_note(_sample_note(None), tax) == []


def test_validate_note_fails_without_self_checks():
    tax = load_taxonomy()
    note = _sample_note(None).replace(
        "6. Q6?\n", "").replace("5. Q5?\n", "")
    issues = standard.validate_note(note, tax)
    assert any("self-check" in i for i in issues)


def test_grounding_pass_grounded_and_flags_ungrounded():
    src = "The bootstrap uses 500 resamples and SE = s / sqrt(n)."
    note = "The bootstrap uses 500 resamples.\n\nSE = s / sqrt(n)\n"
    assert grounding.grounding_check(note, src) == []
    bad = "The bootstrap uses 99999 resamples.\n"
    issues = grounding.grounding_check(bad, src)
    assert any("99999" in i for i in issues)


# ------------------------------------------------------------- adapters ---

def test_chunk_text_splits_and_hashes():
    text = "\n\n".join(f"para {i} " + "x" * 200 for i in range(20))
    chunks = adapters.chunk_text(text, book="B", chunk_chars=600)
    assert len(chunks) >= 4
    assert validate_chunks(chunks) == []
    assert all(c["book"] == "B" for c in chunks)


# ----------------------------------------------------------------- index ---

def test_index_md_is_deterministic(tmp_path):
    from lib.indexer import generate_index_md
    (tmp_path / "a").mkdir()
    note = _sample_note(tmp_path)
    (tmp_path / "a" / "standard-error.md").write_text(note)
    one = generate_index_md("statistics", tmp_path)
    two = generate_index_md("statistics", tmp_path)
    assert one == two
    assert "a/standard-error.md" in one
