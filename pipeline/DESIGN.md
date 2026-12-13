# Studium — the learning content pipeline

**Status**: design approved in discussion, not yet built · **Created**: 2026-12-13
**Owner**: Paritosh · **Serves**: MLQuest (mlquest-app.vercel.app)

Studium is the system that turns any learning material — book PDFs, scanned pages, pasted
notes, links — into standardized markdown notes, then derives quizzes and Python exercise
notebooks from those notes. One pipeline, reused forever; only the adapters are dumb.

---

## 1. The principle: raw → standard MD → everything

Every learning cycle repeats the same shape:

```
new material → canonical notes → indexed → quizzes/notebooks
```

Books change; the pipeline never does. All components below exist to serve that loop.

## 2. Ingest adapters (entry points)

| Source | Adapter | Output |
|---|---|---|
| Digital PDF | text-layer extraction (unpdf) | raw text + page map |
| Scanned pages / whiteboard | NVIDIA VL chain (Horarium scan pattern) | OCR text + page numbers |
| Pasted text / links | stripTags / existing extractors | raw text |
| Handwritten annotations | vision OCR, merged into chapter context | annotated raw text |

Every run emits **chunks with metadata**: `{source_type, book, chapter, page_from, page_to, hash}`.
The content hash is the cache key — re-uploading processed material is a no-op.

## 3. Segmenter (one pass per source)

- LLM pass over chunks → **topic units** ("sampling distribution", "CLT", "standard error")
- Each unit classified into the **canonical taxonomy** (subject → topic → subtopic) via
  `canonSubtopic` fuzzy-merge — the same glossary MLQuest's curriculum uses, so the app
  and the notes share one vocabulary
- Output: an **ingest manifest** (`{source_hash → topic units + chapter/page refs + confidence}`)
- Low-confidence classifications are flagged for the user in chat — never silently placed

## 4. Standardizer (the core reusable engine)

Fixed template — Paritosh's exact MD note format:

```markdown
statistics/psds/ch-07/<subtopic>.md
# ML Notes: <Subtopic> — <key concepts>
Last Updated / Sources: PSDS ch.7 pp.120–136 (+ personal notes 2026-12-13)
## 1. Core Concept
## 2. Mental-model table (sklearn↔PyTorch style, frequentist↔Bayesian style…)
## 3..N Concept sections: code + bullets + ⚠️ pitfalls
## N+1. Worked example (line by line)
## N+2. Self-check questions (≥5, numbered)
```

Hard rules:
- Formulas/numbers come from the source text only (post-check verifies they appear there)
- Code may be synthesized but must match the book repo's numpy/pandas/statsmodels style
- **Same subtopic = one file, forever** — new material appends as new dated sections,
  never a duplicate file
- Appending into an existing note requires an **LLM merge-plan approved by the user**
  (human-in-the-loop)

## 5. Storage: three stores, three jobs

| Store | Holds | Why |
|---|---|---|
| **GitHub `ai-engineering-notes/statistics/`** | canonical MD notes + auto-generated `INDEX.md` (grouped by topic, sorted, zero LLM) | versioned, human-editable — user corrections win |
| **GitHub `psds-exercises/`** | generated `.ipynb` notebooks with Open-in-Colab badges | exercises are derivatives, not truth |
| **Supabase (mlq schema)** | `notes_index` (path, subject, topic_id, subtopics[], title_key, hash, updated_at), `ingest_manifests`, generation caches, mock_resources rows | the app's fast index — no MD parsing to find anything |

## 6. Indexing & grouping (built-in from day one)

- **Taxonomy is the deterministic backbone** — never LLM-generated
- **LLM does only two jobs**: (a) classify new content into the taxonomy,
  (b) propose merge plans when new material hits an existing topic
- Sorting/INDEX.md generation is pure code (zero LLM cost)
- Repetition control: source-hash cache + title-key fuzzy match catch near-duplicates
  before the LLM is ever called

## 7. Quality gates: deterministic first, then two LLM judges

Deterministic gates run first — judges only see survivors (saves tokens):

1. Schema checks (≥5 self-checks, sections present, front-matter complete)
2. Formula-presence post-check (extracted formulas appear in source)
3. Notebook execution gate: `nbconvert --execute` in a venv — a failing notebook never ships

Then **two LLM judges from different model families** (shared blind spots cancel out):

- **Judge A — grounding**: verifies formulas/numbers/code claims against the source text
- **Judge B — pedagogy**: independently SOLVES each quiz question (mismatch = reject),
  rates distractor plausibility, checks self-checks are answerable and notebook exercises
  are well-posed

Protocol: structured verdicts `{pass, issues[]}`; any fail → ONE regeneration → still
failing → routed to human review (never auto-lands); judge disagreement → human review.
Judges run on the OpenCode Go flat-rate subscription (strong models, zero marginal cost)
with fallback second opinions from the free chain's other family so gates never stall.

## 8. Derivatives (generated on demand)

- **Readout quizzes** — per topic/chapter: strict JSON (prompt/options/answer/explanation,
  tables supported), cached in `content_cache`, provenance "from your notes/book", run in
  the existing MLQuest TaskRunner with option shuffle + judge-feed scoring
- **Python notebooks** — per subtopic: chapter-text intro, N graded TODO exercises,
  hidden solution cell, assertion cells validating each exercise; offline-runnable
  (numpy/pandas/scipy/statsmodels only, tiny inline data)
- **Lessons / Temo context** — the existing mock_resources machinery consumes the
  canonical MD unchanged (`_from_notes` provenance preserved)

## 9. Orchestration & UX

- **Phase 1 (local)**: material shared in chat → pipeline runs → merge-plans approved in
  chat → MD + index pushed → MLQuest picks up via the existing ingest. One command
  processes a whole book in one go.
- **Phase 2 (app)**: MLQuest "📖 Books" page — upload PDF/scans → background job runs the
  same scripts → review card for merge-plans → chapter progress with quiz scores +
  "🧪 Generate exercises" + Open-in-Colab links

## 10. Free-tier discipline

- Live app traffic: Groq + NVIDIA only (standing rule)
- Bulk book processing: same free chain, throttled, aggressively cached
- Judges: OpenCode Go flat rate
- No Gemini, no Mistral anywhere

## 11. Build order

1. Taxonomy + note front-matter + `notes_index` table
2. Standardizer (PSDS material as the acceptance run)
3. Notebook generator + execution gate
4. Quiz generation per topic
5. MLQuest app UI
