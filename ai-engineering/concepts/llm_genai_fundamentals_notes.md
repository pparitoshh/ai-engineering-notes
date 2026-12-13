# LLM / GenAI Fundamentals — Interview Notes (Light)

**Version:** 1
**Last Updated:** 2026-08-05
**Folder:** `statistics/hypothesis_testing/` (cross-topic: LLM/GenAI, DH interview prep)
**Purpose:** condensed reference for the "applied ML and LLMs" area of the interview — decision frameworks and mechanics, not exhaustive derivation. Two sections (temperature, attention) include full worked numeric examples since those were explicitly derived and are worth having cold.

**Honesty rule, stated once, applies throughout:** no hands-on fine-tuning experience. If asked directly: *"I haven't fine-tuned in production — at HelloFresh, prompting plus schema constraints beat fine-tuning on cost and iteration speed for our use cases. I know the decision criteria and would reach for PEFT when those flip."* Then pivot to the framework below. Never bluff LoRA internals.

---

## 1. Prompting vs Fine-Tuning vs RAG — Decision Framework

| Approach | Reach for it when... | Cost profile |
|---|---|---|
| **Prompting** | Default first move — cheap, portable, no retraining, solves most behavior problems | Iteration = a prompt edit, ships fast |
| **Fine-tuning** | Narrow task, consistent structured output, massive volume, 500+ quality examples, unit economics favor it | Iteration = full retrain, slow and costly |
| **RAG** | Knowledge changes frequently, need grounding/citations | Iteration = update the index, not the model |

**Your tagging story — the actual justification, not just the label.** Taxonomy and market rules change often, so a config-driven prompt update ships as a peer-reviewed one-line change. Fine-tuning would mean retraining on every taxonomy/market change — a cost-of-*change* argument, not just a cost-of-*inference* argument. Schema locks + a deterministic validation layer already supply the structural consistency fine-tuning would otherwise be used to enforce.

> **Spoken script:** "Prompting first, always — it's the cheapest experiment. Fine-tune only when the task is stable, you have real volume, and you have enough quality-labeled data that retraining pays for itself. For our tagging pipeline, the taxonomy itself kept changing, so a prompt update was a one-line PR while a fine-tune would've meant retraining every time a market's rules shifted — that's the real reason, not just inference cost."

---

## 2. Model / Provider Tradeoffs

**Anchor story:** three-tier routing (Haiku/Sonnet/Opus) by task complexity — €100/day → €10-15/day. Lead with the number.

**Also worth naming, briefly:**
- Latency tiers differ meaningfully by provider and model size
- Batch APIs (~50% discount) — used via Databricks `ai_query` batch
- Structured-output support differs across providers — check before committing
- **Switching providers requires a golden-set regression test first** — never assume equivalent quality on a new model/provider without re-validating against your eval set
- Self-host vs API has a volume break-even point — API wins at low/medium volume, self-hosting can win past a certain scale given fixed infra cost

> **Spoken script:** "I built a three-tier router on Bedrock — cheap model for easy calls, mid-tier and frontier only where needed — and cut cost from about €100 a day to €10-15. The principle is matching model capability to task difficulty per call. Any routing change or provider switch runs against a golden eval set first — cheaper is only a win if quality holds."

---

## 3. Hallucination — Causes & Mitigations

**Why it happens:** the training objective is next-token *plausibility*, not truth — there's no built-in grounding mechanism unless you add one. Contributing factors: knowledge gaps, and sycophancy (model shaping answers toward what it infers you want to hear).

**Two categories of mitigation — worth naming as categories, not just a list:**

| Category | What it does | Examples |
|---|---|---|
| **Structural** | Makes wrong output *impossible* to pass through | JSON schema constraints at inference, deterministic taxonomy-membership validation, structured ingredient list as single source of truth (never the free-text title), immutable safety guards |
| **Judgmental** | Catches things structure alone can't | Adversarial LLM-judge — catches schema-valid but factually wrong output |

**General-purpose mitigations** (not necessarily your production stack): RAG grounding, temperature=0, restrict-to-context instructions, giving the model an explicit abstention option ("say you don't know" rather than forcing an answer).

> **Spoken script:** "Hallucination comes from the model optimizing for plausible text, not true text — nothing forces grounding unless you build it in. Our mitigations split into two layers: structural constraints that make bad output impossible to emit at all — schema validation, taxonomy membership checks — and a judgmental layer, an adversarial LLM-judge, that catches things which pass structural checks but are still wrong. Neither layer alone is sufficient; a schema check can't catch a hallucinated tag that happens to be spelled correctly."

---

## 4. Decoding Parameters — Temperature (full worked example)

**Mechanically:** the model produces a raw score (logit) per candidate token. Temperature divides logits before softmax:
```
probability ∝ exp(logit / temperature)
```
- **Low temperature (→0):** stretches the gap between the top token and the rest — top choice dominates. At exactly 0, implemented as deterministic argmax (skip sampling entirely).
- **High temperature (>1):** compresses the gaps — near-top tokens become nearly as likely as the top one, more variety, less predictability.

### Worked example — 3-token toy vocabulary

Logits: salt=4.0, pepper=3.0, sugar=1.0.

| Temperature | P(salt) | P(pepper) | P(sugar) |
|---|---|---|---|
| 0 | 100% | 0% | 0% |
| 0.5 | 87.9% | 11.9% | 0.2% |
| 1.0 | 70.5% | 26.0% | 3.5% |
| 2.0 | 54.7% | 33.1% | 12.2% |

**Critical distinction: temperature reshapes the distribution; sampling is what actually uses it.** Under **greedy decoding** (always pick the top token), salt wins at every temperature above, since it's the top logit throughout — temperature would have zero practical effect. Temperature only has teeth under **sampling**, where the reshaped probabilities become literal odds for a random draw. Temperature=0 is deterministic for a different, stronger reason: it's typically implemented to skip sampling and take the argmax directly — not just "very peaked probabilities," but no randomness at all.

**Why temperature=0 for tagging:** the same input must always produce the same tags — reproducibility over variety. Higher temperature belongs in generative/creative tasks where sameness is the defect, not the goal.

**Top-p (nucleus sampling):** truncates the candidate set to the smallest group of tokens whose cumulative probability reaches p (e.g. 0.9), rather than reshaping the whole curve — avoids ever sampling a token from the far tail, independent of temperature.

**"Lost in the middle":** effective context reliability is lower than the advertised context window — models attend most reliably to information at the start and end of a long prompt, less reliably to content buried in the middle. Practical implication: put critical instructions/facts at the start or end, don't rely on "just stuff everything into context" as a retrieval strategy.

> **Spoken script:** "Temperature divides logits before the softmax — low temperature stretches the gap so the top token dominates, high temperature compresses it so near-top tokens become competitive. But that only matters under sampling; greedy decoding would ignore temperature entirely since it always takes the top token regardless. We use temperature zero for tagging specifically because it's implemented as deterministic argmax — same input, same output, every time, which is non-negotiable for a production tagging pipeline."

---

## 5. Embeddings

**Trained contrastively:** similar pairs pushed close in vector space, dissimilar pairs pushed apart. Similarity measured via **cosine similarity** — the angle between two vectors.

**Failure modes worth naming unprompted:**
- **Negation** — "not spicy" embeds close to "spicy" (similar words, opposite meaning)
- **Numerical reasoning** — embeddings don't reliably encode that 37 is close to 38
- **Domain shift** — a general-purpose embedding model may not cluster domain-specific concepts (e.g. recipe ingredients) well

**Why hybrid retrieval (BM25 + dense embeddings) is standard:** lexical matching catches exact-term cases embeddings miss (negation, rare terms, precise numbers); semantic similarity catches paraphrase/synonym cases lexical matching misses. Neither alone is sufficient.

**Evaluating retrieval without labels — the DoorDash pattern:** an LLM judge produces reference rankings for entity-similarity and query-relevance, used as a proxy ground truth when human labels aren't available at scale.

**Your usage:** embeddings + semantic search in the recipe recommender.

---

## 6. Transformer Basics — Attention (full worked example)

**The idea:** every token has a Query (what am I looking for), a Key (what do I offer), and a Value (the information I'll share if relevant). Every token's Query is compared against every other token's Key; the resulting similarity scores become weights for a blended average of every token's Value.

```
Attention(Q,K,V) = softmax( Q·Kᵀ / √d_k ) · V
```
- `Q·Kᵀ` — raw similarity score, every token pair
- `/√d_k` — scale down to keep softmax gradients stable as dimension grows
- `softmax` — turn scores into a clean probability distribution (same mechanism as temperature, applied to attention scores instead of output logits)
- `· V` — weighted average of every token's Value, using those probabilities

### Worked example — 3 tokens ("cat sat mat"), attention for "cat"

```
Q_cat=[1.0,0.0]   K_cat=[1.0,0.0] V_cat=[0.9,0.1]
                  K_sat=[0.2,1.0] V_sat=[0.2,0.8]
                  K_mat=[0.9,0.3] V_mat=[0.7,0.3]
```
```
Dot products:  cat·K_cat=1.00   cat·K_sat=0.20   cat·K_mat=0.90
Scale by √2≈1.414:  0.707   0.141   0.636
Softmax:  weight(cat)=0.400   weight(sat)=0.227   weight(mat)=0.373

new_cat = 0.400×V_cat + 0.227×V_sat + 0.373×V_mat ≈ [0.667, 0.334]
```
"Cat"'s new representation is a blend dominated by itself and "mat" (highest raw similarity), with a smaller contribution from "sat" — exactly reflecting the Step-1 similarity scores.

**Multi-head attention:** run this whole process in parallel, several times, each with separately-learned Q/K/V projections — each "head" can specialize (grammar, coreference, etc.), then concatenate results.

**vs RNNs:** RNNs process sequentially — token 100 "remembers" token 1 only if that signal survives 99 intermediate steps, and training can't parallelize across positions. Attention computes every pairwise interaction simultaneously — direct long-range dependencies, parallel training on GPUs.

**Decoder-only (GPT/Claude) vs Encoder (BERT):** decoder-only masks future positions — causal, built for generation. Encoder attends bidirectionally — no masking, better for understanding/classification/embeddings since it can use full context.

> **Spoken script:** "Attention compares every token's Query against every other token's Key via dot product, scales by the square root of the key dimension for stable gradients, softmaxes into a probability distribution, then takes a weighted average of every token's Value using those probabilities. That's the new representation for each token. Multi-head just runs several of these in parallel with different learned projections so different heads can specialize. It beats RNNs because every pairwise comparison happens at once rather than through a sequential chain — that's both the long-range dependency win and the training-speed win. Decoder-only models mask future tokens for generation; encoders attend both directions, better suited to classification and embeddings."

---

## 7. Agents

**Position, backed by DH's own engineering blog reaching the same conclusion:** predefined/constrained agents beat open-ended ones for cost and predictability. Worth quoting DH's own post directly if it comes up — shows you did homework on their specific engineering culture, not just a generic opinion.

**Failure mode, precisely:** error compounding across sequential steps. If each step succeeds 95% of the time independently, five sequential steps succeed together only `0.95⁵ ≈ 77%` of the time — errors multiply, not average. This is the mathematical reason step limits and circuit breakers are necessary, not optional, for any agent doing more than one or two chained actions.

**Your story:** self-improving monitoring agent, persistent memory, Slack human-in-the-loop. Framing: autonomy where verifiable, human review where critical — not "full autonomy" as a goal in itself.

> **Spoken script:** "I default to constrained agents over open-ended ones, for cost and predictability — Delivery Hero's own engineering blog reaches the same conclusion. The core risk with open-ended agents is error compounding: if each step is 95% reliable, five sequential steps only succeed together about 77% of the time, since errors multiply rather than average. That's why step limits and circuit breakers matter — they're a direct response to a compounding-probability problem, not just a safety nicety."

---

## 8. Structured Output

**Constrained decoding beats post-hoc regex parsing — the real mechanical difference.** Regex parsing operates *after* generation — the model can still produce something unparseable, and you're stuck retrying or failing. Constrained decoding restricts *which tokens are even candidates during generation* — it's structurally impossible to emit a schema-breaking token, because it's never in the candidate set at that step.

**Your dual-layer defense, and why two layers:**
1. **Model-level schema constraint** — prevents most malformed output at the source.
2. **Deterministic code-level validation** — catches anything that's schema-valid but still semantically wrong (e.g. a tag that parses fine but isn't in the actual taxonomy). Fast, free, and — the key phrase — impossible to hallucinate, since it's a lookup, not a generation.

> **Spoken script:** "Constrained decoding restricts which tokens the model can even choose at each generation step, so malformed output isn't just unlikely, it's structurally impossible. But schema-valid isn't the same as correct — a tag can parse perfectly and still not be a real taxonomy entry. So there's a second layer, a deterministic code-level validation check, which is fast, free, and can't hallucinate because it's a lookup, not generation. Neither layer alone is sufficient on its own."

---

## 9. FAQ Bank

**Q: When would fine-tuning actually beat prompting for you?**
When the task and taxonomy stabilize, volume is high enough that per-call cost dominates, and there's a large enough labeled set (500+ quality examples) that the retraining cost pays for itself in reduced per-call cost or improved accuracy that prompting can't reach.

**Q: How do you validate a cheaper model swap is safe?**
Never on vibes — run the swap against a golden eval set first, and only route production traffic to the cheaper model on task slices where it matches the eval bar.

**Q: Why does temperature=0 guarantee determinism, precisely?**
Not just because probabilities become extremely peaked — at temperature=0, softmax-and-sample is typically bypassed entirely in favor of deterministic argmax (always take the literal highest-logit token). Under true sampling, even a very low but nonzero temperature retains a small chance of picking a non-top token; argmax has none.

**Q: What's the actual difference between structural and judgmental hallucination mitigations?**
Structural constraints make bad output impossible to pass through a defined interface (schema, taxonomy lookup). Judgmental checks (an LLM judge) catch output that's structurally valid but still substantively wrong — the two layers catch different failure classes, neither is sufficient alone.

**Q: Why do agent step limits matter mathematically, not just as a safety habit?**
Because per-step success rates compound multiplicatively across a chain, not additively — a small per-step error rate becomes a large end-to-end failure rate as chain length grows, so unbounded agent loops are a probability problem, not just a cost problem.

**Q: Why hybrid (BM25 + embeddings) retrieval instead of embeddings alone?**
Embeddings miss negation, precise numbers, and rare exact terms; lexical/BM25 matching catches those but misses paraphrase and synonymy. Combining both covers more failure modes than either alone.

---

## 10. Key Concepts Summary

| # | Topic | One-line takeaway |
|---|---|---|
| 1 | Prompt/fine-tune/RAG | Prompting first; fine-tune only when task+volume+data all justify the retrain cost; RAG when knowledge outpaces the model |
| 2 | Model/provider tradeoffs | Route by task difficulty; validate every switch against a golden eval set first |
| 3 | Hallucination | No built-in truth grounding; mitigate with structural constraints AND a judgmental layer, not either alone |
| 4 | Temperature | Reshapes the logit distribution; only matters under sampling, not greedy decoding; 0 = deterministic argmax |
| 5 | Embeddings | Contrastive training, cosine similarity; fails on negation/numbers/domain shift, hence hybrid retrieval |
| 6 | Attention | Q·K similarity → softmax → weighted sum of V; parallel + long-range, unlike sequential RNNs |
| 7 | Agents | Constrained beats open-ended; step limits combat multiplicative error compounding |
| 8 | Structured output | Constrained decoding prevents malformed output at generation time; a validation layer catches schema-valid-but-wrong output |

---

## 11. Resources

| Type | Resource |
|---|---|
| Video | 3Blue1Brown — Attention in Transformers, Visually Explained |
| Video | Karpathy — Let's Build GPT from Scratch (attention derivation, your own track) |
| Blog | DoorDash Engineering — LLM judges for search/entity relevance |
| Reference | Anthropic docs — prompting guide, temperature/top-p parameters |
| Reference | Hugging Face — constrained decoding / structured generation guides |
| Companion doc | `logistic_regression_notes.md` — same softmax mechanism, different application |
