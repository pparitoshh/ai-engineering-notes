# Statistics Notes: Hypothesis Testing, CI, P-Values & Worked Examples

**Version:** 3 (reordered into logical teaching sequence)
**Last Updated:** 2026-08-05
**Folder:** `statistics/hypothesis_testing/`

**Reading order rationale:** define what you're testing → the statistic that tests it → the threshold you compare it against → what happens when the decision is wrong → how to avoid wrong decisions → design choices that affect the test → the estimation side (CI) → real-world pitfalls → worked examples applying everything → reference/FAQ.

---

## 1. Null & Alternative Hypothesis

The starting point of any test.

- **Null hypothesis (H₀):** the default claim of no effect / no difference. Example: `H₀: p_control = p_treatment`.
- **Alternative hypothesis (H₁ or Hₐ):** what you'd conclude if the null is rejected. Example: `H₁: p_treatment ≠ p_control`.

We never *prove* the null — we only ever **fail to reject** it. Absence of evidence against H₀ is not evidence H₀ is true.

> **Spoken script:** "The default claim of no effect. The experiment's job is to gather enough evidence to reject it — we never prove it, we only fail to reject it."

---

## 2. P-Value

The statistic that quantifies evidence against H₀.

```
P-value = Pr(results at least this extreme | null hypothesis is true)
```

It answers: *assuming H₀ is true, how surprising is this data?*

### Common misconceptions

| Wrong | Why |
|---|---|
| ❌ P-value = Pr(null is true \| observation) | p-value assumes H₀ true; it doesn't compute Pr(H₀ true) |
| ❌ P-value = Pr(there is a difference \| observation) | Not what it measures |
| ✅ P-value = Pr(this data or more extreme \| H₀ true) | Correct frequentist definition |

> **Spoken script:** "The probability of seeing a result at least this extreme, assuming the null hypothesis is true. It is NOT the probability the null is true — that's the classic misreading."

---

## 3. Significance Level (α) — the threshold

Chosen **before** the test, not after seeing the p-value. Convention: α = 0.05.

**Decision rule:** p-value < α → reject H₀. p-value ≥ α → fail to reject.

α is also, by definition, the Type 1 error rate — see next section for why.

> **Spoken script:** "The false-positive rate we accept in advance — how often we'd wrongly reject a true null. Convention is 5%."

---

## 4. Type 1 & Type 2 Errors — what happens when the decision is wrong

|  | Null is True | Null is False |
|---|---|---|
| **Reject Null** | ⚠️ Type 1 Error (False Positive) | ✅ Correct (True Positive) |
| **Fail to Reject Null** | ✅ Correct (True Negative) | ⚠️ Type 2 Error (False Negative) |

**Type 1 (False Positive), rate = α:** rejecting a true null. You ship something that does nothing.
**Type 2 (False Negative), rate = β:** failing to reject a false null. You kill something that actually worked.

> **Spoken script:** "Type I is a false alarm — shipping something that does nothing. Type II is a miss — killing something that worked. Alpha controls the first, power controls the second."

---

## 5. Statistical Power — avoiding Type 2 errors

**Definition:** the probability of correctly rejecting H₀ when the alternative is true — i.e., the probability of detecting a real effect if one exists.

```
Power = 1 − β
```

Used to calculate the **minimum sample size** needed before running an experiment.

| Power Level | Interpretation |
|---|---|
| High (0.80+) | Good chance of detecting a true effect |
| Low (< 0.50) | High risk of missing a true effect |

> **Rule of thumb:** aim for power ≥ 0.80.

> **Spoken script:** "The probability of detecting an effect of a given size if it's really there. 80% power means a real effect of our minimum detectable size gets caught four times out of five."

**What power depends on:** sample size, effect size (MDE), α, and variance in the data. Increasing any of the first three, or decreasing variance, increases power.

---

## 6. One-Tailed vs Two-Tailed Tests — a design choice made before running the test

| | One-tailed | Two-tailed |
|---|---|---|
| Tests for | Effect in ONE specified direction only | Effect in EITHER direction |
| Use when | You only care if it's better (or only worse) | You'd act on a move in either direction |
| Consequence | More power to detect the specified direction, but blind to the opposite | Splits α across both tails — needs a bigger effect to reach significance |

**Practical default:** two-tailed, unless you have a strong pre-registered reason a move in one direction is impossible or irrelevant. Switching to one-tailed *after* seeing the data, to turn a marginal result significant, is a p-hacking move — decide before looking.

---

## 7. Confidence Interval (CI) — the estimation side

Testing (Sections 1–6) asks "is there an effect." A CI instead asks "what's a plausible range for the size of the effect."

### Core concept
A CI is a range built from sample data to estimate a **fixed, unknown population parameter**. It reflects how much a *repeatable estimation procedure* would vary — **not** a probability statement about one already-computed interval. The true parameter is fixed; either it's in this interval or it isn't. There is no probability left once the interval is calculated.

```
CI = [lower bound, upper bound]
```

### How CI width changes

| Factor | Effect on width |
|---|---|
| More uncertainty / variance | Wider |
| Less data (smaller n) | Wider |
| Higher confidence level | Wider |

### Formula — mean, σ known (rare in practice)
```
CI = x̄ ± z* × (σ / √n)
```

### Formula — mean, σ unknown (the realistic case)
Use the **t-distribution** with sample std dev `s`:
```
CI = x̄ ± t* × (s / √n)
```
t has fatter tails than z, especially at small n; converges to z as n grows. Degrees of freedom = n − 1 (one sample) or n₁+n₂−2 (two samples, pooled).

### Formula — proportion (the one you'll actually use in A/B tests)
Most experiment metrics are conversion rates, not means:
```
CI = p̂ ± z* × √( p̂(1−p̂) / n )
```
where `p̂ = X / N` (successes / total).

### Common z-scores

| Confidence Level | z* |
|---|---|
| 90% | 1.645 |
| 95% | 1.96 |
| 99% | 2.576 |

> **Spoken script:** "A range built so that if we repeated the experiment many times, 95% of such intervals would contain the true value. A statement about the procedure, not this one interval."

---

## 8. Confidence Level (CL)

### Definition
How often the CI would contain the true parameter if the sampling procedure were repeated many times. Common values: 90%, 95%, 99%.

> If you repeated the experiment 100 times, about 95 of the calculated intervals would contain the true value.

### ⚠️ Critical misconception
It does **not** mean there's a 95% probability the true value lies in *this one* interval. Once computed, the true value either is or isn't in it — deterministic. The 95% describes the method, not the result.

---

## 9. Confidence Level vs. Significance Level (α)

CI and hypothesis testing are two views of the same inference — this section ties Sections 3 and 7–8 together.

| | Confidence Level | Significance Level (α) |
|---|---|---|
| What it is | % of repeated CIs that contain the true value | Probability of wrongly rejecting a true null |
| Format | Percentage: 95%, 99% | Decimal: 0.05, 0.01 |
| Relationship | `CL = 1 − α` | `α = 1 − CL` |

| CL | α |
|---|---|
| 90% | 0.10 |
| 95% | 0.05 |
| 99% | 0.01 |

**Practical link:** a confidence interval built at the 95% confidence level (i.e. a "95% CI") that excludes zero (or excludes the null value) corresponds to rejecting H₀ at α = 0.05. Note the distinction: **CL** is the percentage used to build the interval (95%); **CI** is the resulting range itself. This is why Worked Examples 3 and 4 below check both the test statistic *and* the CI — they should always agree.

---

## 10. Pitfalls in Real Experiments — MDE, Peeking, SRM

**MDE (Minimum Detectable Effect):** the smallest effect worth detecting, chosen *before* the test. Drives required sample size — smaller MDE needs more traffic. Connects directly to Section 5 (power): power is always "power to detect an effect of size MDE."

**Peeking:** checking results early and stopping once significant. Each look is another shot at a false positive; daily peeking can push the real error rate from 5% toward ~20-22%. Fix: pre-register sample size/duration, or use sequential/Bayesian methods designed for continuous monitoring.

**SRM (Sample Ratio Mismatch):** the traffic split doesn't match the design (52/48 instead of 50/50). Signals broken randomization or logging — invalidates the test before you even look at the outcome metric. Checked via a chi-squared test on the split. Roughly 6% of real experiments show SRM even at strict thresholds.

**Statistical vs Practical Significance:** a result can be statistically significant (real, not noise — Sections 2–4) but too small to matter for the business. Always compare the CI (Section 7) against `d_min` — the minimum effect size worth acting on — not just against zero. See Worked Example 4.

---

## 11. Worked Example 1 — CI for a single proportion (95%)

**Setup:** N = 1000 users, 100 clicked → p̂ = 100/1000 = 0.1

**Check normal approximation is valid:** N·p̂ > 5 and N·(1−p̂) > 5 → 1000×0.1 = 100 ✓, both comfortably pass.

**Standard error:**
```
SE = √( p̂(1−p̂) / N ) = √( 0.1 × 0.9 / 1000 ) ≈ 0.0095
```

**Margin of error (95%, z=1.96):**
```
M = 1.96 × 0.0095 ≈ 0.019
```

**CI:** 0.1 ± 0.019 → **[0.081, 0.119]**


---

## 12. Worked Example 2 — CI for a proportion at 99% confidence

**Setup:** N = 2000, X = 300 → p̂ = 300/2000 = 0.15

**Check validity:** N·p̂ = 300 > 5 ✓, N·(1−p̂) = 1700 > 5 ✓

**Two-tailed 99%:** 0.5% in each tail → z* = 2.576

**Margin of error:**
```
M = 2.576 × √( 0.15 × 0.85 / 2000 ) = 2.576 × 0.00798 ≈ 0.0206
```


**CI:** 0.15 ± 0.0206 → **[0.1294, 0.1706]** ✓

---

## 13. Worked Example 3 — Two-Sample Test of Proportions (A/B test, the real interview scenario)

**Setup:** Control n=1000, 11 clicks. Treatment n=1000, 23 clicks.

```
p̂_ct = 11/1000 = 0.011      p̂_tr = 23/1000 = 0.023
```

**Check validity (n·p̂ > 5 for both arms):** 11 > 5 ✓, 23 > 5 ✓

**Null hypothesis:** H₀: p_ct = p_tr, i.e. d = p_tr − p_ct = 0 (Section 1 applied)

**Pooled proportion** (total successes / total N, since H₀ assumes they're equal):
```
p̂_pool = (11 + 23) / (1000 + 1000) = 34/2000 = 0.017
```

**Pooled standard error:**
```
SE_pool = √( p̂(1−p̂) × (1/n_ct + 1/n_tr) )
        = √( 0.017 × 0.983 × (1/1000 + 1/1000) )
        ≈ 0.00578
```

**Test statistic:**
```
TS = (p̂_tr − p̂_ct) / SE_pool = 0.012 / 0.00578 ≈ 2.076
```

**Decision (Section 3 applied):** critical z at α=0.05 (two-tailed, Section 6) = 1.96. Since 2.076 > 1.96 → **reject the null. Statistically significant.**

**CI on the difference itself** (Section 7 applied — unpooled SE is standard for the CI even though pooled SE is used for the test statistic):
```
Point estimate: d = 0.012
ME = 1.96 × 0.00578 ≈ 0.0113
CI = 0.012 ± 0.0113 → [0.0007, 0.0233]
```

The entire CI is above zero — corroborates the significance result (Section 9's link between the two).

**Note on pooled vs unpooled SE:** pooled SE (assumes p_ct = p_tr, matches H₀) is correct for the *test statistic*. Unpooled SE (each arm's own variance) is more standard for the *confidence interval*, since the CI describes the actual estimated difference under the alternative. Worth having this distinction ready if asked.

---

## 14. Worked Example 4 — Two-Sample t-Test (continuous metric) + Practical Significance

**Setup:** does a new feature change the average number of posts per user? 30 users per group (df = 30+30−2 = 58).

Control mean = 1.4, Test mean = 2.0 (actual computed difference used below: 0.633)
Assume similar variance across groups → **pooled** t-test (if variances differ meaningfully, use Welch's / unpooled t-test instead).

**Pooled standard deviation:**
```
S_pool = √( (SS_c + SS_t) / df ) = √( (31.2 + 34.3) / 58 ) ≈ 1.062
```

**Test statistic:**
```
TS = (M_t − M_c) / ( S_pool × √(1/n_c + 1/n_t) )
   = 0.633 / (1.062 × √(2/30))
   = 0.633 / 0.274
   ≈ 2.31
```

**Decision:** critical t at α=0.05, df=58 (two-tailed) ≈ 2.002. Since 2.31 > 2.002 → **statistically significant.**

**Confidence interval on the difference:**
```
ME = t* × S_pool × √(1/n_t + 1/n_c) = 2.002 × 1.062 × 0.258 ≈ 0.548
CI = 0.633 ± 0.548 → [0.085, 1.181]
```

**Now the step most people skip — Section 10's practical-significance pitfall, applied:**

Suppose `d_min = 0.05` posts/user is the minimum effect worth acting on. Compare the CI's lower bound against d_min:

```
CI lower bound = 0.085  >  d_min = 0.05
```

The entire CI sits above the practical-significance threshold, not just above zero. **Conclusion: statistically significant AND practically significant → recommend launching the feature.**

This is exactly the kind of check an interviewer probes: a result can clear the statistical bar (p < 0.05) while the actual effect is too small to matter. Always report both.

---

## 15. Worked Example 5 — End-to-End, DH Context (MDE → Sample Size → Test → CI → Decision)

This stitches every section together in the order you'd actually run a real experiment — not a generic landing page, but the exact shape of problem in your JD: **does showing an AI-generated review summary on a restaurant's page increase conversion (order placed)?**

### Step 1 — Define the metric and hypotheses (Sections 1, 6)

- **Metric:** conversion rate = orders placed / restaurant page views
- **H₀:** p_summary = p_control (no effect)
- **H₁:** p_summary ≠ p_control (two-tailed — a summary could plausibly hurt conversion too, e.g. if it surfaces negative sentiment, so you want to detect a move in either direction)

### Step 2 — Set MDE and required sample size, BEFORE running anything (Sections 5, 10)

- **Baseline conversion rate (bcr):** 8% (from historical data)
- **MDE:** 0.5 percentage points (the smallest lift worth the engineering cost of shipping this feature — a business call, not a stats call)
- **α = 0.05, power = 0.80** (standard defaults, Section 3 and 5)

Using the standard two-proportion sample size formula:
```
n ≈ 16 × p(1−p) / δ²        (Emma Ding's rule-of-thumb form, δ = MDE)
n ≈ 16 × 0.08 × 0.92 / 0.005²
n ≈ 16 × 0.0736 / 0.000025
n ≈ 47,104 per arm
```
This is a rough approximation (the DataCamp course example above shows the fuller formula landing in a similar range — tens of thousands per arm is typical for single-digit percentage-point baselines). The honest interview answer: *"I'd use `statsmodels.stats.power.NormalIndPower` or an online calculator for the precise number, but the rule-of-thumb tells me this needs tens of thousands of page views per arm — which tells me the test duration, not just the math."*

**Why this step matters for DH specifically:** restaurant-level social proof features may not have that traffic per restaurant. This is exactly where a **switchback design** (Section 10, DoorDash reference) or aggregating across a restaurant category becomes the real answer, not a bigger p-value.

### Step 3 — Run the experiment, check SRM first (Section 10)

Before touching the outcome metric: chi-squared test on the actual traffic split. Suppose design was 50/50 and 47,000/47,000 came in as designed — no SRM, proceed. If it came in 48,900/45,100, stop and diagnose before reading the conversion numbers at all.

### Step 4 — Two-sample proportion test (Section 13's method, applied here)

Suppose after running: Control n=47,104, 3,768 orders (p̂_ct = 0.080). Treatment n=47,104, 4,146 orders (p̂_tr = 0.088).

```
p̂_pool = (3768 + 4146) / (47104 + 47104) = 7914/94208 ≈ 0.0840
SE_pool = √( 0.084 × 0.916 × (1/47104 + 1/47104) ) ≈ 0.00181
TS = (0.088 − 0.080) / 0.00181 = 0.008 / 0.00181 ≈ 4.42
```

Critical z at α=0.05 two-tailed = 1.96. TS = 4.42 ≫ 1.96 → **reject H₀, statistically significant.**

### Step 5 — CI on the difference (Section 7, 13)

```
ME = 1.96 × 0.00181 ≈ 0.00355
CI = 0.008 ± 0.00355 → [0.0045, 0.0115]   (0.45 to 1.15 percentage points)
```

### Step 6 — Statistical AND practical significance (Section 10, 14)

Compare the CI's lower bound against the MDE set in Step 2:
```
CI lower bound = 0.0045 (0.45pp)  vs  MDE = 0.005 (0.5pp)
```

**This is the honest, senior-level answer, not a clean win:** the lower bound (0.45pp) sits *just under* the pre-registered MDE (0.5pp), even though it's comfortably above zero. The result is statistically significant, but the CI doesn't fully clear the bar you set for "worth shipping" before you looked at the data.

**What you'd actually say in the interview:** *"I wouldn't block the launch on this alone — the point estimate (0.8pp) clears the MDE comfortably, and the lower bound is close. But I'd flag that the practical-significance bar is borderline, not clearly cleared, and I'd want to see it hold in a follow-up window or a second market before calling it conclusively worth the engineering cost."* This is a stronger answer than a clean "yes it worked" — it shows you distinguish between a statistically real effect and a business-confidently-actionable one, which is precisely what Section 10's practical-significance concept is for.

### Step 7 — Tie back to LLM evaluation (connects to your Section 5 in the main interview-prep doc)

Worth saying explicitly if the interviewer probes further: this A/B test validates that summaries *move behavior*. It says nothing about whether the summaries are *faithful* to the underlying reviews — that's a separate evaluation question (Hamel's framework, judge-human agreement), and a feature could lift conversion while occasionally misrepresenting a restaurant. Both checks are needed; neither substitutes for the other.

---

## 16. FAQ Bank (in the same build order as the doc)



**Q: Why do we never "prove" the null?** We only fail to reject it — absence of evidence isn't evidence of absence.
**Q: What does the p-value actually measure?** Pr(data this extreme or more | H₀ true). Not Pr(H₀ true).
**Q: Type 1 vs Type 2 error?** Type 1 = false positive, rate α. Type 2 = false negative, rate β.
**Q: What is statistical power?** Probability of correctly rejecting H₀ when the alternative is true; Power = 1 − β.
**Q: One-tailed vs two-tailed — when?** One-tailed only with a pre-registered reason the effect can only go one direction; otherwise two-tailed by default.
**Q: What does a 95% CL actually mean?** If you repeated the sampling 100 times, ~95 of the intervals would contain the true value. NOT a 95% chance for this one interval.
**Q: Why does less data widen a CI?** Standard error (σ/√n or s/√n) grows as n shrinks, directly widening the margin of error.
**Q: CL vs α relationship?** `CL = 1 − α`; a 95% CI excluding the null value corresponds to rejecting H₀ at α=0.05.
**Q: Statistically significant but not practically significant — what do you check?** The CI excludes zero (real effect) but its lower bound sits below `d_min`. Always check the CI against d_min, not just against zero, before recommending a launch.
**Q: Why pooled SE for the test statistic but unpooled for the CI in a two-proportion test?** Pooled SE encodes the null hypothesis (p_ct = p_tr), which is what the test statistic is evaluated against. The CI describes the actual estimated difference under the alternative, so each arm's own variance is used.

---

## 17. Key Concepts Summary (same order as the doc)

| # | Concept | Core Idea | Formula |
|---|---|---|---|
| 1 | Null/Alternative | Default no-effect claim vs. what you'd conclude otherwise | H₀ vs H₁ |
| 2 | P-Value | Pr(extreme data \| H₀ true) | reject if p < α |
| 3 | Significance level (α) | Pre-set false-positive tolerance | typically 0.05 |
| 4 | Type 1 / Type 2 Error | False positive / false negative | rates α / β |
| 5 | Power | Pr(detect true effect) | 1 − β; aim ≥ 0.80 |
| 6 | One- vs two-tailed | Direction(s) tested | design choice, set before test |
| 7 | CI | Range estimating a fixed parameter | p̂ ± z*√(p̂(1−p̂)/n) etc. |
| 8 | Confidence Level | Long-run coverage rate | 90/95/99% |
| 9 | CL vs α | Same inference, two views | CL = 1 − α |
| 10 | MDE / Peeking / SRM / Practical sig. | Real-world pitfalls | set MDE pre-test; check SRM before metrics; compare CI to d_min |

---

## 18. Resources

| Type | Resource |
|---|---|
| Textbook | *OpenIntro Statistics* — free |
| Course | Khan Academy: Hypothesis Testing & CIs |
| Reference | NIST Engineering Statistics Handbook |
| Video | StatQuest — p-values, CIs, power (see main interview-prep doc) |
| Book (owned) | Kohavi, *Trustworthy Online Controlled Experiments* — ch. 1–3, 17 |
