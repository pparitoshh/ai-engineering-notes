# Test Selection: Z-test vs T-test vs Proportions

**Version:** 1
**Last Updated:** 2026-08-05
**Folder:** `statistics/hypothesis_testing/`
**Source:** Emma Ding interview-prep lecture, restructured into worked-example format
**Companion doc:** `statistics_notes_v3.md` (core hypothesis testing, CI, worked examples) — this file assumes familiarity with p-values, α, Type 1/2 errors, and confidence intervals from that doc, but is self-contained enough to read on its own.

---

## 1. Choosing the Right Test — Metric Type First

Before running any test, one decision determines everything downstream: **what kind of metric are you comparing?**

### The decision, in two questions
1. **Is the metric a proportion (Bernoulli) or a continuous mean?** — asked first because it changes everything downstream.
2. If continuous: **is the sample large, and is the population variance known?**

The proportion branch always terminates in a Z-test. The continuous-mean branch is the only one that ever reaches a T-test question.

```
                    Metric type?
                    /           \
            Proportion       Continuous mean
                |                   |
        Z-test for prop.      σ² known?
        (np≥10, n(1−p)≥10)    /        \
                          Z-test      T-test
                          (rare)    (standard)
```

### Full decision matrix

| Metric type | Sample size (n) | Population variance (σ²) | Distribution assumption | Test |
|---|---|---|---|---|
| Proportion / Bernoulli | Any, with np≥10 and n(1−p)≥10 | Known / derived (σ²=p(1−p)) | Asymptotically normal via CLT | **Z-test for proportions** (or exact binomial for very small n) |
| Continuous mean | Large (n≥30) | **Known** | Any (CLT applies) | **Z-test** |
| Continuous mean | Large (n≥30) | **Unknown** (estimated via s²) | Any (CLT applies) | **T-test** (≈identical to Z-test at this size) |
| Continuous mean | Small (n<30) | **Known** | Must be normally distributed | **Z-test** |
| Continuous mean | Small (n<30) | **Unknown** | Must be normally distributed | **Student's T-test**; if population isn't normal, use a non-parametric test (e.g. Mann-Whitney U) instead |

### Metric type examples
- **Proportion / Bernoulli:** click-through rate, conversion rate, retention rate, churn rate — anything that's a yes/no outcome per user.
- **Continuous:** average order value, revenue per user, session duration, number of likes/comments — anything measured on a numeric scale per user.

### The interview reality check
In practice, population variance σ² is almost never known. So despite the matrix listing four scenarios where Z-tests apply, **T-tests are what you'll actually reach for** whenever you're comparing continuous means — Z-tests for means are mostly a textbook case. Say this explicitly if asked; it signals practical experience over rote memorization.

> **Spoken script:** "First question is always the metric type — proportion or continuous mean. Proportions always resolve to a Z-test, because with Bernoulli data the variance is a direct function of p, so there's nothing left to estimate. Continuous means depend on whether I know the population variance, which in practice I basically never do — so T-test is my default for comparing means, and Z-test for proportions is my default for comparing rates."

---

## 2. Z-Distribution vs T-Distribution

| Feature | Standard Normal (Z) | Student's t |
|---|---|---|
| Parameters | μ=0, σ²=1, fixed | Degrees of freedom (df = n−1) |
| Tail thickness | Thin — low probability of extreme values | **Fat** — higher probability of extreme values |
| Source of extra spread | None — sampling noise only | Sampling noise **plus** uncertainty in estimating σ² from s² |
| Confidence interval | Narrower, for a given α | **Wider** — compensates for the extra parameter uncertainty |
| Convergence | Fixed | Approaches Z as df→∞ |

**Visually:** plot both curves and the t-distribution sits visibly higher than the normal curve past roughly ±2 standard deviations — that extra area in the tails is exactly what a t-based confidence interval has to account for by being wider.

### Degrees of freedom
Once the sample mean x̄ is computed from n values, only n−1 of them are free to vary — the last one is determined by the constraint that they must average to x̄. That's why df = n−1 for a one-sample test, and df = n₁+n₂−2 for a two-sample pooled test.

**Why this matters practically:** as n grows past ~30, the extra uncertainty in estimating σ from s shrinks, and t converges rapidly to Z — which is exactly why the matrix above treats large-n Z-tests and T-tests as practically interchangeable.

> **Spoken script:** "The t-distribution has fatter tails than the normal, because on top of ordinary sampling noise, it's also accounting for the fact that we estimated the standard deviation from the sample instead of knowing it. That extra uncertainty means we need a wider interval to hit the same confidence level. As sample size grows, that extra uncertainty shrinks, and t converges to a standard normal."

---

## 3. Why Proportions Never Use a T-Test — a Classic Trick Question

A standard interview probe: *"Why do we use a Z-test for proportions instead of a T-test?"*

### The short, defensible answer
The T-distribution formally arises from the ratio of a standard normal variable to the square root of an independent chi-squared variable divided by its degrees of freedom — that structural relationship comes from estimating a normal population's variance with s². **Binary Bernoulli outcomes don't have that structure**, so there's no theoretical basis for a proportion statistic to follow a T-distribution.

### The slightly deeper answer, if pushed
By the CLT, the difference between two sample proportions is asymptotically normal. By **Slutsky's theorem** — if a statistic converges in distribution to a normal and the denominator you're dividing by converges in probability to a constant, the ratio also converges to normal — and since the standard error estimate `√(p̂(1−p̂)/n)` converges in probability to the true standard error, the whole test statistic converges directly to a **standard normal**, not a t-distribution.

### The practical caveat, worth adding unprompted
At large sample sizes (n≥1000, which most product experiments hit easily), a T-test applied to proportion data gives virtually identical p-values and confidence intervals to a Z-test anyway — because t converges to z (Section 2). So the theoretically "wrong" choice barely matters in practice at scale.

> **Spoken script:** "Theoretically, Z-test is correct here because the statistic converges via Slutsky's theorem and CLT to standard normal, not t — there's no chi-squared structure underlying a Bernoulli outcome the way there is for a normal population's variance estimate. Practically, at the sample sizes we run experiments at, it wouldn't change the conclusion either way." That two-part answer is what separates a memorized rule from actual understanding.

---

## 4. The Three Interview Question Formats

Worth knowing the shape of what's coming, not just the content. Interviewers probing hypothesis testing tend to test it three distinct ways:

| Format | What it's really testing | Example |
|---|---|---|
| **Conceptual** | Direct statistical knowledge | "Z-test vs T-test — what's the difference, and when would you use one over the other?" |
| **A/B decision** | Applying inference to a business call | "Primary metric is significant at p=0.04, but a secondary guardrail metric shows a minor negative trend — do you launch?" |
| **SQL + statistics** | Whether you can go from raw data to a decision, not just recite formulas | "Write SQL to pull control/treatment engagement logs, compute group means and variances, and calculate the test statistic." |

The third format is the one people under-prepare for — it tests whether you can bridge data extraction and statistical computation, not just one or the other in isolation.

### The SQL-computed t-statistic, conceptually
```sql
-- Step 1: aggregate per variant
SELECT variant,
       COUNT(*)            AS n,
       AVG(metric)          AS mean,
       VARIANCE(metric)     AS var
FROM engagement_logs
GROUP BY variant;

-- Step 2 (application layer or a second query): combine into the test statistic
-- t = (mean_treatment - mean_control) / sqrt(var_treatment/n_treatment + var_control/n_control)
```
This is the **unpooled (Welch's)** form of the two-sample t-statistic — appropriate when you're not assuming equal variances between groups, which is often the safer default when pulling live SQL aggregates you haven't already variance-checked.

> **Spoken script:** "I'd group by variant to get count, mean, and variance for each arm — that's straightforward SQL. Then the test statistic is the difference in means divided by the pooled or unpooled standard error, depending on whether I'm willing to assume equal variances. I'd usually reach for the unpooled form first, since assuming equal variance is an extra assumption I haven't checked yet from raw aggregates."

---

## 5. Worked Example — SQL-to-Statistic, End to End

**Scenario:** `engagement_logs` table, one row per user, columns `(user_id, variant, metric)`. Compute whether treatment beats control.

**Step 1 — SQL aggregation:**
```sql
SELECT variant, COUNT(*) AS n, AVG(metric) AS mean, VARIANCE(metric) AS var
FROM engagement_logs
GROUP BY variant;
```
Suppose this returns:
- Control — n=1000, mean=1.40, var≈0.0312
- Treatment — n=1000, mean=2.03, var≈0.0343

**Step 2 — Test statistic (unpooled/Welch's form, since we haven't assumed equal variance from raw SQL output):**
```
SE = √(var_t/n_t + var_c/n_c) = √(0.0343/1000 + 0.0312/1000) ≈ 0.00810
t  = (2.03 − 1.40) / 0.00810 ≈ 77.8
```

**Sanity check — the step people skip:** this t-value is enormous, far beyond any realistic critical value. When a computed test statistic looks implausibly large, the more likely explanation is a units or aggregation error — most commonly, confusing **variance of individual values** (what SQL's `VARIANCE()` returns) with **variance of the mean** (what the standard-error formula actually needs, i.e. `var/n` per group). The formula above already divides by n correctly — but it's exactly the kind of division a candidate under time pressure forgets, producing a t-statistic that's off by a factor of √n and looks suspiciously huge. Catching an implausible number before trusting it is precisely what the SQL+stats interview format is testing.

**Decision:** at df≈998 (large n) this easily clears any α=0.05 threshold — statistically significant. The number itself being unusually large is worth flagging out loud in an interview ("that seems too large — let me double check the variance-to-SE conversion") rather than reporting it silently, since a good interviewer is watching for exactly that instinct.

**Always the next question:** statistical significance is never the full answer — compare the effect size against your pre-registered minimum detectable effect (MDE) before recommending a launch decision.

---

## 6. FAQ Bank

**Q: Z-test vs T-test — the one-line answer?**
Proportions always use a Z-test, because Bernoulli variance is a direct function of p with nothing left to estimate. Continuous means use a T-test whenever population variance is unknown — which in practice is nearly always.

**Q: Why does a proportion test never use a T-test, even in theory?**
The T-distribution arises from a specific structural relationship (normal ÷ √(chi-squared/df)) tied to estimating a normal population's variance. Bernoulli outcomes don't have that structure. By Slutsky's theorem and the CLT, the proportion test statistic converges directly to standard normal instead.

**Q: If a T-test on proportions is theoretically wrong, does it matter?**
Not much in practice — at typical experiment sample sizes (n≥1000), T converges to Z and the two tests give virtually identical p-values and CIs. State the theoretical answer first, then the practical caveat.

**Q: What's the actual rule for "large enough" sample size?**
n≥30 is the traditional threshold where the CLT lets you treat the sampling distribution of the mean as approximately normal regardless of the underlying population shape. Below that, you need the underlying population itself to be normally distributed, or you fall back to a non-parametric test.

**Q: Why does degrees of freedom matter for the shape of the t-distribution?**
Lower df means more uncertainty in the variance estimate, so fatter tails and a lower peak. As df grows, that uncertainty shrinks and the t-distribution converges to the standard normal — by df≈30 the two are nearly indistinguishable for practical purposes.

**Q: What's the difference between pooled and unpooled (Welch's) t-test?**
Pooled assumes both groups share the same underlying variance and combines them into one shared estimate — appropriate when you've checked variances are similar. Unpooled (Welch's) estimates each group's variance separately and is the safer default when you haven't verified that assumption, at the cost of a slightly more complex degrees-of-freedom calculation.

**Q: How do you sanity-check a computed test statistic before trusting it?**
Ask whether the magnitude is plausible given the effect size and sample size you'd intuitively expect. An implausibly large or small statistic is more often a unit-conversion or aggregation-grain error — like confusing variance of individual observations with variance of the mean — than a genuinely extreme effect.

---

## 7. Key Concepts Summary

| # | Concept | Core Idea | Formula / Rule |
|---|---|---|---|
| 1 | Test selection | Proportion → always Z-test; continuous mean → T-test unless σ² is known (rare) | see Section 1 decision tree |
| 2 | Z vs T distribution | T has fatter tails, extra spread from estimating σ² | df = n−1 (one-sample), n₁+n₂−2 (two-sample pooled) |
| 3 | Proportions & T-tests | No theoretical basis — Bernoulli lacks the chi-squared structure T requires | converges to Z via Slutsky's theorem + CLT |
| 4 | Convergence | T approaches Z as sample size grows | practically identical by n≥30 |
| 5 | Welch's (unpooled) t-test | Doesn't assume equal variance between groups | SE = √(var₁/n₁ + var₂/n₂) |
| 6 | Interview question formats | Conceptual, A/B decision, SQL+stats combined | prepare for all three, not just one |

---

## 8. Resources

| Type | Resource |
|---|---|
| Source lecture | Emma Ding — hypothesis testing interview prep (video) |
| Blog | Emma Ding — 7 A/B Testing Questions and Answers in Data Science Interviews |
| Reference | *OpenIntro Statistics* — free, chapter on inference for means vs proportions |
| Companion doc | `statistics_notes_v3.md` — core hypothesis testing, CI, and worked A/B examples |
