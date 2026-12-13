# A/B Testing Analysis: The 5-Step Framework

**Version:** 1
**Last Updated:** 2026-08-05
**Folder:** `statistics/hypothesis_testing/`
**Source:** Emma Ding interview-prep lecture, restructured into worked-example format
**Companion docs:** `statistics_notes_v3.md` (core hypothesis testing, CI), `test_selection_notes.md` (Z vs T vs proportions) — this file is the applied layer that sits on top of both: given a test result, how do you actually decide whether to launch? Every formula below is derived, not just stated — including a direct note in Case Study 1 on the pooled-vs-unpooled standard error question, since that detail is easy to gloss over.

---

## 1. The 5-Step Framework

The single most useful structure to have memorized for an A/B testing interview question — it turns "is this significant?" into a repeatable, narratable process instead of a scramble.

```
1. Select the test        →  metric type, sample size, variance assumption
2. Define hypotheses       →  H0: d = 0,  H1: d ≠ 0
3. Statistical significance → compute test statistic, compare to critical value
4. Practical significance   → build the CI, compare to d_min
5. Launch decision          → combine steps 3 and 4
```

| Step | What you do | What it answers |
|---|---|---|
| 1. Select test | Identify metric type (Bernoulli vs continuous), check n and variance assumptions | Z-test for proportions? Pooled T-test? Welch's T-test? |
| 2. Define hypotheses | State H₀: d=0 (no effect), H₁: d≠0 (two-tailed) | What are we actually testing? |
| 3. Statistical significance | Compute point estimate d̂, standard error, test statistic; compare to critical value | Is there a real, non-zero effect? |
| 4. Practical significance | Build the 95% CI (d̂ ± ME); compare the **lower bound** against d_min | Is the effect large enough to matter for the business? |
| 5. Launch decision | Combine steps 3 and 4 via the decision matrix (Section 5) | Ship it, kill it, or run longer? |

> **Spoken script — say this to open ANY A/B testing case question:** "I'd work through this in five steps: first pick the right test based on the metric type and what I know about variance, then state the null and alternative hypotheses, then check statistical significance with a test statistic, then check practical significance with a confidence interval against our minimum effect size, and only then make a launch call combining both. Statistical significance alone isn't a launch decision — it just tells us the effect is probably real, not that it's big enough to matter."

The two case studies below are the same underlying scenarios as the main hypothesis-testing worked examples — restructured explicitly around these five steps so the framework itself is what you're rehearsing, not just the arithmetic.

---

## 2. Case Study 1 — Bernoulli Metric (Two-Sample Z-Test for Proportions)

**Scenario:** a new button color, tested against the old one. Primary metric: click-through probability.

- N_control = 1,000, N_treatment = 1,000
- Control clicks: 11 (p̂_C = 1.1%). Treatment clicks: 23 (p̂_T = 2.3%)
- Practical significance boundary d_min = 0.01 (1.0 percentage point)
- α = 0.05 (95% confidence)

### Step 1 — Select the test

**Why this is a Bernoulli metric:** each user either clicks (1) or doesn't (0) — that's the definition of a Bernoulli random variable, a single trial with two outcomes. When you average many Bernoulli trials, the sample proportion p̂ = X/N is your estimate of the true click probability p.

**Why we check n·p̂ ≥ 10 before proceeding:** a proportion's true sampling distribution is *binomial*, not normal. Everything downstream — the Z-statistic, the CI formula — relies on approximating that binomial distribution as normal, which only works well once you have enough successes (and enough failures) for the distribution to stop being lopsided. n·p̂ ≥ 10 and n·(1−p̂) ≥ 10 is the standard rule of thumb for "the normal approximation is safe to use here." If this check failed, you'd need an exact binomial test instead — the Z-test would be invalid.

```
n_C · p̂_C = 1000 × 0.011 = 11 ≥ 10  ✓  (successes)
n_T · p̂_T = 1000 × 0.023 = 23 ≥ 10  ✓  (successes)
```
(n·(1−p̂) is comfortably in the hundreds for both groups, so that side of the check isn't the binding constraint here — it's included for completeness.)

Both pass → **two-sample Z-test for proportions** is valid.

### Step 2 — Define hypotheses
```
H₀: p_T − p_C = 0   (d = 0, no true difference)
H₁: p_T − p_C ≠ 0   (d ≠ 0, some true difference, direction unspecified — two-tailed)

d̂ = p̂_T − p̂_C = 0.023 − 0.011 = 0.012  (1.2 percentage points)
```
d̂ is our **point estimate** of the true (unknown) difference d — the single best guess we can make from the sample data. Everything from here is about quantifying how much to trust that guess.

### Step 3 — Statistical significance

**Why we pool the proportions here.** The null hypothesis H₀ *assumes* p_C = p_T — that there's one true underlying click rate shared by both groups, and any observed difference is just sampling noise. If that assumption is true, the best estimate of that single shared rate isn't either group's individual p̂ — it's *all the data from both groups combined*, since combining doubles your effective sample size for estimating one number:

```
p̂_pool = (X_C + X_T) / (N_C + N_T) = (11 + 23) / (1000 + 1000) = 34/2000 = 0.017
```
This is exactly the logic of hypothesis testing: compute everything *as if the null hypothesis were true*, then see how surprising your actual observation would be under that assumption.

**Why the standard error formula looks the way it does.** The variance of a single proportion estimate is p(1−p)/n — this comes directly from the variance of a binomial proportion. Since we're looking at the *difference* between two independent proportions, and the variance of a difference between independent quantities is the sum of their variances:
```
Var(p̂_T − p̂_C) = Var(p̂_T) + Var(p̂_C) = p(1−p)/N_T + p(1−p)/N_C = p(1−p)·(1/N_T + 1/N_C)
```
Substituting the pooled estimate p̂_pool for the unknown true p (since under H₀ they're the same p) gives the pooled standard error:
```
SE_pool = √( p̂_pool(1−p̂_pool) × (1/N_C + 1/N_T) )
        = √( 0.017 × 0.983 × (1/1000 + 1/1000) )
        = √( 0.017 × 0.983 × 0.002 )
        ≈ 0.00578
```

**Why we divide d̂ by SE_pool to get a Z-score.** This converts our observed difference into "how many standard errors away from zero is it" — a universal unit that lets us compare against a known reference distribution (the standard normal) regardless of the metric's original scale:
```
Z = d̂ / SE_pool = 0.012 / 0.00578 ≈ 2.076
```

**Why 1.96 is the critical value.** For a two-tailed test at α=0.05, we're asking "how extreme would this result need to be for there to be less than a 5% chance of seeing it by pure chance, split across both directions (2.5% each tail)?" 1.96 is the Z-score beyond which only 2.5% of the standard normal distribution's area lies in each tail — a fixed property of the normal distribution, not something recalculated per problem.

```
|Z| = 2.076 > 1.96  →  reject H₀. Statistically significant.
```
In words: if the true click rates really were equal, we'd see a difference this large (or larger) by chance less than 5% of the time. That's unlikely enough that we conclude the difference is probably real.

### Step 4 — Practical significance

**Why we build a confidence interval instead of stopping at "significant."** The Z-test in Step 3 only answers "is the difference probably not zero?" It says nothing about *how big* the difference plausibly is. The CI gives a range of values the true difference is consistent with — what we actually need to judge business impact.

**A note on which standard error to use here — pooled vs unpooled.** Step 3's pooled SE was justified by the null hypothesis's assumption that p_C = p_T. But we're no longer testing that assumption in Step 4 — we're estimating the actual, potentially-unequal true difference. The more textbook-rigorous choice is an **unpooled** standard error, using each group's own observed proportion:
```
SE_unpooled = √( p̂_C(1−p̂_C)/N_C + p̂_T(1−p̂_T)/N_T )
            = √( 0.011×0.989/1000 + 0.023×0.977/1000 )
            ≈ 0.00578
```
Notice this comes out to essentially the same value as SE_pool (0.00578 either way) — with equal sample sizes and proportions this close together, pooled and unpooled SE nearly coincide. **In practice, many treatments (including the lecture this doc is based on) simply reuse SE_pool for the CI as well, since the difference is usually negligible.** Both are shown here so the reasoning is transparent rather than silently picking one; either gives the same practical conclusion below.

```
ME = Z_{α/2} × SE ≈ 1.96 × 0.00578 ≈ 0.0113
CI = d̂ ± ME = 0.012 ± 0.0113 → [0.0007, 0.0233]
```

**Comparing against d_min — two different numbers, two different answers:**
```
Compare the point estimate:     d̂ = 0.012   >  d_min = 0.01   → looks like a win
Compare the CI's lower bound:   0.0007       <  d_min = 0.01   → not so clear
```
The point estimate (0.012) is our single best guess, and it clears the 0.01 bar. But the CI — [0.0007, 0.0233] — represents the *range* of true effects the data is consistent with, and the low end of that range (0.0007) is nowhere near 0.01. Our best guess looks good, but we can't rule out that the true effect is only 0.07 percentage points — far below the threshold. Using the point estimate alone would overstate how confident we should be. This is the step people skip: checking the whole interval against the threshold, not just the point estimate.

### Step 5 — Launch decision
**DO NOT LAUNCH.**

The result is statistically significant — we're confident the true effect is greater than zero. But the CI's lower bound falls below d_min, so we can't be confident the true gain is large enough to justify the engineering and design cost of shipping it. Statistically real, but not confidently big enough.

> **Spoken script:** "The test is statistically significant — the confidence interval excludes zero. But the interval's lower bound is 0.07 percentage points, which is below our 1-point practical significance threshold. So while I'm confident there's *some* positive effect, I'm not confident it's *big enough* to be worth shipping. I'd either not launch, or run the test longer to narrow the interval and see if the lower bound clears the bar."

---

## 3. Case Study 2 — Continuous Metric (Two-Sample Pooled T-Test)

**Scenario:** does a new feature change how many posts a user creates? Primary metric: average posts per user (continuous).

- N_control = 30, N_treatment = 30
- Control mean = 1.4 posts/user, Treatment mean = 2.0 posts/user
- Sample variances assumed similar across groups
- Practical significance boundary d_min = 0.05
- α = 0.05

### Step 1 — Select the test

**Why this is a continuous metric:** posts per user is a count that can take many values (0, 1, 2, 3...) and can be meaningfully averaged — unlike a Bernoulli metric, there's no single yes/no event per user.

**Why pooled T-test specifically, not Z-test:** two things push us away from a Z-test. First, population variance σ² is unknown — we only have the sample variance s², which is standard in practice (see Section 1's "interview reality check"). Second, n=30 per group sits right at the traditional small/large sample boundary, so we can't fully lean on the Central Limit Theorem the way we could with n=1000. Using the *t*-distribution instead of the normal accounts for the extra uncertainty that comes from estimating variance rather than knowing it.

**Why pooled rather than Welch's:** pooling requires assuming the two groups' variances are similar — stated as an assumption in this scenario. When that assumption holds, pooling gives a more precise (lower-variance) estimate of the shared variance than treating the two groups separately would. See Section 4 for what changes when that assumption doesn't hold.

→ **Two-sample pooled T-test.**

### Step 2 — Define hypotheses
```
H₀: μ_T − μ_C = 0
H₁: μ_T − μ_C ≠ 0

d̂ = x̄_T − x̄_C = 2.0 − 1.4 = 0.6 posts/user   (rounded group means; using the more precise underlying values below, d̂ = 0.633)
```

### Step 3 — Statistical significance

**Why degrees of freedom = N_C + N_T − 2.** Each group "uses up" one degree of freedom to estimate its own sample mean (once you know x̄_C and all-but-one of the control observations, the last one is determined). With two groups, you lose two degrees of freedom total from N_C + N_T observations:
```
df = N_C + N_T − 2 = 30 + 30 − 2 = 58
```

**Why pooled variance is a weighted average of the two groups' variances.** Each group contributes a sum of squared deviations from its own mean (SS = Σ(xᵢ − x̄)²). Pooling combines both groups' total squared deviation and divides by the combined degrees of freedom — this is why it's a *weighted* average rather than a simple one, weighting each group's contribution by its own degrees of freedom (N−1):
```
s²_pool = ( (N_C−1)s²_C + (N_T−1)s²_T ) / df  =  (SS_C + SS_T) / df
```
Using illustrative sum-of-squares values SS_C ≈ 31.2 and SS_T ≈ 34.3 for this data:
```
s_pool = √( (31.2 + 34.3) / 58 ) ≈ 1.062   (pooled standard deviation)
```

**Why the standard error formula has the 1/N_C + 1/N_T shape.** Same logic as Case Study 1's Step 3 — the variance of a difference between two independent sample means is the sum of each mean's own variance, and each mean's variance is (population variance)/n. Substituting the pooled estimate for the (assumed shared) population variance:
```
SE_pool = √( s²_pool × (1/N_C + 1/N_T) ) = 1.062 × √(1/30 + 1/30) = 1.062 × 0.258 ≈ 0.274
```

**The test statistic — same "how many standard errors from zero" logic as the Z-test:**
```
T = d̂ / SE_pool = 0.633 / 0.274 ≈ 2.31
```

**Why the critical value comes from a t-table, not 1.96.** With finite degrees of freedom, the t-distribution has fatter tails than the normal (more probability mass in extreme values), so the cutoff for "unlikely by chance" needs to be further out than 1.96. At df=58, α=0.05 two-tailed, the critical value is:
```
t*(df=58, α=0.05, two-tailed) ≈ 2.002
```
(As df grows large, this value converges toward 1.96 — see the companion test-selection doc for why.)

```
T = 2.31 > 2.002  →  reject H₀. Statistically significant.
```

### Step 4 — Practical significance

**Same margin-of-error logic as before, using the t critical value instead of z:**
```
ME = t* × SE_pool = 2.002 × 0.274 ≈ 0.548
CI = d̂ ± ME = 0.633 ± 0.548 → [0.085, 1.181]
```

**Compare both bounds against d_min = 0.05:**
```
CI lower bound = 0.085  >  d_min = 0.05   ✓
CI upper bound = 1.181  >  d_min = 0.05   ✓
```
Unlike Case Study 1, the *entire* interval — not just the point estimate — sits above the practical significance threshold. Even the most pessimistic value consistent with the data (0.085) still clears the bar.

### Step 5 — Launch decision
**LAUNCH THE FEATURE.**

Statistically significant AND the entire confidence interval clears the practical significance bar — high confidence the true effect size comfortably exceeds the minimum threshold for business impact.

> **Spoken script:** "Here both bounds of the confidence interval sit above our minimum effect size — not just the point estimate, the whole interval. That's the strongest form of the answer: I'm not just confident there's an effect, I'm confident the effect is big enough to matter. That combination is what makes this a clean launch recommendation."

**Contrast the two cases explicitly if asked:** Case 1 and Case 2 both cleared statistical significance — the difference is entirely in Step 4. Case 1's CI straddled the practical significance boundary; Case 2's CI cleared it entirely. Same statistical rigor, opposite launch decisions. That contrast is the whole point of the 5-step framework — Step 3 alone would have said "launch" in both cases, and been wrong once.

---

## 4. Special Case — Welch's T-Test (Unequal Variances or Sample Sizes)

Case Study 2 assumed similar variances between groups — that assumption is what allows pooling. In practice, control and treatment groups often have **unequal variances** (σ²_C ≠ σ²_T) or **unequal sample sizes** (N_C ≠ N_T), and pooling becomes the wrong move.

| | Pooled T-test | Welch's T-test |
|---|---|---|
| Requires equal variances? | Yes | Not required |
| Requires equal sample sizes? | Yes | Not required |
| Standard error | Pooled SE (one shared estimate) | Unpooled SE (each group's own variance) |
| Degrees of freedom | df = N_C + N_T − 2 | Welch-Satterthwaite equation (adjusts downward) |

### Unpooled standard error
When standard deviations differ meaningfully (a common rule of thumb: one sample SD is more than double the other), don't pool:
```
SE_unpooled = √( s²_C/N_C + s²_T/N_T )
```
This is the same unpooled form used for the CI in the proportions case (Section 2, Step 4) and for the SQL-derived example in the companion test-selection doc — unpooled SE shows up whenever you're not willing to assume the two groups behave identically.

### Welch-Satterthwaite degrees of freedom
```
df_Welch = (s²_C/N_C + s²_T/N_T)² / [ (s²_C/N_C)²/(N_C−1) + (s²_T/N_T)²/(N_T−1) ]
```
**You are not expected to compute this from memory in an interview.** What you're expected to say:

> **Spoken script:** "If sample variances differ significantly, or sample sizes are unequal, I'd use Welch's T-test instead of a standard pooled T-test. Welch's uses unpooled standard errors and adjusts the degrees of freedom downward, which avoids an inflated Type I error rate you'd otherwise get from wrongly assuming equal variances."

**Why df gets adjusted *downward*, intuitively:** pooling extracts more information by assuming the two variance estimates are estimating the same thing, which effectively gives you more degrees of freedom. Once you drop that assumption, you're estimating two separate variances instead of one shared one, and Welch's correction accounts for the extra uncertainty that introduces — usually landing somewhere between min(N_C,N_T)−1 and N_C+N_T−2.

---

## 5. Decision Matrix for Launch Recommendations

The full 2×2 that Steps 3 and 4 combine into — memorize the shape of this table, not just each cell.

| Statistical significance (p<α)? | Practical significance (CI_min > d_min)? | Recommendation | Why |
|:---:|:---:|:---:|---|
| **No** | **No** | **Do not launch** | No evidence of an effect at all — risk of shipping something neutral or negative. |
| **Yes** | **No** | **Do not launch** | A real, detectable effect exists, but the lower CI bound falls below the business-value threshold — this is Case Study 1 above. |
| **Yes** | **Yes** | **Launch** | Strong statistical evidence and high confidence the impact exceeds the threshold — this is Case Study 2 above. |
| **No** | **Yes** | **Run longer / increase N** | High point estimate but the test is underpowered — a wide CI that overlaps zero despite looking promising. More data narrows the interval and may resolve it either way. |

**The row people get wrong is the second one** — "statistically significant" gets treated as synonymous with "ship it," and Case Study 1 is the direct counter-example. **The row people forget exists is the fourth** — a non-significant result with a large point estimate isn't necessarily a dead end, it can mean the test just needs more data (tie back to power and MDE from the companion CI doc).

> **Spoken script:** "Statistical and practical significance are two separate axes, and only one combination is a clean launch: both yes. Significant-but-not-practical means a real effect too small to justify shipping. Not-significant-but-a-promising-point-estimate usually means the test is underpowered, not that the feature failed — that's a 'collect more data' outcome, not a 'kill it' outcome."

---

## 6. FAQ Bank

**Q: Walk me through how you'd analyze an A/B test result, structurally.**
Five steps: select the test based on metric type and variance assumptions, define the null and alternative hypotheses, check statistical significance via a test statistic against a critical value, check practical significance via a confidence interval against a minimum effect size, then combine both into a launch decision.

**Q: A result is statistically significant. Do you launch?**
Not on that alone. Statistical significance only tells you the effect probably isn't zero. You still need to check whether the confidence interval's lower bound clears your practical significance threshold — a real effect can still be too small to be worth shipping.

**Q: A result isn't statistically significant, but the point estimate looks promising. What do you do?**
Check whether the test was adequately powered. A non-significant result with a large point estimate and a wide confidence interval overlapping zero is often a signal to run longer and collect more data, not evidence the feature doesn't work.

**Q: When do you use pooled vs Welch's T-test?**
Pooled when you're willing to assume similar variances (and ideally similar sample sizes) between groups. Welch's when variances differ meaningfully or sample sizes are unequal — it uses unpooled standard errors and adjusts degrees of freedom downward to avoid an inflated Type I error rate.

**Q: Why does the practical significance check use the CI's lower bound specifically, not the point estimate?**
The point estimate is a single guess; the CI expresses the range of plausible true effects. If you only checked the point estimate, you'd be making a launch decision based on the most optimistic reading of noisy data. Requiring the *lower* bound to clear d_min means you're confident the effect is big enough even in something close to the worst case consistent with the data.

---

## 7. Key Concepts Summary

| # | Concept | Core Idea | Rule |
|---|---|---|---|
| 1 | 5-step framework | Select test → hypotheses → statistical sig. → practical sig. → decision | Always run all five, in order |
| 2 | Statistical significance | Is there a real (non-zero) effect | p < α, or \|test statistic\| > critical value |
| 3 | Practical significance | Is the effect big enough to matter | compare CI's **lower bound** to d_min |
| 4 | Launch decision | Combine both significance checks | see Section 5 decision matrix |
| 5 | Pooled vs Welch's T-test | Whether variances/sample sizes are assumed equal | unequal → Welch's, unpooled SE, adjusted df |

---

## 8. Resources

| Type | Resource |
|---|---|
| Source lecture | Emma Ding — A/B testing analysis interview prep (video) |
| Companion doc | `statistics_notes_v3.md` — core hypothesis testing, CI mechanics, same underlying worked examples |
| Companion doc | `test_selection_notes.md` — how to choose Z-test / pooled T-test / Welch's T-test in the first place |
| Reference | Kohavi, *Trustworthy Online Controlled Experiments* — practical significance and launch decisions in industry practice |
