# Statistics Foundations: The Building Blocks Behind Every Formula

**Version:** 1
**Last Updated:** 2026-08-05
**Folder:** `statistics/hypothesis_testing/`
**Purpose:** the prerequisite layer. `statistics_notes_v3.md`, `test_selection_notes.md`, and `ab_testing_framework_notes.md` all use SE, variance rules, standardization, and critical values as given. This doc derives each of those once, from first principles, with a worked example immediately after every definition — so nothing downstream is a formula you're trusting blindly.

**How to read this:** each section is definition → why it's true → a small numeric example applying it, in that order, every time. Read this before the other three docs, or whenever a formula in them feels like it appeared from nowhere.

---

## 1. Population vs Sample — Parameter vs Statistic

**Definition.** A *population* is the entire group you care about (every HelloFresh customer, every possible experiment run forever). A *parameter* is a true numeric fact about that population — the true mean μ, true proportion p, true variance σ². A *sample* is the subset of data you actually collected, and a *statistic* is a number computed from that sample — x̄, p̂, s² — used to **estimate** the corresponding parameter.

**Why the distinction matters.** You never observe μ or p directly — you only ever see x̄ or p̂, which vary from sample to sample. Every formula in this document exists to answer one question: *given that a statistic bounces around from sample to sample, how much should I trust the one I got?*

**Example.** The true click-through rate across every user who will ever see a button is p — a fixed number you'll never know exactly. You run an experiment on 1,000 users and observe p̂ = 0.023. p̂ is your statistic; p is the parameter it's estimating. Everything from Section 4 onward is about quantifying the gap between p̂ and p.

| | Population | Sample |
|---|---|---|
| Mean | μ | x̄ |
| Proportion | p | p̂ |
| Variance | σ² | s² |
| Size | N (often infinite/unknown) | n |

---

## 2. Random Variables — Bernoulli vs Continuous

**Definition — Bernoulli.** A Bernoulli random variable X takes value 1 with probability p and 0 with probability (1−p). This is the mathematical object underneath every proportion metric — a click, a conversion, a churn event.

**Deriving Var(X) = p(1−p) from scratch.** This formula gets used constantly (every proportion SE formula depends on it) but is rarely proven. Start from the definition of variance: Var(X) = E[X²] − (E[X])².
```
E[X] = 1·p + 0·(1−p) = p
E[X²] = 1²·p + 0²·(1−p) = p        (since X² = X when X is 0 or 1)
Var(X) = E[X²] − (E[X])² = p − p² = p(1−p)
```
That's the entire derivation — it's short precisely because Bernoulli variables are so simple, which is also why proportions never need a t-distribution (see `test_selection_notes.md` Section 3): there's no separate variance to *estimate* the way there is for a general continuous variable, because Var(X) is a direct, deterministic function of p.

**Example.** If the true click rate is p=0.1, then Var(X) = 0.1 × 0.9 = 0.09 for a single user's click outcome. This is the number that ultimately feeds into every SE formula for proportions in Section 4.

**Definition — Continuous.** A continuous random variable (session duration, revenue, posts per user) can take a range of numeric values. Its variance doesn't have a shortcut formula like Bernoulli's — you estimate it directly from the data via sample variance:
```
s² = ( 1/(n−1) ) × Σ(xᵢ − x̄)²
```
**Why divide by (n−1), not n.** Using n−1 (rather than n) corrects for the fact that x̄ is itself estimated from the same data — once you fix x̄ and n−1 of the values, the last value is determined, so there are really only n−1 independent pieces of information about spread. This is the same "degrees of freedom" idea used in `ab_testing_framework_notes.md`'s t-test.

**Example.** Five posts-per-user observations: 1, 2, 2, 3, 2. Mean x̄ = 2. Squared deviations: 1, 0, 0, 1, 0 → sum = 2. s² = 2/(5−1) = 0.5.

---

## 3. Variance Rules — Why Differences Get Added, Not Subtracted

**Definition.** For two independent random variables A and B:
```
Var(A + B) = Var(A) + Var(B)
Var(A − B) = Var(A) + Var(B)      ← still ADDED, even though it's a difference
```

**Why this is true (not just asserted).** Variance is defined as Var(X) = E[(X − E[X])²]. Expanding Var(A − B):
```
Var(A − B) = E[ ((A−B) − E[A−B])² ] = E[ ((A−E[A]) − (B−E[B]))² ]
           = E[(A−E[A])²] − 2E[(A−E[A])(B−E[B])] + E[(B−E[B])²]
           = Var(A) + Var(B) − 2·Cov(A,B)
```
The middle term is the covariance between A and B. **When A and B are independent, Cov(A,B) = 0** — knowing one tells you nothing about the other — so that term vanishes entirely, leaving Var(A−B) = Var(A) + Var(B). The minus sign in front of B disappears because it gets squared away; only the covariance term would have carried a sign, and independence kills it.

**This single rule is the ancestor of every "two-group difference" SE formula in the other three docs** — the pooled and unpooled SE for both proportions and means all come directly from applying this rule to two independent sample estimates.

**Example.** Control click variance and treatment click variance are each 0.09 (both p=0.1). Since the two groups are independent (different, non-overlapping users):
```
Var(p̂_T − p̂_C) = Var(p̂_T) + Var(p̂_C) = 0.09 + 0.09 = 0.18   (per-user variance; Section 4 divides this down by sample size)
```

---

## 4. Standard Error

**The core idea, before any formula.** Imagine you could rerun the exact same experiment over and over — a new random sample each time — and compute the mean (or proportion) each time. You'd get slightly different numbers each round, just from the luck of who happened to land in your sample. **SE is the standard deviation of *that* list of repeated statistics** — how much the statistic itself bounces around from one sample to the next, purely due to random sampling.

This is different from `s`, the standard deviation of the raw data (how much individual observations vary from each other). SE is one level up — it describes the *statistic*, not the individual data points.

**Why it's the denominator of every test statistic.** Think of SE as "one unit of expected wobble." If your observed difference is large *relative to* how much you'd expect things to wobble by chance alone, that's suspicious — probably a real effect. If the observed difference is small relative to the wobble, it's unremarkable — well within normal random noise. Dividing by SE converts "the raw difference" into "how many units of expected noise is this difference," which is what makes a result feel significant or not:
```
Test statistic = (Observed statistic − Hypothesized parameter) / SE
```
- **Small SE** → high precision → a modest observed difference produces a large test statistic → easier to reject H₀.
- **Large SE** → high noise → you need a much bigger observed difference to be confident it isn't chance.

### 4.1 SE of a sample mean

**Setup.** Start with the sample mean itself: `x̄ = (1/n) × (X₁ + X₂ + ... + Xₙ)` — add up n independent observations and divide by n. Two algebra facts about variance get us from there to a formula.

**Fact 1:** multiplying a random variable by a constant c multiplies its variance by c². (Variance is in *squared* units, so scaling the variable scales variance by the square of that factor.)

**Fact 2:** the variance of a sum of *independent* things is the sum of their variances (Section 3) — different observations don't influence each other, so this applies.

**Derivation, applying both facts to x̄:**
```
Var(x̄) = (1/n)² × Var(X₁ + X₂ + ... + Xₙ)        [Fact 1, constant = 1/n]
        = (1/n)² × [Var(X₁) + Var(X₂) + ... + Var(Xₙ)]   [Fact 2]
        = (1/n)² × n·σ²          [each Xᵢ shares the same variance σ², n of them]
        = σ²/n
```
SE, being a standard deviation, is the square root of that variance: `SE(x̄) = √(σ²/n) = σ/√n`. In practice σ (the true population value) is never known, so we substitute the sample estimate s:
```
SE = s/√n
```

**Example.** Posts-per-user sample: s=0.71 (from s²=0.5 in Section 2), n=5.
```
SE = 0.71/√5 ≈ 0.318
```
Now suppose 20 users had been collected instead of 5 — four times the data:
```
SE = 0.71/√20 ≈ 0.159
```
Notice 0.159 is exactly half of 0.318. That's the √n relationship made concrete: **quadrupling the sample size (5→20) halves the SE**, because √20/√5 = √4 = 2. The practical takeaway: to cut noise in half, you don't need double the data — you need **four times** the data. This same square-root cost reappears in Section 10's sample-size formula.

### 4.2 SE of a sample proportion

**Derivation.** A proportion p̂ = X̄ where each observation is Bernoulli with Var = p(1−p) (Section 2). Applying the same mean-variance logic as 4.1:
```
Var(p̂) = p(1−p)/n
SE(p̂) = √( p̂(1−p̂)/n )     (substituting p̂ for the unknown true p)
```

**Example.** n=1000, p̂=0.023. SE = √(0.023×0.977/1000) ≈ 0.00473.

### 4.3 SE of a difference of two means

**Derivation.** Apply Section 3's variance-addition rule directly to two independent sample means:
```
Var(x̄_T − x̄_C) = Var(x̄_T) + Var(x̄_C) = s²_T/N_T + s²_C/N_C
SE_unpooled = √( s²_T/N_T + s²_C/N_C )
```
If you're willing to assume both groups share the same underlying variance, pool the two sample variances into one shared estimate first (weighted by degrees of freedom — see `ab_testing_framework_notes.md` Section 3 for the full derivation), then plug that single pooled variance into the same shape:
```
SE_pool = √( s²_pool × (1/N_C + 1/N_T) )
```

**Example.** Control: s²=0.0312, n=1000. Treatment: s²=0.0343, n=1000 (unpooled): SE = √(0.0343/1000 + 0.0312/1000) ≈ 0.00810 — this exact number appears in `test_selection_notes.md` Section 5's SQL worked example.

### 4.4 SE of a difference of two proportions

**Derivation.** Identical logic to 4.3, substituting each proportion's Bernoulli variance:
```
SE_unpooled = √( p̂_C(1−p̂_C)/N_C + p̂_T(1−p̂_T)/N_T )
SE_pool     = √( p̂_pool(1−p̂_pool) × (1/N_C + 1/N_T) )     where p̂_pool = (X_C+X_T)/(N_C+N_T)
```

**Example.** This is the exact formula worked numerically in `ab_testing_framework_notes.md` Section 2, Step 3 — p̂_pool=0.017, SE_pool≈0.00578.

---

## 5. Sampling Distributions & the Central Limit Theorem

**Definition.** If you repeated an experiment many times — drawing a fresh sample each time and computing x̄ (or p̂) every time — those repeated statistics would themselves form a distribution: the *sampling distribution*. The **Central Limit Theorem (CLT)** says that this sampling distribution of a mean (or proportion, which is a type of mean) is **approximately normal**, regardless of the shape of the original data, as long as the sample size is large enough (conventionally n≥30).

**Why this matters.** Every z-test and t-test critical value in Section 7 depends on the statistic having a known, well-behaved distribution. Without the CLT, there'd be no justification for using the normal or t curve at all — you'd need to know the exact distribution of the underlying data, which is rarely possible.

**Example.** Individual posts-per-user counts are skewed (most users post 0-2 times, a few post many). But if you drew 1,000 independent samples of 30 users each and plotted the 1,000 resulting sample means, that plot would look approximately bell-shaped — even though no single user's post count looks bell-shaped at all. That bell shape is what licenses treating x̄ as normally distributed in Sections 6-8.

---

## 6. Standardization — Turning Any Statistic into a Z or T Score

**Definition.** Standardization converts a statistic into "how many standard errors away from the hypothesized value is it" — a unitless, universally comparable number:
```
Z (or T) = (Observed statistic − Hypothesized parameter) / SE
```

**Why this works.** By the CLT (Section 5), the observed statistic minus its true mean, divided by its own standard error, follows a known reference distribution (standard normal, or t with the appropriate df) — regardless of whether the original metric was in percentage points, posts, or euros. This is what lets you compare a 1.2-percentage-point lift in CTR against a 0.6-post lift in engagement using the same critical-value table.

**Example.** d̂=0.012, hypothesized value under H₀ is 0 (no difference), SE=0.00578. Z = (0.012 − 0)/0.00578 ≈ 2.076 — this is the exact number from `ab_testing_framework_notes.md` Section 2, Step 3.

---

## 7. The Normal and t Distributions, and Critical Values

**Definition.** A **critical value** is the cutoff on a reference distribution beyond which a result is considered "too extreme to be explained by chance" at your chosen α. For a two-tailed test at α, you split α across both tails (α/2 each) and find the value beyond which only that much area remains.

**Why 1.96 specifically.** For the standard normal distribution, exactly 2.5% of the area lies beyond z=1.96 in each tail — a fixed, calculable property of that distribution's shape, not something re-derived per problem. This is why 1.96 (α=0.05, two-tailed) shows up everywhere.

**Why the t critical value is larger than 1.96 at small df.** The t-distribution has fatter tails than the normal (see `test_selection_notes.md` Section 2) to account for the extra uncertainty of estimating variance from a sample. Fatter tails mean you need to go further out to enclose the same 2.5%-per-tail area.

**Reference table:**

| Distribution | α (two-tailed) | Critical value |
|---|---|---|
| Normal (Z) | 0.10 | 1.645 |
| Normal (Z) | 0.05 | 1.96 |
| Normal (Z) | 0.01 | 2.576 |
| t, df=10 | 0.05 | 2.228 |
| t, df=30 | 0.05 | 2.042 |
| t, df=58 | 0.05 | 2.002 |
| t, df=100 | 0.05 | 1.984 |

**Example.** Notice t's critical value shrinking toward 1.96 as df grows (2.228 → 2.042 → 2.002 → 1.984) — concrete evidence of the convergence described in `test_selection_notes.md` Section 2.

---

## 8. Point Estimate, Margin of Error, and Confidence Interval

**Definition.** A point estimate (d̂, p̂, x̄) is your single best guess at a parameter. A confidence interval widens that single guess into a range, using the same critical value and SE from Sections 6-7:
```
Margin of Error (ME) = critical value × SE
CI = point estimate ± ME
```

**Why this formula is exactly "critical value × SE."** If the statistic is approximately normal (Section 5) with standard error SE, then by definition of the critical value (Section 7), 95% of repeated samples would produce a statistic within ±1.96 SE of the true parameter. Flipping that statement around: the true parameter lies within ±1.96 SE of *our* observed statistic, 95% of the time across repeated sampling — which is exactly the CI.

**Example.** d̂=0.012, critical value=1.96, SE=0.00578. ME = 1.96×0.00578 ≈ 0.0113. CI = 0.012 ± 0.0113 → [0.0007, 0.0233] — matches `ab_testing_framework_notes.md` Section 2, Step 4 exactly, because it's the same formula.

---

## 9. The Chi-Square Test — For Ratios and Category Splits

**Definition.** The chi-square statistic sums squared, standardized deviations between what you *observed* in each category and what you'd *expect* under some hypothesis:
```
χ² = Σ ( (Observed − Expected)² / Expected )
```
summed across every category being compared.

**Where it comes from.** The chi-square distribution is literally defined as the distribution of a sum of squared independent standard normal variables. Each (O−E)²/E term is approximately one squared, standardized deviation — so summing them across categories gives a statistic that follows a chi-square distribution with (number of categories − 1) degrees of freedom. This is *why* chi-square is the right tool whenever you're comparing a whole categorical split at once, rather than one signed difference (which is what z/t handle).

**Why squared, not signed, differences.** A z or t statistic cares about *direction* (is treatment higher or lower than control?). A chi-square test only asks *"does the split as a whole match what was expected?"* — an unusually large control count and an unusually small treatment count both count as deviation, regardless of which direction, which is exactly what squaring accomplishes.

### 9.1 Worked example — Sample Ratio Mismatch (SRM)

**Setup.** A test was designed as a 50/50 split. You observe 5,200 users in control and 4,800 in treatment, out of 10,000 total.

**Expected counts under a true 50/50 split:** 5,000 each.

```
χ² = (5200−5000)²/5000 + (4800−5000)²/5000
   = 200²/5000 + 200²/5000
   = 40000/5000 + 40000/5000
   = 8 + 8 = 16
```

**Degrees of freedom:** categories − 1 = 2 − 1 = 1.

**Critical value at df=1, α=0.05:** 3.84 (worth memorizing — it's the single most common SRM check).

```
χ² = 16 > 3.84  →  reject the null hypothesis that the split is 50/50.  SRM detected.
```

This is the mechanism behind the SRM pitfall referenced throughout `statistics_notes_v3.md` and `ab_testing_framework_notes.md` — a 52/48 split isn't automatically a problem; whether it's flagged depends on whether the resulting χ² clears the critical value for your total sample size. At larger n, even smaller *percentage* deviations will trigger it, because the (O−E)² term grows with the square of the absolute (not percentage) gap.

### 9.2 Goodness-of-fit vs test-of-independence

Two different questions, same underlying formula:
- **Goodness-of-fit** (the SRM case above): does one categorical variable match an expected distribution? "Does the treatment/control split match 50/50?"
- **Test of independence**: are two categorical variables related? "Does device type (iOS/Android) affect whether someone converts?" — here Expected counts come from assuming the two variables are unrelated (row total × column total / grand total), rather than from a pre-specified split.

**Reference table (goodness-of-fit, most common df):**

| df (categories − 1) | Critical value, α=0.05 |
|---|---|
| 1 | 3.84 |
| 2 | 5.99 |
| 3 | 7.81 |
| 4 | 9.49 |

> **Spoken script:** "SRM is a chi-square goodness-of-fit test — I compare the observed traffic split against what the design specified, sum the squared standardized deviations across the arms, and compare against the chi-square critical value for one degree of freedom, 3.84. If it clears that, the split isn't consistent with the randomization working as designed, and I'd stop and diagnose before trusting any outcome metric from that test."

---

## 10. Effect Size, MDE, and Sample Size

**Definition.** Effect size is the magnitude of a real difference you're trying to detect. The **Minimum Detectable Effect (MDE)** is the smallest effect size you want your experiment to reliably catch, chosen *before* running anything — it's the input that determines how much data you need.

**Why bigger studies can detect smaller effects — the intuition.** SE shrinks as √n grows (Section 4). A test statistic is (effect size)/SE — so for a fixed effect size, a bigger n produces a bigger, more easily-significant test statistic. Turning this around: for a *fixed* significance threshold and desired power, there's a minimum n required to reliably detect any given effect size, and smaller target effects require proportionally more data.

**The rule-of-thumb formula** (for proportions, roughly derived from setting a target power and α into the full sample size formula):
```
n ≈ 16 × p(1−p) / MDE²
```
The constant 16 bundles together the standard choices of α=0.05 and power=0.80 — different power/α targets change that constant, but the shape (sample size scales with the *square* of 1/MDE) stays the same, which is the important intuition: **halving your MDE quadruples the required sample size.**

**Example.** Baseline conversion p=0.08, MDE=0.005 (half a percentage point):
```
n ≈ 16 × 0.08×0.92 / 0.005² = 16 × 0.0736 / 0.000025 ≈ 47,104 per arm
```
This is the exact calculation used in `statistics_notes_v3.md` Section 15's end-to-end DH example — now you can see where the 16 and the squared denominator actually come from, rather than treating the formula as a black box.

**Why MDE² (not MDE) is in the denominator.** This falls directly out of Section 4's SE formula containing n in the denominator *under a square root* — solving for n given a target SE necessarily squares the target effect size. Small target effects are expensive to detect not linearly, but quadratically.

---

## 11. Notation Glossary

One table mapping every symbol used across this doc and its three companions.

| Symbol | Meaning |
|---|---|
| μ | true population mean |
| σ², σ | true population variance, standard deviation |
| p | true population proportion |
| N | population size (or total sample size across both arms) |
| x̄ | sample mean |
| s², s | sample variance, sample standard deviation |
| p̂ | sample proportion |
| n | sample size (per group, unless stated otherwise) |
| d, d̂ | true difference between two groups; its sample estimate |
| d_min | practical significance boundary — smallest effect worth acting on |
| MDE | minimum detectable effect — smallest effect the experiment is designed to catch |
| α | significance level — false-positive rate accepted in advance |
| β | Type 2 error rate; power = 1−β |
| SE | standard error |
| ME | margin of error = critical value × SE |
| CI | confidence interval |
| Z, T | standardized test statistics |
| df | degrees of freedom |
| H₀, H₁ | null and alternative hypotheses |
| χ² | chi-square statistic |
| O, E | observed, expected counts (chi-square context) |

---

## 12. Resources

| Type | Resource |
|---|---|
| Companion doc | `statistics_notes_v3.md` — hypothesis testing, CI, worked A/B examples |
| Companion doc | `test_selection_notes.md` — choosing Z-test / pooled T-test / Welch's T-test |
| Companion doc | `ab_testing_framework_notes.md` — the 5-step applied framework and decision matrix |
| Textbook | *OpenIntro Statistics* — free, covers variance rules and CLT from scratch |
| Reference | NIST Engineering Statistics Handbook — chi-square and critical value tables |
