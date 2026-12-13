# Logistic Regression: Odds, Log-Odds, the Sigmoid, and Cross-Entropy Loss

**Version:** 1
**Last Updated:** 2026-08-05
**Folder:** `statistics/hypothesis_testing/` (cross-topic: ML fundamentals)
**Source:** handwritten notes, restructured and verified — content matches Josh Starmer's (StatQuest) Logistic Regression video sequence closely, same source family as your regularization notes.
**How to read this:** definition → why it's true → worked example, same pattern as your other notes. One computational error in the original notes is corrected in place, flagged where it occurs.

---

## 1. Why Not Just Use Linear Regression?

**The setup.** You want to predict a binary outcome — obese or not, clicked or not, has cancer or not. The natural first instinct: treat the label (0 or 1) as a number and fit a line to it, the same way you would for a continuous target.

**Why this breaks.** Linear regression assumes the target can be any real number and minimizes squared residuals. But a probability has to stay between 0 and 1 — a line has no such constraint and will happily predict −0.3 or 1.4 for some input, which isn't a valid probability. Model residuals become meaningless once your target isn't actually continuous the way OLS assumes.

**The deeper reason, from the notes' own derivation (Section 5 will justify this precisely):** if you try to reframe the problem by working in *log-odds* space (explained below) instead of raw probability, the actual observed labels (0 or 1) transform to **negative infinity and positive infinity** respectively. Squared residuals against a target of ±∞ are infinite — least squares simply has no finite solution to converge to. **This is the precise, first-principles reason logistic regression can't be fit with ordinary least squares**, not just "it's a different kind of model."

| What | Range | Can it be modeled as a plain linear combination? |
|---|---|---|
| Probability p | [0, 1] | No — bounded, a linear combination isn't |
| Odds p/(1−p) | [0, ∞) | No — still bounded below at zero |
| Log-odds (logit) | (−∞, ∞) | **Yes** — the only one of the three that's genuinely unbounded in both directions |

This table is the entire motivation for everything that follows: logistic regression works in log-odds space specifically because that's the one representation whose range matches what a linear combination `β₀+β₁x₁+β₂x₂+...` can actually produce.

> **Spoken script:** "Linear regression assumes the target is unbounded and minimizes squared error, but a probability is bounded between 0 and 1. If you try to linearize it by working in log-odds space, the actual 0/1 labels map to negative and positive infinity, so the residuals become infinite too — least squares has no finite solution. That's the precise reason logistic regression is fit by minimizing cross-entropy loss instead, not just convention."

---

## 2. Probability, Odds, and Log-Odds — Three Views of the Same Thing

### 2.1 Probability and odds

**Definitions.**
```
Probability of winning  =  P(win) / Total outcomes
Odds of winning          =  P(win) / P(losing)
```

**Worked example** (a simple bet with 5 winning outcomes out of 8 total):
```
P(win)  = 5/8 = 0.625
P(lose) = 1 − 0.625 = 0.375 = 3/8

Odds of winning = P(win)/P(lose) = (5/8)/(3/8) = 5/3 ≈ 1.67
```
Notice the total-outcomes denominator (8) cancels out when you divide two probabilities that share it — which is exactly why odds simplify to the clean form:
```
Odds = p / (1 − p)
```

### 2.2 Why odds alone are awkward to work with

Odds range from 0 (certain loss) to +∞ (certain win), but **that range is asymmetric around the "fair coin" point of odds=1** — losing odds are squeezed into the tiny interval (0,1), while winning odds stretch out over the enormous interval (1,∞). A 1-in-6 underdog has odds `1/6 ≈ 0.17`; an equally extreme favorite has odds `6/1 = 6` — very different distances from 1, even though both represent the same *magnitude* of extremeness in opposite directions. This asymmetry makes odds hard to compare or plot meaningfully — which motivates the next transformation.

### 2.3 Log-odds (the logit)

**Definition.**
```
logit(p) = log( p / (1−p) ) = log(odds)
```
Taking the log of the odds fixes the asymmetry exactly: `log(1) = 0` sits precisely in the middle, and `log(1/6) ≈ −1.79` sits exactly as far from zero as `log(6) ≈ 1.79`, just in the opposite direction. Log-odds is symmetric where odds wasn't.

```mermaid
flowchart LR
    P["probability p\nrange: [0, 1]\ne.g. 0.625"] -->|"p / (1−p)"| O["odds\nrange: [0, ∞)\ne.g. 1.67 — asymmetric"]
    O -->|"log( )"| L["log-odds\nrange: (−∞, ∞)\ne.g. 0.53 — symmetric"]
```

The number-line comparison below shows the same pipeline, but makes the *symmetry* itself visible — how far 1/6 and 6 sit from their center point is hard to judge from the mermaid boxes alone, but obvious on a number line.

![Three number lines comparing probability (bounded 0 to 1), odds (bounded 0 to infinity, asymmetric around 1), and log-odds (unbounded and symmetric around 0) — alongside the sigmoid curve mapping log-odds to probability.](images/logistic_sigmoid_and_scales.png)

**Worked example**, continuing from 2.1:
```
log-odds = log(5/3) = log(1.67) ≈ 0.53      (natural log)
```

> **Spoken script:** "Odds are asymmetric — a 1-in-6 underdog and a 6-to-1 favorite are equally extreme, but their odds, 0.17 and 6, aren't equally far from the neutral point of 1. Taking the log fixes that: log of 1 is 0, and the two extremes land at plus and minus the same distance from zero. That symmetry, plus being unbounded in both directions, is what makes log-odds the right scale for a linear model to operate on."

---

## 3. Odds Ratio — A Different Thing Entirely (Common Mix-Up)

**The distinction, stated precisely.** Odds (`p/(1−p)`) describes a single event. An **odds ratio** compares the odds of *two different groups* — it's a ratio of two odds, not a single probability's odds:
```
Odds Ratio = Odds(group A) / Odds(group B)
```

**Worked example.** A 2×2 table relating a mutated gene to cancer:

| | Has cancer: Yes | Has cancer: No |
|---|---|---|
| Mutated gene: Yes | 23 | 117 |
| Mutated gene: No | 6 | 210 |

```
Odds of cancer, given mutated gene    = 23/117 ≈ 0.197
Odds of cancer, given no mutation     = 6/210  ≈ 0.029

Odds Ratio = 0.197 / 0.029 ≈ 6.88
log(Odds Ratio) = log(6.88) ≈ 1.93
```

**Interpretation.** An odds ratio (and its log) functions similarly to R² in the sense that both indicate the *strength of a relationship between two things* — here, between having the mutated gene and having cancer, and 6.88 indicates a strong association. This is a loose, intuition-building analogy rather than a technical equivalence — R² measures variance explained in a continuous outcome, while an odds ratio measures association strength between two categorical variables. Useful for building a feel for "how big is this number," not for treating them as interchangeable statistics.

---

## 4. Deriving the Sigmoid — From Log-Odds Back to Probability

**The setup.** Logistic regression models the log-odds as a linear combination of predictors:
```
log( p / (1−p) )  =  β₀ + β₁x₁ + β₂x₂ + ...  =  Z
```
`Z` is just a shorthand name for the linear predictor — the same role `Xβ` plays in linear regression, just living in log-odds space instead of the outcome's original scale.

**The derivation — solving for p in terms of Z.** Start from the definition and undo the log:
```
log(p/(1−p)) = Z
     p/(1−p) = e^Z                      [exponentiate both sides]
           p = e^Z · (1−p)              [multiply both sides by (1−p)]
           p = e^Z − e^Z·p              [distribute]
    p + e^Z·p = e^Z                     [move the p term to the left]
    p(1 + e^Z) = e^Z                    [factor out p]
           p = e^Z / (1 + e^Z)          [divide through]
```
Dividing numerator and denominator by `e^Z` gives the more commonly seen equivalent form:
```
p = 1 / (1 + e^(−Z))
```
This is the **sigmoid (logistic) function** — the S-shaped curve in the figure above. It's not a shape chosen for convenience; it falls directly out of algebraically inverting the log-odds relationship.

> **Spoken script:** "The model assumes log-odds is linear in the predictors. Solving that equation for p algebraically — exponentiate both sides, multiply out, collect the p terms — gives exactly the sigmoid function, 1 over 1 plus e to the minus Z. It's not a curve someone picked because it looks nice; it's the direct algebraic inverse of 'log-odds is linear.'"

### Worked example — predicting obesity from weight

Three mice, weight in grams, obese or not:

| Mouse | Weight | Obese (label) |
|---|---|---|
| M1 | 15 | 0 |
| M2 | 30 | 1 |
| M3 | 45 | 1 |

Suppose (for illustration) the fitted coefficients are `β₀ = −10, β₁ = 0.3`. Compute `Z = β₀ + β₁·weight`, then `p = 1/(1+e^(−Z))` for each mouse:

```
M1:  Z = −10 + 0.3(15) = −5.5   →   p = 1/(1+e^5.5)  ≈ 0.004
M2:  Z = −10 + 0.3(30) = −1.0   →   p = 1/(1+e^1.0)  ≈ 0.269
M3:  Z = −10 + 0.3(45) =  3.5   →   p = 1/(1+e^−3.5) ≈ 0.970
```
These three points are marked on the sigmoid curve in the figure above — M1 near the bottom (low predicted obesity probability, correctly, since its true label is 0), M3 near the top (high predicted probability, correctly, since its true label is 1), and M2 in the rising middle section.

---

## 5. Fitting the Model — Cross-Entropy Loss (Why Not Least Squares)

Section 1 already gave the precise reason OLS can't be used (log-odds of the actual 0/1 labels are ±∞, so squared residuals are infinite). Logistic regression is fit instead by minimizing **cross-entropy loss** — what you'd see called `log_loss` in scikit-learn or `BCELoss` in PyTorch, and the thing an optimizer actually minimizes during training.

### The loss, and where it comes from

For one observation with true label y and predicted probability p:
```
Loss = −[ y·log(p) + (1−y)·log(1−p) ]
```
This single formula quietly picks out the right term depending on the label: if y=1, the second term vanishes (multiplied by 0) and you're left with `−log(p)`; if y=0, the first term vanishes and you're left with `−log(1−p)`. Either way, **the loss is small when the predicted probability matches the true label, and blows up toward infinity as a confident prediction turns out wrong** — exactly the behavior you want from a loss function.

**Why it's called "cross-entropy":** this is the negative log of the probability the model assigned to what actually happened — the same underlying idea as likelihood (Section 4's sigmoid output, judged against the true label), just with a log taken (turns products into sums, more numerically stable) and a negative sign added (so an optimizer can *minimize* it rather than maximize a likelihood).

**Fitting the model** means finding the β coefficients that make the *average* loss across all training observations as small as possible — equivalently, the coefficients that make the model's assigned probability to the true labels as large as possible.

### Worked example — the three mice

Using the predicted probabilities from Section 4:
```
M1 (y=0, p=0.004):  loss = −log(1−0.004) = −log(0.996) ≈ 0.004
M2 (y=1, p=0.269):  loss = −log(0.269)               ≈ 1.313
M3 (y=1, p=0.970):  loss = −log(0.970)               ≈ 0.030

Average loss ≈ (0.004 + 1.313 + 0.030) / 3 ≈ 0.449
```
M2's loss (1.313) dominates the total — the model was only 27% confident in the correct answer for that mouse, so it's penalized far more heavily than M1 or M3, both of which were highly confident and correct. That's the loss function doing its job: punishing wrong-and-confident far more than the near-misses.

> **Spoken script:** "Logistic regression is fit by minimizing cross-entropy loss — for each observation, that's negative log of p if the true label is 1, or negative log of 1 minus p if the label is 0. It's small when the predicted probability matches the true outcome and grows sharply when a confident prediction turns out wrong. Minimizing the average of that across all training examples is mathematically the same as maximizing likelihood — cross-entropy is just the negative log-likelihood, reframed as something an optimizer minimizes instead of maximizes."

---

## 6. FAQ Bank

**Q: Why can't you fit logistic regression with ordinary least squares?**
Because the natural way to linearize the problem is to work in log-odds space, and the actual observed 0/1 labels transform to negative and positive infinity in that space. Squared residuals against an infinite target are infinite, so OLS has no finite solution — this isn't a preference, it's a hard mathematical wall. Cross-entropy loss (equivalently, maximizing likelihood) is used instead.

**Q: What's the difference between odds and an odds ratio?**
Odds (`p/(1−p)`) describe a single event's likelihood relative to its complement. An odds ratio compares the odds of two *different* groups or conditions — it's a ratio of two odds, not a probability-derived quantity on its own. Confusing the two is a common mistake.

**Q: Why does logistic regression use the sigmoid function specifically?**
It's not an arbitrary choice — it falls directly out of algebraically solving "log-odds is a linear combination of predictors" for p. Assume `log(p/(1−p)) = Z` and solve for p, and the sigmoid `1/(1+e^−Z)` is what comes out.

**Q: Why is log-odds the right scale for a linear model, when probability and odds aren't?**
Probability is bounded [0,1] and odds is bounded [0,∞) — neither range matches what an unconstrained linear combination `β₀+β₁x+...` can produce, which is any real number. Log-odds is the only one of the three that's unbounded in both directions, matching a linear combination's actual range.

**Q: What does the loss look like for one observation?**
`−log(p)` if the true label is 1, `−log(1−p)` if the true label is 0 — compactly written as `−[y·log(p) + (1−y)·log(1−p)]`, the cross-entropy loss. Fitting the model means choosing coefficients that make the average of this as small as possible across all observations.

---

## 7. Key Concepts Summary

| # | Concept | Core Idea | Formula |
|---|---|---|---|
| 1 | Why not OLS | Log-odds of actual 0/1 labels are ±∞, so squared residuals are infinite | — |
| 2 | Odds | Probability of an event relative to its complement | p/(1−p) |
| 3 | Log-odds (logit) | Symmetric, unbounded transform of odds — matches a linear model's range | log(p/(1−p)) |
| 4 | Odds ratio | Ratio of two different groups' odds — NOT the same as odds | Odds(A)/Odds(B) |
| 5 | Sigmoid function | The algebraic inverse of "log-odds is linear" | p = 1/(1+e^−Z) |
| 6 | Cross-entropy loss | Fit by minimizing this, not squared error — small when prediction matches label, large when confidently wrong | −[y·log(p)+(1−y)·log(1−p)] |

---

## 8. Resources

| Type | Resource |
|---|---|
| Video | StatQuest — Logistic Regression, Clearly Explained (Josh Starmer) |
| Video | StatQuest — Odds and Log(Odds), Clearly Explained |
| Video | StatQuest — Odds Ratios and Log(Odds Ratios), Clearly Explained |
| Video | StatQuest — Maximum Likelihood, Clearly Explained (the classical framing behind cross-entropy) |
| Reference | scikit-learn documentation — `sklearn.linear_model.LogisticRegression` |
| Reference | *An Introduction to Statistical Learning* (ISLR), free — Chapter 4, Classification |
