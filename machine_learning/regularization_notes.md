# Regularization: Ridge (L2) and Lasso (L1)

**Version:** 1
**Last Updated:** 2026-08-05
**Folder:** `statistics/hypothesis_testing/` (cross-topic: ML fundamentals, relevant to the "traditional ML" side of your interview email)
**Source:** handwritten notes, restructured and verified against StatQuest's Ridge/Lasso Regression lectures (Josh Starmer) — the worked graph and phrasing in the original notes matches that source closely.
**How to read this:** each concept follows definition → why it's true → worked example, same as your statistics docs. Read Section 1 first even if you know regularization already — everything else is justified by the bias-variance tradeoff it sets up.

---

## 1. The Problem Regularization Solves — Bias-Variance Tradeoff

### The core idea

Every prediction a model makes has some error, and that error breaks into two very different sources.

**Bias** is error from a model being too simple to capture the true pattern — like fitting a straight line through data that's actually curved. No matter how you rotate that line, it never bends to match the curve. It's *systematically* wrong in a predictable direction: the model's assumptions are too rigid for the truth.

**Variance** is a different kind of error entirely — it's about how much a model's predictions would *change* if you trained it again on a different random sample from the same population. A high-variance model is unstable: train it on one batch of data, it draws one line; train it on a slightly different batch, it draws a noticeably different line. It isn't wrong in a consistent direction — it's just erratic, sensitive to whatever noise happened to be in whatever sample it saw.

### Why they pull in opposite directions

A very **flexible** model (many parameters, free to bend and twist through every training point) can fit training data almost perfectly — **low bias**, since nothing constrains it from capturing the true shape. But that same flexibility means it also bends to match the *noise* specific to that one sample — quirks that won't repeat in a new sample. So it becomes **high variance**: retrain on different data, get a different curve.

A very **rigid** model (few parameters, forced to stay simple) can't chase noise even if it "wanted" to — **low variance**, stable across samples. But that same rigidity means it can't capture real structure if the truth is more complex than the model allows — **high bias**.

### Why this matters for test error

Total prediction error decomposes roughly as:
```
Total error ≈ Bias² + Variance + irreducible noise
```
Both terms hurt performance on *new* data. A model with zero training error can still have terrible test error, if that perfect fit came from chasing noise rather than signal — that's variance dominating. This is exactly **overfitting**: great on data it's seen, bad on data it hasn't.

### Where regularization fits in

Regularization deliberately makes a model slightly *less* flexible than pure least-squares allows, by penalizing large coefficients — preventing the model from bending too aggressively to fit every training point. That costs a small increase in bias (the model fits training data slightly worse than it could). It buys a often much larger decrease in variance (predictions become stable across different training samples). When that trade is favorable, total test error goes down, even though training error goes up. Every formula in Sections 2–4 is just a different implementation of this one idea: trade a little bias for a lot less variance.

> **Spoken script:** "Bias is error from a model being too rigid to capture the true pattern — it's wrong in a consistent direction. Variance is error from a model being too sensitive to the specific training sample — retrain it, and it changes a lot. Flexible models tend to have low bias but high variance; rigid models the reverse. Regularization intentionally adds a bit of bias by constraining coefficient size, in exchange for a usually larger reduction in variance — and since test error depends on both, that trade often lowers overall test error even though training error goes up."

---

## 2. L2 Regularization — Ridge Regression

**The loss function:**
```
Loss = Σ(yᵢ − ŷᵢ)²  +  λ × (slope)²
       └── residuals ──┘   └── penalty ──┘
```
For multiple features, the penalty term sums every coefficient squared: `λ × Σβⱼ²`. **The intercept is excluded from the penalty** — only the slopes (feature coefficients) are shrunk, because the intercept just sets the baseline level of the prediction and penalizing it wouldn't serve the goal of reducing sensitivity to individual features.

**Why squaring the slope specifically.** Squaring does two things: it makes the penalty always positive (so it can only add to the loss, never subtract), and it penalizes large coefficients disproportionately more than small ones — a coefficient of 4 contributes 16 to the penalty, while two coefficients of 2 contribute only 4+4=8 combined. This pushes the optimizer toward several small, spread-out coefficients rather than one dominant one.

### Why a steep slope means high variance — the picture behind the handwritten graph

Picture predicting `Size` from `Weight`. The **slope** of that line tells you: *if weight goes up by one unit, how much does the predicted size change?*

- **Steep slope** → a small change in weight produces a large change in predicted size → the model's predictions are highly *sensitive* to weight → if your training sample happened to have slightly unusual weight-size pairings (noise), that noise gets amplified into the prediction. That sensitivity **is** variance.
- **Shallow slope** → predictions move only a little per unit of weight → less sensitive to whatever noise happened to be in the training sample → lower variance.

```mermaid
flowchart LR
    N["Random noise in the\ntraining sample"] -->|"steep slope\namplifies it"| S["Large swings in\npredicted size"]
    N -->|"shallow slope\ndampens it"| H["Small swings in\npredicted size"]
    S --> HV["High variance:\nretrain → different line"]
    H --> LV["Low variance:\nline stays stable"]
```

**This is exactly what the penalty term controls.** Because the penalty grows with the *square* of the slope, making the slope smaller directly reduces the loss's penalty component — so the optimizer, weighing "fit the data well" against "keep the penalty small," settles on a shallower slope than plain OLS would have chosen. **The ridge regression line is therefore usually not steeper than the least-squares line** — regularization only ever shrinks coefficients toward zero, never pushes them further away.

### Deriving the shrinkage, in closed form (single predictor, centered data)

For one predictor, with data centered (mean-subtracted) so the intercept drops out, the model is simply `ŷᵢ = b·xᵢ` — **b is the single slope coefficient we're solving for** (the same thing as β elsewhere in this doc; using `b` here just matches the Section 2 notation you'd see in a from-scratch derivation). Ridge minimizes:
```
Loss(b) = Σ(yᵢ − b·xᵢ)²  +  λb²
```
Take the derivative of this loss **with respect to b** — treating b as the unknown we're solving for, and xᵢ/yᵢ as the fixed data — and set it to zero to find the value of b that minimizes the loss:
```
d/db [ Σ(yᵢ−bxᵢ)² + λb² ]  =  −2Σxᵢ(yᵢ−bxᵢ) + 2λb  =  0
                              −Σxᵢyᵢ + bΣxᵢ² + λb  =  0
                              b(Σxᵢ² + λ)  =  Σxᵢyᵢ

b_ridge  =  Σxᵢyᵢ / (Σxᵢ² + λ)
```
Compare to the plain OLS slope (which is just this formula with λ=0):
```
b_OLS = Σxᵢyᵢ / Σxᵢ²
```
**The entire mechanism is visible in this one formula:** ridge's slope has the exact same numerator as OLS, but a *larger* denominator (Σxᵢ² + λ instead of just Σxᵢ²). A bigger denominator with the same numerator always produces a smaller result — that's the shrinkage, made completely explicit. As λ→0, ridge converges to OLS exactly. As λ→∞, the slope is squeezed toward 0.

### Worked example

Five centered weight observations and their sizes:
```
x (weight, centered): −2, −1, 0, 1, 2
y (size):              −3, −1, 0.5, 2, 3.5
```
```
Σxy = (−2)(−3) + (−1)(−1) + (0)(0.5) + (1)(2) + (2)(3.5)
    = 6 + 1 + 0 + 2 + 7 = 16

Σx² = 4 + 1 + 0 + 1 + 4 = 10
```

**OLS slope (λ=0):**
```
b_OLS = 16/10 = 1.6
```

**Ridge slope at λ=5:**
```
b_ridge = 16/(10+5) = 16/15 ≈ 1.067
```

**Ridge slope at λ=20:**
```
b_ridge = 16/(10+20) = 16/30 ≈ 0.533
```

Watch the slope shrink steadily as λ grows — 1.6 → 1.067 → 0.533 — while the numerator (16) never changes. This is shrinkage happening mechanically in front of you, not a vague description of "the penalty makes coefficients smaller."

![Ridge shrinkage: same five data points, three fitted lines — OLS at slope 1.6, ridge λ=5 at slope 1.07, ridge λ=20 at slope 0.53. All three pass through the same points near the origin, but rotate progressively flatter as λ grows.](images/ridge_shrinkage.png)

### Why Ridge helps specifically when you have more variables than data points (n < p)

OLS requires inverting a matrix (X^TX) to solve for coefficients — and when you have more features than observations (or heavily correlated features), that matrix becomes singular or near-singular and can't be reliably inverted, meaning OLS doesn't have a stable, unique solution. Adding the ridge penalty is mathematically equivalent to adding λ to the diagonal of that matrix before inverting it (X^TX + λI), which **guarantees invertibility regardless of how many features you have.** This is on top of the bias-variance justification: even when the model *can* run, ridge stabilizes it, making predictions on new data less sensitive to the specific training sample when data is scarce relative to feature count.

> **Spoken script:** "When you have more predictors than observations, the ordinary least squares matrix inversion can become unstable or impossible. Ridge regression adds a constant to the diagonal of that matrix, which guarantees it stays invertible — so beyond the bias-variance benefit, ridge is often the only numerically stable option in high-dimensional, low-sample-size settings."

---

## 3. L1 Regularization — Lasso Regression

**The loss function:** identical idea to ridge, but the penalty uses the *absolute value* of the slope instead of its square:
```
Loss = Σ(yᵢ − ŷᵢ)²  +  λ × |slope|
```

**Why this single change in the penalty has such a different effect.** Squaring (ridge) penalizes large coefficients much more harshly than small ones — a coefficient near zero contributes almost nothing to a squared penalty, so ridge has little pressure to push a small coefficient all the way to exactly zero. The absolute value penalty (lasso), by contrast, penalizes every unit of coefficient size *equally*, regardless of whether the coefficient is currently large or small. That constant pressure, geometrically, is what allows the optimizer to push some coefficients all the way to **exactly zero** rather than just shrinking them.

**⚠️ Correction to the handwritten notes:** the original notes state Lasso results in a line with "less bias but less variance" than least squares. This should read **more bias, but less variance** than least squares — that's the same bias-variance trade described in Section 1, and it's the entire point of regularization. (Likely a quick transcription slip while writing, since the correct trade-off is stated accurately elsewhere in the same notes for Ridge.)

### The key practical difference: Lasso performs feature selection

**Ridge** shrinks coefficients toward zero but essentially never sets them to exactly zero — every feature stays in the model, just with a smaller weight.

**Lasso** can shrink some coefficients all the way to **exactly 0**, which effectively removes that feature from the model entirely. This makes Lasso useful not just for reducing variance, but as an automatic feature-selection tool — it tells you which variables the model considers uninformative enough to drop completely.

**Why, geometrically** (useful if pushed further in an interview): think of the penalty as a budget constraint region the coefficients must stay inside. Ridge's constraint region (Σβ² ≤ constant) is a smooth circle/sphere — the optimal solution can land anywhere on its boundary, rarely exactly on an axis. Lasso's constraint region (Σ|β| ≤ constant) is a diamond with sharp corners *sitting on the axes* — the loss function's contours are much more likely to first touch the constraint region exactly at one of those corners, where one coefficient is exactly zero. That's the geometric reason absolute-value penalties produce sparsity and squared penalties don't.

> **Spoken script:** "Ridge shrinks every coefficient a little, but rarely to exactly zero — all features stay in the model. Lasso can push some coefficients all the way to zero, which effectively performs feature selection for you. That's the practical reason to reach for Lasso specifically: when you suspect a lot of your features are actually irrelevant and you want the model to tell you which ones to drop."

---

## 4. Ridge vs Lasso — Comparison Table

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty term | λ × Σβ² | λ × Σ\|β\| |
| Shrinks coefficients toward zero? | Yes | Yes |
| Can set coefficients to exactly zero? | No (rarely, in practice) | **Yes** — performs feature selection |
| Best when... | Most features are at least somewhat useful; features are correlated (ridge handles multicollinearity well by shrinking correlated coefficients together) | You suspect many features are irrelevant and want automatic selection |
| Handles n < p (more features than samples)? | Yes — guarantees a stable solution | Yes, but can behave erratically with highly correlated features (may arbitrarily pick one of several correlated features and zero the rest) |
| Closed-form solution? | Yes (shown in Section 2) | No — requires iterative optimization (no closed form because \|β\| isn't differentiable at 0) |

**A middle ground worth knowing exists:** **Elastic Net** combines both penalties (`λ₁Σ|β| + λ₂Σβ²`), giving you some feature selection from the L1 term while keeping the more stable handling of correlated features from the L2 term. Worth naming if asked "what if you want both benefits."

---

## 5. Full Derivation: Why Lasso Can Zero a Coefficient and Ridge Can't

Sections 2–3 gave the closed-form answers and the geometric/tug-of-war intuition. This section derives *both* closed forms from scratch, side by side, so the difference is visible in the algebra itself rather than asserted. Same dataset throughout: `Σxy=16, Σx²=10`, so OLS gives `a = 1.6`.

### Step 1 — The loss function for each

```
Ridge loss:  L(b) = Σ(yᵢ − b·xᵢ)²  +  λb²
Lasso loss:  L(b) = Σ(yᵢ − b·xᵢ)²  +  λ|b|
```
Same first term (fit to data) in both. Only the penalty differs — squared vs absolute value. `b` is the slope coefficient we're solving for (same as β elsewhere in this doc).

### Step 2 — Differentiate the shared part first (identical for both)

```
d/db [ Σ(yᵢ − b·xᵢ)² ]  =  −2Σxᵢ(yᵢ − b·xᵢ)  =  −2Σxᵢyᵢ + 2b·Σxᵢ²
```
Plug in Σxy=16, Σx²=10:
```
=  −2(16) + 2b(10)  =  −32 + 20b
```
This piece is the same for both Ridge and Lasso — it's just "how much does the training-fit error change as I move b."

### Step 3 — Differentiate the penalty (this is where they split)

**Ridge's penalty:** `λb²` is smooth everywhere, so it has one ordinary derivative:
```
d/db [λb²] = 2λb
```

**Lasso's penalty:** `λ|b|` is smooth everywhere except at b=0, where |b| has a sharp corner. Away from zero, its derivative is just the sign:
```
d/db [λ|b|] = λ·sign(b) =  +λ   if b > 0
                            −λ   if b < 0
```
At exactly b=0, there's no single tangent line — the graph has a corner, so ordinary calculus doesn't give one answer. Instead there's a whole range of valid slopes, called the **subgradient**.

**Why that range is specifically `[−λ, +λ]`, derived rather than asserted.** A subgradient at a point is any slope `g` for which the straight line through that point stays below-or-touching the function everywhere — never poking above it:
```
f(x)  ≥  f(x₀) + g·(x − x₀)     for every x
```
Apply this to `f(x)=|x|` at `x₀=0`, where `f(0)=0`, so the condition becomes `|x| ≥ g·x` for every x:
- **For x>0:** `|x|=x`, so `x ≥ g·x` → divide both sides by x (positive, inequality direction unchanged) → `g ≤ 1`.
- **For x<0:** `|x|=−x`, so `−x ≥ g·x` → divide both sides by x (negative, inequality **flips**) → `g ≥ −1`.

Both must hold at once, giving `g ∈ [−1, 1]` for `|b|`. Scaling the whole function by the positive constant λ scales every valid slope by that same λ, giving:
```
d/db [λ|b|] at b=0  =  any value in [−λ, +λ]
```
This range — not a single number — is the entire reason the two cases behave differently downstream.

### Step 4 — Set total derivative to zero (Ridge)

```
−32 + 20b + 2λb = 0
20b + 2λb = 32
b(20 + 2λ) = 32
b = 32 / (20 + 2λ)
```
Check λ=0: `b = 32/20 = 1.6` ✓ matches OLS. This is algebraically the same shape as Section 2's `16/(10+λ)`, just written with the `2λ` from differentiating `λb²` instead of pre-simplified. **This is one clean equation, solved by ordinary algebra. That's it — done. No branching.**

### Step 5 — Set total derivative to zero (Lasso) — this is where it forks into cases

We need `0 = −32 + 20b + [something in [−λ, +λ]]`, and because that "something" depends on whether b ends up positive, negative, or exactly zero, three separate cases have to be checked.

**Case A: assume b > 0.** The penalty's derivative is exactly `+λ` (an ordinary derivative applies once b≠0):
```
−32 + 20b + λ = 0
b = (32 − λ) / 20
```
Valid only if this actually comes out positive — i.e. only if `32 − λ > 0`, meaning **λ < 32**.

**Case B: assume b < 0.** The penalty's derivative is `−λ`:
```
−32 + 20b − λ = 0
b = (32 + λ) / 20
```
This is always positive for λ≥0, so it can never actually be negative — this case never triggers here. (Makes sense: this data pulls the coefficient positive, so it will never want to go negative.)

**Case C: assume b = 0 exactly.** No single derivative — instead the whole range `[−λ,+λ]` from Step 3. b=0 is a valid solution whenever zero can be reached by combining the `−32` term with *some* value `z` from that range:
```
0 = −32 + 20(0) + z,   for some z ∈ [−λ, +λ]
0 = −32 + z
z = 32
```
This requires `32` to fall inside `[−λ,+λ]` — i.e. **λ ≥ 32**.

### Step 6 — Read off what happened

```
If λ < 32:  Case A applies →  b = (32 − λ)/20      (a normal shrinking positive number)
If λ ≥ 32:  Case C applies →  b = 0 exactly
```
Check λ=32 exactly: Case A gives `(32−32)/20 = 0` — the two cases agree right at the boundary, which is reassuring, not a coincidence (this is always true at the switch-over point).

Dividing Case A's formula by 20 gives `(32−λ)/20 = 1.6 − λ/20` — the soft-thresholding formula from Section 3, now actually *derived* rather than stated.

### The one row that explains everything

| | Ridge | Lasso |
|---|---|---|
| Number of cases to solve | **1** — one smooth equation covers every b | **3** — because the penalty's derivative genuinely differs depending on the sign of b |
| Does the algebra ever produce exactly b=0? | Only if the data itself gives exactly 0 — not something the penalty forces | **Yes** — Case C is a real, distinct option that the solution lands on once λ crosses a specific, calculable threshold (32, here) |
| Root cause | Penalty is smooth everywhere → one derivative, one equation | Penalty has a corner at b=0 → that corner creates the third case (Case C) that Ridge's algebra never has access to |

Ridge never branches because it never needs to — one smooth formula, and algebra gives you a number that's essentially never exactly zero. Lasso branches into three cases specifically *because* its penalty has a corner, and one of those three cases becomes the actual winning answer once λ is large enough. No corner, no third case, no exact zero — that's the entire mechanism.

> **Spoken script:** "If you set up the loss function for both and differentiate, the data-fit term is identical — same derivative, same numbers. The split happens in the penalty. Ridge's penalty, β squared, is smooth everywhere, so there's exactly one equation to solve, and algebra gives you a number that's essentially never exactly zero for any finite lambda. Lasso's penalty, absolute value of β, has a sharp corner at zero, so at that one point there's no single derivative — there's a whole range of valid slopes, called a subgradient, running from minus lambda to plus lambda. That means solving Lasso isn't one equation, it's three cases — beta positive, beta negative, or beta exactly zero — and that third case is a real option that isn't available to Ridge at all. Once lambda gets large enough that it falls inside that subgradient range, beta equals zero becomes the actual optimal solution, not an approximation. I worked this out end to end on a small dataset — Ridge never reaches exactly zero for any finite lambda, but Lasso hits exactly zero at a specific, calculable lambda and stays there. That's the real mechanism — it's not that Lasso 'likes' sparsity, it falls directly out of one function having a corner and the other not."

---



## 6. FAQ Bank

**Q: Why can Lasso zero out a coefficient but Ridge can't?**
Set up both loss functions and differentiate. The data-fit term is identical for both. The split is entirely in the penalty: Ridge's penalty (β²) is smooth everywhere, so there's exactly one equation to solve, and algebra gives a number that's essentially never exactly zero for any finite λ. Lasso's penalty (|β|) has a sharp corner at β=0, so solving it requires checking three separate cases (β>0, β<0, β=0) instead of one — and the β=0 case is a real, distinct option that becomes the actual optimal solution once λ is large enough. Full step-by-step derivation with numbers in Section 5.

**Q: Why does regularization reduce variance?**
By shrinking coefficients, the model's predictions become less sensitive to the specific noise present in the training sample — a smaller slope means a given fluctuation in a feature produces a smaller fluctuation in the prediction, which is the definition of lower variance.

**Q: Why isn't the intercept regularized?**
The intercept just sets the baseline output level (the prediction when all features are zero) — it doesn't control sensitivity to any feature the way a slope does, so penalizing it wouldn't serve the goal of reducing overfitting to feature noise, and would just bias every prediction toward zero regardless of the data.

**Q: How do you choose λ?**
Cross-validation — try a range of λ values, measure validation (not training) error for each, and pick the λ that minimizes validation error. Too small a λ under-regularizes (still overfits); too large over-regularizes (underfits, high bias).

**Q: When would you choose Lasso over Ridge?**
When you have many features and suspect a meaningful subset are irrelevant or redundant — Lasso's ability to zero out coefficients gives you automatic feature selection, which Ridge doesn't provide. If instead most features are plausibly relevant and some are highly correlated with each other, Ridge tends to be more stable.

**Q: Does Ridge ever produce a steeper slope than OLS?**
No — the closed-form derivation in Section 2 shows the ridge slope has the same numerator as OLS but a strictly larger denominator (Σx² + λ, with λ>0), so it's mathematically guaranteed to shrink toward zero, never grow past the OLS value.

---

## 7. Key Concepts Summary

| # | Concept | Core Idea | Formula |
|---|---|---|---|
| 1 | Bias-variance tradeoff | Unregularized models overfit: low bias, high variance, high test error | — |
| 2 | Ridge (L2) | Penalize squared coefficients — shrinks all coefficients, never to exactly zero | Loss = RSS + λΣβ² |
| 3 | Ridge closed form | Same numerator as OLS, larger denominator → guaranteed shrinkage | b = Σxy/(Σx²+λ) |
| 4 | Lasso (L1) | Penalize absolute coefficients — can zero some out entirely (feature selection) | Loss = RSS + λΣ\|β\| |
| 5 | Ridge for n<p | Guarantees matrix invertibility even with more features than samples | X^TX + λI always invertible |
| 6 | Elastic Net | Combines both penalties for feature selection + correlated-feature stability | λ₁Σ\|β\| + λ₂Σβ² |

---

## 8. Resources

| Type | Resource |
|---|---|
| Video | StatQuest — Ridge Regression, Step by Step (Josh Starmer) |
| Video | StatQuest — Lasso Regression, Step by Step (Josh Starmer) |
| Video | StatQuest — Ridge vs Lasso Regression, Visualized |
| Video | StatQuest — Elastic Net |
| Reference | scikit-learn documentation — Ridge, Lasso, and ElasticNet (`sklearn.linear_model`) |
| Reference | *An Introduction to Statistical Learning* (ISLR), free — Chapter 6, Linear Model Selection and Regularization |
