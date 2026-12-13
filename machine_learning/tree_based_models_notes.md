# Tree-Based Models: From Decision Trees to Feature Importance

**Version:** 1
**Last Updated:** 2026-08-05
**Folder:** `statistics/hypothesis_testing/` (cross-topic: ML fundamentals)
**How to read this:** built in dependency order — each section assumes the ones before it. Decision trees first (the base unit), then how a tree decides where to split, then bagging (many trees, parallel), then boosting (many trees, sequential), then how to measure which features actually mattered across any of these ensembles.

---

## 1. Decision Trees — The Base Building Block

**The idea.** A decision tree predicts by asking a sequence of yes/no questions about the features, splitting the data at each question into two groups, and repeating on each group until it reaches a stopping point (a "leaf"). The prediction at a leaf is just the majority class (classification) or the average value (regression) of whatever training samples ended up there.

```
                [Age < 30?]
                /          \
             Yes             No
              |               |
        [Income<50k?]    predict: 1
        /         \
      Yes           No
       |             |
  predict: 0    predict: 1
```

**Why trees are popular building blocks for ensembles specifically:** they're fast to train, need little preprocessing (no scaling required, handle mixed feature types natively), and — critically for what follows — a single deep tree is a **high-variance, low-bias** model: it can fit training data closely, but retrain it on a slightly different sample and it can produce a very different tree. That instability is exactly what Section 5 (bagging) exploits, and a single *shallow* tree is the opposite — high-bias, low-variance — which is exactly what Section 7 (boosting) exploits. Everything downstream in this document is a strategy for handling one of these two failure modes.

---

## 2. How a Tree Picks a Split — Classification: Gini and Entropy

**The problem a split needs to solve.** At every node, a tree needs to pick the feature and threshold that best separates the classes. "Best" needs a numeric definition — that's what an **impurity measure** provides.

### 2.1 Gini Impurity

```
Gini(node) = 1 − Σ(pᵢ)²          where pᵢ = proportion of class i in that node
```
A node with only one class present has Gini=0 (pure). A node split evenly between two classes has Gini=0.5 (maximally mixed, for binary classification) — that 0.5 is a hard ceiling, useful as a sanity check on any Gini calculation.

### 2.2 Entropy and Information Gain

```
Entropy(node) = −Σ pᵢ·log₂(pᵢ)
```
A pure node has Entropy=0; a 50/50 split has Entropy=1.0 (the ceiling, for binary classification). **"Information Gain" is specifically the decrease in *entropy* from a split** — it's not a separate concept from "decrease in impurity," just that name applied when entropy is the impurity measure being decreased:
```
Information Gain = Entropy(parent) − weighted average of Entropy(children)
```
The equivalent quantity computed with Gini instead is usually just called "decrease in impurity" or "Gini gain" — same structure, different function inside it, and in practice the two almost always agree on which split is best, even though their raw numbers live on different scales (0-0.5 vs 0-1).

### 2.3 Worked example — computing both, side by side

5 samples reaching a node: `[1, 0, 1, 1, 0]` → 3 class-1, 2 class-0. So `p₁=3/5=0.6, p₀=2/5=0.4`.

**Gini:**
```
Gini = 1 − [(3/5)² + (2/5)²] = 1 − [0.36 + 0.16] = 1 − 0.52 = 0.48
```

**Entropy:**
```
Entropy = −[ (3/5)·log₂(3/5) + (2/5)·log₂(2/5) ]
        = −[ 0.6×(−0.737) + 0.4×(−1.322) ]
        = −[ −0.4422 + (−0.5288) ]
        = −(−0.971) = 0.971
```

Both land just under their respective ceilings (0.48 of 0.5; 0.971 of 1.0) — consistent, since the node is close to a 50/50 split either way.

### 2.4 What you're actually trying to maximize — the decrease, not the impurity

A high impurity value at the parent isn't a goal, it's just the room available to improve from. What a tree actually searches for, at every candidate split, is the split that produces the **largest decrease**:
```
Gain = impurity(parent) − weighted average of impurity(children)
```

**A strong split**, continuing the example — suppose some feature perfectly separates the 3 class-1 samples from the 2 class-0 samples:
```
Left=[1,1,1] → Gini=0 (pure)     Right=[0,0] → Gini=0 (pure)
Weighted children impurity = (3/5)×0 + (2/5)×0 = 0
Gain = 0.48 − 0 = 0.48    ← the maximum possible, this split eliminated all impurity
```

**A weak split**, same parent, a less useful feature:
```
Left=[1,0,1] → Gini=1−((2/3)²+(1/3)²)≈0.444     Right=[1,0] → Gini=0.5
Weighted children impurity = (3/5)×0.444+(2/5)×0.5 ≈ 0.466
Gain = 0.48 − 0.466 = 0.014    ← barely any improvement
```
You want children impurity as **low** as possible, which is what makes Gain as **high** as possible — never the other way around.

> **Spoken script:** "A tree searches every candidate split for the one that decreases impurity the most. Gini and entropy are the two standard impurity measures — Gini is cheaper to compute, entropy has an information-theory origin, and 'information gain' specifically means entropy decrease. In practice they almost always agree on which split is best, so the choice between them rarely changes the resulting tree."

---

## 3. How a Tree Picks a Split — Regression: Variance

**The idea, generalized.** Classification's "impurity" (how mixed are the class labels) becomes, for regression, "how spread out are the target values." The impurity measure is **variance** (equivalently MSE) instead of Gini or entropy — same formula shape, same interpretation, different function.
```
Impurity(node) = variance of target values in that node = (1/n)Σ(yᵢ−ȳ)²
```

### Worked example

5 samples, continuous target (order value in $): `[40, 60, 45, 200, 210]`.

**Parent impurity:**
```
Mean = 555/5 = 111
Squared deviations: 5041, 2601, 4356, 7921, 9801  →  sum = 29,720
Variance = 29,720/5 = 5,944
```
Large, because the values are really two clusters (~$40-60 and ~$200-210) mixed into one node.

**Split into Left=[40,60,45], Right=[200,210]:**
```
Left:  mean≈48.33, variance ≈ (69.4+136.1+11.1)/3 ≈ 72.2
Right: mean=205,    variance = (25+25)/2 = 25

Weighted children impurity = (3/5)×72.2 + (2/5)×25 = 43.32+10 = 53.32
Gain = 5,944 − 53.32 ≈ 5,890.7
```
Almost the entire parent's variance got eliminated — this feature nearly perfectly separated the cheap-order cluster from the expensive-order cluster. Same mechanics as classification; only the impurity function changed.

> **Spoken script:** "Regression trees use the identical split-selection logic as classification — pick whichever split maximizes the decrease in impurity — just with variance standing in for Gini or entropy. A good split drives the children's variance down toward zero, meaning each resulting group is tightly clustered around its own mean."

---

## 4. Bagging (Bootstrap Aggregating) — Random Forest

**The motivation, from Section 1.** A single deep tree has low bias but high variance — unstable, sensitive to exactly which training rows it saw. **Bagging's fix:** train many such trees independently on different random resamples of the data, then average their predictions — uncorrelated individual errors partially cancel out in the average.

### The mechanism

For each of `B` trees: draw a **bootstrap sample** — random draw *with replacement*, same size as the original dataset — train a full tree on it, independently and in parallel. Final prediction: average (regression) or majority vote (classification) across all `B` trees.

### Worked example

5 customers, predicting purchase (1) or not (0) from age:
```
Row:  1    2    3    4    5
Age: 22   35   48   25   52
Buy:  0    1    1    0    1
```
```
Bootstrap sample 1: rows [1,3,3,4,5] → Tree 1
Bootstrap sample 2: rows [2,2,4,5,5] → Tree 2
Bootstrap sample 3: rows [1,2,3,4,4] → Tree 3
```
For a new person aged 30: Tree 1 predicts 0, Tree 2 predicts 1, Tree 3 predicts 1 → **majority vote = 1**. If any one tree overfit to quirks specific to its own bootstrap sample, that noise is unlikely to be shared by the other trees, so the vote washes it out.

### Loss function and regularization

Bagging doesn't introduce a new loss — each tree trains normally (Gini/entropy/variance, same as Sections 2-3). Variance reduction comes entirely from averaging *afterward*, not from anything in the training objective itself.

| Knob | Effect |
|---|---|
| `n_estimators` | More trees → more averaging → more variance reduction, diminishing returns |
| `max_depth` | Bagging tolerates deep (individually overfit) trees better than a single tree would |
| `max_features` (**Random Forest's** key addition) | At each split, only consider a random feature subset — decorrelates trees further, since otherwise every tree would greedily split on the single strongest feature first, making them all too similar to average away noise effectively |

> **Spoken script:** "Bagging trains many trees independently on bootstrapped samples and averages them, mainly to reduce variance from an otherwise high-variance base learner. Random Forest adds one more trick — randomizing which features are even considered at each split — specifically to decorrelate the trees further, since averaging only cancels noise well when the individual errors aren't all pointing the same direction."

---

## 5. Out-of-Bag (OOB) Error — A Free Validation Set

**Why it exists.** Bootstrap sampling draws *with replacement*, so on average roughly **37%** of the original rows are left out of any given tree's training sample:
```
P(a specific row never picked in n draws) = (1−1/n)^n  →  1/e ≈ 0.368  as n grows large
```
These left-out rows are that tree's **out-of-bag (OOB)** samples — genuinely unseen data to that specific tree.

### The mechanism

For each row, gather predictions only from the trees that *didn't* include it in their bootstrap sample, aggregate those (vote/average) into an OOB prediction, then compare against the true label across all rows.

### Worked example

```
Tree 1 trained on rows [1,3,3,4,5] → OOB for Tree 1: {2}
Tree 2 trained on rows [2,2,4,5,5] → OOB for Tree 2: {1,3}
Tree 3 trained on rows [1,2,3,4,4] → OOB for Tree 3: {5}
```
Row 1's OOB prediction uses only Tree 2 (the only tree that never saw row 1). Row 2's OOB prediction uses only Tree 1. In a real forest with hundreds of trees, each row typically has dozens of legitimate OOB voters, not just one.

**Why this matters:** it's an estimate of generalization error essentially for free, without sacrificing any data to a separate held-out split — valuable especially with smaller datasets. It's specific to bagging (boosting trains sequentially on the full data each round, so there's no equivalent "left out" set). Best used as a fast development-time signal; a genuine held-out test set is still the safer standard for a final reported number, especially if OOB error gets used repeatedly to guide tuning decisions.

---

## 6. Boosting — Gradient Boosting

**The motivation, contrasted with bagging.** A shallow tree (a "stump") is a weak learner — high bias, it barely fits the data. Averaging many biased models (what bagging would do) doesn't fix bias, since the average is still biased the same direction. **Boosting's fix instead:** train one weak model, train the next one specifically to correct its errors, add the correction, repeat sequentially.

### The mechanism

```
F_0(x) = initial simple prediction (e.g. the mean of y)
For m = 1 to M:
    residuals_m = y − F_(m-1)(x)
    h_m(x) = a new tree trained to predict residuals_m
    F_m(x) = F_(m-1)(x) + α × h_m(x)        [α = learning rate, shrinks each correction]
```

### Worked example — regression

```
True value: y=100.  F_0 = 80 (initial guess).
residual_1 = 20.  Tree 1 predicts h_1=18.  F_1 = 80 + 0.1×18 = 81.8
residual_2 = 18.2. Tree 2 predicts h_2=16.  F_2 = 81.8 + 0.1×16 = 83.4
residual_3 = 16.6. Tree 3 predicts h_3=15.  F_3 = 83.4 + 0.1×15 = 84.9
```
The prediction creeps steadily toward 100 (80→81.8→83.4→84.9), each tree contributing a small, deliberate nudge — the same gradient-descent idea from your optimization notes, just walking through function space (adding trees) instead of adjusting weight values directly.

### Why it's called "gradient" boosting

Each new tree is trained to approximate the **negative gradient of the loss** with respect to the current prediction:
```
h_m(x) ≈ −∂L(y, F(x)) / ∂F(x)     evaluated at F_(m-1)
```
For squared-error loss, this negative gradient works out to exactly `(y−F(x))` — the residual, which is why the example above could just say "predict the residual." For other losses — log loss / cross-entropy for classification, directly the same loss from your logistic regression notes — the tree instead targets that loss's own negative gradient. This is why gradient boosting generalizes to almost any differentiable loss, including ranking objectives (directly relevant to a menu/search ranker) — swap the loss, the target each tree learns changes accordingly via its gradient.

### Regularization — boosting needs more of this than bagging

Because boosting keeps correcting, it can eventually start fitting noise in the residuals if left unchecked.

| Knob | Effect |
|---|---|
| **Learning rate (α)** | The single most important knob — smaller α needs more trees but generalizes better; boosting's primary overfitting defense |
| `n_estimators` | Too many + too little shrinkage → overfits |
| `max_depth` | Kept shallow (3-6) — unlike bagging, deep trees here overfit fast, since boosting's sequential correction already handles bias |
| Subsample | Train each tree on a random row fraction — borrowed from bagging's randomness, reduces overfitting |
| **L1/L2 on leaf weights** (XGBoost) | An explicit penalty added directly to the training objective, exactly analogous to Ridge/Lasso |

XGBoost's actual objective, tying directly to your regularization notes:
```
Objective = Σ Loss(yᵢ,ŷᵢ)  +  Σ Ω(tree_k)
where Ω(tree) = γ·T + ½λ·Σ(leaf weights)²
```
`T` = number of leaves (penalized by γ), and leaf weights get an **L2 penalty** (λ) — the identical squared-penalty structure as Ridge, just applied to tree leaf outputs instead of linear regression coefficients.

> **Spoken script:** "Boosting trains sequentially, where each new tree targets the negative gradient of a chosen loss with respect to the current ensemble's prediction — for squared error that's just the residual, which is why it's easy to picture as 'predict what's still wrong.' It needs more careful regularization than bagging, especially learning rate and tree depth, since sequential correction can eventually overfit the residuals if left unchecked. XGBoost even adds an explicit L2 penalty on leaf weights directly in its training objective, the same idea as Ridge, just applied to tree outputs."

---

## 7. Bagging vs Boosting — Comparison

| | Bagging | Boosting |
|---|---|---|
| Training | Parallel, independent | Sequential, each tree depends on the last |
| Primary goal | Reduce **variance** | Reduce **bias** |
| Base learner | Deep, low-bias, high-variance trees | Shallow, high-bias, low-variance "weak learners" |
| Combination | Equal-weight average / vote | Weighted sum, incrementally added, shrunk by learning rate |
| Shared training objective across trees? | No — each tree trained normally | Yes — every tree targets the gradient of one chosen loss |
| Overfitting risk | Lower — more trees rarely hurts | Higher — needs careful tuning |
| Key regularization | `max_features`, depth, tree count | Learning rate (most important), depth, subsample, L1/L2 on leaves |
| Free validation | OOB error | Not applicable (no left-out data per tree) |
| Classic example | Random Forest | XGBoost, LightGBM, AdaBoost |

---

## 8. Feature Importance — MDI (Mean Decrease in Impurity)

**Applies to both bagging and boosting** — it's a property of how individual trees split, not of the ensembling strategy. Same formula whether you're in a Random Forest or a boosted ensemble; only which "impurity" it's tracking depends on classification (Gini/entropy) vs regression (variance) per Sections 2-3.

### The full pipeline

```
1. Every split → Δimpurity, weighted by samples passing through it
2. Sum Δimpurity by feature, within one tree
3. (Random Forest) Average that sum across all trees in the ensemble
4. Normalize so all features' importances sum to 1
```

### Worked example

**Tree 1**, three splits: Age(Δ=0.30, n=100), Income(Δ=0.10, n=60), Age(Δ=0.05, n=40) → Tree 1 sums: Age=0.35, Income=0.10
**Tree 2**, two splits: Income(Δ=0.25, n=90), Age(Δ=0.08, n=50) → Tree 2 sums: Age=0.08, Income=0.25

```
Average across 2 trees:  Age=(0.35+0.08)/2=0.215    Income=(0.10+0.25)/2=0.175
Normalize (sum=0.39):    Age=0.215/0.39≈55.1%        Income=0.175/0.39≈44.9%
```
That final ranked, normalized list is exactly what `.feature_importances_` returns.

### The well-known bias, worth flagging unprompted

MDI is **biased toward high-cardinality features** — a continuous or many-valued feature offers more candidate split thresholds, which mechanically inflates the chance of finding a split that reduces impurity nicely, even on pure noise. A random ID column can rank as artificially "important" purely from having many unique values to try splitting on.

---

## 9. Feature Importance — Boosting's Own Metrics: Gain, Cover, Weight/Split

XGBoost and LightGBM expose three distinct built-in importance flavors — not interchangeable.

| Metric | What it measures |
|---|---|
| **Gain** | Same idea as MDI — total loss improvement contributed by splits on this feature. The trustworthy one. |
| **Cover** | Weighted count of samples passing through splits on this feature — reach, not necessarily usefulness. |
| **Weight** (XGBoost) / **Split** (LightGBM) | Simply how many times the feature was chosen as a split point anywhere — the crudest metric, inherits MDI's exact high-cardinality bias. |

### Worked example — Split vs Gain diverging

```
Split 1, feature=Age,    gain=45.2
Split 2, feature=Age,    gain=3.1
Split 3, feature=Income, gain=88.6

Split count:  Age=2, Income=1        → Age looks more important
Gain (summed): Age=48.3, Income=88.6  → Income is actually the more important feature
```
Age was chosen more *often*, but Income's single split contributed far more actual loss reduction. Split count conflates "chosen often" (which correlates with, but isn't the same as, cardinality) with "genuinely useful" — those diverge exactly when features differ in cardinality.

### ⚠️ Library defaults — the trap worth knowing cold

| Library | Default `importance_type` | What it actually is |
|---|---|---|
| scikit-learn RandomForest | (only option) | MDI |
| XGBoost | `'weight'` | Split count — the crudest option |
| LightGBM | `'split'` | Split count — the crudest option |

**Every one of these three libraries defaults to either MDI or a raw split-count — never to the better options.** XGBoost and LightGBM specifically default to the *weakest* of their own three built-in metrics; `importance_type='gain'` must be requested explicitly.

---

## 10. Feature Importance — Permutation Importance

**Model-agnostic, computed after training** — not derived from split structure at all, so it works identically regardless of bagging or boosting underneath.

### The mechanism

```
1. Measure baseline accuracy/score on a validation set
2. For one feature at a time: shuffle just that column's values (breaking its relationship
   to the target, keeping everything else intact), re-measure the score
3. Importance = baseline_score − score_after_shuffling
```

### Worked example

```
Baseline accuracy: 0.85
Shuffle "Age":       accuracy → 0.71   →  importance = 0.14
Shuffle "Income":    accuracy → 0.83   →  importance = 0.02
Shuffle "Random_ID": accuracy → 0.85   →  importance ≈ 0.00
```
The random ID column — which MDI might overrate purely from high cardinality — correctly shows near-zero importance here, since scrambling it genuinely doesn't hurt the model.

### The tradeoff, and its own failure mode

**Cost:** requires re-predicting on a validation set once per feature (ideally repeated to average out shuffle noise) — more expensive than MDI/Gain, which fall out of training for free.

**Bias, different from MDI's:** when features are **highly correlated**, shuffling one barely hurts accuracy, because the model can lean on its correlated partner to compensate — both correlated features get *underrated* even if, together, they're genuinely important. Worth naming this as permutation importance's own honest limitation, the same way MDI has its high-cardinality bias.

**Availability:** never built into any model itself — always a separate call (`sklearn.inspection.permutation_importance`) applied to an already-trained model of any kind, Random Forest, XGBoost, or LightGBM alike.

---

## 11. Feature Importance — SHAP

**The idea, briefly.** SHAP assigns each feature a contribution to **each individual prediction**, based on Shapley values from cooperative game theory — fairly distributing "credit" across features by considering every possible order they could be added to the model.

**Why it's the modern standard over MDI and permutation importance:** it gives **per-prediction, signed, directional** attributions — "this feature pushed *this specific* prediction up by 0.12" — not just one global ranking number. You can explain an individual prediction, not just rank features on average.

**TreeSHAP** — the reason SHAP is practical for tree ensembles specifically: exact Shapley values are exponentially expensive to compute in general, but tree structure allows a polynomial-time exact algorithm.

### Availability across libraries

| | Native/built-in | Via external tool |
|---|---|---|
| Random Forest | — | `shap` library's `TreeExplainer` |
| XGBoost | Yes — `pred_contribs=True` | `shap` library also works |
| LightGBM | Yes — `pred_contrib=True` | `shap` library also works |

XGBoost/LightGBM ship SHAP natively since TreeSHAP was co-developed with tight integration there; Random Forest gets the identical underlying algorithm via the separate `shap` package rather than a built-in method.

---

## 12. Full Availability Matrix — MDI, Permutation, SHAP Across Libraries

| | MDI | Permutation Importance | SHAP |
|---|---|---|---|
| Random Forest (sklearn) | ✅ Built-in, default | ⚠️ Compatible, external (`sklearn.inspection`) | ⚠️ Compatible, external (`shap` library) |
| LightGBM | ✅ Built-in (default=`'split'`, want `'gain'`) | ⚠️ Compatible, external | ✅ Native (`pred_contrib=True`) |
| XGBoost | ✅ Built-in (default=`'weight'`, want `'gain'`) | ⚠️ Compatible, external | ✅ Native (`pred_contribs=True`) |

**Permutation importance is never built into any of the three** — it's the same external sklearn function regardless of which model you hand it.

---

## 13. FAQ Bank

**Q: Is decrease in impurity the same as information gain?**
Information gain specifically means decrease in *entropy*. Decrease in Gini impurity is the sibling concept with a different underlying function. Same structure, same purpose, almost always agree on which split is best — different only in which impurity formula feeds the subtraction.

**Q: Does MDI only work for classification?**
No — it's generic. Classification uses Gini or entropy as the impurity measure; regression uses variance (MSE). Same "parent impurity minus weighted children impurity" formula either way.

**Q: For a split, do you want Gini/entropy to be maximum?**
No — you want the impurity measure to end up as *low* as possible in the children (ideally 0, pure). What you want *maximized* is the **decrease** from parent to children — a high parent impurity just describes room to improve from, not a goal.

**Q: What does a feature's Gain value actually mean?**
The total loss/impurity eliminated by every split that used that feature, summed across the ensemble. The raw number isn't meaningful alone — it's bounded by nothing on its own — what matters is comparing it (or its normalized percentage) against other features' Gain.

**Q: Gain vs Split/Weight — what's the practical difference?**
Split/Weight counts how often a feature was chosen to split on, regardless of whether those splits actually helped. Gain sums the actual loss improvement. They correlate but diverge sharply for high-cardinality features, which accumulate a high split count just from having more candidate thresholds — not from being more predictive.

**Q: Do Random Forest, XGBoost, and LightGBM all provide MDI, permutation importance, and SHAP?**
All three provide MDI natively (under different names/defaults). None provide permutation importance natively — always external, via sklearn, model-agnostic. XGBoost and LightGBM provide SHAP natively; Random Forest needs the external `shap` library for the same underlying TreeSHAP algorithm.

**Q: What's the OOB error, and why is it "free"?**
Since bootstrap sampling draws with replacement, ~37% of rows are left out of any given tree's training set. Aggregating predictions from only the trees that never saw a given row gives a validation-like estimate without sacrificing a separate held-out split. Free in the sense that it's a side effect of training already-required bagging, not an additional cost.

**Q: When would you choose bagging over boosting, or vice versa?**
Bagging when the base model already fits well but is unstable (a deep tree overfits, swings with small data changes) — keep the low bias, calm the variance. Boosting when the base model is too weak alone (a shallow tree badly underfits) — systematically drive down bias via sequential correction, accepting the need for more careful tuning to avoid eventual overfitting.

---

## 14. Key Concepts Summary

| # | Concept | Core Idea | Formula / Rule |
|---|---|---|---|
| 1 | Decision tree | Sequential yes/no splits; leaf = majority class or mean value | — |
| 2 | Gini impurity | Mixedness of classes | 1 − Σpᵢ² |
| 3 | Entropy / Information Gain | Same idea, information-theory origin | −Σpᵢlog₂(pᵢ); IG = entropy decrease |
| 4 | Regression impurity | Spread of continuous values | variance / MSE |
| 5 | Bagging | Parallel trees on bootstrap samples, averaged — reduces variance | — |
| 6 | Random Forest | Bagging + random feature subset per split — decorrelates trees | `max_features` |
| 7 | OOB error | Free validation from the ~37% left-out rows per tree | (1−1/n)ⁿ → 1/e |
| 8 | Boosting | Sequential trees, each targets prior residual/gradient — reduces bias | F_m = F_(m-1) + α·h_m |
| 9 | Gradient boosting | Each tree ≈ negative gradient of the loss | h_m ≈ −∂L/∂F |
| 10 | XGBoost regularization | Explicit L1/L2 penalty on leaf weights, in the objective itself | Ω(tree) = γT + ½λΣ(leaf weights)² |
| 11 | MDI | Impurity decrease, summed per feature, averaged over trees | works for both classification & regression |
| 12 | Gain / Cover / Weight | Boosting's three importance flavors — Gain is trustworthy, Weight is crude | defaults are usually the crude one |
| 13 | Permutation importance | Shuffle a feature, measure accuracy drop | model-agnostic, external, biased by correlated features |
| 14 | SHAP | Per-prediction, signed, directional attribution | native in XGBoost/LightGBM, external for RF |

---

## 15. Resources

| Type | Resource |
|---|---|
| Video | StatQuest — Decision Trees, Clearly Explained |
| Video | StatQuest — Random Forests, Clearly Explained |
| Video | StatQuest — AdaBoost / Gradient Boost, Clearly Explained |
| Video | StatQuest — XGBoost, Clearly Explained |
| Paper | Lundberg & Lee — A Unified Approach to Interpreting Model Predictions (SHAP) |
| Reference | scikit-learn docs — `RandomForestClassifier`, `permutation_importance` |
| Reference | XGBoost docs — `importance_type`, `pred_contribs` |
| Reference | LightGBM docs — `importance_type`, `pred_contrib` |
| Companion doc | `regularization_notes.md` — the L1/L2 penalty logic reused directly in XGBoost's objective |
