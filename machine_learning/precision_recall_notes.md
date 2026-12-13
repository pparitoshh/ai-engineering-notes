# Precision, Recall, F1, ROC-AUC, PR Curve — Complete Notes

## 1. Binary Classification — Confusion Matrix

|                | Predicted 1 | Predicted 0 |
|----------------|-------------|-------------|
| **Actual 1**   | TP          | FN          |
| **Actual 0**   | FP          | TN          |

- **Precision** = TP / (TP + FP) — of everything predicted positive, how much was actually positive
- **Recall** = TP / (TP + FN) — of everything actually positive, how much was caught

**Spoken script:** Precision asks "when the model says yes, how often is it right?" Recall asks "of all the actual yeses out there, how many did the model find?"

---

## 2. Multiclass Classification (single label per sample)

Each class treated as "positive vs rest." Compute TP, FP, FN per class, then average.

### Example: 5 samples, 3 classes

| Sample | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Actual | A | B | A | C | B |
| Predicted | A | A | A | C | C |

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| A | 2 | 1 | 0 | 0.67 | 1.00 |
| B | 0 | 0 | 2 | 0 | 0 |
| C | 1 | 1 | 0 | 0.50 | 1.00 |

- **Macro precision** = (0.67+0+0.50)/3 = 0.39
- **Macro recall** = (1+0+1)/3 = 0.67
- **Micro precision** = total TP / (total TP + total FP) = 3/(3+2) = 0.6
- **Micro recall** = total TP / (total TP + total FN) = 3/(3+2) = 0.6

**Key fact (first principle):** In single-label multiclass, every misclassified sample is simultaneously an FP for the predicted class and an FN for the true class. So **total FP always equals total FN across all classes** → micro precision = micro recall = accuracy. This is why micro P/R is rarely reported separately here — just report accuracy + macro/weighted.

**Spoken script:** In multiclass, one wrong guess creates exactly one false positive somewhere and exactly one false negative somewhere else — they're forced to balance out globally, so the micro-averaged precision and recall collapse into the same number, which is just accuracy.

---

## 3. Multi-label Classification (multiple labels per sample allowed)

Now FP and FN are **not** forced to mirror each other — a sample can be wrong on several labels at once. Micro precision and micro recall genuinely differ.

### Example: 3 samples, 3 classes

| Sample | Actual | Predicted |
|---|---|---|
| 1 | {A,B} | {A} |
| 2 | {B,C} | {B,C} |
| 3 | {A} | {A,C} |

| Class | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| A | 2 | 0 | 0 | 1.00 | 1.00 |
| B | 1 | 0 | 1 | 1.00 | 0.50 |
| C | 1 | 1 | 0 | 0.50 | 1.00 |

Micro precision = 4/5 = 0.8, Micro recall = 4/5 = 0.8 (coincidence here, not forced).

### Per-sample (set-based) precision/recall
For one sample: Actual = {A,B}, Predicted = {A,B,C}
- Precision = |Actual ∩ Predicted| / |Predicted| = 2/3
- Recall = |Actual ∩ Predicted| / |Actual| = 2/2 = **1**

**Spoken script:** Multi-label means a sample can have several correct labels and several predicted labels simultaneously, so unlike multiclass, one sample's error doesn't automatically balance into a matching error elsewhere — precision and recall stay independently meaningful.

---

## 4. Ranking Metrics — Precision@k and Recall@k

- **Precision@k** = (relevant items in top-k) / k
- **Recall@k** = (relevant items in top-k) / (total relevant items)

**Spoken script:** Precision@k asks "of the top k things I showed, how many were actually relevant?" Recall@k asks "of all the relevant things that exist, how many did I manage to surface in my top k?"

---

## 5. Where to use Precision vs Recall — Decision Table

| Scenario | Prioritize | Why | Example |
|---|---|---|---|
| Missing a positive is costly | **Recall** | False negatives are dangerous | Cancer screening, fraud detection |
| False alarms are costly | **Precision** | False positives waste resources/trust | Spam filter, content moderation |
| Both matter equally | **F1** | Balance the trade-off | General classification benchmarks |
| Need one threshold-free summary, balanced classes | **ROC-AUC** | Ranks positives vs negatives overall | Balanced binary classification |
| Imbalanced classes, positives rare | **PR-AUC (avg precision)** | Not diluted by large TN pool | Fraud, disease detection, rare-event recsys |

---

## 6. F1 Score — Harmonic Mean

**Formula:** F1 = 2PR / (P+R)

**First principle — why harmonic mean, not arithmetic mean:**
Harmonic mean = reciprocal of the average of reciprocals. It punishes small values heavily because 1/small_number becomes huge, dragging the average down before you flip it back.

### Worked example: Precision = 1.0, Recall = 0.1

| Step | Calculation | Result |
|---|---|---|
| 1/Precision | 1/1.0 | 1 |
| 1/Recall | 1/0.1 | 10 |
| Average of reciprocals | (1+10)/2 | 5.5 |
| Harmonic mean (F1) | 1/5.5 | **0.182** |
| Arithmetic mean (for comparison) | (1.0+0.1)/2 | 0.55 |

**Spoken script:** A simple average of one and point one gives point five five — looks decent, but it's hiding a terrible recall. The harmonic mean drags the score down to point one eight, because it's dominated by the smaller number — that's the whole point of F1, it refuses to let one great metric hide one bad metric.

---

## 7. F-beta Score — Weighting Precision vs Recall

**Formula:** F_β = (1+β²)PR / (β²P + R)

| β | Weights | Use case |
|---|---|---|
| β < 1 (e.g. 0.5) | Precision more | False positives costly |
| β = 1 | Equal (F1) | Balanced |
| β > 1 (e.g. 2) | Recall more | False negatives costly |

### Example: P=1.0, R=0.1

| β | F_β |
|---|---|
| 0.5 | 0.357 |
| 1.0 | 0.182 |
| 2.0 | 0.122 |

**Spoken script:** If missing positives is the expensive mistake — like missing a cancer case — you want beta greater than one, an F2 score, so recall pulls more weight and a low recall punishes the score harder.

---

## 8. Sensitivity and Specificity

- **Sensitivity** = Recall = TP/(TP+FN) — catches actual positives
- **Specificity** = TN/(TN+FP) — correctly clears actual negatives

**Spoken script:** Sensitivity cares about catching the positive (sick) cases without missing them. Specificity cares about correctly ruling out the negative (healthy) cases without falsely flagging them.

---

## 9. ROC Curve

Plots **TPR (y-axis)** vs **FPR (x-axis)** at every threshold. FPR = 1 − Specificity.

**Why FPR and not Specificity directly:** Using FPR makes both axes move in the same direction — more permissive threshold → both TPR and FPR increase together, giving an intuitive left-to-right curve and a clean 45° diagonal baseline for random guessing.

**Ideal point:** top-left corner — TPR=1, FPR=0.

### Realistic example: 10 samples, mixed scores

| y_true | 1 | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 1 | 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| y_score | 0.95 | 0.85 | 0.80 | 0.70 | 0.60 | 0.55 | 0.50 | 0.40 | 0.35 | 0.20 |

| Threshold | TP | FP | FN | TN | TPR | FPR |
|---|---|---|---|---|---|---|
| 1.00 | 0 | 0 | 5 | 5 | 0.00 | 0.00 |
| 0.95 | 1 | 0 | 4 | 5 | 0.20 | 0.00 |
| 0.85 | 1 | 1 | 4 | 4 | 0.20 | 0.20 |
| 0.80 | 2 | 1 | 3 | 4 | 0.40 | 0.20 |
| 0.70 | 2 | 2 | 3 | 3 | 0.40 | 0.40 |
| 0.60 | 3 | 2 | 2 | 3 | 0.60 | 0.40 |
| 0.55 | 3 | 3 | 2 | 2 | 0.60 | 0.60 |
| 0.50 | 4 | 3 | 1 | 2 | 0.80 | 0.60 |
| 0.40 | 4 | 4 | 1 | 1 | 0.80 | 0.80 |
| 0.35 | 5 | 4 | 0 | 1 | 1.00 | 0.80 |
| 0.20 | 5 | 5 | 0 | 0 | 1.00 | 1.00 |

AUC (trapezoidal) = **0.60** — a mediocre model, well above random (0.5) but far from perfect (1.0).

---

## 10. ROC-AUC — Meaning

AUC = probability model ranks a random positive higher than a random negative.
- 0.5 = random guessing
- 1.0 = perfect separation

**Spoken script:** Sweep the threshold from strict to loose, plot where you land on true-positive-rate vs false-positive-rate at each point, and the area under that whole curve tells you, in one number, how good the model is at ranking positives above negatives — regardless of which exact threshold you eventually pick.

---

## 11. Precision-Recall Curve

Plots **Precision (y-axis)** vs **Recall (x-axis)** across thresholds. Ideal point: top-right, Precision=1, Recall=1.

**Why it matters more under imbalance:** ROC's x-axis (FPR) is normalized by the (huge) negative count, so it barely moves even when false positives pile up. Precision is normalized by (TP+FP) — a much smaller number — so the same false positives crush it. PR curve exposes damage ROC hides.

### Worked calculation — the gap explained

Imbalanced dataset: 50 positives, 950 negatives. At one threshold: FPR = 0.2, TPR = 0.96.

| Step | Calculation | Result |
|---|---|---|
| FP from FPR | 0.2 × 950 | 190 |
| TP from TPR | 0.96 × 50 | 48 |
| Precision | 48/(48+190) = 48/238 | **0.20** |

ROC shows FPR=0.2 (looks small) and TPR=0.96 (looks great) → looks like an excellent model.
Reality: precision = 0.20, so 4 out of 5 flagged items are wrong.

**Random baseline differs too:**
- ROC baseline = always the diagonal (AUC 0.5)
- PR baseline = positive class rate = 50/1000 = **0.05** (shifts with imbalance — more honest)

**Spoken script:** Because negatives vastly outnumber positives, a small false-positive rate on paper can still mean hundreds of false positives in absolute terms — and those hundreds are what wreck precision, even though they barely nudge FPR. That's exactly why precision-recall curves are the standard choice for imbalanced problems like fraud or disease detection, where ROC can look deceptively optimistic.

---

## 12. Where to Use ROC Curve vs PR Curve — and Why

**General rule:**
- **ROC curve** → when classes are roughly balanced, or you care equally about both classes
- **PR curve** → when the positive class is rare (imbalanced data), or false positives are directly costly

**Why (first principle):** ROC's x-axis, FPR, is normalized by the total negative count — a huge denominator when negatives dominate — so it barely moves even as false positives pile up. Precision is normalized by (TP+FP), a much smaller denominator, so the same false positives crush it. Under imbalance, ROC can look excellent while precision reveals the model is actually unusable.

**Worked calculation:** 50 positives, 950 negatives. At one threshold: FPR = 0.2, TPR = 0.96.

| Step | Calculation | Result |
|---|---|---|
| FP from FPR | 0.2 × 950 | 190 |
| TP from TPR | 0.96 × 50 | 48 |
| Precision | 48/(48+190) | **0.20** |

**Confusion matrix at this threshold:**

|                | Predicted positive | Predicted negative |
|----------------|---------------------|---------------------|
| **Actual positive** | TP = 48 | FN = 2 |
| **Actual negative** | FP = 190 | TN = 760 |

Same 190 false positives, two denominators:
- FPR = 190/(190+760) = 190/950 = 0.20 → looks small, buried in a large negative pool
- Precision = 48/(48+190) = 48/238 = 0.20 → same 190 errors now dominate a small denominator

ROC says FPR 0.2, TPR 0.96 — looks near-perfect. Precision says 0.20 — 4 out of 5 flagged items are wrong. Same model, same threshold, opposite impression.

**Decision table:**

| Situation | Use | Reason |
|---|---|---|
| Balanced classes (~50/50) | ROC-AUC | FPR denominator isn't inflated, curve stays representative |
| Rare positive class (fraud, disease, click-through) | PR curve / avg precision | ROC can look deceptively optimistic; PR exposes real precision damage |
| Care equally about both classes | ROC-AUC | Symmetric by design |
| Care specifically about quality of positive predictions | PR curve | Directly reflects how many flagged items are actually correct |
| Comparing models for deployment where false alarms have a real cost | PR curve | Precision ties straight to how much wasted effort false alarms cause |

**Spoken script:** If your positives are rare, ROC can lie to you — it stays looking great because its denominator is dominated by the huge negative class, so it can't feel the false positives piling up. Precision-recall doesn't have that blind spot: its denominator, TP+FP, is just the count of predicted positives, which stays small when positives are rare — so the same false positives make up a much bigger share of it, and precision reacts immediately instead of staying hidden. That's why for imbalanced problems like fraud or rare-disease detection, PR curve is the standard, and ROC is reserved for roughly balanced classification tasks.

---

## 13. Summary — When to Use What

| Metric | Best for | Avoid when |
|---|---|---|
| Precision | False positives costly | Ignoring recall entirely |
| Recall | False negatives costly | Ignoring precision entirely |
| F1 | Balanced importance | One error type is clearly worse |
| F-beta | Asymmetric cost, tunable | — |
| Macro avg | Care equally about every class | Class imbalance |
| Micro avg | Care about overall/global correctness | Multiclass single-label (collapses to accuracy) |
| ROC-AUC | Balanced classes, threshold-free ranking | Highly imbalanced data |
| PR-AUC | Imbalanced data, rare positive class | Balanced data (ROC is simpler) |
