---
subject: statistics
topic: hypothesis-testing
subtopics: ['peeking']
sources:
  - title: statistics/psds
    detail: Uploaded 2026-12-26 via ML.Quest — E2E text - peeking
updated: 2026-12-26
---

# ML Notes: peeking — Checking an A/B test repeatedly inflates the overall type‑I error rate; the nominal 5% false‑positive probability only holds for a single, pre‑planned analysis. Each additional peek adds another opportunity for random noise to appear significant, raising the effective false‑positive probability to roughly 19% after 10 looks and 27% after 20 looks. The remedy is to fix sample size and analysis time in advance or to use a formal sequential testing procedure.

**Last Updated**: 2026-12-26
**Folder**: `statistics/psds`

---

## 1. Core Concept

When an A/B test is examined only once at the planned sample size, a p‑value below 0.05 truly reflects a 5% chance of a false positive. If the data are peeked at daily, every look acts like a new hypothesis test, so the cumulative false‑positive probability grows—about 19% after ten interim looks and about 27% after twenty. To keep the false‑positive rate at the intended level, either stop peeking or adopt a sequential testing method designed to adjust for multiple looks.

---

## 2. Mental Model Comparison

Compare a single‑look strategy with a repeated‑peek strategy.

| single look | repeated looks |
|---|---|
| planned analysis | daily interim checks |
| false‑positive ≈5% | false‑positive ≈19% after 10 looks |
| fixed sample size | inflated alpha |
| no adjustment needed | needs sequential correction |
| interpretation trustworthy | interpretation unreliable |

---
## 3. How many looks are too many?

Simulations show that with 10 interim looks the false‑positive rate climbs to about 19%, and with 20 looks to roughly 27%. This illustrates why even a modest number of peeks can double or more the error rate.

```python
import numpy as np
np.random.seed(0)
# simulate 10,000 experiments with 10 daily looks each
n=10000
false=0
for _ in range(n):
    # generate daily test statistics under null (mean=0, sd=1)
    stats=np.random.randn(10)
    if (stats< -1.645).any():  # one‑sided 5% cutoff
        false+=1
print('False positive rate ≈', false/n*100)

```
- The printed rate will be close to 19%

---
## 4. Worked Example

1. Team runs A/B test on two checkout pages.
2. After 3 days they compute a lift of 9% and a p‑value of 0.04.
3. Because they looked daily, the effective false‑positive rate is not 5% but about 20% (≈ false‑positive rate after ~10 looks).
4. Therefore the observed 9% lift cannot be trusted as a genuine effect; a sequential test or a single final analysis would be required to claim significance.

---

## 5. Self-Check Questions
1. What is the nominal false‑positive rate for a single pre‑planned test?
2. How does the false‑positive rate change after 10 interim peeks?
3. Approximate the false‑positive rate after 20 peeks.
4. Why is a p‑value of 0.04 from a daily‑peeked test less reliable?
5. What practical steps can you take to avoid inflated alpha?
6. When would a sequential testing method be appropriate?
