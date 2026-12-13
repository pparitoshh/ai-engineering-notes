---
subject: statistics
topic: sampling-distribution
subtopics: ['central-limit-theorem']
sources:
  - title: Practical Statistics for Data Scientists (2nd ed)
    detail: PSDS 2nd ed ch.2 (+ personal notes 2026-12-13)
updated: 2026-12-13
---

# ML Notes: central-limit-theorem — Central Limit Theorem; sampling distribution of the mean; standard error = s/√n; square-root-of-n rule; bootstrap alternative

**Last Updated**: 2026-12-13
**Folder**: `statistics/psds`

---

## 1. Core Concept

The Central Limit Theorem states that the distribution of sample means approaches a bell-shaped normal curve as the sample size increases, regardless of the shape of the underlying population distribution, provided the sample size is large enough and the departure from normality is not too great. This convergence allows normal-approximation formulas like the t-distribution to be used for confidence intervals and hypothesis tests. The standard error formula SE = s/√n quantifies the variability of the sample mean across repeated samples and its validity arises from the CLT. The bootstrap provides an alternative way to estimate sampling distributions without relying on the CLT.

---

## 2. Mental Model Comparison

The CLT links the shape of the data distribution to the shape of the sampling distribution of the mean.

| data distribution | sampling distribution of the mean |
|---|---|
| any shape (e.g., skewed) | approximately normal for large n |
| individual variability (σ) | variability of means (SE = s/√n) |
| no formula for shape | normal approximation via CLT |
| spread depends on data | spread narrows as n grows (square-root-of-n rule) |
| population mean μ | centered at μ across samples |

---
## 3. Why the CLT Matters

The CLT explains why many statistical procedures that assume normality work well even when the raw data are not normal. It provides the theoretical foundation for the standard error formula SE = s/√n, which quantifies how much a sample mean would vary across repeated samples.
- ⚠️ Do not apply the CLT to statistics that lack a √n scaling, such as the median; use the bootstrap instead.

---
## 4. Standard Error Derived from the CLT

When the CLT holds, the standard deviation of the sampling distribution of the mean equals the population standard deviation divided by the square root of the sample size. In practice we replace the unknown population σ with the sample standard deviation s. As the sample size increases, the standard error decreases — to reduce the standard error by a factor of 2, the sample size must be increased by a factor of 4 (the square-root-of-n rule).

```python
import numpy as np
x = np.array([62000, 62500, 61500, 62200])  # example loan incomes
s = x.std(ddof=1)
n = len(x)
se = s/np.sqrt(n)
print('SE ≈', round(se,2))
```
- ⚠️ SE describes the spread of the sample-mean across hypothetical repeated samples, not the spread of individual incomes.

---
## 5. Bootstrap as an Alternative

If the CLT conditions are doubtful (e.g., small n or a highly skewed population), the bootstrap can estimate the sampling distribution without relying on normality. The bootstrap repeatedly resamples the observed data with replacement, computes the statistic each time, and uses the empirical spread as an estimate of SE. This works for any statistic, including medians and percentiles. In the source, the bootstrap median for loan incomes yielded original = $62,000, bias ≈ -$70, std. error = $209.

```python
from sklearn.utils import resample
import pandas as pd
loans = pd.Series([62000, 62500, 61500, 62200])
R = 1000
boot_medians = []
for _ in range(R):
    sample = resample(loans)
    boot_medians.append(sample.median())
se_boot = pd.Series(boot_medians).std()
print('Bootstrap median SE ≈', round(se_boot,2))
```
- The bootstrap algorithm: draw n observations with replacement from the sample, compute the statistic, repeat R times, then use the standard deviation of the R results as the SE estimate.
- Source example (R code): original median $62,000; bootstrap bias -$70; bootstrap std. error $209.

---
## 6. Worked Example

Coin-toss illustration from the source: The probability of 10 heads in a row is (1/2)^10 ≈ 1/1000. If a single person flips 10 coins, observing 10 heads is a rare event (about 1 in 1000). However, in a stadium of 20,000 people each tossing 10 coins, the chance that at least one person gets 10 heads is 1 − (1 − 1/1000)^20000 ≈ 99%. This demonstrates selection bias: observing a rare outcome after many trials does not imply special ability, just the effect of many opportunities. The CLT explains why, if we repeatedly sampled the proportion of heads from groups of 10 flips, the distribution of those sample proportions would become approximately normal as the number of groups (samples) grows, even though the underlying outcome (head or tail) is binary.

---

## 7. Self-Check Questions
1. What does the Central Limit Theorem say about the shape of the sampling distribution of the mean?
2. Write the formula for the standard error of the mean and explain each component.
3. Why is it unsafe to apply the CLT formula to the median of a sample?
4. In the bootstrap algorithm, why do we sample with replacement?
5. How does increasing the sample size affect the standard error according to the "square-root of n" rule?
6. In the coin-toss example, why does observing 10 heads in a stadium of 20,000 people not indicate special skill?
