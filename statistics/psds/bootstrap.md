---
subject: statistics
topic: sampling-distribution
subtopics: ['bootstrap']
sources:
  - title: Practical Statistics for Data Scientists (2nd ed)
    detail: PSDS 2nd ed ch.2 (+ personal notes 2026-12-13)
updated: 2026-12-13
---

# ML Notes: bootstrap — Bootstrap sample, Resampling, Sampling distribution, Standard error estimation, Bias estimation, Confidence intervals, Sampling with replacement

**Last Updated**: 2026-12-13
**Folder**: `statistics/psds`

---

## 1. Core Concept

The bootstrap estimates the sampling distribution of any statistic by repeatedly resampling with replacement from the observed data. Each bootstrap sample has the same size n as the original sample. The variability of the statistic across many bootstrap resamples approximates its sampling distribution, yielding estimates of standard error, bias, and confidence intervals without relying on the central limit theorem or distributional assumptions.

---

## 2. Mental Model Comparison

The bootstrap replaces the ideal but infeasible process of drawing many new samples from the population with a practical process of drawing many resamples from the single observed sample.

| Ideal (infeasible) | Bootstrap (feasible) |
|---|---|
| Draw many new samples of size n from the population | Draw many resamples of size n from the observed sample with replacement |
| Compute statistic on each new sample | Compute statistic on each resample |
| Distribution of statistics = true sampling distribution | Distribution of statistics ≈ bootstrap estimate of sampling distribution |
| Standard deviation of statistics = true standard error | Standard deviation of bootstrap statistics = bootstrap standard error estimate |
| Requires access to full population | Requires only the single observed sample |
| Works for any statistic with a formula | Works for virtually any statistic (mean, median, model parameters) |

---
## 3. Bootstrap Algorithm

The algorithm for a bootstrap resampling of a statistic (e.g., the mean or median) for a sample of size n is:
1. Draw a sample value, record it, and replace it.
2. Repeat n times to form one bootstrap sample.
3. Compute the statistic for this bootstrap sample.
4. Repeat steps 1–3 R times (e.g., R = 1000).
5. Use the R bootstrap statistics to estimate standard error (their standard deviation), bias (mean of bootstrap statistics minus original statistic), and confidence intervals (percentiles of the bootstrap distribution).

```python
import numpy as np
import pandas as pd
from sklearn.utils import resample

# loans_income would be the observed data vector (e.g., from the book's loan dataset)
# For illustration, we show the structure; the book's example uses loans_income
R = 1000
results = []
for _ in range(R):
    sample = resample(loans_income, replace=True, n_samples=len(loans_income))
    results.append(sample.median())
results = pd.Series(results)
print('Bootstrap Statistics:')
print(f'original: {loans_income.median()}')
print(f'bias: {results.mean() - loans_income.median()}')
print(f'std. error: {results.std()}')
```
- ⚠️ The bootstrap assumes the observed sample is representative of the population; it cannot correct for sampling bias.
- ⚠️ For very small samples, the bootstrap distribution may be unreliable.
- ⚠️ Sampling with replacement is essential: it creates an effectively infinite population where each draw has the same probability, mimicking drawing from the true population.

---
## 4. Standard Error via Bootstrap vs Formula

The standard error formula SE = s/√n applies only to the sample mean (and sums/proportions via normal approximation). The bootstrap provides a standard error estimate for any statistic — medians, percentiles, model coefficients — by computing the standard deviation of the bootstrap statistics. This is the bootstrap's key advantage: it works where no analytic formula exists.
- Standard error = variability of a sample statistic across samples (not variability of individual data points).
- Bootstrap SE = standard deviation of the R bootstrap statistics.
- The square root of n rule (to halve SE, quadruple n) derives from the CLT formula; bootstrap SE reflects the actual variability in the data.

---
## 5. Bias and Confidence Intervals

The bootstrap estimates bias as the difference between the mean of the bootstrap statistics and the original sample statistic. Confidence intervals can be obtained from the percentiles of the bootstrap distribution (e.g., the 2.5th and 97.5th percentiles for a 95% interval).
- Bias = mean(bootstrap statistics) − original statistic.
- Percentile confidence interval: take the α/2 and 1−α/2 quantiles of the bootstrap distribution.
- The book's example reports a bootstrap bias of about −$70 and a standard error of $209 for the median income.

---
## 6. Worked Example

Original sample: loan applicant incomes (size n). The sample median income = $62,000.
Bootstrap procedure (R = 1000):
1. For each of 1000 iterations, draw a bootstrap sample of size n with replacement from the observed incomes.
2. Compute the median of each bootstrap sample.
3. Collect the 1000 bootstrap medians.
Results from the book's example:
- Original median: $62,000
- Mean of bootstrap medians: ≈ $61,929.44 (computed as 62000 + (−70.5595) = 61929.4405)
- Bootstrap bias: −$70.5595 (mean of bootstrap medians minus original median)
- Bootstrap standard error: $209.1515 (standard deviation of the 1000 bootstrap medians)
These values match the book's reported output: original 62000, bias -70.5595, std. error 209.1515.

---

## 7. Self-Check Questions
1. What is a bootstrap sample and how does it differ from a simple random sample from the population?
2. Why does the bootstrap algorithm sample with replacement rather than without replacement?
3. How is the bootstrap estimate of standard error computed from the bootstrap distribution?
4. What does the bootstrap bias estimate represent, and how is it calculated?
5. For which types of statistics is the bootstrap especially valuable compared to the formula SE = s/√n?
6. What are two key assumptions or limitations of the bootstrap method?
