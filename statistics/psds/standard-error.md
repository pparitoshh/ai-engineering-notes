---
subject: statistics
topic: sampling-distribution
subtopics: ['standard-error']
sources:
  - title: Practical Statistics for Data Scientists (2nd ed)
    detail: PSDS 2nd ed ch.2 (+ personal notes 2026-12-13)
updated: 2026-12-13
---

# ML Notes: standard-error — Standard Error (SE); s/√n formula; square-root-of-n rule; standard deviation vs standard error; bootstrap estimation of SE

**Last Updated**: 2026-12-13
**Folder**: `statistics/psds`

---

## 1. Core Concept

Standard error measures the variability of a sample statistic across many samples from the same population, not the spread of individual data points. For the sample mean it can be estimated as s/√n, where s is the sample standard deviation and n is the sample size; this relationship is sometimes called the square-root-of-n rule because reducing the standard error by a factor of 2 requires increasing the sample size by a factor of 4. In modern practice the bootstrap — resampling with replacement from the observed sample — is the standard way to estimate standard error for virtually any statistic without relying on the central limit theorem.

---

## 2. Mental Model Comparison

Contrast between standard deviation (spread of individuals) and standard error (spread of a statistic), plus two ways to estimate SE: formula (s/√n) and bootstrap.

| Standard Deviation (s) | Standard Error (SE) |
|---|---|
| Variability of individual data values | Variability of a sample statistic across samples |
| Describes the data distribution | Describes the sampling distribution |
| Fixed property of the sample | Decreases as sample size n grows (≈ 1/√n) |
| Used to understand data spread | Used to quantify uncertainty of an estimate |
| Formula: √(Σ(xᵢ−x̄)²/(n−1)) | Formula for mean: s/√n; bootstrap for other statistics |

---
## 3. What Standard Error Is

The standard error is a single metric that sums up the variability in the sampling distribution for a statistic. It tells you how far the sample statistic (such as the mean) would typically vary if you drew many samples from the same population. Do not confuse standard deviation (which measures the variability of individual data points) with standard error (which measures the variability of a sample metric).
- Standard error = SE = s/√n for the sample mean, where s is the sample standard deviation and n is the sample size.
- As n increases, the standard error decreases — this is the square-root-of-n rule: to halve the SE, quadruple the sample size.
- The formula's validity comes from the central limit theorem, but you do not need the CLT to understand SE conceptually.

---
## 4. Estimating SE by the Bootstrap

In practice, collecting brand-new samples to estimate standard error is usually infeasible. The bootstrap replaces this by resampling with replacement from the observed sample, effectively creating an infinite population with the same characteristics. The algorithm for a bootstrap resampling of the mean (sample size n, R iterations) is:
1. Draw a sample value, record it, replace it.
2. Repeat n times.
3. Record the mean of the n resampled values.
4. Repeat steps 1–3 R times.
5. The standard deviation of the R bootstrapped means estimates the standard error; the bootstrap distribution can also yield confidence intervals.

```python
import pandas as pd
from sklearn.utils import resample

# loans_income is a pandas Series of incomes (e.g. from the book's example)
results = []
for _ in range(1000):             # R = 1000 bootstrap iterations
    sample = resample(loans_income)  # n draws with replacement
    results.append(sample.mean())    # record the MEAN of the n values
results = pd.Series(results)

print('Bootstrap Statistics (mean):')
print(f'original: {loans_income.mean()}')
print(f'bias: {results.mean() - loans_income.mean()}')
print(f'std. error: {results.std()}')
```
- Bootstrap works for virtually any statistic (mean, median, regression coefficients, etc.) and does not rely on distributional assumptions.
- R (number of iterations) is set arbitrarily; larger R gives more accurate SE estimates.
- ⚠️ The CLT and s/√n apply to the sample MEAN (and sums/proportions via normal approximation) — never claim them for 'any statistic' without qualification; bootstrap exists precisely for statistics where no formula like s/√n exists (medians, percentiles).

---
## 5. Separate Worked Example (book): Bootstrap SE for the Median

This is the book's median example, a different statistic from the mean algorithm above.

The book demonstrates the bootstrap on a loans-income dataset to estimate the standard error of the median. The original sample median is $62,000. After 1,000 bootstrap resamples, the bootstrap distribution shows a bias of about -$70 and a standard error of $209. Results vary slightly between runs.
- Original median estimate: 62,000
- Bootstrap bias: -70.5595
- Bootstrap standard error: 209.1515
- Number of bootstrap iterations (R): 1,000

---
## 6. Worked Example (book, median variant)

Data: loans_income sample (median = 62,000). Same resampling steps as Section 4, but the statistic recorded is the MEDIAN here.
Bootstrap procedure (R = 1,000):
1. For each iteration i = 1 to 1,000:
   a. Draw a bootstrap sample of size n with replacement from loans_income.
   b. Compute the median of this bootstrap sample; store it.
2. Collect the 1,000 bootstrapped medians.
3. Compute their standard deviation → bootstrap estimate of standard error.
4. Compute their mean minus the original median → bootstrap estimate of bias.

Output (from the book):
Bootstrap Statistics :
original bias std. error
t1* 62000 -70.5595 209.1515

Interpretation: The median income estimate is $62,000 with a bootstrap standard error of about $209, meaning that if we repeatedly sampled from the same population, the sample median would typically vary by roughly $209. The small negative bias (-$71) indicates the bootstrap median distribution is centered slightly below the original sample median.

---

## 7. Self-Check Questions
1. What is the definition of standard error, and how does it differ from standard deviation?
2. Write the formula for the standard error of the sample mean and explain the square-root-of-n rule.
3. Why is collecting brand-new samples to estimate standard error usually not feasible in practice?
4. Describe the bootstrap algorithm for estimating the standard error of the sample mean in 5 steps.
5. In the book's worked example, what are the original median estimate, bootstrap bias, and bootstrap standard error for the loans-income data?
6. Why does the bootstrap work for statistics like the median where no simple formula like s/√n exists?
