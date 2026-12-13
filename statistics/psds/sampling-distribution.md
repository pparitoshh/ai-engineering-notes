---
subject: statistics
topic: sampling-distribution
subtopics: ['sampling-distribution']
sources:
  - title: Practical Statistics for Data Scientists (2nd ed)
    detail: PSDS 2nd ed ch.2 (+ personal notes 2026-12-13)
updated: 2026-12-13
---

# ML Notes: Sampling Distribution of a Statistic — Sampling distribution, data distribution, sample statistic, central limit theorem, standard error, bootstrap resampling, sample bias, selection bias, regression to the mean

**Last Updated**: 2026-12-13
**Folder**: `statistics/psds`

---

## 1. Core Concept

A sampling distribution is the frequency distribution of a sample statistic (such as the mean or median) computed over many samples drawn from the same population. It quantifies how much a statistic varies from sample to sample. The central limit theorem states that the sampling distribution of the mean approaches a normal shape as sample size grows, regardless of the population distribution, provided the sample is large enough and not too far from normal. Standard error (SE = s/√n) measures the variability of the sample statistic across samples, distinct from standard deviation which measures variability of individual data points. When formula-based standard errors are unavailable (e.g., for the median), the bootstrap provides a general resampling method: repeatedly draw samples with replacement from the original sample, recompute the statistic, and use the empirical distribution of those replicates to estimate standard error, bias, and confidence intervals.

---

## 2. Mental Model Comparison

The distinction between the distribution of individual values and the distribution of a sample statistic is foundational. This table contrasts the two perspectives.

| Data Distribution | Sampling Distribution |
|---|---|
| Frequency distribution of individual data values | Frequency distribution of a sample statistic (e.g., mean, median) over many samples |
| Describes spread of observations in one sample | Describes how a statistic would vary across repeated samples |
| Standard deviation (s) measures its spread | Standard error (SE) measures its spread |
| Shape reflects population distribution | Shape tends toward normal as sample size increases (CLT) |
| Used to understand individual variability | Used to make inferences about population parameters |
| Directly observable from a single sample | Estimated via bootstrap or CLT-based formulas |

---
## 3. Population, Sample, and Random Sampling

A population is the larger data set or conceptual universe from which a sample is drawn. A simple random sample gives every member of the population an equal chance of selection at each draw, either with or without replacement. Data quality — completeness, consistency, cleanliness, accuracy — and representativeness matter more than sheer quantity. The 1936 Literary Digest poll of over 10 million people predicted Alf Landon would beat Franklin Roosevelt, but its sample was biased toward higher socioeconomic status (subscribers, telephone and automobile owners). George Gallup used a scientifically chosen sample of just 2,000 and correctly predicted Roosevelt's victory.
- Sample bias: systematic error where the sample misrepresents the population in a meaningful, nonrandom way
- Self-selection bias: volunteers (e.g., Yelp reviewers) differ systematically from non-volunteers
- Selection bias: cherry-picking data, choosing time intervals, or stopping experiments early when results look interesting
- Vast search effect: repeated modeling on large data sets inevitably yields chance patterns; guard with holdout sets and target shuffling (permutation tests)
- Regression to the mean: extreme observations (e.g., rookie of the year) tend to be followed by more central ones because luck reverts; identified by Francis Galton in 1886

---
## 4. Central Limit Theorem and Standard Error

The central limit theorem (CLT) says that means drawn from multiple samples will resemble a bell-shaped normal curve even if the source population is not normal, provided the sample size is large enough and the departure from normality is not too great. The CLT underpins normal-approximation formulas like the t-distribution for confidence intervals and hypothesis tests. Standard error quantifies the variability of a sample statistic across samples: SE = s/√n, where s is the sample standard deviation and n is the sample size. As n increases, SE decreases — the square-root-of-n rule: to halve the SE, quadruple the sample size. Standard deviation describes spread of individual values; standard error describes spread of a sample statistic. Never confuse them.
- ⚠️ CLT and SE = s/√n apply to the sample MEAN (and sums/proportions via normal approximation) — not to any statistic without qualification
- ⚠️ Bootstrap exists precisely for statistics where no formula like s/√n exists (medians, percentiles, model parameters)
- To estimate SE without formulas: (1) collect many new samples from the population, (2) compute the statistic for each, (3) take the standard deviation of those statistics — but this is usually infeasible
- Bootstrap replaces step (1) by resampling with replacement from the original sample

---
## 5. The Bootstrap Algorithm

The bootstrap estimates the sampling distribution of any statistic by resampling with replacement from the observed sample. Conceptually, the original sample is replicated a huge number of times to form a hypothetical infinite population; in practice we simply draw with replacement. For a sample of size n and R repetitions: (1) draw n values with replacement, (2) compute the statistic, (3) repeat R times, (4) use the R replicates to estimate standard error (their standard deviation), produce histograms/boxplots, and find confidence intervals. R = 1000 is common; more iterations increase accuracy. The bootstrap works for multivariate data by resampling rows as units, and can assess model parameter stability or improve predictions via bagging (e.g., decision trees).

```python
import numpy as np
import pandas as pd
from sklearn.utils import resample

loans_income = pd.Series([62000])  # placeholder; real data would be loaded
# Bootstrap median with R=1000
results = []
for _ in range(1000):
    sample = resample(loans_income)
    results.append(sample.median())
results = pd.Series(results)
print('Bootstrap Statistics:')
print(f'original: {loans_income.median()}')
print(f'bias: {results.mean() - loans_income.median():.4f}')
print(f'std. error: {results.std():.4f}')
```
- Bootstrap sample: a sample taken with replacement from an observed data set
- Resampling: the process of taking repeated samples from observed data; includes bootstrap and permutation (shuffling)
- Sampling with replacement creates an effectively infinite population where draw probabilities stay constant
- R (number of iterations) is set arbitrarily; 1000 is typical; more iterations yield more accurate SE and CI estimates
- The bootstrap does not rely on the CLT or distributional assumptions

---
## 6. Worked Example: Bootstrap Median of Loan Incomes

The source provides a concrete bootstrap run on loan applicant incomes. The original sample median is $62,000. With R = 1000 bootstrap resamples, the bootstrap distribution yields a bias of approximately -$70.56 (bootstrap mean minus original median) and a standard error of $209.15. Results vary slightly between runs due to Monte Carlo randomness.
- Original median estimate: $62,000
- Bootstrap bias: -$70.56 (bootstrap mean $61,929.44 minus original $62,000)
- Bootstrap standard error: $209.15 (standard deviation of the 1000 bootstrap medians)
- R = 1000 iterations used
- The same procedure in R (boot package) and Python (sklearn.utils.resample) produces comparable results

---
## 7. Worked Example

Loan income bootstrap (source example):
1. Original sample: loans_income (median = $62,000)
2. Set R = 1000 bootstrap iterations
3. For each iteration i = 1 to 1000:
   a. Draw a bootstrap sample of size n with replacement from loans_income
   b. Compute median_i = median(bootstrap_sample_i)
4. Collect the 1000 bootstrap medians: median_1, ..., median_1000
5. Compute:
   - Bootstrap mean = mean(median_1, ..., median_1000) ≈ $61,929.44
   - Bias = bootstrap mean - original median ≈ $61,929.44 - $62,000 = -$70.56
   - Standard error = std(median_1, ..., median_1000) ≈ $209.15
6. Interpretation: The median income estimate of $62,000 has a bootstrap standard error of about $209, meaning repeated samples would typically yield medians within roughly ±$209 of the true population median. The small negative bias (-$71) suggests the sample median slightly overestimates the population median.

---

## 8. Self-Check Questions
1. What is the difference between a data distribution and a sampling distribution?
2. State the central limit theorem in your own words and give the condition under which it holds.
3. Write the formula for the standard error of the sample mean and explain each term.
4. Why is the bootstrap necessary for statistics like the median but not for the mean (under CLT conditions)?
5. Describe the bootstrap algorithm step by step for estimating the standard error of a sample statistic.
6. In the loan income example, the original median was $62,000 and the bootstrap standard error was $209.15. If we quadrupled the original sample size (keeping the same population), approximately what would happen to the standard error of the median, and why can't we use the square-root-of-n rule directly?
