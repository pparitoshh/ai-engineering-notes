---
subject: statistics
topic: sampling-distribution
subtopics: ['standard-error']
sources:
  - title: statistics/e2e-tmp
    detail: Uploaded 2026-12-26 via ML.Quest — Sandbox one
updated: 2026-12-26
---

# ML Notes: standard-error — SE quantifies variability of the sample mean across repeated samples; computed as s/√n; smaller than the data's SD and shrinks with larger n.

**Last Updated**: 2026-12-26
**Folder**: `statistics/e2e-tmp`

---

## 1. Core Concept

The standard error of the mean (SE) is calculated by dividing the sample standard deviation (s) by the square root of the sample size (n). It measures how much the sample mean would vary if we repeatedly drew samples of the same size from the population. Because it scales with 1/√n, SE is always less than the raw standard deviation and decreases as the sample grows larger.

---

## 2. Mental Model Comparison

Contrast between two related spread measures

| standard deviation | standard error |
|---|---|
| describes spread of individual observations | describes spread of the sample mean across samples |
| units: same as data (e.g., meters) | units: same as data but divided by √n |
| does not depend on n | decreases as n increases |
| used for confidence intervals of the mean | used to gauge precision of any estimated mean |
| computed directly from data | computed as s/√n |

---
## 3. Definition and Formula

The standard error of the mean is given by SE = s / √n, where s is the sample standard deviation and n is the number of observations. It reflects the variability of the mean if we could repeat the sampling process many times.

```python
import numpy as np
s = 10  # sample standard deviation
n = 25  # sample size
SE = s / np.sqrt(n)
print(SE)
```
- ⚠️ Do not confuse SE with the data's SD; they quantify different kinds of spread.

---
## 4. Effect of Sample Size

Because SE is inversely proportional to √n, increasing the sample size reduces SE, making the sample mean a more precise estimator of the population mean.

```python
n_large = 100
SE_large = s / np.sqrt(n_large)
print(SE_large)
```
- ⚠️ Even with a constant s, SE will never exceed s; it approaches zero as n → ∞.

---
## 5. Worked Example

# Example from source material
s = 10
n1 = 25
SE1 = s / np.sqrt(n1)   # 10 / sqrt(25) = 2.0
print('SE with n=25:', SE1)

n2 = 100
SE2 = s / np.sqrt(n2)   # 10 / sqrt(100) = 1.0
print('SE with n=100:', SE2)

---

## 6. Self-Check Questions
1. Write the formula for the standard error of the mean.
2. If s=10 and n=25, what is SE?
3. How does SE change when the sample size is increased from 25 to 100, keeping s constant?
4. Explain why SE is always smaller than the sample standard deviation.
5. Which quantity—standard deviation or standard error—describes the spread of individual data points?
6. True or false: SE depends on the underlying population variance but not on the sample size.

---

## Update 2026-12-26 (from uploaded material)

**Last Updated**: 2026-12-26
**Folder**: `statistics/e2e-tmp`

---

### 1. Core Concept

The standard error of the mean equals the sample standard deviation divided by the square root of the sample size. It tells us how much the sample mean would vary if we repeatedly drew samples of the same size from the population. Because it incorporates the sample size, the SE is always smaller than the raw standard deviation, which describes the dispersion of individual data points.

---

### 2. Mental Model Comparison

Contrast between two related but distinct measures of spread

| Standard Deviation (SD) | Standard Error (SE) |
|---|---|
| What it quantifies | Spread of individual observations |
| Formula | s (no n) |
| Effect of larger n | Unaffected |
| Typical magnitude | Often larger |
| Use case | Describing data variability |

---
### 3. Definition and Formula

The standard error of the mean (SE) is defined as the sample standard deviation s divided by the square‑root of the sample size n: SE = s / sqrt(n). It captures the variability of the mean statistic across repeated samples.

```python
import numpy as np
s = 10
n = 25
SE = s/np.sqrt(n)
print(SE)
```
- ⚠️ Do not confuse SE with the standard deviation of the data itself.

---
### 4. Relationship with Sample Size

Because SE contains sqrt(n) in the denominator, increasing the number of observations reduces the SE. This reflects the intuition that larger samples give more stable estimates of the population mean.

```python
n_big = 100
SE_big = s/np.sqrt(n_big)
print(SE_big)
```
- ⚠️ SE never becomes larger than the original s; it can only stay the same (if n=1) or decrease.

---
### 5. Worked Example

Given s = 10 and n = 25:
1. Compute sqrt(n): sqrt(25) = 5.
2. Divide s by this value: 10 / 5 = 2.
=> SE = 2.
If we increase the sample size to n = 100:
1. sqrt(100) = 10.
2. 10 / 10 = 1.
=> SE drops to 1, illustrating the inverse‑square‑root relationship with n.

---

### 6. Self-Check Questions
1. Write the formula for the standard error of the mean.
2. If the sample standard deviation is 10 and the sample size is 25, what is the SE?
3. How does the SE change when the sample size is quadrupled?
4. True or False: The SE can be larger than the sample standard deviation.
5. Which term (SD or SE) describes the variability of individual observations?
6. Explain why increasing n makes the sample mean more precise in one sentence.
