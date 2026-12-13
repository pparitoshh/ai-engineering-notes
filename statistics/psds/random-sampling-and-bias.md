---
subject: statistics
topic: sampling
subtopics: ['random-sampling-and-bias']
sources:
  - title: Practical Statistics for Data Scientists (2nd ed)
    detail: PSDS 2nd ed ch.2 (+ personal notes 2026-12-13)
updated: 2026-12-13
---

# ML Notes: random-sampling-and-bias — Population vs. Sample; Random Sampling; Sample Bias; Selection Bias; Regression to the Mean

**Last Updated**: 2026-12-13
**Folder**: `statistics/psds`

---

## 1. Core Concept

A population is the full set you want to learn about; a sample is the subset you actually observe. Random sampling gives every available member of the population an equal chance of being chosen at each draw; the result is a simple random sample, which is what makes it a fair stand-in for the population. When the way a sample was selected is systematically related to the outcome, the sample is biased and no amount of extra data fixes it. The 1936 Literary Digest poll is the standard warning: it was huge and wrong. Selection bias is the broader danger in data science: choosing data, models or time windows after the fact produces patterns that do not replicate, and extreme results tend to regress toward the average on the next measurement.

Cross-reference: the distribution of a sample statistic across repeated samples is covered in `sampling-distribution.md`; the standard error in `standard-error.md`.

---

## 2. Mental Model Comparison

| Population | Sample |
|---|---|
| Full set of interest, size N | Subset actually observed, size n |
| Parameters (mu, sigma, p) | Statistics (x-bar, s, p-hat) |
| Usually unobservable | Computed from data |
| Target of inference | Basis of inference |

| Random sample | Biased sample |
|---|---|
| Each member has equal chance of selection | Selection depends on characteristics related to the outcome |
| Errors scatter around the true value and cancel out | Errors push the estimate in one direction |
| More data reduces error | More data reduces random error only; the bias stays |

---

## 3. Random Sampling and Data Quality

- **Simple random sample**: the sample that results from random sampling without stratifying the population. Random sampling can be done with replacement (observations are put back after each draw, so they can be reselected) or without replacement (a selected observation is unavailable for later draws).
- **Stratified sampling**: divide the population into strata (homogeneous subgroups with common characteristics) and sample randomly from each stratum.
- **Data quality** often matters more than data quantity. It covers completeness, consistency of format, cleanliness and accuracy of individual points. Statistics adds representativeness on top.
- ⚠️ Random sampling is not automatically representative: any single sample can differ from the population by chance. Random sampling is the tool that makes the error unbiased; it does not guarantee a perfect match.

---

## 4. Sample Bias: Literary Digest vs. Gallup (1936)

- **Literary Digest**: polled its subscriber base plus lists of car and telephone owners, over 10 million people. It predicted a landslide for Alf Landon over Franklin Roosevelt. The sample over-represented higher socioeconomic status, so the sample was systematically different from the electorate.
- **Gallup**: biweekly polls of 2,000 people chosen by scientific methods to be representative of the US voting electorate. It correctly predicted a Roosevelt victory.
- ⚠️ Sample bias is a property of the selection process, not the sample size. The term "nonrandom" matters: almost no sample, random or not, is exactly representative. Bias is the meaningful difference that persists in the same selection process.
- Random sampling is hard in practice. Defining the accessible population correctly is the first step, and representative methods are labour-intensive.

---

## 5. Self-Selection and Selection Bias

- **Self-selection bias**: people choose to take part. Restaurant reviews on Yelp are not random: reviewers may have had unusually good or bad experiences, or may simply be a different type of person from non-reviewers. Such samples can still be useful for comparing one establishment to a similar one, since the same self-selection may apply to both.
- **Selection bias** in general means selecting data, consciously or not, in a way that produces a misleading conclusion. Forms include data snooping (extensive hunting through data for something interesting), cherry-picked time windows, and stopping an experiment when results look interesting.
- **Vast search effect**: repeated modeling on large data with many predictors will always find something. Coin-toss illustration: one person throwing 10 heads in a row has probability about 1 in 1,000 (the book's rounded figure; exactly 1 in 1,024). Among 20,000 people in a stadium, the chance that someone throws 10 heads is more than 99%. Picking that person afterwards shows luck, not talent.
- ⚠️ Guard against it with holdout sets (validate on data the search never touched) and target shuffling (a permutation test that checks whether a predictive association survives random relabelling).

---

## 6. Regression to the Mean

- Extreme observations tend to be followed by more central ones. The effect comes from a mix of skill and luck: the extreme performer usually has both, and only the skill persists.
- Example: the "rookie of the year" who declines in year two. Selecting the best first-year performance selects for skill plus good luck; the skill stays, the luck does not, so performance regresses.
- Identified by Francis Galton in 1886.
- ⚠️ Assigning special meaning to an extreme value and acting on it is a form of selection bias. Expect the next measurement to be closer to the average before attributing a change to your intervention.

---

## 7. Worked Example: Selecting the Best Performer

Suppose 20,000 rookies each play one season, and the league names the top scorer "rookie of the year".

1. Scores combine skill and luck. The top scorer is probably both skilled and lucky.
2. In year two, the same player plays again. Skill is unchanged; luck is re-drawn.
3. The player's year-two score is expected to fall toward the average, even if skill never changed.
4. Reading the drop as "the award caused a slump" (or the reverse) is selection bias: the sample was chosen by its extreme first-year value.

---

## 8. Self-Check Questions

1. What distinguishes a simple random sample from a stratified sample, and when would you stratify?
2. Why did the Literary Digest poll of 1936 fail despite polling over 10 million people? Use the terms "sample bias" and "representativeness" in your answer.
3. Why does a random sample not guarantee that the sample exactly matches the population?
4. Explain the vast search effect using the 20,000-person coin-toss example. What two safeguards does the book recommend?
5. What is regression to the mean? Why does selecting the best first-year rookie produce a decline in year two even if nothing changed in the player's skill?
6. Give one example of self-selection bias and explain why the Yelp-review sample is not random.
