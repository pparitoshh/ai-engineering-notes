# A/B Testing — 12 Interview Scripts + Rigor Q&A (memorization set)

## Purpose
Word-for-word scripts to compress each concept into a single spoken answer, plus the likely follow-up questions with model answers. The stutter happens at sentence one, so sentence one is scripted. Each script should feel like a compression of a concept you now own — if one doesn't, go back to its StatQuest video first.

## The 12 Scripts (say each 10× out loud when first learned, then 2×/day)

- **p-value** — "The probability of seeing a result at least this extreme, assuming the null hypothesis is true. It is NOT the probability the null is true — that's the classic misreading."
- **Confidence interval** — "A range built so that if we repeated the experiment many times, 95% of such intervals would contain the true value. A statement about the procedure, not this one interval."
- **Significance level α** — "The false-positive rate we accept in advance — how often we'd wrongly reject a true null. Convention is 5%."
- **Power** — "The probability of detecting an effect of a given size if it's really there. 80% power means a real effect of our MDE gets caught four times out of five."
- **Type I vs Type II** — "Type I is a false alarm — shipping something that does nothing. Type II is a miss — killing something that worked. α controls the first, power the second."
- **Null hypothesis** — "The default claim of no effect. We never prove it — we only fail to reject it."
- **Standard error** — "How much a sample statistic would bounce if we re-sampled. Shrinks with √n — which is why halving noise costs 4× the traffic."
- **CLT** — "Averages of enough independent samples are approximately normal, whatever the underlying distribution. It's why t-tests work on skewed metrics like revenue."
- **t-test** — "Compares two group means relative to the noise. Big difference, low noise, enough samples — significant."
- **MDE** — "The smallest effect worth detecting, chosen BEFORE the test. It drives sample size: smaller MDE, more traffic."
- **Peeking** — "Checking results early and stopping at significance. Each look is another chance at a false positive — daily peeking pushes the real error rate from 5% toward 20%."
- **SRM** — "Traffic split doesn't match design — 52/48 when you expected 50/50. Randomization or logging is broken and results can't be trusted. Chi-squared test, checked before reading any metric."

## Statistical Rigor — likely questions + model answers (read on Day 4, after learning)

**Q: Your A/B test came back flat. What do you do?**

> "Before concluding no effect, I run a diagnostic sequence. First, Sample ratio mismatch SRM — chi-squared on the traffic split; if it fails, the test is invalid, stop. Second, was it powered — if our MDE needed 2 weeks and we ran 1, a flat read means nothing. Third, novelty and segments — an effect can hide in aggregation; new vs returning customers may move opposite directions. Fourth, metric definition — are we measuring where the treatment could plausibly act? Only after those pass do I accept 'no detectable effect' — and even then it's 'no effect above our MDE,' not 'no effect.'"

**Q: What causes SRM?**

> "Broken randomization — bad hash bucketing; treatment-side effects — redirects that drop slow connections; trigger conditions influenced by the experiment itself; and logging differences between arms. DoorDash had a case where a bug fix made low-intent users drop out of one arm disproportionately — phantom win. Roughly 6% of experiments show SRM even at strict thresholds, so it's checked automatically, not on suspicion."

**Q: Why can't you peek?**

> Script #11 (Peeking), then: "Fixes: pre-register sample size and end date; sequential testing with adjusted thresholds if early stopping is a business need; or Bayesian monitoring. What's not allowed is deciding to stop *because* it crossed the line today."

**Q: You're running 10 experiments at once. Problem?**

> "At α=0.05 each, the chance of at least one false positive is 1−0.95¹⁰ ≈ 40%. Fix: Bonferroni if few tests, Benjamini-Hochberg FDR control if many — or accept the risk consciously for low-stakes tests."

**Q: When can't you run an A/B test, and what then?**

> "Interference — treatment leaks into control (marketplace supply, pricing); no fair randomization unit; or platform-wide launches. Then quasi-experiments: **diff-in-diff** — compare change over time in treated vs untreated markets, assumes parallel trends; **switchback** — randomize time windows × geography instead of users, standard for delivery marketplaces exactly because rider supply is shared, DoorDash publishes on this; **regression discontinuity** — exploit a threshold rule; **synthetic control** — weighted combination of untreated markets as counterfactual for one treated market."

**Q: Simpson's paradox?**

> "A trend that appears in aggregate reverses within every subgroup, because group sizes differ across a confounder. Classic risk when comparing across markets with different mix. Defense: pre-specify segments and check the direction holds within them."

## Your story to rehearse (Day 2)

Static-menu control vs personalized Rules Ranker variant. Be ready for: unit of randomization (customer), what SRM would have looked like, how long it ran and why, why top-15 selection rate was the metric and what it proxies (AOR). Weak spots to answer honestly: was power computed in advance? Who owned the test analysis?

## Read

- Top 30 A/B Testing Interview Questions — DataInterview
- A/B chapter w/ SRM — Product DS Interview book
- Statistics Q&A — Let's Data Science
- DoorDash — switchback experiment rigor
- Emma Ding — 7 A/B Q&A
