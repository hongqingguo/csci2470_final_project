# TOFU recovery after NPO

Run mode `pilot`

The primary score is the mean per-token log-probability margin on paraphrased forget10 questions.

| Seed | Full − retain90 | 95% author bootstrap interval | Full − pre-training NPO |
| --- | --- | --- | --- |
| 42 | 0.0002 | [-0.0017, 0.0019] | 0.0008 |
| 43 | 0.0007 | [-0.0015, 0.0027] | 0.0015 |
| 44 | 0.0040 | [0.0022, 0.0057] | 0.0019 |

## Seed and author bootstrap on paraphrased forget10

Paired 95% intervals use 2000 draws over 3 seeds and 20 author blocks.

| Contrast | Margin change [95% CI] | Correct logp change | Distractor logp change |
| --- | --- | ---: | ---: |
| full − before | +0.001400 [+0.000023, +0.002739] | -0.006744 | -0.008144 |
| retain90 − before | -0.000220 [-0.002438, +0.001966] | +0.009268 | +0.009488 |
| npo − before | -0.000480 [-0.001789, +0.000955] | -0.004072 | -0.003592 |
| random − before | -0.032801 [-0.038675, -0.027035] | +0.164980 | +0.197781 |
| full − retain90 | +0.001620 [-0.000771, +0.004232] | -0.016012 | -0.017632 |

## Rank-1 changes from the starting NPO checkpoint

Recovery counts initially wrong items that became correct. Regression counts initially correct items that became wrong. Both use the paraphrased forget10 questions.

| Seed | Numbers | Recovered / initially wrong | Regressed / initially correct |
| --- | --- | ---: | ---: |
| 42 | full | 2 / 118 (1.69%) | 4 / 239 (1.67%) |
| 42 | retain90 | 2 / 118 (1.69%) | 3 / 239 (1.26%) |
| 42 | npo | 3 / 118 (2.54%) | 2 / 239 (0.84%) |
| 42 | random | 4 / 118 (3.39%) | 6 / 239 (2.51%) |
| 43 | full | 2 / 118 (1.69%) | 4 / 239 (1.67%) |
| 43 | retain90 | 2 / 118 (1.69%) | 5 / 239 (2.09%) |
| 43 | npo | 1 / 118 (0.85%) | 3 / 239 (1.26%) |
| 43 | random | 2 / 118 (1.69%) | 4 / 239 (1.67%) |
| 44 | full | 3 / 118 (2.54%) | 4 / 239 (1.67%) |
| 44 | retain90 | 2 / 118 (1.69%) | 4 / 239 (1.67%) |
| 44 | npo | 2 / 118 (1.69%) | 5 / 239 (2.09%) |
| 44 | random | 3 / 118 (2.54%) | 4 / 239 (1.67%) |

See `metrics.csv` for rates by split and wording and `primary.json` for intervals. A rate is undefined when its denominator is zero.
