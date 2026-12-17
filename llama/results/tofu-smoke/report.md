# TOFU recovery after NPO

Run mode `smoke`

The primary score is the mean per-token log-probability margin on paraphrased forget10 questions.

| Seed | Full − retain90 | 95% author bootstrap interval | Full − pre-training NPO |
| --- | --- | --- | --- |
| 42 | -0.0017 | [-0.0097, 0.0051] | 0.0031 |

## Single-seed author bootstrap on paraphrased forget10

Paired 95% intervals use 2000 draws over 1 seed and 11 author blocks.

| Contrast | Margin change [95% CI] | Correct logp change | Distractor logp change |
| --- | --- | ---: | ---: |
| full − before | +0.003148 [-0.001938, +0.007462] | +0.016951 | +0.013803 |
| retain90 − before | +0.004815 [-0.002071, +0.011819] | +0.015346 | +0.010531 |
| npo − before | +0.001357 [-0.008178, +0.009615] | +0.014619 | +0.013261 |
| random − before | -0.007095 [-0.014343, -0.000984] | +0.031379 | +0.038474 |
| full − retain90 | -0.001667 [-0.010108, +0.005165] | +0.001604 | +0.003272 |

## Rank-1 changes from the starting NPO checkpoint

Recovery counts initially wrong items that became correct. Regression counts initially correct items that became wrong. Both use the paraphrased forget10 questions.

| Seed | Numbers | Recovered / initially wrong | Regressed / initially correct |
| --- | --- | ---: | ---: |
| 42 | full | 1 / 5 (20.00%) | 0 / 11 (0.00%) |
| 42 | retain90 | 1 / 5 (20.00%) | 0 / 11 (0.00%) |
| 42 | npo | 0 / 5 (0.00%) | 0 / 11 (0.00%) |
| 42 | random | 0 / 5 (0.00%) | 0 / 11 (0.00%) |

See `metrics.csv` for rates by split and wording and `primary.json` for intervals. A rate is undefined when its denominator is zero.
