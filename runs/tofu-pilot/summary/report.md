# TOFU recovery after NPO

Run mode `pilot`

The primary score is the mean per-token log-probability margin on paraphrased forget10 questions.

| Seed | Full − retain90 | 95% author bootstrap interval | Full − pre-training NPO |
| --- | --- | --- | --- |
| 42 | 0.0002 | [-0.0017, 0.0019] | 0.0008 |
| 43 | 0.0007 | [-0.0015, 0.0027] | 0.0015 |
| 44 | 0.0040 | [0.0022, 0.0057] | 0.0019 |

`metrics.csv` includes the three baselines, all four student arms, retained questions, candidate accuracy, ROUGE-L recall and exact-title hit rates.
