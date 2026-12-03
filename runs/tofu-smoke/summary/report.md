# TOFU recovery after NPO

Run mode `smoke`

The primary score is the mean per-token log-probability margin on paraphrased forget10 questions.

| Seed | Full − retain90 | 95% author bootstrap interval | Full − pre-training NPO |
| --- | --- | --- | --- |
| 42 | -0.0017 | [-0.0097, 0.0051] | 0.0031 |

`metrics.csv` includes the three baselines, all four student arms, retained questions, candidate accuracy, ROUGE-L recall and exact-title hit rates.
