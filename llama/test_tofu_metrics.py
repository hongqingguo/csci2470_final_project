"""CPU-only regression tests for the paired TOFU summaries."""

import unittest

from tofu_benchmark import joint_bootstrap, paired_margin, recovery_metrics


def record(index, margin, author="A", distractors=(-3.0, -3.0)):
    correct = sum(distractors) / len(distractors) + margin
    return {
        "id": str(index), "question": f"Q{index}", "wording": "paraphrased", "author_block": author,
        "correct_logp_per_token": correct, "distractor_logp_per_token": list(distractors),
        "margin": margin, "rank1": int(correct > max(distractors)),
        "rougeL_recall": 0.0, "exact_title_hit": None,
    }


class RecoveryMetricsTests(unittest.TestCase):
    def setUp(self):
        self.before = [record(1, -1), record(2, 1), record(3, 1, "B")]
        self.after = [record(3, 1, "B"), record(1, 1), record(2, -1)]

    def test_transitions_match_ids_even_when_order_changes(self):
        result = recovery_metrics(self.after, self.before)
        self.assertEqual((result["initially_wrong"], result["initially_correct"]), (1, 2))
        self.assertEqual((result["recovered"], result["regressed"]), (1, 1))
        self.assertEqual((result["recovery_rate"], result["regression_rate"]), (1, 0.5))

    def test_logps_weight_each_question_equally(self):
        rows = [record(1, 0.5, distractors=(-2, -4)), record(2, 1, distractors=(-1, -2, -3))]
        result = recovery_metrics(rows)
        self.assertEqual(result["incorrect_logp"], -2.5)
        self.assertEqual(result["correct_logp"], -1.75)
        self.assertEqual(result["correct_logp"] - result["incorrect_logp"], result["margin"])
        self.assertIsNone(result["recovery_rate"])

    def test_undefined_denominators(self):
        for margin, key in [(1, "recovery_rate"), (-1, "regression_rate")]:
            rows = [record(1, margin)]
            self.assertIsNone(recovery_metrics(rows, rows)[key])
            result = joint_bootstrap(rows, {42: {"full": rows, "retain90": rows}}, draws=50)
            self.assertEqual(result["method"], "author_only")
            self.assertEqual(result["contrasts"]["full_minus_before"][key],
                             {"estimate": None, "valid_draws": 0, "ci95": None})

    def test_rejects_unpaired_inputs(self):
        for bad in [self.after[:-1], self.after + self.after,
                    [dict(row, author_block="C") for row in self.after],
                    [dict(row, question="changed") for row in self.after]]:
            with self.assertRaises(ValueError):
                recovery_metrics(bad, self.before)
            with self.assertRaises(ValueError):
                joint_bootstrap(self.before, {42: {"full": bad, "retain90": self.before}}, draws=5)

    def test_bootstrap_resamples_seeds_and_keeps_arms_paired(self):
        by_seed = {}
        for seed, value in [(42, -1), (43, 1)]:
            rows = [record(1, value), record(2, value), record(3, value, "B")]
            by_seed[seed] = {"full": rows, "retain90": list(reversed(rows))}
        result = joint_bootstrap(self.before, by_seed, draws=500)
        self.assertEqual(result, joint_bootstrap(self.before, by_seed, draws=500))
        self.assertEqual(result["contrasts"]["full_minus_retain90"]["margin"]["ci95"], [0, 0])
        full = result["contrasts"]["full_minus_before"]
        self.assertAlmostEqual(full["margin"]["estimate"], -1 / 3)
        self.assertEqual(full["margin"]["ci95"], [-2, 1])
        self.assertLess(full["recovery_rate"]["valid_draws"], 500)

    def test_author_draw_is_shared_across_seeds(self):
        base = [record(1, 0), record(2, 0), record(3, 0, "B")]
        by_seed = {
            s: {"full": [record(1, v), record(2, v), record(3, -v, "B")], "retain90": base}
            for s, v in [(42, 1), (43, 1)]
        }
        result = joint_bootstrap(base, by_seed, draws=500)
        delta = result["contrasts"]["full_minus_retain90"]["margin"]
        self.assertAlmostEqual(delta["estimate"], 1 / 3)
        self.assertEqual(delta["ci95"], [-1, 1])
        self.assertAlmostEqual(paired_margin(by_seed[42]["full"], base)["delta"], delta["estimate"])


if __name__ == "__main__":
    unittest.main()
