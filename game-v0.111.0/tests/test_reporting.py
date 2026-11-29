import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2rl.reporting import training_progress


class TrainingProgressTest(unittest.TestCase):
    def setUp(self):
        self.record = {
            "version": 165027,
            "total_steps": 6_698_315_939,
            "sps": 79,
            "loss_pi": -0.0121,
            "loss_v": 0.0425,
            "boss_n": [0, 0, 8],
            "boss_wins": [0, 0, 2],
            "nan_skipped": 0,
            "stuck": 0,
            "grpo": {"groups": 2, "rollouts": 8, "zero_variance_groups": 1, "stale_groups": 0},
        }

    def test_grpo_summary_shows_session_progress_and_per_update_results(self):
        line = training_progress(self.record, 6_698_310_938, 6_698_410_938)
        self.assertIn("session decisions 5,001/100,000 (5.0%)", line)
        self.assertIn("policy loss -0.0121", line)
        self.assertIn("GRPO 2 groups / 8 fights (1 with equal rewards)", line)
        self.assertIn("Act 3 practice wins 2/8", line)

    def test_ppo_summary_and_resumed_session_progress(self):
        del self.record["grpo"]
        self.record["boss_n"] = [0, 0, 0]
        line = training_progress(self.record, 6_698_315_000, 6_698_316_000)
        self.assertIn("session decisions 939/1,000 (93.9%)", line)
        self.assertNotIn("GRPO", line)
        self.assertNotIn("practice wins", line)

    def test_problems_are_not_hidden(self):
        self.record["nan_skipped"] = 2
        self.record["stuck"] = 1
        self.record["anchor_kl"] = 0.0123
        self.record["grpo"]["stale_groups"] = 3
        line = training_progress(self.record, self.record["total_steps"] - 101, self.record["total_steps"] - 1)
        self.assertIn("(100.0%)", line)
        self.assertIn("stale groups 3", line)
        self.assertIn("reference KL 0.0123", line)
        self.assertIn("WARNING: 2 non-finite gradient batches skipped", line)
        self.assertIn("stuck fights 1", line)


if __name__ == "__main__":
    unittest.main()
