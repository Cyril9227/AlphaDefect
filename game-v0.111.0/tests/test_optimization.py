import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2rl.optimization import actor_random_seed, scheduled_learning_rate


class LearningRateScheduleTest(unittest.TestCase):
    def test_actor_stream_changes_on_resume_and_remains_reproducible(self):
        fresh = actor_random_seed(0, 0, None)
        resumed = actor_random_seed(0, 0, 165042)
        self.assertEqual(fresh, 0)
        self.assertNotEqual(resumed, fresh)
        self.assertNotEqual(resumed, actor_random_seed(0, 0, 165043))
        self.assertNotEqual(resumed, actor_random_seed(0, 1, 165042))
        self.assertEqual(resumed, actor_random_seed(0, 0, 165042))

    def test_warmup_reaches_the_configured_rate_and_marks_its_final_update(self):
        left = 3
        rates = []
        active = []
        for _ in range(4):
            rate, left, is_active = scheduled_learning_rate(1.0, 0, None, 0.1, left, 3)
            rates.append(rate)
            active.append(is_active)
        for actual, expected in zip(rates, [0.4, 0.7, 1.0, 1.0]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(active, [True, True, True, False])
        self.assertEqual(left, 0)

    def test_resuming_uses_the_saved_remaining_warmup(self):
        rate, remaining, active = scheduled_learning_rate(2e-5, 7, None, 0.1, 2, 3)
        self.assertAlmostEqual(rate, 1.4e-5)
        self.assertEqual(remaining, 1)
        self.assertTrue(active)

    def test_decay_and_invalid_warmup(self):
        rate, remaining, active = scheduled_learning_rate(1.0, 5, 10, 0.2, 0, 0)
        self.assertAlmostEqual(rate, 0.6)
        self.assertEqual(remaining, 0)
        self.assertFalse(active)
        with self.assertRaises(ValueError):
            scheduled_learning_rate(1.0, 0, None, 0.1, 2, 1)


if __name__ == "__main__":
    unittest.main()
