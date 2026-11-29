import struct
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2rl.bridge import decode, encode
from sts2rl.grpo import MODE_COMBAT, BossRolloutGroup, policy_advantages, prepare_group


def episode(reward, length=3, version=7):
    return {
        "mode": MODE_COMBAT,
        "len": length,
        "vers": np.full(length, version, dtype=np.int32),
        "reward": reward,
        "stuck": False,
    }


class BossRolloutGroupTest(unittest.TestCase):
    def test_rollouts_share_position_and_use_distinct_seeds(self):
        base = {"seed": "original", "player_snapshot": "saved position", "encounter": "boss"}
        group = BossRolloutGroup(base, view=None, value=None, size=4)
        rng = np.random.default_rng(12)
        specs = [group.next_spec(rng, 0) for _ in range(4)]

        self.assertEqual(len({spec["seed"] for spec in specs}), 4)
        self.assertTrue(all(spec["player_snapshot"] == base["player_snapshot"] for spec in specs))
        self.assertTrue(all(spec["encounter"] == base["encounter"] for spec in specs))
        self.assertEqual(base["seed"], "original")
        for index in range(3):
            self.assertFalse(group.finish(episode(index), failed=False))
        self.assertTrue(group.finish(episode(3), failed=False))
        self.assertEqual(len(group.episodes), 4)

    def test_failed_rollout_discards_the_whole_group(self):
        group = BossRolloutGroup({"player_snapshot": "saved"}, None, None, size=4)
        rng = np.random.default_rng(3)
        group.next_spec(rng, 1)
        group.next_spec(rng, 1)
        self.assertFalse(group.finish(episode(1), failed=False))
        group.next_spec(rng, 1)
        self.assertFalse(group.finish(None, failed=True))
        self.assertTrue(group.finish(episode(2), failed=False))
        self.assertTrue(group.failed)
        self.assertEqual(group.episodes, [])
        with self.assertRaises(RuntimeError):
            group.next_spec(rng, 1)


class PrepareGroupTest(unittest.TestCase):
    def test_group_survives_trajectory_transport(self):
        source = [episode(0, 2), episode(2, 3)]
        frame = encode(("traj", 0, {"grpo_episodes": source, "len": 5}))
        self.assertEqual(frame[:4], b"SLS2")
        header_size, payload_size = struct.unpack("<QQ", frame[4:20])
        self.assertEqual(len(frame), 20 + header_size + payload_size)
        message = decode(frame[20:20 + header_size], frame[20 + header_size:])
        prepared = prepare_group(message[2]["grpo_episodes"], size=2, version=7, max_policy_lag=0)
        self.assertEqual([item["len"] for item in prepared], [2, 3])
        np.testing.assert_array_equal(prepared[0]["vers"], source[0]["vers"])

    def test_relative_advantages_and_equal_rollout_weights(self):
        source = [episode(-1.0, 2), episode(0.0, 4), episode(2.0, 8)]
        prepared = prepare_group(source, size=3, version=8, max_policy_lag=2)
        advantages = np.array([item["grpo_advantage"] for item in prepared])

        self.assertAlmostEqual(float(advantages.mean()), 0.0)
        self.assertAlmostEqual(float(advantages.std()), 1.0, places=7)
        self.assertLess(advantages[0], advantages[1])
        self.assertLess(advantages[1], advantages[2])
        weights = [item["grpo_policy_weight"] * item["len"] for item in prepared]
        np.testing.assert_allclose(weights, [np.mean([2, 4, 8])] * 3)
        self.assertNotIn("grpo_advantage", source[0])

    def test_equal_returns_produce_zero_advantages(self):
        prepared = prepare_group([episode(1), episode(1)], size=2, version=7, max_policy_lag=0)
        self.assertEqual([item["grpo_advantage"] for item in prepared], [0.0, 0.0])

    def test_floor_limits_small_reward_differences_and_step_weighting_is_optional(self):
        prepared = prepare_group([episode(-0.01, 2), episode(0.01, 4)], 2, 7, 0,
                                 std_floor=0.25, length_normalize=False)
        np.testing.assert_allclose([item["grpo_advantage"] for item in prepared], [-0.04, 0.04], atol=1e-6)
        self.assertEqual([item["grpo_policy_weight"] for item in prepared], [1.0, 1.0])
        with self.assertRaises(ValueError):
            prepare_group([episode(0), episode(1)], 2, 7, 0, std_floor=float("nan"))

    def test_stale_and_future_groups_are_discarded(self):
        group = [episode(0), episode(1)]
        self.assertIsNone(prepare_group(group, size=2, version=10, max_policy_lag=2))
        self.assertIsNone(prepare_group(group, size=2, version=6, max_policy_lag=2))

    def test_incomplete_mixed_version_and_invalid_groups_are_rejected(self):
        with self.assertRaises(ValueError):
            prepare_group([episode(0)], size=2, version=7, max_policy_lag=2)
        with self.assertRaises(ValueError):
            prepare_group([episode(0), episode(1, version=8)], size=2, version=8, max_policy_lag=2)
        with self.assertRaises(ValueError):
            prepare_group([episode(0), episode(float("nan"))], size=2, version=7, max_policy_lag=2)
        bad = episode(0)
        bad["stuck"] = True
        with self.assertRaises(ValueError):
            prepare_group([bad, episode(1)], size=2, version=7, max_policy_lag=2)

    def test_mixed_batch_preserves_ppo_and_group_advantages(self):
        grouped = prepare_group([episode(0, 1), episode(2, 2)], size=2, version=7, max_policy_lag=0)
        episodes = [{"len": 2}, {"len": 2}, *grouped]
        adv = np.array([1, 3, 10, 14, 100, 200, 300], dtype=np.float32)
        macro = np.array([False, False, True, True, False, False, False])
        fresh = np.ones(7, dtype=bool)
        legacy = np.zeros(7, dtype=bool)

        normalized, weights = policy_advantages(adv, episodes, fresh, macro, legacy)
        np.testing.assert_allclose(normalized, [-1, 1, -1, 1, -1, 1, 1], atol=1e-6)
        np.testing.assert_allclose(weights, [1, 1, 1, 1, 1.5, 0.75, 0.75])

    def test_hybrid_retains_decision_level_signal_when_group_rewards_are_equal(self):
        grouped = prepare_group([episode(1, 1), episode(1, 1)], 2, 7, 0,
                                std_floor=0.25, length_normalize=False)
        episodes = [{"len": 2}, *grouped]
        adv = np.array([1, 3, 4, 8], dtype=np.float32)
        fresh = np.ones(4, dtype=bool)
        macro = np.zeros(4, dtype=bool)
        legacy = np.zeros(4, dtype=bool)
        normalized, weights = policy_advantages(adv, episodes, fresh, macro, legacy, gae_mix=0.5)
        np.testing.assert_allclose(normalized, [-1, 1, -0.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(weights, [1, 1, 1, 1])
        with self.assertRaises(ValueError):
            policy_advantages(adv, episodes, fresh, macro, legacy, gae_mix=1.1)


if __name__ == "__main__":
    unittest.main()
