import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prepare_training import CHECKPOINT, training_config


class TrainingConfigTest(unittest.TestCase):
    def setUp(self):
        self.checkpoint = {"config": {"lr": 5.5e-5, "grpo_group_size": 9, "chain_problems": "old-file"}, "total_steps": 123}
        self.output = Path("new-run")

    def args(self, **overrides):
        values = {"decisions": 1000, "grpo": False, "group_size": 4, "act3_practice": False, "boss_positions": None}
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_default_uses_accumulated_updates_and_original_policy_anchor(self):
        cfg = training_config(self.checkpoint, self.args(), self.output)
        self.assertEqual(cfg["minibatch"] * cfg["grad_accum"], 512)
        self.assertEqual(cfg["lr"], 2e-5)
        self.assertEqual(cfg["combat_anchor_coef"], 0.1)
        self.assertEqual(cfg["combat_anchor_rows"], "all")
        self.assertEqual(cfg["combat_anchor_ckpt"], str(CHECKPOINT))
        self.assertEqual(cfg["total_steps"], 1123)
        self.assertEqual(cfg["grpo_group_size"], 0)
        self.assertEqual(cfg["chain_problems"], "")
        self.assertEqual(cfg["run_fraction"], 1.0)
        self.assertEqual(self.checkpoint["config"]["lr"], 5.5e-5)

    def test_grpo_and_ppo_control_use_the_same_guarded_practice_settings(self):
        grpo = training_config(self.checkpoint, self.args(grpo=True, group_size=8), self.output)
        ppo = training_config(self.checkpoint, self.args(act3_practice=True), self.output)
        self.assertEqual(grpo["grpo_group_size"], 8)
        self.assertEqual(ppo["grpo_group_size"], 0)
        for key in ("run_fraction", "act3_boss_practice", "lr", "minibatch", "grad_accum", "combat_anchor_coef"):
            self.assertEqual(grpo[key], ppo[key])
        self.assertEqual(grpo["run_fraction"], 0.75)

    def test_experimental_hybrid_settings_are_explicit(self):
        cfg = training_config(self.checkpoint, self.args(grpo=True, grpo_hybrid=True, grpo_run_mode=True, seed=26), self.output)
        self.assertEqual(cfg["grpo_group_size"], 4)
        self.assertEqual(cfg["run_fraction"], 0.5)
        self.assertEqual(cfg["grpo_return_std_floor"], 0.25)
        self.assertFalse(cfg["grpo_length_normalize"])
        self.assertEqual(cfg["grpo_gae_mix"], 0.5)
        self.assertTrue(cfg["grpo_policy_as_run"])
        self.assertEqual(cfg["seed"], 26)
        self.assertEqual(cfg["second_boss_share"], 0.0)


if __name__ == "__main__":
    unittest.main()
