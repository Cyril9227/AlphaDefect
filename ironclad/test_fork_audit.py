"""Regression tests for the preference update and the full-run training objective."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import group_advantages
from fork_preferences import fit_head, pair_preference_loss
from fork_update import pair_surrogate
from experiment import Ragged, atomic_json, collate_ragged, digest
from sts2env.protocol import CAND_FEATS, HEADER_INTS, TOK_FEATS, DecisionKind, Obs, TokenKind
from sts2rl.model import ModelConfig, PolicyValueNet
from train_forks import DEFAULT_RUN, Records, activate_run, active_run, import_compatible, select_checkpoint


class ForkAuditTests(unittest.TestCase):
    def test_policy_only_uses_the_same_core_and_candidate_rows(self):
        observations = []
        for decision, tokens, actions in (
            (DecisionKind.COMBAT, 3, 2), (DecisionKind.MAP, 5, 3), (DecisionKind.GAME_OVER, 1, 0),
        ):
            header = np.zeros(HEADER_INTS, np.int32)
            header[:4] = [22, decision, tokens, actions]
            header[11] = int(decision == DecisionKind.COMBAT)
            records = np.zeros((tokens, 5), np.int32)
            records[:, 0] = TokenKind.CARD
            records[0, 0] = TokenKind.GLOBAL
            records[:, 1] = np.arange(tokens)
            records[:, 3] = -1
            candidates = np.zeros((actions, 5), np.int32)
            candidates[:, 1] = np.arange(actions)
            candidates[:, 2] = -1
            observations.append(Obs(header, records, np.zeros((tokens, TOK_FEATS), np.float32),
                                    np.zeros((tokens, 2), np.float32), candidates,
                                    np.zeros((actions, CAND_FEATS), np.float32)))
        source = Ragged.from_obs(observations, np.ones(len(observations), np.int64))
        order = np.array([2, 1, 0, 1])
        selected = source.select(order)
        expected_rows = Ragged.from_obs([observations[i] for i in order], np.ones(len(order), np.int64))
        for key, values in vars(expected_rows).items():
            np.testing.assert_array_equal(getattr(selected, key), values)
        batch = collate_ragged(selected, attend=False)
        # Non-consecutive groups exercise local mask coordinates and heterogeneous padding.
        batch.groups = [(np.array([3, 1]), 5), (np.array([0, 2]), 3)]
        net = PolicyValueNet(ModelConfig(vocab_size=64, d=16, layers=1, recycle=True)).eval().infer_ready()
        with torch.inference_mode():
            expected_logits, expected_value, *_ = net.forward_all(batch.to("cpu"))
            indexed = batch.to("cpu", policy_indices=True)
            logits, value = net.forward_infer(indexed)
            actions_only = net.policy_logits(indexed)
        torch.testing.assert_close(actions_only, expected_logits, atol=0, rtol=0)
        torch.testing.assert_close(logits, expected_logits, atol=0, rtol=0)
        torch.testing.assert_close(value, expected_value, atol=0, rtol=0)

    def test_confident_wrong_preference_and_ties(self):
        old = torch.tensor([[4.6, 0.0]], dtype=torch.float64)
        reward = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        for gap in (4.6, 4.4, 2.0, 0.0):
            new = torch.tensor([[gap, 0.0]], dtype=torch.float64, requires_grad=True)
            loss = pair_preference_loss(old, new, reward, 0.5)
            grad = torch.autograd.grad(loss.sum(), new)[0]
            self.assertGreater(grad[0, 0].item(), 0.04)
            torch.testing.assert_close(grad[:, 0], -grad[:, 1])
            torch.testing.assert_close(
                loss, pair_preference_loss(old.flip(-1), new.flip(-1), reward.flip(-1), 0.5)
            )
            torch.testing.assert_close(loss / 2, pair_preference_loss(old, new, reward / 2, 0.5))
            tie = pair_preference_loss(old, new, reward * 0, 0.5)
            torch.testing.assert_close(torch.autograd.grad(tie.sum(), new)[0], torch.zeros_like(new))
        new = old.clone().requires_grad_()
        old_grad = torch.autograd.grad(-pair_surrogate(old, new, reward, 0.2).sum(), new)[0]
        self.assertAlmostEqual(old_grad[0, 0].item(), 0.00985, places=4)
        new_grad = torch.autograd.grad(pair_preference_loss(old, new, reward, 0.5).sum(), new)[0]
        self.assertAlmostEqual(new_grad[0, 0].item(), 0.25)

    @staticmethod
    def toy_head():
        module = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            module.weight.zero_()
        return module

    def fit_toy(self, model, signals, *, lr=0.1, epochs=2, cap=1.0, saved=None, minibatch=None):
        signals = torch.tensor(signals, dtype=torch.float64)
        n = len(signals)
        families = np.full(n, "route")

        def terms(idx):
            gap = model.weight.reshape(1).expand(len(idx))
            new = torch.stack((gap, torch.zeros_like(gap)), dim=-1)
            before = torch.zeros_like(new)
            returns = torch.stack((signals[idx], torch.zeros_like(gap)), dim=-1)
            kl = (0.5 * (before.log_softmax(-1) - new.log_softmax(-1))).sum(-1)
            return pair_preference_loss(before, new, returns, 0.5), kl, kl

        plan = dict(
            minibatch=n if minibatch is None else minibatch,
            epochs=epochs,
            max_family_kl=cap,
            max_kl=cap,
            anchor_kl_weight=0.02,
            behavior_kl_weight=0.05,
        )
        return fit_head(
            model,
            saved,
            np.arange(n),
            families,
            signals.numpy() != 0,
            terms,
            plan,
            lr,
            np.random.default_rng(42),
        )

    def test_ties_regularize_without_diluting_the_preference(self):
        one, _ = self.fit_toy(self.toy_head(), [1], epochs=0)
        many, _ = self.fit_toy(self.toy_head(), [1, 0, 0, 0, 0], epochs=0)
        self.assertAlmostEqual(one["initial"]["preference"], many["initial"]["preference"])
        self.assertAlmostEqual(
            one["initial"]["gradient_norms"]["preference"], many["initial"]["gradient_norms"]["preference"]
        )
        self.assertEqual(many["initial"]["weighted_anchor_kl"], 0)
        sparse, _ = self.fit_toy(self.toy_head(), [1, 0, 0, 0, 0], epochs=1, minibatch=1)
        self.assertEqual(sparse["optimizer_steps"], 5)
        self.assertAlmostEqual(one["initial"]["preference"], sparse["initial"]["preference"])

    def test_independent_rollback_restores_parameters_and_adam(self):
        reference = self.toy_head()
        accepted, moments = self.fit_toy(reference, [1], epochs=1)
        uninterrupted = self.toy_head()
        trial, _ = self.fit_toy(uninterrupted, [1], epochs=2)
        limit = (accepted["behavior_kl"] + trial["behavior_kl"]) / 2
        potion, strategy = self.toy_head(), self.toy_head()
        pots, rolled_back = self.fit_toy(potion, [1], cap=limit)
        strategic, _ = self.fit_toy(strategy, [1], lr=0.01, cap=limit)
        self.assertEqual((pots["accepted_epochs"], strategic["accepted_epochs"]), (1, 2))
        self.assertFalse(pots["epochs"][-1]["accepted"])
        torch.testing.assert_close(potion.weight, reference.weight)
        for key, value in moments["adam"]["state"][0].items():
            torch.testing.assert_close(rolled_back["adam"]["state"][0][key], value)
        paused, retained = self.fit_toy(potion, [0, 0], saved=rolled_back)
        self.assertEqual(paused["optimizer_steps"], 0)
        self.assertIs(retained, rolled_back)
        _, resumed = self.fit_toy(potion, [1], epochs=1, saved=retained)
        self.assertEqual(resumed["adam"]["state"][0]["step"].item(), 2)
        self.assertEqual(retained["adam"]["state"][0]["step"].item(), 1)
        torch.testing.assert_close(potion.weight, uninterrupted.weight)

    def test_development_selection_includes_incumbents(self):
        self.assertEqual(select_checkpoint({4: 9, 8: 10}, 10)[0], 0)
        self.assertEqual(select_checkpoint({4: 9, 8: 10}, 9, 3, 10)[0], 3)
        self.assertEqual(select_checkpoint({4: 11, 8: 11}, 10, 3, 10)[0], 4)

    def test_default_resume_follows_only_an_activated_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pointer = root / "active.json"
            self.assertEqual(active_run(pointer), DEFAULT_RUN)
            out = root / "experiment"
            atomic_json(out / "plan.json", dict(character="IRONCLAD", format=2, rounds=16))
            activate_run(out, pointer)
            self.assertEqual(active_run(pointer), out.resolve())
            atomic_json(out / "plan.json", dict(character="IRONCLAD", format=2, rounds=4))
            with self.assertRaisesRegex(ValueError, "plan changed"):
                active_run(pointer)

    def test_continuation_imports_only_matching_policies_and_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "before"
            target = Path(tmp) / "after"
            source.mkdir()
            target.mkdir()
            atomic_json(source / "plan.json", {"dev": ["example"]})
            source_sha = digest(source / "plan.json")
            old = Records(source, source_sha)
            new = Records(target, "new-plan")
            try:
                for label, identity in (
                    ("round-05/worlds", "inherited"),
                    ("round-05/branches", "inherited"),
                    ("dev-warm", "warm"),
                    ("dev-round-04", "inherited"),
                    ("round-06/worlds", "later"),
                    ("test-warm", "warm"),
                ):
                    old.bind(label, identity)
                    old.commit(label, "0", {"seed": "example"}, None)
                plan = dict(
                    parent_sha256="warm",
                    continuation=dict(
                        source_run=str(source),
                        after_round=4,
                        source_plan_sha256=source_sha,
                        checkpoint_sha256="inherited",
                    ),
                )
                expected = {"round-05/worlds", "round-05/branches", "dev-warm", "dev-inherited"}
                self.assertEqual(import_compatible(new, plan), dict.fromkeys(expected, 1))
                self.assertEqual(import_compatible(new, plan), dict.fromkeys(expected, 0))
                self.assertFalse(new.keys("test-warm") or new.keys("round-06/worlds"))
                self.assertEqual(new.rows("dev-inherited"), old.rows("dev-round-04"))
                old.commit("round-05/worlds", "1", {"seed": "same", "tape": [2]}, None)
                new.commit("round-05/worlds", "1", {"seed": "same", "tape": [3]}, None)
                other_fork = "00001/route/0/0"
                old.commit("round-05/branches", other_fork, {"seed": "same", "win": True}, None)
                self.assertEqual(import_compatible(new, plan)["round-05/branches"], 0)
                self.assertNotIn(other_fork, new.keys("round-05/branches"))
                plan["continuation"]["checkpoint_sha256"] = "wrong-model"
                with self.assertRaisesRegex(ValueError, "different policy"):
                    import_compatible(new, plan)
            finally:
                old.db.close()
                new.db.close()

    def test_episode_length_weight_changes_the_return_gradient(self):
        # Two equiprobable initial actions, one yielding a win followed by
        # three forced actions with zero policy gradient. E[R] = sigmoid(logit).
        lengths = np.array([4, 1])
        returns = np.array([1.0, 0.0])
        score = np.array([0.5, -0.5])
        baseline = 0.5  # expected independent leave-one-out baseline
        self.assertAlmostEqual(np.mean(score * (returns - baseline)), 0.25)
        self.assertAlmostEqual(np.mean(score * (returns - baseline) / lengths), 0.15625)
        self.assertAlmostEqual(group_advantages(np.array([1.0, 0.0, 0.0, 0.0])).sum(), 0.0)


if __name__ == "__main__":
    unittest.main()
