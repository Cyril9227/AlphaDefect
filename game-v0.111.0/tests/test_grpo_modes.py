import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2env.protocol import Obs
from sts2rl.actor import MODE_COMBAT, MODE_RUN, Trajectory, _steps, policy_input_mode
from sts2rl.features import Ragged, collate_ragged
from sts2rl.config import TrainConfig
from sts2rl.model import ModelConfig, PolicyValueNet
from sts2rl.train import ppg_aux_phase


def combat_observation():
    h = np.zeros(34, np.int32)
    h[0], h[1], h[2], h[3], h[11] = 19, 1, 4, 2, 1
    ti = np.zeros((4, 5), np.int32)
    ti[:, 3] = -1
    ti[:, 0], ti[:, 1], ti[:, 2] = [1, 2, 4, 4], [1, 2, 3, 4], [0, 1, 3, 4]
    tf = np.zeros((4, 20), np.float32)
    tp = np.zeros((4, 2), np.float32)
    ci = np.array([[2, 2, -1, 3, 0], [1, -1, -1, 0, 0]], np.int32)
    return Obs(h, ti, tf, tp, ci, np.zeros((2, 12), np.float32))


def test_grouped_combat_policy_mode_does_not_change_episode_mode():
    t = Trajectory(MODE_COMBAT, 1, {})
    t.grpo_policy_as_run = True
    assert policy_input_mode(t, SimpleNamespace(in_combat=True)) == MODE_RUN
    assert policy_input_mode(t, SimpleNamespace(in_combat=False)) == MODE_COMBAT
    assert t.mode == MODE_COMBAT


def test_aligned_mode_is_preserved_in_the_learner_trajectory():
    t = Trajectory(MODE_COMBAT, 1, {})
    t.grpo_policy_as_run = True
    t.obs = [combat_observation()]
    t.actions, t.logp, t.logp_mu, t.values, t.rewards, t.vers = [0], [-0.5], [-0.5], [1.0], [0.0], [1]
    t.phi, t.forced, t.anc, t.sig = [float("nan")], [False], [False], [0]
    result = _steps(t, 0.0)
    assert result["mode"] == MODE_COMBAT
    assert result["ragged"].modes().tolist() == [MODE_RUN]
    assert result["macro"].tolist() == [False]


def test_aligned_policy_keeps_combat_critic_values_and_gradients():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    net = PolicyValueNet(ModelConfig(vocab_size=32, d=32, layers=1, heads=2,
                                     value_hl=True, combat_aux=True)).eval()
    obs = combat_observation()
    combat = collate_ragged(Ragged.from_obs([obs], np.array([MODE_COMBAT]))).to("cpu")
    run = collate_ragged(Ragged.from_obs([obs], np.array([MODE_RUN]))).to("cpu")
    aligned = dict(run, value_mode=torch.tensor([MODE_COMBAT]))
    assert not combat["macro"].any() and not run["macro"].any()
    logits_combat, value_combat, _, extras_combat = net.forward_all(combat)
    logits_run, _, _, _ = net.forward_all(run)
    logits, value, _, extras = net.forward_all(aligned)
    torch.testing.assert_close(logits, logits_run)
    torch.testing.assert_close(value, value_combat, atol=1e-6, rtol=1e-5)
    for key in ("v_scalar", "hl_logits", "aux"):
        torch.testing.assert_close(extras[key], extras_combat[key], atol=1e-6, rtol=1e-5)
    (logits[0, 0] + value[0]).backward()
    assert torch.isfinite(net.mode_emb.weight.grad).all()
    assert torch.count_nonzero(net.mode_emb.weight.grad[MODE_COMBAT]) > 0
    assert torch.count_nonzero(net.mode_emb.weight.grad[MODE_RUN]) > 0


def test_auxiliary_phase_preserves_distinct_critic_modes():
    torch.set_num_threads(1)
    cfg = TrainConfig(model=ModelConfig(vocab_size=32, d=32, layers=1, heads=2),
                      minibatch=2, grad_accum=1, ppg_epochs=1, collate_workers=0)
    net = PolicyValueNet(cfg.model)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    data = Ragged.from_obs([combat_observation()], np.array([MODE_RUN]))
    batches = [{"data": data, "ret": np.zeros(1, np.float32), "value_mode": np.array([MODE_COMBAT])},
               {"data": data, "ret": np.zeros(1, np.float32)}]
    seen = []
    def forward(batch):
        seen.extend(zip(batch["mode"].tolist(), batch["value_mode"].tolist()))
        return net.forward_all(batch)
    result = ppg_aux_phase(net, forward, opt, batches, cfg, torch.device("cpu"), None, 0.0, 1.0)
    assert result["ppg_steps"] == 2 and result["ppg_skipped"] == 0
    assert (MODE_RUN, MODE_COMBAT) in seen and (MODE_RUN, MODE_RUN) in seen
