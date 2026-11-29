"""Paired group-relative policy updates at verified decision states."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiment import Ragged, collate_ragged, digest
from fork_rollouts import unpack_nodes
from sts2rl.model import ModelConfig, PolicyValueNet, load_state


def load_policy(path, device, seed):
    blob = torch.load(path, weights_only=True, map_location="cpu")
    if blob["character"].upper() != "IRONCLAD":
        raise ValueError("Expected Ironclad weights")
    options = dict(blob["config"]["model"], boss_potion_adapter=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = PolicyValueNet(ModelConfig(**options))
    load_state(net, blob["state"], blob["content_names"])
    return blob, net.to(device).eval().infer_ready()


def branch_key(index, kind, repeat, side):
    return f"{index:05d}/{kind}/{repeat}/{side}"


def group_data(worlds, branches):
    blocks, lp, actions, values = [], [], [], []
    families = []
    excluded = Counter()
    for row, blob in worlds:
        if row["status"] != "complete" or blob is None:
            continue
        data, old = unpack_nodes(blob)
        keep = []
        for i, node in enumerate(row["nodes"]):
            pair = [
                [branches[branch_key(row["index"], node["family"], rep, side)] for side in range(2)]
                for rep in range(2)
            ]
            if any(r["status"] != "complete" or r["seed"] != row["seed"] for p in pair for r in p):
                excluded["incomplete_or_restore"] += 1
                continue
            control = pair[0][0]
            if (control["win"], control["floor"]) != (row["win"], row["floor"]):
                excluded["greedy_control_mismatch"] += 1
                continue
            keep.append(i)
            actions.append(node["actions"])
            values.append([sum(p[side]["win"] for p in pair) / 2 for side in range(2)])
            families.append(node["family"])
            lp.append(old[data.cand_off[i] : data.cand_off[i + 1]])
        if keep:
            blocks.append(data.select(np.asarray(keep, dtype=np.int64)))
    if not blocks:
        raise RuntimeError(f"No verified decision groups. Exclusions: {dict(excluded)}")
    return (
        Ragged.concat(blocks),
        np.concatenate(lp),
        np.asarray(actions),
        np.asarray(values, dtype=np.float32),
        families,
        dict(excluded),
    )


def pair_surrogate(old_pair, new_pair, returns, clip):
    # Enumerate the restricted two-action policy. Forced alternatives are not
    # samples from the full behavior policy. Center under the old conditional
    # probabilities and integrate over both actions with their correct weights.
    weights = old_pair.softmax(-1)
    difference = returns[:, 0] - returns[:, 1]
    advantages = torch.stack((weights[:, 1] * difference, -weights[:, 0] * difference), dim=-1)
    probabilities = new_pair.softmax(-1)
    # Clip the probability mass directly so extremely unlikely alternatives
    # never require division by an underflowed behavior probability.
    clipped = probabilities.clamp(min=weights * (1 - clip), max=weights * (1 + clip))
    return torch.minimum(probabilities * advantages, clipped * advantages).sum(-1)


def group_summary(data, outcomes, families, excluded):
    n = len(data)
    info = dict(
        groups=n,
        informative=int(np.count_nonzero(outcomes[:, 0] != outcomes[:, 1])),
        families=dict(Counter(families)),
        informative_by_family=dict(Counter(k for k, r in zip(families, outcomes) if r[0] != r[1])),
        excluded=excluded,
    )
    info["groups_by_act"] = {str(act + 1): int((data.header[:, 6] == act).sum()) for act in range(3)}
    info["better_alternative_by_family"] = dict(
        Counter(k for k, (greedy, alternative) in zip(families, outcomes) if alternative > greedy)
    )
    return info


def menu_terms(net, anchor, data, old, idx, device):
    sub = data.select(idx)
    b = collate_ragged(sub).to(device, policy_indices=True)
    cur = net.policy_logits(b).float().log_softmax(-1)
    cs, sl = b["cand_step"], b["cand_slot"]
    loc = np.repeat(data.cand_off[idx] - sub.cand_off[:-1], np.diff(sub.cand_off)) + np.arange(
        sub.cand_off[-1]
    )
    ref = torch.as_tensor(old[loc], device=device)
    with torch.no_grad():
        anchored = anchor.policy_logits(b).float().log_softmax(-1)[cs, sl]
    new = cur[cs, sl]

    # Keep padding out of both KL sums, including rows with one legal action.
    def forward_kl(log_reference):
        return torch.zeros(len(idx), device=device).index_add_(
            0, cs, log_reference.exp() * (log_reference - new)
        )

    return cur, forward_kl(ref), forward_kl(anchored), (ref - new).abs().mean()


def fork_fit(net, anchor, worlds, branches, plan, round_no, device):
    """Original clipped update for previously locked format-1 experiments."""
    data, old, actions, outcomes, families, excluded = group_data(worlds, branches)
    n = len(data)
    family = np.asarray(families)
    info = group_summary(data, outcomes, families, excluded)
    info.update(epochs=[], accepted_epochs=0, optimizer_steps=0)
    net.requires_grad_(False)
    rng = np.random.default_rng([plan["seed"], round_no])
    signals = set(info["informative_by_family"])
    net.cand_mlp_m.requires_grad_(bool(signals - {"boss_potion"}))
    net.boss_potion.requires_grad_("boss_potion" in signals)
    trainable = [p for p in net.parameters() if p.requires_grad]
    info["training_strategy"] = bool(signals - {"boss_potion"})
    info["training_boss_potions"] = "boss_potion" in signals

    def loss(idx):
        cur, behavior_kl, anchor_kl, mismatch = menu_terms(net, anchor, data, old, idx, device)
        choices = torch.as_tensor(actions[idx], device=device)
        before = torch.as_tensor(old[data.cand_off[idx, None] + actions[idx]], device=device)
        advantage = pair_surrogate(
            before, cur.gather(1, choices), torch.as_tensor(outcomes[idx], device=device), plan["clip"]
        )
        obj = (
            -advantage.mean()
            + plan["behavior_kl_weight"] * behavior_kl.mean()
            + plan["anchor_kl_weight"] * anchor_kl.mean()
        )
        return obj, behavior_kl, anchor_kl, mismatch

    all_idx = np.arange(n)
    size = plan["minibatch"]
    with torch.no_grad():
        initial = max(float(loss(all_idx[i : i + size])[-1]) for i in range(0, n, size))
    if not np.isfinite(initial) or initial > 0.002:
        raise RuntimeError(f"Recorded policy mismatch before fitting: {initial:g}")
    info["initial_logp_error"] = initial
    info["behavior_kl"] = 0.0
    if not trainable:
        return info
    optimizer = torch.optim.Adam(
        [
            {"params": net.cand_mlp_m.parameters(), "lr": plan["strategy_lr"]},
            {"params": net.boss_potion.parameters(), "lr": plan["potion_lr"]},
        ]
    )
    for epoch in range(plan["epochs"]):
        saved = [p.detach().clone() for p in trainable]
        order = rng.permutation(n)
        for i in range(0, n, size):
            obj, *_ = loss(order[i : i + size])
            if not torch.isfinite(obj):
                raise FloatingPointError("Non-finite fork objective")
            optimizer.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            checked = [loss(all_idx[i : i + size]) for i in range(0, n, size)]
            kl = torch.cat([v[1] for v in checked]).cpu().numpy()
            anchored = torch.cat([v[2] for v in checked]).mean().item()
            by_family = {k: float(kl[family == k].mean()) for k in set(families)}
            accept = bool(
                np.isfinite(kl).all()
                and np.isfinite(anchored)
                and kl.mean() <= plan["max_kl"]
                and max(by_family.values()) <= plan["max_family_kl"]
            )
            info["epochs"].append(
                dict(
                    epoch=epoch + 1,
                    accepted=accept,
                    behavior_kl=float(kl.mean()),
                    anchor_kl=anchored,
                    kl_by_family=by_family,
                    loss=sum(v[0].item() * len(v[1]) for v in checked) / n,
                )
            )
            if not accept:
                for param, previous in zip(trainable, saved):
                    param.copy_(previous)
                break
        info["accepted_epochs"] += 1
        info["optimizer_steps"] += (n + size - 1) // size
        info["behavior_kl"] = float(kl.mean())
    return info


def save_policy(path, blob, net, plan_id, round_no, info, decisions, parent_hash, optimizer_states=None):
    weights = dict(blob["state"])
    for name, value in net.state_dict().items():
        if name.startswith(("cand_mlp_m.", "boss_potion.")):
            weights[name] = value.detach().cpu()
    config = dict(blob["config"], model=dict(blob["config"]["model"], boss_potion_adapter=True))
    result = dict(
        blob,
        state=weights,
        config=config,
        version=int(blob["version"]) + 1,
        total_steps=int(blob["total_steps"]) + decisions,
        export=dict(name=f"ironclad_fork_grpo_r{round_no:02}", weights="decision-fork policy update"),
        fork_update=dict(
            plan_id=plan_id, round=round_no, parent_sha256=parent_hash, decision_count=decisions, **info
        ),
    )
    if optimizer_states is not None:
        result["fork_optimizers"] = optimizer_states
    tmp = Path(path).with_suffix(".pt.tmp")
    torch.save(result, tmp)
    tmp.replace(path)
    return digest(path)
