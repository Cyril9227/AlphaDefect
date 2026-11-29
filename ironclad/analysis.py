"""Learn from complete groups and compare locked checkpoints on paired game seeds."""

from __future__ import annotations

from collections import Counter
from dataclasses import fields
import json
import math

import numpy as np
import torch

from experiment import (
    ARMS,
    ORIGINAL,
    Ragged,
    atomic_json,
    collate_ragged,
    digest,
    model_at,
    model_path,
    read_json,
    rewards,
)
from sts2env.protocol import DecisionKind


def group_advantages(values):
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean(axis=0)) * (len(values) / (len(values) - 1))


def training_set(out, plan):
    folder = out / "rollouts"
    plan_id = digest(out / "plan.json")
    parts, choices, old_logp, advantages = [], [], [], []
    good_groups = mixed = decisions = wins = 0
    all_win_groups = milestone_signal_groups = 0
    excluded = Counter()
    for i, seed in enumerate(plan["train"]):
        paths = [folder / f"{i:05d}-{k}.json" for k in range(plan["copies"])]
        rows = [read_json(path) for path in paths]
        if any(
            (row["seed"], row["index"], row["replica"], row["checkpoint"], row["plan_id"])
            != (seed, i, k, plan["original_sha256"], plan_id)
            for k, row in enumerate(rows)
        ):
            raise ValueError(f"Rollouts for {seed} do not match the locked plan")
        if any(row["status"] != "complete" for row in rows):
            excluded.update(row["status"] for row in rows if row["status"] != "complete")
            continue
        returns = np.asarray([rewards(row) for row in rows])
        relative = group_advantages(returns)
        good_groups += 1
        mixed += int(np.ptp(returns[:, 0]) > 0)
        all_win_groups += int(returns[:, 0].min() == 1)
        milestone_signal_groups += int(np.ptp(returns[:, 1]) > 0)
        wins += sum(row["victory"] for row in rows)
        decisions += sum(row["decisions"] for row in rows)
        for path, row, credit in zip(paths, rows, relative):
            if not row["strategic"]:
                continue
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as stored:
                data = Ragged(**{f.name: stored[f.name] for f in fields(Ragged)})
                action = stored["choice"]
                ref = stored["old_logp"]
            if len(data) != len(action) or len(action) != row["strategic"] or len(ref) != data.cand_off[-1]:
                raise ValueError(f"Incomplete trajectory at {path}")
            if np.any(action < 0) or np.any(action >= np.diff(data.cand_off)) or not np.isfinite(ref).all():
                raise ValueError(f"Invalid behavior probabilities or actions at {path}")
            parts.append(data)
            choices.append(action)
            old_logp.append(ref)
            # The score of a run sums its decision log-probability gradients.
            # Each sampled decision receives the same terminal credit for that run.
            advantages.append(np.tile(credit, (len(action), 1)))
    if not mixed:
        raise RuntimeError("No complete seed group contains both a full win and a loss")
    data = Ragged.concat(parts)
    info = dict(
        complete_groups=good_groups,
        excluded_groups=len(plan["train"]) - good_groups,
        technical_outcomes=dict(excluded),
        mixed_win_loss_groups=mixed,
        all_win_groups=all_win_groups,
        all_loss_groups=good_groups - mixed - all_win_groups,
        milestone_signal_groups=milestone_signal_groups,
        wins=wins,
        runs=good_groups * plan["copies"],
        all_decisions=decisions,
        strategic_decisions=len(data),
        choices_by_act={str(i + 1): int(np.sum(data.header[:, 6] == i)) for i in range(3)},
        choices_by_type={
            DecisionKind(int(i)).name: int(n)
            for i, n in zip(*np.unique(data.header[:, 1], return_counts=True))
        },
    )
    return (
        data,
        np.concatenate(choices),
        np.concatenate(old_logp),
        np.concatenate(advantages).astype(np.float32),
        info,
    )


def batch_loss(net, data, selected, action, credit, old_logp, plan, device):
    sliced = data.select(selected)
    batch = collate_ragged(sliced).to(device, policy_indices=True)
    logits = net.policy_logits(batch)
    logp = logits.float().log_softmax(-1)
    n = len(selected)
    row = torch.arange(n, device=device)
    # Source and collated minibatch have the same per-action order, including skips.
    lengths = np.diff(sliced.cand_off)
    old_positions = np.repeat(data.cand_off[selected] - sliced.cand_off[:-1], lengths) + np.arange(
        sliced.cand_off[-1]
    )
    old = torch.zeros_like(logp)
    cstep, slot = batch["cand_step"], batch["cand_slot"]
    old[cstep, slot] = torch.as_tensor(old_logp[old_positions], device=device)
    picked = torch.as_tensor(action[selected], device=device)
    delta = logp[row, picked] - old[row, picked]
    ratio = delta.exp()
    advantage = torch.as_tensor(credit[selected], device=device)
    bounded = ratio.clamp(1 - plan["clip"], 1 + plan["clip"])
    surrogate = torch.minimum(ratio * advantage, bounded * advantage).mean()
    ref = old[cstep, slot]
    kl = (ref.exp() * (ref - logp[cstep, slot])).sum() / n
    clipped = ((ratio - 1).abs() > plan["clip"]).float().mean()
    return -surrogate + plan["kl"] * kl, (kl, clipped, delta.detach().abs().mean())


def fit(args, plan):
    if args.arm not in ("milestones", "terminal"):
        raise ValueError("Select --arm terminal or --arm milestones to fit")
    artifact = model_path(args.out, args.arm)
    if digest(ORIGINAL) != plan["original_sha256"]:
        raise ValueError("Unexpected starting checkpoint")
    if artifact.is_file():
        saved = torch.load(artifact, weights_only=True, map_location="cpu")["full_run_update"]
        if saved["plan_id"] != digest(args.out / "plan.json") or saved["reward"] != args.arm:
            raise ValueError("Existing output belongs to a different training configuration")
        atomic_json(args.out / f"fit-{args.arm}.json", saved)
        return
    data, actions, reference, credits, info = training_set(args.out, plan)
    credit = credits[:, 0 if args.arm == "terminal" else 1]
    print(
        f"{args.arm}: {info['runs']} full runs, {info['mixed_win_loss_groups']} mixed seed groups, {len(data)} strategic decisions.",
        flush=True,
    )
    state, net = model_at(ORIGINAL, args.device)
    net.requires_grad_(False)
    head = net.cand_mlp_m
    head.requires_grad_(True)
    optimizer = torch.optim.Adam(head.parameters(), lr=plan["lr"])
    rng = np.random.default_rng(plan["seed"])
    epochs, steps = [], 0
    for epoch in range(plan["epochs"]):
        order = rng.permutation(len(data))
        totals = np.zeros(3)
        for start in range(0, len(order), plan["minibatch"]):
            selected = order[start : start + plan["minibatch"]]
            loss, metrics = batch_loss(net, data, selected, actions, credit, reference, plan, args.device)
            current = torch.stack(metrics).detach().cpu().numpy()
            if steps == 0 and (abs(current[0]) > 1e-4 or current[2] > 0.002):
                raise RuntimeError(
                    f"Behavior policy mismatch before training (KL {current[0]}, log probability error {current[2]})"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            totals += len(selected) * current
            steps += 1
        kl, clipped, abs_delta = (totals / len(order)).tolist()
        epochs.append(
            dict(
                epoch=epoch + 1, mean_reference_kl=kl, clip_fraction=clipped, mean_abs_logp_change=abs_delta
            )
        )
        print(f"{args.arm}: epoch {epoch + 1}, mean KL {kl:.5f}, clipped {100 * clipped:.1f}%.", flush=True)
    new_state = dict(state["state"])
    shifts = {}
    for name, param in head.named_parameters():
        key = "cand_mlp_m." + name
        updated = param.detach().cpu()
        shifts[key] = float((updated - new_state[key].float()).norm())
        new_state[key] = updated
    if not all(math.isfinite(x) for x in shifts.values()) or not any(x > 0 for x in shifts.values()):
        raise RuntimeError("Training produced no finite change")
    meta = dict(
        plan_id=digest(args.out / "plan.json"),
        parent_sha256=plan["original_sha256"],
        parent_version=state["version"],
        parent_obs_format=state["obs_format"],
        game_version=plan["game_version"],
        observed_format=plan["obs_format"],
        reward=args.arm,
        optimizer_steps=steps,
        epochs=epochs,
        weight_change_l2=shifts,
        **info,
    )
    export = dict(
        name=f"ironclad_full_run_{args.arm}",
        weights="full-run policy update",
        parent=state["export"]["name"],
        notes=f"Paired reward experiment on {plan['game_version']}. Only the strategic action scorer was updated.",
    )
    exported = dict(
        state,
        export=export,
        state=new_state,
        version=int(state["version"]) + 1,
        total_steps=int(state["total_steps"]) + info["all_decisions"],
        obs_format=plan["obs_format"],
        full_run_update=meta,
    )
    tmp = artifact.with_suffix(".pt.tmp")
    torch.save(exported, tmp)
    tmp.replace(artifact)
    atomic_json(args.out / f"fit-{args.arm}.json", meta)


def paired(left, right):
    gained = sum(a and not b for a, b in zip(left, right))
    lost = sum(b and not a for a, b in zip(left, right))
    n = len(left)
    different = gained + lost
    # Exact two-sided McNemar. In each discordant pair the null assigns equal odds.
    p = min(1.0, 2 * sum(math.comb(different, k) for k in range(min(gained, lost) + 1)) / 2**different)
    # Resampling these three outcomes is equivalent to resampling the paired seeds.
    if different:
        rng = np.random.default_rng(108241)
        counts = rng.multinomial(n, np.asarray([gained, lost, n - different]) / n, 100_000)
        lo, hi = np.quantile((counts[:, 0] - counts[:, 1]) / n, [0.025, 0.975])
    else:
        # With no discordance a percentile bootstrap would give spurious zero width.
        hi = 1 - 0.025 ** (1 / n)
        lo = -hi
    return dict(
        seeds=n,
        gained=gained,
        lost=lost,
        both_win=sum(a and b for a, b in zip(left, right)),
        both_lose=sum(not a and not b for a, b in zip(left, right)),
        difference_pp=100 * (gained - lost) / n,
        ci95_pp=[100 * float(lo), 100 * float(hi)],
        exact_p=p,
    )


def report(args, plan):
    results, models = {}, {}
    plan_id = digest(args.out / "plan.json")
    seeds = [{"seed": seed} for seed in plan["test"]]
    for arm in ARMS:
        folder = args.out / f"eval-{arm}"
        checkpoint = digest(model_path(args.out, arm))
        rows = [read_json(folder / f"{i:05d}-0.json") for i in range(len(plan["test"]))]
        if any(
            (r["seed"], r["index"], r["plan_id"], r["checkpoint"]) != (s, i, plan_id, checkpoint)
            for i, (s, r) in enumerate(zip(plan["test"], rows))
        ):
            raise ValueError(f"Wrong seed or policy in {folder}")
        results[arm] = [r["victory"] for r in rows]
        for pair, row in zip(seeds, rows):
            pair[arm] = dict(win=row["victory"], floor=row["floor"], status=row["status"])
        models[arm] = dict(
            wins=sum(results[arm]),
            runs=len(rows),
            technical=dict(Counter(r["status"] for r in rows if r["status"] != "complete")),
            reached_act2=sum(r["act"] >= 1 for r in rows),
            reached_act3=sum(r["act"] >= 2 for r in rows),
            first_act3_boss=sum(r["first_act3_boss"] for r in rows),
            checkpoint=checkpoint,
        )
    pairs = {f"{a}-{b}": paired(results[a], results[b]) for a, b in [plan["primary"], *plan["secondary"]]}
    result = dict(
        plan_id=plan_id,
        game_version=plan["game_version"],
        models=models,
        paired=pairs,
        training={arm: read_json(args.out / f"fit-{arm}.json") for arm in ARMS if arm != "original"},
        per_seed=seeds,
    )
    atomic_json(args.out / "results.json", result)
    print(json.dumps({"models": models, "paired": pairs}, indent=2))
