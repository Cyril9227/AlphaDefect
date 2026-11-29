"""Preference updates from paired full-run outcomes, with independent head trust regions."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite

import numpy as np
import torch
from torch.nn import functional as F

from fork_update import group_data, group_summary, menu_terms


ALGORITHM = "paired-preference-v1"
TERMS = ("preference", "weighted_behavior_kl", "weighted_anchor_kl")


def pair_preference_loss(old_pair, new_pair, returns, beta):
    difference = returns[:, 0] - returns[:, 1]
    reference = (old_pair[:, 0] - old_pair[:, 1]).detach()
    margin = (new_pair[:, 0] - new_pair[:, 1]) - reference
    return difference.abs() * F.softplus(-beta * difference.sign() * margin)


def fit_head(module, saved_state, rows, families, informative, terms, plan, lr, rng):
    """Fit a single disjoint set of policy parameters. A rejected step rolls back its Adam moments too."""
    n = len(rows)
    signals = int(informative[rows].sum())
    history = dict(
        groups=n,
        informative=signals,
        accepted_epochs=0,
        optimizer_steps=0,
        behavior_kl=0.0,
        preference_loss=None,
        epochs=[],
    )
    if not signals:
        return history, saved_state

    module.requires_grad_(True)
    named = dict(module.named_parameters())
    params = list(named.values())
    optimizer = torch.optim.Adam(params, lr=lr)
    if saved_state is not None:
        if list(saved_state["parameters"].items()) != [(name, list(p.shape)) for name, p in named.items()]:
            raise ValueError("Saved Adam parameters differ from this policy head")
        optimizer.load_state_dict(deepcopy(saved_state["adam"]))
        for group in optimizer.param_groups:
            group["lr"] = lr

    size = plan["minibatch"]
    behavior_weight, anchor_weight = plan["behavior_kl_weight"], plan["anchor_kl_weight"]
    weights = (n / signals, behavior_weight, anchor_weight)

    def measure():
        # Accumulate the three full-dataset gradients before taking norms. The
        # preference denominator counts informative forks; both KLs cover every menu.
        loss_parts = []
        gradients = [[torch.zeros_like(p) for p in params] for _ in TERMS]
        divergences = []
        for start in range(0, n, size):
            pref, behavior, anchor = terms(rows[start : start + size])
            divergences.append(behavior.detach())
            batch_terms = []
            for col, (values, weight) in enumerate(zip((pref, behavior, anchor), weights)):
                term = values.sum() * (weight / n)
                batch_terms.append(term.detach())
                deriv = torch.autograd.grad(term, params, retain_graph=col < 2)
                for acc, grad in zip(gradients[col], deriv):
                    acc.add_(grad.detach())
            loss_parts.append(torch.stack(batch_terms))
        # Transfer the diagnostics once per pass. Keep the original float64 sum on the host.
        totals = torch.stack(loss_parts).cpu().numpy().sum(axis=0, dtype=np.float64)
        kl = torch.cat(divergences).cpu().numpy()
        kl_by_family = {str(k): float(kl[families[rows] == k].mean()) for k in sorted(set(families[rows]))}
        norms = torch.stack([torch.stack([v.norm() for v in grad]).norm() for grad in gradients]).tolist()
        if not np.isfinite(kl).all() or not np.isfinite(totals).all() or not all(map(isfinite, norms)):
            raise FloatingPointError("Non-finite preference fit statistics")
        return dict(
            loss=float(totals.sum()),
            **dict(zip(TERMS, totals.tolist())),
            behavior_kl=float(kl.mean()),
            kl_by_family=kl_by_family,
            gradient_norms=dict(zip(TERMS, norms)),
        )

    history["initial"] = measure()
    history["behavior_kl"] = history["initial"]["behavior_kl"]
    history["preference_loss"] = history["initial"]["preference"]
    for epoch in range(plan["epochs"]):
        saved_params = [p.detach().clone() for p in params]
        saved_adam = deepcopy(optimizer.state_dict())
        order = rng.permutation(rows)
        for start in range(0, n, size):
            values = terms(order[start : start + size])
            # Under uniform shuffling this estimates the informative-only mean,
            # including in minibatches with zero informative pairs.
            loss = sum(weight * value.mean() for weight, value in zip(weights, values))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite preference loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
        metrics = measure()
        accepted = (
            metrics["behavior_kl"] <= plan["max_kl"]
            and max(metrics["kl_by_family"].values()) <= plan["max_family_kl"]
        )
        history["epochs"].append(dict(epoch=epoch + 1, accepted=accepted, **metrics))
        if not accepted:
            with torch.no_grad():
                for param, previous in zip(params, saved_params):
                    param.copy_(previous)
            optimizer.load_state_dict(saved_adam)
            break
        history["accepted_epochs"] += 1
        history["optimizer_steps"] += (n + size - 1) // size
        history["behavior_kl"] = metrics["behavior_kl"]
        history["preference_loss"] = metrics["preference"]

    optimizer.zero_grad(set_to_none=True)
    module.requires_grad_(False)
    state = optimizer.state_dict()
    for buffers in state["state"].values():
        for key, value in buffers.items():
            if torch.is_tensor(value):
                buffers[key] = value.detach().cpu()
    return history, dict(parameters={name: list(p.shape) for name, p in named.items()}, adam=state)


def fit_preferences(net, anchor, worlds, branches, plan, round_no, device, previous_states=None):
    if plan["algorithm"] != ALGORITHM or plan["preference_beta"] <= 0:
        raise ValueError("Invalid preference objective")
    data, old, actions, outcomes, families, excluded = group_data(worlds, branches)
    family = np.asarray(families)
    info = group_summary(data, outcomes, families, excluded)
    net.requires_grad_(False)
    informative = outcomes[:, 0] != outcomes[:, 1]
    states = {"strategy": None, "boss_potion": None} if previous_states is None else previous_states.copy()
    if states.keys() != {"strategy", "boss_potion"}:
        raise ValueError("Incomplete per-head Adam checkpoint")
    info.update(
        algorithm=ALGORITHM,
        heads={},
        optimizer_steps=0,
        optimizer_restored={k: v is not None for k, v in states.items()},
    )

    def terms(idx):
        cur, behavior, anchored, _ = menu_terms(net, anchor, data, old, idx, device)
        chosen = torch.as_tensor(actions[idx], device=device)
        before = torch.as_tensor(old[data.cand_off[idx, None] + actions[idx]], device=device)
        pref = pair_preference_loss(
            before,
            cur.gather(1, chosen),
            torch.as_tensor(outcomes[idx], device=device),
            plan["preference_beta"],
        )
        return pref, behavior, anchored

    with torch.no_grad():
        errors = [
            menu_terms(net, anchor, data, old, idx, device)[-1].item()
            for idx in np.array_split(
                np.arange(len(data)), (len(data) + plan["minibatch"] - 1) // plan["minibatch"]
            )
        ]
    if not np.isfinite(errors).all() or max(errors) > 0.002:
        raise RuntimeError(f"Recorded policy mismatch before fitting: {errors}")
    info["initial_logp_error"] = max(errors)
    for index, (name, module, lr) in enumerate(
        (
            ("strategy", net.cand_mlp_m, plan["strategy_lr"]),
            ("boss_potion", net.boss_potion, plan["potion_lr"]),
        )
    ):
        rows = np.flatnonzero(family == "boss_potion" if name == "boss_potion" else family != "boss_potion")
        history, states[name] = fit_head(
            module,
            states[name],
            rows,
            family,
            informative,
            terms,
            plan,
            lr,
            np.random.default_rng([plan["seed"], round_no, index]),
        )
        info["heads"][name] = history
        info["accepted_epochs_" + name] = history["accepted_epochs"]
        info["optimizer_steps"] += history["optimizer_steps"]
    info["behavior_kl"] = sum(h["groups"] * h["behavior_kl"] for h in info["heads"].values()) / len(data)
    return info, states
