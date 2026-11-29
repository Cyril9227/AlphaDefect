"""Main learner loop: starts actors, collects trajectories, runs PPO updates, publishes weights, logs metrics, saves checkpoints.

  ../.venv/bin/python -I -m sts2rl.train --actors 2 --envs-per-actor 6 --total-steps 2000000
"""
from __future__ import annotations

import contextlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sts2env.protocol import FORMAT_VERSION, DecisionKind, TokenKind, Zone, format_for

import threading

from .actor import DECK_BINS, MODE_COMBAT, MODE_RUN, deck_bin, merge_counts, run_actor
from .evaluator import run_evaluator
from .resources import start_sampler
from .solver_pool import LabelStats
from .config import TrainConfig
from .distill import DistillBuffer
from .features import Ragged, collate_ragged
from .grpo import policy_advantages, prepare_group
from .optimization import scheduled_learning_rate
from .reporting import training_progress
from .catalog import Catalog
from .model import CO_POT_SLOTS, CombatOutcomeHeads, PolicyValueNet, checkpoint_content_names, load_state, packed_meta, use_tf32, zero_new_vocab
from .content import CATALOG_VERSION, remap_columns
from .muon import Muon, select as muon_select
from .search_kl import kl_loss as search_kl_loss
from .schedulefree import AdamScheduleFree
from . import winprob_online as wpo

# Before checkpoints recorded the vocab size (vocab_n), the vocab was always v0.107.1's 1,873 entries
VOCAB_N_LEGACY = 1873


def publish(net, path: Path, version: int, progress: float, shaping: float = 0.0, extra: dict | None = None) -> None:
    """extra: other content sent to actors with the weights (win-prob potential model and coefficient, decision record 189)."""
    tmp = path.with_suffix(".tmp")
    torch.save({"version": version, "progress": progress, "shaping": shaping,
                "state": {k: v.detach().cpu() for k, v in net.state_dict().items()}, **(extra or {})}, tmp)
    os.replace(tmp, path)


def gae(values: np.ndarray, rewards: np.ndarray, gamma: float, lam: float, cut: np.ndarray | None = None, boot: float = 0.0,
        nv: np.ndarray | None = None, luck: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One trajectory or one full-run segment; boot = value of the step after the last (0 at game end, the next segment's first value for mid-run segments).
    Steps with cut True (off-policy steps changed by forced exploration): earlier advantages are truncated there, bootstrapping from its value.
    nv (luck correction, config.luck_cv, Ironclad decision record 20): for finite entries, the next value in δ is replaced by V̄ "under average luck";
    if luck is not None, accumulate [steps, Σluck, Σluck², Σδ², Σδ'²] (luck = real next value − V̄), stats only, no effect on results."""
    n = len(values)
    next_v = np.append(values[1:], boot)
    if nv is not None and len(nv) == n and (m := np.isfinite(nv)).any():
        if luck is not None:
            lk = next_v[m] - nv[m]
            d0 = rewards[m] + gamma * next_v[m] - values[m]
            luck[0] += int(m.sum()); luck[1] += float(lk.sum()); luck[2] += float((lk * lk).sum())
            luck[3] += float((d0 * d0).sum()); luck[4] += float(((d0 - gamma * lk) ** 2).sum())
        next_v = np.where(m, nv, next_v)
    delta = rewards + gamma * next_v - values
    adv = np.zeros(n, np.float32); acc = 0.0
    for i in range(n - 1, -1, -1):
        acc = delta[i] + gamma * lam * acc
        adv[i] = acc
        if cut is not None and cut[i]:
            acc = 0.0
    return adv, adv + values


# Gradient decomposition (diagnostic): trunk = parts shared by policy and value (encoder and embeddings, pooling, binding networks, etc.); these prefixes are the heads and value-only privileged channels
_HEAD_PREFIX = ("cand_mlp", "value_mlp", "value_hl", "value_aux", "phi_mlp", "priv_", "fut_", "act_emb", "cand_id_emb", "cand_feat", "none_ref", "cand_v19")


def grad_decomp_step(net, terms: dict, acc: dict) -> None:
    """One minibatch: gradient of each loss term w.r.t. trunk params, accumulating norms, cosine with the policy gradient, and cosine with the total gradient (share along the total gradient direction)."""
    trunk = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith(_HEAD_PREFIX)]
    g = {}
    for k, t in terms.items():
        gs = torch.autograd.grad(t, trunk, retain_graph=True, allow_unused=True)
        g[k] = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1).float() for x, p in zip(gs, trunk)])
    tot = g["total"]; pol = g["policy"]
    for k, v in g.items():
        a = acc.setdefault(k, [0.0, 0.0, 0.0, 0.0])
        a[0] += float(v.norm()); a[1] += float(F.cosine_similarity(v, pol, 0)) if k != "policy" else 1.0
        a[2] += float(F.cosine_similarity(v, tot, 0)); a[3] += float((v @ tot) / (tot @ tot).clamp(min=1e-30))
    acc["n"] += 1


def grad_decomp_report(acc: dict, version: int) -> dict:
    n = acc["n"]
    return {"version": version, "minibatches": n,
            "terms": {k: {"trunk_grad_norm": round(a[0] / n, 5), "cos_with_policy": round(a[1] / n, 4), "cos_with_total": round(a[2] / n, 4),
                          "share_of_total": round(a[3] / n, 4)} for k, a in acc.items() if k != "n"}}


def ppg_aux_phase(net, fwd, opt, buf: list[dict], cfg, device, own_clip, hl_coef_cur: float, w_scalar: float) -> dict:
    """Auxiliary phase of phasic policy gradient (decision record 266): buf holds {"data", "ret", auxiliary labels} from recent versions. First record policy log probs in fixed chunks,
    then train cfg.ppg_epochs passes of: value loss (as in PPO: scalar MSE x w_scalar, categorical cross-entropy x hl_coef_cur, auxiliary heads) x vf_coef
    + ppg_beta_clone x KL(recorded policy ‖ current policy). Grad accumulation, clipping and non-finite skipping as in PPO. Returns stats."""
    t0 = time.time()
    data = Ragged.concat([x["data"] for x in buf]); n = len(data)
    per = {"ppo_ret": np.concatenate([x["ret"] for x in buf])}
    if any("value_mode" in x for x in buf):
        per["value_mode"] = np.concatenate([x.get("value_mode", x["data"].modes()) for x in buf])
    if cfg.model.combat_aux:
        for k in ("aux_m", "aux_win", "aux_hp"):
            per[k] = np.concatenate([x[k] for x in buf])
    size = cfg.minibatch
    perm = np.concatenate([np.sort(c) for c in np.array_split(np.random.permutation(n), max(1, -(-n // size)))])
    old = []
    net.eval()
    with torch.no_grad():
        for _, b in minibatches(data, perm, size, device, None, per, packed=net.fast, workers=cfg.collate_workers):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                lg = fwd(b)[0]
            old.append(F.log_softmax(lg.float(), -1).cpu())
    net.train()
    acc_n = max(1, int(cfg.grad_accum)); n_mb = len(old)
    sums = torch.zeros(3, device=device); cnt = 0; skipped = 0
    for _ in range(cfg.ppg_epochs):
        k_mb = 0
        for j, (_, b) in enumerate(minibatches(data, perm, size, device, None, per, packed=net.fast, workers=cfg.collate_workers)):
            R = b["ppo_ret"]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                logits, v, _phi, ex = fwd(b)
            lp = F.log_softmax(logits.float(), -1); olp = old[j].to(device)
            kl = (olp.exp() * (olp - lp)).nan_to_num(0.0, 0.0, 0.0).sum(-1).mean()
            v = v.float()
            if cfg.model.value_hl:
                l_v = w_scalar * F.mse_loss(ex["v_scalar"].float(), R) + hl_coef_cur * (-(hl_target(R, net.hl_edges, cfg.hl_sigma) * F.log_softmax(ex["hl_logits"].float(), -1)).sum(-1).mean())
            else:
                l_v = F.mse_loss(v, R)
            loss = cfg.vf_coef * l_v + cfg.ppg_beta_clone * kl
            if cfg.model.combat_aux:
                am = b["aux_m"]; na = am.sum().clamp(min=1); ao = ex["aux"].float()
                loss = loss + cfg.aux_coef * ((F.binary_cross_entropy_with_logits(ao[:, 0], b["aux_win"], reduction="none") * am).sum() / na
                                              + cfg.aux_hp_w * (((ao[:, 1] - b["aux_hp"]) ** 2) * am).sum() / na)
            if k_mb % acc_n == 0:
                opt.zero_grad(set_to_none=True); g_size = min(acc_n, n_mb - k_mb)
            (loss / g_size).backward(); k_mb += 1
            if k_mb % acc_n == 0 or k_mb >= n_mb:
                skipped += int(guarded_step(net, opt, cfg.max_grad_norm, own_clip).item())
            with torch.no_grad():
                sums += torch.stack([F.mse_loss(v, R), kl, loss.detach()]); cnt += 1
    net.eval()
    s = (sums / max(cnt, 1)).tolist()
    return {"ppg_steps": n, "ppg_loss_v": round(s[0], 5), "ppg_kl": round(s[1], 6), "ppg_loss": round(s[2], 5), "ppg_skipped": skipped,
            "ppg_seconds": round(time.time() - t0, 1)}


def hl_target(r: torch.Tensor, edges: torch.Tensor, sigma: float) -> torch.Tensor:
    """HL-Gauss soft labels (decision record 261): probability mass per bin of a normal centred on the return with std sigma x bin width; out-of-range returns are clipped to the ends, then normalized by the total in-range mass."""
    s = sigma * float(edges[1] - edges[0]) * 2 ** 0.5
    cdf = torch.special.erf((edges[None, :] - r.clamp(float(edges[0]), float(edges[-1]))[:, None]) / s)
    p = cdf[:, 1:] - cdf[:, :-1]
    return p / p.sum(-1, keepdim=True).clamp(min=1e-12)


LAG_BINS = 11

# Out-of-combat learning diagnostics (decision record 200, stats only): ppo_g groups (multi-option out-of-combat decisions as decision type x 2 + swapped; Ancient three-choice separately as DIAG_ANCIENT + swapped,
# decision record 202), each accumulating the DIAG_COLS items per group per pass
DIAG_COMBAT, DIAG_SINGLE, DIAG_ANCIENT = 32, 33, 34
DIAG_COMBAT_F = DIAG_ANCIENT + 2         # combat steps swapped by combat-directed exploration (decision record 238)
DIAG_N = DIAG_COMBAT_F + 1
DIAG_COLS = ("n", "r", "r2", "clip", "extreme", "lp", "lp_pos", "n_pos", "lp_neg", "n_neg", "cut_pos", "cut_neg")


def macro_diag(d: np.ndarray) -> dict:
    """d: [passes, groups, cols]. Returns {decision type: {"pi": [...], "forced": [...]}}; combat steps under "COMBAT" (combat-directed swaps under forced), Ancient three-choice under "ANCIENT" (no longer in EVENT).
    Each item [steps, mean ratio, clip fraction, effective sample fraction, fraction with ratio < 0.5 or > 2, first-pass mean log prob, log-prob change of positive-advantage steps, of negative-advantage steps,
    fraction of positive-advantage steps whose policy gradient was actually clipped, same for negative]. Clip fraction only checks whether the ratio is out of bounds; actual clipping depends on the advantage sign (eleventh external review, decision record 204):
    with positive advantage and ratio > 1 + ε, or negative advantage and ratio < 1 − ε, min(r·A, clip(r)·A) takes the clipped side and the step has no gradient.
    Ratio, clip and effective samples use the first pass (params still near pre-update, so the ratio is the π/μ importance weight); effective sample fraction = (Σr)² / Σr² / steps.
    Change = last-pass minus first-pass mean log prob (params move in both; check direction and size: positive advantages should rise, negative should fall)."""
    f, l = d[0], d[-1]
    r4 = lambda x: None if x is None else round(float(x), 4)

    def row(g: int) -> list | None:
        n = f[g, 0]
        if n < 1:
            return None
        dp = l[g, 6] / max(l[g, 7], 1) - f[g, 6] / f[g, 7] if f[g, 7] > 0 else None
        dn = l[g, 8] / max(l[g, 9], 1) - f[g, 8] / f[g, 9] if f[g, 9] > 0 else None
        return [int(n), r4(f[g, 1] / n), r4(f[g, 3] / n), r4(f[g, 1] ** 2 / max(f[g, 2], 1e-12) / n), r4(f[g, 4] / n), r4(f[g, 5] / n), r4(dp), r4(dn),
                r4(f[g, 10] / f[g, 7]) if f[g, 7] > 0 else None, r4(f[g, 11] / f[g, 9]) if f[g, 9] > 0 else None]
    out = {}
    for k in range(DIAG_COMBAT // 2):
        e = {lab: x for lab, x in (("pi", row(2 * k)), ("forced", row(2 * k + 1))) if x is not None}
        if e:
            out[DecisionKind(k).name if k in DecisionKind._value2member_map_ else str(k)] = e
    if e := {lab: x for lab, x in (("pi", row(DIAG_ANCIENT)), ("forced", row(DIAG_ANCIENT + 1))) if x is not None}:
        out["ANCIENT"] = e
    if e := {lab: x for lab, x in (("pi", row(DIAG_COMBAT)), ("forced", row(DIAG_COMBAT_F))) if x is not None}:
        out["COMBAT"] = e
    return out


def cur_key(item: dict) -> str:
    """Category for curriculum stats (decision record 197): full runs are run (mid-run starts: mid); combat practice by slot, Boss practice further by act and chain, second Boss, mid-run deck challenge;
    real states and random builds split into normal and elite fights."""
    if item["mode"] == MODE_RUN:
        return "mid" if item.get("start_act") else "run"
    slot = item.get("slot") or "progress"
    if slot == "boss":
        a = int(item.get("act") or 0) + 1
        return f"boss{a}" + ("_chain" if item.get("chain") else "_second" if item.get("second") else "_probe" if item.get("probe") else "")
    return f"{slot}_{str(item.get('room') or '').lower()}" if slot in ("act1", "act2", "act3", "mix") else slot


def intake_stats(items: list[dict], runs: list[dict]) -> dict:
    """(Decision record 168, stats only, no effect on learning) Whether each full-run step was trained on, and where forced-exploration swaps went. items = full-run trajectories received in this batch
    (incl. mid-run segments when segmented), runs = full runs ending in this batch; both include fully stale untrained ones.
    run_fresh_act: per act [steps received, steps trained], act taken from that step's observation (run_lag_act was replaced by lag_split since decision record 197); run_fresh_kind: out-of-combat decisions by type [received, trained, swapped, swapped and trained];
    explore_td: one-step difference along the out-of-combat decision sequence (reward between decisions + next decision's value − this value; next value 0 at game end)
    by type [steps, total]; keys "forced:type" for swapped steps, "natural:type" for the rest (Ancients counted in EVENT);
    explore_runs: [games, total floors, wins]; "none" for games without swaps, other keys for games with swaps of that category (categories as explore_probs)."""
    fresh_act = [[0, 0] for _ in range(3)]
    fresh_kind: dict[str, list[int]] = {}
    td: dict[str, list[float]] = {}
    out_runs: dict[str, list[int]] = {}
    for t in items:
        hd = t["ragged"].header
        act = np.clip(hd[:, 6], 0, 2); fr = t["fresh"]; macro = t["macro"]
        forced = t["forced"] if t.get("forced") is not None and len(t["forced"]) == t["len"] else np.zeros(t["len"], bool)
        for a in range(3):
            m = act == a
            fresh_act[a][0] += int(m.sum()); fresh_act[a][1] += int((m & fr).sum())
        idx = np.flatnonzero(macro)
        csum = np.concatenate([[0.0], np.cumsum(t["rewards"], dtype=np.float64)])
        for j, i in enumerate(idx):
            name = DecisionKind(int(hd[i, 1])).name
            c = fresh_kind.setdefault(name, [0, 0, 0, 0])
            c[0] += 1; c[1] += int(fr[i]); c[2] += int(forced[i]); c[3] += int(forced[i] and fr[i])
            nxt = idx[j + 1] if j + 1 < len(idx) else len(t["rewards"])
            d = csum[nxt] - csum[i] + (float(t["values"][nxt]) if nxt < len(t["values"]) else t.get("boot", 0.0)) - float(t["values"][i])
            s = td.setdefault(("forced:" if forced[i] else "natural:") + name, [0, 0.0]); s[0] += 1; s[1] += d
    for t in runs:
        kinds = [k[8:] for k, n in t["choices"].items() if k.startswith("EXPLORE:") and n > 0] or ["none"]
        for k in kinds:
            r = out_runs.setdefault(k, [0, 0, 0]); r[0] += 1; r[1] += int(t["floor"]); r[2] += int(t["win"])
    return {"run_fresh_act": fresh_act, "run_fresh_kind": fresh_kind,
            "explore_td": {k: [n, round(s, 3)] for k, (n, s) in td.items()}, "explore_runs": out_runs}


def fight_cuts(header: np.ndarray, at_map: bool = False) -> np.ndarray:
    """True at the first step after each fight (decision record 270, combat_fight_boot): previous step in combat (header 11) and this one not, or floor (7) or
    chain fight index (23) changed. Used as gae's cut: combat advantages are truncated here, the last combat step bootstrapping from this (post-fight) step's value.
    at_map (combat_fight_boot_map, Fool decision record 8): move the cut from the first post-fight step to the first post-fight route choice (header 1 = MAP),
    or the next fight's first step (chain second fight, event-triggered fights), whichever comes first; if neither occurs in this segment, no cut (the segment end bootstraps from boot as usual).
    Out-of-combat values on reward and card-pick screens are locally biased (v10,016, 32 games: reward screens 0.07-0.25 below the fight's last step, recovering afterwards),
    so bootstrapping at the first post-fight step made the finishing blow absorb the whole dip and stalling looked better (the Leaf Slime standoff); cutting at route choice lets the dip and recovery cancel out."""
    n = len(header)
    out = np.zeros(n, bool)
    if n > 1:
        inc = header[:, 11] != 0
        key_same = (header[1:, 7] == header[:-1, 7]) & (header[1:, 23] == header[:-1, 23])
        out[1:] = inc[:-1] & (~inc[1:] | ~key_same)
        if at_map:
            ends = np.flatnonzero(out)
            stops = np.flatnonzero((header[:, 1] == DecisionKind.MAP) | inc)    # if the first post-fight step is already in the next fight, stop there
            pos = np.searchsorted(stops, ends)
            out[:] = False
            out[stops[pos[pos < len(stops)]]] = True
    return out


def fight_spans(header: np.ndarray) -> list[tuple[int, int, int]]:
    """Fights in a full-run segment that ended and whose post-fight cut point (fight_cuts' at_map rule) is within the segment: (first combat step, last combat step, act).
    If the segment starts in combat, the first combat step is 0."""
    n = len(header)
    if n < 2:
        return []
    inc = header[:, 11] != 0
    key_same = (header[1:, 7] == header[:-1, 7]) & (header[1:, 23] == header[:-1, 23])
    end = np.zeros(n, bool)
    end[1:] = inc[:-1] & (~inc[1:] | ~key_same)
    start = np.zeros(n, bool)
    start[0] = inc[0]
    start[1:] = inc[1:] & (~inc[:-1] | ~key_same)
    starts = np.flatnonzero(start)
    stops = np.flatnonzero((header[:, 1] == DecisionKind.MAP) | inc)
    out = []
    for e in np.flatnonzero(end):
        if np.searchsorted(stops, e) >= len(stops):
            continue
        last = int(e) - 1
        out.append((int(starts[np.searchsorted(starts, last, side="right") - 1]), last, int(header[last, 6])))
    return out


def fight_end_center(trajs, advs, rets, cuts, gl: float, min_n: int = 32) -> dict:
    """combat_fight_center (Fool decision record 8, needs combat_fight_boot and combat_fight_boot_map): across this batch's full runs, average the advantage of each fight's last step
    (from the finishing blow to the first post-fight route choice) per act, and subtract mean x (γλ)^(steps to the last step) from that fight's step advantages and value targets.
    If the two value heads agree this mean is 0; any nonzero part is a systematic gap between the combat and out-of-combat value heads at fight end, which varies with "finishing in how many steps"
    and biases toward finishing early / late (v10,016: cutting at the first post-fight step gave act 1 −0.13, act 1/2 Bosses −0.21 to −0.26; cutting at route choice gave acts 2/3 +0.05 to +0.16).
    Only the mean is subtracted, no added variance; acts with fewer than min_n fights are untouched. cuts are each trajectory's gae cuts (if the fight has a cut, only steps at and after it change).
    Returns {act: [fights, mean]} (mean before subtraction, for dashboard and log)."""
    spans = []
    for k, t in enumerate(trajs):
        if t.get("deferred") or t["mode"] != MODE_RUN:
            continue
        for s, last, act in fight_spans(t["ragged"].header):
            cin = np.flatnonzero(cuts[k][s:last + 1])
            spans.append((k, s + (int(cin[-1]) if len(cin) else 0), last, act))
    by: dict[int, list[float]] = {}
    for k, s, last, act in spans:
        by.setdefault(act, []).append(float(advs[k][last]))
    mean = {a: float(np.mean(v)) for a, v in by.items() if len(v) >= min_n}
    for k, s, last, act in spans:
        m = mean.get(act)
        if m is None:
            continue
        w = (gl ** np.arange(last - s, -1, -1)).astype(np.float32) * m
        advs[k][s:last + 1] -= w
        rets[k][s:last + 1] -= w
    return {int(a): [len(v), round(float(np.mean(v)), 4)] for a, v in sorted(by.items())}


def gae_macro(values: np.ndarray, rewards: np.ndarray, macro: np.ndarray, lam: float, adv: np.ndarray, ret: np.ndarray, cut: np.ndarray | None = None,
              boot: float = 0.0) -> None:
    """Out-of-combat decisions in full runs: advantages computed only along this decision sequence (γ=1), with all step rewards between two decisions (floors, Bosses, deck scoring)
    folded into the earlier decision, overwriting adv and ret for these steps directly. Combat steps keep per-step GAE.
    boot as in gae: when full runs are segmented the next segment always starts at a route decision, so its value is the value of the decision after this segment's last one."""
    idx = np.flatnonzero(macro)
    if not len(idx):
        return
    cs = np.concatenate([[0.0], np.cumsum(rewards, dtype=np.float64)])
    R = cs[np.append(idx[1:], len(rewards))] - cs[idx]
    v = values[idx].astype(np.float64)
    delta = R + np.append(v[1:], boot) - v
    acc = 0.0
    for j in range(len(idx) - 1, -1, -1):
        acc = delta[j] + lam * acc
        adv[idx[j]] = acc
        if cut is not None and cut[idx[j]]:
            acc = 0.0
    ret[idx] = adv[idx] + values[idx]


def macro_defer(item: dict, pending: dict, version: int, cfg) -> dict | None:
    """Cross-segment out-of-combat advantages (decision record 255): move this segment's out-of-combat decisions into pending (removing them from this segment's trained steps); when the run's last segment arrives,
    compute λ advantages and targets along the whole out-of-combat chain (γ = 1, rewards between decisions folded into the earlier one, as in gae_macro) and return a "deferred trajectory" of out-of-combat steps only,
    with staleness judged by macro_defer_lag. Returns None before the last segment."""
    idx = np.flatnonzero(item["macro"])
    gid = item["gid"]
    if len(idx):
        cs = np.concatenate([[0.0], np.cumsum(item["rewards"], dtype=np.float64)])
        mu_ok = item.get("logp_mu") is not None and len(item["logp_mu"]) == item["len"]
        forced = item["forced"] if item.get("forced") is not None and len(item["forced"]) == item["len"] else np.zeros(item["len"], bool)
        anc = item["anc"] if item.get("anc") is not None and len(item["anc"]) == item["len"] else np.zeros(item["len"], bool)
        piece = {"ragged": item["ragged"].select(idx), "actions": item["actions"][idx], "logp": item["logp"][idx],
                 "logp_mu": (item["logp_mu"] if mu_ok else item["logp"])[idx], "forced": forced[idx], "anc": anc[idx],
                 "values": item["values"][idx], "R": cs[np.append(idx[1:], item["len"])] - cs[idx], "vers": item["vers"][idx],
                 "sig": item["sig"][idx] if item.get("sig") is not None and len(item["sig"]) == item["len"] else np.zeros(len(idx), np.int64)}
        if cfg.macro_seg_adv:       # per-segment bootstrapping (decision record 269): compute this segment's out-of-combat advantages now without crossing segments; boot is 0 for the last segment
            a_ = np.zeros(len(idx), np.float32); r_ = np.zeros(len(idx), np.float32)
            gae_macro(piece["values"], piece["R"].astype(np.float32), np.ones(len(idx), bool), cfg.macro_lam, a_, r_, piece["forced"],
                      float(item.get("boot", 0.0)))
            piece["adv"], piece["ret"] = a_, r_
        item["fresh"][idx] = False
    else:
        piece = None
    ent = pending.setdefault(gid, [time.time(), []])
    ent[0] = time.time()
    if piece is not None:
        ent[1].append(piece)
    if item.get("segment"):
        return None
    pieces = pending.pop(gid)[1]
    if not pieces:
        return None
    cat = lambda k: np.concatenate([p[k] for p in pieces])
    v, R, forced = cat("values"), cat("R"), cat("forced")
    n = len(v)
    if cfg.macro_seg_adv:
        adv, ret = cat("adv"), cat("ret")
    else:
        adv = np.zeros(n, np.float32); ret = np.zeros(n, np.float32)
        gae_macro(v, R.astype(np.float32), np.ones(n, bool), cfg.macro_lam, adv, ret, forced, 0.0)
    vers = cat("vers")
    return {"deferred": True, "segment": True, "mode": MODE_RUN, "remote": item.get("remote", False), "len": n,
            "ragged": Ragged.concat([p["ragged"] for p in pieces]), "actions": cat("actions"), "logp": cat("logp"), "logp_mu": cat("logp_mu"),
            "forced": forced, "anc": cat("anc"), "values": v, "rewards": R.astype(np.float32), "vers": vers, "macro": np.ones(n, bool),
            "adv": adv, "ret": ret, "boot": 0.0, "sig": cat("sig"),
            "fresh": (version - vers >= 0) & (version - vers <= cfg.macro_defer_lag)}


def group_release(members: list, version: int, cfg, acc: dict, c: float = 1.0) -> list[dict]:
    """Same-seed group collection (decision record 267): once a group's deferred out-of-combat trajectories (macro_defer results; None for games without out-of-combat steps) are all in,
    each step's advantage minus c x the mean original advantage of other group games at the same state (same frame signature); steps without peers unchanged. Other games' play doesn't depend on this step's action,
    so the baseline adds no bias: steps where group games chose the same cancel out (no comparison possible), steps where they differ become paired comparisons.
    c is the control-variate coefficient: subtracting uncorrelated peer advantages only adds noise, so the learner estimates Σ A·m / Σ m² (m = peer mean) from previous versions, clipped to [0, 1],
    as a per-version EMA (in the smoke test the variance ratio dropped once and rose once across two versions, see decision record 267).
    Staleness is re-judged by macro_defer_lag (waiting for the group adds versions). acc accumulates: groups, complete groups, out-of-combat steps, steps with peers, total peers,
    sum of squared advantages before/after adjustment on steps with peers, Σ A·m and Σ m², and each game's first peerless out-of-combat step index and floor."""
    ms = [d for d in members if d is not None]
    acc["groups"] = acc.get("groups", 0) + 1
    acc["full"] = acc.get("full", 0) + int(len(members) >= cfg.run_group)
    if not ms:
        return []
    by_sig: dict[int, list[tuple[int, float]]] = {}
    for i, d in enumerate(ms):
        for s_, a_ in zip(d["sig"].tolist(), d["adv"].tolist()):
            if s_:
                by_sig.setdefault(s_, []).append((i, a_))
    for i, d in enumerate(ms):
        raw = d["adv"].copy(); first = None
        for j, s_ in enumerate(d["sig"].tolist()):
            peers = [a_ for k, a_ in by_sig.get(s_, ()) if k != i] if s_ else []
            if peers:
                m_ = float(np.mean(peers))
                d["adv"][j] = raw[j] - c * m_
                acc["am"] = acc.get("am", 0.0) + float(raw[j]) * m_; acc["mm"] = acc.get("mm", 0.0) + m_ * m_
                acc["peer_steps"] = acc.get("peer_steps", 0) + 1; acc["peers"] = acc.get("peers", 0) + len(peers)
                acc["sq_raw"] = acc.get("sq_raw", 0.0) + float(raw[j]) ** 2; acc["sq_adj"] = acc.get("sq_adj", 0.0) + float(d["adv"][j]) ** 2
            elif first is None:
                first = j
        acc["steps"] = acc.get("steps", 0) + len(raw)
        if first is not None and len(ms) > 1:
            acc.setdefault("div_idx", []).append(first)
            acc.setdefault("div_floor", []).append(int(d["ragged"].header[first, 7]))
        d["fresh"] = (version - d["vers"] >= 0) & (version - d["vers"] <= cfg.macro_defer_lag)
    return ms


def save_checkpoint(path: Path, net, opt, cfg, version: int, progress: float, total_steps: int, phi_steps: int = 0, vocab_n: int = 0,
                    extra: dict | None = None) -> None:
    """Write to a temp file then rename, so termination mid-write never leaves a corrupt checkpoint. vocab_n is the vocab size at the time, used to find IDs added by game updates.
    Not saved if params contain NaN or inf, keeping the previous one (from v68,160 on 2026-10-29 everything became NaN and the crash saved the broken model, decision record 173)."""
    if not params_finite(net):
        print(f"Version {version} contains non-finite parameters; keeping the previous checkpoint", flush=True)
        return
    tmp = path.with_suffix(".tmp")
    torch.save({"version": version, "progress": progress, "total_steps": total_steps, "phi_steps": phi_steps, "vocab_n": vocab_n, "obs_format": format_for(cfg.character), "state": net.state_dict(),
                "content_names": list(getattr(net, "content_names", ())), "catalog_version": CATALOG_VERSION,
                "opt": opt.adam_state_dict() if hasattr(opt, "adam_state_dict") else opt.state_dict(),     # with schedule-free, saved in a form plain Adam can also load
                "config": cfg.to_dict(), **(extra or {})}, tmp)
    os.replace(tmp, path)


def params_finite(net) -> bool:
    return bool(torch.stack([p.detach().isfinite().all() for p in net.parameters()]).all())


def guarded_step(net, opt, max_norm: float, own: list | None = None) -> torch.Tensor:
    """Clip gradients and take one step; skipped if the gradient norm is non-finite (NaN, inf), leaving params and Adam state unchanged (decision record 173).
    Fused Adam skips via found_inf (same mechanism as the mixed-precision GradScaler), so the host doesn't wait for the GPU; unfused (CPU debugging) checks synchronously.
    own: param groups clipped separately (categorical value head, combat auxiliary heads, decision record 261 addendum 2), excluded from the global norm: their gradients are large,
    and including them would make global clipping shrink the policy gradient in almost every minibatch. Returns 1.0 (skipped) or 0.0 on the GPU.
    opt.muon (Regent decision record 25): if present, Muon first updates its 2D weights (also skipped on bad), then those params' grads are cleared so fused Adam skips them."""
    sep = {id(p) for g in (own or []) for p in g}
    gn = torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if id(p) not in sep] if sep else net.parameters(), max_norm)
    for g in own or []:
        gn = gn + 0.0 * torch.nn.utils.clip_grad_norm_(g, max_norm)       # only so non-finite values also count as a skip
    guarded_step.last_gn = gn.detach()      # pre-clip gradient norm (for training health stats, decision record 220)
    bad = (~torch.isfinite(gn)).float()
    muon = getattr(opt, "muon", None)
    if muon is not None:
        muon.step(1.0 - bad)
        for p in muon.params:
            p.grad = None
    if opt.defaults.get("fused"):
        opt.found_inf = bad
        try: opt.step()
        finally: del opt.found_inf
    elif not bad.item():
        opt.step()
    return bad


def _health_groups(net) -> dict[str, list[torch.nn.Parameter]]:
    """Param groups for training health stats (decision record 220): encoder per layer, four heads, ID embeddings, everything else as one group."""
    g: dict[str, list] = {}
    for name, p in net.named_parameters():
        if name.startswith("encoder.layers."):
            k = "L" + name.split(".")[2]
        elif name.startswith("fut_"):       # pre-generated run content networks (decision record 259), shown on the dashboard to check they learn
            k = "fut"
        else:
            k = next((h for h in ("cand_mlp_m", "cand_mlp", "value_mlp_m", "value_mlp", "value_hl_m", "value_hl", "value_aux", "id_emb", "aux_emb", "cand_id_emb")
                      if name.startswith(h + ".")), "other")
        g.setdefault(k, []).append(p)
    return g


def explained_variance(v: np.ndarray, r: np.ndarray) -> float | None:
    """1 − Var(return − value) / Var(return); None with too few samples or no return variance."""
    if len(r) < 2 or float(np.var(r)) <= 0:
        return None
    return round(1.0 - float(np.var(r - v)) / float(np.var(r)), 4)


def minibatches(data: Ragged, perm: np.ndarray, size: int, device, timing: dict | None = None, per_step: dict | None = None, packed: bool = False,
                workers: int = 1):
    """Background thread collates batches and copies them to GPU, overlapping with the current minibatch's compute (collation is ~12% of learning time).
    timing["wait"] accumulates main-thread wait for collation: clearly above 0 means collation can't keep up with the GPU.
    per_step: per-step arrays (actions, old log probs, advantages, etc.) sliced by the same indices and sent with the batch; packed: attach packed-attention offsets (model.packed_meta).
    On GPU (2026-10-28, decision record 158): copy into pinned memory, copy asynchronously on a separate stream, and have the main thread wait on an event, so the compute stream is free and the host never waits on the GPU.
    With workers > 1, threads collate in turn (minibatch j goes to thread j % workers) and the main thread takes them in order: after removing syncs learning got faster than single-threaded collation."""
    starts = list(range(0, len(perm), size))
    workers = max(1, min(workers, len(starts)))
    qs = [queue.Queue(maxsize=2) for _ in range(workers)]
    cuda = device.type == "cuda"

    def to_dev(v: np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(v))
        return t.pin_memory().to(device, non_blocking=True) if cuda else t.to(device)

    def work(w: int):
        q = qs[w]
        stream = torch.cuda.Stream(device) if cuda else None
        try:
            for s in starts[w::workers]:
                idx = perm[s:s + size]
                bt = collate_ragged(data.select(idx))
                d = dict(bt.__dict__)
                if packed:
                    d.update(packed_meta(bt.core_idx, bt.core_mask))
                for k, v in (per_step or {}).items():
                    d[k] = v[idx]
                with torch.cuda.stream(stream) if cuda else contextlib.nullcontext():
                    out = {k: (to_dev(v) if isinstance(v, np.ndarray) else [(to_dev(i), kg) for i, kg in v] if k == "groups" else v) for k, v in d.items()}
                    ev = None
                    if cuda:
                        ev = torch.cuda.Event(); ev.record(stream)
                q.put((idx, out, ev))
        except Exception as e:      # re-raised in the main thread
            q.put(e)
    for w in range(workers):
        threading.Thread(target=work, args=(w,), daemon=True).start()
    for j in range(len(starts)):
        t0 = time.time(); item = qs[j % workers].get()
        if timing is not None:
            timing["wait"] = timing.get("wait", 0.0) + time.time() - t0
        if isinstance(item, Exception):
            raise item
        idx, b, ev = item
        if ev is not None:      # the compute stream waits for the copy; tensors were allocated on the copy stream, so record their use on the compute stream to prevent early reuse by the caching allocator
            cur = torch.cuda.current_stream(device); cur.wait_event(ev)
            for v in b.values():
                if torch.is_tensor(v):
                    v.record_stream(cur)
                elif isinstance(v, list):
                    for t, _ in v:
                        t.record_stream(cur)
        yield idx, b


REMOTE_RANK0 = 100     # starting actor index on the remote collector (tools/remote/remote_actors.py), disjoint from local 0..actors-1, so RNG seeds differ too


class Feeder:
    """Background fetching: a thread keeps pulling trajectories from the actor queue (deserializing them; this used to run on the main thread, ~1.3 s per update on the 4090,
    serial with learning) into a local buffer that the main thread collates from directly, overlapping with the previous round of learning. The buffer is capped by item count (~prefetch batches); when full the thread waits,
    and actors are held back by queue backpressure as usual, so no extra stale data accumulates."""

    def __init__(self, src, cap_items: int):
        self.src, self.buf, self.stop = src, queue.Queue(maxsize=max(1, cap_items)), threading.Event()
        threading.Thread(target=self._run, daemon=True, name="feeder").start()

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                item = self.src.get(timeout=1.0)
            except queue.Empty:
                continue
            except Exception:        # queue broken (all actors exited, etc.): let the main thread raise
                import traceback
                item = ("error", -1, traceback.format_exc())
            while not self.stop.is_set():
                try:
                    self.buf.put(item, timeout=1.0); break
                except queue.Full:
                    continue

    def get(self, timeout: float):
        return self.buf.get(timeout=timeout)


PHI_BINS = 20


def phi_update(net, opt, items: list[dict], cfg, device):
    """One deck-scoring head training step; returns (logits, labels, loss, skipped).
    With cfg.phi_detach false (the original approach): gradients flow through the shared encoder and share the PPO Adam, changing policy and value representations
    and consuming Adam's PPO first-moment momentum (~90%), effectively an extra step at the end of each update.
    With it true (decision record 179): no encoder gradient, only the scoring head is updated (opt should be a separate optimizer over scoring-head params); trunk and main optimizer untouched."""
    vb = collate_ragged(Ragged.concat([x["view"] for x in items])).to(device)
    y = torch.tensor([x["y"] for x in items], dtype=torch.float32, device=device)
    if cfg.phi_detach:
        with torch.no_grad():
            h = net._encode(vb)[2]
        z = net.phi_mlp(h).squeeze(-1).float()
        model = net.phi_mlp
    else:
        z = net.deck_score(vb).float()
        model = net
    l_phi = F.binary_cross_entropy_with_logits(z, y)
    opt.zero_grad(set_to_none=True); (cfg.phi_coef * l_phi).backward()
    skip = int(guarded_step(model, opt, cfg.max_grad_norm).item())
    return z, y, l_phi, skip


@torch.no_grad()
def phi_holdout(net, items: list[dict], device) -> list[list]:
    """Scores of newly arrived scoring labels before training on them, per act: [samples, sum of squared errors, sum of actual scores, sum of squared actual scores, prediction bin counts for wins, for losses].
    The dashboard aggregates several updates to compute discrimination (AUC between win and loss predictions) and error reduction vs "predicting the act mean"; predictions binned by 0.05."""
    vb = collate_ragged(Ragged.concat([x["view"] for x in items])).to(device)
    pred = torch.sigmoid(net.deck_score(vb).float()).cpu().numpy()
    out = []
    for a in range(3):
        idx = [j for j, x in enumerate(items) if x["act"] == a]
        y = np.array([items[j]["y"] for j in idx], np.float64); p = pred[idx].astype(np.float64)
        bins = np.minimum((p * PHI_BINS).astype(int), PHI_BINS - 1)
        win = y >= 1.0
        out.append([len(idx), round(float(((p - y) ** 2).sum()), 4), round(float(y.sum()), 4), round(float((y ** 2).sum()), 4),
                    np.bincount(bins[win], minlength=PHI_BINS).tolist(), np.bincount(bins[~win], minlength=PHI_BINS).tolist()])
    return out


def main(argv=None):
    cfg = TrainConfig.from_args(argv)
    if cfg.grpo_group_size < 0 or cfg.grpo_group_size == 1:
        raise SystemExit("grpo_group_size must be 0 or at least 2")
    if cfg.opt_warmup < 0:
        raise SystemExit("opt_warmup cannot be negative")
    if not 0.0 <= cfg.grpo_practice_fraction <= 1.0:
        raise SystemExit("grpo_practice_fraction must be between 0 and 1")
    if not np.isfinite(cfg.grpo_return_std_floor) or cfg.grpo_return_std_floor < 0:
        raise SystemExit("grpo_return_std_floor must be finite and nonnegative")
    if not np.isfinite(cfg.grpo_gae_mix) or not 0.0 <= cfg.grpo_gae_mix <= 1.0:
        raise SystemExit("grpo_gae_mix must be between 0 and 1")
    if cfg.grpo_group_size and cfg.grpo_practice_fraction:
        run_envs = int(round(cfg.envs_per_actor * cfg.run_fraction))
        if run_envs >= cfg.envs_per_actor:
            raise SystemExit("GRPO needs at least one combat-practice engine per actor")
        if run_envs == 0 and not cfg.chain_problems:
            raise SystemExit("GRPO needs full runs to collect boss positions or a chain_problems file")
    if cfg.value_probe and (cfg.value_probe_every < 1 or cfg.value_probe_grad_every < 1 or cfg.value_probe_samples < 1
                            or not 0 <= cfg.value_probe_episode_frac <= 1 or cfg.value_probe_max_gb <= 0):
        raise SystemExit("Value diagnostics require positive frequencies, sample counts and space limits, and a run sampling fraction in [0, 1]")
    if any(any(float(x) > 0 for x in (v or {}).values()) for v in (cfg.combat_explore or {}).values()) and not cfg.explore_offpolicy:
        raise SystemExit("combat_explore requires explore_offpolicy to account for the behavior policy")
    if format_for(cfg.character) >= 20 and cfg.model.n_zones < 19:
        raise SystemExit(f"{cfg.character} uses observation format {format_for(cfg.character)}; model.n_zones must be at least 19 (got {cfg.model.n_zones})")
    # On kill (SIGTERM) go through finally: tell actors to exit and save a checkpoint
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    run_dir = Path(cfg.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    torch.manual_seed(cfg.seed); torch.set_num_threads(cfg.learner_threads); use_tf32()
    device = torch.device(cfg.learner_device)
    net = PolicyValueNet(cfg.model).to(device)
    net.fast = cfg.learner_fast and device.type == "cuda"
    # Forward in the PPO minibatch loop (compiled with learner_compile; shares params with net; checkpoints and deck scoring still go through net)
    # forward_all additionally returns categorical value head and auxiliary head outputs (decision record 261)
    fwd = torch.compile(net.forward_all, dynamic=True) if cfg.learner_compile and device.type == "cuda" else net.forward_all
    teacher = None      # combat anchoring (decision record 267): frozen teacher network, forward only
    if cfg.combat_anchor_coef > 0:
        if not cfg.combat_anchor_ckpt:
            raise SystemExit("combat_anchor_coef > 0 requires combat_anchor_ckpt")
        if not Path(cfg.combat_anchor_ckpt).exists() and (run_dir / "latest.pt").exists():
            # On first enabling, save the resumed checkpoint as the teacher (the network at launch); later restarts reuse it without overwriting
            shutil.copyfile(run_dir / "latest.pt", cfg.combat_anchor_ckpt)
            print(f"Combat anchor checkpoint did not exist; copied {run_dir / 'latest.pt'} to {cfg.combat_anchor_ckpt}", flush=True)
        if not Path(cfg.combat_anchor_ckpt).exists():
            raise SystemExit(f"Combat anchor checkpoint not found: {cfg.combat_anchor_ckpt}")
        tb = torch.load(cfg.combat_anchor_ckpt, map_location="cpu", weights_only=False)
        teacher = PolicyValueNet(cfg.model).to(device).eval()
        load_state(teacher, tb["state"]); teacher.fast = net.fast
        for q in teacher.parameters():
            q.requires_grad_(False)
        print(f"Combat anchor: {cfg.combat_anchor_ckpt} (version {tb.get('version')}), coefficient {cfg.combat_anchor_coef}", flush=True)
        del tb
    skl = None      # KL auxiliary loss on search labels (2026-11-17 pilot, sts2rl/search_kl.py); off by default
    skl_compiled = [cfg.search_kl_compiled]     # label-batch forward uses the compiled fwd (set to False on error, falling back to net.forward_all)
    if cfg.search_kl_coef > 0:
        if not cfg.search_kl_dir:
            raise SystemExit("search_kl_coef > 0 requires search_kl_dir")
        from .search_kl import SearchKL
        skl = SearchKL(cfg.search_kl_dir, cfg.search_kl_batch, cfg.search_kl_buffer, cfg.search_kl_max_age, cfg.search_kl_min,
                       packed=net.fast, device=device, seed=cfg.seed)
        print(f"search KL: label dir {cfg.search_kl_dir}, coef {cfg.search_kl_coef}, {cfg.search_kl_batch} per minibatch, buffer {cfg.search_kl_buffer}, "
              f"max age {cfg.search_kl_max_age} versions, min {cfg.search_kl_min} before adding", flush=True)
    # Heads added later each get their own param group, appended in order: old checkpoints' optimizer state covers only the first groups, missing groups start from zero
    phi_params = list(net.phi_mlp.parameters())
    macro_params = list(net.cand_mlp_m.parameters()) + list(net.value_mlp_m.parameters())
    boss_params = list(net.boss_emb.parameters())
    move_params = list(net.move_in.parameters()) + list(net.move_out.parameters())
    v9_params = list(net.feat_x.parameters()) + list(net.cand_feat_x.parameters()) + list(net.content_proj.parameters())   # observation format 9 and content priors
    new_ids = {id(p) for p in phi_params + macro_params + boss_params + move_params + v9_params}
    main_params = [p for p in net.parameters() if id(p) not in new_ids]
    v10_params = list(net.feat_c.parameters())     # format 10: creature end-of-turn preview
    pool_n_params = [net.pool_n]                    # pooling slot counts
    v11_params = list(net.priv_enc.parameters()) + list(net.priv_roll.parameters()) + list(net.feat_v11.parameters())     # format 11
    # Format 13 and pre-pooling small networks (decision record 181)
    v13_params = [p for m in (net.feat_v13, net.bind_pw_in, net.bind_pw_out, net.bind_pool_in, net.bind_pool_out) for p in m.parameters()]
    boss2_params = list(net.boss2_emb.parameters())     # separate embedding table for the second Boss (decision record 183)
    # Format 14 (decision record 185): new relic and combat-counter features, act encounter history
    v14_params = [p for m in (net.feat_v14, net.hist_lin, net.hist_n_emb, net.hist_e_emb) for p in m.parameters()]
    # Format 15 (decision record 194): orb passive count, Boss counts, divination
    v15_params = [p for m in (net.feat_v15, net.stage_lin, net.cand_feat_v15, net.enc_next, net.enc_bag, net.enc_seen) for p in m.parameters()]
    # Format 16 (decision records 204, 205): effective draw, info shown by event options, pre-rest healing, membership discount prices
    v16_params = [p for m in (net.draw_lin, net.feat_v16, net.cand_feat_v16) for p in m.parameters()] + [net.gain_gate] if cfg.model.obs_v16 else []
    # Format 17 (decision record 209): shop removal, power order, return-to-hand eligibility
    v17_params = [p for m in (net.shop_lin, net.pw_order) for p in m.parameters()] + [net.ret_gate] if cfg.model.obs_v17 else []
    # Format 18 (decision record 210): rewards, draw count, real ? room odds, reroll pool
    v18_params = [p for m in (net.v18_lin, net.map_v18) for p in m.parameters()] + [net.bridge_gate] if cfg.model.obs_v18 else []
    v19_params = [p for m in (net.cand_v19, net.v19_lin, net.feat_v19) for p in m.parameters()] + [net.shop_gate] if cfg.model.obs_v19 else []     # decision record 227
    # Pre-generated run content (decision record 259): value-only small networks, in the last group
    fut_params = [p for m in (net.fut_emb, net.fut_slot, net.fut_in, net.fut_out) for p in m.parameters()] if cfg.model.future_content else []
    new_ids |= {id(p) for p in v10_params + pool_n_params + v11_params + v13_params + boss2_params + v14_params + v15_params + v16_params + v17_params + v18_params + v19_params + fut_params}
    main_params = [p for p in net.parameters() if id(p) not in new_ids]
    groups = [main_params, phi_params, macro_params, boss_params, move_params, v9_params, v10_params, pool_n_params, v11_params, v13_params, boss2_params, v14_params,
              v15_params] + ([v16_params] if v16_params else []) + ([v17_params] if v17_params else []) + ([v18_params] if v18_params else []) + ([v19_params] if v19_params else [])
    groups += [fut_params] if fut_params else []
    # Categorical value head, combat auxiliary heads (decision record 261): one group each, at the end
    hl_params = [p for m in (net.value_hl, net.value_hl_m) for p in m.parameters()] if cfg.model.value_hl else []
    aux_params = list(net.value_aux.parameters()) if cfg.model.combat_aux else []
    att_params = list(net.kind_x.parameters()) if cfg.model.macro_attend else []     # kind embeddings for extended out-of-combat attention (decision record 262)
    # Oracle records (decision record 280): value-only small networks, after all switchable groups
    orc_params = [p for m in (net.orc_emb, net.orc_slot, net.orc_sub, net.orc_in, net.orc_out) for p in m.parameters()] if cfg.model.oracle else []
    # Format 26 candidate features 12, 13 (cand_v26): switchable group, after all switchable groups (newly enabled groups start from zero when resuming)
    v26_params = list(net.cand_v26.parameters()) if cfg.model.obs_v26 else []
    # Format 27 record features 20, 21 (feat_v27, hand gold / red glow): same, after v26
    v27_params = list(net.feat_v27.parameters()) if cfg.model.obs_v27 else []
    # Recycling (Ironclad decision record 26, model.recycle) rcy_ layers: switchable group, after v27
    rcy_params = [p for m in (net.rcy_a, net.rcy_b, net.rcy_c, net.rcy_p) for p in m.parameters()] if cfg.model.recycle else []
    # Format 29 new-column maps (Ironclad decision record 27, model.obs_v29): switchable group, after rcy
    v29_params = [p for m in (net.feat_v29, net.cand_v29) for p in m.parameters()] if cfg.model.obs_v29 else []
    # Candidate future readout head (Fool decision record 25, model.future_head): own Adam (fh_opt, below), outside the main optimizer, schedule-free and Muon, clipped separately
    fh_params = [p for m in (net.fh_pred, net.fh_res) for p in m.parameters()] if cfg.model.future_head else []
    new_ids |= {id(p) for p in hl_params + aux_params + att_params + orc_params + v26_params + v27_params + rcy_params + v29_params + fh_params}
    own_clip = [g for g in (hl_params, aux_params) if g] if cfg.head_own_clip else None
    if fh_params:
        own_clip = (own_clip or []) + [fh_params]
    main_params = [p for p in net.parameters() if id(p) not in new_ids]
    groups[0] = main_params
    groups += [g for g in (hl_params, aux_params, att_params, orc_params, v26_params, v27_params, rcy_params, v29_params) if g]
    # Fused implementation on GPU (one kernel updates all params, equivalent to the per-tensor implementation; since 2026-10-26, optimizer steps used to be ~6% of learner time)
    opt = torch.optim.Adam([{"params": g} for g in groups], lr=cfg.lr, eps=1e-5, fused=device.type == "cuda")
    # Independent scoring head (cfg.phi_detach, decision record 179): trains only the scoring head's params with its own optimizer (state not checkpointed, starts from zero on restart)
    opt_phi = torch.optim.Adam(phi_params, lr=cfg.lr, eps=1e-5, fused=device.type == "cuda") if cfg.phi_detach else None
    version, progress, total_steps, phi_steps = 0, cfg.progress_init, 0, 0
    # Drill schedule (decision record 287): value-side params (the only ones updated in value-only training) and weight-decayed params (2+ dims)
    VALUE_SIDE = ("value_mlp", "value_mlp_m", "value_hl", "value_hl_m", "value_aux", "priv_proj", "priv_enc", "priv_roll", "phi_mlp",
                  "fut_emb", "fut_slot", "fut_in", "fut_out", "orc_emb", "orc_slot", "orc_sub", "orc_in", "orc_out")
    value_params = [p for n, p in net.named_parameters() if n.split(".")[0] in VALUE_SIDE]
    nonvalue_params = [p for n, p in net.named_parameters() if n.split(".")[0] not in VALUE_SIDE]
    decay_params = [p for p in net.parameters() if p.dim() >= 2]
    decay_value = [p for p in value_params if p.dim() >= 2]
    lr_now, anc_coef, teacher_on, value_only = cfg.lr, cfg.combat_anchor_coef, teacher is not None, False
    warmup_left = 0     # updates left in the LR warmup after rebuilding the optimizer
    vocab_n = Catalog().vocab_size
    ckpt = run_dir / "latest.pt"
    ema_loaded = None
    cn_remap = None         # content-prior column alignment function when the content catalog changed (see below)
    if ckpt.exists():
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        # On a game-version (content catalog) change, align content-prior columns by feature name (content.remap_columns); weights, Adam moments, Muon momentum and EMA all need aligning
        cn_old = checkpoint_content_names(net, blob["state"].get("content_proj.weight"), blob.get("content_names"))
        cn_remap = (lambda t: remap_columns(t, cn_old, net.content_names)[0]) if cn_old is not None and cn_old != net.content_names else None
        load_state(net, blob["state"], blob.get("content_names"))
        ema_loaded = blob.get("ema")
        if cn_remap is not None and ema_loaded is not None and "content_proj.weight" in ema_loaded:
            ema_loaded = {**ema_loaded, "content_proj.weight": cn_remap(ema_loaded["content_proj.weight"])}
            print("EMA weights: content-prior columns aligned by feature name", flush=True)
        old_n = blob.get("vocab_n") or VOCAB_N_LEGACY
        if old_n < vocab_n:
            n_unk = zero_new_vocab(net, old_n, vocab_n)
            # Same for EMA weights (fixed 2026-11-13: previously only current params were zeroed, leaving these EMA rows at their random init for ~1/(1−decay) versions)
            if ema_loaded is not None:
                zero_new_vocab(ema_loaded, old_n, vocab_n)
            print(f"vocab {old_n} -> {vocab_n} entries: embedding rows of new IDs zeroed (EMA too)"
                  + (f", of which {n_unk} that existed before as <unk> now take the <unk> row (Neow opening relic options etc., model.WAS_UNK_PREFIXES)" if n_unk else ""), flush=True)
        if cfg.route_summary and not (blob.get("config") or {}).get("route_summary"):
            # Route summaries just enabled: this record kind never appeared before, so zero its kind embedding row to reduce launch disturbance
            with torch.no_grad():
                net.kind_emb.weight[int(TokenKind.ROUTE_SUMMARY)].zero_()
            print("Route summaries enabled: initialized record type 14 embeddings to zero", flush=True)
        if blob.get("obs_format", 8) < 9:
            # Format 9 added the "upgrade preview" zone (12), never seen before: zero its zone embedding row to reduce launch disturbance
            with torch.no_grad():
                net.zone_emb.weight[int(Zone.UPGRADE_PREVIEW)].zero_()
            print("Observation format upgraded to version 9: initialized zone 12 embeddings to zero", flush=True)
        if blob.get("obs_format", 8) < 14:
            # Format 14: cards resolving in the play pile (zone 9) were never output before, so the zone embedding row was never trained; zero it to reduce launch disturbance
            with torch.no_grad():
                net.zone_emb.weight[int(Zone.PLAY)].zero_()
            print("Observation format upgraded to version 14: initialized zone 9 embeddings to zero", flush=True)
        if blob.get("obs_format", 8) < 18:
            # Format 18 (decision record 210): reward-group zones 13-15 never appeared before; zero their zone embedding rows to reduce launch disturbance
            with torch.no_grad():
                for z in (Zone.REWARD_GROUP1, Zone.REWARD_GROUP2, Zone.REWARD_GROUP3):
                    net.zone_emb.weight[int(z)].zero_()
            print("Observation format upgraded to version 18: initialized zones 13-15 embeddings to zero", flush=True)
        if blob.get("obs_format", 8) < 11:
            # Format 11: new record kind 15 (combat counter) never appeared before; zero its kind embedding row so outputs match format 10 at launch
            with torch.no_grad():
                net.kind_emb.weight[int(TokenKind.COMBAT_STAT)].zero_()
            print("Observation format upgraded to version 11: initialized record type 15 embeddings to zero", flush=True)
        if "opt" in blob:
            warmup_left = int(blob.get("optimizer_warmup_left", 0))
            if not 0 <= warmup_left <= cfg.opt_warmup:
                raise SystemExit("Checkpoint warmup progress does not match opt_warmup; keep the original warmup duration when resuming")
            sd = blob["opt"]
            # The last few switchable param groups (pre-generated run content fut, categorical value head hl, combat auxiliary aux; decision records 259, 261): when switches differ from the checkpoint,
            # map checkpoint groups to current ones by name; disabled groups are dropped with their state, newly enabled ones start from zero (groups added below), param ids renumbered in the new order
            om = (blob.get("config") or {}).get("model") or {}
            old_x = [n for n, k in (("fut", "future_content"), ("hl", "value_hl"), ("aux", "combat_aux"), ("att", "macro_attend"), ("orc", "oracle"), ("v26", "obs_v26"), ("v27", "obs_v27"), ("rcy", "recycle"), ("v29", "obs_v29")) if om.get(k)]
            new_x = [n for n, on in (("fut", bool(fut_params)), ("hl", bool(hl_params)), ("aux", bool(aux_params)), ("att", bool(att_params)), ("orc", bool(orc_params)), ("v26", bool(v26_params)), ("v27", bool(v27_params)), ("rcy", bool(rcy_params)), ("v29", bool(v29_params))) if on]
            nb = len(sd["param_groups"]) - len(old_x)
            if old_x != new_x and nb == len(groups) - len(new_x):
                names = [f"b{i}" for i in range(nb)] + old_x
                byname = dict(zip(names, sd["param_groups"]))
                pgs, state, nid = [], {}, 0
                for n in [f"b{i}" for i in range(nb)] + [x for x in new_x if x in byname]:
                    g = dict(byname[n]); ids = []
                    for pid in g["params"]:
                        if pid in sd["state"]:
                            state[nid] = sd["state"][pid]
                        ids.append(nid); nid += 1
                    g["params"] = ids; pgs.append(g)
                sd = {"state": state, "param_groups": pgs}
                print(f"Optional parameter groups changed from {old_x} to {new_x}; matched optimizer state by name (removed {[x for x in old_x if x not in new_x]})", flush=True)
                # If a newly enabled group comes before a kept one, it must be ordered after adding groups: only append directly when all new ones in new_x come after the kept ones
                kept = [x for x in new_x if x in byname]
                if new_x[:len(kept)] != kept:
                    raise SystemExit(f"New parameter group order {new_x} cannot be appended after {kept}; optimizer state requires manual migration")
            while len(sd["param_groups"]) < len(groups):
                g = dict(sd["param_groups"][0]); n0 = sum(len(x["params"]) for x in sd["param_groups"])
                g["params"] = list(range(n0, n0 + len(groups[len(sd["param_groups"])])))
                sd["param_groups"].append(g)
            opt.load_state_dict(sd)
            # Params wider than in the checkpoint (content priors gained columns, decision record 180): pad Adam's first and second moments with 0 to the new shape;
            # on a game-version change content-prior columns are aligned by feature name (cn_remap, since v0.113.0)
            for p in net.parameters():
                st = opt.state.get(p)
                for k in ("exp_avg", "exp_avg_sq"):
                    if st and k in st and st[k].shape != p.shape and st[k].dim() == p.dim() and st[k].shape[0] == p.shape[0]:
                        if cn_remap is not None and p is net.content_proj.weight:
                            st[k] = cn_remap(st[k]).contiguous()
                            print(f"optimizer state {tuple(st[k].shape)}: {k} aligned by feature name", flush=True)
                        elif st[k].shape[1] < p.shape[1]:
                            st[k] = torch.cat([st[k], st[k].new_zeros(p.shape[0], p.shape[1] - st[k].shape[1])], 1)
                            print(f"Optimizer state {k}: padded shape {tuple(st[k].shape)} with zeros", flush=True)
                        else:       # later-appended content-prior columns turned off (decision record 264): truncate the last columns
                            st[k] = st[k][:, :p.shape[1]].contiguous()
                            print(f"Optimizer state {k}: removed extra columns from shape {tuple(st[k].shape)}", flush=True)
        else:
            # Scaled-up checkpoints (tools/grow_model.py) carry no optimizer state: a fresh Adam takes overly large early steps, so ramp up from 10% LR
            warmup_left = cfg.opt_warmup
            print(f"Checkpoint has no optimizer state; initialized a new optimizer with a {warmup_left}-update warmup to learning rate {cfg.lr}", flush=True)
        # Optimizer state carries the previous LR, which would override the config after loading: reset from config so LR-change forks actually take effect (found 2026-10-26 before lowering LR)
        old_rates = [g["lr"] for g in opt.param_groups if g["lr"] != cfg.lr]
        if warmup_left and "opt" in blob:
            print(f"Optimizer warmup resumes with {warmup_left} updates remaining (target learning rate {cfg.lr})", flush=True)
        elif old_rates and not warmup_left:
            print(f"Reset learning rate to {cfg.lr} for {len(old_rates)} optimizer groups "
                  f"(previous rates: {', '.join(str(rate) for rate in sorted(set(old_rates)))})", flush=True)
        for g in opt.param_groups:
            g["lr"] = cfg.lr
        version, progress, total_steps = blob["version"], blob["progress"], blob["total_steps"]
        phi_steps = blob.get("phi_steps", 0)
        print(f"Resuming checkpoint: version {version}, curriculum progress {progress:.2f}, {total_steps:,} total decisions, scoring head {phi_steps:,} updates", flush=True)
    # Muon (Regent decision record 25): hidden 2D weights updated by Muon, attached as opt.muon (guarded_step runs it first);
    # continue its momentum from the checkpoint's muon if present, otherwise (just switched from Adam) from Adam's first moment
    # Schedule-free Adam (cfg.sf_adam, 2026-11-15): the Adam part switches to schedule-free updates (model params hold y, the average x is computed only on export), Muon unchanged;
    # continue from the checkpoint's opt_sf if present, otherwise switch from the current Adam (z from current params, second moments from Adam)
    if cfg.sf_adam:
        opt, sf_msg = AdamScheduleFree.from_adam(opt, lr=cfg.sf_lr or cfg.lr, betas=(cfg.sf_beta1, cfg.sf_beta2), warmup_steps=cfg.sf_warmup,
                                                 r=cfg.sf_r, weight_lr_power=cfg.sf_power, sf_state=blob.get("opt_sf") if ckpt.exists() else None,
                                                 exclude={id(p) for _, p, _ in muon_select(net)} if cfg.optimizer == "muon" else None)
        print(f"schedule-free Adam (Adam part, Muon unchanged): lr {cfg.sf_lr or cfg.lr}, β {cfg.sf_beta1} / {cfg.sf_beta2}, warmup {cfg.sf_warmup} steps, "
              f"averaging weight lr_max^{cfg.sf_power}·k^{cfg.sf_r}; {sf_msg}", flush=True)
    muon = None
    if cfg.optimizer == "muon":
        muon = Muon(muon_select(net), cfg.muon_lr or cfg.lr, cfg.muon_momentum, cfg.muon_nesterov, cfg.muon_ns_steps,
                    sf=cfg.sf_muon, sf_beta=cfg.sf_beta1, sf_warmup=cfg.sf_warmup, sf_power=cfg.sf_power, sf_r=cfg.sf_r)     # sf_muon: schedule-free averaging (Fool decision record 16)
        msd = blob.get("muon") if ckpt.exists() else None
        if msd and cn_remap is not None and "content_proj.weight" in (msd.get("buf") or {}):
            msd = {**msd, "buf": {**msd["buf"], "content_proj.weight": cn_remap(msd["buf"]["content_proj.weight"])}}
            print("Muon momentum: content-prior columns aligned by feature name", flush=True)
        n_ok = muon.load_state_dict(msd) if msd else muon.init_from_adam(opt)
        opt.muon = muon
        n_el = sum(p.numel() for p in muon.params)
        print(f"Muon: {len(muon.params)} matrices, {n_el} parameters (of {sum(p.numel() for p in net.parameters())}), learning rate {muon.lr}, "
              f"momentum {muon.momentum}{' (Nesterov)' if muon.nesterov else ''}, {muon.ns_steps} iterations; "
              f"restored momentum for {n_ok} tensors from {'checkpoint' if msd else 'Adam first moments'}", flush=True)
    elif ckpt.exists() and blob.get("muon"):
        print("checkpoint has Muon momentum but Adam is used this time: Muon-managed params continue from the Adam state left before switching", flush=True)
    # Restart schedule-free averaging (config.sf_restart, Fool decision record 19): only when the checkpoint's marker differs from the config (not when training from scratch); the marker is then saved in the checkpoint
    sf_restart_tag = (blob.get("sf_restart") or "") if ckpt.exists() else cfg.sf_restart
    if cfg.sf_restart and cfg.sf_restart != sf_restart_tag and (cfg.sf_adam or cfg.sf_muon):
        na = opt.restart_average() if cfg.sf_adam else 0
        nm = muon.restart_average() if muon is not None else 0
        print(f"schedule-free averaging restarted (marker {cfg.sf_restart!r}, checkpoint had {sf_restart_tag!r}): params and z set to the average x, accumulated weight reset; "
              f"Adam part {na} params, Muon {nm}", flush=True)
        sf_restart_tag = cfg.sf_restart
    shaping = lambda: cfg.deck_shaping if phi_steps >= cfg.phi_warmup else 0.0
    # Win-prob potential (decision record 189): the small win-prob model trains online in the learner with the main model (win head only, label = whether the training run was won),
    # sent to actors with the weights; actors shape full runs with Φ = wp_coef x predicted win prob. Continue from the checkpoint if present, else start from the offline model (wp_init)
    # The sample buffer is a fixed-length ring list: random sampling indexes by position, which is linear for a deque (~0.3 s extra per update at 300k entries)
    wp_net, wp_opt, wp_steps, wp_rounds, wp_buf, wp_pos, wp_loss = None, None, 0, 0, [], 0, None
    if cfg.wp_shaping > 0:
        wb = blob.get("winprob") if ckpt.exists() else None
        init = wb or (torch.load(os.path.expanduser(cfg.wp_init), map_location="cpu") if cfg.wp_init and os.path.exists(os.path.expanduser(cfg.wp_init)) else None)
        wp_net = wpo.build((init or {}).get("args")).to(device)
        if init:
            wp_net.load_state_dict(init["model"])
        wp_steps = (wb or {}).get("steps", 0)
        wp_rounds = (wb or {}).get("rounds", wp_steps)      # updates trained so far (drives the coefficient ramp); old checkpoints trained one step per update, so same as steps
        wp_opt = torch.optim.AdamW(wp_net.parameters(), lr=cfg.wp_lr, weight_decay=0.01)
        print(f"Win-probability model: {'resumed from checkpoint' if wb else ('initialized from ' + cfg.wp_init) if init else 'initialized from scratch'}, {wp_steps} online updates", flush=True)
    wp_coef = lambda: cfg.wp_shaping * float(np.clip((wp_rounds - cfg.wp_warmup) / max(1, cfg.wp_ramp), 0, 1)) if wp_net is not None else 0.0
    wp_state = lambda: {"model": {k: v.detach().cpu() for k, v in wp_net.state_dict().items()}, "args": dict(wp_net_args), "steps": wp_steps,
                        "rounds": wp_rounds}
    wp_net_args = ({"vocab_size": wp_net.emb.num_embeddings, "d": wp_net.emb.embedding_dim, "hidden": wp_net.mlp[0].out_features,
                    "dropout": wp_net.drop.p} if wp_net is not None else {})
    wp_extra = lambda: {"winprob": wp_state(), "wp_coef": wp_coef()} if wp_net is not None else {}
    # Parameter EMA (decision record 223): continue from the checkpoint's ema when resuming; mismatched shapes (model changed) start from current params
    ema = None
    if cfg.ema_decay > 0:
        ema = {k: (ema_loaded[k].to(device=v.device, dtype=torch.float32) if ema_loaded is not None and k in ema_loaded and ema_loaded[k].shape == v.shape
                   else v.detach().float().clone()) for k, v in net.state_dict().items() if torch.is_floating_point(v) and k != "hl_beta"}
        print(f"Moving-average weights: decay {cfg.ema_decay}, {'restored from checkpoint' if ema_loaded is not None else 'initialized from current weights'}", flush=True)
    ema_state = lambda: {k: (ema[k].to(v.dtype) if k in ema else v).detach().cpu() for k, v in net.state_dict().items()}

    def sf_x_state() -> dict:
        """Schedule-free average x (whole network, CPU): Adam part from opt.x_state, Muon-managed 2D weights from muon.x_of; parts without schedule-free are current params."""
        st = opt.x_state(net) if cfg.sf_adam else {k: v.detach().cpu() for k, v in net.state_dict().items()}
        if muon is not None and getattr(muon, "sf", False):
            for n, p, _ in muon.items:
                st[n] = muon.x_of(n, p).detach().cpu()
        return st
    # Sure-win outcome heads (config.co_heads, model.CombatOutcomeHeads): own module and Adam, reading a detached trunk copy, not affecting policy/value learning;
    # checkpointed (co, co_opt) and sent to actors in the weight file (co_state). Without them in the checkpoint, co_init's heads are the initial weights (the frozen-trunk model from tools/combat_model.py)
    co = co_opt = None
    if cfg.co_heads:
        co = CombatOutcomeHeads(cfg.model.d).to(device)
        co_opt = torch.optim.Adam(co.parameters(), lr=cfg.co_lr)
        cblob = blob if ckpt.exists() else None
        if cblob is not None and cblob.get("co"):
            co.load_state_dict(cblob["co"])
            if cblob.get("co_opt"):
                co_opt.load_state_dict(cblob["co_opt"])
            print("Outcome head restored from checkpoint", flush=True)
        elif cfg.co_init:
            init = torch.load(cfg.co_init, map_location="cpu", weights_only=False)["state"]
            co.load_state_dict({k: v for k, v in init.items() if k.startswith(("hp.", "pot."))})
            print(f"Outcome head initialized from {cfg.co_init}", flush=True)
        else:
            print("Outcome head initialized with random weights", flush=True)
    co_extra = lambda: {"co_state": {k: v.detach().cpu() for k, v in co.state_dict().items()}} if co is not None else {}
    # Candidate future readout head (Fool decision record 25): own Adam; running std of each readout dim (for loss normalization) checkpointed
    fh_opt = torch.optim.Adam(fh_params, lr=cfg.fh_lr) if fh_params else None
    fh_sd = torch.ones(cfg.model.fh_dims, device=device) if fh_params else None
    if fh_opt is not None and ckpt.exists() and blob.get("fh_opt"):
        fh_opt.load_state_dict(blob["fh_opt"])
        fh_sd = blob.get("fh_sd", fh_sd).to(device)
        print("future readout head: optimizer resumed from checkpoint", flush=True)
    elif fh_opt is not None:
        print(f"future readout head: new (residual last layer zeroed, policy outputs unchanged; aux loss coef {cfg.fh_coef}, horizon {cfg.fh_h}, lr {cfg.fh_lr}"
              f"{', reading a detached copy of z' if cfg.model.fh_detach else ', aux gradients flow into the trunk'})", flush=True)
    # With schedule-free (sf_adam / sf_muon), the "ema_state" sent to eval is the average x: regular eval with --ema evaluates x (actors still use state, i.e. y)
    pub_extra = lambda: {**wp_extra(), **({"ema_state": sf_x_state()} if cfg.sf_adam or cfg.sf_muon else {"ema_state": ema_state()} if ema is not None else {}),
                         **co_extra()}
    ck_extra = lambda: {"optimizer_warmup_left": warmup_left, **({"winprob": wp_state()} if wp_net is not None else {}), **({"ema": {k: v.detach().cpu() for k, v in ema.items()}} if ema is not None else {}),
                        **({"muon": muon.state_dict()} if muon is not None else {}),
                        **({"opt_sf": opt.state_dict()} if cfg.sf_adam else {}),     # schedule-free Adam's own state (Muon's is in muon)
                        **({"sf_x": sf_x_state()} if cfg.sf_adam or cfg.sf_muon else {}),     # schedule-free average x (whole network)
                        **({"sf_restart": sf_restart_tag} if sf_restart_tag else {}),     # marker of the averaging restart already done (config.sf_restart)
                        **({"co": {k: v.detach().cpu() for k, v in co.state_dict().items()}, "co_opt": co_opt.state_dict()} if co is not None else {}),
                        **({"fh_opt": fh_opt.state_dict(), "fh_sd": fh_sd.detach().cpu()} if fh_opt is not None else {})} or None
    shm = Path("/dev/shm") if Path("/dev/shm").exists() else run_dir
    weights_path = shm / f"sts2rl_{os.getpid()}.pt"
    # Categorical value head switch ratio (decision record 261): stored in a network buffer (sent to actors with weights, checkpointed); each version decides whether to raise it by the gate, see config.hl_gate
    hl_ratio = None
    if cfg.model.value_hl:
        print(f"Categorical value head: version {version}, blend {float(net.hl_beta):.3f} (starts at {cfg.hl_start}, MSE ratio limit {cfg.hl_gate}, ramp {cfg.hl_ramp} updates)", flush=True)
    publish(net, weights_path, version, progress, shaping(), pub_extra())

    ctx = mp.get_context("spawn")
    # Backpressure: the queue is capped at ~1.5 batches of trajectories (fights average ~16 steps); when learning falls behind actors block instead of producing stale data
    # With the bridge, local trajectories pass two queues (this one and the fetch thread's buffer) while remote ones pass only the buffer, so local ones wait longer and go stale more easily (decision records 196, 197):
    # when local_queue_items is given this stage holds only that many, so local trajectories queue mostly in the buffer
    q_items = max(64, int(cfg.queue_steps * cfg.batch_steps / cfg.queue_item_steps))
    out_q = ctx.Queue(maxsize=cfg.local_queue_items if cfg.bridge_port and cfg.local_queue_items else q_items); stop = ctx.Event()
    resumed_version = version if ckpt.exists() and "opt" in blob else None
    actors = [ctx.Process(target=run_actor, args=(r, cfg, str(weights_path), out_q, stop, resumed_version), daemon=True) for r in range(cfg.actors)]
    if cfg.eval_runs > 0 and cfg.eval_envs > 0:
        # The eval process starts its own workers, so it can't be a daemon; it exits on its own after this process exits (and is force-killed on exit)
        actors.append(ctx.Process(target=run_evaluator, args=(cfg, str(weights_path), str(run_dir), stop), daemon=False))
    for p in actors:
        p.start()
    feeder = Feeder(out_q, int(cfg.prefetch_steps * cfg.batch_steps / cfg.queue_item_steps)) if cfg.prefetch_steps > 0 else None
    bridge = None
    if cfg.bridge_port:
        # Bridge: remote trajectories go straight into the fetch thread's local buffer (treated like local actor trajectories; when full it blocks and TCP backpressure holds the peer)
        from .bridge import BridgeServer, load_token
        if feeder is None:
            feeder = Feeder(out_q, q_items)
        bridge = BridgeServer(cfg.bridge_bind, cfg.bridge_port, load_token(cfg.bridge_token_file), feeder.buf.put, weights_path)
        bridge.set_version(version)
        print(f"Waiting for remote actors at {cfg.bridge_bind}:{cfg.bridge_port}", flush=True)
    sampler_stop = threading.Event(); start_sampler(run_dir, sampler_stop)
    from .value_probe import LearnerProbe
    value_probe = LearnerProbe(cfg) if cfg.value_probe else None
    started_at = time.time()
    try:   # when resuming keep the original training start time, so the dashboard's "time trained" doesn't reset on restart
        started_at = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))["started_at"]
    except Exception:
        pass
    log = open(run_dir / "log.jsonl", "a", encoding="utf-8")
    recent = deque(maxlen=400)
    label_stats = LabelStats(cfg.run_dir)
    distill = DistillBuffer(cfg) if cfg.distill_on else None
    phi_buf: deque = deque(maxlen=cfg.phi_buffer)      # deck-scoring labels: (state view, act, score)
    ppg_buf: list = []              # states stored by phasic policy gradient (decision record 266) from recent versions
    macro_pending: dict = {}        # cross-segment out-of-combat advantages (decision record 255): game id -> [last receipt time, segments' out-of-combat decisions]
    group_pending: dict = {}        # same-seed groups (decision record 267): seed -> [first arrival time, group size, each game's deferred out-of-combat trajectory (None without out-of-combat steps)]
    group_c = 0.0                   # group-baseline control-variate coefficient (per-version EMA starting at 0: add no noise until estimated)
    if cfg.combat_anchor_rows not in ("combat", "macro", "all"):
        raise SystemExit(f"combat_anchor_rows must be combat, macro or all (got {cfg.combat_anchor_rows!r})")
    if cfg.macro_seg_adv and not cfg.macro_cross_segment:
        raise SystemExit("macro_seg_adv requires macro_cross_segment")
    if cfg.run_group > 1 and not cfg.macro_cross_segment:
        raise SystemExit("run_group > 1 requires macro_cross_segment")
    session_start_steps = total_steps
    print(f"Session target: {max(0, cfg.total_steps - session_start_steps):,} decisions. "
          f"Detailed metrics: {run_dir / 'log.jsonl'}", flush=True)
    t_last = time.time(); steps_since = 0
    got_any = False
    card_acc = {"cards": [], "ancient": []}
    try:
        while total_steps < cfg.total_steps:
            # ---- Collection
            # Staleness is judged per step: only steps made with too-old weights are excluded from learning; the whole run is kept (advantages computed over the run).
            # Dropping whole runs by start version used to discard deeper runs more often, so Bosses and later acts went unlearned.
            # Fully stale games don't participate in learning but their outcomes still count in stats (ended), so stats aren't biased toward short games.
            trajs, ended, run_items, n_steps, dropped, stale, n_deferred = [], [], [], 0, 0, 0, 0
            grpo_stats = {"groups": 0, "rollouts": 0, "steps": 0, "chain_groups": 0,
                          "stale_groups": 0, "zero_variance_groups": 0,
                          "low_variance_groups": 0, "return_std_sum": 0.0}
            group_items = deque()
            long_kept = 0       # steps in very long trajectories that would be stale but are trained anyway (long_keep_steps)
            grp_acc: dict = {}
            if cfg.macro_cross_segment:      # drop runs whose last segment hasn't arrived for too long (actor restart, disconnect)
                for g in [g for g, v in macro_pending.items() if time.time() - v[0] > cfg.macro_defer_ttl]:
                    del macro_pending[g]
            for g in [g for g, v in group_pending.items() if time.time() - v[0] > cfg.group_ttl]:     # release incomplete groups with the games that arrived
                for d in group_release(group_pending.pop(g)[2], version, cfg, grp_acc, group_c):
                    trajs.append(d); n_steps += int(d["fresh"].sum()); n_deferred += int(d["fresh"].sum())
            # Lag split (decision record 196, stats only): actor = versions the actor already lagged when sending (v_send − step version), queue = versions passed between send and receipt
            # (version at receipt − v_send, incl. actor blocking on a full queue); counted per step. rank = per actor [steps received, stale steps, total wait seconds (per step)]
            lag_split = {k: {"actor": np.zeros(LAG_BINS, np.int64), "queue": np.zeros(LAG_BINS, np.int64)} for k in ("local", "remote")}
            rank_lag: dict[int, list[float]] = {}
            # Per practice category this batch: [games ended, steps received, steps trained, wins, total combat damage (combat practice: HP change as fraction of max HP, negative = lost)] (decision record 197, stats only)
            cur: dict[str, list[float]] = {}
            phi_fresh = []      # scoring labels new in this batch: scored before training the head, to measure discrimination on unseen states
            engine_err_n = 0    # games reported with engine errors in this batch (discarded, not in ended)
            t_collect = time.time()
            while n_steps < cfg.batch_steps or group_items:
                # At startup all engines initialize together (since v0.111.0, 192 engines take 60+ s), so wait longer before the first trajectory
                if group_items:
                    rank, item = group_items.popleft()
                else:
                    wait = 60 if got_any else 600
                    try:
                        kind, rank, item = (feeder or out_q).get(timeout=wait)
                    except queue.Empty:
                        raise RuntimeError(f"No trajectories received for {wait} seconds; an actor may have exited")
                    got_any = True
                    if kind == "error":
                        raise RuntimeError(f"Actor {rank} failed:\n{item}")
                    if kind == "engine_error":      # the actor discarded this episode; count it as stuck
                        engine_err_n += 1
                        continue
                    if "grpo_episodes" in item:
                        try:
                            group = prepare_group(item["grpo_episodes"], cfg.grpo_group_size, version, cfg.max_policy_lag,
                                                  cfg.grpo_return_std_floor, cfg.grpo_length_normalize)
                        except (KeyError, TypeError, ValueError) as e:
                            raise RuntimeError(f"Invalid GRPO group from actor {rank}: {e}") from e
                        if group is None:
                            grpo_stats["stale_groups"] += 1
                            continue
                        grpo_stats["groups"] += 1
                        grpo_stats["rollouts"] += len(group)
                        grpo_stats["steps"] += sum(episode["len"] for episode in group)
                        grpo_stats["chain_groups"] += int(all(episode.get("chain") for episode in group))
                        return_std = float(np.std([episode["reward"] for episode in group]))
                        grpo_stats["return_std_sum"] += return_std
                        grpo_stats["low_variance_groups"] += int(0.0 < return_std < cfg.grpo_return_std_floor)
                        if all(episode["grpo_advantage"] == 0.0 for episode in group):
                            grpo_stats["zero_variance_groups"] += 1
                        group_items.extend((rank, episode) for episode in group)
                        continue
                item["remote"] = rank >= REMOTE_RANK0       # remote collector (bridge.py) actor indices start at REMOTE_RANK0
                if item["mode"] == MODE_RUN:
                    run_items.append(item)
                if not item.get("segment"):     # mid-run segments are only for learning, not counted as a game
                    recent.append(item); ended.append(item)
                if item.get("wp") and wp_net is not None:
                    for r in item["wp"]:
                        if len(wp_buf) < cfg.wp_buffer:
                            wp_buf.append(r)
                        else:
                            wp_buf[wp_pos] = r; wp_pos = (wp_pos + 1) % cfg.wp_buffer
                if item.get("phi_label"):
                    phi_buf.append(item["phi_label"]); phi_fresh.append(item["phi_label"])
                # Negative version lag (trajectories from a timeline invalidated by a rollback, with higher version numbers) also counts as stale (decision record 196)
                item["fresh"] = (version - item["vers"] >= 0) & (version - item["vers"] <= cfg.max_policy_lag)
                if cfg.long_keep_steps and item["len"] >= cfg.long_keep_steps:      # very long trajectories are trained whole, never dropped as stale (user request, 2026-11-07)
                    long_kept += int((~item["fresh"] & (version - item["vers"] >= 0)).sum())
                    item["fresh"] = version - item["vers"] >= 0
                if "v_send" in item:
                    src = "remote" if item["remote"] else "local"
                    lag_split[src]["actor"] += np.bincount(np.clip(item["v_send"] - item["vers"], 0, LAG_BINS - 1), minlength=LAG_BINS)
                    lag_split[src]["queue"][int(np.clip(version - item["v_send"], 0, LAG_BINS - 1))] += item["len"]
                    rl = rank_lag.setdefault(int(rank), [0, 0, 0.0])
                    rl[0] += item["len"]; rl[1] += int(item["len"] - item["fresh"].sum()); rl[2] += item["len"] * (time.time() - item["t_send"])
                if item["mode"] == MODE_RUN:
                    item["lag"] = version - item["vers"]
                k = int(item["fresh"].sum()); stale += item["len"] - k
                if cfg.macro_cross_segment and item["mode"] == MODE_RUN and item.get("gid"):
                    deferred = macro_defer(item, macro_pending, version, cfg)
                    if cfg.run_group > 1 and item.get("grp") and not item.get("segment"):
                        seed, gk = item["grp"][0], int(item["grp"][1])
                        ent = group_pending.setdefault(seed, [time.time(), gk, []]); ent[2].append(deferred)
                        if len(ent[2]) >= ent[1]:
                            for d in group_release(group_pending.pop(seed)[2], version, cfg, grp_acc, group_c):
                                trajs.append(d); n_steps += int(d["fresh"].sum()); n_deferred += int(d["fresh"].sum())
                    elif deferred is not None:
                        trajs.append(deferred); n_steps += int(deferred["fresh"].sum()); n_deferred += int(deferred["fresh"].sum())
                    k = int(item["fresh"].sum())        # this segment's out-of-combat steps were moved out; only combat steps train per segment
                c = cur.setdefault(cur_key(item), [0, 0, 0, 0, 0.0])
                c[1] += item["len"]; c[2] += k
                if not item.get("segment"):
                    c[0] += 1; c[3] += int(bool(item.get("win"))); c[4] += float(item.get("hp_delta") or 0.0) if item["mode"] == MODE_COMBAT else 0.0
                if k == 0:
                    dropped += 1
                    continue
                trajs.append(item); n_steps += k
            t_collect = time.time() - t_collect; t_prep = time.time()
            if grp_acc.get("mm", 0.0) > 0:     # optimal coefficient estimated from groups released this version, EMA'd into the next version
                group_c = 0.9 * group_c + 0.1 * float(np.clip(grp_acc["am"] / grp_acc["mm"], 0.0, 1.0))

            # ---- Advantages and targets
            # Steps changed by forced exploration (actor.explore_choice): old trajectories without this field count as all unchanged
            for t in trajs:
                if t.get("forced") is None or len(t["forced"]) != t["len"]:
                    t["forced"] = np.zeros(t["len"], bool)
                # Swaps in the behaviour distribution (decision record 197): trajectories with logp_mu use π_new / μ ratios, swapped steps enter the policy gradient and use actual returns as value targets;
                # trajectories without logp_mu (old actor code) use the original approach: swapped steps excluded from the policy gradient, value target = original value. Both truncate earlier advantages at swaps
                t["mu_ok"] = bool(cfg.explore_offpolicy) and t.get("logp_mu") is not None and len(t["logp_mu"]) == t["len"]
                t["legacy"] = t["forced"] if not t["mu_ok"] else np.zeros(t["len"], bool)
            # Advantages are truncated only at out-of-combat swaps; combat steps swapped by combat-directed exploration are not (the combat value head is reliable and truncation would hide consequences from earlier steps, decision record 238), unless combat_explore_cut
            def step_cut(t):        # advantage cut points: forced-exploration steps; with combat_fight_boot also each fight end (decision record 270, full runs only)
                c = t["forced"] if cfg.combat_explore_cut else t["forced"] & t["macro"]
                if cfg.combat_fight_boot and t["mode"] == MODE_RUN:
                    c = c | fight_cuts(t["ragged"].header, at_map=cfg.combat_fight_boot_map)
                return c
            cuts = [None if t.get("deferred") else step_cut(t) for t in trajs]
            luck = [0, 0.0, 0.0, 0.0, 0.0]     # luck correction (config.luck_cv): [steps, Σluck, Σluck², Σδ², Σδ'²]
            advs, rets = zip(*((t["adv"].copy(), t["ret"].copy()) if t.get("deferred") else      # cross-segment out-of-combat advantages (decision record 255)
                               gae(t["values"], t["rewards"], cfg.gamma, cfg.lam, c, t.get("boot", 0.0),
                                   t.get("nv") if cfg.luck_cv_apply else None, luck) for t, c in zip(trajs, cuts)))
            if not cfg.luck_cv_apply:      # measure only: still compute luck stats, advantages unchanged
                for t in trajs:
                    if not t.get("deferred") and t.get("nv") is not None:
                        v_ = t["values"]; nx = np.append(v_[1:], t.get("boot", 0.0)); nv_ = t["nv"]
                        if len(nv_) == len(v_) and (m_ := np.isfinite(nv_)).any():
                            lk = nx[m_] - nv_[m_]; d0 = t["rewards"][m_] + cfg.gamma * nx[m_] - v_[m_]
                            luck[0] += int(m_.sum()); luck[1] += float(lk.sum()); luck[2] += float((lk * lk).sum())
                            luck[3] += float((d0 * d0).sum()); luck[4] += float(((d0 - cfg.gamma * lk) ** 2).sum())
            for t, a_, r_ in zip(trajs, advs, rets):
                if not t.get("deferred"):
                    gae_macro(t["values"], t["rewards"], t["macro"], cfg.macro_lam, a_, r_, t["forced"], t.get("boot", 0.0))
                r_[t["legacy"]] = t["values"][t["legacy"]]      # value target = original value: this step's return belongs to the swapped action, not the policy's (old-approach trajectories only)
            # Per-act de-meaning of the fight-end gap (Fool decision record 8): combat steps only; out-of-combat advantages were already rewritten by gae_macro
            fight_end = fight_end_center(trajs, advs, rets, cuts, cfg.gamma * cfg.lam) \
                if cfg.combat_fight_boot and cfg.combat_fight_boot_map and cfg.combat_fight_center else {}
            data = Ragged.concat([t["ragged"] for t in trajs])
            actions = np.concatenate([t["actions"] for t in trajs]); old_logp = np.concatenate([t["logp"] for t in trajs])
            beh_logp = np.concatenate([t["logp_mu"] if t["mu_ok"] else t["logp"] for t in trajs])    # behaviour probs for ratios
            adv = np.concatenate(advs); ret = np.concatenate(rets)
            macro = np.concatenate([t["macro"] for t in trajs])
            fresh = np.concatenate([t["fresh"] for t in trajs])
            forced = np.concatenate([t["forced"] for t in trajs])
            legacy = np.concatenate([t["legacy"] for t in trajs])
            # Deterministic deployed-style steps (search_collect, sts2rl/actor_search.py): actions weren't policy samples, so no policy gradient and no combat advantage normalization; returns and values as usual
            det = np.concatenate([t["det"] if t.get("det") is not None and len(t["det"]) == t["len"] else np.zeros(t["len"], bool) for t in trajs])
            use = np.flatnonzero(fresh)
            if cfg.combat_value_frac < 1:       # out-of-combat-only training (decision record 267): only a subset of combat steps trains the value and auxiliary heads
                use = use[macro[use] | (np.random.random(len(use)) < cfg.combat_value_frac)]
            # Out-of-combat and combat advantages have different scales and are normalized separately; out-of-combat decisions are weighted in the policy loss
            adv_n, policy_weight = policy_advantages(adv, trajs, fresh, macro, legacy, cfg.grpo_gae_mix, det)
            w_pi = np.where(legacy, 0.0, np.where(macro, 0.0 if cfg.combat_only_pi else cfg.macro_pi_coef, 0.0 if cfg.macro_only_pi else 1.0)).astype(np.float32)   # old approach: forced-exploration steps excluded from the policy gradient
            w_pi *= policy_weight
            w_pi[det] = 0.0
            det_used = int(det[use].sum())
            N = len(use)
            # Out-of-combat effective samples (decision record 197, stats only): per decision type [trained steps, multi-option, swapped, sum of |normalized advantage| on multi-option steps, sum of policy weight x |advantage| on multi-option steps]
            dec = data.header[:, 1].astype(np.int64); multi = np.diff(data.cand_off) > 1
            macro_eff = {}
            for d in np.unique(dec[fresh & macro]):
                m = fresh & macro & (dec == d); mm = m & multi
                macro_eff[DecisionKind(int(d)).name] = [int(m.sum()), int(mm.sum()), int((m & forced).sum()),
                                                        round(float(np.abs(adv_n[mm]).sum()), 1), round(float((w_pi[mm] * np.abs(adv_n[mm])).sum()), 1)]
            if (run_dir / "DUMP").exists():     # for tuning: dump this batch's learning data for offline benchmarking, then delete the marker
                import pickle
                (run_dir / "DUMP").unlink()
                with open(run_dir / "batch_dump.pkl", "wb") as f:
                    pickle.dump(data.select(use), f)

            # ---- PPO update
            # Drill schedule (decision record 287): linear LR decay, anchor coefficient decaying to 0, value-only training at the start
            lr_now, warmup_left, warming_up = scheduled_learning_rate(
                cfg.lr, version, cfg.lr_decay_until, cfg.lr_final_frac, warmup_left, cfg.opt_warmup)
            anc_coef = cfg.combat_anchor_coef * (max(0.0, 1.0 - version / cfg.combat_anchor_until) if cfg.combat_anchor_until else 1.0)
            teacher_on = teacher is not None and anc_coef > 0
            value_only = version < cfg.value_warmup_until
            if warming_up or cfg.lr_decay_until or lr_now != cfg.lr:
                for g in opt.param_groups:
                    g["lr"] = lr_now * ((cfg.sf_lr or cfg.lr) / cfg.lr if cfg.sf_adam else 1.0)     # schedule-free LR scaled the same way
                if muon is not None:
                    muon.lr = (cfg.muon_lr or cfg.lr) * lr_now / cfg.lr
            t_learn = time.time(); t_prep = t_learn - t_prep
            stats = {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0,
                     "entropy_macro": 0.0, "loss_v_macro": 0.0, "entropy_map": 0.0}; nb = 0; nb_macro = 0; nb_map = 0
            map_coef = (cfg.ent_coef_map if cfg.ent_coef_map is not None and (cfg.ent_map_until is None or version < cfg.ent_map_until)
                        else cfg.ent_coef_macro)
            net.train()
            epochs_done = 0; timing = {}
            # ppo_olp = behaviour probs (for ratios), ppo_klp = the policy's own probs (for KL, excluding swapped steps: actions the policy rarely picks)
            # ppo_g: groups for out-of-combat learning diagnostics (decision record 200, stats only): multi-option out-of-combat decisions as decision type x 2 + swapped, combat steps DIAG_COMBAT, single-option out-of-combat decisions DIAG_SINGLE (not tracked)
            anc = np.concatenate([t["anc"] if t.get("anc") is not None and len(t["anc"]) == t["len"] else np.zeros(t["len"], bool) for t in trajs])
            diag_g = np.where(macro & multi, np.where(anc, DIAG_ANCIENT + forced, dec * 2 + forced),
                              np.where(macro, DIAG_SINGLE, np.where(forced, DIAG_COMBAT_F, DIAG_COMBAT))).astype(np.int64)
            per_step = {"ppo_a": actions, "ppo_olp": beh_logp, "ppo_adv": adv_n, "ppo_ret": ret, "ppo_w": w_pi,
                        "ppo_klp": old_logp, "ppo_klw": (~forced).astype(np.float32), "ppo_g": diag_g}
            if cfg.grpo_policy_as_run:
                per_step["value_mode"] = np.concatenate([np.full(t["len"], t["mode"], np.int64) for t in trajs])
            if cfg.model.combat_aux:     # combat auxiliary labels (decision record 261): absent for old actors and cross-segment out-of-combat trajectories, treated as unlabeled
                aux_get = lambda t, k, dt: t[k] if t.get(k) is not None and len(t[k]) == t["len"] else np.zeros(t["len"], dt)
                per_step["aux_m"] = np.concatenate([aux_get(t, "aux_m", bool) for t in trajs]).astype(np.float32) * (~macro)
                per_step["aux_win"] = np.concatenate([aux_get(t, "aux_win", np.float32) for t in trajs])
                per_step["aux_hp"] = np.concatenate([aux_get(t, "aux_hp", np.float32) for t in trajs])
            if fh_opt is not None:      # candidate future readout labels: absent for old actors and out-of-combat steps, treated as unlabeled
                fh_get = lambda t, k, shape, dt: (t[k] if t.get(k) is not None and len(t[k]) == t["len"] else np.zeros((t["len"],) + shape, dt))
                per_step["fh_m"] = np.concatenate([fh_get(t, "fh_m", (), bool) for t in trajs]).astype(np.float32) * (~macro)
                per_step["fh_y"] = np.concatenate([fh_get(t, "fh_y", (cfg.model.fh_dims,), np.float32) for t in trajs]).astype(np.float32)
            if co is not None:      # sure-win outcome head labels: absent for old actors, practice fights and cross-segment out-of-combat trajectories, treated as unlabeled
                co_get = lambda t, k, shape, dt, fill: (t[k] if t.get(k) is not None and len(t[k]) == t["len"]
                                                        else np.full((t["len"],) + shape, fill, dt))
                per_step["co_m"] = np.concatenate([co_get(t, "co_m", (), bool, False) for t in trajs]).astype(np.float32)
                per_step["co_hp"] = np.concatenate([co_get(t, "co_hp", (), np.float32, 0.0) for t in trajs]).astype(np.float32)
                per_step["co_vid"] = np.concatenate([co_get(t, "co_vid", (CO_POT_SLOTS,), np.int64, 0) for t in trajs]).astype(np.int64)
                per_step["co_y"] = np.concatenate([co_get(t, "co_y", (CO_POT_SLOTS,), np.float32, -1.0) for t in trajs]).astype(np.float32)
            co_acc = torch.zeros(4, device=device)    # outcome heads: HP cross-entropy sum, potion cross-entropy sum, minibatches trained, potion labels
            fh_acc = torch.zeros(2, device=device)    # future readout head: normalized MSE sum, labeled minibatches
            rcy_acc = torch.zeros(3, device=device)   # recycling (record 26): sum of KL(second pass, first pass), sum of top-choice agreement, minibatches
            hl_beta_cur = float(net.hl_beta) if cfg.model.value_hl else 0.0
            # Categorical cross-entropy coefficient (decision record 261 addendum 4): with hl_coef_from, ramp linearly from 0 to hl_coef over hl_coef_ramp versions;
            # the scalar MSE stays at full weight when the head reads the trunk only or with hl_scalar_full, otherwise 1 − β
            hl_coef_cur = (cfg.hl_coef * float(np.clip((version - cfg.hl_coef_from) / max(1, cfg.hl_coef_ramp), 0.0, 1.0))
                           if cfg.hl_coef_from is not None else cfg.hl_coef)
            w_scalar = 1.0 if (cfg.model.hl_detach or cfg.hl_scalar_full) else 1.0 - hl_beta_cur
            # Stats accumulate on the GPU and are fetched once per pass (needed for KL early stop); previously ~10 .item() / .any() per minibatch, each forcing a host sync
            acc = torch.zeros(10, device=device)      # loss_pi, loss_v, entropy, kl, clip_frac, ent_macro, v_macro, n_macro, ent_map, n_map
            # Decision record 261: cross-entropy, categorical-expectation MSE, scalar MSE (each with an out-of-combat copy); auxiliary outcome cross-entropy, HP-loss MSE, mean label, mean prediction, labeled minibatches
            acc2 = torch.zeros(11, device=device)
            acc3 = torch.zeros(3, device=device)      # combat anchoring (decision record 267): KL sum, sum of combat-step top-choice agreement with teacher, minibatches counted
            acc_skl = torch.zeros(4, device=device)   # search KL: KL sum, sum of top-choice agreement with search target, minibatches counted, sum of label age (versions)
            if skl is not None:
                skl.version = version
            # Training health stats (decision record 220, stats only): explained variance of value vs return at batch start (combat / out-of-combat); pre-clip gradient norm; per-group update size relative to weights this version
            vals_all = np.concatenate([t["values"] for t in trajs]).astype(np.float64)
            health = {"ev": {"combat": explained_variance(vals_all[fresh & ~macro], ret[fresh & ~macro].astype(np.float64)),
                             "macro": explained_variance(vals_all[fresh & macro & ~legacy], ret[fresh & macro & ~legacy].astype(np.float64))}}
            if value_probe:
                health["value_probe"] = value_probe.observe(net, data, trajs, ret, fresh & ~legacy, macro, version,
                    actions=actions, behavior_logp=beh_logp, advantages=adv_n, policy_weights=w_pi,
                    value_modes=per_step.get("value_mode"))
            hgroups = _health_groups(net)
            with torch.no_grad():
                h_before = {k: [p.detach().clone() for p in ps] for k, ps in hgroups.items()}
            gn_acc = torch.zeros(3, device=device)    # sum of pre-clip gradient norms, minibatches above max_grad_norm, minibatches counted
            skipped = torch.zeros((), device=device)  # minibatches skipped for non-finite gradients (also excluded from the stats above)
            diag = torch.zeros(cfg.epochs, DIAG_N, len(DIAG_COLS), device=device)     # diagnostics accumulated per pass and group (columns in DIAG_COLS)
            acc_n = max(1, int(cfg.grad_accum))
            gd_acc = {"n": 0}
            n_mb_ep = -(-len(use) // cfg.minibatch)    # minibatches per pass (the last group may have fewer than acc_n)
            for _ in range(cfg.epochs):
                ep = torch.zeros(2, device=device)      # KL sum and minibatch count for this pass
                k_mb = 0
                for idx, b in minibatches(data, np.random.permutation(use), cfg.minibatch, device, timing, per_step, packed=net.fast, workers=cfg.collate_workers):
                    a, olp, A, R, W = b["ppo_a"], b["ppo_olp"], b["ppo_adv"], b["ppo_ret"], b["ppo_w"]
                    klp, keep = b["ppo_klp"], b["ppo_klw"]
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                        logits, v, _phi, ex = fwd(b)
                    logits, v = logits.float(), v.float()
                    dist = torch.distributions.Categorical(logits=logits, validate_args=False)     # argument validation would sync
                    lp = dist.log_prob(a); ratio = torch.exp(lp - olp)
                    l_pi = -(W * torch.min(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A)).sum() / W.sum()
                    l_v = F.mse_loss(v, R)
                    l_vt = l_v      # value term entering the loss; with the categorical head, (1 − β) x scalar MSE + hl_coef x cross-entropy
                    if cfg.model.value_hl:
                        z = ex["hl_logits"].float(); vs = ex["v_scalar"].float()
                        logq = F.log_softmax(z, -1)
                        l_hl = -(hl_target(R, net.hl_edges, cfg.hl_sigma) * logq).sum(-1).mean()
                        l_vs = F.mse_loss(vs, R)
                        # When the head reads the trunk only, the scalar head always trains the trunk at full weight (cross-entropy can't reach the trunk; lowering the scalar term by 1 − β would leave the trunk with no value gradient)
                        l_vt = w_scalar * l_vs + hl_coef_cur * l_hl
                    ent_all = dist.entropy(); ent = ent_all.mean()
                    # Per-row entropy coefficient: out-of-combat decisions use ent_coef_macro (map decisions map_coef), others ent_coef
                    is_map = b["decision"] == int(DecisionKind.MAP)
                    ent_w = torch.where(is_map, map_coef, torch.where(b["macro"], cfg.ent_coef_macro, 0.0 if cfg.macro_only_pi else cfg.ent_coef))
                    if cfg.combat_only_pi:      # combat phase (decision record 270): no entropy bonus on out-of-combat steps
                        ent_w = torch.where(b["macro"], 0.0, ent_w)
                    loss = l_pi + cfg.vf_coef * (cfg.ppg_pi_vf if cfg.ppg_every > 0 else 1.0) * l_vt - (ent_w * ent_all).mean()
                    if cfg.model.combat_aux:
                        am = b["aux_m"]; na = am.sum().clamp(min=1); ao = ex["aux"].float()
                        l_aw = (F.binary_cross_entropy_with_logits(ao[:, 0], b["aux_win"], reduction="none") * am).sum() / na
                        l_ah = (((ao[:, 1] - b["aux_hp"]) ** 2) * am).sum() / na
                        loss = loss + cfg.aux_coef * (l_aw + cfg.aux_hp_w * l_ah)
                    if fh_opt is not None:      # candidate future readout head: readouts of the actually chosen candidate, MSE normalized by per-dim running std (Fool decision record 25)
                        fm_ = b["fh_m"]
                        rowmap = torch.full(logits.shape, -1, dtype=torch.long, device=device).index_put_(
                            (b["cand_step"], b["cand_slot"]), torch.arange(b["cand_step"].shape[0], device=device))
                        rows = rowmap.gather(1, a[:, None]).squeeze(1)
                        fm_ = fm_ * (rows >= 0).float(); nf = fm_.sum().clamp(min=1)
                        pf = ex["fh"].float()[rows.clamp(min=0)]
                        yf = b["fh_y"]
                        with torch.no_grad():       # running std: only updated on minibatches with more than 16 labeled steps (no host sync)
                            mu_ = (yf * fm_[:, None]).sum(0) / nf
                            sd_b = (((yf - mu_) ** 2 * fm_[:, None]).sum(0) / nf).sqrt().clamp(min=1e-3)
                            w_sd = 0.01 * (fm_.sum() > 16).float()
                            fh_sd.mul_(1.0 - w_sd).add_(w_sd * sd_b)
                        l_fh = ((((pf - yf) / fh_sd) ** 2).mean(1) * fm_).sum() / nf
                        loss = loss + cfg.fh_coef * l_fh
                        fh_acc += torch.stack([l_fh.detach() * (fm_.sum() > 0).float(), (fm_.sum() > 0).float()])
                    if "rcy_l1" in ex:      # how much recycling changed: KL(second pass ‖ first pass) per-row mean, top-choice agreement (read-only, not in the loss)
                        with torch.no_grad():
                            lp2 = torch.log_softmax(logits, -1); lp1 = torch.log_softmax(ex["rcy_l1"].float(), -1)
                            p2 = lp2.exp()
                            kl_r = torch.where(p2 > 0, p2 * (lp2 - lp1), torch.zeros_like(p2)).sum(-1).mean()
                            agree = (logits.argmax(-1) == ex["rcy_l1"].argmax(-1)).float().mean()
                            rcy_acc += torch.stack([kl_r, agree, torch.ones_like(agree)])
                    if co is not None:      # outcome heads: separate loss and Adam step on a detached trunk copy (not in loss, no effect on policy/value gradients)
                        cm = b["co_m"]
                        if bool(cm.sum() > 0):
                            hl_c, pl_c = co(ex["g"], net.id_emb, b["co_vid"])
                            l_ch = ((-(hl_target(b["co_hp"], co.edges, 0.75) * F.log_softmax(hl_c, -1)).sum(-1)) * cm).sum() / cm.sum()
                            pm_ = ((b["co_y"] >= 0) & (b["co_vid"] > 0)).float() * cm[:, None]
                            l_cp = (F.binary_cross_entropy_with_logits(pl_c, b["co_y"].clamp(min=0), reduction="none") * pm_).sum() / pm_.sum().clamp(min=1)
                            co_opt.zero_grad(set_to_none=True)
                            (l_ch + 0.5 * l_cp).backward()
                            co_opt.step()
                            co_acc += torch.stack([l_ch.detach(), l_cp.detach(), torch.ones((), device=device), pm_.sum().detach()])
                    if teacher_on:     # combat anchoring (decision record 267): KL(teacher ‖ current) on combat steps, averaged over combat steps
                        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                            t_lg = teacher(b)[0]
                        t_lp = torch.log_softmax(t_lg.float(), -1); s_lp = torch.log_softmax(logits, -1)
                        cm = (torch.ones_like(b["macro"]) if cfg.combat_anchor_rows == "all" else b["macro"] if cfg.combat_anchor_rows == "macro" else ~b["macro"]).float(); ncm = cm.sum().clamp(min=1)     # which steps to anchor (decision record 270; all = every step, decision record 274)
                        kl_row = torch.where(t_lp > -1e30, t_lp.exp() * (t_lp - s_lp), torch.zeros_like(t_lp)).nan_to_num(0.0).sum(-1)
                        l_anc = (kl_row * cm).sum() / ncm
                        loss = loss + anc_coef * l_anc
                    skl_on = False
                    if skl is not None:     # search KL (pilot): KL(search-improved distribution ‖ current policy) on another batch of searched states; skipped if no label batch is ready for this minibatch
                        sb = skl.next_batch()
                        if sb is not None:
                            d_s, t_s, age_s = sb
                            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                                # Use the learner's compiled forward (shapes are dynamic anyway): uncompiled costs ~5.5 s more per version (fixed per-call overhead); fall back to uncompiled on compile errors
                                try:
                                    lg_s = (fwd if skl_compiled[0] else net.forward_all)(d_s)[0]
                                except Exception as e:
                                    if not skl_compiled[0]:
                                        raise
                                    skl_compiled[0] = False
                                    print(f"search KL: compiled forward failed ({str(e)[:200]}), switching to uncompiled", flush=True)
                                    lg_s = net.forward_all(d_s)[0]
                            l_skl, agree_s = search_kl_loss(lg_s, t_s)
                            loss = loss + cfg.search_kl_coef * l_skl
                            skl_on = True
                    if cfg.grad_decomp:      # gradient decomposition (diagnostic, decision record 261 addendum): trunk gradient of each (scaled) loss term, no param update, exit when done
                        terms = {"policy": l_pi, "entropy": -(ent_w * ent_all).mean(),
                                 "value_scalar": cfg.vf_coef * ((w_scalar * l_vs) if cfg.model.value_hl else l_v)}
                        if cfg.model.value_hl:
                            terms["hl_ce"] = cfg.vf_coef * hl_coef_cur * l_hl
                        if cfg.model.combat_aux:
                            terms["aux_win"] = cfg.aux_coef * l_aw; terms["aux_hp"] = cfg.aux_coef * cfg.aux_hp_w * l_ah
                        if teacher_on:
                            terms["anchor"] = anc_coef * l_anc
                        terms["total"] = loss
                        grad_decomp_step(net, terms, gd_acc)
                        if gd_acc["n"] >= cfg.grad_decomp_mb:
                            out = grad_decomp_report(gd_acc, version)
                            (run_dir / "grad_decomp.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
                            print("Gradient breakdown: " + json.dumps(out, ensure_ascii=False), flush=True)
                            raise SystemExit(0)
                        k_mb += 1; nb += 1
                        continue
                    # Gradient accumulation (decision record 225): losses of a group of acc_n minibatches are averaged over the group and accumulated, stepping at group end; acc_n 1 matches per-minibatch updates
                    if k_mb % acc_n == 0:
                        opt.zero_grad(set_to_none=True)
                        if fh_opt is not None:
                            fh_opt.zero_grad(set_to_none=True)
                        g_size = min(acc_n, n_mb_ep - k_mb)
                    (loss / g_size).backward()
                    k_mb += 1
                    if k_mb % acc_n == 0 or k_mb >= n_mb_ep:
                        if value_only:          # value-only training (decision record 287): other params have no grads, so fused Adam leaves them alone
                            for q in nonvalue_params:
                                q.grad = None
                        bad = guarded_step(net, opt, cfg.max_grad_norm, own_clip); skipped += bad
                        if fh_opt is not None and not bool(bad):     # readout head: grads already clipped separately in guarded_step; skipped if non-finite
                            fh_opt.step()
                        if cfg.weight_decay > 0:    # decoupled weight decay (decision record 287): in value-only training only value-side params decay
                            with torch.no_grad():
                                torch._foreach_mul_(decay_value if value_only else decay_params, 1.0 - lr_now * cfg.weight_decay)
                        with torch.no_grad():
                            gn_ok = (1.0 - bad) * torch.isfinite(guarded_step.last_gn).float()
                            gn_acc += torch.stack([torch.nan_to_num(guarded_step.last_gn.float(), nan=0.0, posinf=0.0) * gn_ok,
                                                   (guarded_step.last_gn > cfg.max_grad_norm).float() * gn_ok, gn_ok])
                    else:
                        bad = torch.zeros((), device=device)
                    with torch.no_grad():
                        r_pi = torch.exp(lp - klp)
                        kl = (((r_pi - 1) - (lp - klp)) * keep).sum() / keep.sum().clamp(min=1)
                        mb = b["macro"].float(); mm = is_map.float()
                        n_mb, n_mm = mb.sum(), mm.sum()
                        # Out-of-combat entropy and value error tracked separately (entropy mixes in combat steps); averaged per minibatch then over "minibatches containing such decisions", as before
                        row = torch.stack([l_pi.detach(), l_v.detach(), ent.detach(), kl, ((ratio - 1).abs() > cfg.clip).float().mean(),
                                           (ent_all * mb).sum() / n_mb.clamp(min=1), ((v - R) ** 2 * mb).sum() / n_mb.clamp(min=1), (n_mb > 0).float(),
                                           (ent_all * mm).sum() / n_mm.clamp(min=1), (n_mm > 0).float()])
                        acc += torch.where(bad > 0, 0.0, row)
                        if cfg.model.value_hl or cfg.model.combat_aux:
                            r2 = torch.zeros(11, device=device)
                            if cfg.model.value_hl:
                                v_hl = logq.exp() @ net.hl_centers
                                r2[0] = l_hl.detach(); r2[1] = ((v_hl - R) ** 2).mean(); r2[2] = l_vs.detach()
                                hm = -(hl_target(R, net.hl_edges, cfg.hl_sigma) * logq).sum(-1)
                                r2[3] = (hm * mb).sum() / n_mb.clamp(min=1); r2[4] = ((v_hl - R) ** 2 * mb).sum() / n_mb.clamp(min=1)
                                r2[5] = ((vs - R) ** 2 * mb).sum() / n_mb.clamp(min=1)
                            if cfg.model.combat_aux:
                                has = (am.sum() > 0).float()
                                r2[6] = l_aw.detach() * has; r2[7] = l_ah.detach() * has
                                r2[8] = (b["aux_win"] * am).sum() / na * has; r2[9] = (torch.sigmoid(ao[:, 0]) * am).sum() / na * has; r2[10] = has
                            acc2 += torch.where(bad > 0, 0.0, r2)
                        if teacher_on:
                            agree = ((t_lg.argmax(-1) == logits.argmax(-1)).float() * cm).sum() / ncm
                            acc3 += torch.where(bad > 0, 0.0, torch.stack([l_anc.detach(), agree, (cm.sum() > 0).float()]))
                        if skl_on:
                            acc_skl += torch.where(bad > 0, 0.0, torch.stack([l_skl.detach(), agree_s, torch.ones((), device=device),
                                                                              torch.full((), age_s, device=device)]))
                        ep += torch.where(bad > 0, 0.0, torch.stack([kl, torch.ones((), device=device)]))
                        pos, neg = (A > 0).float(), (A < 0).float(); lpd = lp.detach()
                        cols = torch.stack([torch.ones_like(ratio), ratio, ratio * ratio, ((ratio - 1).abs() > cfg.clip).float(),
                                            ((ratio < 0.5) | (ratio > 2.0)).float(), lpd, lpd * pos, pos, lpd * neg, neg,
                                            pos * (ratio > 1 + cfg.clip).float(), neg * (ratio < 1 - cfg.clip).float()], 1)
                        diag[epochs_done].index_add_(0, b["ppo_g"], cols * (1.0 - bad))
                    nb += 1
                epochs_done += 1
                epoch_kl, epoch_nb = ep.tolist()
                if epoch_kl / max(epoch_nb, 1) > 1.5 * cfg.target_kl:
                    break
            acc = acc.tolist(); nb_macro, nb_map = acc[7], acc[9]
            n_skip = int(skipped.item()); nb -= n_skip
            if n_skip:
                # Archive this batch's learning data to trace non-finite values offline; keep at most 5 (~200 MB each)
                nan_dir = run_dir / "nan_batches"; nan_dir.mkdir(exist_ok=True)
                if len(list(nan_dir.glob("v*.pkl"))) < 5:
                    import pickle
                    with open(nan_dir / f"v{version + 1}.pkl", "wb") as f:
                        pickle.dump({"version": version + 1, "skipped": n_skip, "data": data.select(use),
                                     **{k: v[use] for k, v in per_step.items()}, "adv_raw": adv[use], "forced": forced[use], "macro": macro[use]}, f)
                print(f"Version {version + 1}: skipped {n_skip} batches with non-finite gradients", flush=True)
            for i, k in enumerate(("loss_pi", "loss_v", "entropy", "approx_kl", "clip_frac")):
                stats[k] = acc[i]
            stats["entropy_macro"], stats["loss_v_macro"], stats["entropy_map"] = acc[5], acc[6], acc[8]
            for k in stats: stats[k] /= max(nb_macro if k.endswith("_macro") else nb_map if k.endswith("_map") else nb, 1)
            stats["ent_coef_map"] = map_coef
            a2 = acc2.tolist()
            if cfg.model.value_hl:      # categorical value head (decision record 261): cross-entropy, categorical-expectation MSE and scalar MSE for all and out-of-combat steps (loss_v is for the value actually used)
                stats |= {"hl_beta": round(hl_beta_cur, 4), "hl_coef": round(hl_coef_cur, 4), "loss_hl": a2[0] / max(nb, 1), "loss_v_hl": a2[1] / max(nb, 1), "loss_v_scalar": a2[2] / max(nb, 1),
                          "loss_hl_macro": a2[3] / max(nb_macro, 1), "loss_v_hl_macro": a2[4] / max(nb_macro, 1), "loss_v_scalar_macro": a2[5] / max(nb_macro, 1)}
            if cfg.model.combat_aux:    # combat auxiliary heads: outcome cross-entropy, remaining HP-loss MSE, mean label (win rate) and mean prediction, averaged over labeled minibatches
                na_ = max(a2[10], 1)
                stats |= {"aux_win_loss": a2[6] / na_, "aux_hp_loss": a2[7] / na_, "aux_win_y": a2[8] / na_, "aux_win_p": a2[9] / na_,
                          "aux_n": int(per_step["aux_m"][use].sum())}
            if cfg.model.recycle:       # recycling (record 26): KL of second vs first pass, top-choice agreement, norm of rcy_ layer weights (distance from 0)
                r_ = rcy_acc.tolist()
                stats |= {"rcy_kl": r_[0] / max(r_[2], 1), "rcy_agree": r_[1] / max(r_[2], 1),
                          "rcy_w": round(float(sum(m.weight.detach().norm() ** 2 for m in (net.rcy_a, net.rcy_b, net.rcy_c, net.rcy_p)) ** 0.5), 5)}
            if fh_opt is not None:      # future readout head: normalized MSE (~1 means just guessing the mean), label count, per-dim running std, norm of residual output layer weights (distance from 0)
                f_ = fh_acc.tolist()
                stats |= {"fh_loss": f_[0] / max(f_[1], 1), "fh_n": int(per_step["fh_m"][use].sum()), **{f"fh_sd_{n_}": x for n_, x in zip(("adv", "hp", "left", "win", "lose"), fh_sd.tolist())},
                          "fh_res_w": round(float(net.fh_res[2].weight.detach().norm()), 5), "fh_res_b": round(float(net.fh_res[2].bias.detach().abs().sum()), 5)}
            if co is not None:
                c_ = co_acc.tolist()
                stats |= {"co_hp_loss": c_[0] / max(c_[2], 1), "co_pot_loss": c_[1] / max(c_[2], 1), "co_n": int(per_step["co_m"][use].sum()),
                          "co_pot_n": int(c_[3])}
            stats["nan_skipped"] = n_skip
            if det_used:
                stats["det_steps"] = det_used       # search_collect: deployed-style steps this version (no policy gradient)
            if teacher_on:
                a3 = acc3.tolist()
                stats |= {"anchor_kl": a3[0] / max(a3[2], 1), "anchor_agree": a3[1] / max(a3[2], 1), "anchor_coef": anc_coef}
            if skl is not None:
                s_ = acc_skl.tolist()
                stats |= {"skl_kl": s_[0] / max(s_[2], 1), "skl_agree": s_[1] / max(s_[2], 1), "skl_n": int(s_[2]), "skl_age": s_[3] / max(s_[2], 1),
                          "skl_buf": skl.size(), "skl_read": skl.stat["read"], "skl_empty": skl.stat["empty"], "skl_coef": cfg.search_kl_coef}
                if skl.stat["err"]:
                    stats["skl_err"] = skl.stat["err"]
            stats["lr_now"] = lr_now
            if muon is not None:
                stats["muon_lr"] = muon.lr
            if value_only:
                stats["value_only"] = True
            mdiag = macro_diag(diag[:max(epochs_done, 1)].cpu().numpy())
            with torch.no_grad():
                gs, gc, gnn = gn_acc.tolist()
                health["grad_norm"] = round(gs / max(gnn, 1), 4); health["grad_clip_frac"] = round(gc / max(gnn, 1), 4)
                health["upd"] = {k: round(float(torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in zip(ps, h_before[k])))
                                                  / torch.sqrt(sum((q ** 2).sum() for q in h_before[k])).clamp(min=1e-12)), 6)
                                 for k, ps in hgroups.items()}
            del h_before
            t_ppo = time.time() - t_learn
            # ---- Phasic policy gradient (decision record 266): store this version's sampled states, run an auxiliary phase every ppg_every versions
            ppg_stats = {}
            if cfg.ppg_every > 0:
                keep = use if cfg.ppg_keep >= 1 else np.sort(np.random.choice(use, max(1, int(len(use) * cfg.ppg_keep)), replace=False))
                item = {"data": data.select(keep), "ret": ret[keep].astype(np.float32)}
                if "value_mode" in per_step:
                    item["value_mode"] = per_step["value_mode"][keep]
                if cfg.model.combat_aux:
                    item.update({k: per_step[k][keep] for k in ("aux_m", "aux_win", "aux_hp")})
                ppg_buf.append(item); ppg_buf = ppg_buf[-cfg.ppg_every:]
                if (version + 1) % cfg.ppg_every == 0 and len(ppg_buf) >= cfg.ppg_every:
                    ppg_stats = ppg_aux_phase(net, fwd, opt, ppg_buf, cfg, device, own_clip,
                                              hl_coef_cur if cfg.model.value_hl else 0.0, w_scalar if cfg.model.value_hl else 1.0)
                    ppg_buf = []
            # ---- Deck-scoring head: train one step per update on a batch of recent labels
            phi_stats = {}
            if phi_fresh and cfg.phi_holdout:
                phi_stats["phi_fresh"] = phi_holdout(net, phi_fresh, device)
            if cfg.phi_coef > 0 and len(phi_buf) >= cfg.phi_batch:
                pick = np.random.choice(len(phi_buf), cfg.phi_batch, replace=False)
                items = [phi_buf[j] for j in pick]
                z, y, l_phi, phi_skip = phi_update(net, opt_phi if opt_phi is not None else opt, items, cfg, device)
                phi_stats["phi_skipped"] = phi_skip
                phi_steps += 1 - phi_skip
                with torch.no_grad():
                    pred = torch.sigmoid(z).cpu().numpy(); acts_ = np.array([x["act"] for x in items]); yy = y.cpu().numpy()
                    # Per act: [samples, mean prediction, mean actual] (calibration on the dashboard)
                    phi_stats |= {"phi_loss": round(l_phi.item(), 4),
                                 "phi_calib": [[int((acts_ == a).sum()), round(float(pred[acts_ == a].mean()), 4) if (acts_ == a).any() else None,
                                                round(float(yy[acts_ == a].mean()), 4) if (acts_ == a).any() else None] for a in range(3)]}
            # ---- Win-prob potential model: train one step per update on a batch of recent full-run samples (~50k params, a few ms)
            if wp_net is not None and len(wp_buf) >= cfg.wp_batch:
                for _ in range(cfg.wp_iters):
                    pick = np.random.choice(len(wp_buf), cfg.wp_batch, replace=False)
                    rows = [wp_buf[j] for j in pick]
                    l = wpo.train_step(wp_net, wp_opt, [(r[0], r[1]) for r in rows], np.array([r[2] for r in rows], np.float32),
                                       np.array([r[3] for r in rows], np.float32), device)
                    wp_steps += 1; wp_loss = l if wp_loss is None else 0.98 * wp_loss + 0.02 * l
                wp_rounds += 1
            # ---- Search distillation: collect new labels (recording agreement first), then train one step on a batch
            distill_stats = {}
            if distill is not None:
                distill.poll(net, version, device, cfg.learner_bf16)
                distill_stats = distill.step(net, opt, device, cfg.learner_bf16) | distill.stats()
            net.eval()
            t_learn = time.time() - t_learn
            if not params_finite(net):
                # Still non-finite after skipping non-finite gradients: don't publish or save; place STOP so the watchdog doesn't restart, and wait for a human decision (no automatic rollback)
                (run_dir / "STOP").write_text(f"Training stopped: version {version + 1} contains non-finite parameters\n", encoding="utf-8")
                raise RuntimeError(f"Training stopped: version {version + 1} contains non-finite parameters")

            # ---- Curriculum progress (combat curriculum only)
            # Fixed Boss slots and act 2 real-snapshot practice don't change with progress and are excluded from progress adjustment; tracked separately
            boss = [t for t in ended if t["mode"] == MODE_COMBAT and t.get("slot") == "boss"]
            fights = {k: [t for t in ended if t["mode"] == MODE_COMBAT and t.get("slot") == k] for k in ("act1", "act2", "act3", "mix")}
            combat = [t for t in ended if t["mode"] == MODE_COMBAT and t.get("slot") is None]
            # Full-run stats (floors, win rate, death causes, Boss pass rates) only count games starting at floor 1; mid-run starts are recorded separately as mid_runs (2026-10-26)
            runs = [t for t in ended if t["mode"] == MODE_RUN and not t.get("start_act")]
            mids = [t for t in ended if t["mode"] == MODE_RUN and t.get("start_act")]
            win_rate = float(np.mean([t["win"] for t in combat])) if combat else 0.5
            if not combat:
                pass
            elif win_rate > cfg.progress_up_winrate: progress = min(1.0, progress + cfg.progress_step)
            elif win_rate < cfg.progress_down_winrate: progress = max(0.0, progress - cfg.progress_step)
            version += 1; total_steps += N; steps_since += N
            if cfg.model.value_hl and stats.get("loss_v_scalar"):
                r = stats["loss_v_hl"] / max(stats["loss_v_scalar"], 1e-8)
                hl_ratio = r if hl_ratio is None else 0.9 * hl_ratio + 0.1 * r
                if cfg.hl_start is not None and version >= cfg.hl_start and hl_ratio <= cfg.hl_gate:
                    net.hl_beta.fill_(min(1.0, float(net.hl_beta) + 1.0 / max(1, cfg.hl_ramp)))
                stats["hl_ratio"] = hl_ratio
            if ema is not None:
                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        if k in ema:
                            ema[k].lerp_(v.detach().float(), 1.0 - cfg.ema_decay)
            publish(net, weights_path, version, progress, shaping(), pub_extra())
            if bridge is not None:
                bridge.set_version(version)

            # ---- Logging
            now = time.time(); sps = steps_since / (now - t_last); t_last, steps_since = now, 0
            def mean(xs, k):     # trajectories missing this field (e.g. the co-collector still running old code) count as 0, so the learner doesn't exit
                return round(float(np.mean([x.get(k, 0.0) for x in xs])), 4) if xs else None
            run_floors = [t["floor"] for t in runs]
            boss_deck = [[[0, 0] for _ in range(len(DECK_BINS) + 1)] for _ in range(3)]
            for t in boss:
                if t["real"] and not t.get("probe") and t.get("deck_n") is not None:
                    c = boss_deck[t["act"]][deck_bin(t["deck_n"])]; c[0] += int(t["win"]); c[1] += 1
            # Card-pick and Ancient relic counts (~3 KB per line each, the two largest log items): written every card_log_every updates (decision record 197); the dashboard sums over time windows
            card_acc["cards"] += [t.get("cards") for t in runs]; card_acc["ancient"] += [t.get("ancient") for t in runs]
            flush_cards = version % max(1, cfg.card_log_every) == 0
            run_choices = {}
            for t in runs:
                for k, c in t["choices"].items():
                    run_choices[k] = run_choices.get(k, 0) + c
            # Combat-directed exploration (decision record 238): swap counts per card in games ended this batch, full runs and combat practice separately; trained combat swap steps
            cx_counts = {}
            for t in ended:
                src = "run" if t["mode"] == MODE_RUN else "practice"
                for k, c in (t.get("choices") or {}).items():
                    if k.startswith("EXPLORE:combat:") and c:
                        cx_counts[f"{src}:{k[15:]}"] = cx_counts.get(f"{src}:{k[15:]}", 0) + c
            run_deaths: dict[str, int] = {}
            run_bosses: dict[str, list[int]] = {}
            for t in runs:
                if t["death"]:
                    run_deaths[t["death"]] = run_deaths.get(t["death"], 0) + 1
                for k, w in t["bosses"]:
                    b = run_bosses.setdefault(k, [0, 0]); b[0] += int(w); b[1] += 1
            rec = {"time": round(now, 1), "version": version, "total_steps": total_steps, "sps": round(sps), "episodes": len(ended), "dropped": dropped, "stale_steps": stale, "long_kept": long_kept,
                   **({"grpo": grpo_stats} if cfg.grpo_group_size else {}),
                   **({"macro_deferred": n_deferred, "macro_pending": len(macro_pending)} if cfg.macro_cross_segment else {}),
                   # Same-seed groups (decision record 267): groups released and complete, out-of-combat steps, steps with peers and mean peer count, RMS advantage before/after adjustment on steps with peers,
                   # median index and floor of each game's first peerless out-of-combat step, groups still waiting
                   **({"group": {"groups": grp_acc.get("groups", 0), "full": grp_acc.get("full", 0), "steps": grp_acc.get("steps", 0),
                                 "peer_steps": grp_acc.get("peer_steps", 0), "peers": round(grp_acc.get("peers", 0) / max(grp_acc.get("peer_steps", 0), 1), 3),
                                 "rms_raw": round(float(np.sqrt(grp_acc.get("sq_raw", 0.0) / max(grp_acc.get("peer_steps", 0), 1))), 4),
                                 "rms_adj": round(float(np.sqrt(grp_acc.get("sq_adj", 0.0) / max(grp_acc.get("peer_steps", 0), 1))), 4),
                                 "div_idx": float(np.median(grp_acc["div_idx"])) if grp_acc.get("div_idx") else None,
                                 "div_floor": float(np.median(grp_acc["div_floor"])) if grp_acc.get("div_floor") else None,
                                 "pending": len(group_pending), "c": round(group_c, 4),
                                 "c_hat": round(grp_acc["am"] / grp_acc["mm"], 4) if grp_acc.get("mm", 0.0) > 0 else None}} if cfg.run_group > 1 else {}),
                   "combat_episodes": len(combat), "win_rate": round(win_rate, 4) if combat else None, "return": mean(combat, "reward"),
                   "hp_delta": mean(combat, "hp_delta"), "ep_len": round(float(np.mean([t.get("run_len", t["len"]) for t in ended])), 1) if ended else None,
                   "boss_episodes": len(boss),
                   # Per-act Boss wins and fights (few samples per batch; the dashboard accumulates batches before computing win rates)
                   "boss_wins": [int(sum(t["win"] for t in boss if t["act"] == a)) for a in range(3)],
                   "boss_n": [int(sum(1 for t in boss if t["act"] == a)) for a in range(3)],
                   # of which from real full-run snapshots
                   "boss_real_wins": [int(sum(t["win"] for t in boss if t["act"] == a and t["real"])) for a in range(3)],
                   "boss_real_n": [int(sum(1 for t in boss if t["act"] == a and t["real"])) for a in range(3)],
                   # Per-act real-snapshot practice (act1/act2/act3) and random builds (mix): [wins, fights], normal and elite separately, keys like act2_monster, mix_elite
                   **{f"{k}_{r.lower()}": [int(sum(t["win"] for t in ts if t["room"] == r)), int(sum(1 for t in ts if t["room"] == r))]
                      for k, ts in fights.items() for r in ("Monster", "Elite")},
                   "run_episodes": len(runs), "run_steps": int(sum(t.get("run_len", t["len"]) for t in runs)),
                   # Mid-run starts by starting act {"1": [games, steps, total floors, wins], "2": [...]}
                   **({"mid_runs": {str(a): [len(g), int(sum(t.get("run_len", t["len"]) for t in g)), int(sum(t["floor"] for t in g)), int(sum(t["win"] for t in g))]
                                    for a in (1, 2) if (g := [t for t in mids if t["start_act"] == a])}} if mids else {}),
                   "run_floor_mean": round(float(np.mean(run_floors)), 2) if runs else None,
                   "run_floor_max": int(max(run_floors)) if runs else None,
                   "run_reach_act2": round(float(np.mean([t["final_act"] >= 1 or t["win"] for t in runs])), 4) if runs else None,
                   "run_reach_act3": round(float(np.mean([t["final_act"] >= 2 or t["win"] for t in runs])), 4) if runs else None,
                   "run_win_rate": mean(runs, "win"), "run_return": mean(runs, "reward"), "run_floors": run_floors,
                   # Build training: deck-scoring reward (per-game total), share of out-of-combat decisions among learning samples, scoring head
                   "run_shaped": mean(runs, "shaped"), "run_hp_shaped": mean(runs, "hp_shaped"), "run_pot_wasted": mean(runs, "pot_wasted"),
                   "run_deck_shaped": mean(runs, "deck_shaped"), "run_dmg_shaped": mean(runs, "dmg_shaped"), "run_pot_cost": mean(runs, "pot_cost"), "run_skip_cost": mean(runs, "skip_cost"),
                   "run_relic_shaped": mean(runs, "relic_shaped"), "macro_frac": round(float((fresh & macro).sum() / max(N, 1)), 4),
                   # Out-of-combat behaviour: totals of each out-of-combat choice in full runs ended this batch (choice_key; the dashboard accumulates batches and normalizes per game)
                   "run_choices": run_choices,
                   **({"combat_explore": {**cx_counts, "steps": int((fresh & forced & ~macro).sum())}} if cfg.combat_explore else {}),
                   # Ancient three-choice relics (training full runs, with exploration): {relic: [offers in acts 1/2/3, picks]}, "_SCREEN" = screens per act and times no relic was taken; the dashboard accumulates over time
                   **({"run_ancient": merge_counts(card_acc["ancient"])} if flush_cards else {}),
                   # Card rewards (training full runs, with exploration; since 2026-10-29): keys as eval's cards; the dashboard's "card pick comparison" sums the latest window
                   **({"run_cards": merge_counts(card_acc["cards"])} if flush_cards else {}),
                   # Full runs ended this batch: death causes (games) and per-Boss [wins, fights], keys as eval's deaths, bosses; the dashboard accumulates from the start of logging
                   "run_deaths": run_deaths, "run_bosses": run_bosses,
                   # Training share per act and per out-of-combat decision type, one-step differences of forced swaps and their games' outcomes (decision record 168; accumulated on the dashboard)
                   **intake_stats(run_items, runs), "lag_split": {k: {j: h.tolist() for j, h in v.items()} for k, v in lag_split.items()},
                   "rank_lag": {str(r): [int(a), int(b), round(c / max(a, 1), 2)] for r, (a, b, c) in sorted(rank_lag.items())}, "run_segments": int(sum(1 for t in run_items if t.get("segment"))),
                   # Full runs ended this batch: elite fights [fights, potions used]; per-act Boss fight starts [fights, total potions held]
                   "run_elite": [int(sum(t["elite_fights"] for t in runs)), int(sum(t["elite_pots"] for t in runs))],
                   "run_boss_pots": [[int(sum(1 for t in runs for a, _ in t["boss_pots"] if a == k)),
                                      int(sum(h for t in runs for a, h in t["boss_pots"] if a == k))] for k in range(3)],
                   "shaping": shaping(), "phi_steps": phi_steps, "phi_buf": len(phi_buf),
                   # Win-prob potential (decision record 189): coefficient, online training steps and loss (EMA), sample buffer, total shaping in full runs ended this batch
                   "wp_coef": round(wp_coef(), 4), "wp_steps": wp_steps, "wp_rounds": wp_rounds, "wp_loss": None if wp_loss is None else round(wp_loss, 4), "wp_buf": len(wp_buf),
                   "run_wp_shaped": mean(runs, "wp_shaped"), "run_pg_shaped": mean(runs, "pg_shaped"), "run_bv_shaped": mean(runs, "bv_shaped"),
                   "phi_new": [int(sum(1 for t in ended if t.get("phi_label") and t["phi_label"]["act"] == a)) for a in range(3)],
                   "boss_probe_n": [int(sum(1 for t in boss if t["act"] == a and t.get("probe"))) for a in range(3)],
                   # Real-snapshot (excl. mid-run) Boss practice by deck-size bin [wins, fights]: [act][bin], bins in actor.DECK_BINS
                   "boss_deck": boss_deck,
                   # Solver-certified Boss practice: [wins, fights], acts 1 and 2; labeling progress: [act][winnable, labeled] (cumulative), snapshots awaiting labels
                   **({"boss_cert": [[int(sum(t["win"] for t in boss if t["act"] == a and t.get("cert"))),
                                      int(sum(1 for t in boss if t["act"] == a and t.get("cert")))] for a in range(3)]} if cfg.solver_share > 0 else {}),
                   # Act 3 second-Boss real-snapshot practice (second Boss at reduced HP): [wins, fights]
                   "boss_second": [int(sum(t["win"] for t in boss if t.get("second"))), int(sum(1 for t in boss if t.get("second")))],
                   **(label_stats.update() if cfg.solver_share > 0 else {}),
                   **phi_stats, **distill_stats, **ppg_stats,
                   # Bridge: steps used this version that came from the remote collector, and bridge traffic (since the last version)
                   "cur": {k: [int(a), int(b), int(c), int(d), round(e, 2)] for k, (a, b, c, d, e) in sorted(cur.items())}, "macro_eff": macro_eff, "macro_diag": mdiag, "health": health,
                   **({"fight_end": fight_end} if fight_end else {}),
                   # Luck correction (Ironclad decision record 20): corrected steps, mean and RMS luck, RMS δ before/after correction on those steps (applied = whether used in advantages)
                   **({"luck": {"n": luck[0], "mean": round(luck[1] / luck[0], 5), "rms": round((luck[2] / luck[0]) ** 0.5, 5),
                               "d_rms": round((luck[3] / luck[0]) ** 0.5, 5), "d_rms_cv": round((luck[4] / luck[0]) ** 0.5, 5),
                               "applied": bool(cfg.luck_cv_apply)}} if luck[0] else {}),     # fight-end gap (per act: [fights, pre-centering mean]), Fool decision record 8
                   "remote_used": int(sum(int(t["fresh"].sum()) for t in trajs if t.get("remote"))), **(bridge.stats() if bridge is not None else {}),
                   "stuck": int(sum(t["stuck"] for t in ended)) + engine_err_n, "engine_errors": engine_err_n, "progress": round(progress, 3),
                   "lag": round(float(np.mean([version - 1 - t["vers"][-1] for t in ended])), 2) if ended else None,
                   "t_collect": round(t_collect, 2), "t_learn": round(t_learn, 2), "t_prep": round(t_prep, 2), "t_ppo": round(t_ppo, 2), "t_mb_wait": round(timing.get("wait", 0.0), 2), "epochs": epochs_done,
                   **{k: v if k in ("lr_now", "muon_lr") else round(v, 4) for k, v in stats.items()}}
            if flush_cards:
                card_acc = {"cards": [], "ancient": []}
            log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()
            (run_dir / "status.json").write_text(json.dumps({
                "time": now, "started_at": started_at, "version": version, "total_steps": total_steps, "sps": round(sps),
                "progress": progress, "pid": os.getpid(), "actors": cfg.actors, "envs_per_actor": cfg.envs_per_actor,
                "learner_device": cfg.learner_device, "actor_device": cfg.actor_device, "model": cfg.to_dict()["model"]}, ensure_ascii=False), encoding="utf-8")
            if version % cfg.log_every == 0:
                print(training_progress(rec, session_start_steps, cfg.total_steps), flush=True)
            if version % cfg.save_every == 0:
                save_checkpoint(ckpt, net, opt, cfg, version, progress, total_steps, phi_steps, vocab_n, ck_extra())
    finally:
        stop.set()
        if value_probe:
            value_probe.writer.close()
        sampler_stop.set()
        if feeder:
            feeder.stop.set()
        save_checkpoint(ckpt, net, opt, cfg, version, progress, total_steps, phi_steps, vocab_n, ck_extra())
        for p in actors:
            p.join(timeout=10)
            if p.is_alive(): p.kill()
        try: weights_path.unlink()
        except OSError: pass


if __name__ == "__main__":
    main()
