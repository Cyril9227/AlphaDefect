"""Collect decision states from whole runs and finish paired alternatives from those states."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, fields
import io
import math
from pathlib import Path

import numpy as np
import torch

from decision_replays import fingerprint, logits_for
from experiment import Ragged, env
from lanes import Lanes
from sts2env.protocol import ActionKind as A, DecisionKind as D, TokenKind
from sts2rl.features import ROOM_BOSS

FAMILIES = ("route", "deck", "resource", "boss_potion")


@dataclass
class Game:
    key: str
    index: int
    seed: str
    root: dict | None = None
    prefix: list | None = None
    side: int = 0
    repeat: int = 0


def family(o):
    if o.num_actions < 2:
        return None
    if o.in_combat:
        if (
            o.act == 2
            and o.decision == D.COMBAT
            and o.tok_feats[0, 14] == ROOM_BOSS
            and np.any(o.cand_ints[:, 0] == A.USE_POTION)
        ):
            return "boss_potion"
        return None
    if o.decision == D.MAP:
        return "route"
    if o.decision in (D.CARD_SELECT, D.CARD_REWARD, D.BUNDLE):
        return "deck"
    if o.decision in (D.EVENT, D.REWARDS, D.REST_SITE, D.SHOP, D.TREASURE, D.MINIGAME):
        return "resource"
    return None


def action_identity(o, action):
    kind, token = o.cand_ints[action, :2]
    card = ()
    if token >= 0 and o.tok_ints[token, 0] == TokenKind.CARD:
        card = (int(o.tok_ints[token, 4]), float(o.tok_feats[token, 3]), float(o.tok_feats[token, 13]))
    return int(kind), o.labels[action], card


def compare_action(o, logits, best, kind, rng):
    if kind == "boss_potion":
        drink = o.cand_ints[:, 0] == A.USE_POTION
        alternatives = np.flatnonzero(drink != drink[best])
    else:
        seen = {action_identity(o, best)}
        options = []
        for a in np.argsort(-logits, kind="stable"):
            key = action_identity(o, a)
            if key not in seen:
                options.append(a)
                seen.add(key)
                if len(options) == 4:
                    break
        alternatives = np.asarray(options, dtype=np.int64)
    if not len(alternatives):
        return None
    scores = logits[alternatives]
    if kind == "boss_potion" or rng.random() < 0.7:
        return int(alternatives[scores.argmax()])
    p = np.exp((scores.astype(np.float64) - scores.max()) / 1.25)
    return int(rng.choice(alternatives, p=p / p.sum()))


def consider(s, o, logits, best, names):
    kind = family(o)
    if kind is None:
        return
    rng = s["rng"]
    alt = compare_action(o, logits, best, kind, rng)
    if alt is None:
        return
    slot = FAMILIES.index(kind)
    # Stratify by act (or first/second boss) across seeds. Weighted reservoir
    # sampling within the chosen stratum avoids always taking the earliest menu.
    index = s["job"].index
    preferred = int(o.header[24]) == index % 2 if kind == "boss_potion" else o.act == (index + slot) % 3
    gap = float(logits[best] - logits[alt])
    weight = 0.15 + 0.85 * math.exp(-min(gap, 40) / 1.5)
    # Ending the turn makes deferral meaningful even when the policy would
    # otherwise drink after its next card. Keep ordinary timing states as well.
    if kind == "boss_potion" and (index // 2) % 2 == 0:
        if A.END_TURN in o.cand_ints[[best, alt], 0]:
            weight *= 4
    if kind == "resource" and (
        o.decision in (D.SHOP, D.REST_SITE)
        or o.cand_ints[best, 0] in (A.USE_POTION, A.DISCARD_POTION)
        or o.cand_ints[alt, 0] in (A.USE_POTION, A.DISCARD_POTION)
    ):
        weight *= 3
    priority = (preferred, math.log(max(rng.random(), 1e-15)) / weight)
    if kind in s["picks"] and s["picks"][kind][0] >= priority:
        return
    logp = logits.astype(np.float64) - logits.max()
    logp -= np.log(np.exp(logp).sum())
    node = dict(
        family=kind,
        step=s["steps"],
        act=o.act + 1,
        floor=o.floor,
        state=fingerprint(o),
        actions=[best, alt],
        choices=[names.action(o, a)["text"] for a in (best, alt)],
    )
    s["picks"][kind] = (priority, node, o, logp.astype(np.float32))


def pack_nodes(s):
    chosen = [s["picks"][k] for k in FAMILIES if k in s["picks"]]
    if not chosen:
        return [], None
    data = Ragged.from_obs([row[2] for row in chosen], np.ones(len(chosen), np.int64))
    stream = io.BytesIO()
    np.savez_compressed(
        stream,
        **{f.name: getattr(data, f.name) for f in fields(Ragged)},
        old_logp=np.concatenate([row[3] for row in chosen]),
    )
    return [row[1] for row in chosen], stream.getvalue()


def unpack_nodes(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as d:
        return Ragged(**{f.name: d[f.name] for f in fields(Ragged)}), d["old_logp"]


def continuation(s, o, logits, best, plan):
    job = s["job"]
    if job.repeat == 0 or o.in_combat:
        return best
    # Common random numbers on homologous menus, even if a route changes the
    # number of intervening combat actions. The side is deliberately absent.
    key = (o.floor, int(o.decision))
    visit = s["visits"][key]
    s["visits"][key] += 1
    rng = np.random.default_rng(
        [plan["seed"], job.index, FAMILIES.index(job.root["family"]), job.repeat, *key, visit]
    )
    if rng.random() >= plan["exploration"]:
        return best
    p = np.exp((logits.astype(np.float64) - logits.max()) / plan["temperature"])
    return int(rng.choice(len(p), p=p / p.sum()))


def play(jobs, purpose, net, plan, names, device, commit):
    """Play every job on asynchronous lanes. Each forward scores the lanes waiting at that moment."""
    queue = deque(jobs)
    if not queue:
        return
    n = min(plan["lanes"], len(queue))
    spec = dict(
        mode="run",
        character="IRONCLAD",
        ascension=10,
        obs_format=plan["obs_format"],
        # Forks restore the seeded action tape. The policy reads route summaries.
        snapshots=False,
        route_summary=True,
        stall_turns=20,
        loop_cut=True,
    )
    active = {}
    # A forward waits for the lanes busy with a step, never for lanes busy with a reset.
    resetting = set()
    waiting = []

    def start(slot):
        j = queue.popleft()
        req = dict(spec, seed=j.seed)
        if j.root is not None:
            req["replay"] = j.prefix
        active[slot] = dict(
            job=j,
            steps=len(j.prefix or ()),
            played=0,
            tape=[],
            picks={},
            visits=Counter(),
            act=0,
            floor=0,
            rng=np.random.default_rng([plan["seed"], j.index, 173]),
        )
        resetting.add(slot)
        lanes.reset(slot, req)

    def act(slot, action):
        s = active[slot]
        if purpose == "worlds":
            s["tape"].append(action)
        s["steps"] += 1
        s["played"] += 1
        lanes.step(slot, action)

    with (
        Lanes(env.VecEnv(n, dll=Path(plan["engine"]), engine="csharp", labels=purpose == "worlds")) as lanes,
        torch.inference_mode(),
    ):
        for slot in range(n):
            start(slot)
        while active:
            for slot, o in lanes.collect():
                resetting.discard(slot)
                s = active[slot]
                j = s["job"]
                if int(o.header[0]) != plan["obs_format"]:
                    raise RuntimeError("Unexpected observation format")
                s["floor"], s["act"] = max(s["floor"], o.floor), max(s["act"], o.act + 1)
                restore_bad = j.root is not None and s["played"] == 0 and fingerprint(o) != j.root["state"]
                if (
                    restore_bad
                    or o.stuck
                    or o.done
                    or not o.num_actions
                    or s["steps"] >= plan["action_cap"]
                ):
                    status = (
                        "restore_mismatch"
                        if restore_bad
                        else "complete"
                        if o.done and not o.stuck
                        else "technical"
                    )
                    row = dict(
                        seed=j.seed,
                        index=j.index,
                        status=status,
                        win=bool(status == "complete" and o.victory),
                        floor=s["floor"],
                        act=s["act"],
                        steps=s["steps"],
                        played=s["played"],
                    )
                    blob = None
                    if purpose == "worlds":
                        row["nodes"], blob = pack_nodes(s)
                        row["tape"] = s["tape"]
                    commit(j.key, row, blob)
                    del active[slot]
                    if queue:
                        start(slot)
                elif j.root is not None and s["played"] == 0:
                    a = j.root["actions"][j.side]
                    if not 0 <= a < o.num_actions:
                        raise ValueError("Recorded action is no longer legal")
                    act(slot, a)
                elif o.num_actions == 1:
                    act(slot, 0)
                else:
                    waiting.append((slot, o))
            if waiting and not lanes.pending - resetting:
                outputs = logits_for(net, [o for _, o in waiting], device)
                for idx, (slot, o) in enumerate(waiting):
                    s = active[slot]
                    logits = outputs[idx, : o.num_actions]
                    if not np.isfinite(logits).all():
                        raise FloatingPointError("Policy emitted a non-finite legal logit")
                    a = int(logits.argmax())
                    if purpose == "worlds":
                        consider(s, o, logits, a, names)
                    elif purpose == "branches":
                        a = continuation(s, o, logits, a, plan)
                    act(slot, a)
                waiting.clear()
