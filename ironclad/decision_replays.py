"""Replay the discordant Ironclad seeds and intervene on recorded decisions."""

from __future__ import annotations

import argparse
from collections import deque
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import (
    DEFAULT_OUT,
    ROOT,
    Ragged,
    atomic_json,
    collate_ragged,
    digest,
    env,
    model_at,
    model_path,
    read_json,
)
from sts2env.protocol import ActionKind as A, DecisionKind as D, TokenKind as T, Zone

POLICIES = ("original", "terminal")
PURPOSES = ["Transform", "Exhaust", "Remove", "Enchant", "Discard", "Upgrade"]
STUDY = DEFAULT_OUT / "decision-replays"
TRACE_VERSION = 3


def other(arm):
    return "terminal" if arm == "original" else "original"


def fingerprint(o):
    h = hashlib.blake2b(digest_size=16)
    # UiFlows.CombatsWon and Vocab.Missing.Count accumulate across unrelated
    # games in this engine process. The full seeded action prefix identifies
    # the actual fights won. Neither counter enters the policy on this build.
    header = o.header.copy()
    header[[12, 14]] = 0
    for arr in (header, o.tok_ints, o.tok_feats, o.tok_priv, o.cand_ints, o.cand_feats):
        h.update(arr.tobytes())
    return h.hexdigest()


def packed(path, obj=None):
    if obj is None:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    tmp.replace(path)


class Names:
    def __init__(self, game):
        self.vocab = (
            (ROOT / "game-v0.111.0/engine/catalog/vocab.txt").read_text(encoding="utf-8").splitlines()
        )
        self.tables = {}
        for kind, file in dict(
            CARD="cards",
            RELIC="relics",
            POTION="potions",
            MONSTER="monsters",
            ENCOUNTER="encounters",
            EVENT="events",
            ENCHANTMENT="enchantments",
        ).items():
            loc = game / "res/localization/eng" / f"{file}.json"
            self.tables[kind] = read_json(loc) if loc.is_file() else {}

    def title(self, key):
        kind, _, item = key.partition(".")
        name = self.tables.get(kind, {}).get(item + ".title")
        return name or (item or kind).replace("_", " ").title()

    def key(self, idx):
        return self.vocab[idx] if 0 < idx < len(self.vocab) else ""

    def action(self, o, j):
        kind, a, b, item = map(int, o.cand_ints[j, :4])
        key = self.key(int(o.tok_ints[a, 1])) if a >= 0 else self.key(item)
        k = A(kind)
        title = self.title(key) if key else ""
        if a >= 0 and o.tok_ints[a, 0] in (T.CARD, T.SELECTED_CARD):
            level = int(round(o.tok_feats[a, 3]))
            if level:
                title += "+" if level == 1 else f"+{level}"
        raw = o.labels[j]
        subject = self.title(self.key(int(o.tok_ints[b, 1]))) if b >= 0 else ""
        if k in (A.PLAY_CARD, A.USE_POTION):
            text = ("Play " if k == A.PLAY_CARD else "Drink ") + title
            if b >= 0:
                text += " → " + subject
        elif k == A.SELECT_CARD:
            indices = np.flatnonzero(o.tok_ints[:, 0] == T.SELECT_PROMPT)
            types = np.flatnonzero(o.tok_feats[indices[0], :6]) if len(indices) else []
            verb = PURPOSES[int(types[0])] if len(types) else "Select"
            text = verb + " " + title
        elif k == A.MAP_MOVE:
            text = raw.replace("→ ", "Go to ")
        elif k in (A.PICK_CARD_REWARD, A.PICK_RELIC, A.DISCARD_POTION):
            text = ("Discard " if k == A.DISCARD_POTION else "Take ") + title
        elif k == A.TAKE_REWARD:
            name = raw.removeprefix("领 ")
            for pref, obj in (("药水 ", "POTION."), ("遗物 ", "RELIC.")):
                if name.startswith(pref):
                    key = obj + name[len(pref) :]
                    name = self.title(key)
            text = "Claim " + {"金币": "gold", "卡牌奖励": "card reward"}.get(name, name)
        elif k == A.BUY:
            text = (
                f"Buy {title} ({int(o.cand_feats[j, 0])} gold)"
                if "删牌" not in raw
                else f"Remove a card ({int(o.cand_feats[j, 0])} gold)"
            )
        elif k == A.EVENT_OPTION:
            text = raw.split(".")[-1].replace("_", " ").title()
        elif k == A.PICK_BUNDLE:
            text = "Take bundle " + ", ".join(
                self.title("CARD." + v) for v in raw.removeprefix("卡包 ").split("+")
            )
        elif k == A.MINIGAME_CELL:
            text = raw.replace("小 ", "Small tool ").replace("大 ", "Large tool ")
        else:
            simple = {
                A.END_TURN: "End turn",
                A.LEAVE: "Cancel" if raw == "取消" else "Leave",
                A.CONFIRM_SELECTION: "Confirm selection",
                A.SKIP_RELIC: "Skip relic",
            }
            text = simple.get(k, raw.split(".")[-1].replace("_", " ").title())
        action = dict(kind=k.name, key=key, text=text)
        if k in (A.PLAY_CARD, A.USE_POTION):
            action["source_row"] = a
            action["target_row"] = b
        return action

    def held(self, o):
        return [
            self.key(int(o.tok_ints[i, 1]))
            for i in np.flatnonzero((o.tok_ints[:, 0] == T.POTION) & (o.tok_ints[:, 2] == Zone.ALLY))
        ]


def record_frame(o, action, alternative, names):
    choice = names.action(o, action)
    frame = dict(
        act=o.act + 1,
        floor=o.floor,
        hp=o.hp,
        max_hp=o.max_hp,
        gold=o.gold,
        screen=o.decision.name,
        in_combat=o.in_combat,
        action=action,
        choice=choice,
        state=fingerprint(o),
        held=names.held(o),
    )
    if o.in_combat:
        ti, tf = o.tok_ints, o.tok_feats
        frame["turn"] = int(tf[0, 9])
        frame["energy"] = int(tf[0, 6])
        frame["enemies"] = [
            [names.title(names.key(int(ti[k, 1]))), int(tf[k, 0]), int(tf[k, 1]), int(tf[k, 2])]
            for k in np.flatnonzero((ti[:, 0] == T.CREATURE) & (ti[:, 2] == Zone.ENEMY))
        ]
        frame["hand"] = [
            names.title(names.key(int(ti[k, 1]))) + ("+" if tf[k, 3] else "")
            for k in np.flatnonzero((ti[:, 0] == T.CARD) & (ti[:, 2] == Zone.HAND))
        ]
    else:
        frame["options"] = [names.action(o, j)["text"] for j in range(o.num_actions)]
    if alternative is not None and action != alternative:
        frame["alternative"] = dict(index=alternative, **names.action(o, alternative))
    return frame


def context(args):
    plan = read_json(DEFAULT_OUT / "plan.json")
    results = read_json(DEFAULT_OUT / "results.json")
    if results["plan_id"] != digest(DEFAULT_OUT / "plan.json"):
        raise ValueError("Evaluation plan and results differ")
    game = Path(plan["game_dir"])
    if (
        digest(game / "sts2.dll") != plan["game_sha256"]
        or digest(Path(plan["engine"])) != plan["engine_sha256"]
    ):
        raise ValueError("Game or engine changed since evaluation")
    for arm in POLICIES:
        if digest(model_path(DEFAULT_OUT, arm)) != results["models"][arm]["checkpoint"]:
            raise ValueError(f"{arm} checkpoint changed since evaluation")
    os.environ["STS2_GAME_DIR"] = str(game)
    os.environ["STS2_USER_DIR"] = str(ROOT / ".local/game-user")
    env.DOTNET = Path(os.environ.get("STS2_DOTNET", ROOT / ".local/dotnet/dotnet.exe"))
    flips = [s for s in results["per_seed"] if s["original"]["win"] != s["terminal"]["win"]]
    return plan, results, flips, Names(game)


def trace_path(arm, seed):
    return STUDY / "traces" / f"{seed}-{arm}.json.gz"


def branch_path(job):
    return STUDY / "branches" / f"{job['seed']}-{job['arm']}-{job['at']}-{job['mode']}.json"


def logits_for(net, rows, device):
    batch = Ragged.from_obs(rows, np.ones(len(rows), np.int64))
    logits = net.policy_logits(collate_ragged(batch).to(device, policy_indices=True))
    return logits.float().cpu().numpy()


def play(args):
    plan, results, flips, names = context(args)
    arm = args.arm
    tracing = args.stage == "trace"
    filename = "matched-choices.json" if args.matched else "interventions.json"
    jobs = (
        [dict(seed=r["seed"], arm=arm, mode="trace", at=0, prefix=[]) for r in flips]
        if tracing
        else [j for j in read_json(STUDY / filename)["jobs"] if j["arm"] == arm]
    )
    if args.sample:
        jobs = jobs[: args.sample]
    if tracing:
        jobs = deque(
            j
            for j in jobs
            if not trace_path(arm, j["seed"]).exists()
            or packed(trace_path(arm, j["seed"])).get("trace_version") != TRACE_VERSION
        )
    else:
        jobs = deque(j for j in jobs if not branch_path(j).exists())
    if not jobs:
        return
    torch.set_num_threads(1)
    net = model_at(model_path(DEFAULT_OUT, arm), args.device)[1]
    rival = model_at(model_path(DEFAULT_OUT, other(arm)), args.device)[1] if tracing else None
    n = min(args.lanes, len(jobs))
    spec = dict(
        mode="run",
        character="IRONCLAD",
        ascension=10,
        obs_format=plan["obs_format"],
        route_summary=True,
        snapshots=True,
        stall_turns=20,
        loop_cut=True,
    )
    total, finished, start = len(jobs), 0, time.monotonic()
    print(f"{args.stage} {arm}: {total} runs, {n} engines", flush=True)
    active, obs = {}, {}
    with (
        env.VecEnv(n, dll=Path(plan["engine"]), engine="csharp", labels=True) as vec,
        torch.inference_mode(),
    ):
        while jobs or active:
            resets = {}
            for slot in range(n):
                if slot in active or not jobs:
                    continue
                j = jobs.popleft()
                resets[slot] = dict(spec, seed=j["seed"], replay=j["prefix"])
                active[slot] = dict(job=j, at=j["at"], first=True, frames=[], bosses=[], rooms=[], masked=0)
            if resets:
                obs.update(vec.reset_some(resets))
            actions = [None] * n
            infer = []
            for slot, s in list(active.items()):
                o, j = obs[slot], s["job"]
                if s["first"] and not tracing and fingerprint(o) != j["state"]:
                    raise RuntimeError(f"Prefix replay did not restore {j['seed']} {arm} step {j['at']}")
                if o.done or o.stuck or not o.num_actions or s["at"] >= plan["action_cap"]:
                    status = "complete" if o.done and not o.stuck else "technical"
                    row = dict(
                        seed=j["seed"],
                        arm=arm,
                        mode=j["mode"],
                        status=status,
                        win=bool(o.victory and status == "complete"),
                        floor=o.floor,
                        act=o.act + 1,
                        hp=o.hp,
                        steps=s["at"],
                        plan_id=results["plan_id"],
                        checkpoint=results["models"][arm]["checkpoint"],
                    )
                    if tracing:
                        packed(
                            trace_path(arm, j["seed"]),
                            dict(
                                **row,
                                trace_version=TRACE_VERSION,
                                frames=s["frames"],
                                bosses=s["bosses"],
                                rooms=s["rooms"],
                            ),
                        )
                    else:
                        atomic_json(
                            branch_path(j),
                            dict(**row, at=j["at"], masked=s["masked"], verified_state=j["state"]),
                        )
                    del active[slot], obs[slot]
                    finished += 1
                    if finished % 16 == 0 or finished == total:
                        print(f"{arm}: {finished}/{total}, {time.monotonic() - start:.0f}s", flush=True)
                    continue
                if tracing:
                    combat = (o.extra or {}).get("combat")
                    if combat:
                        room = dict(step=s["at"], **combat)
                        s["rooms"].append(room)
                        if combat["act"] == 2 and combat["room"] == "Boss":
                            player = json.loads(vec.envs[slot].player()["snapshot"])
                            s["bosses"].append(dict(**room, player=player, held=names.held(o)))
                if not tracing and s["first"] and j["mode"] in ("keep", "swap", "matched"):
                    actions[slot] = j["force"]
                    if names.action(o, actions[slot])["text"] != j["force_text"]:
                        raise RuntimeError("Recorded option changed")
                elif o.num_actions == 1:
                    actions[slot] = 0
                else:
                    infer.append(slot)
            alternatives = {}
            if infer:
                logits = logits_for(net, [obs[i] for i in infer], args.device)
                for k, i in enumerate(infer):
                    j, o, s = active[i]["job"], obs[i], active[i]
                    lg = logits[k, : o.num_actions]
                    a = int(lg.argmax())
                    if (
                        j["mode"] == "hold"
                        and o.in_combat
                        and o.floor == j["floor"]
                        and int(o.cand_ints[a, 0]) == A.USE_POTION
                    ):
                        if names.action(o, a)["key"] == j["potion"]:
                            allowed = [
                                v
                                for v in range(o.num_actions)
                                if not (
                                    o.cand_ints[v, 0] == A.USE_POTION
                                    and names.action(o, v)["key"] == j["potion"]
                                )
                            ]
                            if not allowed:
                                raise ValueError("No legal action after withholding potion")
                            a = allowed[int(lg[allowed].argmax())]
                            s["masked"] += 1
                    actions[i] = a
                if tracing:
                    macro = [i for i in infer if not obs[i].in_combat and obs[i].decision != D.COMBAT]
                    if macro:
                        others = logits_for(rival, [obs[i] for i in macro], args.device).argmax(1)
                        alternatives = dict(zip(macro, map(int, others)))
            for i, s in active.items():
                if tracing:
                    s["frames"].append(record_frame(obs[i], actions[i], alternatives.get(i), names))
                s["first"] = False
                s["at"] += 1
            if active:
                moved = vec.step(actions)
                obs.update({i: moved[i] for i in active})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["trace", "branches"])
    parser.add_argument("--arm", choices=POLICIES, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lanes", type=int, default=24)
    parser.add_argument("--sample", type=int)
    parser.add_argument(
        "--matched",
        action="store_true",
        help="Run additional swaps between comparable route, deck, shop and rest menus",
    )
    args = parser.parse_args()
    play(args)


if __name__ == "__main__":
    main()
