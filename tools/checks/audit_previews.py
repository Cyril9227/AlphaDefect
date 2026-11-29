"""Audit of the predictive observation columns against what the game then does.

Plays Ironclad A10 whole runs (reset flags route_summary, stall_turns 20, loop_cut) and, at every combat decision,
records the prediction attached to the action actually taken together with the state read from the next frames:

  play card    candidate 4 single-hit damage, 5 hits, 6 total damage, 7 kill flag   vs  target HP + block drop, death
               (no target: 6 sum over enemies, 7 number of enemies killed)
  play/potion  candidate 8 block gained now                                         vs  player block change
               candidate 12 energy gained now (format 28)                           vs  energy change + energy paid
               candidate 13 cards entering the hand (format 28)                     vs  hand multiset growth
               candidate 10 loss if the turn ended after this step                  vs  candidate 10 of END_TURN on the
                                                                                        next combat frame (same turn)
  end turn     candidate 10 predicted HP loss, 11 remaining HP                      vs  player HP when the next player
                                                                                        turn begins (or death)

"Next frame" is the next COMBAT decision frame (intermediate card-select frames are recorded in `via`), or the frame
where the combat ended. Output: one JSON line per audited decision (`--out` .jsonl). `--analyze` aggregates one or more
files into per-column mismatch rates and the top mismatching cards / potions / enemies.

Examples (repo root, .venv python):
  .venv/Scripts/python.exe -X utf8 game-v0.111.1/checks/audit_previews.py --engine new --fmt 28 --policy net --seeds 0-149 --workers 6 --out game-v0.111.1/checks/out/audit_f28_net.jsonl
  .venv/Scripts/python.exe -X utf8 game-v0.111.1/checks/audit_previews.py --engine old --fmt 22 --policy net --seeds 0-149 --workers 6 --out game-v0.111.1/checks/out/audit_f22_net.jsonl
  .venv/Scripts/python.exe -X utf8 game-v0.111.1/checks/audit_previews.py --analyze game-v0.111.1/checks/out/audit_f28_net.jsonl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from sts2env import env as E  # noqa: E402
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone, parse  # noqa: E402

DLL = {"new": REPO / "game-v0.111.1/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll",
       "old": REPO / "game-v0.111.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"}
LABELS = os.environ.get("AUDIT_LABELS", "1") == "1"
WEIGHTS = REPO / "weights/files_v6/ironclad_ema_v24782.pt"
os.environ["STS2_GAME_DIR"] = str(REPO / ".local/game-v0.111.1")
os.environ["STS2_USER_DIR"] = str(REPO / ".local/game-user")
E.DOTNET = Path(os.environ.get("STS2_DOTNET", REPO / ".local/dotnet/dotnet.exe"))


# ---------------------------------------------------------------- state extraction

def state(o, vocab) -> dict:
    ti, tf = o.tok_ints, o.tok_feats
    s = {"turn": None, "energy": None, "player": None, "enemies": {}, "hand": Counter(), "hand_n": 0, "pw": defaultdict(list)}
    for r in range(len(ti)):
        k = int(ti[r, 0])
        if k == TokenKind.GLOBAL:
            s["energy"] = float(tf[r, 6]); s["turn"] = float(tf[r, 9])
        elif k == TokenKind.CREATURE:
            c = {"hp": float(tf[r, 0]), "blk": float(tf[r, 2]), "alive": bool(tf[r, 3]), "name": vocab[int(ti[r, 1])], "rec": r}
            if tf[r, 5] == 1:
                s["player"] = c
            elif ti[r, 2] == Zone.ENEMY:
                s["enemies"][(int(ti[r, 4]), c["name"])] = c
        elif k == TokenKind.CARD and ti[r, 2] == Zone.HAND:
            s["hand"][int(ti[r, 1])] += 1; s["hand_n"] += 1
        elif k == TokenKind.POWER and ti[r, 3] >= 0:
            s["pw"][int(ti[r, 3])].append(f"{vocab[int(ti[r, 1])]}:{tf[r, 0]:g}")
    return s


def creature_key(o, r, vocab):
    return (int(o.tok_ints[r, 4]), vocab[int(o.tok_ints[r, 1])])


def short(s: dict) -> dict:
    return {"turn": s["turn"], "energy": s["energy"], "php": s["player"]["hp"] if s["player"] else None,
            "pblk": s["player"]["blk"] if s["player"] else None, "hand_n": s["hand_n"],
            "enemies": {f"{k[0]}:{k[1]}": [c["hp"], c["blk"], int(c["alive"])] for k, c in s["enemies"].items()}}


# ---------------------------------------------------------------- policies

class NetPolicy:
    def __init__(self, device="cpu"):
        import torch
        from sts2rl.features import Ragged, collate_ragged
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state
        torch.set_num_threads(2)
        st = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        net = PolicyValueNet(ModelConfig(**st["config"]["model"]))
        load_state(net, st["state"], st["content_names"])
        self.net = net.to(device).eval().infer_ready()
        self.torch, self.Ragged, self.collate, self.device = torch, Ragged, collate_ragged, device

    def __call__(self, o, rng) -> int:
        if o.num_actions == 1:
            return 0
        with self.torch.inference_mode():
            data = self.Ragged.from_obs([o], np.ones(1, np.int64))      # mode 1: whole runs
            return int(self.net.policy_logits(self.collate(data).to(self.device, policy_indices=True)).argmax(-1)[0])


class MixPolicy:
    """Random legal action outside combat (wide card set) and in combat with probability p, the network otherwise."""
    def __init__(self, net, p, random_outside=True):
        self.net, self.p, self.random_outside = net, p, random_outside

    def __call__(self, o, rng) -> int:
        if o.num_actions == 1:
            return 0
        combat = o.in_combat and o.decision == DecisionKind.COMBAT
        if self.net is None or (combat and rng.random() < self.p) or (self.random_outside and not combat):
            return rng.randrange(o.num_actions)
        return self.net(o, rng)


# ---------------------------------------------------------------- one run

def audit_run(proc, seed, fmt, policy, vocab, max_steps, out):
    proc.send({"op": "reset", "mode": "run", "character": "IRONCLAD", "ascension": 10, "seed": seed, "obs_format": fmt,
               "route_summary": True, "stall_turns": 20, "loop_cut": True, "labels": LABELS})
    rng = random.Random(f"audit-{seed}")
    o = parse(proc.recv())
    pending = []        # audited decisions waiting for their outcome frame
    step = 0
    n = 0
    while True:
        combat_frame = o.in_combat and o.decision == DecisionKind.COMBAT
        s = state(o, vocab) if o.in_combat or pending else None
        # resolve pending decisions
        still = []
        for ev in pending:
            if ev["kind"] == "end_turn":
                ended = (not o.in_combat) or o.done
                if combat_frame and s["turn"] is not None and s["turn"] > ev["before"]["turn"]:
                    ev["actual_hp"] = s["player"]["hp"]; ev["after"] = short(s); ev["resolved"] = "next_turn"
                elif ended:
                    ev["resolved"] = "died" if (o.done and not o.victory) else "combat_end"
                    ev["actual_hp"] = 0.0 if ev["resolved"] == "died" else None
                else:
                    ev["via"].append(int(o.decision)); still.append(ev); continue
            else:
                if combat_frame:
                    ev["after"] = short(s); ev["resolved"] = "next_frame"
                    ev["after_hand"] = {vocab[k]: v for k, v in s["hand"].items()}
                    ev["after_alive"] = {f"{k[0]}:{k[1]}": int(c["alive"]) for k, c in s["enemies"].items()}
                    et = np.nonzero(o.cand_ints[:, 0] == ActionKind.END_TURN)[0]
                    ev["next_end_c10"] = float(o.cand_feats[et[0], 10]) if len(et) else None
                    ev["after_turn_same"] = s["turn"] == ev["before"]["turn"]
                elif (not o.in_combat) or o.done:
                    ev["resolved"] = "combat_end"; ev["victory_or_end"] = True
                else:
                    ev["via"].append(int(o.decision)); still.append(ev); continue
            out.write(json.dumps(ev) + "\n"); n += 1
        pending = still
        if o.done or o.num_actions == 0 or step >= max_steps:
            break
        a = policy(o, rng)
        if combat_frame:
            ck = int(o.cand_ints[a, 0])
            cf = o.cand_feats[a]
            if ck in (ActionKind.PLAY_CARD, ActionKind.USE_POTION, ActionKind.END_TURN):
                ra, rb = int(o.cand_ints[a, 1]), int(o.cand_ints[a, 2])
                ev = {"seed": seed, "step": step, "floor": o.floor, "fmt": fmt,
                      "kind": {ActionKind.PLAY_CARD: "play", ActionKind.USE_POTION: "potion", ActionKind.END_TURN: "end_turn"}[ck],
                      "label": o.labels[a] if o.labels else None,
                      "name": vocab[int(o.tok_ints[ra, 1])] if 0 <= ra < len(o.tok_ints) else ("END_TURN" if ck == ActionKind.END_TURN else "?"),
                      "c": [round(float(x), 3) for x in cf[:14]],
                      "before": short(s), "via": [],
                      "before_hand": {vocab[k]: v for k, v in s["hand"].items()},
                      "relics": sorted({vocab[int(o.tok_ints[r, 1])] for r in range(len(o.tok_ints)) if o.tok_ints[r, 0] == TokenKind.RELIC}),
                      "ppowers": s["pw"].get(s["player"]["rec"], []) if s["player"] else []}
                if ck == ActionKind.PLAY_CARD and 0 <= ra < len(o.tok_ints):
                    ev["cost"] = float(o.tok_feats[ra, 0]); ev["costs_x"] = bool(o.tok_feats[ra, 1] == 1)
                    ev["card_vocab"] = vocab[int(o.tok_ints[ra, 1])]
                if 0 <= rb < len(o.tok_ints) and o.tok_ints[rb, 0] == TokenKind.CREATURE:
                    k = creature_key(o, rb, vocab)
                    ev["target"] = f"{k[0]}:{k[1]}"
                    ev["tpowers"] = s["pw"].get(rb, [])
                ev["epowers"] = {f"{k[0]}:{k[1]}": s["pw"].get(c["rec"], []) for k, c in s["enemies"].items()}
                pending.append(ev)
        proc.send({"op": "step", "action": int(a)})
        try:
            o = parse(proc.recv())
        except E.EngineError as e:
            out.write(json.dumps({"seed": seed, "engine_error": str(e)[:300]}) + "\n")
            return {"seed": seed, "error": str(e)[:200]}
        step += 1
    return {"seed": seed, "steps": step, "events": n, "victory": bool(o.victory), "act": o.act, "floor": o.floor}


def worker(args):
    wid, seeds, engine, fmt, pol, p_random, out_path, max_steps, device = args
    log = open(str(out_path) + f".w{wid}.log", "w")
    proc = E._Process(DLL[engine], log)
    proc.send({"op": "vocab"})
    vocab = proc.recv().decode("utf-8").split("\n")
    net = NetPolicy(device) if pol in ("net", "mix") else None
    policy = MixPolicy(net, p_random if pol == "mix" else (1.0 if pol == "random" else 0.0), random_outside=(pol != "net"))
    res = []
    with open(str(out_path) + f".w{wid}", "w", encoding="utf-8") as out:
        for seed in seeds:
            t0 = time.time()
            r = None
            for attempt in range(3):
                pos = out.tell()
                try:
                    r = audit_run(proc, seed, fmt, policy, vocab, max_steps, out)
                    break
                except Exception as e:      # dead engine: drop this seed's partial lines, restart the engine, retry
                    out.seek(pos); out.truncate()
                    try: proc.close()
                    except Exception: pass
                    proc = E._Process(DLL[engine], log)
                    r = {"seed": seed, "error": f"restart {attempt}: {str(e)[:150]}"}
            r["sec"] = round(time.time() - t0, 1)
            print(json.dumps(r), flush=True)
            out.flush()
            res.append(r)
    proc.close()
    return res


def run(args):
    lo, hi = (int(x) for x in args.seeds.split("-"))
    seeds = [f"{args.seed_prefix}{i}" for i in range(lo, hi + 1)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    W = min(args.workers, 12, len(seeds))
    jobs = [(w, seeds[w::W], args.engine, args.fmt, args.policy, args.p_random, args.out, args.max_steps, args.device) for w in range(W)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(W) as pool:
        results = pool.map(worker, jobs)
    with open(args.out, "w", encoding="utf-8") as f:
        for w in range(W):
            p = Path(str(args.out) + f".w{w}")
            f.write(p.read_text(encoding="utf-8")); p.unlink()
    runs = [r for rs in results for r in rs]
    summ = {"runs": len(runs), "wins": sum(r.get("victory", False) for r in runs), "errors": sum("error" in r for r in runs),
            "seconds": round(time.time() - t0)}
    Path(str(args.out) + ".runs.json").write_text(json.dumps({"summary": summ, "runs": runs}, indent=1), encoding="utf-8")
    print(json.dumps(summ))


# ---------------------------------------------------------------- analysis

def close(a, b, tol=0.5):
    return abs(a - b) <= tol


def checks(ev):
    """Yield (column, ok, key, detail) for one decision."""
    c = ev["c"]; b = ev["before"]; a = ev.get("after")
    name = ev["name"]
    if ev["kind"] == "end_turn":
        if ev["resolved"] == "next_turn":
            act = b["php"] - ev["actual_hp"]
            yield "end_c10_loss", close(c[10], act), name, {"pred": c[10], "act": act}
            yield "end_c11_hp", close(c[11], ev["actual_hp"]), name, {"pred": c[11], "act": ev["actual_hp"]}
        elif ev["resolved"] == "died":
            yield "end_c10_loss", c[10] >= b["php"], name, {"pred": c[10], "act": "died"}
        return
    if ev["resolved"] != "next_frame" or a is None:
        return
    # damage on target
    if ev["kind"] == "play" and ev.get("target") and (c[5] > 0 or c[6] > 0 or c[4] > 0):
        t = ev["target"]
        hb, bb, _ = b["enemies"].get(t, [0, 0, 0])
        if t in a["enemies"]:
            ha, ba, al = a["enemies"][t]
        else:
            ha, ba, al = 0, 0, 0
        died = (al == 0) or ha <= 0
        dealt = (hb - ha) + (bb - ba)
        if died:
            yield "c6_total_dmg", c[6] >= hb + bb - 0.5, name, {"pred": c[6], "act": f"died(hp+blk={hb + bb})"}
        else:
            yield "c6_total_dmg", close(c[6], dealt), name, {"pred": c[6], "act": dealt, "hp": [hb, ha], "blk": [bb, ba]}
        yield "c7_kill", (c[7] >= 1) == died, name, {"pred": c[7], "act": int(died)}
    elif ev["kind"] == "play" and not ev.get("target") and c[6] > 0:
        tot, kills = 0.0, 0
        exact = True
        for k, (hb, bb, alb) in b["enemies"].items():
            if not alb:
                continue
            ha, ba, al = a["enemies"].get(k, [0, 0, 0])
            if al == 0 or ha <= 0:
                kills += 1; exact = False
            else:
                tot += (hb - ha) + (bb - ba)
        if exact:
            yield "c6_aoe_dmg", close(c[6], tot), name, {"pred": c[6], "act": tot}
        yield "c7_aoe_kills", int(c[7]) == kills, name, {"pred": c[7], "act": kills}
    # block
    if b["pblk"] is not None and a["pblk"] is not None:
        act = a["pblk"] - b["pblk"]
        if c[8] != 0 or act != 0:
            yield "c8_block", close(c[8], act), name, {"pred": c[8], "act": act}
    # energy
    if ev["fmt"] >= 26 and b["energy"] is not None and a["energy"] is not None and a["turn"] == b["turn"]:
        paid = (b["energy"] if ev.get("costs_x") else ev.get("cost", 0)) if ev["kind"] == "play" else 0
        act = a["energy"] - b["energy"] + paid
        if c[12] != 0 or act != 0:
            yield "c12_energy", close(c[12], act), name, {"pred": c[12], "act": act, "paid": paid}
        # cards entering the hand: multiset growth (the played card removed from "before")
        bh = Counter(ev["before_hand"]); ah = Counter(ev["after_hand"])
        if ev["kind"] == "play" and ev.get("card_vocab"):
            bh[ev["card_vocab"]] -= 1
        enter = sum(max(0, ah[k] - bh.get(k, 0)) for k in ah)
        if c[13] != 0 or enter != 0:
            yield "c13_cards_in", close(c[13], enter), name, {"pred": c[13], "act": enter}
    # c10 vs end turn c10 of the next frame (same turn)
    if ev.get("after_turn_same") and ev.get("next_end_c10") is not None:
        yield "c10_vs_next_end", close(c[10], ev["next_end_c10"]), name, {"pred": c[10], "act": ev["next_end_c10"]}


def analyze(paths, top=25, show=3):
    per = defaultdict(lambda: [0, 0])
    per_key = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    examples = defaultdict(lambda: defaultdict(list))
    nev = 0; dec = 0
    for p in paths:
        for line in open(p, encoding="utf-8"):
            ev = json.loads(line)
            if "engine_error" in ev:
                print("ENGINE ERROR", ev); continue
            nev += 1
            for col, ok, key, det in checks(ev):
                per[col][0] += 1; per[col][1] += (not ok)
                per_key[col][key][0] += 1; per_key[col][key][1] += (not ok)
                if not ok and len(examples[col][key]) < show:
                    examples[col][key].append({"seed": ev["seed"], "step": ev["step"], "label": ev["label"], "target": ev.get("target"),
                                               "via": ev["via"], **det, "relics": ev["relics"], "tpowers": ev.get("tpowers"), "ppowers": ev["ppowers"]})
    print(f"decisions {nev}")
    for col in sorted(per):
        n, bad = per[col]
        print(f"\n== {col}: checked {n}, mismatches {bad} ({100 * bad / max(1, n):.2f}%)")
        ks = sorted(per_key[col].items(), key=lambda kv: -kv[1][1])[:top]
        for k, (kn, kb) in ks:
            if kb == 0:
                continue
            print(f"   {k:32s} {kb:5d}/{kn:<6d} {100 * kb / kn:5.1f}%   e.g. {json.dumps(examples[col][k][:1])[:600]}")
    return per, per_key, examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("new", "old"), default="new")
    ap.add_argument("--fmt", type=int, default=28)
    ap.add_argument("--policy", choices=("net", "random", "mix"), default="net")
    ap.add_argument("--p-random", type=float, default=0.3, help="mix: probability of a random combat action")
    ap.add_argument("--seeds", default="0-5")
    ap.add_argument("--seed-prefix", default="AUD-")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--analyze", nargs="*")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze, args.top)
    else:
        run(args)


if __name__ == "__main__":
    main()
