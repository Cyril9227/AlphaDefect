"""Validation 4: in-process state cloning (snapshot / restore / drop) on the port.

For several seeds: play an Ironclad A10 whole run (obs_format 28, seeded random legal actions) until a combat
decision, then
  1. snapshot slot 0; play K steps recording the reply bytes F1..FK;
  2. restore slot 0: the reply must equal the frame at the snapshot (F0);
  3. replay the same K actions: every reply must equal F1..FK;
  4. restore slot 0 with reseed=R: the reply must equal F0 in everything the player can see (header, records
     except the hidden-information columns, candidates); then replay the same actions (while legal) and check
     the future differs (draws after the next end of turn, or hidden draw-pile order) from F1..FK;
  5. restore slot 0 again (no reseed): must still equal F0 (the snapshot is not consumed); drop the slot.
Repeats the whole check at a second combat decision later in the same run (snapshot taken across rooms).

  .venv/Scripts/python.exe -X utf8 game-v0.111.1/checks/clone.py --seeds 6 --out game-v0.111.1/checks/out/clone.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from sts2env import env as E  # noqa: E402
from sts2env.protocol import DecisionKind, Zone, parse  # noqa: E402

NEW_DLL = REPO / "game-v0.111.1/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ["STS2_GAME_DIR"] = str(REPO / ".local/game-v0.111.1")
os.environ["STS2_USER_DIR"] = str(REPO / ".local/game-user")
E.DOTNET = Path(os.environ.get("STS2_DOTNET", REPO / ".local/dotnet/dotnet.exe"))


def visible_equal(a, b) -> tuple[bool, list[str]]:
    """Equal in what the policy sees: header, record ints, record features, candidates. tok_priv (hidden info) and
    draw-pile records (their order / identity is hidden; the pile is a multiset) are compared as multisets."""
    why = []
    if not np.array_equal(a.header, b.header): why.append("header")
    if not np.array_equal(a.cand_ints, b.cand_ints): why.append("cand_ints")
    if not np.array_equal(a.cand_feats, b.cand_feats): why.append("cand_feats")
    if a.tok_ints.shape != b.tok_ints.shape:
        why.append("token count")
    else:
        rows_a = sorted(map(tuple, np.concatenate([a.tok_ints, a.tok_feats], 1).tolist()))
        rows_b = sorted(map(tuple, np.concatenate([b.tok_ints, b.tok_feats], 1).tolist()))
        if rows_a != rows_b: why.append("records (as a multiset)")
    return not why, why


def hand(o):
    cards = (o.tok_ints[:, 0] == 4) & (o.tok_ints[:, 2] == Zone.HAND)
    return sorted(o.tok_ints[cards, 1].tolist())


def check_at(p, rng, K, reseed, log) -> dict:
    """Run the 5-part check from the current decision. Returns a result dict. Leaves the engine in the original line."""
    p.send({"op": "snapshot", "slot": 0}); snap = json.loads(p.recv())
    # F0 is the frame of the current decision: get it again without changing the state (restore of the fresh snapshot)
    p.send({"op": "restore", "slot": 0}); f0 = p.recv()
    acts, frames = [], []
    o = parse(f0)
    for _ in range(K):
        if o.done or o.num_actions == 0: break
        k = rng.randrange(o.num_actions); acts.append(k)
        p.send({"op": "step", "action": k}); buf = p.recv(); frames.append(buf); o = parse(buf)
    res = {"snapshot": snap, "steps": len(acts), "start_floor": int(parse(f0).floor)}
    # 2. restore -> F0
    p.send({"op": "restore", "slot": 0}); r0 = p.recv()
    res["restore_equals_snapshot_frame"] = r0 == f0
    # 3. replay -> F1..FK
    same = 0
    for k, want in zip(acts, frames):
        p.send({"op": "step", "action": k}); got = p.recv()
        if got != want: break
        same += 1
    res["replay_frames_equal"] = f"{same}/{len(acts)}"
    # 4. restore with reseed
    p.send({"op": "restore", "slot": 0, "reseed": reseed}); rr = p.recv()
    a0, b0 = parse(f0), parse(rr)
    ok, why = visible_equal(a0, b0)
    res["reseed_visible_equal"] = ok
    if not ok: res["reseed_visible_diff"] = why
    res["reseed_bytes_equal"] = rr == f0
    res["reseed_priv_equal"] = bool(np.array_equal(a0.tok_priv, b0.tok_priv)) if a0.tok_priv.shape == b0.tok_priv.shape else False
    diverged_at, legal = None, 0
    o = b0
    for i, (k, want) in enumerate(zip(acts, frames)):
        if o.done or k >= o.num_actions: break
        p.send({"op": "step", "action": k}); got = p.recv(); o = parse(got); legal += 1
        if got != want and diverged_at is None:
            w = parse(want)
            diverged_at = {"step": i + 1, "visible_equal": visible_equal(w, o)[0], "hand_changed": hand(w) != hand(o)}
    res["reseed_replayed_steps"] = legal
    res["reseed_future_diverged"] = diverged_at
    # 5. restore again without reseed, then drop
    p.send({"op": "restore", "slot": 0}); r2 = p.recv()
    res["restore_again_equals"] = r2 == f0
    p.send({"op": "drop", "slot": 0}); res["drop"] = json.loads(p.recv())
    # the engine is now back at the snapshot point (F0); the caller continues the run from there
    return res, f0, acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--k", type=int, default=12, help="steps played after the snapshot")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    p = E._Process(NEW_DLL, open(args.out.with_suffix(".log"), "w"))
    results = []
    t0 = time.time()
    for s in range(args.seeds):
        seed = f"CLONE-{s}"
        rng = random.Random(seed)
        p.send({"op": "reset", "mode": "run", "character": "IRONCLAD", "ascension": 10, "seed": seed, "obs_format": 28,
                "route_summary": True, "stall_turns": 20, "loop_cut": True})
        o = parse(p.recv())
        checks_done, step = 0, 0
        while checks_done < 2 and not o.done and o.num_actions > 0 and step < 3000:
            # check at the 2nd combat decision of a fight with several options, and again ~60 steps later
            if o.in_combat and o.decision == DecisionKind.COMBAT and o.num_actions >= 3 and step >= (10 if checks_done == 0 else last + 60):
                r, f0, acts = check_at(p, rng, args.k, 1000 + 17 * s + checks_done, None)
                r.update(seed=seed, at_step=step)
                results.append(r); print(json.dumps(r), flush=True)
                checks_done += 1; last = step
                o = parse(f0)      # the engine is back at the snapshot point (step 5 restored it); continue the run from there
            k = rng.randrange(o.num_actions)
            p.send({"op": "step", "action": k}); o = parse(p.recv()); step += 1
    p.close()
    summ = {
        "checks": len(results),
        "restore_equals_snapshot_frame": sum(r["restore_equals_snapshot_frame"] for r in results),
        "replay_all_equal": sum(r["replay_frames_equal"].split("/")[0] == r["replay_frames_equal"].split("/")[1] for r in results),
        "reseed_visible_equal": sum(r["reseed_visible_equal"] for r in results),
        "reseed_future_diverged": sum(r["reseed_future_diverged"] is not None for r in results),
        "restore_again_equals": sum(r["restore_again_equals"] for r in results),
        "seconds": round(time.time() - t0, 1),
    }
    args.out.write_text(json.dumps({"summary": summ, "results": results}, indent=1), encoding="utf-8")
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
