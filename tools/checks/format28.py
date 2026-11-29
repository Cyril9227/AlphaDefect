"""Validation 3: format 28 end to end on the port.

Plays Ironclad A10 whole runs with obs_format 28 and random legal actions. Every reply is parsed with
python/sts2env/protocol.py; the raw layout must be format 28 (22 record features, 14 candidate features).
Reports engine errors, stuck runs, and how often the format-28-only columns are populated in combat:
candidate features 12 (energy gained this step) and 13 (cards entering the hand), Gains26.cs; record
features 20-21 (hand card glows gold / red), V27.

  .venv/Scripts/python.exe -X utf8 game-v0.111.1/checks/format28.py --runs 6 --out game-v0.111.1/checks/out/f28.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from sts2env import env as E  # noqa: E402
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone, parse  # noqa: E402

NEW_DLL = REPO / "game-v0.111.1/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ["STS2_GAME_DIR"] = str(REPO / ".local/game-v0.111.1")
os.environ["STS2_USER_DIR"] = str(REPO / ".local/game-user")
E.DOTNET = Path(os.environ.get("STS2_DOTNET", REPO / ".local/dotnet/dotnet.exe"))


def raw_layout(buf: bytes) -> tuple[int, int, int]:
    """(version, record features, candidate features) computed from the byte length, independent of the parser."""
    h = np.frombuffer(buf, dtype=np.int32, count=34)
    ver, n, m = int(h[0]), int(h[2]), int(h[3])
    off = 34 * 4
    # records: 5 ints + F feats + 2 priv; candidates: 5 ints + C feats; then label length (+ labels) and optional extra
    for F in (22, 20, 30):
        for C in (14, 12, 20):
            end = off + n * (5 + F + 2) * 4 + m * (5 + C) * 4
            if end + 4 <= len(buf):
                ll = int(np.frombuffer(buf, dtype=np.int32, count=1, offset=end)[0])
                rest = len(buf) - (end + 4 + ll)
                if ll >= 0 and (rest == 0 or (rest >= 4 and int(np.frombuffer(buf, dtype=np.int32, count=1, offset=end + 4 + ll)[0]) == rest - 4)):
                    return ver, F, C
    return ver, -1, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--seed-prefix", default="F28-")
    ap.add_argument("--character", default="IRONCLAD", help="IRONCLAD by default; NECROBINDER exercises the red glow (Osty-missing cards)")
    ap.add_argument("--policy", choices=("random", "net"), default="random",
                    help="random: seeded uniform legal action; net: greedy released Ironclad network (CPU) on the format-28 frame")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    p = E._Process(NEW_DLL, open(args.out.with_suffix(".log"), "w"))
    st = Counter()
    layouts = Counter()
    samples = {"cand12": [], "cand13": [], "glow_gold": [], "glow_red": []}
    vals = {"cand12": Counter(), "cand13": Counter()}
    runs = []
    t0 = time.time()
    policy = None
    if args.policy == "net":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from compare22 import NetPolicy
        policy = NetPolicy(REPO / "weights/files_v6/ironclad_ema_v24782.pt")
    for i in range(args.runs):
        seed = f"{args.seed_prefix}{i}"
        rng = random.Random(seed)
        p.send({"op": "reset", "mode": "run", "character": args.character, "ascension": 10, "seed": seed, "obs_format": 28,
                "route_summary": True, "stall_turns": 20, "loop_cut": True})
        step, err = 0, None
        while True:
            try:
                buf = p.recv()
            except E.EngineError as e:
                err = str(e)[:300]
                break
            layouts[raw_layout(buf)] += 1
            o = parse(buf)
            st["frames"] += 1
            if o.in_combat and o.decision == DecisionKind.COMBAT:
                st["combat_frames"] += 1
                play = o.cand_ints[:, 0] == ActionKind.PLAY_CARD
                c12, c13 = o.cand_feats[:, 12], o.cand_feats[:, 13]
                if (c12 != 0).any(): st["combat_frames_cand12_nonzero"] += 1
                if (c13 != 0).any(): st["combat_frames_cand13_nonzero"] += 1
                for v in c12[play]: vals["cand12"][float(v)] += 1
                for v in c13[play]: vals["cand13"][float(v)] += 1
                cards = o.tok_ints[:, 0] == TokenKind.CARD
                g, r = o.tok_feats[cards, 20], o.tok_feats[cards, 21]
                if (g != 0).any(): st["combat_frames_glow_gold"] += 1
                if (r != 0).any(): st["combat_frames_glow_red"] += 1
                # glow must only be set on hand cards: records with glow set but not in zone HAND are counted
                glow = (o.tok_ints[:, 0] == TokenKind.CARD) & ((o.tok_feats[:, 20] != 0) | (o.tok_feats[:, 21] != 0))
                st["glow_records"] += int(glow.sum())
                st["glow_records_outside_hand"] += int((glow & (o.tok_ints[:, 2] != Zone.HAND)).sum())
                for key, col in (("cand12", c12), ("cand13", c13)):
                    nz = np.nonzero(col[:len(o.cand_ints)] != 0)[0]
                    if len(nz) and len(samples[key]) < 5:
                        k = int(nz[0]); a = int(o.cand_ints[k, 1])
                        samples[key].append({"seed": seed, "step": step, "cand_kind": int(o.cand_ints[k, 0]),
                                             "card_vocab": int(o.tok_ints[a, 1]) if 0 <= a < len(o.tok_ints) else -1, "value": float(col[k]),
                                             "energy_header": None})
                for key, colv in (("glow_gold", g), ("glow_red", r)):
                    nz = np.nonzero(colv != 0)[0]
                    if len(nz) and len(samples[key]) < 5:
                        rows = np.nonzero(cards)[0]
                        samples[key].append({"seed": seed, "step": step, "card_vocab": int(o.tok_ints[rows[nz[0]], 1]), "zone": int(o.tok_ints[rows[nz[0]], 2])})
            if o.done or o.num_actions == 0 or step >= args.max_steps:
                break
            p.send({"op": "step", "action": policy(o) if policy else rng.randrange(o.num_actions)})
            step += 1
        r = {"seed": seed, "steps": step, "error": err}
        if err is None:
            r.update(done=o.done, victory=o.victory, act=o.act, floor=o.floor, stuck=bool(o.header[15]), oov=int(o.header[14]))
        runs.append(r)
        print(json.dumps(r), flush=True)
    p.close()
    out = {"seconds": round(time.time() - t0, 1), "runs": runs, "counts": dict(st),
           "layouts(ver,tokF,candF)": {str(k): v for k, v in layouts.items()},
           "play_card_cand12_values": dict(vals["cand12"].most_common(10)), "play_card_cand13_values": dict(vals["cand13"].most_common(10)),
           "samples": samples}
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("counts", "layouts(ver,tokF,candF)")}), flush=True)


if __name__ == "__main__":
    main()
