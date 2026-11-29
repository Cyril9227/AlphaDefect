"""Validation 2: format-22 frame equality between the old local engine (game-v0.111.0) and the port (game-v0.111.1).

Both engines play the same Ironclad A10 whole runs (same seed, same reset flags, obs_format 22). The action at
each step is a seeded random choice among the legal indices of the OLD engine's frame, so both engines receive the
same action sequence. Raw reply bytes are compared step by step.

* A byte difference is classified by which parsed arrays/columns differ (header index, token type and column,
  candidate column, labels, extra) and play continues.
* A TRAJECTORY difference (decision kind, number of legal actions, done/victory, act, floor, HP, max HP, gold,
  in-combat flag, combats won, token/candidate count of a decision) stops the run and is reported.

Usage (from the repo root, with .venv python):
  .venv/Scripts/python.exe -X utf8 game-v0.111.1/checks/compare22.py --seeds 0-9 --out game-v0.111.1/checks/out/cmp_a.json
  STS2_OBS_NO_FIX113=1 is passed to the NEW engine only with --new-nofix113.
"""
from __future__ import annotations

import argparse
import json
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
from sts2env.protocol import parse  # noqa: E402

OLD_DLL = REPO / "game-v0.111.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
NEW_DLL = REPO / "game-v0.111.1/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
GAME_DIR = REPO / ".local/game-v0.111.1"

# Same environment as ironclad/experiment.py run_games
os.environ["STS2_GAME_DIR"] = str(GAME_DIR)
os.environ["STS2_USER_DIR"] = str(REPO / ".local/game-user")
E.DOTNET = Path(os.environ.get("STS2_DOTNET", REPO / ".local/dotnet/dotnet.exe"))

TRAJ = {1: "decision", 3: "num_actions", 4: "done", 5: "victory", 6: "act", 7: "floor", 8: "hp", 9: "max_hp",
        10: "gold", 11: "in_combat", 12: "combats_won"}


class Raw:
    def __init__(self, dll: Path, log, extra_env: dict | None = None):
        saved = dict(os.environ)
        os.environ.update(extra_env or {})
        try:
            self.p = E._Process(dll, log)
        finally:
            os.environ.clear(); os.environ.update(saved)

    def req(self, r: dict) -> bytes:
        self.p.send(r)
        return self.p.recv()

    def close(self):
        self.p.close()


def classify(a, b) -> tuple[list[str], list[str]]:
    """Return (trajectory differences, observation difference classes)."""
    traj, obs = [], []
    for i, name in TRAJ.items():
        if a.header[i] != b.header[i]:
            traj.append(f"{name}: old={int(a.header[i])} new={int(b.header[i])}")
    for i in np.nonzero(a.header != b.header)[0]:
        if int(i) not in TRAJ:
            obs.append(f"header[{int(i)}]")
    if a.tok_ints.shape != b.tok_ints.shape:
        obs.append(f"token count (old {len(a.tok_ints)} new {len(b.tok_ints)})")
    else:
        for name, x, y in (("tok_ints", a.tok_ints, b.tok_ints), ("tok_feats", a.tok_feats, b.tok_feats), ("tok_priv", a.tok_priv, b.tok_priv)):
            rows, cols = np.nonzero(~np.isclose(x, y, rtol=0, atol=0, equal_nan=True) if x.dtype.kind == "f" else x != y)
            for r, c in sorted(set(zip(rows.tolist(), cols.tolist()))):
                obs.append(f"{name}[type={int(a.tok_ints[r, 0])}, col={c}]")
    if a.cand_ints.shape != b.cand_ints.shape:
        traj.append(f"candidate count old={len(a.cand_ints)} new={len(b.cand_ints)}")
    else:
        for name, x, y in (("cand_ints", a.cand_ints, b.cand_ints), ("cand_feats", a.cand_feats, b.cand_feats)):
            rows, cols = np.nonzero(~np.isclose(x, y, rtol=0, atol=0, equal_nan=True) if x.dtype.kind == "f" else x != y)
            for r, c in sorted(set(zip(rows.tolist(), cols.tolist()))):
                obs.append(f"{name}[kind={int(a.cand_ints[r, 0])}, col={c}]")
        # the action kinds offered are part of the trajectory
        if (a.cand_ints[:, 0] != b.cand_ints[:, 0]).any():
            traj.append("candidate action kinds differ")
    if a.labels != b.labels:
        obs.append("labels")
    if a.extra != b.extra:
        obs.append("extra")
    return traj, sorted(set(obs))


def detail(a, b, cls: str) -> dict:
    """Small human-readable example of one difference class."""
    try:
        if cls.startswith("tok_feats") or cls.startswith("tok_ints") or cls.startswith("tok_priv"):
            name = cls.split("[")[0]
            t = int(cls.split("type=")[1].split(",")[0]); c = int(cls.split("col=")[1].rstrip("]"))
            x, y = getattr(a, name), getattr(b, name)
            rows = [r for r in range(len(x)) if a.tok_ints[r, 0] == t and x[r, c] != y[r, c]]
            return {"rows": [{"vocab_id": int(a.tok_ints[r, 1]), "old": float(x[r, c]), "new": float(y[r, c])} for r in rows[:4]]}
        if cls.startswith("cand"):
            name = cls.split("[")[0]
            k = int(cls.split("kind=")[1].split(",")[0]); c = int(cls.split("col=")[1].rstrip("]"))
            x, y = getattr(a, name), getattr(b, name)
            rows = [r for r in range(len(x)) if a.cand_ints[r, 0] == k and x[r, c] != y[r, c]]
            return {"rows": [{"cand": r, "a_tok": int(a.cand_ints[r, 1]), "a_vocab": int(a.tok_ints[a.cand_ints[r, 1], 1]) if 0 <= a.cand_ints[r, 1] < len(a.tok_ints) else -1,
                              "old": float(x[r, c]), "new": float(y[r, c])} for r in rows[:4]]}
        if cls.startswith("header"):
            i = int(cls[7:-1])
            return {"old": int(a.header[i]), "new": int(b.header[i])}
        if cls.startswith("token count"):
            ca, cb = Counter(map(tuple, a.tok_ints[:, :2].tolist())), Counter(map(tuple, b.tok_ints[:, :2].tolist()))
            return {"only_old(type,vocab)": [list(k) for k in (ca - cb)][:6], "only_new(type,vocab)": [list(k) for k in (cb - ca)][:6]}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    return {}


class NetPolicy:
    """Greedy action of the released Ironclad network on the OLD engine's frame (CPU), so runs go deep into the game."""

    def __init__(self, path: Path):
        import torch
        sys.path.insert(0, str(REPO / "python"))
        from sts2rl.features import Ragged, collate_ragged
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state
        torch.set_num_threads(2)
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = PolicyValueNet(ModelConfig(**state["config"]["model"]))
        load_state(net, state["state"], state["content_names"])
        self.net = net.eval().infer_ready()
        self.torch, self.Ragged, self.collate = torch, Ragged, collate_ragged

    def __call__(self, o) -> int:
        if o.num_actions == 1:
            return 0
        with self.torch.inference_mode():
            data = self.Ragged.from_obs([o], np.ones(1, np.int64))
            return int(self.net.policy_logits(self.collate(data).to("cpu", policy_indices=True)).argmax(-1)[0])


def run_seed(old: Raw, new: Raw, seed: str, fmt: int, max_steps: int, st: dict, policy=None) -> dict:
    reset = {"op": "reset", "mode": "run", "character": "IRONCLAD", "ascension": 10, "seed": seed, "obs_format": fmt,
             "route_summary": True, "stall_turns": 20, "loop_cut": True}
    rng = random.Random(f"compare22-{seed}")
    ra, rb = old.req(reset), new.req(reset)
    step, frames, diff_frames = 0, 0, 0
    res = {"seed": seed}
    while True:
        frames += 1
        a = parse(ra)
        if ra != rb:
            diff_frames += 1
            b = parse(rb)
            traj, obs = classify(a, b)
            for c in obs:
                st["classes"][c] += 1
                if c not in st["examples"]:
                    st["examples"][c] = {"seed": seed, "step": step, "decision": int(a.header[1]), "floor": int(a.header[7]), **detail(a, b, c)}
            if traj:
                res["trajectory_divergence"] = {"step": step, "floor": int(a.header[7]), "diffs": traj}
                break
        if a.done or a.num_actions == 0 or step >= max_steps:
            break
        k = policy(a) if policy is not None else rng.randrange(a.num_actions)
        ra, rb = old.req({"op": "step", "action": k}), new.req({"op": "step", "action": k})
        step += 1
    a = parse(ra)
    res.update(steps=step, frames=frames, diff_frames=diff_frames, done=a.done, victory=a.victory, act=a.act,
               floor=a.floor, hp=a.hp, stuck=bool(a.header[15]))
    st["frames"] += frames; st["diff_frames"] += diff_frames
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9", help="range a-b of seed indices; seed string is CMP22-<i>")
    ap.add_argument("--fmt", type=int, default=22)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--new-nofix113", action="store_true", help="run the NEW engine with STS2_OBS_NO_FIX113=1")
    ap.add_argument("--policy", choices=("random", "net"), default="random",
                    help="random: seeded uniform choice among legal indices; net: greedy released Ironclad network on the old engine's frame")
    ap.add_argument("--seed-prefix", default="CMP22-")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    lo, hi = map(int, args.seeds.split("-"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    logs = args.out.with_suffix("")
    old = Raw(OLD_DLL, open(f"{logs}.old.log", "w"))
    new = Raw(NEW_DLL, open(f"{logs}.new.log", "w"), {"STS2_OBS_NO_FIX113": "1"} if args.new_nofix113 else None)
    st = {"frames": 0, "diff_frames": 0, "classes": Counter(), "examples": {}}
    policy = NetPolicy(REPO / "weights/files_v6/ironclad_ema_v24782.pt") if args.policy == "net" else None
    runs = []
    t0 = time.time()
    try:
        for i in range(lo, hi + 1):
            r = run_seed(old, new, f"{args.seed_prefix}{i}", args.fmt, args.max_steps, st, policy)
            runs.append(r)
            print(json.dumps(r), flush=True)
    finally:
        old.close(); new.close()
    out = {"fmt": args.fmt, "new_nofix113": args.new_nofix113, "policy": args.policy, "seconds": round(time.time() - t0, 1), "runs": runs,
           "frames": st["frames"], "diff_frames": st["diff_frames"],
           "trajectory_divergences": sum(1 for r in runs if "trajectory_divergence" in r),
           "classes": dict(st["classes"].most_common()), "examples": st["examples"]}
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("frames", "diff_frames", "trajectory_divergences")}), flush=True)


if __name__ == "__main__":
    main()
