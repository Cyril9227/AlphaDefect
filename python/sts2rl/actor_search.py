"""Search-driven play during collection (2026-11-17: adapting out-of-combat decisions to searched combat).


Method: in full runs, fights in cfg.search_collect_rooms (default Boss, elite) are played the deployed way: if the top probability is >= tau (no hesitation) take the argmax, otherwise run full-run tree search
(RunTreeRunner from tools/future/run_search.py, 32 simulations, lambda 0.06, the 68.4% setting in the 1000-run test) and use its choice. These steps are marked det (deterministic deployed actions):
the learner excludes them from the policy gradient (not policy samples) but computes returns as usual, so out-of-combat advantages and the value head learn state values "with search in combat". Other decisions are sampled as usual.

Root tracking: each run's reset request (t.req) + all actions taken so far (t.actions); the rollout process snapshots and restores in clone mode (as in run_search).
When one actor plays several games, switching games requires replay from the start, so actors using this should run 1 engine each (envs_per_actor 1).
Network: when building the searcher, the actor's current weights are written to a temporary checkpoint for it to load; afterwards, when the actor gets new weights (new version), they are copied into the searcher's network.
"""
from __future__ import annotations

import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]


class ActorSearch:
    def __init__(self, cfg, net, device, rank: int, version: int):
        if cfg.skip_easy:
            raise SystemExit("search_collect_rooms and skip_easy cannot both be on (runs with skipped fights cannot be replayed from actions)")
        if str(REPO / "tools" / "future") not in sys.path:
            sys.path.insert(0, str(REPO / "tools" / "future"))
        import run_search as RS
        self.rooms = {r for r in cfg.search_collect_rooms.split(",") if r}
        self.net = net
        out = os.path.join(cfg.run_dir, "search_collect")
        os.makedirs(out, exist_ok=True)
        tmp = f"/dev/shm/sts2rl_srch_{os.getpid()}.pt"
        torch.save({"version": int(version), "config": cfg.to_dict(),
                    "state": {k: v.detach().cpu() for k, v in net.state_dict().items()}}, tmp)
        try:
            a = RS.parse(["--seeds", "-", "--ckpt", tmp, "--out", out, "--sims", str(cfg.search_collect_sims), "--lam", str(cfg.search_collect_lam),
                          "--procs", str(cfg.search_collect_procs), "--device", str(device), "--rooms", cfg.search_collect_rooms,
                          "--character", cfg.character, "--tau", str(cfg.search_collect_tau), "--min-visits", str(cfg.search_collect_min_visits)]
                         + (["--dll", cfg.search_collect_dll] if cfg.search_collect_dll else []))
            a.k_shard = rank
            self.R = RS.RunTreeRunner(a)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        self.R.acc = {}
        self.version = int(version)
        self.stat = {"searches": 0, "changed": 0, "det": 0, "ms": 0.0}

    def sync(self, version: int) -> None:
        if int(version) != self.version:
            self.R.net.load_state_dict(self.net.state_dict())
            self.version = int(version)

    def wants(self, t, o) -> bool:
        return bool(o.in_combat) and t.room in self.rooms

    def decide(self, t, o, p: np.ndarray, version: int) -> tuple[int, bool]:
        """Deployed-style action: returns (action, whether search ran). p is the policy probability over all legal candidates (float64)."""
        g = int(np.argmax(p))
        self.stat["det"] += 1
        if len(p) <= 1 or not self.R.gated(p):
            return g, False
        self.sync(version)
        R = self.R
        R.cur_key = ("run", t.spec.get("seed"), id(t))
        R.ctx = t.srch_ctx or {"boss3_first": False, "floor0": int(o.floor)}
        if len(R.acc) > 64:
            R.acc = {}
        hist = list(t.actions)
        dec = zlib.crc32(f"{t.spec.get('seed')}:{len(hist)}".encode()) & 0x3FFFFFFF
        t0 = time.perf_counter()
        res = R.search(t.req, hist, o, p, dec)
        self.stat["ms"] += (time.perf_counter() - t0) * 1000.0
        self.stat["searches"] += 1
        b = int(res["best"])
        keys = [k[:-1] for k in R.X.cand_keys(o)]
        if keys[b] != keys[g]:
            self.stat["changed"] += 1
            return b, True
        return g, True

    def close(self) -> None:
        try:
            self.R.close()
        except Exception:
            pass
