"""First future-rollout trial: a public-information PIMC teacher on the act 3 double-boss questions.

Goal (phase 1 of the future-rollout plan): first show that the teacher beats the current strong baseline (Fool L1000),
before considering distillation or candidate future context.

Questions: pre-fight snapshots taken when L1000's full-game evaluation on its 1000-seed pool (first 1,000 seeds of W1) reached the first act 3 boss (the boss3 entry of ability_test results),
fighting both bosses back to back (as in tools/boss3_exam.py and the training drill). The "real" game is one combat-mode game with the question's own seed.

Fast "copying": combat mode needs only this fight's snapshot to start, so each rollout world = reset (same question) + replay (actions taken so far this fight) + reseed (replace all future RNG,
reshuffle the draw pile) + first (the candidate to compare), in one round trip, without replaying from the start of the run as live play does.
PIMC follows live play's headless search (_search in python/sts2rl/headless_search.py): search only when the top choice's probability < tau, top k candidates (each >= pmin),
common random numbers with successive halving, greedy rollout for leaf steps after the candidate scored by the value head, paired world by world against greedy; switch only if the mean difference exceeds z standard errors.

Each searched root records one label line (raw root frame bytes, candidates, per-world scores and leaf readouts) for later offline learning comparisons (tools/future/heads.py).
With --temp > 0 and --no-search, actions are sampled with temperature and frames saved step by step (on-policy data for the "future labels from the actually chosen action only" group).

Optional rollout switches (using the engine's state cloning, engine/Sts2Headless/Engine/Clone/; all off by default, and the default behavior is unchanged):
  --worlds clone: worlds no longer reset + replay. Each rollout process first catches up to the root: the first time it resets + replays to the root and saves it to slot 0 ("snapshot":0),
      afterwards it restores the previous root + replays the real game's new steps + "snapshot":0; then each world is {"op":"restore","slot":0,"reseed":s,"first":c} and rolls out as usual.
      The catch-up requests are sent together with the process's first world of the round (no extra round trip). It is rule-equivalent to replay (verified by tools/clone/clone_fidelity.py:
      every restored frame is byte-identical to reset + replay); identical frames give identical network actions and values, so search results (world scores, switches, outcomes) should match exactly.
  --async: rounds no longer wait in lockstep for the slowest process. Whenever a world's frame arrives, it is batched with the frames already there, run through the network, and the next step is sent at once.
      The same worlds (candidates x seeds), seeds and step rules are used, and rounds still synchronize (successive halving needs the previous round), so it is statistically equivalent to lockstep;
      the only difference is batch composition, so network floating-point output may differ in the last bits (different padding lengths), and the argmax action may flip on near ties,
      so individual world scores are not guaranteed bit-identical (lockstep also changes with the rollout process count, since batches change).
      --async-wait MS: after the first frame arrives, wait at most this long to fill the batch (default 0 = pure async). With CPU inference the forward pass is the bottleneck; pure async gives smaller batches and more forwards,
      so it is not always faster; it clearly helps with many workers, uneven engine times (e.g. with replay) or a GPU.
  --auto-single: rollout requests carry "auto_single":N (N = steps left until the leaf evaluation, never past the leaf frame); single-candidate decisions are stepped by the engine itself (frame extra info auto_steps gives how many),
      saving encoding and network forwards for those frames. Steps count as 1 + auto_steps, and auto-stepping never passes frame leaf (the engine caps auto_single), so the evaluated frame is the same as stepping one by one.
      (The remaining difference is only floating-point noise from different batch composition; see pimc_compare.)
  --keep-top: world reseeds carry "keep_top":true, so the known top of the draw pile (cards placed on top by effects, whose position the player knows) is not shuffled. This changes the world distribution (closer to what the player knows).
  --infer: inference path (default empty = original net(batch) + no_grad). "fp32" is the inference-only forward InferEngine; "unix:/tmp/pimc.sock" is a shared inference process
      (start tools/pimc_infer.py serve first; shards use --device cpu, load no network and create no GPU context; GPU memory goes from 16 copies to 1). Keep fp32 (fp16/bf16 change decisions).
  With env var STS2_TIMING=1 the engine writes per-item timings to engine_s{shard}.log on exit ([timing] lines).

  build：python3 tools/future/boss_pimc.py build --runs '/root/ens_fool/L1/runs_s*.jsonl' --out items.json
  run:   .venv/bin/python -I tools/future/boss_pimc.py run --items items.json --ckpt L1000.pt --out DIR --shard 0/16 [--no-search] [--temp 1 --save-frames]
         [--worlds clone] [--async] [--auto-single] [--keep-top]
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# LOCAL: REPO is the repository root (top-level python/),
# TOOLS is tools/ (sim_pimc.py). The engine DLL and dotnet come from STS2_DLL / STS2_DOTNET (see LOCAL_CHANGES.md).
REPO = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.environ.get("STS2_DOTNET"):
    from sts2env import env as _env  # noqa: E402
    _env.DOTNET = Path(os.environ["STS2_DOTNET"])
DEFAULT_DLL = os.environ.get("STS2_DLL")

EXTRA = {"loop_cut": True, "stall_turns": 20}       # same as evaluation (eval_stall_turns 20)
MODE_COMBAT = 0


def build(a) -> None:
    """--key boss3 (default): snapshot before the first act 3 boss + both bosses, back to back; questions numbered in reading order.
    --key boss1 / boss2 (from ability_test --boss-snaps): snapshot before the act 1 / act 2 boss, this fight only; with --seeds, numbered in seed-pool order."""
    act = {"boss1": 0, "boss2": 1, "boss3": 2}[a.key]
    rows = []
    for f in sorted(glob.glob(a.runs)):
        for l in open(f, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            b = r.get(a.key)
            if not (b and b.get("snap") and (b.get("next_encounter") or a.key != "boss3")):
                continue
            rows.append((r, b))
    if a.seeds:
        order = {s: i for i, s in enumerate(json.loads(Path(a.seeds).read_text(encoding="utf-8"))["seeds"])}
        rows.sort(key=lambda x: order.get(x[0]["seed"], 1 << 30))
    items = []
    for r, b in rows:
        spec = {"character": r.get("character", "FOOL"), "ascension": 10, "seed": r["seed"], "act": act, "encounter": b["encounter"],
                "room": "Boss", "player_snapshot": b["snap"]}
        if a.key == "boss3":
            spec["next_encounter"] = b["next_encounter"]
        items.append({"id": len(items), "seed": r["seed"], "run_win": int(r["win"]), "hp": b.get("hp"), "max_hp": b.get("max_hp"), "spec": spec})
    Path(a.out).write_text(json.dumps({"from": a.runs, "key": a.key, "items": items}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} questions ({sum(i['run_win'] for i in items)} won the full game) -> {a.out}")


class Runner:
    def __init__(self, a):
        import torch
        from sts2env.env import _Process
        import sim_pimc as X
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state
        self.a, self.torch, self.X = a, torch, X
        blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        self.version = int(blob.get("version", 0))
        remote = (a.infer or "").startswith("unix:")
        if remote and a.residual:
            raise SystemExit("--residual attaches to the local network and is not available in the shared inference process (--infer unix:...); add the same hook to pimc_infer.py serve to use it")
        net = None
        if not remote:      # with a shared inference process this shard loads no network and creates no GPU context
            net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval().to(a.device)
            state = blob.get("ema_state") if a.ema and blob.get("ema_state") else blob["state"]
            # Old checkpoints from another game version (e.g. a Defect v0.111.0 network searching on v0.113.1): as in tools/ability_test.load_net,
            # content priors are aligned by feature name and vocab rows added after the checkpoint are zeroed. Both steps are no-ops for checkpoints trained on the current version (same content_names, vocab_n equal to the vocab size)
            load_state(net, state, blob.get("content_names"))
            from sts2rl.catalog import Catalog
            from sts2rl.model import zero_new_vocab
            old_n, vocab_n = blob.get("vocab_n") or 1873, Catalog().vocab_size
            if old_n < vocab_n:
                with torch.no_grad():
                    n_unk = zero_new_vocab(net, old_n, vocab_n)
                print(f"vocab {old_n} -> {vocab_n} entries: embedding rows of new IDs zeroed ({n_unk} of them, formerly <unk>, take the <unk> row)", flush=True)
        self.net = net
        self.residual = None
        if a.residual:
            from future_heads import attach_residual
            self.residual = attach_residual(net, a.residual, a.device, scale=a.residual_scale)
        # inference path (--infer, sim_pimc.make_evaluator): empty = original net(batch); "fp32" etc. = InferEngine; "unix:PATH" = shared inference process
        self.ev = X.make_evaluator(a.infer or None, net, a.device, policy_mode=MODE_COMBAT, value_mode=MODE_COMBAT, strip_priv=True)
        self.P = X.PimcParams(tau=a.tau, k=a.k, sims0=a.sims0, rounds=a.rounds, leaf=a.leaf, z=a.z)
        log = open(os.path.join(a.out, f"engine_s{a.k_shard}.log"), "ab")
        dll = Path(a.dll)
        self.real = _Process(dll, log)
        self.workers = [] if a.no_search else [_Process(dll, log) for _ in range(a.procs)]
        self.rng = np.random.default_rng(1000003 * (a.policy_seed or 0) + a.k_shard)
        # --worlds clone: which root each rollout process holds in slot 0 ((question key, actions taken before the root)); None = none yet or invalidated
        self.wroot: list = [None] * len(self.workers)
        self.cur_key = None
        self.sel = None
        self.stat = {"auto_steps": 0, "replies": 0, "batches": 0, "rows": 0, "sync": 0, "overshoot": 0}
        if a.warm and self.workers:
            self.warm()

    def warm(self) -> None:
        """--warm: each rollout process first starts a game and does one replay + reseed + first (.NET JIT on first run); with --worlds clone it also takes and restores one snapshot
        (the first snapshot scans static roots, about 0.4 s). Results are unaffected (in clone mode slot 0 is invalidated and the first root still catches up from reset); it only keeps these one-off costs out of the timings."""
        # take one step only (the first candidate at game start), never reaching combat end; in clone mode take the snapshot at this step
        warm = {"op": "reset", "mode": "combat", "spec": {"character": "FOOL", "ascension": 10, "seed": "WARM", "act": 2, "encounter": "QUEEN_BOSS"},
                **EXTRA, "labels": False, "replay": [], "reseed": 1, "first": 0}
        if self.a.worlds == "clone":
            warm["snapshot"] = 0
        for wk in self.workers:
            wk.send(warm)
            if self.a.worlds == "clone":
                wk.send({"op": "restore", "slot": 0, "reseed": 2, "first": 0})
                wk.send({"op": "restore", "slot": 0})
                wk.send({"op": "drop"})
        from sts2env.env import EngineError
        for wk in self.workers:
            for _ in range(4 if self.a.worlds == "clone" else 1):
                try:
                    wk.recv()       # raw bytes, not parsed (the drop reply is JSON)
                except EngineError:
                    pass
        self.wroot = [None] * len(self.workers)

    def close(self):
        for w in [self.real, *self.workers]:
            w.close()

    def recv(self, w):
        from sts2env.env import EngineError
        from sts2env.protocol import parse
        try:
            raw = w.recv()
        except EngineError as e:
            return None, None, str(e)[:200]
        return parse(raw), raw, None

    def gated(self, p: np.ndarray) -> bool:
        n = len(p)
        if n <= 1:
            return False
        order = np.argsort(-p)
        return bool(p[order[0]] < self.P.tau and sum(1 for k in order[: self.P.k] if p[k] >= self.P.pmin) > 1)

    def search(self, base: dict, hist: list[int], root, p: np.ndarray, dec_seed: int) -> dict:
        """PIMC (same as headless_search._search), also recording each world's leaf readouts."""
        P, X = self.P, self.X
        t0 = time.perf_counter()
        order = np.argsort(-p)
        act = int(order[0])
        cands = [int(c) for c in order[: P.k] if p[c] >= P.pmin] or [act]
        sc: dict[int, dict[int, float]] = {c: {} for c in cands}
        meas: list[list] = []
        alive, n_new, used, errors = list(cands), P.sims0, 0, 0
        for _ in range(P.rounds):
            seeds = [dec_seed + used + j for j in range(n_new)]
            used += n_new
            worlds = [{"cand": c, "seed": s} for c in alive for s in seeds]
            self._run_worlds(worlds, base, hist, root)
            for w in worlds:
                if w.get("error"):
                    errors += 1
                elif w.get("score") is not None:
                    sc[w["cand"]][w["seed"]] = w["score"]
                    meas.append([w["cand"], w["seed"], round(w["score"], 4), w["hp"], round(w["left"], 4), w["stage"], w["term"], w["steps"]])
            if len(alive) <= 2:
                continue
            mean = lambda c: sum(sc[c].values()) / len(sc[c]) if sc[c] else -9.0
            rest = sorted((c for c in alive if c != act), key=lambda c: (-mean(c), -p[c]))
            alive = [act] + rest[: max(1, math.ceil(len(alive) / 2) - 1)]
            n_new *= 2
        best, best_m, diff = act, 0.0, {}
        for c in sc:
            if c == act:
                continue
            common = [s for s in sc[c] if s in sc[act]]
            if len(common) < 2:
                continue
            d = [sc[c][s] - sc[act][s] for s in common]
            m = sum(d) / len(d)
            sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
            se = sd / math.sqrt(len(d))
            diff[c] = (round(m, 4), round(se, 4), len(d))
            if m > best_m and m > P.z * se:
                best, best_m = c, m
        return {"best": int(best), "greedy": act, "cands": cands, "diff": {str(k): v for k, v in diff.items()}, "meas": meas,
                "errors": errors, "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    def _world_reqs(self, j: int, w: dict, base: dict, hist: list[int]) -> list[dict]:
        """Requests to send to rollout process j for world w: the last reply is the world's first frame; earlier (catch-up) replies are discarded."""
        a = self.a
        rs = {"reseed": int(w["seed"]) & 0xFFFFFFFF, "first": int(w["cand"])}
        if a.keep_top:
            rs["keep_top"] = True
        # Also randomize post-combat rewards: Reseed only replaces the run RNG stream, so a rollout reaching the reward frame would see the real gold, potions and relics
        # (engine RunSession.ReseedRewards). On by default; --no-reseed-rewards reproduces old results. Older engines ignore this key (the leak remains)
        if getattr(a, "reseed_rewards", True):
            rs["rewards"] = True
        if a.auto_single:
            rs["auto_single"] = self._auto_cap(0)
        if a.worlds != "clone":
            return [{**base, "labels": False, "replay": list(hist), **rs}]
        pre = []
        st = self.wroot[j]
        if st is None or st[0] != self.cur_key or st[1] > len(hist):
            pre.append({**base, "labels": False, "replay": list(hist), "snapshot": 0})
        elif st[1] < len(hist):
            pre.append({"op": "restore", "slot": 0, "replay": list(hist[st[1]:]), "snapshot": 0})
        self.stat["sync"] += len(pre)
        self.wroot[j] = (self.cur_key, len(hist))
        return pre + [{"op": "restore", "slot": 0, **rs}]

    def _auto_cap(self, steps: int):
        """Max steps auto_single may take: steps frames received so far, this request returns frame steps + 1, and after k auto steps it is frame steps + 1 + k;
        never pass frame leaf (the leaf evaluation frame, where step-by-step play evaluates), so step counting matches stepping one by one exactly. Unlimited without leaf evaluation."""
        return max(0, self.P.leaf - steps - 1) if self.P.leaf else True

    def _dispatch(self, j: int, w: dict, base: dict, hist: list[int], left0: float) -> None:
        w.update(left=left0, steps=0, frame=None)
        reqs = self._world_reqs(j, w, base, hist)
        w["skip"] = len(reqs) - 1
        for r in reqs:
            self.workers[j].send(r)

    def _take(self, j: int, w: dict) -> str:
        """Read one reply from process j. Returns "skip" (catch-up reply, discarded), "dead" (this world is invalidated, reply fully read) or "frame" (w["frame"] updated)."""
        o, _, err = self.recv(self.workers[j])
        self.stat["replies"] += 1
        if w["skip"] > 0:
            w["skip"] -= 1
            if err:
                # catch-up failed: slot 0 is untrusted and this world is invalidated (the following restore reply must still be read); next time this process catches up from reset
                w["error"] = err
                self.wroot[j] = None
            return "skip"
        if w.get("error"):
            return "dead"
        if err:
            w["error"] = err
            if self.a.worlds == "clone":
                self.wroot[j] = None
            return "dead"
        w["frame"] = o
        n = 1
        if self.a.auto_single and isinstance(o.extra, dict):
            k = int(o.extra.get("auto_steps", 0))
            self.stat["auto_steps"] += k
            if self.P.leaf and w["steps"] < self.P.leaf < w["steps"] + 1 + k:
                self.stat["overshoot"] += 1      # step leaf landed on an auto-stepped single-candidate frame (evaluation moves to the next multi-candidate frame)
            n += k
        w["steps"] += n
        return "frame"

    def _judge(self, w: dict, stage: int) -> bool:
        """New frame for a world: score it if finished or over the step limit (return False); otherwise record enemy HP left and request a network action (return True)."""
        P, X = self.P, self.X
        o = w["frame"]
        if X.combat_over(o):
            r = X.outcome(o, w["left"])
            w.update(score=X.terminal(r), hp=int(o.hp), stage=int(r["stage"]) + int(r["win"]), term=1 if r["win"] else 2)
            return False
        if w["steps"] > P.max_steps:
            w.update(score=X.terminal({"win": False, "stage": stage}), hp=int(o.hp), stage=stage, term=3)
            return False
        w["left"] = X.enemy_left(o)
        return True

    def _act(self, ask: list[int], busy: dict) -> None:
        """Batch the worlds that need an action into one forward; worlds at step leaf get a leaf value, the rest get their next step sent."""
        P = self.P
        leaf = [bool(P.leaf) and busy[j]["steps"] >= P.leaf for j in ask]
        acts, vals = self.ev.rollout([busy[j]["frame"] for j in ask], leaf, [(busy[j]["seed"], busy[j]["steps"]) for j in ask])
        self.stat["batches"] += 1
        self.stat["rows"] += len(ask)
        for j, l, a_, v in zip(ask, leaf, acts, vals):
            w = busy[j]
            if l:
                o = w["frame"]
                w.update(score=float(v), hp=int(o.hp), stage=int(o.header[23]), term=0)
                del busy[j]
            else:
                req = {"op": "step", "action": int(a_)}
                if self.a.auto_single:
                    req["auto_single"] = self._auto_cap(w["steps"])
                self.workers[j].send(req)

    def _run_worlds(self, worlds: list[dict], base: dict, hist: list[int], root) -> None:
        if self.a.worlds != "replay" or self.a.async_ or self.a.auto_single or self.a.keep_top:
            return self._run_worlds_new(worlds, base, hist, root)
        P, X = self.P, self.X
        stage = int(root.header[23])
        left0 = X.enemy_left(root)
        queue = list(worlds)
        busy: dict[int, dict] = {}
        while queue or busy:
            for j, wk in enumerate(self.workers):
                if j in busy or not queue:
                    continue
                w = queue.pop(0)
                w.update(left=left0, steps=0, frame=None)
                wk.send({**base, "labels": False, "replay": list(hist), "reseed": int(w["seed"]) & 0xFFFFFFFF, "first": int(w["cand"])})
                busy[j] = w
            if not busy:
                break
            for j in list(busy):
                w = busy[j]
                o, _, err = self.recv(self.workers[j])
                if err:
                    w["error"] = err
                    del busy[j]
                    continue
                w["frame"] = o
                w["steps"] += 1
            ask = []
            for j in list(busy):
                w = busy[j]
                o = w["frame"]
                if X.combat_over(o):
                    r = X.outcome(o, w["left"])
                    w.update(score=X.terminal(r), hp=int(o.hp), stage=int(r["stage"]) + int(r["win"]), term=1 if r["win"] else 2)
                elif w["steps"] > P.max_steps:
                    w.update(score=X.terminal({"win": False, "stage": stage}), hp=int(o.hp), stage=stage, term=3)
                else:
                    w["left"] = X.enemy_left(o)
                    ask.append(j)
                    continue
                del busy[j]
            if ask:
                leaf = [bool(P.leaf) and busy[j]["steps"] >= P.leaf for j in ask]
                acts, vals = self.ev.rollout([busy[j]["frame"] for j in ask], leaf, [(busy[j]["seed"], busy[j]["steps"]) for j in ask])
                for j, l, a_, v in zip(ask, leaf, acts, vals):
                    w = busy[j]
                    if l:
                        o = w["frame"]
                        w.update(score=float(v), hp=int(o.hp), stage=int(o.header[23]), term=0)
                        del busy[j]
                    else:
                        self.workers[j].send({"op": "step", "action": int(a_)})

    def _run_worlds_new(self, worlds: list[dict], base: dict, hist: list[int], root) -> None:
        """Rollouts with the optional switches (--worlds clone, --async, --auto-single, --keep-top). Without --async it matches the lockstep version above step for step:
        each round first fills idle processes, then reads every busy process in order, batches them through the network and sends the next steps."""
        stage = int(root.header[23])
        left0 = self.X.enemy_left(root)
        queue = list(worlds)
        busy: dict[int, dict] = {}
        if self.a.async_ and self.sel is None:
            if sys.platform == "win32":     # LOCAL: selectors cannot wait on pipes on Windows; --async is not ported (run_search never sets it)
                raise SystemExit("--async is not supported on Windows")
            import selectors
            self.sel = selectors.DefaultSelector()
            for j, wk in enumerate(self.workers):
                self.sel.register(wk.p.stdout, selectors.EVENT_READ, j)
        while queue or busy:
            for j in range(len(self.workers)):
                if j in busy or not queue:
                    continue
                w = queue.pop(0)
                self._dispatch(j, w, base, hist, left0)
                busy[j] = w
            if not busy:
                break
            ask = []
            if self.a.async_:
                # wait until at least one process replies, take everything already arrived and batch it. With --async-wait > 0, after the first arrives wait up to that many ms
                # so other busy processes can join this batch (useful when the forward pass is the bottleneck and batches are too small; 0 = pure async)
                ready = {key.data for key, _ in self.sel.select()}
                if self.a.async_wait > 0:
                    deadline = time.perf_counter() + self.a.async_wait / 1000.0
                    while len(ready & busy.keys()) < len(busy):
                        left = deadline - time.perf_counter()
                        if left <= 0:
                            break
                        more = {key.data for key, _ in self.sel.select(left)}
                        if not more:
                            break
                        ready |= more
                for j in sorted(ready):
                    if j not in busy:
                        continue
                    w = busy[j]
                    got = self._take(j, w)
                    if got == "skip":
                        continue
                    if got == "dead":
                        del busy[j]
                        continue
                    if self._judge(w, stage):
                        ask.append(j)
                    else:
                        del busy[j]
            else:
                for j in list(busy):
                    w = busy[j]
                    got = self._take(j, w)
                    while got == "skip":
                        got = self._take(j, w)
                    if got == "dead":
                        del busy[j]
                        continue
                    if self._judge(w, stage):
                        ask.append(j)
                    else:
                        del busy[j]
            if ask:
                self._act(ask, busy)

    def play(self, item: dict, lab_fh, frame_fh) -> dict:
        a, X, torch = self.a, self.X, self.torch
        base = {"op": "reset", "mode": "combat", "spec": item["spec"], **EXTRA}
        self.cur_key = (item["id"], item["spec"].get("seed"))       # --worlds clone: a new question means catching up from reset again
        # --privileged (training data for the public-information value head): only the real game requests privileged features (draw order etc., as in training collection); rollout worlds still do not
        self.real.send({**base, "labels": False, **({"privileged": True} if getattr(a, "privileged", False) else {})})
        o, raw, err = self.recv(self.real)
        hist: list[int] = []
        t0 = time.perf_counter()
        nsearch = nchange = nsteps = 0
        stage_max = 0
        traj = []
        left = X.enemy_left(o) if o is not None else 1.0
        while err is None and not X.combat_over(o):
            stage_max = max(stage_max, int(o.header[23]))
            n = int(o.num_actions)
            logits, values = self.ev.forward([o], [MODE_COMBAT])
            lg = logits[0, :n].double()
            p = torch.softmax(lg, -1).numpy()
            greedy = int(np.argmax(p))
            act = greedy
            if not a.no_search and n > 1 and self.gated(p):
                dec_seed = (hash((item["id"], nsteps, a.policy_seed or 0)) & 0x3FFFFFFF)
                res = self.search(base, hist, o, p, dec_seed)
                act = res["best"]
                nsearch += 1
                nchange += int(act != greedy)
                if lab_fh is not None:
                    lab_fh.write(json.dumps({"id": item["id"], "t": nsteps, "stage": int(o.header[23]), "n": n, "v0": round(float(values[0]), 4),
                                             "p": [round(float(x), 5) for x in p], **res, "frame": base64.b64encode(raw).decode("ascii")}) + "\n")
            elif a.temp > 0 and n > 1:
                q = torch.softmax(lg / a.temp, -1).numpy()
                act = int(self.rng.choice(n, p=q / q.sum()))
            if frame_fh is not None:
                off = frame_fh.tell()
                frame_fh.write(raw)
                traj.append([off, len(raw), act, n, int(o.hp), round(left, 4), int(o.header[23]), round(float(values[0]), 4), round(float(p[act]), 5)])
            hist.append(act)
            self.real.send({"op": "step", "action": act})
            o, raw, err = self.recv(self.real)
            nsteps += 1
            if o is not None and not X.combat_over(o):
                left = X.enemy_left(o)
            if nsteps > a.cap:
                err = "step limit exceeded"
        if err is not None:
            out = {"id": item["id"], "win": 0, "stuck": 1, "err": err, "stage2": int(stage_max >= 1), "steps": nsteps}
        else:
            r = X.outcome(o, left)
            out = {"id": item["id"], "win": int(r["win"]), "stuck": int(bool(o.stuck)), "stage2": int(stage_max >= 1 or (r["win"] and r["stage"] >= 1)),
                   "hp": int(o.hp), "steps": nsteps}
        out.update(searches=nsearch, changed=nchange, s=round(time.perf_counter() - t0, 1))
        if a.worlds != "replay" or a.async_ or a.auto_single or a.keep_top:
            out["stat"] = dict(self.stat)       # rollout counters (only recorded with optional switches; default output unchanged)
            self.stat = {k: 0 for k in self.stat}
        if frame_fh is not None:
            out["traj"] = traj
        return out


def run(a) -> None:
    k, n = map(int, a.shard.split("/"))
    a.k_shard = k
    os.makedirs(a.out, exist_ok=True)
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    if a.item_mod:
        m, r_ = a.item_mod.split(":")
        items = [it for it in items if (it["id"] % int(m) != int(r_[1:]) if r_.startswith("!") else it["id"] % int(m) == int(r_))]
    if a.limit:
        items = items[: a.limit]
    reps = max(1, a.reps)
    todo = [(it, r) for r in range(reps) for i, it in enumerate(items) if (i + r * len(items)) % n == k]
    res_path = Path(a.out) / f"res_s{k}.jsonl"
    done = set()
    if res_path.exists():
        for l in open(res_path, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                done.add((d["id"], d.get("rep", 0)))
    todo = [(it, r) for it, r in todo if (it["id"], r) not in done]
    print(f"shard {k}/{n}: {len(todo)} questions to play", flush=True)
    if not todo:
        return
    R = Runner(a)
    fh = open(res_path, "a", encoding="utf-8")
    lab = open(Path(a.out) / f"labels_s{k}.jsonl", "a", encoding="utf-8") if not a.no_search else None
    frames = open(Path(a.out) / f"frames_s{k}.bin", "ab") if a.save_frames else None
    t0 = time.time()
    try:
        for i, (it, r) in enumerate(todo):
            if a.reps > 1:
                it = {**it, "spec": {**it["spec"], "seed": f"{it['spec']['seed']}R{r}"}}
            res = R.play(it, lab, frames)
            res["rep"] = r
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if lab:
                lab.flush()
            if frames:
                frames.flush()
            if i % 10 == 0:
                print(f"{time.strftime('%H:%M:%S')} shard {k}: {i + 1}/{len(todo)}, {time.time() - t0:.0f} s", flush=True)
    finally:
        R.close()
    print("done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--runs", required=True); b.add_argument("--out", required=True)
    b.add_argument("--key", default="boss3", choices=["boss1", "boss2", "boss3"]); b.add_argument("--seeds", default="", help="seed pool file: questions numbered in pool order")
    r = sub.add_parser("run")
    r.add_argument("--items", required=True); r.add_argument("--ckpt", required=True); r.add_argument("--out", required=True)
    r.add_argument("--dll", default=DEFAULT_DLL, required=DEFAULT_DLL is None)
    r.add_argument("--device", default="cuda"); r.add_argument("--ema", action="store_true")
    r.add_argument("--shard", default="0/1"); r.add_argument("--procs", type=int, default=8)
    r.add_argument("--no-search", action="store_true"); r.add_argument("--temp", type=float, default=0.0); r.add_argument("--policy-seed", type=int, default=0)
    r.add_argument("--save-frames", action="store_true"); r.add_argument("--reps", type=int, default=1); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--privileged", action="store_true", help="real game starts with privileged features (frames saved as teacher readouts for the public-information value head; actions still strip privileged features)")
    r.add_argument("--item-mod", default="", help="play only questions with id %% m == r (m:r; prefix r with ! for not-equal)")
    r.add_argument("--tau", type=float, default=0.9); r.add_argument("--k", type=int, default=4); r.add_argument("--sims0", type=int, default=4)
    r.add_argument("--rounds", type=int, default=2); r.add_argument("--leaf", type=int, default=12); r.add_argument("--z", type=float, default=2.0)
    r.add_argument("--cap", type=int, default=3000)
    r.add_argument("--residual", default=""); r.add_argument("--residual-scale", type=float, default=1.0)
    r.add_argument("--infer", default="", help="inference path (sim_pimc.make_evaluator): empty = original path; fp32 etc. = InferEngine; unix:SOCKET = shared inference process "
                   "(start with tools/pimc_infer.py serve; shards use --device cpu). Use fp32 for search")
    r.add_argument("--worlds", choices=["replay", "clone"], default="replay", help="how worlds reach the root: reset + replay (default) or state cloning (restore slot 0)")
    r.add_argument("--async", dest="async_", action="store_true", help="no lockstep within a round: each world's frame goes through the network with whatever has arrived")
    r.add_argument("--async-wait", type=float, default=0.0, help="with --async, max ms to wait after the first frame to fill a batch (default 0: pure async)")
    r.add_argument("--auto-single", action="store_true", help="rollout requests carry auto_single: the engine steps single-candidate decisions; steps count as 1 + auto_steps")
    r.add_argument("--keep-top", action="store_true", help="world reseeds carry keep_top: the known top of the draw pile is not shuffled")
    r.add_argument("--warm", action="store_true", help="warm up each rollout process first (JIT and first-snapshot one-off costs excluded from search timings)")
    a = ap.parse_args()
    {"build": build, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
