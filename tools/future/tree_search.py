"""Information-set tree search (Gumbel-style) on the act 3 double-boss questions.


Why: the public-information PIMC (boss_pimc.py, the teacher) compares only the top few candidates at each uncertain decision and always rolls out greedily for 12 steps after the candidate before scoring,
so it cannot find lines that deviate from greedy for two or three steps in a row; each world rolls out about 11 steps with one network pass per step, making inference the bottleneck.
With engine state snapshots (restore about 1 ms) this can become a tree: each simulation runs the network once on its new node (value head for the estimate, policy head for priors), with no greedy rollout.

1. Tree (single-observer, closed-loop tree that branches at chance events)
  - Each simulation uses its own world: restore the root snapshot + reseed (replace all future RNG and reshuffle the draw pile; the visible state is unchanged) + first (root action), then walk down the tree.
    The search uses public information only (value head with strip_priv, reseeded worlds), like boss_pimc.
  - Actions are identified by semantic key (sim_pimc.cand_keys without the duplicate sequence number: card ID, upgrade, enchantment, cost, zone, target enemy index etc.), so the same action matches across worlds even with different indices;
    candidates in one frame with the same key (two identical cards) merge into one action, priors summed, taking the lowest index.
  - Node = parent + action + public state signature after the action (HP, block, energy, hand, enemy HP and block, decision type, keys of all candidates).
    Deterministic card plays give the same signature in every world and share a node; random outcomes such as end turn or draws give different signatures and separate child nodes (chance nodes).
    The first prototype was an open-loop tree (nodes keyed by action sequence only): after end turn the worlds' hands differ but shared one node, so almost every simulation hit cards missing from the prior; hence closed loop.
  - A node reached for the first time is a leaf: run the network on that frame once, back up the value head estimate, and store the policy head probabilities as the node's prior. When the fight (both bosses) ends it is scored by sim_pimc.terminal,
    on the value head's scale. Single-candidate decisions are stepped by the engine (auto_single) and stay out of the tree.

2. Selection at non-root nodes (Gumbel MuZero, Danihelka et al. 2022, gumbel_muzero_policy in mctx)
  pi' = softmax(log prior + sigma(completed Q)), pick argmax_a [pi'(a) - N(a) / (1 + sum_b N(b))];
  completed Q: Q(a) for visited actions, otherwise the mixed value v_mix = (v_node + sumN * sum_visited pi(b)Q(b) / sum_visited pi(b)) / (1 + sumN);
  sigma(q) = (c_visit + max_b N(b)) * c_scale * q~, where q~ is completed Q normalized to [0, 1] by this node's min and max (--qnorm minmax, mctx default)
  or divided by a fixed value range (--qnorm fixed, --value-range). Action visit counts N are incremented on the way down (virtual visits for concurrent simulations); Q counts only backed-up values.

3. Root (successive halving, same shape as the teacher)
  Candidates = top k (each >= pmin, after merging by key), always including the greedy choice. Budget --sims simulations over ceil(log2 m) rounds; each round splits its budget evenly over the remaining candidates,
  and all candidates in a round share the same world seeds (common random numbers). After each round keep the greedy choice plus the best-scoring half of the rest (--root-keep: mean = average return, gumbel = log prior + sigma(completed Q)).
  Final choice (--decide):
    kl (default): argmax log prior + Q / lambda (KL-regularized policy improvement, Grill et al. 2020; only candidates with >= --min-visits simulations). Smaller lambda switches more readily:
      leaving the prior's top choice p_g for candidate p_a requires Q_a - Q_g > lambda * log(p_g / p_a).
    gumbel: argmax log prior + sigma(completed Q) (no Gumbel noise; deterministic version for evaluation);
    z: pair with the greedy choice world by world and switch only if the mean difference exceeds z standard errors (the teacher's criterion). Not suited to the tree: after a card play within a turn the state is identical across worlds and so are leaf values,
      so the paired standard error is 0 and it degenerates into "switch if slightly higher" (22%-30% switches on 3 smoke-test questions vs 12.5% for the teacher); simulations of one root action also differ in depth, so returns are not independent samples.

4. Short leaf rollouts (--roll L; default 0 = leaves use the value head directly, bitwise identical to before)
  On 618 held-out questions, 32 simulations (lambda 0.03) beat greedy by +5.50, but 128 and 256 were no better (paired -2.76, -1.92, about 300 questions each);
  the suspicion is that with value-head-only leaves, more simulations pick moves the value head overrates.
  --roll L: at a leaf the frame goes through the network as usual (prior, value head), then greedy play by the policy head's top choice for L steps (single candidates stepped by the engine, counted as in boss_pimc's leaf),
  scoring frame L with the value head; fights that end during the rollout are scored by terminal. Backed-up value = (1 - m) * leaf-frame value head + m * rollout score (--roll-mix m, default 1,
  i.e. like rollout search W8 L12, rollout score only; AlphaGo used 0.5). For nodes expanded in this simulation, v0 (the mixed value used for unvisited actions in completed Q) becomes the backed-up value.

  --value-ckpts: leaf and rollout-end values average the value heads of the main network and the extra networks (priors, rollout actions and real-game greedy still use the main network only).
  Used to check whether a more accurate combat value makes the search stronger (a cheap test before training a separate combat network).
  --oracle (upper-bound diagnostic): worlds are not reseeded, so restored states carry the real game's future RNG and the search effectively sees future draws and enemy actions.
  This violates public information and is not a valid search; it only measures how many questions are lost even when seeing the future, i.e. the headroom left for search.

5. Results are paired per question with the teacher and greedy: res_s*.jsonl has the same format as boss_pimc (id, win, searches, changed, s), readable by i2a.py status; tree stats (simulations, values, depth etc.) are recorded too.

  run: .venv/bin/python -I tools/future/tree_search.py run --items ITEMS.json --item-mod 4:0 --ckpt L1000.pt --out DIR --shard 0/8 --sims 128
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boss_pimc  # noqa: E402

MODE_COMBAT = 0


class Node:
    """A public state. Edge statistics are kept per action; after an action, child nodes are split by signature."""
    __slots__ = ("N", "Nq", "W", "out", "v0", "prior", "expanded")

    def __init__(self):
        self.N: dict = {}         # action key -> visit count (incremented on the way down, including not yet backed up)
        self.Nq: dict = {}        # action key -> backed-up count
        self.W: dict = {}         # action key -> sum of returns
        self.out: dict = {}       # action key -> {signature: Node}
        self.v0 = 0.0             # value head estimate on first arrival
        self.prior: dict = {}     # action key -> prior probability (policy head on the first-arrival frame, merged by key)
        self.expanded = False

    def q(self, k) -> float:
        n = self.Nq.get(k, 0)
        return self.W[k] / n if n else float("nan")


def frame_keys(o, X) -> tuple[list, dict]:
    """Key of each candidate in this frame (without the duplicate sequence number), and key -> lowest candidate index."""
    keys = [k[:-1] for k in X.cand_keys(o)]
    first: dict = {}
    for i, k in enumerate(keys):
        first.setdefault(k, i)
    return keys, first


def signature(o, X, keys: list) -> tuple:
    """Public state signature: sim_pimc.check_items (HP, block, energy, hand, enemies) + decision type + keys of all candidates."""
    c = X.check_items(o)
    return (int(o.decision), c["hp"], c["block"], c["energy"], tuple(c["hand"]), tuple(c["enemies"]), tuple(sorted(map(repr, keys))))


def merged_prior(p: np.ndarray, keys: list) -> dict:
    out: dict = {}
    for i, k in enumerate(keys):
        out[k] = out.get(k, 0.0) + float(p[i])
    return out


class TreeRunner(boss_pimc.Runner):
    """Reuses boss_pimc.Runner's engine, inference and root catch-up (--worlds clone); only search() is replaced."""

    def __init__(self, a):
        super().__init__(a)
        # --value-ckpts: load extra networks; leaf (and rollout-end) values average the main network's and their value heads; priors, rollout actions and real-game greedy use the main network only
        self.vev = []
        if a.value_ckpts:
            from sts2rl.model import ModelConfig, PolicyValueNet, load_state
            for path in a.value_ckpts.split(","):
                b = self.torch.load(path, map_location="cpu", weights_only=False)
                net = PolicyValueNet(ModelConfig(**b["config"]["model"])).eval().to(a.device)
                load_state(net, b["state"])
                self.vev.append(self.X.make_evaluator(None, net, a.device, policy_mode=MODE_COMBAT, value_mode=MODE_COMBAT, strip_priv=True))

    def _values(self, frames: list, values, need: list[int]):
        """Replace the values of the rows in need with the average of the main and --value-ckpts value heads (other rows need no value and are not computed)."""
        if not self.vev or not need:
            return values
        sub = [frames[i] for i in need]
        # --value-replace: use only the extra networks' value heads (main network gives priors and actions only), i.e. a separate combat value network
        acc = np.zeros(len(need)) if self.a.value_replace else np.array([float(values[i]) for i in need])
        for e in self.vev:
            _, v = e.forward(sub, [MODE_COMBAT] * len(sub))
            acc += v.numpy().astype(np.float64).reshape(-1)
        acc /= len(self.vev) + (0 if self.a.value_replace else 1)
        out = [float(x) for x in values]
        for i, x in zip(need, acc):
            out[i] = float(x)
        return out

    # ---------------------------------------------------------------- Gumbel scoring

    def _completed(self, node: Node, legal: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Log prior, completed Q and visit count for each action in legal."""
        lp = np.array([math.log(max(node.prior.get(k, 1e-6), 1e-6)) for k in legal])
        Nk = np.array([node.N.get(k, 0) for k in legal], np.float64)
        Qk = np.array([node.q(k) for k in legal])
        vis = ~np.isnan(Qk)
        sum_n = float(sum(node.Nq.get(k, 0) for k in legal))
        if vis.any():
            pr = np.exp(lp[vis]); pr = pr / max(pr.sum(), 1e-12)
            vmix = (node.v0 + sum_n * float((pr * Qk[vis]).sum())) / (sum_n + 1.0)
        else:
            vmix = node.v0
        return lp, np.where(vis, Qk, vmix), Nk

    def _sigma(self, cq: np.ndarray, Nk: np.ndarray) -> np.ndarray:
        a = self.a
        if a.qnorm == "minmax":
            lo, hi = float(cq.min()), float(cq.max())
            qn = (cq - lo) / max(hi - lo, 1e-8)
        else:
            qn = cq / a.value_range
        return (a.c_visit + float(Nk.max() if len(Nk) else 0.0)) * a.c_scale * qn

    def _select(self, node: Node, legal: list):
        lp, cq, Nk = self._completed(node, legal)
        z = lp + self._sigma(cq, Nk)
        pi = np.exp(z - z.max()); pi /= pi.sum()
        score = pi - Nk / (1.0 + Nk.sum())
        return legal[int(np.argmax(score))]

    # ---------------------------------------------------------------- search

    def search(self, base: dict, hist: list[int], root, p: np.ndarray, dec_seed: int) -> dict:
        a, P, X = self.a, self.P, self.X
        t0 = time.perf_counter()
        keys, first = frame_keys(root, X)
        prior = merged_prior(p, keys)
        greedy_idx = int(np.argmax(p))
        gk = keys[greedy_idx]
        order = sorted(prior, key=lambda k: -prior[k])
        cands = [k for k in order[: P.k] if prior[k] >= P.pmin]
        if gk not in cands:
            cands = [gk] + cands[: P.k - 1]
        if len(cands) <= 1 or a.sims <= 0:
            return {"best": greedy_idx, "greedy": greedy_idx, "cands": [first[k] for k in cands], "sims": 0, "ms": 0.0}
        rootn = Node()
        rootn.prior = prior
        rootn.expanded = True
        self.tstat = {"sims": 0, "evals": 0, "term": 0, "depth": 0, "maxd": 0, "err": 0, "nodes": 0, "chance": 0, "roll": 0, "rterm": 0}
        ret: dict = {k: {} for k in cands}      # root action key -> {world seed: return}
        alive = list(cands)
        phases = max(1, math.ceil(math.log2(len(cands))))
        used = 0
        for ph in range(phases):
            per = max(1, (a.sims // phases) // len(alive))
            seeds = [dec_seed + used + j for j in range(per)]
            used += per
            self._simulate([{"seed": s, "key0": k} for s in seeds for k in alive], rootn, first, base, hist, root, ret)
            if len(alive) <= 2 or ph == phases - 1:
                continue
            rest = [k for k in alive if k != gk]
            if a.root_keep == "gumbel":
                lp, cq, Nk = self._completed(rootn, rest)
                sc = lp + self._sigma(cq, Nk)
            else:
                sc = np.array([np.mean(list(ret[k].values())) if ret[k] else -9.0 for k in rest])
            keep = [rest[i] for i in np.argsort(-sc, kind="stable")[: max(1, math.ceil(len(alive) / 2) - 1)]]
            alive = [gk] + keep
        # paired per-world differences (recorded only; used by the z criterion)
        diff = {}
        for k in cands:
            if k == gk:
                continue
            common = [s for s in ret[k] if s in ret[gk]]
            if len(common) >= 2:
                d = [ret[k][s] - ret[gk][s] for s in common]
                m = sum(d) / len(d)
                sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
                diff[k] = (round(m, 4), round(sd / math.sqrt(len(d)), 4), len(d))
        best = gk
        if a.decide == "kl":
            sc = {k: math.log(max(prior[k], 1e-6)) + rootn.q(k) / a.lam for k in cands if rootn.Nq.get(k, 0) >= a.min_visits}
            if sc:
                best = max(sc, key=lambda k: (sc[k], k == gk))
        elif a.decide == "z":
            best_m = 0.0
            for k, (m, se, _) in diff.items():
                if m > best_m and m > P.z * se:
                    best, best_m = k, m
        else:
            lp, cq, Nk = self._completed(rootn, alive)
            best = alive[int(np.argmax(lp + self._sigma(cq, Nk)))]
        st = self.tstat
        for kk in ("sims", "evals", "term", "err", "depth", "nodes", "chance", "roll", "rterm"):
            self.acc[kk] = self.acc.get(kk, 0) + st[kk]
        self.acc["maxd"] = max(self.acc.get("maxd", 0), st["maxd"])
        self.acc["ms"] = self.acc.get("ms", 0.0) + (time.perf_counter() - t0) * 1000.0
        q = {first[k]: (round(rootn.q(k), 4), rootn.Nq.get(k, 0)) for k in cands if rootn.Nq.get(k, 0)}
        return {"best": int(first[best]), "greedy": greedy_idx, "cands": [first[k] for k in cands],
                "diff": {str(first[k]): v for k, v in diff.items()}, "q": {str(k): v for k, v in q.items()},
                "sims": st["sims"], "evals": st["evals"], "term": st["term"], "err": st["err"], "nodes": st["nodes"],
                "roll": st["roll"], "rterm": st["rterm"],
                "depth": round(st["depth"] / max(1, st["sims"]), 2), "maxd": st["maxd"], "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    def _simulate(self, sims: list[dict], rootn: Node, first: dict, base: dict, hist: list[int], root, ret: dict) -> None:
        """One batch of simulations (one per rollout process): restore root + reseed + take the root action, then at each frame find the node by signature and select an action by the tree,
        until a first-visited node (leaf) or the end of the fight; leaves are batched through the network and backed up. Lockstep: each round fills idle processes, then reads every busy process in order."""
        a, P, X = self.a, self.P, self.X
        stage = int(root.header[23])
        left0 = X.enemy_left(root)
        queue = list(sims)
        busy: dict[int, dict] = {}
        while queue or busy:
            for j in range(len(self.workers)):
                if j in busy or not queue:
                    continue
                w = queue.pop(0)
                k0 = w["key0"]
                rootn.N[k0] = rootn.N.get(k0, 0) + 1
                w.update(cand=first[k0], edge=(rootn, k0), path=[(rootn, k0)])
                self._dispatch(j, w, base, hist, left0)
                busy[j] = w
            if not busy:
                break
            leaves, rolls = [], []
            for j in list(busy):
                w = busy[j]
                got = self._take(j, w)
                while got == "skip":
                    got = self._take(j, w)
                if got == "dead":
                    self._abort(w)
                    del busy[j]
                    continue
                o = w["frame"]
                if X.combat_over(o):
                    self._backup(w, self._leaf_value(w, X.terminal(X.outcome(o, w["left"]))), ret)
                    self.tstat["rterm" if "roll" in w else "term"] += 1
                    del busy[j]
                    continue
                if w["steps"] > P.max_steps:
                    self._backup(w, self._leaf_value(w, X.terminal({"win": False, "stage": stage})), ret)
                    del busy[j]
                    continue
                w["left"] = X.enemy_left(o)
                if "roll" in w:          # greedy rollout after the leaf
                    rolls.append(j)
                    continue
                keys, fk = frame_keys(o, X)
                parent, k = w["edge"]
                kids = parent.out.setdefault(k, {})
                sig = signature(o, X, keys)
                node = kids.get(sig)
                if node is None:
                    node = kids[sig] = Node()
                    self.tstat["nodes"] += 1
                    if len(kids) > 1:
                        self.tstat["chance"] += 1
                w["node"], w["keys"] = node, keys
                if not node.expanded or len(w["path"]) >= a.max_depth:
                    leaves.append(j)
                    continue
                k = self._select(node, list(fk))
                node.N[k] = node.N.get(k, 0) + 1
                w["edge"] = (node, k)
                w["path"].append((node, k))
                req = {"op": "step", "action": int(fk[k])}
                if a.auto_single:
                    req["auto_single"] = True
                self.workers[j].send(req)
            if leaves or rolls:
                js = leaves + rolls
                frames = [busy[j]["frame"] for j in js]
                logits, values = self.ev.forward(frames, [MODE_COMBAT] * len(frames))
                self.tstat["evals"] += len(frames)
                if self.vev:
                    need = [i for i, j in enumerate(js) if "roll" not in busy[j] or busy[j]["steps"] - busy[j]["roll"]["start"] >= a.roll]
                    values = self._values(frames, values, need)
                for i, j in enumerate(js):
                    w = busy[j]
                    o = w["frame"]
                    v = float(values[i])
                    if "roll" not in w:      # tree leaf
                        node = w["node"]
                        fresh = not node.expanded
                        if fresh:
                            n = int(o.num_actions)
                            pr = self.torch.softmax(logits[i, :n].double(), -1).numpy()
                            node.prior = merged_prior(pr, w["keys"])
                            node.v0 = v
                            node.expanded = True
                        if a.roll <= 0:
                            del busy[j]
                            self._backup(w, v, ret)
                            continue
                        w["roll"] = {"start": w["steps"], "v0": v, "node": node if fresh else None}
                    elif w["steps"] - w["roll"]["start"] >= a.roll:
                        del busy[j]
                        self._backup(w, self._leaf_value(w, v), ret)
                        continue
                    # rollout: policy head top choice (as sim_pimc.ModelEvaluator.rollout); auto-stepping single candidates never passes frame roll (as boss_pimc._auto_cap)
                    act = int(logits[i, : int(o.num_actions)].argmax())
                    req = {"op": "step", "action": act}
                    if a.auto_single:
                        req["auto_single"] = max(0, a.roll - (w["steps"] - w["roll"]["start"]) - 1)
                    self.workers[j].send(req)
                    self.tstat["roll"] += 1

    def _world_reqs(self, j: int, w: dict, base: dict, hist: list[int]) -> list[dict]:
        """--oracle: worlds are not reseeded, so what is restored is the real game's actual future (same RNG for draws and enemy intents); upper-bound diagnostic only, not a usable search."""
        reqs = super()._world_reqs(j, w, base, hist)
        if self.a.oracle:
            reqs[-1].pop("reseed", None)
        return reqs

    def _leaf_value(self, w: dict, v: float) -> float:
        """Without rollouts this is v; rollout simulations back up (1 - m) * leaf value head + m * rollout score, and set v0 of the node expanded this time to it."""
        r = w.get("roll")
        if r is None:
            return v
        m = self.a.roll_mix
        out = (1.0 - m) * r["v0"] + m * v
        if r["node"] is not None:
            r["node"].v0 = out
        return out

    def _backup(self, w: dict, v: float, ret: dict) -> None:
        for node, k in w["path"]:
            node.Nq[k] = node.Nq.get(k, 0) + 1
            node.W[k] = node.W.get(k, 0.0) + v
        ret[w["key0"]][w["seed"]] = v
        d = len(w["path"])
        self.tstat["sims"] += 1
        self.tstat["depth"] += d
        self.tstat["maxd"] = max(self.tstat["maxd"], d)

    def _abort(self, w: dict) -> None:
        """Rollout process error: this simulation is discarded and the visit counts added on the way down are reverted."""
        for node, k in w.get("path", []):
            node.N[k] -= 1
        self.tstat["err"] += 1


def run(a) -> None:
    k, n = map(int, a.shard.split("/"))
    a.k_shard = k
    os.makedirs(a.out, exist_ok=True)
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))["items"]
    if a.item_mod:
        m, r = a.item_mod.split(":")
        m = int(m)
        items = [it for it in items if (it["id"] % m != int(r[1:]) if r.startswith("!") else it["id"] % m == int(r))]
    if a.limit:
        items = items[: a.limit]
    todo = [it for i, it in enumerate(items) if i % n == k]
    done = set()
    for f in Path(a.out).glob("res_s*.jsonl"):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                try:
                    done.add(json.loads(l)["id"])
                except ValueError:
                    pass
    todo = [it for it in todo if it["id"] not in done]
    print(f"shard {k}/{n}: {len(todo)} questions to play (tree search, {a.sims} simulations, decide {a.decide}, lambda {a.lam}, leaf rollout {a.roll} steps m {a.roll_mix})", flush=True)
    if not todo:
        return
    R = TreeRunner(a)
    fh = open(Path(a.out) / f"res_s{k}.jsonl", "a", encoding="utf-8")
    lab = open(Path(a.out) / f"labels_s{k}.jsonl", "a", encoding="utf-8") if a.labels else None
    t0 = time.time()
    try:
        for i, it in enumerate(todo):
            R.acc = {}
            res = R.play(it, lab, None)
            res["rep"] = 0
            acc = R.acc
            res["tree"] = {kk: acc.get(kk, 0) for kk in ("sims", "evals", "term", "err", "nodes", "chance", "maxd", "roll", "rterm")}
            res["tree"]["depth"] = round(acc.get("depth", 0) / max(1, acc.get("sims", 0)), 2)
            res["tree"]["ms"] = round(acc.get("ms", 0.0))
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if lab:
                lab.flush()
            if i % 10 == 0:
                print(f"{time.strftime('%H:%M:%S')} shard {k}: {i + 1}/{len(todo)}, {time.time() - t0:.0f} s", flush=True)
    finally:
        R.close()
    print("done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--items", required=True); r.add_argument("--ckpt", required=True); r.add_argument("--out", required=True)
    r.add_argument("--dll", default=boss_pimc.DEFAULT_DLL, required=boss_pimc.DEFAULT_DLL is None)
    r.add_argument("--device", default="cuda"); r.add_argument("--ema", action="store_true"); r.add_argument("--infer", default="")
    r.add_argument("--shard", default="0/1"); r.add_argument("--procs", type=int, default=8)
    r.add_argument("--item-mod", default=""); r.add_argument("--limit", type=int, default=0); r.add_argument("--policy-seed", type=int, default=0)
    r.add_argument("--tau", type=float, default=0.9); r.add_argument("--k", type=int, default=4); r.add_argument("--z", type=float, default=2.0)
    r.add_argument("--cap", type=int, default=3000)
    r.add_argument("--sims", type=int, default=128, help="simulations per uncertain decision (0 = no search, i.e. greedy)")
    r.add_argument("--decide", choices=["kl", "z", "gumbel"], default="kl",
                   help="final choice at the root: kl = log prior + Q/lambda; z = paired with greedy per world beyond z standard errors (the teacher's criterion, not suited to the tree, see module docstring); gumbel = log prior + sigma(completed Q)")
    r.add_argument("--lam", type=float, default=0.03, help="kl lambda (value scale as in sim_pimc.terminal)"); r.add_argument("--min-visits", type=int, default=4)
    r.add_argument("--root-keep", choices=["mean", "gumbel"], default="mean", help="which candidates to keep in successive halving")
    r.add_argument("--qnorm", choices=["minmax", "fixed"], default="minmax"); r.add_argument("--value-range", type=float, default=2.5)
    r.add_argument("--c-visit", type=float, default=50.0); r.add_argument("--c-scale", type=float, default=0.1)
    r.add_argument("--max-depth", type=int, default=200, help="max tree edges per simulation (beyond that the frame is valued and not expanded)")
    r.add_argument("--roll", type=int, default=0, help="greedy rollout steps after a leaf before value-head scoring (0 = score the leaf directly; see section 4 of the module docstring)")
    r.add_argument("--roll-mix", type=float, default=1.0, help="weight m of the rollout score in the backed-up value (the remaining 1 - m goes to the leaf-frame value head)")
    r.add_argument("--value-replace", action="store_true", help="leaf values use only the --value-ckpts networks (not averaged with the main network): a separate combat value network")
    r.add_argument("--keep-top", action="store_true", help="world reseeds do not shuffle the known top of the draw pile (cards placed on top by effects; as boss_pimc --keep-top)")
    r.add_argument("--value-ckpts", default="", help="extra checkpoints (comma-separated): leaf values average the main and their value heads (priors and actions still use the main network)")
    r.add_argument("--oracle", action="store_true", help="upper-bound diagnostic: worlds are not reseeded, so the search sees the real future RNG (violates public information; not a usable search)")
    r.add_argument("--labels", action="store_true", help="record one line per searched root (includes raw root frame bytes; large)")
    a = ap.parse_args()
    # remaining arguments for boss_pimc.Runner: root catch-up by state cloning, single candidates stepped by the engine; no greedy rollout (leaf 0 only affects _auto_cap: no cap)
    a.no_search = False; a.warm = True; a.worlds = "clone"; a.async_ = False; a.async_wait = 0.0; a.auto_single = True
    a.residual = ""; a.residual_scale = 1.0; a.temp = 0.0; a.save_frames = False; a.sims0 = 1; a.rounds = 1; a.leaf = 0
    {"run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
