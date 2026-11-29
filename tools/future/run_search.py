"""Full-game evaluation: greedy outside combat as usual, tree search inside fights in the chosen rooms (Boss by default).

Purpose: measure Fool win rate over 1000 seeds with search in the bosses (and optionally elites) of all three acts, not only act 3.

Differences from the act 3 double-boss questions (tree_search.py: combat-mode start, combat value head, scored by sim_pimc.terminal): this is a real full game, and the network uses run mode throughout
(the same actor as ability_test's standard evaluation); the tree's priors and values also use run-mode policy and value heads. Reasons:
  - The run-mode value head estimates total future reward for the game, so the effect of HP left after bosses and elites is included automatically; the combat-mode terminal score only sees this fight's result.
  - In a full game, frames for the two act 3 bosses (header 23 always 0, header 17 the second boss in both fights) differ from combat-mode back-to-back frames, so the combat value head cannot tell which fight it is.
  - With 0 simulations it matches full-game greedy step for step (when search returns the greedy choice we take the greedy index), so pairing is clean.

Backed-up value = rewards collected along the simulation + run value of the final frame (same reward definition as training, gamma = 1, read from the checkpoint config):
  - floor_reward x floors climbed; act3_boss_reward after the first act 3 boss (paid on that step; the simulation passes the two single-candidate reward and map frames straight into the second boss);
    victory gives victory_reward + act3_boss2_reward; entering the next act gives act1/act2_boss_reward (usually it stops at the reward frame before the next act, already included in the value head).
  - Death scores 0 (run mode has no loss penalty, and no further reward); stuck scores 0.
  - Combat over and stopped at an out-of-combat frame with several candidates (rewards etc.): that frame's run value, node not expanded. In-combat frames follow tree_search's tree.
  - L1000's config has zero HP shaping, potion penalty and combat HP-loss penalty, so fights carry no other reward terms. Check when changing checkpoints (printed at startup).
Lambda: the run value's magnitude (about 2-5.5 at the act 3 boss, 0 at death) is about twice the combat terminal score (1.5 vs about -0.75), so the default is --lam 0.06 (0.03 on the questions).

World catch-up: boss_pimc's --worlds clone (reset the run + replay every action of this game + snapshot, then restore + incremental replay); the first search in each searched fight
makes the rollout processes replay from the start to here (hundreds of steps); later searches in the same fight replay only the new steps.

  .venv/bin/python -I tools/future/run_search.py --seeds SEED_POOL.json --runs 1000 --ckpt L1000.pt --out DIR --shard 0/16 --sims 32 [--rooms Boss,Elite]
  --sims 0 is full-game greedy (should match ability_test game for game on the same seeds)
  --replays DIR: also save a full replay per game (evaluator.save_replay format, replay.describe per step, root policy probabilities), as search-augmented data for the small win-probability model
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boss_pimc  # noqa: E402
from sts2rl.actor import cand_name  # noqa: E402
from sts2rl.replay import describe  # noqa: E402
import tree_search as T  # noqa: E402

MODE_RUN = 1
MODE_COMBAT = 0
EXTRA = {"loop_cut": True, "stall_turns": 20}       # same as standard evaluation and /root/future-c/c_games.sh


def save_replay(rec_dir: str, version, seed: str, result: dict, steps: list[str], arm: str) -> None:
    """Same as evaluator.save_replay (summary first line, then one line per step, written to a temp file then renamed); the summary also records arm and source."""
    import gzip
    os.makedirs(rec_dir, exist_ok=True)
    head = {"version": version, "seed": seed, "time": time.time(), "win": result["win"], "floor": result["floor"], "act": result["act"],
            "combats": result["combats"], "steps": len(steps), "arm": arm, "source": "run_search --replays"}
    name = f"v{version}_{seed}"
    tmp = os.path.join(rec_dir, f".{name}.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for x in steps:
            f.write(x + "\n")
    os.replace(tmp, os.path.join(rec_dir, f"{name}.jsonl.gz"))


def kl_target(keys: list, p: np.ndarray, res: dict, lam: float, min_visits: int):
    """Search-improved distribution (same operator as the final selection, as in tree_distill.load_roots): candidates with visits >= min_visits are grouped by semantic key, group k's mass is proportional to P_k * exp(Q_k / lambda),
    the groups' total mass is preserved and split within a group by original probability; other candidates keep their probability. Returns None with fewer than two qualifying candidates or when the greedy choice is not among them (such roots are not used as labels)."""
    q = {int(c): (float(v[0]), int(v[1])) for c, v in (res.get("q") or {}).items()}
    C = [c for c in q if q[c][1] >= min_visits]
    g = int(res["greedy"])
    if len(C) < 2 or keys[g] not in {keys[c] for c in C}:
        return None
    groups: dict = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    gk = [keys[c] for c in C]
    Pk = np.array([p[groups[k]].sum() for k in gk])
    s = np.log(np.maximum(Pk, 1e-12)) + np.array([q[c][0] for c in C]) / lam
    w = np.exp(s - s.max()); w /= w.sum()
    tgt = np.array(p, np.float64).copy()
    M = Pk.sum()
    for k, pk, wk in zip(gk, Pk, w):
        idx = groups[k]
        tgt[idx] = M * wk * (p[idx] / max(pk, 1e-12))
    return tgt / tgt.sum()


class RunTreeRunner(T.TreeRunner):
    def __init__(self, a):
        super().__init__(a)
        c = self.torch.load(a.ckpt, map_location="cpu", weights_only=False)["config"]
        self.rw = {k: float(c.get(k) or 0.0) for k in ("floor_reward", "act1_boss_reward", "act2_boss_reward", "act3_boss_reward",
                                                      "victory_reward", "act3_boss2_reward")}
        zero = {k: c.get(k) for k in ("run_hp_shaping", "run_potion_coef", "combat_dmg_coef", "wp_shaping", "bv_shaping", "relic_coef")}
        # Milestone withdrawal: in training, floor, per-act boss and first act 3 boss rewards are paid at ms_scale, and the withheld part is paid back at victory
        # (based on the milestones this game could have earned), which is what the value head learns. Simulations account the same way:
        # milestones along the way x ms_scale, and at victory (1 - ms_scale) x (milestones earned before the root + in the simulation). Checkpoints without milestone_from have ms_scale = 1, bitwise identical to before
        ver = int(self.version)
        mf, mr = c.get("milestone_from"), int(c.get("milestone_ramp") or 500)
        self.ms_scale = 1.0 if mf is None or ver < mf else (0.0 if mr <= 0 else 1.0 - min(1.0, (ver - mf) / mr))
        self.ms_root = 0.0
        print(f"run rewards (checkpoint config): {self.rw}; terms that should be 0: {zero}; milestone_from {mf} (ramp {mr}, milestone factor {self.ms_scale} at version {ver})", flush=True)
        self.ctx = {}
        self.lab = None     # --labels: label file opened by run()
        self.roots = None   # LOCAL: --roots file opened by run()
        self.map_bias = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in (a.map_bias or "").split(",") if "=" in kv}
        from sts2rl.catalog import Catalog
        self.vocab = Catalog().vocab

    # ---------------------------------------------------------------- simulation (full-game version of tree_search._simulate)

    def _path_reward(self, w: dict, o) -> None:
        """Reward gained by this frame relative to the previous one, added to w["acc"] (same accounting as actor)."""
        rw, ctx, ms = self.rw, self.ctx, self.ms_scale
        if o.floor > w["floor"]:
            m = rw["floor_reward"] * (o.floor - w["floor"]); w["acc"] += ms * m; w["ms"] = w.get("ms", 0.0) + m
        for act in range(w["act"] + 1, o.act + 1):
            m = {1: rw["act1_boss_reward"], 2: rw["act2_boss_reward"]}.get(act, 0.0); w["acc"] += ms * m; w["ms"] = w.get("ms", 0.0) + m
        # first act 3 boss: once this fight is over (left combat or reached the next floor) without dying, pay act3_boss_reward (once)
        if ctx.get("boss3_first") and not w.get("b3") and not o.done and (not o.in_combat or o.floor > ctx["floor0"]):
            m = rw["act3_boss_reward"]; w["acc"] += ms * m; w["ms"] = w.get("ms", 0.0) + m; w["b3"] = True
        if o.done and o.victory and not o.stuck:
            w["acc"] += rw["victory_reward"] + rw["act3_boss2_reward"]
            if ms < 1.0:        # withheld milestones are paid back at victory (as milestone_back in actor._finish)
                w["acc"] += (1.0 - ms) * (self.ms_root + w.get("ms", 0.0))
        w["floor"], w["act"] = max(w["floor"], int(o.floor)), max(w["act"], int(o.act))

    @staticmethod
    def cframe(o, act3: bool):
        """--net-mode combat: before showing a full-game frame to the combat network, fill act 3 boss header 23 (fight index in the act; 1 for the second fight in combat-mode back-to-back questions) from header 24
        (in run mode header 23 is always 0, and headers 24 and 25 already mark the second fight). Other fields are untouched."""
        if not act3 or int(o.header[23]) == int(o.header[24]):
            return o
        import copy
        o2 = copy.copy(o)
        o2.header = o.header.copy()
        o2.header[23] = o.header[24]
        return o2

    def _cm_terminal(self, w, o) -> float:
        """Combat-mode terminal score (as sim_pimc.terminal and the back-to-back drill): win 1.5; loss -1 + 0.25 x (fights already won in this chain + fraction of enemy HP removed this fight)."""
        if o.victory and not o.stuck:
            return 1.5
        return -1.0 + 0.25 * (w.get("stage", 0) + 1.0 - w.get("left", 1.0))

    def _simulate(self, sims, rootn, first, base, hist, root, ret) -> None:
        if self.ctx.get("cm"):
            return self._simulate_cm(sims, rootn, first, base, hist, root, ret)
        a, P, X = self.a, self.P, self.X
        queue = list(sims)
        busy: dict[int, dict] = {}
        while queue or busy:
            for j in range(len(self.workers)):
                if j in busy or not queue:
                    continue
                w = queue.pop(0)
                k0 = w["key0"]
                rootn.N[k0] = rootn.N.get(k0, 0) + 1
                w.update(cand=first[k0], edge=(rootn, k0), path=[(rootn, k0)], acc=0.0, floor=int(root.floor), act=int(root.act), ms=0.0)
                self._dispatch(j, w, base, hist, 1.0)
                busy[j] = w
            if not busy:
                break
            leaves, posts = [], []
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
                self._path_reward(w, o)
                if o.done or o.stuck or o.num_actions == 0:
                    self._backup(w, w["acc"], ret)          # victory reward is already in acc; no reward after death or stuck
                    self.tstat["term"] += 1
                    del busy[j]
                    continue
                if not o.in_combat or w["steps"] > P.max_steps or self.ctx.get("macro"):
                    posts.append(j)                         # combat over, stopped at an out-of-combat frame (or step limit), or a one-step lookahead on an out-of-combat decision: this frame's run value, not expanded
                    continue
                keys, fk = T.frame_keys(o, X)
                parent, k = w["edge"]
                kids = parent.out.setdefault(k, {})
                sig = T.signature(o, X, keys)
                node = kids.get(sig)
                if node is None:
                    node = kids[sig] = T.Node()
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
                self.workers[j].send({"op": "step", "action": int(fk[k]), "auto_single": True})
            js = leaves + posts
            if js:
                frames = [busy[j]["frame"] for j in js]
                logits, values = self.ev.forward(frames, [MODE_RUN] * len(frames))
                self.tstat["evals"] += len(frames)
                for i, j in enumerate(js):
                    w = busy.pop(j)
                    v = float(values[i])
                    if i < len(leaves):
                        node, o = w["node"], w["frame"]
                        if not node.expanded:
                            n = int(o.num_actions)
                            pr = self.torch.softmax(logits[i, :n].double(), -1).numpy()
                            node.prior = T.merged_prior(pr, w["keys"])
                            node.v0 = w["acc"] + v
                            node.expanded = True
                    else:
                        self.tstat["roll"] += 1     # reusing the roll counter: simulations scored at an out-of-combat frame
                    self._backup(w, w["acc"] + v, ret)

    def _simulate_cm(self, sims, rootn, first, base, hist, root, ret) -> None:
        """Simulation for --net-mode combat: priors and leaf values use combat mode (frames get header 23 filled via cframe), scored as on the questions (win 1.5, loss by progress).
        After the first act 3 boss, the engine's auto_single passes the two single-candidate reward and map frames straight into the second boss, and the simulation continues there (as in the back-to-back questions)."""
        a, P, X = self.a, self.P, self.X
        act3 = bool(self.ctx.get("act3"))
        stage0 = int(root.header[24]) if act3 else 0
        queue = list(sims)
        busy: dict[int, dict] = {}
        while queue or busy:
            for j in range(len(self.workers)):
                if j in busy or not queue:
                    continue
                w = queue.pop(0)
                k0 = w["key0"]
                rootn.N[k0] = rootn.N.get(k0, 0) + 1
                w.update(cand=first[k0], edge=(rootn, k0), path=[(rootn, k0)], stage=stage0)
                self._dispatch(j, w, base, hist, X.enemy_left(root))
                busy[j] = w
            if not busy:
                break
            leaves, posts = [], []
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
                if o.done or o.stuck or o.num_actions == 0:
                    self._backup(w, self._cm_terminal(w, o), ret)
                    self.tstat["term"] += 1
                    del busy[j]
                    continue
                if not o.in_combat:
                    if act3 and w["stage"] == 0:
                        posts.append(j)                     # stopped at a multi-candidate out-of-combat frame between the two act 3 bosses (rare): still valued by the combat network, counted
                    else:
                        self._backup(w, 1.5, ret)           # act 1 or 2 boss or an elite won (winning the second act 3 boss goes straight to done)
                        self.tstat["term"] += 1
                        del busy[j]
                    continue
                if act3:
                    w["stage"] = max(w["stage"], int(o.header[24]))
                w["left"] = X.enemy_left(o)
                if w["steps"] > P.max_steps:
                    self._backup(w, -1.0 + 0.25 * (w["stage"] + 1.0 - w["left"]), ret)
                    del busy[j]
                    continue
                keys, fk = T.frame_keys(o, X)
                parent, k = w["edge"]
                kids = parent.out.setdefault(k, {})
                sig = T.signature(o, X, keys)
                node = kids.get(sig)
                if node is None:
                    node = kids[sig] = T.Node()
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
                self.workers[j].send({"op": "step", "action": int(fk[k]), "auto_single": True})
            js = leaves + posts
            if js:
                frames = [self.cframe(busy[j]["frame"], act3) for j in js]
                logits, values = self.ev.forward(frames, [MODE_COMBAT] * len(frames))
                if self.ctx.get("hybrid"):          # hybrid: priors from the run-mode policy head (original frame), values still combat mode
                    logits, _ = self.ev.forward([busy[j]["frame"] for j in js], [MODE_RUN] * len(js))
                    self.tstat["evals"] += len(frames)
                self.tstat["evals"] += len(frames)
                for i, j in enumerate(js):
                    w = busy.pop(j)
                    v = float(values[i])
                    if i < len(leaves):
                        node, o = w["node"], w["frame"]
                        if not node.expanded:
                            n = int(o.num_actions)
                            pr = self.torch.softmax(logits[i, :n].double(), -1).numpy()
                            node.prior = T.merged_prior(pr, w["keys"])
                            node.v0 = v
                            node.expanded = True
                    else:
                        self.tstat["roll"] += 1     # reusing the roll counter: simulations stopped at an out-of-combat frame between the two act 3 bosses
                    self._backup(w, v, ret)

    # ---------------------------------------------------------------- real full game

    def play_run(self, seed: str) -> dict:
        a, X, torch = self.a, self.X, self.torch
        base = {"op": "reset", "mode": "run", "character": a.character, "ascension": 10, "seed": seed, "snapshots": True,
                "route_summary": True, **EXTRA, **a.req_extra_d}
        self.cur_key = ("run", seed)
        self.real.send({**base, "labels": False})
        o, raw, err = self.recv(self.real)
        hist: list[int] = []
        t0 = time.perf_counter()
        room, fight = None, None
        fight_ctx = {}
        macro = {"searches": 0, "changed": 0}
        mbias = {"n": 0, "changed": 0}
        nsteps = 0
        fights = []
        act3_bosses = 0
        tsearch = 0.0
        prev_ic = False
        rsteps: list[str] | None = [] if a.replays else None
        while err is None and not (o.done or o.stuck or o.num_actions == 0):
            if a.all_rooms and o.in_combat and not prev_ic and not (o.extra and "combat" in o.extra):
                # fights started without a combat snapshot (not a CombatRoom): recorded as a separate fight only with --rooms all, so stats are not credited to the previous fight (other settings unchanged)
                room = "Other"
                fight = {"room": room, "act": int(o.act), "floor": int(o.floor), "enc": None, "hp0": int(o.hp), "searches": 0, "changed": 0}
                fights.append(fight)
                fight_ctx = {"boss3_first": False, "floor0": int(o.floor)}
            prev_ic = bool(o.in_combat)
            if o.extra and "combat" in o.extra:
                c = o.extra["combat"]
                room = c.get("room")
                if room == "Boss" and int(c.get("act", -1)) == 2:
                    act3_bosses += 1
                fight = {"room": room, "act": int(c.get("act", -1)), "floor": int(c.get("floor", o.floor)), "enc": c.get("encounter"),
                         "hp0": int(o.hp), "searches": 0, "changed": 0}
                fights.append(fight)
                fight_ctx = {"boss3_first": room == "Boss" and int(c.get("act", -1)) == 2 and act3_bosses == 1, "floor0": int(o.floor)}
            n = int(o.num_actions)
            sel = a.all_rooms or room in a.room_set
            if a.act_set is not None:       # --acts: search only these rooms in these acts; without it behavior is unchanged
                sel = sel and fight is not None and int(fight["act"]) in a.act_set
            cm = a.net_mode == "combat" and o.in_combat and sel     # the whole fight is played by combat mode (searched or not)
            hy = a.net_mode == "hybrid" and o.in_combat and sel     # hybrid: actions and priors from run mode, search values from combat mode
            act3 = room == "Boss" and fight is not None and fight["act"] == 2
            root = self.cframe(o, act3) if cm else o
            logits, _ = self.ev.forward([root], [MODE_COMBAT if cm else MODE_RUN])
            p = torch.softmax(logits[0, :n].double(), -1).numpy()
            greedy = int(np.argmax(p))
            act = greedy
            if self.map_bias and n > 1 and o.decision.name == "MAP":
                # path bias (probe for out-of-combat adaptive search): add a bonus to the log-probability of the chosen map node types, then take the max; skipped without --map-bias
                lg = np.log(np.maximum(p, 1e-12))
                for c in range(n):
                    nm = cand_name(o, c, self.vocab)
                    t = nm.split(":", 1)[1] if nm.startswith("MAPNODE:") else None
                    if t in self.map_bias:
                        lg[c] += self.map_bias[t]
                act = int(np.argmax(lg))
                mbias["n"] += 1; mbias["changed"] += int(act != greedy)
            if cm and fight is not None:
                fight["cm"] = 1
            in_fight = o.in_combat and sel and a.sims > 0
            is_macro = a.macro_sims > 0 and not o.in_combat
            if (in_fight or is_macro) and n > 1 and self.gated(p):
                ts = time.perf_counter()
                dec_seed = zlib.crc32(f"{seed}:{nsteps}:{a.policy_seed}".encode()) & 0x3FFFFFFF
                # milestones already earned at the original rate before the root (as actor's ms_full: floors from 0, previous act boss added on entering acts 2 and 3, act3_boss_reward after beating the first act 3 boss),
                # only used when ms_scale < 1
                rw_ = self.rw
                self.ms_root = (rw_["floor_reward"] * int(o.floor) + (rw_["act1_boss_reward"] if int(o.act) >= 1 else 0.0)
                                + (rw_["act2_boss_reward"] if int(o.act) >= 2 else 0.0)
                                + (rw_["act3_boss_reward"] if act3_bosses >= 2 or (act3_bosses == 1 and room != "Boss") else 0.0))
                self.ctx = ({"cm": True, "act3": act3, "hybrid": hy} if (cm or hy) else fight_ctx) if in_fight else {"macro": True, "floor0": int(o.floor)}
                sims0, self.a.sims = self.a.sims, (self.a.sims if in_fight else a.macro_sims)
                res = self.search(base, hist, root, p, dec_seed)
                self.a.sims = sims0
                tsearch += time.perf_counter() - ts
                keys = [k[:-1] for k in X.cand_keys(o)]
                if self.lab is not None and in_fight and not (cm or hy):
                    tgt = kl_target(keys, p, res, a.lam, a.min_visits)
                    if tgt is not None:
                        self.lab.write(json.dumps({"v": self.version, "seed": seed, "step": nsteps, "room": room, "act": fight["act"] if fight else None,
                                                   "frame": base64.b64encode(raw).decode(), "tgt": [round(float(x), 6) for x in tgt],
                                                   "greedy": greedy, "best": int(res["best"])}) + "\n")
                st = fight if in_fight else macro
                if keys[int(res["best"])] != keys[greedy]:
                    act = int(res["best"])
                    st["changed"] += 1
                st["searches"] += 1
                if self.roots is not None:      # LOCAL: per-root search record (--roots)
                    self.roots.write(json.dumps({
                        "v": self.version, "seed": seed, "step": nsteps, "act": int(o.act), "floor": int(o.floor), "room": room,
                        "fight_act": fight["act"] if fight else None, "enc": fight["enc"] if fight else None, "in_combat": bool(o.in_combat),
                        "n": n, "frame": base64.b64encode(raw).decode("ascii"),
                        "keys": [json.loads(json.dumps(list(k), default=str)) for k in keys],
                        "p": [round(float(x), 6) for x in p], "cands": res.get("cands"),
                        "q": res.get("q", {}), "greedy": greedy, "best": int(res["best"]), "chosen": act,
                        "sims": res.get("sims", 0), "ms": res.get("ms", 0.0)}, ensure_ascii=False) + "\n")
            if rsteps is not None:
                rsteps.append(json.dumps(describe(o, act, p), separators=(",", ":")))
            hist.append(act)
            self.real.send({"op": "step", "action": act})
            o, raw, err = self.recv(self.real)
            nsteps += 1
            if o is not None and fight is not None and not o.in_combat and "hp1" not in fight:
                fight["hp1"] = int(o.hp)
            if nsteps > a.cap:
                err = "step limit exceeded"
        win = err is None and bool(o.victory) and not o.stuck
        out = {"seed": seed, "win": int(win), "stuck": int(err is not None or bool(o is not None and o.stuck)), "err": err,
               "floor": int(o.floor) if o is not None else None, "act": int(o.act) if o is not None else None, "steps": nsteps,
               "searches": sum(f["searches"] for f in fights), "changed": sum(f["changed"] for f in fights), "macro": macro,
               "s": round(time.perf_counter() - t0, 1), "s_search": round(tsearch, 1),
               "death": None if win or err is not None else (f"{fights[-1]['room']}:{fights[-1]['act']}" if fights and fights[-1]["floor"] == int(o.floor) else "非战斗"),
               "fights": [f for f in fights if f["room"] in ("Boss", "Elite")], **({"map_bias": mbias} if self.map_bias else {})}
        by_room = {}
        for f in fights:          # fights per room type: count, searches and switches, total HP lost (finished fights)
            b = by_room.setdefault(f["room"] or "None", {"n": 0, "searches": 0, "changed": 0, "hp_lost": 0, "n_done": 0})
            b["n"] += 1; b["searches"] += f["searches"]; b["changed"] += f["changed"]
            if "hp1" in f:
                b["hp_lost"] += f["hp0"] - f["hp1"]; b["n_done"] += 1
        out["by_room"] = by_room
        if rsteps is not None and err is None:
            save_replay(a.replays, self.version, seed, {"win": win, "floor": out["floor"], "act": out["act"], "combats": []}, rsteps,
                        arm=f"search:{a.rooms}:{a.sims}")
        return out


def run(a) -> None:
    k, n = map(int, a.shard.split("/"))
    a.k_shard = k
    a.room_set = set(a.rooms.split(","))
    a.act_set = {int(x) for x in a.acts.split(",")} if a.acts else None
    a.req_extra_d = json.loads(a.req_extra) if a.req_extra else {}     # sent with both real and rollout resets (base passed to _world_reqs)
    a.all_rooms = "all" in a.room_set           # search every fight (monsters, elites, bosses, and fights without a combat snapshot)
    os.makedirs(a.out, exist_ok=True)
    seeds = json.loads(Path(a.seeds).read_text(encoding="utf-8"))["seeds"][: a.runs]
    todo = [s for i, s in enumerate(seeds) if i % n == k]
    res_path = Path(a.out) / f"runs_s{k}.jsonl"
    done = set()
    if res_path.exists():
        for l in open(res_path, encoding="utf-8"):
            if l.strip():
                done.add(json.loads(l)["seed"])
    todo = [s for s in todo if s not in done]
    print(f"shard {k}/{n}: {len(todo)} games to play (search rooms {a.rooms}, {a.sims} simulations, lambda {a.lam}{', reset extra ' + json.dumps(a.req_extra_d) if a.req_extra_d else ''})", flush=True)
    if not todo:
        return
    R = RunTreeRunner(a)
    R.lab = open(Path(a.out) / f"labels_s{k}.jsonl", "a", encoding="utf-8") if a.run_labels else None
    R.roots = open(Path(a.out) / f"roots_s{k}.jsonl", "a", encoding="utf-8") if a.roots else None     # LOCAL: --roots
    import hashlib      # LOCAL: every result line records the SHA-256 of the engine DLL it was produced with
    dll_sha = hashlib.sha256(Path(a.dll).read_bytes()).hexdigest()
    fh = open(res_path, "a", encoding="utf-8")
    t0 = time.time()
    try:
        for i, s in enumerate(todo):
            R.acc = {}
            res = R.play_run(s)
            res["tree"] = {kk: R.acc.get(kk, 0) for kk in ("sims", "evals", "term", "err", "nodes", "chance", "roll")}
            res["dll_sha256"] = dll_sha
            fh.write(json.dumps(res, ensure_ascii=False) + "\n"); fh.flush()
            if R.lab is not None:
                R.lab.flush()
            if R.roots is not None:
                R.roots.flush()
            if i % 5 == 0:
                print(f"{time.strftime('%H:%M:%S')} shard {k}: {i + 1}/{len(todo)}, {time.time() - t0:.0f} s", flush=True)
    finally:
        R.close()
        if R.lab is not None:
            R.lab.close()
        if R.roots is not None:
            R.roots.close()
    print("done", flush=True)


def parse(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True); ap.add_argument("--runs", type=int, default=1000); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1"); ap.add_argument("--character", default="FOOL")
    ap.add_argument("--rooms", default="Boss", help="rooms whose fights use search (comma-separated: Boss, Elite, Monster); all = every fight")
    ap.add_argument("--acts", default="", help="search only in these acts (comma-separated, from 0: 2 = act 3), combined with --rooms; e.g. --rooms Boss --acts 2 searches only the two act 3 bosses, "
                    "the same scope as the v0.111.0 three-character PIMC. Default empty: search in every act, unchanged behavior")
    ap.add_argument("--net-mode", choices=["run", "combat", "hybrid"], default="run",
                    help="network mode for fights in --rooms: run = run mode (default, backs up run value); combat = combat mode (greedy and search for the whole fight, scored as on the questions, use lambda 0.03); "
                         "hybrid = run mode for actions and search priors, combat mode for leaf values and scoring")
    ap.add_argument("--macro-sims", type=int, default=0, help="one-step lookahead for out-of-combat decisions (card picks, paths, shop, events etc.): each candidate takes one step and the resulting state is scored by run value; 0 = no search")
    ap.add_argument("--dll", default=boss_pimc.DEFAULT_DLL, required=boss_pimc.DEFAULT_DLL is None)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--policy-seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.9); ap.add_argument("--k", type=int, default=4); ap.add_argument("--z", type=float, default=2.0)
    ap.add_argument("--cap", type=int, default=6000)
    ap.add_argument("--sims", type=int, default=32); ap.add_argument("--decide", choices=["kl", "gumbel"], default="kl")
    ap.add_argument("--lam", type=float, default=0.06, help="kl lambda (run value scale is about twice the combat terminal score: 0.03 on the questions -> 0.06)")
    ap.add_argument("--min-visits", type=int, default=4); ap.add_argument("--root-keep", choices=["mean", "gumbel"], default="mean")
    ap.add_argument("--qnorm", choices=["minmax", "fixed"], default="minmax"); ap.add_argument("--value-range", type=float, default=5.0)
    ap.add_argument("--c-visit", type=float, default=50.0); ap.add_argument("--c-scale", type=float, default=0.1)
    ap.add_argument("--max-depth", type=int, default=200)
    ap.add_argument("--no-reseed-rewards", action="store_true", help="rollout reseed does not replace post-combat rewards (reproduces older results that had this leak)")
    ap.add_argument("--map-bias", default="", help="path bias: node type=bonus (on log-probability), comma-separated, e.g. Elite=1.0; probe for out-of-combat adaptive search")
    ap.add_argument("--req-extra", default="", help='extra reset keys (JSON), e.g. \'{"obs_format": 28}\' for checkpoints trained on format 28 (as ability_test --req-extra)')
    ap.add_argument("--replays", default="", help="also save full replays per game to this directory (search-augmented data for the small win-probability model); off by default")
    ap.add_argument("--labels", action="store_true",
                    help="write one line per searched root to labels_s<shard>.jsonl: raw root frame bytes and the improved distribution (pilot for search in training, read by sts2rl/search_kl.py)")
    ap.add_argument("--roots", action="store_true",
                    help="LOCAL: every search writes one line to roots_s<shard>.jsonl (root frame, keys, priors, per-candidate Q and visits, "
                         "greedy and chosen index); format in tools/LOCAL_CHANGES.md")
    a = ap.parse_args(argv)
    a.run_labels = a.labels
    a.reseed_rewards = not a.no_reseed_rewards
    # remaining arguments needed by tree_search / boss_pimc.Runner (as in tree_search.main)
    a.no_search = False; a.warm = True; a.worlds = "clone"; a.async_ = False; a.async_wait = 0.0; a.auto_single = True; a.keep_top = False
    a.residual = ""; a.residual_scale = 1.0; a.temp = 0.0; a.save_frames = False; a.sims0 = 1; a.rounds = 1; a.leaf = 0
    a.ema = False; a.infer = ""; a.roll = 0; a.roll_mix = 1.0; a.oracle = False; a.value_ckpts = ""; a.labels = False; a.value_replace = False
    a.items = ""
    return a


def main() -> None:
    run(parse())


if __name__ == "__main__":
    main()
