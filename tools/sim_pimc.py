"""PIMC combat re-selection with rollouts on sts2-sim (step 6 of engine/Sts2SimServe/方案.md).

Same algorithm as tools/search_test.py: when the network's top choice has probability below tau, take the top k candidates (each at least pmin)
and roll out in several resampled worlds -- all candidates share the same worlds (common random numbers), successive halving over rounds rounds, sims0 worlds per candidate in round one, doubling each round;
per world: take the candidate, then roll out greedily for leaf steps and score with the value head (early wins/losses scored by terminal());
finally pair each candidate with the greedy choice world by world, and switch only if the mean difference exceeds z standard errors.
The only difference from search_test is how a rollout reaches the root: there each world replays the actions taken since combat start; here the mirror saves the state into slot 0 after every step,
and each world does load 0 -> reseed (new future RNG, reshuffled draw pile) -> take the candidate; worlds on the same process take turns to load / step / save their own slots,
so all worlds advance in lockstep and each step is batched into one network forward. Rollouts always reseed first, so the search never touches the real RNG.
sts2-sim can only save at top-level combat decisions (not mid card selection): when it cannot save, the following actions are recorded and replayed after a load when needed (SimMirror.tape, _World.tape).

Rollout actions and leaf values come from a pluggable interface (Evaluator):
- ModelEvaluator: sts2rl's PolicyValueNet; acts with the top policy choice, leaves use the value head;
- HeuristicEvaluator: a stand-in that ignores the network -- plays random cards (no potions), leaves scored by both sides' remaining HP. Before the sts2-sim observation port was done,
  it was used to exercise the pipeline and measure timing (frames then had only header, globals, creatures, hand and candidates, so network output on them was meaningless).

The mirror (SimMirror) is one or more sts2-sim processes that follow the real game's actions; with several processes, each handles a share of the worlds.
Real vs mirror frames: compare() checks the same items as Check.cs (player HP and block, energy, hand, enemy HP and block);
cand_map() maps real candidate indices to mirror indices by candidate semantics (action type; card ID, upgrade, enchantment, cost; which enemy is targeted).

Paired evaluation (real engine executes, sts2-sim plans): see tools/sim_pimc_eval.py.
"""
from __future__ import annotations

import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]      # LOCAL: repository root (this file is in tools/)
sys.path.insert(0, str(REPO / "python"))

from sts2env.env import EngineError  # noqa: E402
from sts2env.protocol import ActionKind, DecisionKind, Obs, TokenKind, Zone, parse  # noqa: E402
from sts2env.sim_client import SimClient, transplant_req  # noqa: E402

MODE_COMBAT, MODE_RUN = 0, 1      # same as sts2rl.actor (not imported here, so the stand-in does not pull in torch)


@dataclass
class PimcParams:
    tau: float = 0.9          # search only when the top choice's probability is below this
    k: int = 4                # max number of candidates
    pmin: float = 0.02        # minimum candidate probability
    sims0: int = 4            # worlds per candidate in the first round
    rounds: int = 2           # number of successive-halving rounds
    z: float = 2.0            # standard errors the paired mean difference must exceed
    leaf: int = 12            # greedy rollout steps after the candidate before scoring (0 = play to the end)
    max_steps: int = 600      # step cap for one rollout; exceeding it counts as a loss


# ---------- frame readouts

def combat_over(o: Obs) -> bool:
    """This frame is no longer in combat (in run mode a combat ends in rewards or game over; sts2-sim is done after this fight)."""
    return o.done or o.stuck or o.num_actions == 0 or not o.in_combat


def enemy_left(o: Obs) -> float:
    """Fraction of max HP left on living enemies (the combat-end frame has no enemy records, so rollouts record it every step)."""
    k = np.flatnonzero((o.tok_ints[:, 0] == TokenKind.CREATURE) & (o.tok_feats[:, 5] == 0) & (o.tok_feats[:, 3] > 0))
    hp, mx = float(o.tok_feats[k, 0].sum()), float(o.tok_feats[k, 1].sum())
    return hp / mx if mx > 0 else 0.0


def outcome(o: Obs, left: float | None = None) -> dict:
    """Outcome of a combat-end frame. In run mode a win is the next out-of-combat decision or a victory; a loss is the game-over frame (HP 0); in sts2-sim it is the end frame of this fight."""
    # combat ends only in a win or player death, so checking that the player is alive suffices; header 5 is not used because the ported encoder leaves it unset on end frames
    win = not o.stuck and o.hp > 0
    r = {"win": bool(win), "hp": int(o.hp), "max_hp": max(1, int(o.max_hp)), "stage": int(o.header[23])}
    if not win and left is not None:
        r["enemy_left"] = round(min(1.0, left), 4)
    return r


def terminal(r: dict) -> float:
    """Rollout score for an early result (same as search_diag.terminal, on the combat value head's scale): win 1.5; loss -1 + 0.25 x (fights already won + fraction of enemy HP removed this fight)."""
    if r["win"]:
        return 1.5
    return -1.0 + 0.25 * (r.get("stage", 0) + 1.0 - r.get("enemy_left", 1.0))


# ---------- real vs mirror frames

def _player_tok(o: Obs) -> int:
    k = np.flatnonzero((o.tok_ints[:, 0] == TokenKind.CREATURE) & (o.tok_feats[:, 5] != 0))
    return int(k[0]) if len(k) else -1


def _enemies(o: Obs) -> list[int]:
    return [int(t) for t in np.flatnonzero((o.tok_ints[:, 0] == TokenKind.CREATURE) & (o.tok_ints[:, 2] == Zone.ENEMY) & (o.tok_feats[:, 3] != 0))]


def check_items(o: Obs) -> dict:
    """Items Check.cs compares: player HP and block, energy, hand (card ID + upgrade, sorted), living enemies (ID, HP, block, in order)."""
    me = _player_tok(o)
    g = np.flatnonzero(o.tok_ints[:, 0] == TokenKind.GLOBAL)
    hand = np.flatnonzero((o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] == Zone.HAND))
    return {"hp": int(o.hp), "block": int(o.tok_feats[me, 2]) if me >= 0 else -1,
            "energy": int(o.tok_feats[g[0], 6]) if len(g) else -1,
            "hand": sorted((int(o.tok_ints[t, 1]), int(o.tok_feats[t, 3])) for t in hand),
            "enemies": [(int(o.tok_ints[t, 1]), int(o.tok_feats[t, 0]), int(o.tok_feats[t, 2])) for t in _enemies(o)]}


def compare(real: Obs, sim: Obs) -> str | None:
    """Return the first differing item (with both values) when mirror and real state disagree, or None when they match."""
    a, b = check_items(real), check_items(sim)
    for k in ("hp", "block", "energy", "hand", "enemies"):
        # During card selection at combat start (Toolbox etc.) start-of-turn effects are not fully resolved, so energy is sampled at different times (real 5, sts2-sim already 6; equal once in a combat decision);
        # compare energy only on combat decisions, as Check.cs does
        if k == "energy" and real.decision != DecisionKind.COMBAT:
            continue
        if a[k] != b[k]:
            return f"{k}: real {a[k]} / mirror {b[k]}"
    if real.decision != sim.decision:
        return f"decision type: real {int(real.decision)} / mirror {int(sim.decision)}"
    return None


def sync_req(o: Obs, vocab: list[str], obs: bool = True) -> dict:
    """Build the service's sync request from the real frame (correcting the mirror's visible state to the real one): player HP, block, energy,
    the cards of the four piles (vocab name + upgrade, in frame order), living enemies (vocab name, HP, block). Only valid at top-level combat decisions.
    Observation format 20 (Regent): the known top of the draw pile (zones 16-18, in order) goes first in the draw pile, draw_top gives the count, and the service keeps that order and does not shuffle them on reseed."""
    name = lambda t: vocab[int(o.tok_ints[t, 1])]
    cards = lambda z: [[name(t), int(o.tok_feats[t, 3])] for t in
                       np.flatnonzero((o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] == z))]
    top = [[name(t), int(o.tok_feats[t, 3])] for t in
           np.flatnonzero((o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] >= Zone.DRAW_TOP1) & (o.tok_ints[:, 2] <= Zone.DRAW_TOP3))]
    me = _player_tok(o)
    g = np.flatnonzero(o.tok_ints[:, 0] == TokenKind.GLOBAL)
    return {"op": "sync", "obs": obs,
            "player": {"hp": int(o.hp), "block": int(o.tok_feats[me, 2]) if me >= 0 else 0, "energy": int(o.tok_feats[g[0], 6]) if len(g) else 0},
            "piles": {"hand": cards(Zone.HAND), "discard": cards(Zone.DISCARD), "exhaust": cards(Zone.EXHAUST), "draw": top + cards(Zone.DRAW), "draw_top": len(top)},
            "enemies": [[name(t), int(o.tok_feats[t, 0]), int(o.tok_feats[t, 2])] for t in _enemies(o)]}


def _tok_desc(o: Obs, t: int, enemies: list[int], loose: bool = False) -> tuple:
    """Semantics of the record a candidate points to: cards by ID, upgrade, enchantment, current cost, zone (as Pick in Check.cs); creatures by player or index among living enemies; potions by slot.
    With loose, cards use only ID, upgrade and zone (fallback when the mirror's aux ID or cost modifiers differ from the real engine)."""
    if t < 0 or t >= len(o.tok_ints):
        return ()
    kind, vid, zone, _, aux = (int(x) for x in o.tok_ints[t])
    f = o.tok_feats[t]
    if kind == TokenKind.CARD:
        if loose:
            return (kind, vid, int(f[3]), zone)
        # format 20 (Regent): hand cards are also split by star cost (feature 2, with modifiers); free copies from Discovery or Void Form have the same energy cost as the full-price card but a different star cost; format 19 keys are unchanged
        star = (int(f[2]),) if int(o.header[0]) >= 20 and zone == Zone.HAND else ()
        return (kind, vid, int(f[3]), aux, int(f[0]), zone) + star
    if kind == TokenKind.CREATURE:
        return (kind, "P") if f[5] != 0 else (kind, "E", enemies.index(t) if t in enemies else -1, vid)
    if kind == TokenKind.POTION:
        return (kind, vid, int(f[0]))
    return (kind, vid, zone)


def cand_keys(o: Obs, loose: bool = False) -> list[tuple]:
    """Semantic key of each candidate; identical candidates (two identical cards) get a sequence number and are matched in order of appearance."""
    en = _enemies(o)
    keys, seen = [], {}
    for c in o.cand_ints:
        b = int(c[2])
        # for upgrade-type card selection, object B is the "upgraded copy" (zone 12), which sts2-sim does not provide (engine/Sts2SimServe/协议.md section 6); it does not distinguish candidates, so it is left out of the key
        if 0 <= b < len(o.tok_ints) and int(o.tok_ints[b, 2]) == Zone.UPGRADE_PREVIEW:
            b = -1
        k = (int(c[0]), int(c[3]), _tok_desc(o, int(c[1]), en, loose), _tok_desc(o, b, en, loose))
        n = seen.get(k, 0); seen[k] = n + 1
        keys.append(k + (n,))
    return keys


def cand_map(real: Obs, sim: Obs) -> tuple[list[int] | None, str]:
    """Real candidate index -> mirror candidate index, plus the mapping kind. If every real candidate's semantic key exists in the mirror, map by semantics;
    otherwise fall back to loose semantics (cards by ID + upgrade only); failing that, map by index when candidate count and action type sequence match ("by index"); otherwise return None."""
    ka, kb = cand_keys(real), cand_keys(sim)
    pos = {k: j for j, k in enumerate(kb)}
    if all(k in pos for k in ka):
        # the mirror may have extra candidates the real engine lacks (e.g. sts2-sim offers an extra "cancel" in some selections): map anyway if all real candidates are found, and note it
        return [pos[k] for k in ka], "semantic" if len(ka) == len(kb) else "mirror has extra candidates"
    la, lb = cand_keys(real, True), cand_keys(sim, True)
    lpos = {k: j for j, k in enumerate(lb)}
    if all(k in lpos for k in la):
        # second tier: cards matched by ID + upgrade only (the mirror's card lacks an aux ID, or cost modifiers lag), identical cards in order of appearance
        return [lpos[k] for k in la], "loose semantic"
    if len(ka) == len(kb) and np.array_equal(real.cand_ints[:, 0], sim.cand_ints[:, 0]):
        return list(range(len(ka))), "by index"
    return None, f"candidates differ: real {len(ka)} / mirror {len(kb)}"


# ---------- rollout actions and values (pluggable)

class Evaluator:
    """rollout(frames, leaf, keys) -> (action per frame, value per frame). Frames with leaf[i] true need a value, not an action; the others need an action, not a value.
    keys[i] is (world seed, rollout step): the stand-in uses it so a world draws the same random numbers under every candidate."""

    def rollout(self, frames: list[Obs], leaf: list[bool], keys: list[tuple]) -> tuple[list[int], list[float]]:
        raise NotImplementedError


class ModelEvaluator(Evaluator):
    """Policy-value network: acts with the top policy choice under policy_mode; leaves use the value head under value_mode (combat curriculum by default, same scale as terminal()).
    Rows in a batch may use different modes, so actions and values share one forward. strip_priv zeroes privileged features (the search uses public information only).
    Without infer it calls net(batch) as-is (live play's sim_search_backend passes a proxy that only supports net(batch));
    with a dict it uses sts2rl.infer.InferEngine (inference_mode + forward_infer, optional tf32 / bf16 / fp16, CPU int8 and thread count; keys in InferEngine); see make_evaluator."""

    def __init__(self, net, device="cpu", policy_mode: int = MODE_RUN, value_mode: int = MODE_COMBAT, strip_priv: bool = True,
                 infer: dict | None = None):
        import torch
        from sts2rl.features import Ragged, collate_ragged
        self.torch, self.Ragged, self.collate = torch, Ragged, collate_ragged
        self.net, self.device = net, device
        self.policy_mode, self.value_mode, self.strip_priv = policy_mode, value_mode, strip_priv
        self.engine = None
        if infer is not None:
            from sts2rl.infer import InferEngine
            self.engine = InferEngine(net, device, **infer)
        self.n_fwd = self.n_rows = 0
        self.t_fwd = 0.0

    def _ragged(self, frames: list[Obs], modes: list[int]):
        r = self.Ragged.from_obs(frames, np.array(modes))
        if self.strip_priv:
            r.tok_priv[:] = 0       # from_obs builds a copy; bitwise identical to applying _no_priv per frame before batching
        return r

    def _run(self, r):
        if self.engine is not None:
            lg, v = self.engine.run(r)
            return self.torch.from_numpy(lg), self.torch.from_numpy(v)
        with self.torch.no_grad():
            logits, values = self.net(self.collate(r).to(self.device))
        return logits.float().cpu(), values.float().cpu()

    def forward(self, frames: list[Obs], modes: list[int]):
        t0 = time.perf_counter()
        logits, values = self._run(self._ragged(frames, modes))
        self.n_fwd += 1; self.n_rows += len(frames); self.t_fwd += time.perf_counter() - t0
        return logits, values

    def policy(self, o: Obs, mode: int | None = None) -> np.ndarray:
        """For the root decision: policy probabilities on the real frame."""
        logits, _ = self.forward([o], [self.policy_mode if mode is None else mode])
        return self.torch.softmax(logits[0, : o.num_actions], -1).numpy()

    def rollout(self, frames, leaf, keys):
        if not frames:
            return [], []
        logits, values = self.forward(frames, [self.value_mode if l else self.policy_mode for l in leaf])
        acts = [0 if l else int(logits[i, : o.num_actions].argmax()) for i, (o, l) in enumerate(zip(frames, leaf))]
        return acts, [float(values[i]) for i in range(len(frames))]


class RemoteEvaluator(ModelEvaluator):
    """Like ModelEvaluator, but forward runs in a shared inference process (sts2rl.infer.serve, over Unix socket path): one model per machine,
    with frames from all search shards batched together there. With strip_priv, privileged features are not sent (the inference process fills zeros, equivalent to zeroing)."""

    def __init__(self, path: str, policy_mode: int = MODE_RUN, value_mode: int = MODE_COMBAT, strip_priv: bool = True):
        import torch
        from sts2rl.features import Ragged
        from sts2rl.infer import InferClient
        self.torch, self.Ragged = torch, Ragged
        self.net, self.device, self.engine = None, "remote", None
        self.policy_mode, self.value_mode, self.strip_priv = policy_mode, value_mode, strip_priv
        self.client = InferClient(path, with_priv=not strip_priv)
        self.n_fwd = self.n_rows = 0
        self.t_fwd = 0.0

    def _ragged(self, frames, modes):
        return self.Ragged.from_obs(frames, np.array(modes))

    def _run(self, r):
        lg, v = self.client.run(r)
        return self.torch.from_numpy(lg.copy()), self.torch.from_numpy(v.copy())


def make_evaluator(spec: str | None, net, device="cpu", policy_mode: int = MODE_RUN, value_mode: int = MODE_COMBAT,
                   strip_priv: bool = True) -> ModelEvaluator:
    """Select the inference path from a string (--ev of tools/pimc_infer.py):
      empty / "torch": the original net(batch) + no_grad;
      "fp32" / "tf32" / "bf16" / "fp16", optionally followed by ",int8", ",threads=N", ",nopack", ",fast", ",compile": InferEngine (e.g. "fp32,threads=4");
      "unix:PATH": shared inference process (RemoteEvaluator, net unused; start it with tools/pimc_infer.py serve).
    For search use fp32 (original path or "fp32"); bf16 and int8 deviate too much."""
    kw = dict(policy_mode=policy_mode, value_mode=value_mode, strip_priv=strip_priv)
    if not spec or spec == "torch":
        return ModelEvaluator(net, device, **kw)
    if spec.startswith("unix:"):
        return RemoteEvaluator(spec[5:], **kw)
    from sts2rl.infer import parse_spec
    return ModelEvaluator(net, device, infer=parse_spec(spec), **kw)


def _no_priv(o: Obs) -> Obs:
    if not o.tok_priv.any():
        return o
    import copy
    o = copy.copy(o)
    o.tok_priv = np.zeros_like(o.tok_priv)
    return o


class HeuristicEvaluator(Evaluator):
    """Stand-in (used before the observation port): picks a random playable card (no potions, no discarding potions), random pick or confirm on selection screens, ends turn only when nothing is playable;
    leaf value = -1 + 2.5 x (1 - enemy HP fraction) x player HP fraction, roughly within terminal()'s range. Randomness is determined by (world seed, step)."""

    def __init__(self, salt: int = 0):
        self.salt = salt
        self.n_fwd = self.n_rows = 0
        self.t_fwd = 0.0

    def rollout(self, frames, leaf, keys):
        acts, vals = [], []
        for o, l, key in zip(frames, leaf, keys):
            if l:
                acts.append(0)
                vals.append(-1.0 + 2.5 * (1.0 - enemy_left(o)) * (o.hp / max(1, o.max_hp)))
                continue
            rng = random.Random(hash((self.salt,) + tuple(key)))
            kinds = o.cand_ints[: o.num_actions, 0]
            good = [i for i, k in enumerate(kinds) if k in (ActionKind.PLAY_CARD, ActionKind.SELECT_CARD, ActionKind.CONFIRM_SELECTION)]
            end = [i for i, k in enumerate(kinds) if k == ActionKind.END_TURN]
            if good and (not end or rng.random() > 0.15):
                acts.append(rng.choice(good))
            elif end:
                acts.append(end[0])
            else:
                acts.append(0)
            vals.append(0.0)
        return acts, vals


# ---------- mirror and rollouts

ANCHOR = 0      # mirror slot 0: the current state or its latest savable ancestor (sts2-sim saves only at top-level combat decisions, not mid card selection)


def _is_select(o: Obs) -> bool:
    return int(o.header[1]) == 2       # DecisionKind.CARD_SELECT


class SimMirror:
    """Mirror of the real game: n sts2-sim processes take the same actions and each holds the same current state; during rollouts each process handles a share of the worlds.
    Every step saves the state into slot ANCHOR; when that is impossible on a selection screen, actions after the anchor are recorded in tape;
    load ANCHOR then replay tape to return to the current state (rollouts start from here, and the search uses it to restore afterwards)."""

    def __init__(self, n: int = 1, dll=None, log=None, vocab=None, tables=None):
        import subprocess
        self.clients = [SimClient(dll, log or subprocess.DEVNULL, vocab, tables) for _ in range(n)]
        self.frame: Obs | None = None
        self.tape: list[int] = []
        self.anchor_ok = False
        self.diverged = 0          # times the processes' frames differed from each other (should be 0)

    def _all(self, req: dict) -> Obs:
        for c in self.clients:
            c.send(req)
            c.send({"op": "save", "slot": ANCHOR})
        replies = [c.drain() for c in self.clients]
        raws = [r[0] for r in replies]
        for r in raws:
            if isinstance(r, EngineError):
                raise r
        if any(r != raws[0] for r in raws[1:]):
            self.diverged += 1
        self.frame = parse(raws[0])
        saved = [len(r) > 1 and not isinstance(r[1], EngineError) for r in replies]
        if all(saved):
            self.tape, self.anchor_ok = [], True
        elif req["op"] == "step" and self.anchor_ok and not any(saved):
            self.tape.append(int(req["action"]))
        else:
            self.anchor_ok = False     # stopped on a selection at combat start, or processes saved differently: no search in this stretch until the next successful save
        return self.frame

    def reset(self, save: dict, next_room_id: int, target, room: str, root_frame: bytes | None = None) -> Obs:
        self.tape, self.anchor_ok = [], False
        return self._all(transplant_req(save, next_room_id, target, room, root_frame))

    def step(self, action: int) -> Obs:
        return self._all({"op": "step", "action": int(action)})

    def root_ops(self) -> list[dict]:
        """Request sequence that returns to the current state."""
        return [{"op": "load", "slot": ANCHOR}] + [{"op": "step", "action": a} for a in self.tape]

    def close(self) -> None:
        for c in self.clients:
            c.close()


@dataclass
class _World:
    cand: int               # real candidate index
    seed: int
    proc: int
    slot: int
    pending: int | None = None     # mirror candidate index to take next
    restore: list = field(default_factory=list)    # requests that rebuild this world: load its own slot, or return to root + reseed
    tape: list = field(default_factory=list)       # actions taken since restore (accumulates when saving is impossible mid selection)
    steps: int = -1         # rollout steps after the candidate (0 right after taking it)
    left: float = 1.0
    frame: Obs | None = None
    score: float | None = None
    error: str | None = None


@dataclass
class SearchInfo:
    searched: bool = False
    best: int = -1
    greedy: int = -1
    changed: bool = False
    rollouts: int = 0
    errors: int = 0
    restore_bad: int = 0
    sim_ops: int = 0
    sim_s: float = 0.0
    net_s: float = 0.0
    total_s: float = 0.0
    diff: dict = field(default_factory=dict)      # candidate -> (mean difference, standard error, pair count)
    err_text: str | None = None


def run_worlds(mirror: SimMirror, ev: Evaluator, worlds: list[_World], cmap: list[int], P: PimcParams, root: Obs, info: SearchInfo) -> None:
    """Roll out a batch of worlds on the mirror, writing each world's score to world.score (errors go to error and are excluded); all processes return to the root before returning.
    Worlds advance in lockstep: each round every living world takes one step, and the frames are batched for ev. Worlds on one process take turns:
    before switching to a world, rebuild it from its restore + tape, and save to its slot afterwards (if saving fails mid selection, record in tape and replay next time).
    All requests to a process are written first and then read back in order, so processes compute concurrently."""
    stage = int(root.header[23])
    left0 = enemy_left(root)
    base = mirror.root_ops()
    by: dict[int, list[_World]] = {}
    for w in worlds:
        w.left, w.pending = left0, int(cmap[w.cand])
        w.restore = base + [{"op": "reseed", "seed": w.seed & 0xFFFFFFFF}]
        by.setdefault(w.proc, []).append(w)
    live: dict[int, _World | None] = {j: None for j in by}
    single = {j: len(ws) == 1 for j, ws in by.items()}

    def flush(plan: dict[int, list]) -> None:
        """plan[process] = (world, kind, request) sent in order: kind r = rebuild (reply ignored), s = this round's step (reply is the new frame), v = save."""
        t0 = time.perf_counter()
        for j, ops in plan.items():
            for _, _, req in ops:
                mirror.clients[j].send(req)
        for j, ops in plan.items():
            replies = mirror.clients[j].drain()
            info.sim_ops += len(ops)
            for (w, kind, req), r in zip(ops, replies):
                if w.error is not None:
                    continue
                if kind == "v":
                    if not isinstance(r, EngineError):
                        w.restore, w.tape = [{"op": "load", "slot": w.slot}], []
                    continue        # cannot save (mid selection): restore + tape still rebuilds it; replay when switching back
                if isinstance(r, EngineError):
                    w.error = f"{req['op']}：{str(r)[:200]}"
                    continue
                if kind == "s":
                    w.frame = parse(r)
                    w.tape.append(w.pending)
                    w.pending = None
                    w.steps += 1
        info.sim_s += time.perf_counter() - t0

    info.rollouts += len(worlds)
    while True:
        # decide the next step for worlds that got a new frame: score finished ones, value leaves, act on the rest
        ask = []
        for w in worlds:
            if w.error is not None or w.score is not None or w.pending is not None:
                continue
            o = w.frame
            if combat_over(o):
                w.score = terminal(outcome(o, w.left))
            elif w.steps > P.max_steps:
                w.score = terminal({"win": False, "stage": stage})
            else:
                w.left = enemy_left(o)
                ask.append(w)
        if ask:
            leaf = [bool(P.leaf) and w.steps >= P.leaf for w in ask]
            t0 = time.perf_counter()
            acts, vals = ev.rollout([w.frame for w in ask], leaf, [(w.seed, w.steps) for w in ask])
            info.net_s += time.perf_counter() - t0
            for w, l, a, v in zip(ask, leaf, acts, vals):
                if l:
                    w.score = v
                else:
                    w.pending = int(a)
        plan: dict[int, list] = {}
        for j, ws in by.items():
            todo = [w for w in ws if w.error is None and w.score is None and w.pending is not None]
            todo.sort(key=lambda w: w is not live[j])          # the world already loaded on the process goes first, saving a rebuild
            for w in todo:
                ops = plan.setdefault(j, [])
                if live[j] is not w:
                    # rebuild replies are ignored, so ask the service not to encode observations (encoding a frame costs about 4x a step)
                    ops += [(w, "r", dict(q, obs=False)) for q in w.restore] + [(w, "r", {"op": "step", "action": a, "obs": False}) for a in w.tape]
                ops.append((w, "s", {"op": "step", "action": w.pending}))
                if not single[j]:
                    ops.append((w, "v", {"op": "save", "slot": w.slot}))
                live[j] = w
        if not plan:
            break
        flush(plan)

    # restore: every process returns to the root, and the returned frame is checked against the root state
    for c in mirror.clients:
        for i, q in enumerate(base):
            c.send(q if i == len(base) - 1 else dict(q, obs=False))     # only the last request needs a frame (to check the restore)
    for c in mirror.clients:
        r = c.drain()[-1]
        info.sim_ops += len(base)
        if isinstance(r, EngineError) or compare(root, parse(r)) is not None:
            info.restore_bad += 1


def pimc_decide(mirror: SimMirror, ev: Evaluator, real: Obs, p: np.ndarray, cmap: list[int], P: PimcParams,
                seed_base: int, dec_idx: int) -> SearchInfo:
    """Re-select one decision (p = network probabilities on real frame real; cmap = real candidate -> mirror candidate). Returns SearchInfo, with best the final real candidate index.
    When below the threshold or with one candidate, searched is false and best is the greedy choice."""
    t_all = time.perf_counter()
    info = SearchInfo()
    order = np.argsort(-p)
    act = int(order[0])
    info.greedy = info.best = act
    if real.num_actions <= 1 or p[act] >= P.tau:
        return info
    cands = [int(c) for c in order[: P.k] if p[c] >= P.pmin] or [act]
    if len(cands) <= 1:
        return info
    if not mirror.anchor_ok:
        info.err_text = "mirror has no usable anchor (stopped on a selection at combat start, or save failed)"
        return info
    info.searched = True
    root = mirror.frame
    sc: dict[int, dict[int, float]] = {c: {} for c in cands}       # candidate -> {world seed: score}; all candidates share the same seeds
    alive, n_new, used = list(cands), P.sims0, 0
    n_proc = len(mirror.clients)
    for _ in range(P.rounds):
        seeds = [seed_base + 7919 * (dec_idx + 1) + used + j for j in range(n_new)]
        used += n_new
        worlds = []
        for i, (c, s) in enumerate((c, s) for c in alive for s in seeds):
            worlds.append(_World(cand=c, seed=s, proc=i % n_proc, slot=1 + i // n_proc))
        run_worlds(mirror, ev, worlds, cmap, P, root, info)
        for w in worlds:
            if w.error is not None:
                info.errors += 1
                info.err_text = info.err_text or w.error
                continue
            sc[w.cand][w.seed] = w.score
        if len(alive) <= 2:
            continue
        # successive halving; the greedy choice is always kept (it is the pairing baseline at the end)
        mean = lambda c: sum(sc[c].values()) / len(sc[c]) if sc[c] else -9.0
        rest = sorted((c for c in alive if c != act), key=lambda c: (-mean(c), -p[c]))
        alive = [act] + rest[: max(1, math.ceil(len(alive) / 2) - 1)]
        n_new *= 2
    best, best_m = act, 0.0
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
        info.diff[c] = (round(m, 4), round(se, 4), len(d))
        if m > best_m and m > P.z * se:
            best, best_m = c, m
    info.best, info.changed = best, best != act
    info.total_s = time.perf_counter() - t_all
    return info


def cand_diff(real: Obs, sim: Obs, vocab: list[str] | None = None) -> dict:
    """Semantic key differences between the two sides (diagnostics): keys only in real, only in mirror, with record vocab IDs replaced by names."""
    def name(k):
        def d(t):
            return [vocab[x] if vocab and isinstance(x, int) and j == 1 and 0 <= x < len(vocab) else x for j, x in enumerate(t)]
        return [k[0], d(k[2]), d(k[3])]
    ka, kb = cand_keys(real), cand_keys(sim)
    return {"real_only": [name(k) for k in ka if k not in kb][:6], "sim_only": [name(k) for k in kb if k not in ka][:6]}
