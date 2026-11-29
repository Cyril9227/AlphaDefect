"""Actor process: manages a set of engine processes, runs batched inference with a local policy copy, and sends complete game trajectories to the learner.

Two game types:
- Combat curriculum (mode 0): starts a single fight by curriculum progress; terminal reward = win/loss + HP change − potions used, plus boss_win_bonus for winning a Boss slot.
- Full run (mode 1): A10 Defect from Neow to victory or death; +floor_reward per new floor, +act1/act2_boss_reward for beating the act 1/2 Bosses,
  +victory_reward on winning; changes of the HP potential (hp_potential, each HP point worth more at low HP) are credited to the step causing them (HP is 0 at death,
  so the run total is about a fixed −run_hp_shaping; it only moves "losing HP is bad, healing is good" to the step where it happens);
  at the end of non-Boss fights subtract combat_dmg_coef x net HP lost / max HP at fight start, and run_potion_coef per potion used in non-Boss fights;
  changes of the relic potential (relic_coef each) and the deck potential's rare cards (rare_coef each) are credited to the step gaining (losing) them;
  with deck_shaping > 0, the change in deck score between consecutive out-of-combat decisions within an act x deck_shaping is credited to the earlier decision (currently off).
In each actor the first round(envs x run_fraction) engines always play full runs; the rest play the combat curriculum.
Full-run engines attach player snapshots (at route choice) and combat info (at fight start), saved into SnapshotPools so the curriculum can practise Bosses and act 2 on real decks.
Results of real-snapshot Boss practice are sent to the learner along with the state view at snapshot time, to train the deck-scoring head.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import queue
import time
import traceback
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sts2env import EngineError, VecEnv
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone

from .catalog import Catalog
from .config import deck_size_ref
from .curriculum import CombatCurriculum, CurriculumConfig, SnapshotPools
from .features import Ragged, collate_ragged, deck_view
from .model import CO_POT_SLOTS, CombatOutcomeHeads, PolicyValueNet, held_potion_ids, load_state, use_tf32
from .grpo import MODE_COMBAT, BossRolloutGroup
from .optimization import actor_random_seed
from .replay import describe
from .room_log import RoomLog
from .solver_pool import SolverPool
from . import winprob_online
from .value_probe import ActorProbe, reward_event

MODE_RUN = 1


class Trajectory:
    __slots__ = ("mode", "obs", "actions", "logp", "logp_mu", "values", "rewards", "version", "vers", "hp_start", "max_hp", "potions", "spec", "floor", "act", "t0",
                 "snap", "snap_n", "view", "label_view", "phi", "phi_prev", "shaped", "hp_last", "hp_shaped", "choices", "pot_held", "pot_pending", "pot_wasted", "deck_phi", "deck_shaped",
                 "room", "cb_hp", "cb_max", "dmg_shaped", "pot_cost", "skip_cost", "relic_phi", "relic_shaped", "cb_key", "cb_floor", "bosses",
                 "elite_fights", "elite_pots", "boss_pots", "ancient", "cards", "req", "cb_log", "forced", "anc", "seg0", "stage2",
                 "wp_last", "wp_shaped", "wp_rows", "wp_deck", "wp_up", "wp_key",
                 "pg_last", "pg_shaped", "bv_last", "bv_shaped", "pq_v", "pq_entry", "tape", "cx_key", "probe", "gid", "sig", "ms_full",
                 "co_real", "cb_first", "co_pred", "seg_fill", "det", "srch_ctx", "srch_b3", "fight0", "nv",
                 "grpo_group", "grpo_policy_as_run")

    def __init__(self, mode: int, version: int, spec: dict):
        self.mode, self.version, self.spec = mode, version, spec
        self.grpo_group = None
        self.grpo_policy_as_run = False
        self.req = None     # this game's reset request (logged to stuck.jsonl when stuck, for reproduction by replay)
        self.cb_log = None  # full run: the fight-start half of the room-outcome record when this fight is sampled for logging (room_log.py)
        self.obs, self.actions, self.logp, self.values, self.rewards = [], [], [], [], []
        self.logp_mu = []   # log prob of each actually taken action (incl. forced exploration, explore_logmu); logp is the policy's own prob, used only for KL
        self.forced = []    # whether each step was changed by forced exploration (explore_probs): these steps are off-policy and handled specially by the learner
        self.nv = []        # luck correction (config.luck_cv): next-step value V̄ "under average luck" after this step, nan if not computed; replaces the real next value when the learner computes δ
        self.det = []       # whether each step was a deterministic deployed action (search_collect_rooms fights: argmax when confident, search when hesitant; excluded from the policy gradient)
        self.srch_ctx = None    # search_collect: context of the current fight (act 3 first Boss, start floor), needed for full-run search path rewards
        self.srch_b3 = 0        # search_collect: number of act 3 Boss fights started this game
        self.anc = []       # whether each step is an Ancient three-choice screen (stats only, decision record 202)
        self.vers = []      # weight version actually used at each step: long games span several versions, so the learner judges staleness per step
        self.tape = None    # full runs sampled for replay saving: replay.describe per step (config.run_replay_frac, decision record 236)
        self.probe = None   # run id and segment boundaries for read-only value diagnostics; never used for actions or targets
        self.cx_key = None  # combat-directed exploration (decision record 238): (floor, fight index, turn) of the last draw; one draw per turn
        self.wp_last = None     # win-prob potential (decision record 189): previous step's Φ; wp_shaped is this game's total shaping
        self.wp_shaped = 0.0
        self.wp_rows = {}       # win-prob model training samples: {floor: [(numeric features, bags), ...]}, at most wp_per_floor steps per floor (reservoir sampling)
        self.wp_deck, self.wp_up = [], 0    # latest out-of-combat deck and upgrade count (carried into combat)
        self.wp_key = None      # last potential checkpoint (winprob_online.checkpoint)
        self.pg_last = None     # progress potential (decision record 191): last potential and this game's total shaping
        self.pg_shaped = 0.0
        self.gid = os.urandom(8).hex()     # game id: lets the learner join segments of the same full run (cross-segment out-of-combat advantages, decision record 255)
        self.ms_full = 0.0  # milestone reward phase-out (decision record 271): milestone total this game would earn at the original coefficients (floors, act Bosses); the removed part is paid back on victory
        self.sig = []       # same-seed group collection (decision record 267): frame signature (frame_sig) at out-of-combat decision frames, 0 elsewhere; lets the learner find group games reaching the same state
        self.bv_last = None     # build-value potential (decision record 252): potential at the previous out-of-combat decision and this game's total shaping
        self.bv_shaped = 0.0
        self.pq_v = None        # learning-potential selection (decision record 226): value estimate of the practice snapshot when it entered the pool
        self.pq_entry = None    # full run, step where act 3's first Boss starts: the pool entry to update once the value is computed
        self.stage2 = None  # chain practice (spec with next_encounter): first step index after the second fight starts, None if not reached
        self.seg0 = 0       # full-run segment submission (run_segment_steps): the unsent part starts here; lists still hold the whole run, indices unchanged
        self.hp_start = self.max_hp = None
        self.potions = 0
        self.floor = self.act = 0
        self.t0 = time.time()
        self.snap = None    # full run: player snapshot from the latest route choice
        self.snap_n = -10   # step count when the snapshot was taken (only fights starting right after route choice enter the practice pool, decision record 206)
        self.view = None    # and the state view at that moment
        self.label_view = None   # combat curriculum: state view at snapshot time for real-snapshot Boss practice (the result is its scoring label)
        self.phi = []       # full run: deck score per step (nan for in-combat steps)
        self.phi_prev = None     # (step index, act, score) of the previous out-of-combat decision
        self.shaped = 0.0   # total reward from deck scoring
        self.hp_last = None       # full run: previous step's HP potential (hp_potential)
        self.hp_shaped = 0.0     # total HP shaping reward
        self.choices = Counter()  # full run: what out-of-combat decisions chose (choice_key)
        self.pot_held = None      # full run: potions held at the previous step
        self.pot_pending = []     # steps (indices) where a potion was discarded and not yet replaced
        self.pot_wasted = 0       # potions wasted (penalized)
        self.deck_phi = None      # full run: deck potential at the previous out-of-combat decision (deck_potential)
        self.deck_shaped = 0.0    # total deck size / upgrade shaping reward
        self.room = None          # full run: room type of the current fight (Monster, Elite, Boss), None out of combat
        self.fight0 = 0           # full run: step count when the current fight started (for the single-fight step cap max_steps_fight)
        self.cb_hp = self.cb_max = 0   # full run: HP and max HP when the current fight started
        self.dmg_shaped = 0.0     # total non-Boss HP-loss penalty
        self.pot_cost = 0.0       # total non-Boss potion penalty
        self.skip_cost = 0.0      # total penalty for giving up free relics and gold (decision record 160)
        self.elite_fights = 0     # full run: elite fights played
        self.elite_pots = 0       # full run: potions used in elite fights
        self.boss_pots = []       # full run: (act, potions held) at the start of each Boss fight
        self.ancient = {}           # Ancient three-choice relics: {(floor, offered relics): (act, chosen relic or None)}
        self.cards = {}             # card rewards: {(floor, offered cards): (act, chosen card or None)}, as eval's card_offer
        self.relic_phi = None     # full run: previous step's relic potential
        self.relic_shaped = 0.0   # total relic shaping reward
        self.cb_key = None        # full run: latest fight ("act:room type:encounter", act from 0) and its floor, used for death cause
        self.cb_floor = -1
        self.bosses = []          # full run: each Boss fought ["act:encounter", won]; the one in progress when stuck is excluded
        # Skipping sure-win fights (config.skip_easy, reports/跳过稳赢战斗方案.md)
        self.co_real = False      # this game is played fully for real (chosen at start with prob skip_real_runs); no fights skipped
        self.cb_first = False     # full run: the next inference frame is the first frame of a fight
        self.co_pred = None       # full run: prediction at fight start for an eligible fight played for real (or in a fully real game), for calibration residuals afterwards
        self.seg_fill = 0         # full-run segments: step-equivalents of skipped fights in this segment (filled with the average steps of such fights, keeping segment length unchanged)


_STOP = None


def run_actor(rank: int, cfg, weights_path: str, out_queue, stop_event, resumed_version: int | None = None) -> None:
    global _STOP
    _STOP = stop_event
    # The actor (and threads and engine children created later; nice is inherited per thread) lets the learner have CPU priority:
    # on the 4090 machine with CPU saturated by 256 engines, a learner step went from 3.05 s to 2.89 s, +6.5% training throughput (measured 2026-10-26)
    if cfg.actor_nice and hasattr(os, "nice"):
        try:
            os.nice(cfg.actor_nice)
        except OSError:
            pass
    try:
        _actor_loop(rank, cfg, weights_path, out_queue, stop_event, resumed_version)
    except Exception:
        out_queue.put(("error", rank, traceback.format_exc()))
    finally:
        # Do not wait for the queue to flush on exit: the learner may be gone and waiting would hang this process forever
        out_queue.cancel_join_thread()


def card_offer(o, a: int, vocab: list[str]) -> tuple[tuple[str, ...], str | None]:
    """Card reward screen (recorded in eval and, since 2026-10-29, training full runs): offered cards (vocab names without CARD. prefix, in candidate order) and the chosen card (None for skip or other options)."""
    names, picked = [], None
    for k in range(o.num_actions):
        if int(o.cand_ints[k][0]) == ActionKind.PICK_CARD_REWARD:
            n = cand_name(o, k, vocab).removeprefix("CARD.")
            names.append(n)
            if k == a:
                picked = n
    return tuple(names), picked


def ancient_offer(o, a: int, vocab: list[str]) -> tuple[tuple[str, ...], str | None] | None:
    """Ancient three-choice relics (recorded since 2026-10-27): when at least two event options each carry a relic, returns (those relics without RELIC. prefix in candidate order,
    the chosen one, or None if an option without a relic was taken); None if not such a screen. Neow and each act's opening Ancient use this screen."""
    if o.decision != DecisionKind.EVENT:
        return None
    rel = {}
    for k in range(o.num_actions):
        if int(o.cand_ints[k][0]) == ActionKind.EVENT_OPTION and int(o.cand_ints[k][1]) >= 0:
            r = int(o.tok_ints[int(o.cand_ints[k][1]), 4])
            if 0 < r < len(vocab):
                rel[k] = vocab[r].removeprefix("RELIC.")
    if len(rel) < 2:
        return None
    return tuple(rel.values()), rel.get(a)


def ancient_rows(obs, modes, vocab: list[str]) -> np.ndarray:
    """The Ancient screen is an observation property: record it regardless of whether forced exploration is off, expired, or has no Ancient probability configured."""
    return np.array([mode == MODE_RUN and is_macro(o) and ancient_offer(o, 0, vocab) is not None
                     for o, mode in zip(obs, modes)], dtype=bool)


EXPLORE_KINDS = {DecisionKind.CARD_REWARD: "card_reward", DecisionKind.SHOP: "shop", DecisionKind.REST_SITE: "rest",
                 DecisionKind.EVENT: "event", DecisionKind.CARD_SELECT: "card_select", DecisionKind.MAP: "map"}


def explore_spec(o, vocab: list[str], probs: dict, temper: dict | None = None) -> tuple | None:
    """Forced-exploration rule for this screen: (category, swap prob, mask of relic-carrying options for Ancient choices or None, temperature-swap params (T, ε) or None); None if no swap can happen.
    Ancient three-choice (ancient_offer) swaps only among other relic-carrying options; other categories among all legal options except the sampled action.
    If temper (config.explore_temper, decision record 202) includes the category, the replacement is drawn from swap_dist, otherwise uniformly."""
    if o.num_actions < 2:
        return None
    if ancient_offer(o, 0, vocab) is not None:
        kind = "ancient"
        rel = np.array([int(o.cand_ints[k][0]) == ActionKind.EVENT_OPTION and int(o.cand_ints[k][1]) >= 0
                        and 0 < int(o.tok_ints[int(o.cand_ints[k][1]), 4]) < len(vocab) for k in range(o.num_actions)])
    else:
        kind, rel = EXPLORE_KINDS.get(o.decision), None
    p = probs.get(kind, 0.0) if kind else 0.0
    tp = (temper or {}).get(kind)
    return (kind, p, rel, None if tp is None else (float(tp[0]), float(tp[1]))) if p > 0 else None


def swap_dist(pi: np.ndarray, pool: list[int], tp: tuple[float, float]) -> np.ndarray:
    """Temperature swap (decision record 202): draw prob over replacement pool = (1 − ε)·π^(1/T) normalized + ε / |pool|. Falls back to uniform if π is all 0 on pool."""
    t, eps = tp
    w = np.power(np.maximum(pi[pool], 0.0), 1.0 / t)
    s = w.sum()
    base = w / s if s > 0 else np.full(len(pool), 1.0 / len(pool))
    return (1 - eps) * base + eps / len(pool)


def explore_choice(o, a: int, vocab: list[str], probs: dict, rng, spec=None, pi: np.ndarray | None = None) -> tuple[str, int] | None:
    """Forced exploration (config.explore_probs): returns (category, swapped action) if this step is swapped, else None. spec is explore_spec's result (computed if not given,
    in which case no temperature swap). Temperature-swap categories need pi (policy probs over all legal actions, the same as used by explore_logmu)."""
    spec = spec if spec is not None else explore_spec(o, vocab, probs)
    if spec is None:
        return None
    kind, p, rel, tp = spec
    pool = [k for k in range(o.num_actions) if k != a and (rel is None or rel[k])]
    if not pool or rng.random() >= p:
        return None
    if tp is None:
        return kind, int(pool[int(rng.integers(len(pool)))])
    return kind, int(pool[int(rng.choice(len(pool), p=swap_dist(np.asarray(pi, np.float64), pool, tp)))])


def explore_logmu(pi: np.ndarray, b: int, spec) -> float:
    """Log of the probability that action b is actually chosen under forced exploration (behaviour distribution μ, decision record 197). pi is the policy over all legal actions.
    After sampling a, with prob p swap to one drawn from pool(a) by q_a: μ(b) = Σ_a π(a)·[(1−p)·1(b = a) + p·q_a(b)].
    Uniform swap q_a = 1 / |pool(a)|: for ordinary categories pool(a) is all options except a, μ(b) = (1−p)π(b) + p(1−π(b))/(n−1); for Ancient choices pool(a) is the other relic options.
    Temperature swap (decision record 202): q_a = swap_dist(π, pool(a)), summed over each a (out-of-combat screens have few options, so n² cost is negligible)."""
    _, p, rel, tp = spec
    n = len(pi)
    if tp is not None:
        mu = 0.0
        for a in range(n):
            pool = [k for k in range(n) if k != a and (rel is None or rel[k])]
            if not pool:
                mu += pi[a] * (a == b)
                continue
            mu += pi[a] * (1 - p) * (a == b)
            if b in pool:
                mu += pi[a] * p * swap_dist(pi, pool, tp)[pool.index(b)]
    elif rel is None:
        mu = (1 - p) * pi[b] + p * (1 - pi[b]) / (n - 1)
    else:
        size = rel.sum() - rel.astype(np.int64)         # number of swap options when a is sampled
        share = np.where(size > 0, pi / np.maximum(size, 1), 0.0)
        stay = np.where(size > 0, 1 - p, 1.0)            # nothing to swap to (should not happen): keep as is
        mu = stay[b] * pi[b] + (p * (share.sum() - share[b]) if rel[b] else 0.0)
    return float(np.log(max(mu, 1e-12)))


def combat_explore_spec(o, t: "Trajectory", vocab: list[str], table: dict, room: str | None, gate: dict) -> tuple | None:
    """Combat-directed exploration (config.combat_explore, decision record 238) rule for this step: (listed card names, their play candidates, their raise probs); None if no draw.
    Listed cards take prob table[card][room], only cards with a single play candidate (targeted cards and duplicates in hand excluded). The first time listed cards are playable this turn, record
    t.cx_key (floor, fight index header[23], turn), so later decisions this turn do not draw; when gated (ending the turn now is expected to lose >= loss_frac of current HP, or all enemies can be killed this turn)
    the turn also counts as drawn with no change, returning None."""
    if not table or room is None or not o.in_combat or o.decision != DecisionKind.COMBAT:
        return None
    g = np.flatnonzero(o.tok_ints[:, 0] == TokenKind.GLOBAL)
    key = (int(o.floor), int(o.header[23]), int(o.tok_feats[g[0], 9]) if len(g) else -1)     # turn number is global-record feature 9 (g[7] in replays)
    if t.cx_key == key:
        return None
    cand: dict[str, list[int]] = {}
    for k in range(o.num_actions):
        if int(o.cand_ints[k, 0]) != ActionKind.PLAY_CARD:
            continue
        tok = int(o.cand_ints[k, 1])
        vid = int(o.tok_ints[tok, 1]) if tok >= 0 else 0
        name = vocab[vid] if 0 < vid < len(vocab) else None
        if name is not None and float((table.get(name) or {}).get(room, 0.0)) > 0:
            cand.setdefault(name, []).append(k)
    picks = [(n, ks[0]) for n, ks in cand.items() if len(ks) == 1]
    if not picks:
        return None
    t.cx_key = key
    kind, tf = o.tok_ints[:, 0], o.tok_feats
    cre = np.flatnonzero(kind == TokenKind.CREATURE)
    me = [j for j in cre if tf[j, 5]]
    if me and gate.get("loss_frac") is not None and tf[me[0], 17] >= float(gate["loss_frac"]) * tf[me[0], 0]:
        return None
    foes = [j for j in cre if int(o.tok_ints[j, 2]) == Zone.ENEMY and tf[j, 3]]
    if gate.get("kill") and foes and all(tf[j, 19] >= 1 for j in foes):
        return None
    names = [n for n, _ in picks]
    return names, np.array([k for _, k in picks], np.int64), np.array([float(table[n][room]) for n in names], np.float64)


def combat_explore_q(ps: np.ndarray) -> tuple[np.ndarray, float]:
    """Raise draw: each card independently raises with prob ps[i]; if any raise, pick uniformly among them. Returns (q: prob of ending up on each card, q_any: prob that any raise).
    Enumerate raise sets S: q_c = Σ_{S∋c} Π_{i∈S} p_i · Π_{i∉S} (1 − p_i) / |S|. Only a few listed cards, so 2^n is negligible."""
    n = len(ps)
    q = np.zeros(n)
    for m in range(1, 1 << n):
        s = [i for i in range(n) if m >> i & 1]
        w = float(np.prod([ps[i] if m >> i & 1 else 1 - ps[i] for i in range(n)]))
        q[s] += w / len(s)
    return q, float(1 - np.prod(1 - ps))


def combat_explore_choice(a: int, spec, rng) -> tuple[str, int] | None:
    """Combat-directed exploration: returns (card name, swapped action) when swapping, else None. No swap (and no draw) if the sampled a is already a listed card."""
    names, ks, ps = spec
    if a in ks:
        return None
    up = np.flatnonzero(rng.random(len(ps)) < ps)
    if not len(up):
        return None
    j = int(up[int(rng.integers(len(up)))])
    return names[j], int(ks[j])


def combat_explore_logmu(pi: np.ndarray, b: int, spec) -> float:
    """Log of behaviour prob μ of action b under combat-directed exploration. π(P) = summed policy prob of listed candidates; q, q_any as in combat_explore_q:
    if b is in P, μ(b) = π(b) + (1 − π(P))·q_b, else μ(b) = π(b)·(1 − q_any)."""
    _, ks, ps = spec
    q, q_any = combat_explore_q(ps)
    pp = float(pi[ks].sum())
    hit = np.flatnonzero(ks == b)
    mu = pi[b] + (1 - pp) * q[hit[0]] if len(hit) else pi[b] * (1 - q_any)
    return float(np.log(max(mu, 1e-12)))


def offer_counts(offers: dict) -> dict[str, list[int]]:
    """A game's three-choice log -> {name: [offers in acts 1/2/3, picks in acts 1/2/3]}; "_SCREEN" records screens per act and times nothing was chosen.
    offers is keyed by (floor, offered items); leaving and returning to the same screen counts only the last choice. Used for both card rewards (eval's cards) and Ancient relics."""
    out: dict[str, list[int]] = {}
    for (_, names), (act, picked) in offers.items():
        if not names:
            continue
        act = min(max(act, 0), 2)
        scr = out.setdefault("_SCREEN", [0] * 6)
        scr[act] += 1
        scr[3 + act] += picked is None
        for n in names:
            out.setdefault(n, [0] * 6)[act] += 1
        if picked is not None:
            out[picked][3 + act] += 1
    return out


def merge_counts(items) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for c in items:
        for n, v in (c or {}).items():
            acc = out.setdefault(n, [0] * len(v))
            for j, x in enumerate(v):
                acc[j] += x
    return out


def frame_sig(o) -> int:
    """Frame signature (decision record 267): 64-bit digest of the record, record-feature and candidate tables. The engine is deterministic, so the same state reached by the same seed and actions has the same signature;
    the header is excluded (items 12 and 14 accumulate per process). 0 is reserved for "no signature"."""
    h = hashlib.blake2b(digest_size=8)
    for a in (o.tok_ints, o.tok_feats, o.cand_ints):
        h.update(np.ascontiguousarray(a).tobytes())
    return int.from_bytes(h.digest(), "little", signed=True) or 1


def is_macro(o) -> bool:
    """Out-of-combat decisions in a full run: route, card pick, event, shop, rest site, etc."""
    return not o.in_combat and o.decision not in (DecisionKind.COMBAT, DecisionKind.GAME_OVER, DecisionKind.STUCK)


def policy_input_mode(t: Trajectory, o) -> int:
    """Use full-run policy features for grouped combat when configured."""
    return MODE_RUN if t.grpo_policy_as_run and o.in_combat else t.mode


# Deck-size bin upper bounds: <=15, 16-20, 21-25, 26-30, 31-35, >=36 (used by Boss practice win rates and eval node distributions)
DECK_BINS = (15, 20, 25, 30, 35)


def deck_bin(n: int) -> int:
    return int(np.searchsorted(DECK_BINS, n, side="left"))


def potions_held(o) -> int:
    return int(((o.tok_ints[:, 0] == TokenKind.POTION) & (o.tok_ints[:, 2] == Zone.ALLY)).sum())


def settle_discards(cfg, t: "Trajectory", o, scene_over: bool) -> None:
    """Wasted-potion penalty: a discard is cancelled once the potion count rises again (a new potion is gained); any not cancelled when leaving the scene (next route decision or game end)
    costs −potion_discard_penalty per potion at the discarding step."""
    h = potions_held(o)
    if t.pot_held is not None and h > t.pot_held:
        del t.pot_pending[:h - t.pot_held]
    t.pot_held = h
    if scene_over and t.pot_pending:
        for k in t.pot_pending:
            t.rewards[k] -= cfg.potion_discard_penalty
            reward_event(t, "potion_discard", -cfg.potion_discard_penalty, k)
        t.pot_wasted += len(t.pot_pending)
        t.pot_pending.clear()


def hp_potential(cfg, hp: float, max_hp: float, max_hp0: float) -> float:
    """HP potential = run_hp_shaping x (current max HP / starting max HP) x V(HP fraction), V(x) = x + hp_concavity x x(1 − x).
    V(0) = 0, V(1) = 1, slope falls from 1 + k at empty to 1 − k at full: the same 1 HP healed is worth more the lower the HP; likewise for HP lost."""
    x = min(1.0, max(0.0, hp / max(1.0, max_hp)))
    return cfg.run_hp_shaping * max_hp / max_hp0 * (x + cfg.hp_concavity * x * (1.0 - x))


def relics_held(o) -> int:
    return int(((o.tok_ints[:, 0] == TokenKind.RELIC) & (o.tok_ints[:, 2] == Zone.ALLY)).sum())


_RARE = None


def rare_mask() -> np.ndarray:
    """Vocab id -> whether rare (gold cards: catalog rarity Rare, including colorless rares)."""
    global _RARE
    if _RARE is None:
        cat = Catalog()
        rare = {e["key"] for e in cat.of("CARD") if e.get("rarity") == "Rare"}
        _RARE = np.array([k in rare for k in cat.vocab], bool)
    return _RARE


def deck_potential(cfg, o) -> float:
    """Deck potential: penalty for cards above the current floor's cap, bonus for upgraded and rare cards (only computed out of combat: the deck zone is only output out of combat)."""
    g = o.tok_ints[:, 0] == TokenKind.GLOBAL
    size = float(o.tok_feats[g, 12][0]) if g.any() else 0.0
    ref = deck_size_ref(cfg.character)
    limit = ref[min(int(o.floor), len(ref) - 1)] + cfg.deck_size_margin
    deck = (o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] == Zone.DECK)
    upgraded = int((o.tok_feats[deck, 3] > 0).sum())
    ids, mask = o.tok_ints[deck, 1], rare_mask()
    rare = int(mask[ids[(ids >= 0) & (ids < len(mask))]].sum())
    return -cfg.deck_over_coef * max(0.0, size - limit) + cfg.upgrade_coef * upgraded + cfg.rare_coef * rare


def choice_key(o, a: int, vocab: list[str]) -> str:
    """Classify an out-of-combat choice as "decision:action:object category", e.g. REST_SITE:REST_OPTION:REST:HEAL, CARD_REWARD:CARD_REWARD_ALT:ALT:SKIP,
    MAP:MAP_MOVE:MAPNODE:Elite; cards, relics, potions and event options keep only the category (CARD, RELIC, POTION, EVENTOPT), not the specific item."""
    name = cand_name(o, a, vocab)
    if name.startswith("EVENTOPT:"):
        name = "EVENTOPT"
    elif "." in name and ":" not in name:
        name = name.split(".")[0]
    return f"{o.decision.name}:{ActionKind(int(o.cand_ints[a][0])).name}:{name}"


# Relics with no downside (decision records 160, 162): list in engine/catalog/no_downside_relics.txt (the engine reads it too and auto-takes these relics on reward screens and chests),
# 91 relics: the 93 relics that reward screens and chests can give Defect, minus the two with trade-offs (Prayer Beads bracelet, Petrified Toad).
NO_DOWNSIDE_RELICS = frozenset(
    l.strip() for l in (Path(__file__).resolve().parents[2] / "engine/catalog/no_downside_relics.txt").read_text(encoding="utf-8").splitlines()
    if l.strip() and not l.startswith("#"))


def skipped_free(o, a: int, vocab: list[str]) -> tuple[int, int]:
    """Free rewards deliberately given up at this step (decision record 160): (number of no-downside relics, gold rewards). On leaving a reward screen count what remains; on skipping a chest count the takeable relics;
    otherwise (0, 0)."""
    d, kind = o.decision, int(o.cand_ints[a][0])
    if d == DecisionKind.REWARDS and kind == ActionKind.LEAVE:
        take = ActionKind.TAKE_REWARD
    elif d == DecisionKind.TREASURE and kind == ActionKind.SKIP_RELIC:
        take = ActionKind.PICK_RELIC
    else:
        return 0, 0
    names = [cand_name(o, k, vocab) for k in range(o.num_actions) if int(o.cand_ints[k][0]) == take]
    return (sum(n.startswith("RELIC.") and n[6:] in NO_DOWNSIDE_RELICS for n in names), sum(n == "REWARD:GoldReward" for n in names))


def milestone_scale(cfg, version: int) -> float:
    """Milestone reward coefficient (decision record 271): 1 if milestone_from is None; otherwise falls linearly from 1 to 0 over milestone_ramp versions starting there."""
    return 1.0 if cfg.milestone_from is None else 1.0 - ramp(cfg.milestone_from, cfg.milestone_ramp, version)


def ramp(start: int | None, span: int, version: int) -> float:
    """Rises linearly from 0 to 1 over span versions starting at start (0 if start is None)."""
    if start is None or version < start:
        return 0.0
    return 1.0 if span <= 0 else min(1.0, (version - start) / span)


def relic_offer(o, a: int, vocab: list[str]) -> tuple[list[str], list[int], str | None, bool] | None:
    """Skip-relic probe (2026-10-28, decision record 159): relics takeable at this step on reward screens (relics in TAKE_REWARD) and chests (PICK_RELIC),
    returns (relic names [without RELIC.], their candidate indices, which one was taken [None if none], whether this step deliberately skipped [leaving the reward screen, skipping the chest]);
    None if no relic is takeable. Shop non-purchases and event / Ancient relics are excluded (Ancients: see ancient_offer)."""
    d = o.decision
    if d == DecisionKind.REWARDS:
        take, leave = ActionKind.TAKE_REWARD, ActionKind.LEAVE
    elif d == DecisionKind.TREASURE:
        take, leave = ActionKind.PICK_RELIC, ActionKind.SKIP_RELIC
    else:
        return None
    ks = [k for k in range(o.num_actions) if int(o.cand_ints[k][0]) == take and cand_name(o, k, vocab).startswith("RELIC.")]
    if not ks:
        return None
    names = [cand_name(o, k, vocab).removeprefix("RELIC.") for k in ks]
    return names, ks, (names[ks.index(a)] if a in ks else None), int(o.cand_ints[a][0]) == leave


def relic_skip_detail(o, a: int, vocab: list[str], names: list[str], ks: list[int], probs) -> dict:
    """Context of a deliberate relic skip: state, takeable relics, the model's prob for each relic and for "skip", and what else remains on the reward screen."""
    ti = o.tok_ints
    others = [cand_name(o, k, vocab) for k in range(o.num_actions) if k not in ks and k != a]
    return {"dec": o.decision.name, "act": int(o.act), "floor": int(o.floor), "hp": int(o.hp), "max_hp": int(o.max_hp), "gold": o.gold,
            "relics_held": relics_held(o), "potions": potions_held(o), "deck": int(((ti[:, 0] == TokenKind.CARD) & (ti[:, 2] == Zone.DECK)).sum()),
            "offered": names, "p_take": [round(float(probs[k]), 4) for k in ks] if probs is not None else None,
            "p_skip": round(float(probs[a]), 4) if probs is not None else None, "others": others}


def cand_name(o, a: int, vocab: list[str]) -> str:
    """Vocab name of the object involved in candidate a (e.g. CARD.ZAP); if the candidate has no id use its referenced record's, "-" if neither."""
    ci = o.cand_ints[a]
    vid = int(ci[3])
    if vid == 0 and 0 <= ci[1] < len(o.tok_ints):
        vid = int(o.tok_ints[ci[1], 1])
    return vocab[vid] if 0 < vid < len(vocab) else "-"


_weights_mtime: dict[str, int] = {}
_cur_version = [-1]     # weight version this actor currently uses: sent with trajectories (v_send) so the learner can split staleness into "stale at collection" and "queue wait" (decision record 196)


def load_weights(net: PolicyValueNet, path: str, current: int, wp: dict | None = None, use_ema: bool = False,
                 co: dict | None = None) -> tuple[int, float, float]:
    """Weight file = {"version", "progress", "shaping", "state"}; not reloaded if the version is unchanged. shaping is the deck-scoring reward coefficient (0 until the scoring head is trained).
    Actors check every second: if the file mtime is unchanged return immediately instead of reading the whole file (that used to take ~13% of actor CPU)."""
    try:
        mtime = os.stat(path).st_mtime_ns
        if current >= 0 and _weights_mtime.get(path) == mtime:
            return current, -1.0, -1.0
        blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        _weights_mtime[path] = mtime
    except Exception:
        return current, -1.0, -1.0    # missing or being replaced; retry next time
    if blob["version"] != current:
        # use_ema: evaluate with the learner's EMA weights (decision record 223); fall back to current params if absent
        load_state(net, blob["ema_state"] if use_ema and blob.get("ema_state") else blob["state"])
        # win-prob potential model and coefficient (decision record 189): wp is {"net", "coef", "device"}, swapped with the weights
        if wp is not None and blob.get("winprob"):
            if wp.get("net") is None:
                wp["net"] = winprob_online.build(blob["winprob"]["args"]).to(wp["device"]).eval()
            wp["net"].load_state_dict(blob["winprob"]["model"])
            wp["coef"] = float(blob.get("wp_coef", 0.0))
        # sure-win skip outcome heads (model.CombatOutcomeHeads): co is {"mod", "ok"}, swapped with the weights; ok is false (no skipping) if absent from the file
        if co is not None and blob.get("co_state"):
            co["mod"].load_state_dict(blob["co_state"]); co["ok"] = True
    return blob["version"], blob["progress"], blob.get("shaping", 0.0)


def _enemy_hp(o) -> dict:
    """Enemy creatures grouped by monster -> [(max HP + later-form HP, current HP + later-form HP), ...] (in spawn order); dead ones count current as 0.
    Multi-form monsters (combat-counter record subtype 1, owned by the monster): feature 3 is the total HP of later forms."""
    ti, tf = o.tok_ints, o.tok_feats
    later = {int(ti[j, 3]): float(tf[j, 3]) for j in np.flatnonzero((ti[:, 0] == TokenKind.COMBAT_STAT) & (ti[:, 2] == Zone.ENEMY) & (tf[:, 0] == 1))}
    out: dict = {}
    for j in np.flatnonzero((ti[:, 0] == TokenKind.CREATURE) & (ti[:, 2] == Zone.ENEMY)):
        f = tf[j]; rest = later.get(int(j), 0.0)
        out.setdefault(int(ti[j, 1]), []).append((float(f[1]) + rest, (float(f[0]) if f[3] else 0.0) + rest))
    return out


def boss_score(t: "Trajectory", win: bool, dmg_weight: float, first: int = 0) -> float:
    """Boss practice score: 1 for a win, otherwise dmg_weight x fraction of enemy HP removed.
    Since 2026-10-29 (decision record 182) only enemies present at the start count: per monster type at most the starting count (by spawn order; slots shift with deaths and summons, so not used for matching),
    other monsters summoned mid-fight count in neither numerator nor denominator; multi-form monsters use "current HP + later forms' HP" (previously, after the first form died,
    the second form's HP was compared with the first form's max HP, distorting partial credit). first: step to start from (the second fight of chain practice, decision record 187)."""
    if win:
        return 1.0
    start, end = _enemy_hp(t.obs[first]), _enemy_hp(t.obs[-1])
    total = sum(m for v in start.values() for m, _ in v)
    left = sum(c for k, v in start.items() for _, c in end.get(k, [])[:len(v)])
    return dmg_weight * float(np.clip(1 - left / total, 0, 1)) if total > 0 else 0.0


def luck_room(cfg, t: "Trajectory") -> bool:
    """Whether luck correction (config.luck_cv) applies to this fight. luck_cv_rooms is a comma-separated list of room types (boss, elite, monster), or "all" for every fight.
    Full runs use the current fight's room type; combat practice uses the spec: Boss = Boss slot, Boss room, random-deck boss encounter or chain (same as is_boss at settlement),
    elite = elite room or random-deck elite encounter (same as is_elite at settlement), the rest are normal fights."""
    kinds = {x.strip().lower() for x in str(cfg.luck_cv_rooms).split(",") if x.strip()}
    if "all" in kinds:
        return True
    if t.mode == MODE_RUN:
        return t.room is not None and t.room.lower() in kinds
    s = t.spec
    enc = str(s.get("encounter", "")).lower()
    if s.get("slot") == "boss" or s.get("room") == "Boss" or enc == "boss" or bool(s.get("next_encounter")):
        return "boss" in kinds
    if s.get("room") == "Elite" or enc == "elite":
        return "elite" in kinds
    return "monster" in kinds


def luck_ended(o) -> bool:
    """Whether this frame already ends the fight (game over, stuck, left combat or no actions): no luck correction for such rollouts or real steps."""
    return bool(o.done or o.stuck or o.num_actions == 0 or not o.in_combat)


def _actor_loop(rank: int, cfg, weights_path: str, out_queue, stop_event, resumed_version: int | None = None) -> None:
    torch.set_num_threads(cfg.actor_threads); use_tf32()
    parent = os.getppid()
    device = torch.device(cfg.actor_device)
    wp = {"net": None, "coef": 0.0, "device": device}     # win-prob potential model and coefficient (swapped with weights, decision record 189)
    prog_on = cfg.prog_floor > 0 or any(float(x) > 0 for x in cfg.prog_boss)     # progress potential (decision record 191)
    bv_est = None       # build-value potential (decision record 252): frozen model, computed on CPU by each actor
    if cfg.bv_shaping > 0 and cfg.bv_model:
        from .buildvalue_model import Estimator, obs_row as bv_row
        bv_est = Estimator(cfg.bv_model)
    session_seed = actor_random_seed(cfg.seed, rank, resumed_version)
    if resumed_version is not None:
        print(f"Actor {rank}: using a fresh random stream for resumed version {resumed_version} (seed {session_seed})", flush=True)
    rng = np.random.default_rng(session_seed)
    cat = Catalog()
    vocab = cat.vocab
    free_pots = {i for i, k in enumerate(vocab) if k.startswith("POTION.") and k[len("POTION."):] in set(cfg.potion_free)}
    explore = {k: float(v) for k, v in (cfg.explore_probs or {}).items() if float(v) > 0}
    cexp = {k: dict(v) for k, v in (cfg.combat_explore or {}).items() if any(float(x) > 0 for x in (v or {}).values())}
    if cexp and not cfg.explore_offpolicy:
        raise ValueError("combat_explore requires explore_offpolicy to record behavior-policy probabilities")
    cgate = dict(cfg.combat_explore_gate or {})
    temper = dict(cfg.explore_temper or {})
    cur = CombatCurriculum(cat, CurriculumConfig.for_character(cfg.character), seed=session_seed)
    w = np.asarray(cfg.boss_act_probs, dtype=float); cur.boss_act_probs = tuple(w / w.sum())
    cur.loss_power = cfg.boss_loss_power
    cur.pq_weight, cur.pq_power, cur.pq_drop, cur.pq_mix = cfg.boss_pq_weight, cfg.boss_pq_power, cfg.boss_pq_drop, cfg.boss_pq_mix
    pools = SnapshotPools(cfg.snapshot_pool)
    act_pools = {1: deque(maxlen=cfg.act_start_pool), 2: deque(maxlen=cfg.act_start_pool)}   # act-start snapshots (for mid-run starts)
    start_p = np.asarray(cfg.run_start_probs, dtype=float); start_p = start_p / start_p.sum()
    solver = SolverPool(cfg, rank)
    # Room outcome logging (room_log.py): separate RNG so the curriculum sampling sequence is unchanged
    room_log = RoomLog(cfg.run_dir, rank, cfg.room_log, np.random.default_rng(session_seed + 7777))
    tape_rng = np.random.default_rng(session_seed + 9999)     # full-run replay sampling, also with its own RNG
    tape_dir = os.path.join(cfg.run_dir, "run_replays")
    value_probe = ActorProbe(cfg, rank) if cfg.value_probe else None
    net = PolicyValueNet(cfg.model).eval()
    # Skipping sure-win fights (config.skip_easy, reports/跳过稳赢战斗方案.md): outcome heads swap with weights; decisions and outcome draws use a separate RNG so curriculum sampling is unchanged
    co = {"mod": CombatOutcomeHeads(cfg.model.d).eval(), "ok": False} if cfg.skip_easy else None
    skip_rng = np.random.default_rng(session_seed + 5555)
    skip_black = tuple(cfg.skip_blacklist or ())
    skip_off: dict = {}         # (act, room) -> HP calibration bias: for eligible fights played for real, actual post-fight HP fraction minus predicted expectation, rolling by skip_hp_ema
    skip_steps: dict = {}       # (act, room) -> rolling average steps of such fights played for real (to pad full-run segments when skipping); falls back to the table below without data (measured at v24,020)
    SKIP_STEPS0 = {(0, "Monster"): 26, (0, "Elite"): 34, (1, "Monster"): 34, (1, "Elite"): 37, (2, "Monster"): 36, (2, "Elite"): 49}
    _CO_LABELS[0] = bool(cfg.co_heads)
    _FH_LABELS[0] = int(cfg.fh_h) if cfg.model.future_head else 0
    version, progress, shaping = -1, cfg.progress_init, 0.0
    while version < 0 and not stop_event.is_set():
        version, p, sh = load_weights(net, weights_path, version, wp, co=co)
        _cur_version[0] = version
        if p >= 0:
            progress, shaping = p, sh
        if version < 0:
            time.sleep(0.2)
    net.to(device)
    if co is not None:
        co["mod"].to(device)
    det_rooms = {r for r in cfg.det_greedy_rooms.split(",") if r}     # rooms in full runs played deterministically by greedy (det), empty by default
    srch = None     # search-driven play during collection (2026-11-17, sts2rl/actor_search.py); off by default
    if cfg.search_collect_rooms:
        from .actor_search import ActorSearch
        srch = ActorSearch(cfg, net, device, rank, version)
        print(f"actor {rank}: fights in {cfg.search_collect_rooms} played the deployed way (tree search with {cfg.search_collect_sims} simulations when hesitant)", flush=True)

    n = cfg.envs_per_actor
    n_run = int(round(n * cfg.run_fraction))
    # Act 3 double-Boss drill (decision record 287): problem file re-read on mtime change
    chain = {"path": (cfg.chain_problems if os.path.isabs(cfg.chain_problems) else os.path.join(cfg.run_dir, cfg.chain_problems)) if cfg.chain_problems else "",
             "mtime": None, "items": [], "w": None}

    def chain_reload() -> None:
        try:
            mt = os.path.getmtime(chain["path"])
        except OSError:
            return
        if mt == chain["mtime"]:
            return
        items = [json.loads(l) for l in open(chain["path"], encoding="utf-8") if l.strip()]
        items = [x for x in items if x.get("next") and x.get("snap") and float(x.get("w", 1.0)) > 0]
        if items:
            w = np.array([float(x.get("w", 1.0)) for x in items])
            chain.update(mtime=mt, items=items, w=w / w.sum())
            print(f"Actor {rank}: loaded {len(items)} saved boss positions", flush=True)
    # Engine stderr (stuck reasons, exception traces) goes to the run dir for later inspection
    env = VecEnv(n, log=open(os.path.join(cfg.run_dir, "engine.log"), "ab"), engine=cfg.engine)
    trajs: list[Trajectory | None] = [None] * n
    ready_obs: dict[int, object] = {}
    # Luck correction (config.luck_cv): in-flight rollouts {engine index: state}; once all rollouts and the real step have returned, values are computed in the next batch
    cv: dict[int, dict] = {}
    cv_ready: list[tuple] = []
    luck_rng = np.random.default_rng(session_seed + 7_000_003)      # separate RNG so other sampling sequences are unchanged
    grp = {"seed": None, "left": 0}     # same-seed group collection (decision record 267): current seed and how many more games to issue
    # Training HP bonus (config.train_bonus_hp, Ironclad decision record 24): only on training-collection resets (full runs and combat practice), not eval or elsewhere
    bonus_flags = {"bonus_hp": int(cfg.train_bonus_hp)} if cfg.train_bonus_hp else {}
    idle_practice: set[int] = set()
    grpo_group: BossRolloutGroup | None = None

    def refresh_policy() -> None:
        nonlocal version, progress, shaping
        v, p, sh = load_weights(net, weights_path, version, wp, co=co)
        if v != version:
            version = v; _cur_version[0] = v
            net.to(device)
            if co is not None:
                co["mod"].to(device)
        if p >= 0:
            progress, shaping = p, sh

    def saved_boss_spec() -> dict | None:
        if chain["path"] and (chain_reload() or chain["items"]):
            spec = cur.chain_problem(chain["items"], chain["w"])
            spec.pop("_pid", None)
            return spec
        if not pools.boss[2]:
            return None
        if pools.boss2 and rng.random() < cfg.second_boss_share:
            return cur._real(pools.boss2, "boss", weight_key=lambda e: ("b2", e["encounter"]))
        firsts = [entry for entry in pools.boss[2] if entry.get("next")]
        if firsts and rng.random() < cfg.boss_chain_share:
            return cur._real(firsts, "boss", weight_key=lambda e: ("chain", e["encounter"], e["next"]), chain=True)
        return cur._real(pools.boss[2], "boss")

    def start(i: int):
        nonlocal grpo_group
        idle_practice.discard(i)
        if i < n_run:
            spec = {"character": cfg.character, "ascension": 10, "seed": f"R{rank}_{int(rng.integers(1 << 40))}"}
            if cfg.run_group > 1:       # issue the same seed to run_group consecutive games (on the next free engines); the learner groups by seed
                if grp["left"] <= 0:
                    grp["seed"], grp["left"] = spec["seed"], cfg.run_group
                spec["seed"] = grp["seed"]; spec["grp"] = cfg.run_group; grp["left"] -= 1
            a = int(rng.choice(len(start_p), p=start_p)) if start_p[0] < 1 else 0
            # privileged: only training collection requests privileged features (draw order, pre-rolled encounters, simulated monster rolls), for the value network only; eval, live play and search do not (decision record 161)
            req = {"op": "reset", "mode": "run", "snapshots": True, "route_summary": cfg.route_summary, "privileged": True,
                   **{k: v for k, v in spec.items() if k != "grp"}}
            req.update(cfg.cut_flags())         # repeated-state truncation, loss on no progress across turns (engine RunSession.LoopCut, StallTurns)
            req.update(bonus_flags)             # training HP bonus (Ironclad decision record 24); empty when off
            if cfg.model.future_content:
                req["future_content"] = True    # pre-generated run content (decision record 259): out-of-combat frames get kind-17 records, value head only
            if cfg.model.oracle:
                req["oracle"] = True            # oracle records (decision record 280): out-of-combat frames get kind-20 records, value head only
            if cfg.manual_gold_start is not None and rng.random() < ramp(cfg.manual_gold_start, cfg.manual_gold_span, version):
                req["auto_gold"] = False        # gold claimed by the policy (decision record 160); the share of such starts rises with version
            if a and act_pools.get(a):       # mid-run start: random act-start snapshot of this act; start from floor 1 if the pool is still empty
                pool = act_pools[a]
                req["act_start"] = pool[int(rng.integers(len(pool)))]
                spec["start_act"] = a
            trajs[i] = Trajectory(MODE_RUN, version, spec)
            trajs[i].req = req
            if cfg.skip_easy and skip_rng.random() < cfg.skip_real_runs:
                trajs[i].co_real = True; trajs[i].choices["SKIP_REAL_RUN"] += 1    # fully real game: no fights skipped (control and calibration)
            if value_probe:
                value_probe.begin(trajs[i])
            if cfg.run_replay_frac > 0 and "start_act" not in spec and tape_rng.random() < cfg.run_replay_frac:
                trajs[i].tape = []
            env.send(i, req)
        else:
            if grpo_group is not None and grpo_group.pending == 0:
                idle_practice.add(i)
                return
            group = grpo_group if grpo_group is not None and grpo_group.pending else None
            if (group is None and grpo_group is None and cfg.grpo_group_size > 0
                    and rng.random() < cfg.grpo_practice_fraction):
                saved_spec = saved_boss_spec()
                if saved_spec is not None:
                    view = saved_spec.pop("_view", None)
                    pv = saved_spec.pop("_pv", None)
                    grpo_group = group = BossRolloutGroup(saved_spec, view, pv, cfg.grpo_group_size)
            if group is not None:
                spec = group.next_spec(rng, rank)
                view, pv = group.view, group.value
            elif cfg.act3_boss_practice and (saved_spec := saved_boss_spec()) is not None:
                spec = saved_spec
                view = spec.pop("_view", None)
                pv = spec.pop("_pv", None)
            elif chain["path"] and (chain_reload() or chain["items"]):
                spec = cur.chain_problem(chain["items"], chain["w"])
                spec.pop("_pid", None)
                view, pv = None, None
            else:
                spec = cur.sample(progress, cfg.boss_fraction, pools, cfg.boss_real_share, (cfg.act1_fraction, cfg.act2_fraction, cfg.act3_fraction),
                                  cfg.probe_share, (cfg.act1_elite_share, cfg.act2_elite_share, cfg.act3_elite_share),
                                  solver, cfg.solver_share, cfg.mix_fraction, cfg.mix_elite_share,
                                  cfg.second_boss_share, cfg.boss_chain_share)
                view = spec.pop("_view", None)
                pv = spec.pop("_pv", None)
            trajs[i] = Trajectory(MODE_COMBAT, version, spec)
            trajs[i].grpo_group = group
            trajs[i].grpo_policy_as_run = bool(group is not None and cfg.grpo_policy_as_run)
            trajs[i].label_view = view
            trajs[i].pq_v = pv
            trajs[i].req = {"op": "reset", "mode": "combat", "spec": spec, "privileged": True, **cfg.cut_flags(), **bonus_flags}
            if value_probe:
                value_probe.begin(trajs[i])
            env.send(i, trajs[i].req)

    engine_errors = [0]     # total engine errors in this actor (logged only; details in stuck.jsonl and [error-detail] in the engine log)

    def log_stuck(t: Trajectory, reason: str, detail: str = "") -> None:
        """Log a stuck game as one line in run_dir/stuck.jsonl (since 2026-10-27): reason, version, raw reset request, actions taken, last decision types,
        reproducible by replay (reset request with "replay": actions). For engine-detected stuck games and engine errors, the engine log also has [stuck-detail] / [error-detail] with the full game error."""
        try:
            with open(os.path.join(cfg.run_dir, "stuck.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": round(time.time(), 1), "rank": rank, "version": t.version, "reason": reason, "detail": detail[:500],
                                    "mode": "run" if t.mode == MODE_RUN else "combat", "act": int(t.act), "floor": int(t.floor), "steps": len(t.actions),
                                    "recent": [o.decision.name for o in t.obs[-30:]], "req": t.req, "actions": [int(a) for a in t.actions]},
                                   ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception as e:      # logging failures do not affect collection
            print(f"Actor {rank}: could not write stuck-game record: {e}", flush=True)

    def end(t: Trajectory, final) -> None:
        group = t.grpo_group
        if group is None:
            win = _finish(cfg, t, final, out_queue, rank)
        else:
            def collect(episode):
                nonlocal grpo_group
                if not group.finish(episode, bool(final.stuck)):
                    return
                if group.failed:
                    print(f"Actor {rank}: discarded an incomplete GRPO group", flush=True)
                else:
                    _put(out_queue, ("traj", rank, {"grpo_episodes": group.episodes,
                                                    "len": sum(item["len"] for item in group.episodes)}))
                grpo_group = None
                refresh_policy()

            win = _finish(cfg, t, final, out_queue, rank, submit=collect)
        if value_probe:
            value_probe.finish(t, final)
        if t.tape and not final.stuck:
            save_run_replay(tape_dir, cfg.run_replay_keep, t, win, final, tape_rng)
        if t.mode == MODE_COMBAT and t.spec.get("player_snapshot") and not final.stuck and t.hp_start is not None and room_log.sample():
            room_log.write({"src": "practice", "v": t.version, "slot": t.spec.get("slot"), "act": t.spec.get("act"), "room": t.spec.get("room"),
                            "enc": t.spec.get("encounter"), "probe": bool(t.spec.get("probe")), "snap": t.spec["player_snapshot"],
                            "hp0": int(t.hp_start), "max0": int(t.max_hp), "hp1": int(final.hp), "win": bool(win), "pots_used": int(t.potions),
                            "steps": len(t.obs)})
        if t.spec.get("cert"):
            solver.record(t.spec["cert"], win)
        if t.mode == MODE_COMBAT and not final.stuck:      # act 3 Boss snapshots weighted by loss rate (decision record 187)
            if t.spec.get("next_encounter"):
                cur.record(("chain", t.spec["encounter"], t.spec["next_encounter"]), win)
                if cfg.boss_pq_weight and getattr(t, "pq_v", None) is not None:     # calibration data for learning-potential selection (decision record 226)
                    try:
                        with open(os.path.join(cfg.run_dir, "boss_pq.jsonl"), "a", encoding="utf-8") as f:
                            f.write(json.dumps({"v": round(t.pq_v, 4), "win": bool(win), "ver": t.version}) + "\n")
                    except OSError:
                        pass
            elif t.spec.get("second"):
                cur.record(("b2", t.spec["encounter"]), win)

    def receive(i: int, o) -> None:
        t = trajs[i]
        if isinstance(o, EngineError):
            # Engine error (host exception, usually a bug in a newly ported card/event branch): discard the whole game and start the next; the actor must not exit.
            # Must not go through end()/_finish(): that would send a boot=0 death loss (plus lose_reward) to the learner, teaching "picking this card = certain death",
            # and curriculum stats would count the fight as a loss. Segments already sent were real transitions and stay;
            # the learner drops this game's pending out-of-combat decisions (macro_pending) after macro_defer_ttl and never treats them as terminal.
            engine_errors[0] += 1
            print(f"actor {rank} engine {i} error ({engine_errors[0]} total); game discarded, not sent to learner: {str(o).splitlines()[0][:200]}", flush=True)
            log_stuck(t, "engine error (game discarded)", str(o))
            _put(out_queue, ("engine_error", rank, {"err": str(o).splitlines()[0][:200] if str(o) else ""}))
            start(i)
            return
        if t.mode == MODE_RUN and o.extra and "combat" in o.extra:
            c = o.extra["combat"]
            t.room, t.cb_hp, t.cb_max = c["room"], o.hp, o.max_hp
            t.fight0 = len(t.obs)
            if srch is not None:
                b3 = c["room"] == "Boss" and int(c.get("act", -1)) == 2
                t.srch_b3 += int(b3)
                t.srch_ctx = {"boss3_first": b3 and t.srch_b3 == 1, "floor0": int(o.floor)}
            if t.room == "Elite":
                t.elite_fights += 1
            elif t.room == "Boss":
                t.boss_pots.append((int(o.act), potions_held(o)))
            t.cb_key, t.cb_floor = f"{c['act']}:{c['room']}:{c['encounter']}", o.floor
            # Sure-win skipping: mark the next inference as a fight's first frame; "map" means the fight starts right after route choice (previous step was a map decision); others (event fights etc.) are not skipped
            if cfg.skip_easy:
                t.cb_first = "map" if (t.obs and t.obs[-1].decision == DecisionKind.MAP) else "other"
                if c["room"] == "Boss" and int(c["act"]) == 2 and not any(b[0].startswith("2:") for b in t.bosses):
                    # HP fraction and potion count entering act 3's first Boss, by game category (guardrail: how skip-allowed games differ from fully real ones)
                    kind = "real" if t.co_real else "skip"
                    t.choices[f"B3_N:{kind}"] += 1; t.choices[f"B3_HP:{kind}"] += o.hp / max(1, o.max_hp)
                    t.choices[f"B3_POT:{kind}"] += potions_held(o)
            t.cb_log = ({"src": "run", "v": t.version, "act": int(c["act"]), "floor": int(o.floor), "room": c["room"], "enc": c["encounter"],
                         "snap": t.snap, "hp0": int(o.hp), "max0": int(o.max_hp), "pots0": potions_held(o), "step0": len(t.obs)}
                        if t.snap and room_log.sample() else None)
        if o.extra and "act_start" in o.extra:
            ast = o.extra["act_start"]
            if ast.get("Act") in act_pools:
                act_pools[ast["Act"]].append(ast)
        if o.extra:
            if "snapshot" in o.extra:
                t.snap, t.view, t.snap_n = o.extra["snapshot"], deck_view(o), len(t.obs)
                if rng.random() < cfg.probe_prob:
                    pools.add_probe(o.act, t.snap, t.view)
            elif "combat" in o.extra and t.snap and len(t.obs) != t.snap_n + 1:
                # Snapshots are exported only at route choice: fights reached through an event first (event fights in ? rooms, events that heal or add max HP, etc.)
                # no longer match the snapshot, so they do not enter the practice pool (thirteenth external review, decision record 206); only fights right after route choice are kept
                t.choices["SNAP_STALE"] += 1
            elif "combat" in o.extra and t.snap:
                # A Boss was already fought this act: this is A10's second final-act Boss, carrying HP from the first fight
                c = o.extra["combat"]
                second = c["room"] == "Boss" and any(b[0].startswith(f"{c['act']}:") for b in t.bosses)
                # Act 3 first-Boss snapshots record the second Boss right after (header 17), for chain practice (decision record 187)
                nxt = vocab[int(o.header[17])] if c["room"] == "Boss" and not second and 0 < int(o.header[17]) < len(vocab) else None
                # Second-Boss snapshots record the first Boss already beaten this act (filled into observation header 16 when played alone, matching full runs; format 15)
                prev = next((b[0].split(":", 1)[1] for b in t.bosses if b[0].startswith(f"{c['act']}:")), None) if second else None
                ent = pools.add(c, t.snap, t.view, second=second, next_encounter=nxt, prev_encounter=prev)
                # Act 3 first Boss: update this pool entry once this step's value is computed (learning-potential selection, decision record 226)
                t.pq_entry = ent if (cfg.boss_pq_weight and nxt) else None
                solver.maybe_export(o.extra["combat"], t.snap)
        if t.hp_start is None:
            t.hp_start, t.max_hp, t.floor = o.hp, max(1, o.max_hp), o.floor
            t.hp_last = hp_potential(cfg, o.hp, o.max_hp, t.max_hp)
            t.relic_phi = cfg.relic_coef * relics_held(o)
        elif t.mode == MODE_RUN:
            phi = hp_potential(cfg, o.hp, o.max_hp, t.max_hp)
            if phi != t.hp_last:                                          # HP shaping: potential change credited to the step causing it
                reward_event(t, "hp_potential", phi - t.hp_last)
                t.rewards[-1] += phi - t.hp_last; t.hp_shaped += phi - t.hp_last; t.hp_last = phi
            phi = cfg.relic_coef * relics_held(o)
            if phi != t.relic_phi:                                        # relic potential: credited to the step gaining (losing) the relic
                reward_event(t, "relic_potential", phi - t.relic_phi)
                t.rewards[-1] += phi - t.relic_phi; t.relic_shaped += phi - t.relic_phi; t.relic_phi = phi
            if t.room is not None and (not o.in_combat or o.done):        # fight ended: non-Boss fights are penalized by net HP lost, credited to the last step
                if t.co_pred is not None:       # sure-win skipping: for an eligible fight played for real, update calibration bias, average steps and potion-head calibration stats
                    key, pm, mx0, vids, pps, step0 = t.co_pred
                    t.co_pred = None
                    rk = f"{key[0]}:{key[1]}"
                    if o.done and not o.victory:
                        t.choices[f"SKIP_ELIG_LOST:{rk}"] += 1
                    elif not o.stuck:
                        res = o.hp / max(1, mx0) - pm
                        skip_off[key] = (1 - cfg.skip_hp_ema) * skip_off.get(key, 0.0) + cfg.skip_hp_ema * res
                        t.choices[f"SKIP_RES_N:{rk}"] += 1; t.choices[f"SKIP_RES_SUM:{rk}"] += float(res)
                        skip_steps[key] = 0.98 * skip_steps.get(key, SKIP_STEPS0.get(key, 35)) + 0.02 * (len(t.obs) - step0)
                        if not o.done:
                            left_pots = Counter(int(x) for x in held_potion_ids(o) if x > 0)     # can't be named end: would shadow the end() function here
                            for v, q in zip(vids, pps):
                                if v <= 0:
                                    continue
                                kept = left_pots.get(int(v), 0) > 0
                                if kept:
                                    left_pots[int(v)] -= 1
                                t.choices["SKIP_POT_N"] += 1; t.choices["SKIP_POT_P"] += float(q); t.choices["SKIP_POT_Y"] += int(not kept)
                if t.room == "Boss" and not o.stuck:
                    act, _, enc = t.cb_key.split(":", 2)
                    t.bosses.append([f"{act}:{enc}", not o.done or o.victory])
                    # Act 3 (A10 back-to-back Bosses), first Boss won and game not over: milestone reward (since 2026-10-26, default 0)
                    if act == "2" and not o.done and sum(1 for b in t.bosses if b[0].startswith("2:")) == 1:
                        ms = milestone_scale(cfg, t.version); t.ms_full += cfg.act3_boss_reward
                        t.rewards[-1] += ms * cfg.act3_boss_reward
                        reward_event(t, "boss3_first", ms * cfg.act3_boss_reward)
                        # Act 3 mid-way HP bonus (config.boss3_hp_coef, Ironclad decision record 25): based on the HP fraction left "without the bonus" when entering the second Boss
                        if cfg.boss3_hp_coef:
                            bh = int((getattr(t, "req", None) or {}).get("bonus_hp", 0))
                            frac = min(1.0, max(0.0, (int(o.hp) - bh) / max(1, int(o.max_hp) - bh)))
                            t.rewards[-1] += cfg.boss3_hp_coef * frac
                            reward_event(t, "boss3_hp", cfg.boss3_hp_coef * frac)
                            t.choices["BOSS3_HP:n"] += 1; t.choices["BOSS3_HP:hp"] += int(o.hp); t.choices["BOSS3_HP:frac"] += frac
                if t.room != "Boss":
                    r = cfg.combat_dmg_coef * max(0, t.cb_hp - o.hp) / max(1, t.cb_max)
                    t.rewards[-1] -= r; t.dmg_shaped -= r
                    reward_event(t, "combat_damage", -r)
                if t.cb_log is not None and not o.stuck:
                    rec, t.cb_log = t.cb_log, None
                    rec.update(hp1=int(o.hp), max1=int(o.max_hp), pots1=potions_held(o), win=bool(not o.done or o.victory), steps=len(t.obs) - rec.pop("step0"))
                    room_log.write(rec)
                t.room = None
            if o.floor > t.floor:
                ms = milestone_scale(cfg, t.version); t.ms_full += cfg.floor_reward * (o.floor - t.floor)
                t.rewards[-1] += ms * cfg.floor_reward * (o.floor - t.floor)   # credited to the step that climbed floors
                reward_event(t, "floor", ms * cfg.floor_reward * (o.floor - t.floor))
                t.floor = o.floor
            for a in range(t.act + 1, o.act + 1):                         # entering the next act = beat the previous act's Boss
                r_ = {1: cfg.act1_boss_reward, 2: cfg.act2_boss_reward}.get(a, 0.0); ms = milestone_scale(cfg, t.version); t.ms_full += r_
                t.rewards[-1] += ms * r_
                reward_event(t, f"boss{a}", ms * r_)
        t.act = o.act
        if t.mode == MODE_RUN:
            settle_discards(cfg, t, o, o.done or o.stuck or o.num_actions == 0 or o.decision == DecisionKind.MAP)
            if not o.in_combat and not o.done and o.num_actions > 0:
                phi = deck_potential(cfg, o)
                if t.deck_phi is not None and t.rewards:
                    reward_event(t, "deck_potential", phi - t.deck_phi)
                    t.rewards[-1] += phi - t.deck_phi; t.deck_shaped += phi - t.deck_phi
                t.deck_phi = phi
        if o.done or o.stuck or o.num_actions == 0:
            if o.stuck:
                log_stuck(t, "engine reported a stuck game")
            end(t, o)
            start(i)
        elif len(t.obs) >= (cfg.max_steps_run if t.mode == MODE_RUN else cfg.max_steps_combat):
            # Looping: end as stuck (counted as a loss); the engine starts the next game directly
            log_stuck(t, "decision limit exceeded", f"{len(t.obs)} decisions")
            end(t, SimpleNamespace(victory=False, stuck=True, hp=o.hp, floor=o.floor, act=o.act))
            start(i)
        elif t.mode == MODE_RUN and cfg.max_steps_fight and t.room is not None and len(t.obs) - t.fight0 >= cfg.max_steps_fight:
            # Single-fight loops in full runs (Necrobinder decision record 4, addendum 2: endlessly reattaching centipede segments where no-progress loss never triggers): end as stuck (loss).
            # Full runs are only cut into segments before route choice; without this cap a fight of thousands of ever-growing frames would be sent to the learner at once
            log_stuck(t, "single fight exceeded step cap", f"{len(t.obs) - t.fight0} steps")
            end(t, SimpleNamespace(victory=False, stuck=True, hp=o.hp, floor=o.floor, act=o.act))
            start(i)
        else:
            ready_obs[i] = o

    def luck_req(st: dict, j: int) -> dict:
        """Rollout j: restore to the state before choosing "end turn", reseed with public info (keeping the known draw-pile top, not changing post-fight rewards), take the same action."""
        return {"op": "restore", "slot": cfg.luck_cv_slot, "reseed": st["seeds"][j], "first": st["a"], "keep_top": True, "rewards": False}

    def reply(i: int, o) -> None:
        """Routing engine replies: collect luck-correction rollout replies first; once all are in, restore the state and take the real step; real-step replies go to receive as usual."""
        st = cv.get(i)
        if st is None:
            receive(i, o)
            return
        if isinstance(o, EngineError) or st["sent_real"]:
            del cv[i]
            if not isinstance(o, EngineError):
                t_ = st["t"]
                ends = [luck_ended(b) for b in st["obs"]] + [luck_ended(o)]
                if any(ends):
                    t_.choices["LUCK_SKIP"] += 1
                    t_.choices["LUCK_MIXED"] += int(not all(ends))     # some of the rollouts / real step ended the fight and some didn't
                else:
                    cv_ready.append((t_, st["step"], st["obs"]))
            receive(i, o)
            return
        st["obs"].append(o)
        if len(st["obs"]) < cfg.luck_cv_k:
            env.send(i, luck_req(st, len(st["obs"])))
        else:
            st["sent_real"] = True
            env.send(i, {"op": "restore", "slot": cfg.luck_cv_slot, "first": st["a"]})

    for i in range(n):
        start(i)
    last_check = last_labels = time.time()
    try:
        while not stop_event.is_set():
            for i, o in env.recv_ready(timeout=0.5):
                reply(i, o)
            if idle_practice and (grpo_group is None or grpo_group.pending > 0):
                for i in tuple(idle_practice):
                    start(i)
            # Batching: all in-flight engines returned, or infer_wait_ms elapsed
            if ready_obs and env.pending:
                deadline = time.time() + cfg.infer_wait_ms / 1000
                while env.pending and time.time() < deadline:
                    for i, o in env.recv_ready(timeout=max(0.0, deadline - time.time())):
                        reply(i, o)
            if ready_obs:
                ids = list(ready_obs.keys())
                obs = [ready_obs[i] for i in ids]
                modes = np.array([policy_input_mode(trajs[i], o) for i, o in zip(ids, obs)])
                # Out-of-combat decisions in full runs: state views are appended to the same batch so one forward also yields scores;
                # the change vs the previous out-of-combat decision in the same act is the previous decision's reward
                macro = [k for k, i in enumerate(ids) if trajs[i].mode == MODE_RUN and is_macro(obs[k])] if shaping > 0 else []
                views = [deck_view(obs[k]) for k in macro]
                # Luck-correction rollout frames (config.luck_cv) go after the state views, getting their values in the same forward
                cvo = [b for e in cv_ready for b in e[2]]
                cvm = np.array([e[0].mode for e in cv_ready for _ in e[2]], dtype=modes.dtype)
                batch = collate_ragged(Ragged.from_obs(obs + views + cvo, np.concatenate([modes, np.full(len(views), MODE_RUN), cvm]))).to(device)
                if any(trajs[i].grpo_policy_as_run for i in ids):
                    # Grouped boss practice in run mode: the critic keeps the combat-practice mode.
                    vm = np.concatenate([[trajs[i].mode for i in ids], np.full(len(views), MODE_RUN), cvm]).astype(np.int64)
                    batch["value_mode"] = torch.as_tensor(vm, dtype=torch.long, device=device)
                with torch.no_grad():
                    logits, values, z = net.forward_phi(batch)
                    values_cv = values[len(ids) + len(views):].float().cpu().numpy() if cvo else None
                    logits, values = logits[:len(ids)], values[:len(ids)]
                    dist = torch.distributions.Categorical(logits=logits)
                    acts = dist.sample()
                    if cfg.combat_greedy:       # out-of-combat-only training (decision record 267): full-run fights take the argmax, out-of-combat sampled as usual
                        gm = torch.tensor([trajs[i].mode == MODE_RUN and not is_macro(o) for i, o in zip(ids, obs)], device=logits.device)
                        acts = torch.where(gm, logits.argmax(-1), acts)
                    if cfg.macro_greedy:        # combat phase (decision record 270): full-run out-of-combat decisions take the argmax, combat sampled as usual
                        gm = torch.tensor([trajs[i].mode == MODE_RUN and is_macro(o) for i, o in zip(ids, obs)], device=logits.device)
                        acts = torch.where(gm, logits.argmax(-1), acts)
                    logp = dist.log_prob(acts)
                acts, logp, values = acts.cpu().numpy(), logp.cpu().numpy(), values.cpu().numpy()
                if cvo:
                    j = 0
                    for t_, step, bobs in cv_ready:
                        vs = values_cv[j:j + len(bobs)]; j += len(bobs)
                        if t_.seg0 <= step < len(t_.nv):
                            t_.nv[step] = float(vs.mean()); t_.choices["LUCK_N"] += 1
                    cv_ready.clear()
                forced = np.zeros(len(ids), bool); logp_mu = logp.copy()
                anc_step = ancient_rows(obs, modes, vocab)  # stats detection is independent of the forced-exploration switch
                lsm = None
                if explore and not cfg.macro_greedy and (cfg.explore_until is None or version < cfg.explore_until):
                    for k, i in enumerate(ids):
                        if trajs[i].mode != MODE_RUN or not is_macro(obs[k]) or (spec := explore_spec(obs[k], vocab, explore, temper)) is None:
                            continue
                        if lsm is None:
                            lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                        pi_k = np.exp(lsm[k, :obs[k].num_actions].astype(np.float64))
                        if (ex := explore_choice(obs[k], int(acts[k]), vocab, explore, rng, spec, pi_k)) is not None:
                            acts[k], logp[k], forced[k] = ex[1], lsm[k, ex[1]], True
                            trajs[i].choices["EXPLORE:" + ex[0]] += 1
                        # behaviour prob: every step on a swappable screen (swapped or not) is recorded under μ, used by the learner for importance ratios (decision record 197)
                        logp_mu[k] = explore_logmu(pi_k, int(acts[k]), spec)
                # Combat-directed exploration (decision record 238): in both full-run fights and combat practice; room from the full run's current t.room or the practice spec["room"]
                if cexp and (cfg.combat_explore_until is None or version < cfg.combat_explore_until):
                    for k, i in enumerate(ids):
                        tr = trajs[i]
                        if tr.grpo_group is not None:
                            continue
                        room = tr.room if tr.mode == MODE_RUN else tr.spec.get("room")
                        if (spec := combat_explore_spec(obs[k], tr, vocab, cexp, room, cgate)) is None:
                            continue
                        if lsm is None:
                            lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                        pi_k = np.exp(lsm[k, :obs[k].num_actions].astype(np.float64))
                        if (ex := combat_explore_choice(int(acts[k]), spec, rng)) is not None:
                            acts[k], logp[k], forced[k] = ex[1], lsm[k, ex[1]], True
                            tr.choices["EXPLORE:combat:" + ex[0]] += 1
                        logp_mu[k] = combat_explore_logmu(pi_k, int(acts[k]), spec)
                # Win-prob potential (decision record 189): compute features at every full-run step, sampled as win-prob training data; compute the potential if a model exists and the coefficient > 0
                det = np.zeros(len(ids), bool)
                if srch is not None or det_rooms:     # deployed-style play (overrides sampling and combat-directed exploration), marked det: search_collect_rooms searches, det_greedy_rooms takes argmax only
                    pr_all = None
                    for k, i in enumerate(ids):
                        tr = trajs[i]
                        if tr.mode != MODE_RUN or not obs[k].in_combat:
                            continue
                        use_s = srch is not None and srch.wants(tr, obs[k])
                        if not use_s and tr.room not in det_rooms:
                            continue
                        if pr_all is None:
                            pr_all = torch.softmax(logits.float(), -1).double().cpu().numpy()
                        nk = int(obs[k].num_actions)
                        a_k, did = srch.decide(tr, obs[k], pr_all[k, :nk], version) if use_s else (int(np.argmax(pr_all[k, :nk])), False)
                        acts[k] = a_k; logp[k] = float(np.log(max(pr_all[k, a_k], 1e-30))); logp_mu[k] = logp[k]; forced[k] = False; det[k] = True
                        tr.choices["SEARCH:det"] += 1
                        if did:
                            tr.choices["SEARCH:searched"] += 1
                            tr.choices["SEARCH:changed"] += int(a_k != int(np.argmax(pr_all[k, :nk])))
                wp_phi, pg_phi = {}, {}
                if cfg.wp_shaping > 0 or prog_on:
                    run_k = []
                    rows = []
                    for k, i in enumerate(ids):
                        t, o = trajs[i], obs[k]
                        if t.mode != MODE_RUN:
                            continue
                        key = winprob_online.checkpoint(o)      # computed only at out-of-combat decisions and the first step of each combat turn
                        if key == t.wp_key and key[2] < 0:
                            continue
                        t.wp_key = key; run_k.append(k)
                        if prog_on:     # progress potential: floors, act-end Bosses beaten (reaching acts 2, 3), act 3 first Boss beaten
                            b3 = any(b[0].startswith("2:") and b[1] for b in t.bosses)
                            pg_phi[k] = (cfg.prog_floor * float(o.floor) + cfg.prog_boss[0] * (o.act >= 1) + cfg.prog_boss[1] * (o.act >= 2)
                                         + cfg.prog_boss[2] * b3)
                        if cfg.wp_shaping <= 0:
                            continue
                        dk = winprob_online.deck_of(o)
                        if dk is not None:
                            t.wp_deck, t.wp_up = dk, winprob_online.upgraded(o)
                        row = winprob_online.features(o, t.wp_deck, t.wp_up)
                        rows.append(row)
                        fl = t.wp_rows.setdefault(int(o.floor), [0, []])
                        fl[0] += 1
                        if len(fl[1]) < cfg.wp_per_floor:
                            fl[1].append(row)
                        elif (j := int(rng.integers(fl[0]))) < cfg.wp_per_floor:
                            fl[1][j] = row
                    if wp.get("net") is not None and wp["coef"] > 0 and run_k:
                        p_win = winprob_online.predict(wp["net"], rows, wp["device"])
                        wp_phi = {k: float(wp["coef"] * p) for k, p in zip(run_k, p_win)}
                bv_phi = {}
                if bv_est is not None:      # build-value potential: once per out-of-combat decision in full runs
                    bv_c = cfg.bv_shaping if cfg.bv_start is None else cfg.bv_shaping * float(np.clip((version - cfg.bv_start) / max(1, cfg.bv_ramp), 0, 1))
                    bk, brows = [], []
                    for k, i in enumerate(ids):
                        if trajs[i].mode == MODE_RUN and bv_c > 0 and (bv_r := bv_row(obs[k])) is not None and bv_r[5] not in (0, 12):
                            bk.append(k); brows.append(bv_r)
                    if bk:
                        bv_phi = {k: float(bv_c * pb) for k, pb in zip(bk, bv_est(brows))}
                phi = np.full(len(ids), np.nan, np.float32)
                if macro:
                    phi[macro] = torch.sigmoid(z[len(ids):len(ids) + len(views)]).cpu().numpy()
                for k in macro:
                    t, o = trajs[ids[k]], obs[k]
                    if not np.isnan(phi[k]):
                        if t.phi_prev is not None and t.phi_prev[1] == o.act:
                            r = shaping * (float(phi[k]) - t.phi_prev[2])
                            t.rewards[t.phi_prev[0]] += r; t.shaped += r
                            reward_event(t, "learned_deck_potential", r, t.phi_prev[0])
                        t.phi_prev = (len(t.obs), o.act, float(phi[k]))
                # Sure-win skipping (config.skip_easy): eligible fight first frames are skipped with prob skip_prob by sending resolve to end the fight directly (this frame is not added to the trajectory)
                skip_k = {}
                if co is not None:
                    firsts = []
                    for k, i in enumerate(ids):
                        t = trajs[i]
                        if t.mode == MODE_RUN and t.cb_first:
                            # The first frame must be a normal play decision: fights requiring a card pick at start (relics, effects) are not accepted by the engine's resolve, so play normally
                            if (t.cb_first == "map" and obs[k].decision == DecisionKind.COMBAT and t.room in cfg.skip_rooms and co["ok"] and t.cb_key
                                    and (cfg.skip_from is None or version >= cfg.skip_from)
                                    and not t.cb_key.split(":", 2)[2].startswith(skip_black)):
                                firsts.append(k)
                            t.cb_first = False
                    if firsts:
                        sub = [obs[k] for k in firsts]
                        with torch.no_grad():
                            bt = collate_ragged(Ragged.from_obs(sub, np.full(len(sub), MODE_RUN))).to(device)
                            _, _, _, ex = net.forward_all(bt)
                            co_pw = torch.sigmoid(ex["aux"][:, 0].float()).cpu().numpy()
                            co_vid = np.stack([held_potion_ids(o_) for o_ in sub])
                            hl, pl = co["mod"](ex["g"], net.id_emb, torch.from_numpy(co_vid).to(device))
                            hp_pr = torch.softmax(hl.float(), -1).double().cpu().numpy(); pot_pr = torch.sigmoid(pl.float()).cpu().numpy()
                        cen = co["mod"].centers.double().cpu().numpy(); edg = co["mod"].edges.double().cpu().numpy()
                        for j, k in enumerate(firsts):
                            t, o = trajs[ids[k]], obs[k]
                            if co_pw[j] < cfg.skip_p:
                                continue
                            key = (int(o.act), t.room); rk = f"{key[0]}:{key[1]}"
                            t.choices[f"SKIP_ELIG:{rk}"] += 1
                            pm = float(hp_pr[j] @ cen)
                            has_pot = bool((co_vid[j] > 0).any())
                            go = (not t.co_real and skip_rng.random() < cfg.skip_prob
                                  and (not has_pot or cfg.skip_pot_from is None or version >= cfg.skip_pot_from))
                            if not go:      # played for real: used for calibration afterwards
                                t.co_pred = (key, pm, int(o.max_hp), co_vid[j].copy(), pot_pr[j].copy(), len(t.obs))
                                continue
                            pb = hp_pr[j] / hp_pr[j].sum()
                            b_ = int(skip_rng.choice(len(pb), p=pb))
                            frac = edg[b_] + skip_rng.random() * (edg[b_ + 1] - edg[b_]) + skip_off.get(key, 0.0)
                            mx = max(1, int(o.max_hp))
                            hp_new = int(min(max(1, round(frac * mx)), mx))
                            used = [vocab[int(v)] for v, q in zip(co_vid[j], pot_pr[j]) if v > 0 and skip_rng.random() < q]
                            skip_k[k] = {"op": "resolve", "hp": hp_new, "potions": used}
                            t.choices[f"SKIP_DONE:{rk}"] += 1
                            t.choices[f"SKIP_DHP_SUM:{rk}"] += (hp_new - int(o.hp)) / mx      # sampled HP change (negative = HP lost), compared with real fights on the dashboard
                            t.choices["SKIP_POT_USED"] += len(used)
                            t.seg_fill += int(round(skip_steps.get(key, SKIP_STEPS0.get(key, 35))))
                pr = None       # games sampled for replay saving need per-step action probs; computed once per batch if any
                for k, i in enumerate(ids):
                    o, t, a = obs[k], trajs[i], int(acts[k])
                    if k in skip_k:
                        env.send(i, skip_k[k])
                        continue
                    if t.tape is not None:
                        if pr is None:
                            pr = torch.softmax(logits.float(), -1).cpu().numpy()
                        t.tape.append(json.dumps(describe(o, a, pr[k, :o.num_actions]), separators=(",", ":")))
                    # Full-run segment submission: cut before route decisions. Wasted potions are settled by now (settle_discards), and the deck-scoring reward goes to the previous out-of-combat decision,
                    # which is always in the unsent part, so already-sent steps never change after the cut
                    if k in wp_phi:      # win-prob potential shaping: this step's potential minus the previous one, credited to the previous step (before the segment is sent)
                        if t.wp_last is not None and t.rewards:
                            reward_event(t, "winprob_potential", wp_phi[k] - t.wp_last)
                            t.rewards[-1] += wp_phi[k] - t.wp_last; t.wp_shaped += wp_phi[k] - t.wp_last
                        t.wp_last = wp_phi[k]
                    if k in pg_phi:      # progress potential shaping, same as above
                        if t.pg_last is not None and t.rewards:
                            reward_event(t, "progress_potential", pg_phi[k] - t.pg_last)
                            t.rewards[-1] += pg_phi[k] - t.pg_last; t.pg_shaped += pg_phi[k] - t.pg_last
                        t.pg_last = pg_phi[k]
                    if k in bv_phi:      # build-value potential shaping, same as above
                        if t.bv_last is not None and t.rewards:
                            reward_event(t, "buildvalue_potential", bv_phi[k] - t.bv_last)
                            t.rewards[-1] += bv_phi[k] - t.bv_last; t.bv_shaped += bv_phi[k] - t.bv_last
                        t.bv_last = bv_phi[k]
                    if (cfg.run_segment_steps and t.mode == MODE_RUN and o.decision == DecisionKind.MAP
                            and len(t.obs) - t.seg0 + t.seg_fill >= cfg.run_segment_steps):
                        send_segment(t, float(values[k]), out_queue, rank, o)
                    t.phi.append(float(phi[k]))
                    # Chain practice: header 23 (fight index tracked by the engine) reaching 1 means the second fight started
                    if t.stage2 is None and t.spec.get("next_encounter") and int(o.header[23]) >= 1:
                        t.stage2 = len(t.obs)
                    t.obs.append(o); t.actions.append(a); t.logp.append(float(logp[k])); t.logp_mu.append(float(logp_mu[k])); t.values.append(float(values[k])); t.rewards.append(0.0); t.vers.append(version); t.nv.append(float("nan"))
                    if getattr(t, "pq_entry", None) is not None:
                        t.pq_entry["v"] = float(values[k]); t.pq_entry = None
                    t.forced.append(bool(forced[k])); t.anc.append(bool(anc_step[k])); t.det.append(bool(det[k]))
                    t.sig.append(frame_sig(o) if cfg.run_group > 1 and t.mode == MODE_RUN and is_macro(o) else 0)
                    if o.cand_ints[a, 0] == ActionKind.USE_POTION:
                        # Free potions (config.potion_free, e.g. potion-shaped rocks): no penalty in full runs or the combat curriculum
                        pa = int(o.cand_ints[a, 1])
                        free = pa >= 0 and int(o.tok_ints[pa, 1]) in free_pots
                        t.potions += not free
                        t.elite_pots += t.mode == MODE_RUN and o.in_combat and t.room == "Elite"
                        # Potion penalty in non-Boss fights; with elite_potion_free elites are free too (control experiment since 2026-10-27)
                        if not free and t.mode == MODE_RUN and o.in_combat and t.room not in (None, "Boss") and not (cfg.elite_potion_free and t.room == "Elite"):
                            t.rewards[-1] -= cfg.run_potion_coef; t.pot_cost -= cfg.run_potion_coef
                            reward_event(t, "potion_use", -cfg.run_potion_coef)
                    if t.mode == MODE_RUN and is_macro(o):
                        t.choices[choice_key(o, a, vocab)] += 1
                        if (ro := relic_offer(o, a, vocab)) is not None:     # skip-relic probe: training only counts (sampled actions; see eval for details)
                            t.choices[f"RELIC_OFFER:{o.decision.name}"] += 1
                            if ro[3]:
                                t.choices[f"RELIC_SKIP:{o.decision.name}"] += 1
                        if o.decision == DecisionKind.REWARDS and any(cand_name(o, k, vocab) == "REWARD:GoldReward" for k in range(o.num_actions)):
                            t.choices["GOLD_OFFER"] += 1
                        nr, ng = skipped_free(o, a, vocab)
                        if nr or ng:        # giving up free relics / gold: decaying penalty (decision record 160)
                            t.choices["FREE_SKIP:RELIC"] += nr; t.choices["FREE_SKIP:GOLD"] += ng
                            left = 1.0 - ramp(cfg.skip_penalty_start, cfg.skip_penalty_span, version) if cfg.skip_penalty_start is not None else 0.0
                            r = left * (cfg.relic_skip_penalty * nr + cfg.gold_skip_penalty * ng)
                            t.rewards[-1] -= r; t.skip_cost -= r
                            reward_event(t, "skip", -r)
                        if (anc := ancient_offer(o, a, vocab)) is not None:
                            t.ancient[(int(o.floor), anc[0])] = (int(o.act), anc[1])
                        if o.decision == DecisionKind.CARD_REWARD:
                            names, picked = card_offer(o, a, vocab)
                            t.cards[(int(o.floor), names)] = (int(o.act), picked)
                    if t.mode == MODE_RUN and o.cand_ints[a, 0] == ActionKind.DISCARD_POTION:
                        t.pot_pending.append(len(t.obs) - 1)
                    if (cfg.luck_cv and o.in_combat and not o.done and int(o.cand_ints[a, 0]) == ActionKind.END_TURN
                            and luck_room(cfg, t)):
                        # Luck correction: save the current state, run luck_cv_k reseeded rollouts first, then restore and take the real step (continued in reply)
                        try:
                            env.envs[i].snapshot(cfg.luck_cv_slot)
                        except Exception as e:     # saving failed (engine error): no correction for this step, proceed normally
                            print(f"actor {rank} engine {i}: luck-correction state save failed, skipping correction for this step: {str(e).splitlines()[0][:200]}", flush=True)
                            env.send_step(i, a)
                        else:
                            st = {"t": t, "step": len(t.obs) - 1, "a": a, "obs": [], "sent_real": False,
                                  "seeds": [int(x) for x in luck_rng.integers(1, 1 << 32, cfg.luck_cv_k)]}
                            cv[i] = st
                            env.send(i, luck_req(st, 0))
                    else:
                        env.send_step(i, a)
                ready_obs.clear()
            if time.time() - last_check > 1.0:
                last_check = time.time()
                if last_check - last_labels > 30:
                    last_labels = last_check
                    solver.refresh()
                if os.getppid() != parent:       # learner has exited (incl. killed); stop spinning
                    break
                # Every member of a GRPO group must use the same behavior policy.
                if grpo_group is None:
                    refresh_policy()
    finally:
        env.close()
        if srch is not None:
            srch.close()
        if value_probe:
            value_probe.writer.close()


def save_run_replay(rec_dir: str, keep: int, t: Trajectory, win: bool, final, rng) -> None:
    """Save a sampled full run as a replay (same format as evaluator.save_replay: first line summary, then one line per step), via temp file and rename;
    about every 200 games delete the oldest by mtime, keeping only the latest keep games (several actors delete; double deletes are skipped). Save failures do not affect collection."""
    try:
        os.makedirs(rec_dir, exist_ok=True)
        seed = t.spec.get("seed")
        head = {"version": t.version, "seed": seed, "time": time.time(), "win": win, "floor": int(final.floor), "act": int(final.act),
                "combats": [], "steps": len(t.tape), "src": "train", "auto_gold": t.req.get("auto_gold", True) if t.req else True}
        name = f"v{t.version}_{seed}"
        tmp = os.path.join(rec_dir, f".{name}.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(json.dumps(head, ensure_ascii=False) + "\n")
            for s in t.tape:
                f.write(s + "\n")
        os.replace(tmp, os.path.join(rec_dir, f"{name}.jsonl.gz"))
        if rng.random() < 1 / 200:
            fs = []
            for e in os.scandir(rec_dir):
                try:
                    if e.name.endswith(".jsonl.gz"):
                        fs.append((e.stat().st_mtime, e.path))
                except FileNotFoundError:
                    pass
            for _, path in sorted(fs)[:max(0, len(fs) - keep)]:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
    except Exception as e:
        print(f"Could not save full-run replay: {e}", flush=True)


def _put(out_queue, item) -> None:
    """Block when the queue is full (backpressure), checking for stop once a second."""
    while True:
        try:
            out_queue.put(item, timeout=1.0)
            return
        except queue.Full:
            if (_STOP is not None and _STOP.is_set()) or os.getppid() == 1:
                return


def combat_aux_labels(obs: list, after) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels for the short-horizon combat auxiliary heads (decision record 261): per step [has label, won this fight, HP still to lose from this step to fight end / this step's max HP].
    A fight = consecutive in-combat steps (header 11); a change in floor (7) or chain fight index (23) starts a new fight. If the step after the fight (or after when none:
    the route frame following the segment for segmented full runs, the terminal frame at game end) has ended without a win it is a loss with final HP 0, otherwise the next step's HP is used.
    Each full-run segment starts at route choice and is sent before route choice, so fights never span segments; fights whose next step is unclear (stuck, missing HP) get no label."""
    n = len(obs)
    m = np.zeros(n, bool); win = np.zeros(n, np.float32); hp = np.zeros(n, np.float32)

    def h(o, i: int) -> int:
        hd = getattr(o, "header", None)
        return int(hd[i]) if hd is not None and len(hd) > i else 0
    i = 0
    while i < n:
        if not h(obs[i], 11):
            i += 1; continue
        key = (h(obs[i], 7), h(obs[i], 23)); j = i
        while j + 1 < n and h(obs[j + 1], 11) and (h(obs[j + 1], 7), h(obs[j + 1], 23)) == key:
            j += 1
        nxt = obs[j + 1] if j + 1 < n else after
        if nxt is not None and not getattr(nxt, "stuck", False) and getattr(nxt, "hp", None) is not None:
            lost = bool(getattr(nxt, "done", False)) and not bool(getattr(nxt, "victory", False))
            end = 0 if lost else int(nxt.hp)
            for k in range(i, j + 1):
                m[k] = True; win[k] = 0.0 if lost else 1.0
                hp[k] = float(np.clip((int(obs[k].hp) - end) / max(int(obs[k].max_hp), 1), -1.0, 1.0))
        i = j + 1
    return m, win, hp


def _enemy_left(o) -> float:
    """Fraction of max HP remaining on living enemies (as tools/sim_pimc.enemy_left); 0 if there are no enemy records."""
    ti, tf = getattr(o, "tok_ints", None), getattr(o, "tok_feats", None)
    if ti is None or tf is None or not len(ti):
        return 0.0
    k = (ti[:, 0] == int(TokenKind.CREATURE)) & (tf[:, 5] == 0) & (tf[:, 3] > 0)
    hp, mx = float(tf[k, 0].sum()), float(tf[k, 1].sum())
    return hp / mx if mx > 0 else 0.0


_FH_LABELS = [0]        # readout horizon fh_h when the candidate future-readout head (model.future_head) is on (set at actor start); 0 = no labels


def future_labels(obs: list, values, rewards, boot: float, after, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Labels for the candidate future-readout head (Fool decision record 25): per step [has label], [readouts H steps after taking this step]. Combat steps only (header 11),
    fights split as in combat_aux_labels. Step t's window is t ... e, e = min(t + H − 1, last step of the fight):
      0 window advantage: sum of rewards[t..e] + terminal value − values[t] (terminal value: values[e+1] if the window ends before the fight; if the fight ends within the window, the value of the step after the fight,
        0 if the game ended, boot if the next step is outside this segment -- same as bootstrapping fight endings with the post-fight value);
      1 HP change / this step's max HP; 2 change in enemy HP-remaining fraction (terminal 0 if the fight is won within the window, the fight's last step if lost); 3 won within; 4 lost within.
    Fights whose next step is unclear (stuck, missing HP) get no label."""
    n = len(obs)
    m = np.zeros(n, bool); y = np.zeros((n, 5), np.float32)
    if not n or H <= 0:
        return m, y

    def h(o, i: int) -> int:
        hd = getattr(o, "header", None)
        return int(hd[i]) if hd is not None and len(hd) > i else 0
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(rewards, np.float64))])
    left = [None] * n
    i = 0
    while i < n:
        if not h(obs[i], 11):
            i += 1; continue
        key = (h(obs[i], 7), h(obs[i], 23)); j = i
        while j + 1 < n and h(obs[j + 1], 11) and (h(obs[j + 1], 7), h(obs[j + 1], 23)) == key:
            j += 1
        nxt = obs[j + 1] if j + 1 < n else after
        if nxt is not None and not getattr(nxt, "stuck", False) and getattr(nxt, "hp", None) is not None:
            lost = bool(getattr(nxt, "done", False)) and not bool(getattr(nxt, "victory", False))
            v_end = 0.0 if bool(getattr(nxt, "done", False)) else (float(values[j + 1]) if j + 1 < n else float(boot))
            for k in range(i, j + 1):
                if left[k] is None:
                    left[k] = _enemy_left(obs[k])
            for t in range(i, j + 1):
                e = min(t + H - 1, j)
                mx = max(int(obs[t].max_hp), 1)
                if e < j:
                    o2 = obs[e + 1]
                    y[t] = (cum[e + 1] - cum[t] + float(values[e + 1]) - float(values[t]), (int(o2.hp) - int(obs[t].hp)) / mx,
                            left[e + 1] - left[t], 0.0, 0.0)
                else:
                    hp_end = 0 if lost else int(nxt.hp)
                    l_end = left[j] if lost else 0.0
                    y[t] = (cum[j + 1] - cum[t] + v_end - float(values[t]), (hp_end - int(obs[t].hp)) / mx, l_end - left[t],
                            0.0 if lost else 1.0, 1.0 if lost else 0.0)
                m[t] = True
        i = j + 1
    return m, y


_CO_LABELS = [False]    # when the learner trains the sure-win outcome heads (config.co_heads), per-step data carries their labels (set at actor start)


def co_labels(obs: list, after) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Labels for the sure-win outcome heads (model.CombatOutcomeHeads): for each won full-run fight, on its first frame record
    [has label, post-fight HP / max HP at start (clipped to 0-1), potion vocab IDs at start (in frame order, padded with 0 to CO_POT_SLOTS), whether each potion was used by the end (1 / 0, −1 unknown)].
    Fights split as in combat_aux_labels; the post-fight frame is the step after the fight (or after when none); losses, stuck and missing HP get no label,
    and terminal frames at game end don't look at potions (potion labels unknown)."""
    n = len(obs)
    m = np.zeros(n, bool); hp = np.zeros(n, np.float32)
    vid = np.zeros((n, CO_POT_SLOTS), np.int64); y = np.full((n, CO_POT_SLOTS), -1.0, np.float32)

    def h(o, i: int) -> int:
        hd = getattr(o, "header", None)
        return int(hd[i]) if hd is not None and len(hd) > i else 0
    i = 0
    while i < n:
        if not h(obs[i], 11):
            i += 1; continue
        key = (h(obs[i], 7), h(obs[i], 23)); j = i
        while j + 1 < n and h(obs[j + 1], 11) and (h(obs[j + 1], 7), h(obs[j + 1], 23)) == key:
            j += 1
        nxt = obs[j + 1] if j + 1 < n else after
        if (nxt is not None and not getattr(nxt, "stuck", False) and getattr(nxt, "hp", None) is not None
                and not (bool(getattr(nxt, "done", False)) and not bool(getattr(nxt, "victory", False)))):
            m[i] = True
            hp[i] = float(np.clip(int(nxt.hp) / max(int(obs[i].max_hp), 1), 0.0, 1.0))
            vid[i] = held_potion_ids(obs[i])
            if not bool(getattr(nxt, "done", False)) and getattr(nxt, "tok_ints", None) is not None:
                end = Counter(int(x) for x in held_potion_ids(nxt) if x > 0)
                for s_, v in enumerate(vid[i]):
                    if v <= 0:
                        continue
                    kept = end.get(int(v), 0) > 0
                    if kept:
                        end[int(v)] -= 1
                    y[i, s_] = 0.0 if kept else 1.0
        i = j + 1
    return m, hp, vid, y


def _steps(t: Trajectory, boot: float, after=None) -> dict:
    """Per-step data of the unsent segment (from t.seg0); boot = value of the step after this segment (0 at game end), for bootstrapping advantages in the learner.
    after = the frame after this segment (route frame when segmenting, terminal frame at game end), for combat auxiliary head labels."""
    s = t.seg0
    aux_m, aux_win, aux_hp = combat_aux_labels(t.obs[s:], after)
    co = {}
    if _FH_LABELS[0]:       # candidate future-readout head labels (Fool decision record 25)
        fm, fy = future_labels(t.obs[s:], t.values[s:], t.rewards[s:], boot, after, _FH_LABELS[0])
        co = {"fh_m": fm, "fh_y": fy}
    if _CO_LABELS[0] and t.mode == MODE_RUN:     # sure-win outcome head labels (full-run fights only)
        cm, ch, cv, cy = co_labels(t.obs[s:], after)
        co = {**co, "co_m": cm, "co_hp": ch, "co_vid": cv, "co_y": cy}
    return {**co, "aux_m": aux_m, "aux_win": aux_win, "aux_hp": aux_hp, "mode": t.mode, "macro": np.array([t.mode == MODE_RUN and is_macro(o) for o in t.obs[s:]], bool),
            "phi": np.array(t.phi[s:], np.float32),
            "ragged": Ragged.from_obs(t.obs[s:], np.array([policy_input_mode(t, o) for o in t.obs[s:]], np.int64)),
            "actions": np.array(t.actions[s:], np.int64), "logp": np.array(t.logp[s:], np.float32),
            "logp_mu": np.array(t.logp_mu[s:], np.float32), "forced": np.array(t.forced[s:], bool), "anc": np.array(t.anc[s:], bool),
            "det": np.array(t.det[s:], bool),
            "values": np.array(t.values[s:], np.float32), "rewards": np.array(t.rewards[s:], np.float32), "vers": np.array(t.vers[s:], np.int32),
            **({"nv": nv} if np.isfinite(nv := np.array(t.nv[s:], np.float32)).any() else {}),
            "len": len(t.obs) - s, "boot": float(boot), "v_send": _cur_version[0], "t_send": time.time(), "gid": t.gid,
            "sig": np.array(t.sig[s:], np.int64), "grp": [t.spec["seed"], int(t.spec["grp"])] if t.spec.get("grp") else None,
            **({"value_probe": {"episode_id": t.probe["episode_id"], "root_id": t.probe["root_id"],
                               "split": t.probe["split"], "start": s, "segment_id": len(t.probe["segments"])}} if t.probe else {})}


def send_segment(t: Trajectory, boot: float, out_queue, rank: int, after=None) -> None:
    """Send one mid-run segment (run_segment_steps): per-step data only, not counted in game stats; outcome and full-run stats go with the last segment. after = the route frame after this segment."""
    _put(out_queue, ("traj", rank, {**_steps(t, boot, after), "segment": True, "version": t.version}))
    if t.probe:
        t.probe["segments"].append({"start": t.seg0, "end": len(t.obs), "boot": float(boot), "terminal": False})
    t.seg0 = len(t.obs)
    t.seg_fill = 0


def _finish(cfg, t: Trajectory, final, out_queue, rank: int, submit=None) -> bool:
    """Game over: add the terminal reward, package and send the trajectory; returns whether it was won."""
    win = bool(final.victory) and not final.stuck
    if not t.obs:
        if submit is not None:
            submit(None)
        return win
    if t.mode == MODE_RUN and cfg.skip_easy:     # sure-win skipping: count games and wins by category (fully real / skip-allowed) for the dashboard
        kind = "real" if t.co_real else "skip"
        t.choices[f"SKIPRUN_N:{kind}"] += 1; t.choices[f"SKIPRUN_WIN:{kind}"] += int(win)
    if t.mode == MODE_RUN:
        if t.wp_last is not None:       # win-prob potential: Φ = 0 at game end
            reward_event(t, "winprob_potential_terminal", -t.wp_last)
            t.rewards[-1] -= t.wp_last; t.wp_shaped -= t.wp_last
        if t.pg_last is not None:       # progress potential: Φ = 0 at game end (win or lose)
            reward_event(t, "progress_potential_terminal", -t.pg_last)
            t.rewards[-1] -= t.pg_last; t.pg_shaped -= t.pg_last
        if t.bv_last is not None:       # build-value potential: Φ = 0 at game end (win or lose)
            reward_event(t, "buildvalue_potential_terminal", -t.bv_last)
            t.rewards[-1] -= t.bv_last; t.bv_shaped -= t.bv_last
        if win:
            # Beating act 3's second Boss is victory: an extra milestone on top of the victory reward (since 2026-10-26, kept separate by user decision; default 0)
            t.rewards[-1] += cfg.victory_reward + cfg.act3_boss2_reward
            reward_event(t, "victory", cfg.victory_reward)
            reward_event(t, "boss3_second", cfg.act3_boss2_reward)
            # Victory HP bonus (config.victory_hp_bonus, Ironclad decision record 24): only if remaining HP on victory exceeds the threshold.
            # HP in the terminal frame is always 0 (the post-victory cutscene "kills" the player, see the comment where engine GameShim records the outcome; eval per-game hp_delta is always −0.8),
            # so use the last decision frame with HP > 0 before the end (in a won game, the frame before the killing blow in the final Boss fight; later Burning Blood healing doesn't count)
            if cfg.victory_hp_bonus:
                hp_end = next((int(o.hp) for o in reversed(t.obs) if int(o.hp) > 0), 0)
                ok = hp_end > cfg.victory_hp_margin
                t.choices["VICTORY_HP:ok" if ok else "VICTORY_HP:low"] += 1
                t.choices["VICTORY_HP:sum"] += hp_end
                if ok:
                    t.rewards[-1] += cfg.victory_hp_bonus
                    reward_event(t, "victory_hp", cfg.victory_hp_bonus)
            back = (1.0 - milestone_scale(cfg, t.version)) * t.ms_full     # phased-out milestones are paid back on victory (decision record 271), so a won game's return is unchanged
            if back:
                t.rewards[-1] += back
                reward_event(t, "milestone_back", back)
    elif t.spec.get("next_encounter"):
        # Chain practice (decision record 187): settled only on the combined result. Winning both = act finished (i.e. victory), same as a Boss win;
        # a loss gets partial credit by progress: (fights beaten + HP fraction removed in the lost fight) / 2 x boss_dmg_coef, so dying in the second fight beats dying in the first.
        # No mid-way HP or potion penalty: the value of HP and potions saved in the first fight is priced directly by the second fight's outcome
        if t.stage2 is None and int(getattr(final, "header", [0] * 24)[23]) >= 1:
            t.stage2 = len(t.obs)       # died as soon as the second fight started (no decision point): counts as reaching it, partial credit 0
        if win:
            t.rewards[-1] += cfg.win_reward + cfg.boss_win_bonus
        else:
            done = 0.0 if t.stage2 is None else 1.0
            part = boss_score(t, False, 1.0, first=t.stage2) if t.stage2 is not None and t.stage2 < len(t.obs) else \
                (0.0 if t.stage2 is not None else boss_score(t, False, 1.0))
            t.rewards[-1] += cfg.lose_reward + cfg.boss_dmg_coef * (done + part) / 2
    else:
        if win and t.spec.get("slot") == "boss":
            t.rewards[-1] += cfg.boss_win_bonus
        # No potion penalty in Boss fights (since 2026-10-25, user decision: potions are usually saved for Bosses); applies to Boss slots, real snapshots and progress-drawn Boss encounters
        is_boss = t.spec.get("slot") == "boss" or t.spec.get("room") == "Boss" or str(t.spec.get("encounter", "")).lower() == "boss"
        is_elite = t.spec.get("room") == "Elite" or str(t.spec.get("encounter", "")).lower() == "elite"
        # Lost Boss fights get partial credit by fraction of enemy HP removed (see boss_score), to differentiate among losses
        if is_boss and not win and cfg.boss_dmg_coef > 0:
            t.rewards[-1] += cfg.boss_dmg_coef * boss_score(t, False, 1.0)
        t.rewards[-1] += (cfg.win_reward if win else cfg.lose_reward) + cfg.hp_coef * (final.hp - t.hp_start) / t.max_hp \
            - (0.0 if is_boss or (cfg.elite_potion_free and is_elite) else cfg.potion_coef * t.potions)
    phi_label = None
    deck_n = None       # real-snapshot Boss practice: deck size at snapshot time (incl. curses)
    if t.label_view is not None:
        v = t.label_view
        deck_n = int(((v.tok_ints[:, 0] == TokenKind.CARD) & (v.tok_ints[:, 2] == Zone.DECK)).sum())
    if t.label_view is not None and not final.stuck:
        phi_label = {"view": Ragged.from_obs([t.label_view], np.full(1, MODE_RUN)), "act": int(t.spec["act"]),
                     "y": (boss_score(t, win, cfg.phi_dmg_weight) if not t.spec.get("next_encounter") or win       # chain: by progress over both fights
                           else cfg.phi_dmg_weight * ((t.stage2 is not None)
                                                      + (boss_score(t, False, 1.0, first=t.stage2 or 0) if (t.stage2 or 0) < len(t.obs) else 0.0)) / 2),
                     "probe": bool(t.spec.get("probe"))}
    item = {
        **_steps(t, 0.0, final),
        "shaped": t.shaped, "phi_label": phi_label, "hp_shaped": t.hp_shaped, "choices": dict(t.choices),
        "pot_wasted": t.pot_wasted, "deck_shaped": t.deck_shaped,
        "dmg_shaped": t.dmg_shaped, "pot_cost": t.pot_cost, "skip_cost": t.skip_cost, "relic_shaped": t.relic_shaped,
        "elite_fights": t.elite_fights, "elite_pots": t.elite_pots, "boss_pots": t.boss_pots, "ancient": offer_counts(t.ancient), "cards": offer_counts(t.cards),
        "reward": float(sum(t.rewards)),
        # len is the step count of this last segment (for learning), run_len the whole run's (for stats)
        "version": t.version, "win": win, "stuck": bool(final.stuck), "run_len": len(t.obs), "seconds": time.time() - t.t0,
        **({"probe_terminated": bool(getattr(final, "done", final.victory)) and not final.stuck} if t.probe else {}),
        "hp_delta": (final.hp - t.hp_start) / t.max_hp,
        # Combat curriculum
        "act": t.spec.get("act", final.act), "encounter": t.spec.get("encounter", "run"), "slot": t.spec.get("slot"),
        "room": t.spec.get("room"), "real": "player_snapshot" in t.spec, "probe": bool(t.spec.get("probe")), "deck_n": deck_n,
        "cert": t.spec.get("cert"), "second": bool(t.spec.get("second")),
        "chain": bool(t.spec.get("next_encounter")), "chain_reached": t.stage2 is not None,
        # Win-prob potential (decision record 189): this game's total shaping; for full runs (not stuck) the sampled steps, label (won) and weight (1 / steps kept on that floor)
        "wp_shaped": t.wp_shaped, "pg_shaped": t.pg_shaped, "bv_shaped": t.bv_shaped,
        "wp": [(r[0], r[1], float(win), 1.0 / len(v[1])) for v in t.wp_rows.values() for r in v[1]] if t.mode == MODE_RUN and not final.stuck else None,
        # Full run
        "floor": int(final.floor), "final_act": int(final.act), "start_act": int(t.spec.get("start_act", 0)),
        # Death cause: which fight lost games died in (keys as eval deaths; "非战斗" (non-combat) outside fights, None for wins or stuck); Bosses fought and outcomes
        "death": None if win or final.stuck or t.mode != MODE_RUN else (t.cb_key if t.cb_key and t.cb_floor == final.floor else "非战斗"),
        "bosses": t.bosses,
    }
    if submit is None:
        _put(out_queue, ("traj", rank, item))
    else:
        submit(item)
    return win
