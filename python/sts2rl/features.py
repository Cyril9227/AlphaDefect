"""Collate a batch of variable-length observations into network inputs.

Attention runs only over "core records": global, creatures, hand, play area, choice area, orbs, potions, map nodes, options.
Draw, discard and exhaust piles, deck and owned relics are pooled per zone; powers are added to their creature; move intents are added to their monster through a separate projection.
A candidate referencing a non-core record (e.g. picking from the discard pile) uses that record's own embedding.

Records and candidates are not padded but concatenated across the batch into 1D; only core records entering attention are padded per batch to [B, K].
Full-run decks and piles are long, so padding to the longest would inflate the embedding tensor several times and waste most memory and compute on padding.
Indices and weights for pooling, power ownership and privileged pooling are all precomputed here in numpy.
Attention is grouped by core-record count with each group padded only to its own longest: map decisions have 60-70 core records (map nodes) while most others have about ten,
so padding the whole batch to the longest would multiply attention cost several times.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, DecisionKind, Obs, TokenKind, Zone

# Pooling slots: 0 draw pile, 1 discard pile, 2 exhaust pile, 3 deck, 4 owned relics, 5 powers (not pooled; added to their creature)
N_POOLS = 5
ROOM_BOSS = 3  # RoomType.Boss in global observation feature 14.
POOL_OF_ZONE = {Zone.DRAW: 0, Zone.DISCARD: 1, Zone.EXHAUST: 2, Zone.DECK: 3}


# Extended attention for out-of-combat frames (decision record 262, ModelConfig.macro_attend): in out-of-combat frames the deck, owned relics, this act's encounter pool and unaffordable shop items also enter attention as core records;
# in any frame, records directly referenced by candidates (e.g. picking from discard/draw pile in combat) also enter attention
# (the original pooling slots and global-record paths are kept); each out-of-combat frame also gets a synthesized act-Boss record at the end (kind BOSS_REF, vocab ID = Boss encounter, feature 0 = which Boss).
# ATTEND is collate_ragged's default, set by PolicyValueNet from config when building; collated batches record the value used and the forward pass checks it, raising on mismatch
ATTEND = False
BOSS_REF = 18


# Decision type for deck-scoring state views (deck_view): matches no engine decision; lets the network tell "score a state" from "make a decision"
DECK_VIEW = 13


def deck_view(o: Obs) -> Obs:
    """Deck-scoring input: keep only the player's own state (global, character, deck, relics, potions); drop map, options, offered cards and candidates.
    The same state gives the same input whether paused at route choice, card pick or shop; only used out of combat."""
    k, z = o.tok_ints[:, 0], o.tok_ints[:, 2]
    keep = ((k == TokenKind.GLOBAL) | ((k == TokenKind.CREATURE) & (z == Zone.ALLY)) | ((k == TokenKind.CARD) & (z == Zone.DECK))
            | (((k == TokenKind.RELIC) | (k == TokenKind.POTION)) & (z == Zone.ALLY)))
    ti, tf = o.tok_ints[keep].copy(), o.tok_feats[keep].copy()
    ti[:, 3] = -1
    tf[ti[:, 0] == TokenKind.GLOBAL, 14:22] = 0         # current room type and selection count vary by decision, not by state (format 29's new columns 22-29 are not included)
    h = o.header.copy(); h[1] = DECK_VIEW; h[2] = int(keep.sum()); h[3] = 0
    return Obs(h, ti, tf, o.tok_priv[keep].copy(), np.zeros((0, CAND_INTS), np.int32), np.zeros((0, CAND_FEATS), np.float32))


def token_role(kind: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """Role of each record: -5 pre-generated run content (privileged, value head only), -4 encounter pool (added to global record, no attention), -3 move intent (added to its monster),
    -2 powers and combat counters (added to their creature), 0..4 pooling slots, -1 core."""
    role = np.full(kind.shape, -1, dtype=np.int64)
    card = kind == TokenKind.CARD
    for z, slot in POOL_OF_ZONE.items():
        role[card & (zone == z)] = slot
    role[(kind == TokenKind.RELIC) & (zone == Zone.ALLY)] = 4
    role[(kind == TokenKind.POWER) | (kind == TokenKind.COMBAT_STAT)] = -2      # combat counters (format 11) are added to their creature like powers
    role[kind == TokenKind.MOVE] = -3
    role[kind == TokenKind.ENCOUNTER_POOL] = -4
    role[kind == TokenKind.FUTURE_CONTENT] = -5
    role[kind == TokenKind.ORACLE] = -6         # oracle records (decision record 280), also value head only
    return role


def fut_code(tf: np.ndarray) -> np.ndarray:
    """Position code of pre-generated run content records (kind 17): feature 0 after which act (0-2), 1 category (0-4), 2 order within category (0-7), 3 weak-pool slot,
    combined into one code in 0 .. FUT_CODES-1 (model.FUT_CODES = 3 x 5 x 8 x 2). Features are raw (uncompressed)."""
    off = np.clip(np.rint(tf[:, 0]), 0, 2).astype(np.int64)
    cat = np.clip(np.rint(tf[:, 1]), 0, 4).astype(np.int64)
    order = np.clip(np.rint(tf[:, 2]), 0, 7).astype(np.int64)
    weak = (tf[:, 3] > 0.5).astype(np.int64)
    return ((off * 5 + cat) * 8 + order) * 2 + weak


def _pad_cf(cf: np.ndarray) -> np.ndarray:
    """Pad candidate features to CAND_FEATS columns: frames of format 18 and earlier (old actors, stored observations) have 8 per candidate, 12 from format 19 (decision record 227)."""
    return cf if cf.shape[1] >= CAND_FEATS else np.pad(cf, ((0, 0), (0, CAND_FEATS - cf.shape[1])))


def squash(x: np.ndarray) -> np.ndarray:
    """Sign-log compress all numeric features so large values like HP and damage do not dominate."""
    # Clip to ±1e4 first (a downed Waterfall Giant has 999,999,999 HP, ~20.7 compressed vs a normal max of ~7; only affects such absurd values)
    return np.sign(x) * np.log1p(np.minimum(np.abs(x), 1e4))


@dataclass
class Batch:
    """B = steps, S = total records in the batch, C = total candidates, K = max core count, M = max candidates."""
    tok_ints: np.ndarray      # [S, 5]
    tok_feats: np.ndarray     # [S, 16] (compressed)
    pw_src: np.ndarray        # [P] power records (batch indices)
    pw_dst: np.ndarray        # [P] their owning creatures (batch indices)
    mv_src: np.ndarray        # [V] move intent records (batch indices)
    mv_dst: np.ndarray        # [V] their owning monsters (batch indices)
    pool_tok: np.ndarray      # [Q] records going into pooling slots
    pool_dst: np.ndarray      # [Q] pooling slot (step x N_POOLS + slot)
    pool_cnt: np.ndarray      # [B, N_POOLS] records per slot
    core_idx: np.ndarray      # [B, K] core records (batch indices, padded with 0)
    core_mask: np.ndarray     # [B, K]
    cand_ints: np.ndarray     # [C, 5]
    cand_feats: np.ndarray    # [C, 4]
    cand_step: np.ndarray     # [C] owning step
    cand_slot: np.ndarray     # [C] index among this step's candidates
    cand_a: np.ndarray        # [C] position of record A in the concatenated table "context reprs [S] + record embeddings [S]" (core records use the former); -1 if none
    cand_b: np.ndarray        # [C]
    has_cand: np.ndarray      # [B] step has candidates
    draw_tok: np.ndarray      # [D] draw-pile records (for privileged pooling)
    draw_step: np.ndarray     # [D]
    draw_w: np.ndarray        # [D] weights by true position, larger at the top
    draw_wsum: np.ndarray     # [B]
    decision: np.ndarray      # [B]
    mode: np.ndarray          # [B] 0 combat curriculum, 1 full run
    macro: np.ndarray         # [B] out-of-combat decisions in full runs (route, card pick, event, shop, rest site), using separate policy and value heads
    glob_tok: np.ndarray      # [G] global records (batch indices)
    glob_boss: np.ndarray     # [G, 2] act Boss and second Boss of their step (vocab IDs, 0 if none)
    width: int                # M
    groups: list              # attention groups: [(step indices, max core count in group), ...]
    # Format 11 privileged (value head only): pre-rolled next normal and elite fights on the global record, simulated next monster move (move record privileged features 0 = 1, 1 = 1)
    # Format 14: this act's encounter history for the global record's step (header 18-22): normal and elite fight counts, weak-pool normal fights left (compressed), latest normal and elite fight (vocab IDs)
    glob_hist: np.ndarray = None      # [G, 3]
    glob_last: np.ndarray = None      # [G, 2]
    # Format 15: Bosses beaten and remaining this act (header 24, 25; combat-mode Boss practice uses the actual number of fights this time)
    glob_stage: np.ndarray = None     # [G, 2]
    # Format 16: can draw mid-play (header 26), free hand slots / 10 (header 27); older frames assume drawable and slots from hand size (decision record 204)
    glob_draw: np.ndarray = None      # [G, 2]
    glob_shop: np.ndarray = None      # [G, 2] format 17: shop removals / 5, next removal price / 300
    glob_v18: np.ndarray = None       # [G, 2] format 18: unclaimed card rewards / 3, nominal next-turn draw / 10
    glob_v19: np.ndarray = None       # [G, 2] format 19: hand cards retained to next turn / 10, cards actually entering hand next turn / 10 (decision record 227)
    # Format 16: relic received from the relic trader (vocab ID in option record feature 15; features get squashed, so the raw value is passed separately; decision record 205)
    gain_tok: np.ndarray = None       # [Q] option records (batch indices)
    gain_id: np.ndarray = None        # [Q]
    # Format 15: encounter pool records (batch indices) and the global record of their step (batch indices)
    enc_src: np.ndarray = None        # [E]
    enc_dst: np.ndarray = None        # [E]
    priv_enc: np.ndarray = None       # [G, 2] encounter vocab IDs
    priv_enc_step: np.ndarray = None  # [G]
    roll_tok: np.ndarray = None       # [R] move records (batch indices)
    roll_step: np.ndarray = None      # [R]
    # Pre-generated run content (decision record 259, privileged, value head only): kind-17 records (batch indices), step, position code, per-step averaging weight (1 / records in the step)
    fut_tok: np.ndarray = None        # [F]
    fut_step: np.ndarray = None       # [F]
    fut_code: np.ndarray = None       # [F]
    fut_w: np.ndarray = None          # [F]
    # Oracle records (decision record 280, privileged, value head only): kind-20 records (batch indices), step, category x order code, subtype, per-step averaging weight
    orc_tok: np.ndarray = None        # [O]
    orc_step: np.ndarray = None       # [O]
    orc_slot: np.ndarray = None       # [O]
    orc_sub: np.ndarray = None        # [O]
    orc_w: np.ndarray = None          # [O]
    attend: bool = False              # whether collation used extended out-of-combat attention (decision record 262); checked against ModelConfig.macro_attend in forward

    act3_boss_combat: np.ndarray | None = None

    def to(self, device, *, policy_indices=False):
        import torch

        def move(array):
            return torch.from_numpy(array).to(device, non_blocking=True)

        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                out[k] = move(v)
            elif k == "groups":
                out[k] = [(move(i), kg) for i, kg in v]
            else:
                out[k] = v
        if policy_indices:
            # These masks are known before the transfer. CUDA nonzero would stall each encoder pass.
            macro = self.macro[self.cand_step]
            out["candidate_rows"] = (move(np.flatnonzero(~macro)), move(np.flatnonzero(macro)))
            out["core_positions"] = [
                move(np.stack(np.nonzero(self.core_mask[rows, :width]))) for rows, width in self.groups
            ]
        return out


@dataclass
class Ragged:
    """Concatenated form of a set of observations: arrays laid end to end, delimited by offsets. Can be sent across processes directly; collation is fully vectorized."""
    header: np.ndarray        # [N, 24] int32 (padded with 0 when parsing frames of format 13 and earlier)
    tok_ints: np.ndarray      # [ΣT, 5]
    tok_feats: np.ndarray     # [ΣT, 16]
    tok_priv: np.ndarray      # [ΣT, 2]
    tok_off: np.ndarray       # [N+1]
    cand_ints: np.ndarray     # [ΣM, 5]
    cand_feats: np.ndarray    # [ΣM, 4]
    cand_off: np.ndarray      # [N+1]
    mode: np.ndarray | None = None   # [N] game mode: 0 combat curriculum, 1 full run (filled in by the actor)

    def __len__(self) -> int:
        return self.header.shape[0]

    @staticmethod
    def from_obs(obs_list: list[Obs], mode: np.ndarray | None = None) -> "Ragged":
        tl = np.array([0] + [o.tok_ints.shape[0] for o in obs_list]); cl = np.array([0] + [o.cand_ints.shape[0] for o in obs_list])
        r = Ragged(np.stack([o.header for o in obs_list]),
                      np.concatenate([o.tok_ints for o in obs_list]), np.concatenate([o.tok_feats for o in obs_list]),
                      np.concatenate([o.tok_priv for o in obs_list]), np.cumsum(tl),
                      np.concatenate([o.cand_ints for o in obs_list]), np.concatenate([_pad_cf(o.cand_feats) for o in obs_list]), np.cumsum(cl))
        r.mode = np.zeros(len(obs_list), np.int64) if mode is None else np.asarray(mode, np.int64)
        return r

    def modes(self) -> np.ndarray:
        return self.mode if self.mode is not None else np.zeros(len(self), np.int64)

    @staticmethod
    def concat(parts: list["Ragged"]) -> "Ragged":
        def offs(key):
            out, base = [np.zeros(1, np.int64)], 0
            for p in parts:
                o = getattr(p, key)
                out.append(o[1:] + base); base += o[-1]
            return np.concatenate(out)
        return Ragged(np.concatenate([_pad_header(p.header) for p in parts]),
                      np.concatenate([p.tok_ints for p in parts]), np.concatenate([p.tok_feats for p in parts]),
                      np.concatenate([p.tok_priv for p in parts]), offs("tok_off"),
                      np.concatenate([p.cand_ints for p in parts]), np.concatenate([_pad_cf(p.cand_feats) for p in parts]), offs("cand_off"),
                      np.concatenate([p.modes() for p in parts]))

    def drop_kind(self, kind: int) -> "Ragged":
        """Drop one kind of record (e.g. kind-17 pre-generated run content), updating header record counts and offsets. Only for kinds output last in each step (the engine writes them last),
        so other records keep their in-step indices and candidate / owner references stay valid."""
        keep = self.tok_ints[:, 0] != kind
        if keep.all():
            return self
        step = np.repeat(np.arange(len(self)), np.diff(self.tok_off))
        n = np.bincount(step[keep], minlength=len(self))
        h = self.header.copy(); h[:, 2] = n
        return Ragged(h, self.tok_ints[keep], self.tok_feats[keep], self.tok_priv[keep], np.concatenate([[0], np.cumsum(n)]),
                      self.cand_ints, self.cand_feats, self.cand_off, self.modes())

    def select(self, idx: np.ndarray) -> "Ragged":
        """Take steps idx (any order), returning a new concatenated form."""
        def positions(offsets):
            starts = offsets[idx]
            lengths = offsets[idx + 1] - starts
            selected = np.concatenate(([0], np.cumsum(lengths)))
            source = np.arange(selected[-1]) + np.repeat(starts - selected[:-1], lengths)
            return source, selected

        tokens, tok_off = positions(self.tok_off)
        candidates, cand_off = positions(self.cand_off)
        return Ragged(self.header[idx], self.tok_ints[tokens], self.tok_feats[tokens],
                      self.tok_priv[tokens], tok_off, self.cand_ints[candidates],
                      self.cand_feats[candidates], cand_off, self.modes()[idx])


CORE_BUCKETS = (12, 24, 48)     # core-count upper bounds of attention groups; the last group is unbounded
MIN_GROUPED = 256               # small batches (actor inference) are not grouped: extra small kernel calls would be slower


def _pad_header(h: np.ndarray) -> np.ndarray:
    """Old actors send shorter headers (18 columns up to format 13, 24 in format 14): pad with 0 to HEADER_INTS; new act encounter history and Boss counts treated as absent."""
    return h if h.shape[1] >= HEADER_INTS else np.pad(h, ((0, 0), (0, HEADER_INTS - h.shape[1])))


def _add_boss_refs(r: Ragged) -> Ragged:
    """Append act-Boss records at the end of out-of-combat frames (another for the second Boss if any): placed last in the step so other records keep their in-step indices and references stay valid."""
    N = len(r)
    mac = macro_rows(r.header, r.modes())
    ids = r.header[:, 16:18].astype(np.int64) * mac[:, None]
    add = (ids > 0).sum(1)
    if not add.any():
        return r
    n_old = np.diff(r.tok_off); n_new = n_old + add
    off = np.concatenate([[0], np.cumsum(n_new)])
    S = int(off[-1])
    ti = np.zeros((S, r.tok_ints.shape[1]), r.tok_ints.dtype); tf = np.zeros((S, r.tok_feats.shape[1]), r.tok_feats.dtype)
    tp = np.zeros((S, r.tok_priv.shape[1]), r.tok_priv.dtype)
    step_o = np.repeat(np.arange(N), n_old)
    dst = off[step_o] + (np.arange(len(step_o)) - r.tok_off[step_o])
    ti[dst] = r.tok_ints; tf[dst] = r.tok_feats; tp[dst] = r.tok_priv
    for j in (0, 1):
        st = np.flatnonzero(ids[:, j] > 0)
        pos = off[st] + n_old[st] + (ids[st, :j] > 0).sum(1)
        ti[pos, 0] = BOSS_REF; ti[pos, 1] = ids[st, j]; ti[pos, 2] = Zone.NONE; ti[pos, 3] = -1; tf[pos, 0] = j
    h = r.header.copy(); h[:, 2] = n_new
    return Ragged(h, ti, tf, tp, off, r.cand_ints, r.cand_feats, r.cand_off, r.modes())


def collate_ragged(r: Ragged, attend: bool | None = None) -> Batch:
    """Fully vectorized collation (no per-item Python loop). attend: extended out-of-combat attention (decision record 262); None uses ATTEND (set from config when building the network)."""
    if r.header.shape[1] < HEADER_INTS:
        r = dataclasses.replace(r, header=_pad_header(r.header))
    attend = ATTEND if attend is None else attend
    if attend:
        r = _add_boss_refs(r)
    N = len(r)
    n_tok = np.diff(r.tok_off); n_cand = np.diff(r.cand_off)
    S, M = len(r.tok_ints), max(1, int(n_cand.max(initial=0)))
    step_t = np.repeat(np.arange(N), n_tok); loc_t = np.arange(S) - r.tok_off[step_t]
    role = token_role(r.tok_ints[:, 0], r.tok_ints[:, 2])
    is_core = role == -1
    if attend:      # out-of-combat frames: deck, owned relics, encounter pool, unaffordable items (power-kind, feature 17 = 1) and synthesized Boss records also enter attention, original routes kept
        k, z = r.tok_ints[:, 0], r.tok_ints[:, 2]
        is_core = is_core | (macro_rows(r.header, r.modes())[step_t] & (((k == TokenKind.CARD) & (z == Zone.DECK)) | ((k == TokenKind.RELIC) & (z == Zone.ALLY))
                                                                        | (k == TokenKind.ENCOUNTER_POOL) | ((k == TokenKind.POWER) & (r.tok_feats[:, 17] > 0))
                                                                        | (k == BOSS_REF)))
        # every record directly referenced by a candidate enters attention (when picking from discard/draw/exhaust in combat, candidates previously had only the card's own embedding, no context)
        sc = np.repeat(np.arange(N), np.diff(r.cand_off))
        for col in (1, 2):
            a = r.cand_ints[:, col].astype(np.int64); ok = (a >= 0) & (a < np.diff(r.tok_off)[sc])
            is_core[r.tok_off[sc[ok]] + a[ok]] = True
    core_cum = np.cumsum(is_core)
    core_before = np.concatenate([[0], core_cum])[r.tok_off[:-1]]          # cumulative core count before each step
    core_rank = core_cum - 1 - core_before[step_t]
    n_core = np.bincount(step_t[is_core], minlength=N) if S else np.zeros(N, np.int64)
    K = max(1, int(n_core.max(initial=0)))
    core_idx = np.zeros((N, K), np.int64); core_mask = np.zeros((N, K), bool)
    core_idx[step_t[is_core], core_rank[is_core]] = np.flatnonzero(is_core); core_mask[step_t[is_core], core_rank[is_core]] = True
    # powers -> owning creature (owner is an in-step index)
    owner = r.tok_ints[:, 3].astype(np.int64)
    pw = np.flatnonzero((role == -2) & (owner >= 0) & (owner < n_tok[step_t]))
    pw_dst = r.tok_off[step_t[pw]] + owner[pw]
    mv = np.flatnonzero((role == -3) & (owner >= 0) & (owner < n_tok[step_t]))
    mv_dst = r.tok_off[step_t[mv]] + owner[mv]
    # pooling slots
    pool_tok = np.flatnonzero(role >= 0)
    pool_dst = step_t[pool_tok] * N_POOLS + role[pool_tok]
    pool_cnt = np.bincount(pool_dst, minlength=N * N_POOLS).reshape(N, N_POOLS).astype(np.float32)
    # candidates and references: core records reference their context repr (position = batch index), others their own embedding (position S + batch index)
    glob = np.where(is_core, np.arange(S), S + np.arange(S))
    step_c = np.repeat(np.arange(N), n_cand); loc_c = np.arange(len(step_c)) - r.cand_off[step_c]
    def ref(col):
        a = r.cand_ints[:, col].astype(np.int64)
        g = np.clip(r.tok_off[step_c] + a, 0, max(S - 1, 0))
        return np.where(a >= 0, glob[g] if S else -1, -1)
    # privileged pooling for the value network: draw pile weighted by true position
    draw = np.flatnonzero(role == 0)
    draw_w = np.exp(-4.0 * r.tok_priv[draw, 0]).astype(np.float32)
    draw_wsum = np.maximum(np.bincount(step_t[draw], weights=draw_w, minlength=N), 1e-6).astype(np.float32)
    glob_tok = np.flatnonzero(r.tok_ints[:, 0] == TokenKind.GLOBAL)
    glob_of = np.full(N, -1, np.int64); glob_of[step_t[glob_tok]] = glob_tok
    boss_combat = np.zeros(N, dtype=bool)
    rows = step_t[glob_tok]
    boss_combat[rows] = ((r.header[rows, 6] == 2) & (r.header[rows, 11] != 0)
                         & (r.header[rows, 1] == DecisionKind.COMBAT) & (r.tok_feats[glob_tok, 14] == ROOM_BOSS))
    enc = np.flatnonzero(role == -4); enc_dst = glob_of[step_t[enc]]; enc = enc[enc_dst >= 0]; enc_dst = enc_dst[enc_dst >= 0]
    roll = np.flatnonzero((r.tok_ints[:, 0] == TokenKind.MOVE) & (r.tok_priv[:, 1] > 0) & (r.tok_priv[:, 0] > 0.5))
    fut = np.flatnonzero(role == -5)
    fut_n = np.bincount(step_t[fut], minlength=N)
    orc = np.flatnonzero(role == -6)
    orc_n = np.bincount(step_t[orc], minlength=N)
    otf = r.tok_feats[orc]      # raw (uncompressed): 0 category, 1 order, 2 subtype
    return Batch(r.tok_ints.astype(np.int64), squash(r.tok_feats).astype(np.float32), pw, pw_dst, mv, mv_dst, pool_tok, pool_dst, pool_cnt,
                 core_idx, core_mask, r.cand_ints.astype(np.int64), squash(r.cand_feats).astype(np.float32), step_c, loc_c,
                 ref(1), ref(2), n_cand > 0, draw, step_t[draw], draw_w, draw_wsum,
                 r.header[:, 1].astype(np.int64), r.modes().astype(np.int64), macro_rows(r.header, r.modes()),
                 glob_tok, r.header[step_t[glob_tok], 16:18].astype(np.int64), M, _groups(n_core, K),
                 glob_hist=squash(r.header[step_t[glob_tok], 18:21].astype(np.float32)),
                 glob_last=r.header[step_t[glob_tok], 21:23].astype(np.int64),
                 glob_stage=r.header[step_t[glob_tok], 24:26].astype(np.float32),
                 glob_draw=_draw_feats(r, step_t, glob_tok),
                 glob_shop=_shop_feats(r, step_t, glob_tok),
                 glob_v18=_v18_feats(r, step_t, glob_tok),
                 glob_v19=_v19_feats(r, step_t, glob_tok),
                 gain_tok=(gt := np.flatnonzero((r.tok_ints[:, 0] == TokenKind.OPTION) & (r.tok_feats[:, 15] > 0))),
                 gain_id=np.rint(r.tok_feats[gt, 15]).astype(np.int64),
                 enc_src=enc, enc_dst=enc_dst,
                 priv_enc=np.rint(r.tok_priv[glob_tok, :2]).astype(np.int64), priv_enc_step=step_t[glob_tok],
                 roll_tok=roll, roll_step=step_t[roll],
                 fut_tok=fut, fut_step=step_t[fut], fut_code=fut_code(r.tok_feats[fut]),
                 fut_w=(1.0 / np.maximum(fut_n[step_t[fut]], 1)).astype(np.float32),
                 orc_tok=orc, orc_step=step_t[orc],
                 orc_slot=(np.clip(np.rint(otf[:, 0]), 0, 11) * 4 + np.clip(np.rint(otf[:, 1]), 0, 3)).astype(np.int64),
                 orc_sub=np.clip(np.rint(otf[:, 2]), 0, 31).astype(np.int64),
                 orc_w=(1.0 / np.maximum(orc_n[step_t[orc]], 1)).astype(np.float32), attend=bool(attend),
                 act3_boss_combat=boss_combat)


def _draw_feats(r: Ragged, step_t: np.ndarray, glob_tok: np.ndarray) -> np.ndarray:
    """Format 16 effective draw (decision record 204): [can draw mid-play, free hand slots / 10], [1, 0] out of combat.
    Frames of format 15 and earlier (from before the live bridge's engine update, or old queued trajectories) lack these; assume drawable and slots = 10 - hand size, not "draw forbidden"."""
    h = r.header[step_t[glob_tok]]
    old = h[:, 0] < 16
    hand = (r.tok_ints[:, 0] == TokenKind.CARD) & (r.tok_ints[:, 2] == Zone.HAND)
    n_hand = np.bincount(step_t[hand], minlength=len(r))[step_t[glob_tok]]
    can = np.where(old, 1, h[:, 26]).astype(np.float32)
    space = np.where(old, np.maximum(0, 10 - n_hand), h[:, 27]) * (h[:, 11] > 0)
    return np.stack([can, space.astype(np.float32) / 10.0], 1)


def _shop_feats(r: Ragged, step_t: np.ndarray, glob_tok: np.ndarray) -> np.ndarray:
    """Format 17 shop removal (fifteenth external review, decision record 209): [removals so far / 5, next removal price / 300]; 0 for format 16 and earlier (goes through the zero-init projection)."""
    h = r.header[step_t[glob_tok]]
    new = (h[:, 0] >= 17)[:, None]
    return np.where(new, h[:, 28:30].astype(np.float32) / np.array([5.0, 300.0], np.float32), 0.0).astype(np.float32)


def _v18_feats(r: Ragged, step_t: np.ndarray, glob_tok: np.ndarray) -> np.ndarray:
    """Format 18 (decision record 210): [unclaimed card rewards / 3, nominal next-turn draw / 10]; 0 for format 17 and earlier (zero-init projection)."""
    h = r.header[step_t[glob_tok]]
    new = (h[:, 0] >= 18)[:, None]
    return np.where(new, h[:, 30:32].astype(np.float32) / np.array([3.0, 10.0], np.float32), 0.0).astype(np.float32)


def _v19_feats(r: Ragged, step_t: np.ndarray, glob_tok: np.ndarray) -> np.ndarray:
    """Format 19 (decision record 227): [hand cards retained to next turn / 10, cards actually entering hand next turn / 10]; 0 for format 18 and earlier (zero-init projection)."""
    h = r.header[step_t[glob_tok]]
    new = (h[:, 0] >= 19)[:, None]
    return np.where(new, h[:, 32:34].astype(np.float32) / 10.0, 0.0).astype(np.float32)


def macro_rows(header: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """Out-of-combat decisions in a full run: not in combat and not of the combat, end or stuck types (consistent with actor.is_macro)."""
    return (modes == 1) & (header[:, 11] == 0) & ~np.isin(header[:, 1], [DecisionKind.COMBAT, DecisionKind.GAME_OVER, DecisionKind.STUCK])


def _groups(n_core: np.ndarray, K: int) -> list:
    if len(n_core) < MIN_GROUPED:
        return [(np.arange(len(n_core)), K)]
    bucket = np.searchsorted(np.array(CORE_BUCKETS), n_core)
    out = []
    for g in np.unique(bucket):
        idx = np.flatnonzero(bucket == g)
        out.append((idx, max(1, int(n_core[idx].max()))))
    return out


def collate(obs_list: list[Obs]) -> Batch:
    return collate_ragged(Ragged.from_obs(obs_list))
