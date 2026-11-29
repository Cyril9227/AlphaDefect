"""Win-probability potential during training (since 2026-10-29, decision record 189): a small win-probability model trained alongside the main model, used for potential-based shaping of full runs.

Potential Φ(s) = coefficient x the model's predicted win probability; each full-run step's reward gets Φ(next) − Φ(this), with Φ = 0 at game end,
so the run total is −Φ(start), independent of the policy: the optimal policy is unchanged (potential-based shaping); it just tells the policy earlier whether a step made winning more or less likely.

Model and features as in tools/winprob/winprob.py (the offline live win-rate model used by the stream sidebar); offline weights can be loaded as initialization.
Features are computed directly from observations (not via replay describe); in combat the deck carries over from the latest out-of-combat one. Online training uses only the win head:
label = whether this run was eventually won (training samples from the policy, so the win rate is lower than greedy eval).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sts2env.protocol import TokenKind, Zone

ROOM_MONSTER, ROOM_ELITE, ROOM_BOSS = 1, 2, 3
BAGS = ("deck", "rel", "pot", "pow", "en")
N_SCALAR = 29
WIN_HEAD = 2        # the win head among three outputs (the others, winning the current fight and beating the next Boss, are unused online)


def checkpoint(o) -> tuple[int, int, int]:
    """When to compute the potential: every out-of-combat decision (floor, 0, decision type) and the first decision of each combat turn (floor, turn, -1).
    Φ is updated only at these points with no shaping in between: the run total is still −Φ(start), the optimal policy is unchanged, and it costs about a third of computing every step."""
    g = o.tok_feats[int(np.argmax(o.tok_ints[:, 0] == TokenKind.GLOBAL))]
    return (int(g[1]), int(g[9]), -1) if g[13] else (int(g[1]), 0, int(o.header[1]))


def deck_of(o) -> list[int] | None:
    """Out-of-combat deck (vocab ids); None in combat (carry over the latest out-of-combat one)."""
    ti = o.tok_ints
    g = o.tok_feats[np.flatnonzero(ti[:, 0] == TokenKind.GLOBAL)[0]]
    if g[13]:
        return None
    return [int(x) for x in ti[(ti[:, 0] == TokenKind.CARD) & (ti[:, 2] == Zone.DECK), 1]]


def features(o, deck: list[int], n_up: int = 0) -> tuple[list[float], dict[str, list[int]]]:
    """One observation -> (numeric features, vocab ids per bag), equivalent to featurize_step in tools/winprob/winprob.py.
    n_up is the number of upgraded cards in the deck (recorded with deck out of combat)."""
    ti, tf = o.tok_ints, o.tok_feats
    kind, vid, zone, owner = ti[:, 0], ti[:, 1], ti[:, 2], ti[:, 3]
    g = tf[int(np.argmax(kind == TokenKind.GLOBAL))].tolist()
    act, floor, hp, mhp, gold = int(g[0]), int(g[1]), g[4], max(1.0, g[5]), g[3]
    en_, en_max, turn, fight, room = g[6], g[7], g[9], bool(g[13]), int(g[14])
    en_ids, e_hp, e_m, e_b, dmg, blk, pows, hand, draw = [], 0.0, 0.0, 0.0, 0.0, 0.0, [], 0, 0
    if fight:
        cr = kind == TokenKind.CREATURE
        en_mask = cr & (zone == Zone.ENEMY) & (tf[:, 3] > 0)
        idx = np.flatnonzero(en_mask)
        if len(idx):
            en_ids = vid[idx].tolist(); e_hp = float(tf[idx, 0].sum()); e_m = float(np.maximum(1.0, tf[idx, 1]).sum()); e_b = float(tf[idx, 2].sum())
            mv = (kind == TokenKind.MOVE) & (tf[:, 0] == 0)                 # incoming damage: step 0 of move intents, probability-weighted (damage per hit x hits)
            mv &= np.isin(owner, idx)
            if mv.any():
                f = tf[mv]
                dmg = float((f[:, 1] * np.maximum(0.0, f[:, 5]) * np.maximum(1.0, f[:, 4])).sum())
        me = np.flatnonzero(cr & (tf[:, 5] > 0))
        if len(me):
            blk = float(tf[me[0], 2])
            pows = vid[(kind == TokenKind.POWER) & (owner == me[0])].tolist()
        cards = kind == TokenKind.CARD
        hand, draw = int((cards & (zone == Zone.HAND)).sum()), int((cards & ((zone == Zone.DRAW) | ((zone >= Zone.DRAW_TOP1) & (zone <= Zone.DRAW_TOP3)))).sum())
    ally = zone == Zone.ALLY
    rel = vid[(kind == TokenKind.RELIC) & ally].tolist()
    pot = vid[(kind == TokenKind.POTION) & ally].tolist()
    ne = len(en_ids)
    scal = [act == 0, act == 1, act == 2, floor / 50, hp / mhp, hp / 100, mhp / 100, gold / 300, en_ / 5, en_max / 5,
            room == ROOM_MONSTER, room == ROOM_ELITE, room == ROOM_BOSS, room not in (ROOM_MONSTER, ROOM_ELITE, ROOM_BOSS), fight,
            turn / 10 if fight else 0.0, blk / 50 if fight else 0.0, ne / 5, e_hp / e_m if ne else 0.0, e_hp / 300, e_b / 50,
            dmg / 50, min(3.0, dmg / max(1.0, hp)), hand / 10 if fight else 0.0, draw / 30 if fight else 0.0,
            len(deck) / 40, n_up / max(1, len(deck)), len(rel) / 20, len(pot) / 5]
    return [float(x) for x in scal], {"deck": deck, "rel": rel, "pot": pot, "pow": pows, "en": en_ids}


def upgraded(o) -> int:
    ti, tf = o.tok_ints, o.tok_feats
    return int(((ti[:, 0] == TokenKind.CARD) & (ti[:, 2] == Zone.DECK) & (tf[:, 3] > 0)).sum())


def collate(rows: list[tuple[list[float], dict]], device) -> dict:
    """Rows -> model inputs (bags flattened to 1D, plus each item's sample index)."""
    out = {"scal": torch.from_numpy(np.asarray([r[0] for r in rows], np.float32).reshape(len(rows), N_SCALAR)).to(device)}
    for b in BAGS:
        lists = [r[1][b] for r in rows]
        lens = np.fromiter(map(len, lists), np.int64, len(lists))
        ids = np.fromiter(itertools.chain.from_iterable(lists), np.int64, int(lens.sum()))
        out[f"{b}_id"] = torch.from_numpy(ids).to(device)
        out[f"{b}_row"] = torch.from_numpy(np.repeat(np.arange(len(rows)), lens)).to(device)
    return out


class WinProb(nn.Module):
    """Same as WinProb in tools/winprob/winprob.py (same parameter names, offline weights load directly)."""

    def __init__(self, vocab_size: int = 2304, d: int = 16, hidden: int = 64, dropout: float = 0.0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(6 * d + N_SCALAR, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, b: dict) -> torch.Tensor:
        B, d = b["scal"].shape[0], self.emb.embedding_dim
        s = {}
        for k in BAGS:
            e = self.emb(b[f"{k}_id"].clamp(0, self.emb.num_embeddings - 1))
            s[k] = e.new_zeros(B, d).index_add_(0, b[f"{k}_row"], e)
        cnt = torch.bincount(b["deck_row"], minlength=B).clamp(min=1).to(s["deck"].dtype)[:, None]
        x = torch.cat([self.drop(torch.cat([s["deck"] / cnt, s["deck"] / 20, s["rel"] / 10, s["pot"], s["pow"] / 5, s["en"]], -1)), b["scal"]], -1)
        return self.mlp(x)


def build(args: dict | None = None) -> WinProb:
    a = dict(vocab_size=2304, d=32, hidden=128, dropout=0.2) | (args or {})
    return WinProb(**a)


@torch.no_grad()
def predict(net: WinProb, rows: list, device) -> np.ndarray:
    """Win probability."""
    if not rows:
        return np.zeros(0, np.float32)
    net.eval()
    return torch.sigmoid(net(collate(rows, device))[:, WIN_HEAD].float()).cpu().numpy()


def train_step(net: WinProb, opt, rows: list, y: np.ndarray, w: np.ndarray, device) -> float:
    """One online training step: win head only, log loss weighted by sample weight (each run's floors sum to 1)."""
    net.train()
    z = net(collate(rows, device))[:, WIN_HEAD]
    yt, wt = torch.tensor(y, dtype=torch.float32, device=device), torch.tensor(w, dtype=torch.float32, device=device)
    loss = (F.binary_cross_entropy_with_logits(z, yt, reduction="none") * wt).sum() / wt.sum().clamp(min=1e-6)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    net.eval()
    return float(loss.item())
