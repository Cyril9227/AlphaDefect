"""Build value model (2026-11-03, decision record 252, case two): at each out-of-combat decision, estimate the probability of winning the run from the current build.
Offline training and validation live in tools/buildvalue.py; this module holds the shared parts: input encoding (expand), network (make_model),
inputs taken directly from an observation (obs_row, the same records replay.describe uses), and the frozen estimator used by actors (Estimator).

Inputs are build-related only: deck (each card split by upgrade: id x 2 + upgraded), relics, potions, plus act, floor, HP, max HP, gold, decision type; no in-combat state.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from sts2env.protocol import TokenKind, Zone

V = 2304                    # vocab size (same as tools/winprob)
N_KIND = 13


def expand(r) -> tuple:
    """Compact row (act, floor, HP, max HP, gold, decision type, deck, relics, potions) -> training row (0, act, floor, HP fraction, numeric inputs, deck, relics, potions)."""
    act, floor, hp, mhp, gold, d, deck, rel, pot = r
    mhp = max(1, mhp)
    n_up = sum(x & 1 for x in deck)
    kind = [0.0] * N_KIND; kind[min(d, N_KIND - 1)] = 1.0
    scal = [act == 0, act == 1, act == 2, floor / 50, hp / mhp, hp / 100, mhp / 100, gold / 300,
            len(deck) / 40, n_up / max(1, len(deck)), len(rel) / 20, len(pot) / 5] + kind
    return (0, act, floor, hp / mhp, [float(x) for x in scal], list(deck), list(rel), list(pot))


def obs_row(o) -> tuple | None:
    """One observation -> compact row; None in combat (only used for out-of-combat decisions).
    Same extraction as replay.describe: global record g[0] act, g[1] floor, g[3] gold, g[4] HP, g[5] max HP, g[13] in combat;
    deck = cards in the deck zone (feature 3 = upgrade count), relics/potions from the own zone; decision type = header[1]."""
    ti, tf = o.tok_ints, o.tok_feats
    kind, vid, zone = ti[:, 0], ti[:, 1], ti[:, 2]
    g = tf[int(np.argmax(kind == TokenKind.GLOBAL))]
    if g[13]:
        return None
    deck = [min(int(vid[j]), V - 1) * 2 + (tf[j, 3] > 0) for j in np.flatnonzero((kind == TokenKind.CARD) & (zone == Zone.DECK))]
    rel = [min(int(vid[j]), V - 1) for j in np.flatnonzero((kind == TokenKind.RELIC) & (zone == Zone.ALLY))]
    pot = [min(int(vid[j]), V - 1) for j in np.flatnonzero((kind == TokenKind.POTION) & (zone == Zone.ALLY))]
    return (int(g[0]), int(g[1]), int(round(float(g[4]))), int(round(float(g[5]))), int(round(float(g[3]))), int(o.header[1]),
            [int(x) for x in deck], rel, pot)


def make_model(n_scal: int, bags: bool, d: int, hidden: int, dropout: float) -> nn.Module:
    class BuildValue(nn.Module):
        def __init__(self):
            super().__init__()
            self.bags = bags
            extra = 0
            if bags:
                self.deck = nn.EmbeddingBag(2 * V, d, mode="sum")
                self.rel = nn.EmbeddingBag(V, d, mode="sum")
                self.pot = nn.EmbeddingBag(V, d, mode="sum")
                extra = 4 * d
            self.mlp = nn.Sequential(nn.Linear(n_scal + extra, hidden), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, scal, deck=None, rel=None, pot=None):
            x = [scal]
            if self.bags:
                ds = self.deck(deck[0], deck[1])
                x += [ds / deck[2].clamp(min=1).unsqueeze(1), ds / 20, self.rel(rel[0], rel[1]) / 5, self.pot(pot[0], pot[1]) / 2]
            return self.mlp(torch.cat(x, 1)).squeeze(1)
    return BuildValue()


def bag_tensors(lists: list[list[int]], device) -> tuple:
    """Several bags -> EmbeddingBag inputs (concatenated ids, start offset of each bag, size of each bag)."""
    off = np.zeros(len(lists), np.int64); n = 0
    for k, l in enumerate(lists):
        off[k] = n; n += len(l)
    flat = np.fromiter((x for l in lists for x in l), np.int64, count=n)
    cnt = np.asarray([len(l) for l in lists], np.float32)
    return torch.from_numpy(flat).to(device), torch.from_numpy(off).to(device), torch.from_numpy(cnt).to(device)


class Estimator:
    """Frozen build value model: compact row -> win probability. Used by actors (CPU is fine: ~100k params, a batch of dozens of rows takes under 1 ms)."""

    def __init__(self, path: str, device="cpu"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        c = blob["config"]
        self.net = make_model(c["n_scal"], True, c["dim"], c["hidden"], 0.0)
        self.net.load_state_dict(blob["state"])
        self.net.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, rows: list[tuple]) -> np.ndarray:
        if not rows:
            return np.zeros(0, np.float32)
        ex = [expand(r) for r in rows]
        sc = torch.from_numpy(np.asarray([e[4] for e in ex], np.float32)).to(self.device)
        z = self.net(sc, bag_tensors([e[5] for e in ex], self.device), bag_tensors([e[6] for e in ex], self.device),
                     bag_tensors([e[7] for e in ex], self.device))
        return torch.sigmoid(z).cpu().numpy()
