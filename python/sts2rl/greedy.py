"""Greedy over merged equivalent actions (twelfth external review, decision record 205).

The policy gives each candidate a probability. With two identical cards in hand, "play this card" is split into two candidates, each with its own share:
two Boot Sequence at 31.7% each, End Turn 36.7%: per-candidate argmax picks End Turn, while "play a Boot Sequence" totals 63.4%.
Training samples from the distribution, so a class's total chance is its summed probability and is unaffected; only greedy play (eval, re-tests, double-Boss runs, live play) is biased.

Here candidates that are indistinguishable in the observation are merged into one class: same candidate type, action key and features; object A (card, potion, etc.) is compared by content
-- record type, vocab ID, zone, extra index, all record features, plus all attached records (disabled enchantment, affliction, cost duration, replay, copies, etc.,
with their IDs and features); object B (target creature, map node, etc.) must be the same record, not merged by content (two identical monsters in different slots are different targets).
Within the class with the largest total probability, the lowest-index candidate is executed.
"""
from __future__ import annotations

import numpy as np


def _content(o, j: int, kids: dict[int, list[int]]) -> tuple:
    """Content key of record j: type, ID, zone, extra index, all features, plus attached records (sorted by content)."""
    ti, tf = o.tok_ints, o.tok_feats
    att = tuple(sorted((int(ti[k, 0]), int(ti[k, 1]), tf[k].tobytes()) for k in kids.get(j, ())))
    return (int(ti[j, 0]), int(ti[j, 1]), int(ti[j, 2]), int(ti[j, 4]), tf[j].tobytes(), att)


def equivalence_classes(o) -> list[int]:
    """Class of each candidate (class id = the lowest candidate index in the class)."""
    n = o.num_actions
    ti = o.tok_ints
    kids: dict[int, list[int]] = {}
    for k in np.flatnonzero(ti[:, 3] >= 0):
        kids.setdefault(int(ti[k, 3]), []).append(int(k))
    ci, cf = o.cand_ints, o.cand_feats
    first: dict[tuple, int] = {}
    cls = []
    for c in range(n):
        a, b = int(ci[c, 1]), int(ci[c, 2])
        key = (int(ci[c, 0]), int(ci[c, 3]), cf[c].tobytes(), _content(o, a, kids) if a >= 0 else None, b)
        cls.append(first.setdefault(key, c))
    return cls


def merged_argmax(o, probs: np.ndarray) -> int:
    """Pick the class with the largest total probability and return its lowest-index candidate; identical to per-candidate argmax when there are no duplicates."""
    n = o.num_actions
    p = np.asarray(probs[:n], dtype=np.float64)
    cls = equivalence_classes(o)
    if len(set(cls)) == n:
        return int(np.argmax(p))
    tot = np.zeros(n)
    np.add.at(tot, np.asarray(cls), p)
    return int(np.argmax(tot))
