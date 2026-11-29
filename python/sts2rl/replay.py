"""Game replay records: compress a decision point's observation into a compact human-readable record (JSON-serializable; names are vocab IDs that the local player maps to in-game names).

One record per step:
  d decision type, a chosen candidate index, pr top candidates [[index, prob], ...]
  g [act, floor, HP, max HP, gold, energy, max energy, turn, in combat, room type]
  pl player {hp, m, b, p:[[power, stacks], ...]}, en enemies [{n, s, hp, m, b, al, p, mv:[[move, step, prob, damage per hit, hits], ...]}, ...]
  orb [[orb, passive, evoke], ...], orb slots os
  hand [[card, upgraded, cost (X cost = -1), playable, damage, block], ...], draw draw-pile size, disc / exh discard and exhaust piles [[card, upgraded], ...]
  rel [[relic, counter], ...], pot [[potion, slot], ...], deck [[card, upgraded], ...] (out of combat only)
  map [[row, col, type, visited, current, reachable, child cols...], ...] (route choice only)
  sel card-select prompt [purpose index, min, max, selected, source], sp Crystal Sphere revealed cells and remaining uses
  c candidates [[action type, A, B, key, f0, f1, f2], ...]; A / B are object descriptions [record type, id, zone, upgrade or value], null if absent
  Added from format 13 (review only, not used in training): pv on pl / en, power display values aligned with p; et end-of-turn preview (player [frost block, expected HP loss, self-damage, extra block,
  expected HP loss if random targets miss the attacker, enemies killable only via random targets], enemy [passive damage, HP plus block left, max further damage this turn, killable]),
  orbx [orb slots full, evoke value of the pushed-out orb, block from loop, other loop value], drawl draw pile contents [[card, upgraded], ...] (sorted by ID, not the real order),
  cx cards with enchantment or affliction [[zone, card, upgraded, enchantment, enchant stacks, affliction, affliction stacks], ...], rt route summary [[node type, rows to Boss, to rest site, to shop, min elites before next rest, min fights], ...]
  shop shop shelf {g gold, full potion slots full, it [[kind 0 card 1 relic 2 potion 3 removal, id, price, in stock, affordable, upgraded, removals used], ...]} (shop only, engine extra info)
"""
from __future__ import annotations

import numpy as np

from sts2env.protocol import TokenKind, Zone

_DECK_ZONES = (Zone.DECK,)


def _i(x) -> int:
    return int(round(float(x)))


def _obj(o, j: int):
    """Short description of record j: [type, id, zone, upgrade count (card) / value (option) / row-col (map node)]."""
    if j < 0:
        return None
    k, vid, z = (int(v) for v in o.tok_ints[j, :3])
    f = o.tok_feats[j]
    extra = 0
    if k == TokenKind.CARD:
        extra = _i(f[3])
    elif k == TokenKind.OPTION:
        extra = [_i(f[0]), int(o.tok_ints[j, 4])]     # value, attached relic (identifies which relic an Ancient's (e.g. Neow's) option offers)
    elif k == TokenKind.MAP_NODE:
        extra = [_i(f[0]), _i(f[1])]
    elif k == TokenKind.CREATURE:
        extra = _i(o.tok_ints[j, 4])
    return [k, vid, z, extra]


_SHOP_KIND = {"CARD": 0, "RELIC": 1, "POTION": 2, "REMOVAL": 3}
_VOCAB: dict | None = None


def _vocab_index() -> dict:
    """Vocab key -> id (shop items come from the engine by key; replays store ids)."""
    global _VOCAB
    if _VOCAB is None:
        from .catalog import Catalog
        _VOCAB = {k: i for i, k in enumerate(Catalog().vocab)}
    return _VOCAB


def describe(o, action: int, probs: np.ndarray) -> dict:
    ti, tf = o.tok_ints, o.tok_feats
    kind, vid, zone, owner = ti[:, 0], ti[:, 1], ti[:, 2], ti[:, 3]
    g = tf[np.flatnonzero(kind == TokenKind.GLOBAL)[0]]
    in_combat = bool(g[13])
    r: dict = {"d": int(o.header[1]), "a": int(action),
               "g": [_i(g[0]), _i(g[1]), _i(g[4]), _i(g[5]), _i(g[3]), _i(g[6]), _i(g[7]), _i(g[9]), int(in_combat), _i(g[14])]}
    top = np.argsort(-probs)[:5]
    r["pr"] = [[int(k), round(float(probs[k]), 3)] for k in top if probs[k] >= 0.005]

    powers: dict[int, list] = {}
    pvals: dict[int, list] = {}
    for j in np.flatnonzero(kind == TokenKind.POWER):
        powers.setdefault(int(owner[j]), []).append([int(vid[j]), _i(tf[j, 0])])
        pvals.setdefault(int(owner[j]), []).append(_i(tf[j, 2]))
    moves: dict[int, list] = {}
    for j in np.flatnonzero(kind == TokenKind.MOVE):
        moves.setdefault(int(owner[j]), []).append([int(vid[j]), _i(tf[j, 0]), round(float(tf[j, 1]), 2), _i(tf[j, 5]), _i(tf[j, 4])])
    if in_combat:
        en = []
        for j in np.flatnonzero(kind == TokenKind.CREATURE):
            f = tf[j]
            if f[5]:
                r["pl"] = {"hp": _i(f[0]), "m": _i(f[1]), "b": _i(f[2]), "p": powers.get(int(j), []), "pv": pvals.get(int(j), []),
                           "et": [round(float(x), 1) for x in f[16:20]]}
                st = np.flatnonzero((kind == TokenKind.COMBAT_STAT) & (owner == j))
                if len(st):
                    fs = tf[st[0]]
                    r["pl"]["et"] += [round(float(fs[13]), 1), _i(fs[14])]
                    r["orbx"] = [_i(fs[15]), _i(fs[16]), _i(fs[17]), _i(fs[18])]
            elif zone[j] == Zone.ENEMY:
                en.append({"n": int(vid[j]), "s": int(ti[j, 4]), "hp": _i(f[0]), "m": _i(f[1]), "b": _i(f[2]), "al": int(f[3]),
                           "p": powers.get(int(j), []), "pv": pvals.get(int(j), []), "mv": moves.get(int(j), []),
                           "et": [round(float(x), 1) for x in f[16:20]],
                           "it": [_i(f[6]), _i(f[7]), [int(x) for x in f[9:16]]]})
        r["en"] = en
        r["orb"] = [[int(vid[j]), _i(tf[j, 1]), _i(tf[j, 2])] for j in np.flatnonzero(kind == TokenKind.ORB)]
        r["os"] = _i(g[10])
        cards = kind == TokenKind.CARD
        r["hand"] = [[int(vid[j]), _i(tf[j, 3]), _i(tf[j, 0]) if not tf[j, 1] else -1, _i(tf[j, 4]), _i(tf[j, 5]), _i(tf[j, 6])]
                     for j in np.flatnonzero(cards & (zone == Zone.HAND))]
        top = cards & (zone >= Zone.DRAW_TOP1) & (zone <= Zone.DRAW_TOP3)
        r["draw"] = int((cards & (zone == Zone.DRAW)).sum() + top.sum())
        r["drawl"] = [[int(vid[j]), _i(tf[j, 3])] for j in np.flatnonzero(cards & (zone == Zone.DRAW))]
        # Observation format 20 (Regent): stars, hand star costs (-1 if none, -2 for star-X), draw-pile top cards known to the player (from the top, [card, upgraded]); omitted if absent
        if int(o.header[0]) >= 20:
            r["star"] = _i(g[8])
            r["hstar"] = [-2 if tf[j, 1] == 2 else _i(tf[j, 2]) for j in np.flatnonzero(cards & (zone == Zone.HAND))]
        if top.any():
            r["top"] = [[int(vid[j]), _i(tf[j, 3])] for j in np.flatnonzero(top)]
        r["disc"] = [[int(vid[j]), _i(tf[j, 3])] for j in np.flatnonzero(cards & (zone == Zone.DISCARD))]
        r["exh"] = [[int(vid[j]), _i(tf[j, 3])] for j in np.flatnonzero(cards & (zone == Zone.EXHAUST))]
    else:
        r["deck"] = [[int(vid[j]), _i(tf[j, 3])] for j in np.flatnonzero((kind == TokenKind.CARD) & (zone == Zone.DECK))]
    cx = []
    for j in np.flatnonzero((kind == TokenKind.CARD) | (kind == TokenKind.SELECTED_CARD)):
        aff = powers.get(int(j))
        if ti[j, 4] or aff:
            cx.append([int(zone[j]), int(vid[j]), _i(tf[j, 3]), int(ti[j, 4]), _i(tf[j, 13]), aff[0][0] if aff else 0, aff[0][1] if aff else 0])
    if cx:
        r["cx"] = cx
    rt = np.flatnonzero(kind == TokenKind.ROUTE_SUMMARY)
    if len(rt):
        r["rt"] = [[int(vid[j]), _i(tf[j, 0]), _i(tf[j, 16]), _i(tf[j, 17]), _i(tf[j, 18]), _i(tf[j, 19])] for j in rt]
    r["rel"] = [[int(vid[j]), _i(tf[j, 0]) if tf[j, 1] else -1] for j in np.flatnonzero((kind == TokenKind.RELIC) & (zone == Zone.ALLY))]
    # Completion (eleventh external review, decision record 204): rel and cx stay as-is (the win-rate model reads them); also record all relic features (counter, wax, disabled, active, triggered this fight,
    # melt order, etc., record features 0-7) and every attached record of each card (disabled enchantment, affliction, cost duration, replay, copies, Mad Science, etc., each with power-record features 0-6), so the observation can be fully audited
    r["relx"] = [[int(vid[j])] + [_i(x) for x in tf[j, :8]] for j in np.flatnonzero((kind == TokenKind.RELIC) & (zone == Zone.ALLY))]
    cxa = []
    for j in np.flatnonzero((kind == TokenKind.CARD) | (kind == TokenKind.SELECTED_CARD)):
        att = [[int(vid[k])] + [_i(x) for x in tf[k, :7]] for k in np.flatnonzero((kind == TokenKind.POWER) & (owner == j))]
        if att:
            cxa.append([int(zone[j]), int(vid[j]), _i(tf[j, 3]), att])
    if cxa:
        r["cxa"] = cxa
    r["pot"] = [[int(vid[j]), _i(tf[j, 0])] for j in np.flatnonzero((kind == TokenKind.POTION) & (zone == Zone.ALLY))]
    mp = np.flatnonzero(kind == TokenKind.MAP_NODE)
    if len(mp) and int(o.header[1]) == 11:
        r["map"] = [[_i(tf[j, 0]), _i(tf[j, 1]), int(vid[j]), _i(tf[j, 2]), _i(tf[j, 4]), _i(tf[j, 5]), _i(tf[j, 6]), _i(tf[j, 7]), _i(tf[j, 8])] for j in mp]
    sp = np.flatnonzero(kind == TokenKind.SELECT_PROMPT)
    if len(sp):
        f = tf[sp[0]]
        purpose = next((k for k in range(7) if f[k]), -1)
        r["sel"] = [purpose, _i(f[7]), _i(f[8]), _i(f[9]), int(vid[sp[0]])]
    cells = np.flatnonzero((kind == TokenKind.SPHERE_CELL) & (tf[:, 19] == 0))     # since format 15 there is also a list of not-yet-revealed items (19 = 1); those are not revealed cells
    if len(cells):
        r["sp"] = [len(cells), _i(tf[cells[0], 15])]
    # Shop: the whole shelf (engine extra info, including unaffordable, blocked by full slots, and sold out), for replay display only
    shop = (o.extra or {}).get("shop") if getattr(o, "extra", None) else None
    if shop:
        idx = _vocab_index()
        r["shop"] = {"g": int(shop.get("gold", 0)), "full": int(bool(shop.get("slots_full"))),
                     "it": [[_SHOP_KIND.get(x["k"], -1), idx.get(x.get("id") or "", -1), int(x["cost"]), int(bool(x["stock"])), int(bool(x["gold"])),
                             int(x.get("up", 0)), int(bool(x.get("used")))] for x in shop.get("items", [])]}
    ci, cf = o.cand_ints, o.cand_feats
    r["c"] = [[int(ci[k, 0]), _obj(o, int(ci[k, 1])), _obj(o, int(ci[k, 2])), int(ci[k, 3]), _i(cf[k, 0]), _i(cf[k, 1]), _i(cf[k, 2])]
              for k in range(o.num_actions)]
    return r
