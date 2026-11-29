"""Content priors (since 2026-10-27, user decision): turn each entry's static attributes in the content catalog (engine/catalog/<version>/catalog.json) into a fixed feature vector,
laid out as a table by vocab ID; the model adds it to the token embedding through a zero-initialized linear map (model.content_proj).

Covers every catalog category: cards, relics, powers, monsters, potions, enchantments, afflictions, encounters, events, orbs, etc. Features:
- category; type, rarity, target, card pool (potions may have several), usage timing, encounter room type, power stacking: one one-hot bit per value;
- card keywords and tags: multi-hot;
- cost, star cost, monster HP bounds, each numeric variable (e.g. "Vigor 8"): sign-log compressed values, one slot per variable name; X cost, weak encounter: 0/1;
- effect signature (overridden game hooks, commands called, other entries referenced): one bit for each appearing at least twice in the catalog.

Feature names are sorted alphabetically, so the same catalog always yields the same table. Enchantment effect features (enchant_effects.json, decision record 180) come last,
so existing columns are not shuffled and old checkpoints' projection weights still apply (new columns are zero; see model.load_state). Rare cards and relics can borrow from similar entries, and new content from a game update gets a sensible initial representation.
"""
from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .catalog import REPO

from sts2env.gamever import GAME_VERSION

CATALOG_VERSION = GAME_VERSION      # game version from engine/game_version.txt; content priors are rebuilt from the new catalog on a version change
MIN_SIG = 2      # an effect signature needs at least this many entries to get its own bit


def _sq(x: float) -> float:
    return float(np.sign(x) * np.log1p(abs(x)))


def _features(e: dict) -> dict[str, float]:
    f: dict[str, float] = {f"cat:{e['category']}": 1.0}
    for field in ("type", "rarity", "target", "pool", "usage", "room", "stack"):
        if isinstance(e.get(field), str):
            f[f"{field}:{e[field]}"] = 1.0
    for p in e.get("pools") or []:
        f[f"pool:{p}"] = 1.0
    for k in e.get("keywords") or []:
        f[f"kw:{k}"] = 1.0
    for t in e.get("tags") or []:
        f[f"tag:{t}"] = 1.0
    if isinstance(e.get("cost"), (int, float)) and e["cost"] >= 0:
        f["num:cost"] = _sq(e["cost"])
    if e.get("cost_x"):
        f["num:cost_x"] = 1.0
    if isinstance(e.get("star_cost"), (int, float)) and e["star_cost"] >= 0:
        f["num:star_cost"] = _sq(e["star_cost"])
    for field in ("min_hp", "max_hp"):
        if isinstance(e.get(field), (int, float)):
            f[f"num:{field}"] = _sq(e[field])
    if e.get("weak"):
        f["num:weak"] = 1.0
    for name, v in (e.get("vars") or {}).items():
        if isinstance(v, (int, float)):
            f[f"var:{name}"] = _sq(v)
    for s in e.get("signature") or []:
        f[f"sig:{s}"] = 1.0
    return f


ENCHANT_EFFECTS = Path(__file__).with_name("enchant_effects.json")


def enchant_features() -> dict[str, dict[str, float]]:
    """Enchantment key (without the ENCHANTMENT. prefix) -> {"ench:effect": value}; values sign-log compressed like the catalog's numeric variables."""
    doc = json.loads(ENCHANT_EFFECTS.read_text(encoding="utf-8"))
    return {k: {f"ench:{n}": _sq(v) for n, v in eff.items()} for k, eff in doc.items() if not k.startswith("_")}


def upgrade_features(e: dict) -> dict[str, float]:
    """How a card changes when upgraded (decision record 264; the catalog's upgrade field, exported by the engine catalog command): upgradable 1; cost and star cost deltas (raw);
    keywords added/removed by the upgrade (multi-hot); numeric variable changes (difference of sign-log values, roughly relative change), variables only present after upgrade (compressed value). Empty for non-upgradable cards."""
    up = e.get("upgrade")
    if not isinstance(up, dict):
        return {}
    f: dict[str, float] = {"up:can": 1.0}
    if not e.get("cost_x") and isinstance(e.get("cost"), (int, float)) and e["cost"] >= 0 and isinstance(up.get("cost"), (int, float)) and up["cost"] >= 0:
        if up["cost"] != e["cost"]:
            f["up:dcost"] = float(up["cost"] - e["cost"])
    if isinstance(e.get("star_cost"), (int, float)) and e["star_cost"] >= 0 and isinstance(up.get("star_cost"), (int, float)) and up["star_cost"] >= 0:
        if up["star_cost"] != e["star_cost"]:
            f["up:dstar"] = float(up["star_cost"] - e["star_cost"])
    kb, ku = set(e.get("keywords") or []), set(up.get("keywords") or [])
    for k in ku - kb:
        f[f"up:kw+:{k}"] = 1.0
    for k in kb - ku:
        f[f"up:kw-:{k}"] = 1.0
    base = e.get("vars") or {}
    for name, v in (up.get("vars") or {}).items():
        if not isinstance(v, (int, float)):
            continue
        b = base.get(name)
        if b is None:
            f[f"up:var+:{name}"] = _sq(v)
        elif v != b:
            f[f"up:dvar:{name}"] = _sq(v) - _sq(b)
    return f


@lru_cache(maxsize=4)
def content_table(vocab_size: int, version: str = CATALOG_VERSION, enchant: bool = False, upgrade: bool = False) -> tuple[tuple[str, ...], np.ndarray]:
    """Returns (feature names, table float32[vocab_size, F]); entries with vocab ID >= vocab_size are skipped, IDs absent from the catalog get a zero row.
    enchant: append the enchantment effect columns after the existing ones (False gives the original table; model config content_enchant).
    upgrade: further append the card-upgrade delta columns (decision record 264; model config content_upgrade); existing columns unchanged."""
    doc = json.loads((REPO / "engine" / "catalog" / version / "catalog.json").read_text(encoding="utf-8"))
    ents = [e for e in doc["entities"] if 0 < e.get("id", -1) < vocab_size]
    feats = {e["id"]: _features(e) for e in ents}
    sig_n = Counter(k for f in feats.values() for k in f if k.startswith("sig:"))
    names = sorted({k for f in feats.values() for k in f if not k.startswith("sig:") or sig_n[k] >= MIN_SIG})
    if enchant:
        ench = enchant_features()
        for e in ents:
            if e["category"] == "ENCHANTMENT" and e["key"].split(".", 1)[1] in ench:
                feats[e["id"]] = {**feats[e["id"]], **ench[e["key"].split(".", 1)[1]]}
        names += sorted({k for f in ench.values() for k in f})
    if upgrade:
        ups = {e["id"]: upgrade_features(e) for e in ents if e["category"] == "CARD"}
        for i, f in ups.items():
            feats[i] = {**feats[i], **f}
        names += sorted({k for f in ups.values() for k in f})
    col = {n: i for i, n in enumerate(names)}
    table = np.zeros((vocab_size, len(names)), np.float32)
    for i, f in feats.items():
        for k, v in f.items():
            if k in col:
                table[i, col[k]] = v
    return tuple(names), table


# ---------------------------------------------------------------------------------------------------------------
# Content-prior column alignment across game versions (found during the v0.113.0 upgrade, 2026-11-12)
#
# content_table feature names are the whole catalog's features sorted alphabetically, so new keywords/categories/signatures get inserted in the middle
# (v0.111.0 -> v0.113.0: 1,072 -> 1,195 columns, only the first 7 kept their position). Padding zero columns at the end
# silently misaligned old checkpoints' content_proj. So align by feature name: use the checkpoint's saved names (content_names, saved since v0.113.0),
# or for older checkpoints recompute the names from the legacy catalog whose column count matches.

LEGACY_CATALOGS = ("v0.111.0", "v0.107.1")       # catalogs used for training before feature names were saved (newest first)


@lru_cache(maxsize=32)
def content_names(vocab_size: int, version: str = CATALOG_VERSION, enchant: bool = False, upgrade: bool = False) -> tuple[str, ...]:
    """content_table feature names (cached per version)."""
    return content_table(vocab_size, version, enchant, upgrade)[0]


def legacy_content_names(n_cols: int, vocab_size: int, enchant: bool, upgrade: bool) -> tuple[str, ...] | None:
    """Old checkpoint without feature names: find the legacy-catalog names whose count matches (current enchant/upgrade switches first, then other combinations); None if none match."""
    for ver in LEGACY_CATALOGS:
        if not (REPO / "engine" / "catalog" / ver / "catalog.json").exists():
            continue
        for e, u in dict.fromkeys([(enchant, upgrade), (True, True), (True, False), (False, False), (False, True)]):
            names = content_names(vocab_size, ver, e, u)
            if len(names) == n_cols:
                return names
    return None


def remap_columns(t, old: tuple[str, ...], new: tuple[str, ...]):
    """Move dim 1 (content-prior feature columns) from the old order to the new one by name: same-name columns are copied, new columns are 0, columns gone in the new version are dropped.
    t may be weights, Adam first/second moments, Muon momentum, or an EMA. Returns (new tensor, number of matched columns)."""
    idx = {n: i for i, n in enumerate(old)}
    out = t.new_zeros(t.shape[0], len(new))
    pairs = [(j, idx[n]) for j, n in enumerate(new) if n in idx]
    if pairs:
        dst, src = zip(*pairs)
        out[:, list(dst)] = t[:, list(src)]
    return out, len(pairs)
