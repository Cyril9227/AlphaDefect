"""Observation frame parsing. Layout matches engine/Sts2Headless/Engine/Observation.cs; bump FORMAT_VERSION on both sides when changing it."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

FORMAT_VERSION = 19     # format 19 (decision record 227): per-candidate block and end-of-turn HP-loss preview, actual cards drawn next turn, unaffordable shop items.
# Format history (formats >= 20 are per character; others stay 19, byte-identical):
# 18 (record 210): all unclaimed card and other rewards on reward/card-select screens, real ? room odds, reroll pool, next-turn draw count.
# 17 (record 209): shop removal count and next price, power order, return-to-hand eligibility, whether an iteration can still trigger this turn.
# 16 (records 204-206): effective draws, info shown by event options, pre-rest healing, membership discount prices, conveyor dish count.
# 13 only added records and previously-zero feature slots, so format-12 frames still parse (new info is 0).
# 20 (Regent, 2026-11-06): layout as 19; known draw-pile top (zones 16-18), star costs incl. star-X, X-cost attack hit previews, relic 8 / power 8-11 data, star combat stats.
# 21 (Silent, 2026-11-08): format 20 plus enemy poison records 12-13, trap/poison candidates 4-8, combat-count subtype 2.
# 22 (Ironclad, Necrobinder, 2026-11-08): format 21 plus Osty end-of-turn preview and powers, self-damage/summon in candidate 10, Doom records 12-13,
#    on-play damage/block effects in candidates 4-8, thorns reflection, ethereal end-of-turn exhaust, combat-count subtype 3.
# 23 (Silent v2, 2026-11-10): forked from 21; candidates 10-11 account for weak/strength-down, enemy damage growth and poison kills. Silent default; "obs_format": 21 still works.
# 24 (Fool, game v0.113.0, 2026-11-12): format 23 plus Doom 12-13 and Fool-specific counters (arrows, melodies, sorrow), pierce records 12-13.
# 25 (Fool v2, 2026-11-13): Fool on-play damage/block in candidates 4-8, end-of-turn preview of autoplay and pet hits, pet powers in own zone.
# 26 (Fool v3, 2026-11-13): candidate features 12 -> 14 (12: energy gained now, 13: cards entering hand after this step); other formats padded with 0.
# 27 (Fool v4, 2026-11-14): record features 20 -> 22 (hand cards: 20 glows gold, 21 glows red, from CardModel.ShouldGlowGold / ShouldGlowRed).
# 28 (Ironclad v2, 2026-11-17): format 27 plus the Ironclad/Necrobinder content of format 22. Layout as 27. Ironclad then Necrobinder default; 22 and 27 still selectable.
# 29 (all characters, 2026-11-20, spec R3-格式29规格.md): format 28 plus fixes;
# record features 22 -> 30 (new 22-29 numbered per record type), candidate features 14 -> 20 (new 14-19 numbered separately in/out of combat), header unchanged
COMPAT_VERSIONS = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29)
FORMAT_REGENT = 20
FORMAT_SILENT = 21
FORMAT_IRON_NECRO = 22
FORMAT_SILENT2 = 23
FORMAT_FOOL = 24
FORMAT_FOOL2 = 25
FORMAT_FOOL3 = 26
FORMAT_FOOL4 = 27
FORMAT_IRON2 = 28
FORMAT_ALL = 29
FORMAT_BY_CHARACTER = {"REGENT": FORMAT_REGENT, "SILENT": FORMAT_SILENT2, "IRONCLAD": FORMAT_ALL, "NECROBINDER": FORMAT_IRON2,
                       "FOOL": FORMAT_FOOL4}


def format_for(character: str) -> int:
    """Observation format for this character's frames (matches the engine's per-character table in Observation.FormatFor): Regent 20, Silent 23, Ironclad 29, Necrobinder 28, Fool 27, others 19."""
    return FORMAT_BY_CHARACTER.get(character, FORMAT_VERSION)
HEADER_INTS = 34
HEADER_INTS_V18 = 32     # header length in format 18 (19 added 32, 33: hand cards retained to next turn, cards actually entering hand next turn; record 227)
HEADER_INTS_V17 = 30     # header length in format 17 (18 added 30, 31: unclaimed card rewards, nominal next-turn draw; record 210)
HEADER_INTS_V16 = 28     # header length in format 16 (17 added 28, 29: shop removal count, next removal price; record 209)
HEADER_INTS_V15 = 26     # header length in format 15 (16 added 26, 27: can draw mid-play, free hand slots; record 204)
HEADER_INTS_V14 = 24     # header length in format 14 (15 added 24, 25: Bosses beaten / remaining this act)
HEADER_INTS_V13 = 18     # header length in format 13 and earlier; padded with 0 to HEADER_INTS when parsing
TOK_INTS, TOK_FEATS, TOK_PRIV = 5, 30, 2
TOK_FEATS_V28 = 22      # formats 27, 28: 22 features per record (29 added 22-29)
TOK_FEATS_V26 = 20      # format 26 and earlier: 20 features per record (27 added 20, 21: hand gold / red glow)


def tok_feats_n(ver: int) -> int:
    """Features per record in this format's frames (for tools parsing raw bytes; parse always pads to TOK_FEATS)."""
    return TOK_FEATS if ver >= 29 else TOK_FEATS_V28 if ver >= 27 else TOK_FEATS_V26
CAND_INTS, CAND_FEATS = 5, 20
CAND_FEATS_V28 = 14     # formats 26-28: 14 features per candidate (29 added 14-19)
CAND_FEATS_V25 = 12     # formats 19-25: 12 features per candidate (26 added 12, 13: energy gained now, cards entering hand after)
CAND_FEATS_V18 = 8      # format 18 and earlier: 8 features per candidate (19 added 8-11: immediate block, frost passive change, expected HP loss if ending turn after this step, HP left)


class DecisionKind(IntEnum):
    STUCK = 0
    COMBAT = 1
    CARD_SELECT = 2
    CARD_REWARD = 3
    BUNDLE = 4
    REWARDS = 5
    EVENT = 6
    REST_SITE = 7
    SHOP = 8
    TREASURE = 9
    MINIGAME = 10
    MAP = 11
    GAME_OVER = 12


class ActionKind(IntEnum):
    NONE = 0
    END_TURN = 1
    PLAY_CARD = 2
    USE_POTION = 3
    DISCARD_POTION = 4
    SELECT_CARD = 5
    CONFIRM_SELECTION = 6
    PICK_CARD_REWARD = 7
    CARD_REWARD_ALT = 8
    PICK_BUNDLE = 9
    TAKE_REWARD = 10
    LEAVE = 11
    EVENT_OPTION = 12
    REST_OPTION = 13
    BUY = 14
    MAP_MOVE = 15
    PICK_RELIC = 16
    SKIP_RELIC = 17
    MINIGAME_CELL = 18


class TokenKind(IntEnum):
    PAD = 0
    GLOBAL = 1
    CREATURE = 2
    POWER = 3
    CARD = 4
    RELIC = 5
    POTION = 6
    ORB = 7
    MAP_NODE = 8
    OPTION = 9
    MOVE = 10       # monster move intent (since format 3); owner record is the monster
    SPHERE_CELL = 11  # revealed Crystal Sphere cell (since format 4), only in the minigame decision
    SELECT_PROMPT = 12  # card-select prompt (since format 5), only in card-select decisions
    SELECTED_CARD = 13  # already-selected card on the select screen (since format 5)
    ROUTE_SUMMARY = 14  # route summary (since format 7): one per currently reachable node at map decisions, only when reset has route_summary
    COMBAT_STAT = 15    # combat counters (since format 11): player per-turn and per-fight counts, multi-form monster form; owner is the creature
    ENCOUNTER_POOL = 16  # encounter pool (since format 15): each encounter in this act's pools, times fought, still in the bag, chance of being next; global record only
    FUTURE_CONTENT = 17  # pre-generated run content (decision record 259, format unchanged): only in full-run out-of-combat frames when reset has privileged and future_content; privileged, value head only
    ORACLE = 20     # oracle records (decision record 280, format unchanged): only in full-run out-of-combat frames when reset has privileged and oracle -- upcoming card rewards, potions, elite relics, relic bag, ? room outcomes; privileged, value head only


class Zone(IntEnum):
    NONE = 0
    ALLY = 1
    ENEMY = 2
    HAND = 3
    DRAW = 4
    DISCARD = 5
    EXHAUST = 6
    DECK = 7
    OFFER = 8
    PLAY = 9
    PACK1 = 10      # cards of pack 1 on the card-pack screen (since format 6)
    PACK2 = 11      # cards of pack 2
    UPGRADE_PREVIEW = 12    # upgraded version of a card in upgrade selection (since format 9; candidate object B)
    REWARD_GROUP1 = 13      # option record and cards of the 1st card reward in this reward group (since format 18)
    REWARD_GROUP2 = 14      # 2nd
    REWARD_GROUP3 = 15      # 3rd and later
    DRAW_TOP1 = 16          # format 20: 1st known draw-pile card (put on top, not yet drawn or shuffled; excluded from the draw-pile summary, a core record)
    DRAW_TOP2 = 17          # 2nd
    DRAW_TOP3 = 18          # 3rd and later


@dataclass
class Obs:
    """Observation at one decision point. tok_* are entity records, cand_* candidates; tok_priv is hidden information, for the value network only."""
    header: np.ndarray            # int32[18]
    tok_ints: np.ndarray          # int32[n, 5]: kind, vocab ID, zone, owner record, extra ID
    tok_feats: np.ndarray         # float32[n, TOK_FEATS] (20-21 padded with 0 for frames before format 27)
    tok_priv: np.ndarray          # float32[n, 2]
    cand_ints: np.ndarray         # int32[m, 5]: action type, record A, record B, vocab ID, reserved
    cand_feats: np.ndarray        # float32[m, 4]
    labels: list[str] = field(default_factory=list)
    extra: dict | None = None     # when a full-run reset has snapshots: route frames carry "snapshot" (player snapshot JSON text), combat-start frames carry "combat"

    @property
    def decision(self) -> DecisionKind: return DecisionKind(int(self.header[1]))
    @property
    def num_actions(self) -> int: return int(self.header[3])
    @property
    def done(self) -> bool: return bool(self.header[4])
    @property
    def victory(self) -> bool: return bool(self.header[5])
    @property
    def act(self) -> int: return int(self.header[6])
    @property
    def floor(self) -> int: return int(self.header[7])
    @property
    def hp(self) -> int: return int(self.header[8])
    @property
    def max_hp(self) -> int: return int(self.header[9])
    @property
    def gold(self) -> int: return int(self.header[10])
    @property
    def in_combat(self) -> bool: return bool(self.header[11])
    @property
    def combats_won(self) -> int: return int(self.header[12])
    @property
    def steps(self) -> int: return int(self.header[13])
    @property
    def stuck(self) -> bool: return bool(self.header[15])
    @property
    def bosses(self) -> tuple[int, int]:
        """Vocab IDs of this act's Boss and second Boss (0 if none); in combat mode only present when fighting a Boss."""
        return int(self.header[16]), int(self.header[17])


def _pad_features(values: np.ndarray, width: int) -> np.ndarray:
    if values.shape[1] >= width:
        return values
    padded = np.zeros((len(values), width), dtype=values.dtype)
    padded[:, :values.shape[1]] = values
    return padded


def parse(buf: bytes) -> Obs:
    ver = int(np.frombuffer(buf, dtype=np.int32, count=1)[0])
    if ver not in COMPAT_VERSIONS:
        raise ValueError(f"Observation format mismatch: engine {ver}, Python {FORMAT_VERSION}")
    nh = HEADER_INTS if ver >= 19 else HEADER_INTS_V18 if ver == 18 else HEADER_INTS_V17 if ver == 17 else HEADER_INTS_V16 if ver == 16 else HEADER_INTS_V15 if ver == 15 else HEADER_INTS_V14 if ver == 14 else HEADER_INTS_V13
    a = np.zeros(HEADER_INTS, np.int32); a[:nh] = np.frombuffer(buf, dtype=np.int32, count=nh)
    n, m = int(a[2]), int(a[3])
    off = nh * 4

    def take(dtype, count, shape):
        nonlocal off
        arr = np.frombuffer(buf, dtype=dtype, count=count, offset=off).reshape(shape)
        off += count * 4
        return arr

    tok_ints = take(np.int32, n * TOK_INTS, (n, TOK_INTS))
    ntf = tok_feats_n(ver)
    tok_feats = _pad_features(take(np.float32, n * ntf, (n, ntf)), TOK_FEATS)
    tok_priv = take(np.float32, n * TOK_PRIV, (n, TOK_PRIV))
    cand_ints = take(np.int32, m * CAND_INTS, (m, CAND_INTS))
    ncf = CAND_FEATS if ver >= 29 else CAND_FEATS_V28 if ver >= 26 else CAND_FEATS_V25 if ver >= 19 else CAND_FEATS_V18
    cand_feats = _pad_features(take(np.float32, m * ncf, (m, ncf)), CAND_FEATS)
    label_len = int(np.frombuffer(buf, dtype=np.int32, count=1, offset=off)[0])
    off += 4
    labels = json.loads(buf[off:off + label_len].decode("utf-8")) if label_len else []
    off += label_len
    extra = None
    if len(buf) >= off + 4:
        extra_len = int(np.frombuffer(buf, dtype=np.int32, count=1, offset=off)[0])
        extra = json.loads(buf[off + 4:off + 4 + extra_len].decode("utf-8"))
    return Obs(a, tok_ints, tok_feats, tok_priv, cand_ints, cand_feats, labels, extra)
