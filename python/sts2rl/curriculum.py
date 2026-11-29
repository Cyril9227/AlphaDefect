"""Combat curriculum: generates CombatSpecs (steps 1-2 of section 5.2 of the technical roadmap).

Each fight randomly draws: act, encounter category, deck (starter deck + cards drawn by rarity, random upgrades, random removal of basic cards),
relics, potions, starting HP. "Progress" 0->1 controls deck size and the share of later encounters, adjusted by the trainer based on performance.
A fixed share of Boss slots (boss_fraction) ignores progress, with decks sized "as at the end of the act"; see _boss.
Step 3 (decks and states actually reached by the full-run policy): Boss slots and per-act normal/elite practice (real_fractions) prefer real snapshots saved from full runs; see SnapshotPools.
Random builds (mix_fraction) use random end-of-act-size decks. Progress-based fights only fill the remaining share.
Some real-snapshot Boss practice uses mid-run (route-choice) snapshots, whose results label the deck-scoring head; see SnapshotPools.probe.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .catalog import Catalog

# Starter deck per character (game CharacterModel.StartingDeck, v0.111.0)
STARTING_DECK = {
    "DEFECT": ["STRIKE_DEFECT"] * 4 + ["DEFEND_DEFECT"] * 4 + ["ZAP", "DUALCAST"],
    "REGENT": ["STRIKE_REGENT"] * 4 + ["DEFEND_REGENT"] * 4 + ["FALLING_STAR", "VENERATE"],
    # Silent (Silent.StartingDeck): Strike x5, Defend x5, Neutralize, Survivor
    "SILENT": ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5 + ["NEUTRALIZE", "SURVIVOR"],
    # Fool (new character in v0.113.0, Fool.StartingDeck): Strike x5, Defend x4, Fool's Shot
    "FOOL": ["STRIKE_FOOL"] * 5 + ["DEFEND_FOOL"] * 4 + ["FOOLISH_SHOT"],
    # Ironclad (Ironclad.StartingDeck): Strike x5, Defend x4, Bash
    "IRONCLAD": ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"],
    # Necrobinder (Necrobinder.StartingDeck, checked against v0.113.1 decompiled source): Strike x4, Defend x4, Bodyguard, Unleash
    "NECROBINDER": ["STRIKE_NECROBINDER"] * 4 + ["DEFEND_NECROBINDER"] * 4 + ["BODYGUARD", "UNLEASH"],
}


@dataclass
class CurriculumConfig:
    character: str = "DEFECT"
    ascension: int = 10
    pool: str = "DEFECT_CARD_POOL"
    relic_pools: tuple[str, ...] = ("SHARED_RELIC_POOL", "DEFECT_RELIC_POOL")
    potion_pools: tuple[str, ...] = ("SHARED_POTION_POOL", "DEFECT_POTION_POOL")

    @staticmethod
    def for_character(character: str, ascension: int = 10) -> "CurriculumConfig":
        """Card, relic and potion pools per character (catalog pool names are CHARACTER_CARD_POOL etc.); Defect uses the defaults."""
        if character not in STARTING_DECK:
            raise ValueError(f"No starting deck for {character} in curriculum.STARTING_DECK")
        return CurriculumConfig(character, ascension, f"{character}_CARD_POOL", ("SHARED_RELIC_POOL", f"{character}_RELIC_POOL"),
                                ("SHARED_POTION_POOL", f"{character}_POTION_POOL"))


class CombatCurriculum:
    def __init__(self, catalog: Catalog, cfg: CurriculumConfig | None = None, seed: int = 0):
        self.cfg = cfg or CurriculumConfig()
        self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.cards = {r: catalog.card_pool(c.pool, (r,)) for r in ("Common", "Uncommon", "Rare")}
        self.relics = {r: catalog.relic_pool(c.relic_pools, (r,)) for r in ("Common", "Uncommon", "Rare", "Shop")}
        self.potions = catalog.potion_pool(c.potion_pools, ("Common", "Uncommon", "Rare"))
        self.counter = 0

    # Per-act share of Boss slots. History: 6:3:1 -> 8:1.5:0.5 (v2,866, act 1 was the bottleneck) -> 5:4.5:0.5 (v8,360, act 2 Boss became the bottleneck)
    # -> 2.5:6.5:1 (build training) -> 3.5:5.5:1 (after the v9,400 rollback: halving act 1 practice dropped its real-practice win rate from 0.67 to 0.36).
    # Now configurable (TrainConfig.boss_act_probs, default still 3.5:5.5:1); boss_act_probs on the instance takes precedence.
    BOSS_ACT_PROBS = (0.35, 0.55, 0.10)

    def sample(self, progress: float, boss_fraction: float = 0.0, pools: "SnapshotPools | None" = None,
               real_share: float = 0.0, real_fractions=(0.0, 0.0, 0.0), probe_share: float = 0.0, elite_shares=(0.0, 0.0, 0.0),
               solver=None, solver_share: float = 0.0, mix_fraction: float = 0.0, mix_elite_share: float = 0.0,
               second_share: float = 0.0, chain_share: float = 0.0) -> dict:
        """progress in [0, 1]: 0 = act 1 normal fights only, starter deck; 1 = all encounters of all three acts, developed decks.
        boss_fraction: share of fights replaced by Bosses (spec has slot="boss", excluded from progress adjustment); when the pool has real snapshots for the act, real_share of them use snapshots
        (one number for all acts, or three per-act numbers),
        of which probe_share use mid-run snapshots (spec has "_view": the state view at snapshot time, taken by the actor to label deck scoring).
        real_fractions[act]: share (of all fights) replaying that act's real snapshot against the original normal or elite fight (slot="act1"/"act2"/"act3", excluded from progress adjustment),
        of which elite_shares[act] are elites (elites are far rarer than normal fights in runs, only about a tenth naturally); if the act's pool is empty use act 2, and if that is empty too, a random build.
        mix_fraction: share of random builds (slot="mix"): deck randomly sized for end of act (as _boss), fighting that act's normal or elite fights,
        so the model practises cards it would not pick itself; mix_elite_share of them are elites.
        The remaining share is progress-based (slot None, counts toward progress adjustment).
        solver (solver_pool.SolverPool): within real-snapshot Boss slots, solver_share play solver-certified winnable positions (spec has "cert").
        second_share: share of act 3 Boss slots using "second Boss" real snapshots (A10's last act has two Bosses back to back, carrying HP from the first).
        chain_share (decision record 187): share of act 3 first-Boss snapshots played as a chain (spec has next_encounter: on a win continue to the second, scored as two fights).
        Both kinds of act 3 real snapshots are drawn weighted by encounter loss rate (record / loss_power, see _pick).
        With all shares at 0 the random sequence is unchanged (fixed eval fights stay the same)."""
        if boss_fraction > 0 and self.rng.random() < boss_fraction:
            act = int(self.rng.choice(3, p=getattr(self, "boss_act_probs", self.BOSS_ACT_PROBS)))
            if act == 2 and second_share > 0 and pools is not None and pools.boss2 and self.rng.random() < second_share:
                return self._real(pools.boss2, "boss", weight_key=lambda e: ("b2", e["encounter"]))
            rs = real_share[act] if isinstance(real_share, (list, tuple)) else real_share
            if pools is not None and pools.boss[act] and self.rng.random() < rs:
                if solver is not None and self.rng.random() < solver_share:
                    self.counter += 1
                    spec = solver.sample(act, self.rng, self.counter)
                    if spec is not None:
                        return spec
                if pools.probe[act] and self.rng.random() < probe_share:
                    # Mid-run snapshots have no matching Boss fight: pick one of the act's recently fought Bosses at random
                    boss = pools.boss[act][int(self.rng.integers(len(pools.boss[act])))]
                    return self._real(pools.probe[act], "boss", encounter=boss["encounter"])
                if act == 2 and chain_share > 0:
                    firsts = [e for e in pools.boss[2] if e.get("next")]
                    if firsts and self.rng.random() < chain_share:
                        return self._real(firsts, "boss", weight_key=lambda e: ("chain", e["encounter"], e["next"]), chain=True)
                return self._real(pools.boss[act], "boss")
            return self._boss(act)
        if sum(real_fractions) + mix_fraction > 0:
            u, pick = self.rng.random() * (1 - boss_fraction), None
            for act, f in enumerate(real_fractions):
                if u < f:
                    pick = act
                    break
                u -= f
            if pick is not None:
                for act in dict.fromkeys((pick, 1)):
                    spec = self._fight(pools, act, elite_shares[act])
                    if spec is not None:
                        return spec
                return self._mix(mix_elite_share)
            if u < mix_fraction:
                return self._mix(mix_elite_share)
        r, p = self.rng, float(np.clip(progress, 0, 1))
        act = int(r.choice(3, p=self._act_probs(p)))
        enc = str(r.choice(["weak", "regular", "elite", "boss"], p=self._enc_probs(p, act)))
        # Deck growth: roughly the number of cards obtained by this act
        n_added = int(r.integers(0, 1 + round(p * (4 + 6 * act))))
        deck = [{"id": cid, "upgrades": 0} for cid in STARTING_DECK[self.cfg.character]]
        if self.cfg.ascension >= 5:   # from Ascension 5 (AscendersBane) the starter deck has an unremovable curse
            deck.append({"id": "ASCENDERS_BANE", "upgrades": 0})
        for _ in range(int(r.integers(0, 1 + round(p * (1 + 2 * act))))):   # remove basic cards
            basics = [i for i, d in enumerate(deck) if d["id"].startswith(("STRIKE_", "DEFEND_"))]   # curses cannot be removed
            if len(basics) > 4:
                deck.pop(int(r.choice(basics)))
        for _ in range(n_added):
            rarity = str(r.choice(["Common", "Uncommon", "Rare"], p=[0.55, 0.35, 0.10]))
            deck.append({"id": str(r.choice(self.cards[rarity])), "upgrades": 0})
        up_prob = p * (0.15 + 0.2 * act)
        for d in deck:
            if r.random() < up_prob:
                d["upgrades"] = 1
        n_relics = int(r.integers(0, 1 + round(p * (1 + 3 * act))))
        relics = []
        for _ in range(n_relics):
            rarity = str(r.choice(["Common", "Uncommon", "Rare", "Shop"], p=[0.45, 0.3, 0.15, 0.1]))
            if self.relics[rarity]:
                relics.append(str(r.choice(self.relics[rarity])))
        potions = [str(x) for x in r.choice(self.potions, size=int(r.integers(0, 1 + round(p * 3))))]
        hp_frac = float(r.uniform(0.45, 1.0)) if p > 0 else 1.0
        self.counter += 1
        return {
            "character": self.cfg.character, "ascension": self.cfg.ascension, "seed": f"C{self.counter}_{int(r.integers(1 << 30))}",
            "act": act, "encounter": enc, "deck": deck, "relics": sorted(set(relics)), "potions": potions,
            "hp_fraction": hp_frac,
        }

    # Pick by learning potential (decision record 226): empirical quantiles of p̂ (v122,056 on 2,100 act 3 first-Boss snapshots, value head mapped to p̂ via logistic,
    # tools/health/p_calib.py), looked up by the value estimate's rank quantile in the pool
    PHAT_QUANTILES = [0.0179, 0.0226, 0.0307, 0.0398, 0.049, 0.0657, 0.0818, 0.1002, 0.1118, 0.1297, 0.1453, 0.1605, 0.1775, 0.1941, 0.2163, 0.2315, 0.2492, 0.2641, 0.2805, 0.2955, 0.309, 0.333, 0.3503, 0.3671, 0.3803, 0.4058, 0.4196, 0.445, 0.4625, 0.4725, 0.4943, 0.5091, 0.5322, 0.5486, 0.5671, 0.5845, 0.6064, 0.6199, 0.6358, 0.6522, 0.6748, 0.6874, 0.7024, 0.7142, 0.7263, 0.7377, 0.7492, 0.7656, 0.778, 0.788, 0.7995, 0.807, 0.8172, 0.8259, 0.833, 0.8411, 0.8477, 0.8578, 0.8642, 0.8737, 0.8791, 0.8841, 0.8922, 0.8959, 0.9024, 0.9095, 0.9145, 0.9206, 0.9252, 0.929, 0.9326, 0.9381, 0.9429, 0.9453, 0.9487, 0.9516, 0.9542, 0.9588, 0.9619, 0.9641, 0.9669, 0.9696, 0.9714, 0.9728, 0.9748, 0.9764, 0.9778, 0.9794, 0.9808, 0.9824, 0.9842, 0.9856, 0.9874, 0.9884, 0.9895, 0.9909, 0.9925, 0.9932, 0.9943, 0.9954, 0.9974]
    pq_weight, pq_power, pq_drop, pq_mix = False, 3.0, 0.15, 0.1

    def _pick_pq(self, pool) -> dict:
        """Chain practice drawn by learning potential: entries with value estimates look up p̂ by rank quantile, weight ∝ [p̂(1−p̂)]^pq_power, 0 below quantile pq_drop;
        entries without estimates get the mean weight; then mix in pq_mix uniform."""
        vs = [e.get("v") for e in pool]
        known = sorted(v for v in vs if v is not None)
        if len(known) < 8:
            return pool[int(self.rng.integers(len(pool)))]
        q = self.PHAT_QUANTILES
        def w_of(v):
            r = (np.searchsorted(known, v, side="left") + 0.5) / len(known)
            if r < self.pq_drop:
                return 0.0
            p = q[min(100, int(r * 100))]
            return (p * (1 - p)) ** self.pq_power
        w = np.array([w_of(v) if v is not None else np.nan for v in vs], dtype=float)
        mean_w = np.nanmean(w) if np.isfinite(w).any() else 1.0
        w = np.where(np.isnan(w), mean_w, w)
        w = (1 - self.pq_mix) * w / max(w.sum(), 1e-12) + self.pq_mix / len(w)
        return pool[int(self.rng.choice(len(pool), p=w / w.sum()))]

    # Draw act 3 Boss snapshots weighted by encounter loss rate (decision record 187): each key (second Boss ("b2", encounter), chain ("chain", first, second))
    # tracks recent practice loss rate (EMA, 0.5 without data); draw probability ∝ loss_rate ** loss_power; uniform when loss_power is 0
    loss_power = 0.0
    LOSS_EMA = 0.02

    def record(self, key: tuple, win: bool) -> None:
        if not hasattr(self, "loss"):
            self.loss = {}
        self.loss[key] = self.loss.get(key, 0.5) * (1 - self.LOSS_EMA) + self.LOSS_EMA * (0.0 if win else 1.0)

    def _pick(self, pool, weight_key=None) -> dict:
        if weight_key is None or self.loss_power <= 0 or len(pool) < 2:
            return pool[int(self.rng.integers(len(pool)))]
        loss = getattr(self, "loss", {})
        w = np.array([max(0.05, loss.get(weight_key(e), 0.5)) ** self.loss_power for e in pool])
        return pool[int(self.rng.choice(len(pool), p=w / w.sum()))]

    def _real(self, pool, slot: str, encounter: str | None = None, weight_key=None, chain: bool = False) -> dict:
        """A real state from a full run: snapshot + the encounter of that fight; only draws, enemy moves and other randomness differ.
        Boss practice carries the state view at snapshot time ("_view", not sent to the engine); the practice result is this deck's scoring label."""
        e = self._pick_pq(pool) if chain and self.pq_weight else self._pick(pool, weight_key)
        self.counter += 1
        spec = {"character": self.cfg.character, "ascension": self.cfg.ascension, "seed": f"S{self.counter}_{int(self.rng.integers(1 << 30))}",
                "act": e["act"], "encounter": encounter or e["encounter"], "room": "Boss" if encounter else e["room"], "player_snapshot": e["snap"], "slot": slot}
        if encounter:
            spec["probe"] = True
        if e.get("second"):
            spec["second"] = True
            if e.get("prev"):
                spec["prev_encounter"] = e["prev"]
        if chain:
            spec["next_encounter"] = e["next"]
            if e.get("v") is not None:
                spec["_pv"] = e["v"]      # value estimate when the snapshot entered the pool (decision record 226); not sent to the engine, recorded with the outcome
        if slot == "boss" and e.get("view") is not None:
            spec["_view"] = e["view"]
        return spec

    def chain_problem(self, problems: list, weights: np.ndarray) -> dict:
        """Act 3 double-Boss drill (decision record 287): draw one chain by problem weight, new seed each fight."""
        e = problems[int(self.rng.choice(len(problems), p=weights))]
        self.counter += 1
        spec = {"character": self.cfg.character, "ascension": self.cfg.ascension, "seed": f"P{self.counter}_{int(self.rng.integers(1 << 30))}",
                "act": 2, "encounter": e["encounter"], "room": "Boss", "player_snapshot": e["snap"], "slot": "boss",
                "next_encounter": e["next"], "_pid": e.get("id")}
        return spec

    def _boss(self, act: int) -> dict:
        """End-of-act Boss: deck sized "as at the end of this act" (estimate: act 1 about 5-9 cards and 1-3 relics, each later act 6-7 more cards and 2-3 relics),
        independent of progress. Progress-based decks have at most 1 extra card at progress 0.3, far weaker than real decks reaching a Boss."""
        deck, relics, potions = self._act_end_deck(act)
        self.counter += 1
        return {
            "character": self.cfg.character, "ascension": self.cfg.ascension, "seed": f"C{self.counter}_{int(self.rng.integers(1 << 30))}",
            "act": act, "encounter": "boss", "deck": deck, "relics": relics, "potions": potions,
            "hp_fraction": float(self.rng.uniform(0.5, 1.0)), "room": "Boss", "slot": "boss",
        }

    # Per-act share of random builds
    MIX_ACT_PROBS = (0.4, 0.4, 0.2)

    def _mix(self, elite_share: float) -> dict:
        """Random build: random end-of-act-size deck (as _boss) against that act's normal or elite fight. Real snapshots only contain cards the model picks; this lets it practise others."""
        act = int(self.rng.choice(3, p=self.MIX_ACT_PROBS))
        enc = "elite" if self.rng.random() < elite_share else "regular"
        deck, relics, potions = self._act_end_deck(act)
        self.counter += 1
        return {
            "character": self.cfg.character, "ascension": self.cfg.ascension, "seed": f"M{self.counter}_{int(self.rng.integers(1 << 30))}",
            "act": act, "encounter": enc, "deck": deck, "relics": relics, "potions": potions,
            "hp_fraction": float(self.rng.uniform(0.5, 1.0)), "room": "Elite" if enc == "elite" else "Monster", "slot": "mix",
        }

    def _fight(self, pools: "SnapshotPools | None", act: int, elite_share: float) -> dict | None:
        """Replay that act's real snapshot against the original normal or elite fight; None if the pool is empty."""
        if pools is None or not (pools.monster[act] or pools.elite[act]):
            return None
        elite = bool(pools.elite[act]) and (not pools.monster[act] or self.rng.random() < elite_share)
        return self._real(pools.elite[act] if elite else pools.monster[act], f"act{act + 1}")

    def _act_end_deck(self, act: int) -> tuple[list, list, list]:
        """Normal size at the end of this act: deck, relics, potions."""
        r = self.rng
        deck = [{"id": cid, "upgrades": 0} for cid in STARTING_DECK[self.cfg.character]]
        if self.cfg.ascension >= 5:
            deck.append({"id": "ASCENDERS_BANE", "upgrades": 0})
        for _ in range(int(r.integers(0, 2 + act))):     # removals: shops, events
            basics = [i for i, d in enumerate(deck) if d["id"].startswith(("STRIKE_", "DEFEND_"))]
            if len(basics) > 4:
                deck.pop(int(r.choice(basics)))
        for _ in range(int(r.integers(5 + 6 * act, 10 + 7 * act))):
            rarity = str(r.choice(["Common", "Uncommon", "Rare"], p=[0.55, 0.35, 0.10]))
            deck.append({"id": str(r.choice(self.cards[rarity])), "upgrades": 0})
        for d in deck:                                    # upgrades: rest-site smithing, events
            if r.random() < 0.15 + 0.2 * act:
                d["upgrades"] = 1
        relics = []
        for _ in range(int(r.integers(1 + 2 * act, 4 + 3 * act))):
            rarity = str(r.choice(["Common", "Uncommon", "Rare", "Shop"], p=[0.45, 0.3, 0.15, 0.1]))
            if self.relics[rarity]:
                relics.append(str(r.choice(self.relics[rarity])))
        potions = [str(x) for x in r.choice(self.potions, size=int(r.integers(0, 3)))]
        return deck, sorted(set(relics)), potions

    @staticmethod
    def _act_probs(p: float) -> list[float]:
        w = np.array([1.0, p, p * p]) + 1e-9
        return list(w / w.sum())

    @staticmethod
    def _enc_probs(p: float, act: int) -> list[float]:
        w = np.array([1.0, 0.5 + p, 0.4 * p, 0.25 * p]) if act == 0 else np.array([0.3, 1.0, 0.5, 0.3])
        return list(w / w.sum())


class SnapshotPools:
    """Real states saved from full runs (one set per actor): player snapshot at route choice + the encounter of the next fight (engine Snapshot.Extra).
    boss[act]: before each act's Boss; monster[act] / elite[act]: before each normal / elite fight of the act;
    probe[act]: random mid-run route-choice moments (regardless of the next fight), played against that act's Boss to label deck scoring when "the deck isn't complete yet".
    Each pool keeps only the latest size entries, tracking the policy's decks. Snapshots carry the state view at that moment (features.deck_view) for deck scoring."""

    def __init__(self, size: int):
        self.boss = [deque(maxlen=size) for _ in range(3)]
        self.probe = [deque(maxlen=size) for _ in range(3)]
        self.monster = [deque(maxlen=size) for _ in range(3)]
        self.elite = [deque(maxlen=size) for _ in range(3)]
        self.boss2 = deque(maxlen=size)      # before act 3's second Boss (also in boss[2])

    def add(self, combat: dict, snap: str, view=None, second: bool = False, next_encounter: str | None = None, prev_encounter: str | None = None) -> dict:
        e = {"act": combat["act"], "encounter": combat["encounter"], "room": combat["room"], "snap": snap, "view": view}
        if next_encounter:      # act 3 first Boss: the second Boss right after (for chain practice, decision record 187)
            e["next"] = next_encounter
        if prev_encounter:      # second Boss: the first one already beaten this act (observation header 16, decision record 194)
            e["prev"] = prev_encounter
        if combat["room"] == "Boss" and combat["act"] < 3:
            self.boss[combat["act"]].append(e)
            if second and combat["act"] == 2:
                e["second"] = True
                self.boss2.append(e)
        elif combat["act"] < 3 and combat["room"] == "Monster":
            self.monster[combat["act"]].append(e)
        elif combat["act"] < 3 and combat["room"] == "Elite":
            self.elite[combat["act"]].append(e)
        return e

    def add_probe(self, act: int, snap: str, view) -> None:
        if act < 3:
            self.probe[act].append({"act": act, "encounter": None, "room": "Boss", "snap": snap, "view": view})
