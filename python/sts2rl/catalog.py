"""Reading and querying the content catalog (engine/catalog/<version>/catalog.json)."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

from sts2env.gamever import GAME_VERSION, catalog_path

REPO = Path(__file__).resolve().parents[2]


class Catalog:
    def __init__(self, version: str = GAME_VERSION):
        """version defaults to the game version in engine/game_version.txt (sts2env.gamever)."""
        path = catalog_path(version)
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.version = doc["game_version"]
        self.vocab_size = doc["vocab_size"]
        self.entities = {e["key"]: e for e in doc["entities"]}

    def of(self, category: str) -> list[dict]:
        return [e for e in self.entities.values() if e["category"] == category]

    @cached_property
    def vocab(self) -> list[str]:
        return (REPO / "engine" / "catalog" / "vocab.txt").read_text(encoding="utf-8").split("\n")

    def card_pool(self, pool: str, rarities: tuple[str, ...]) -> list[str]:
        return sorted(e["key"].split(".", 1)[1] for e in self.of("CARD") if e.get("pool") == pool and e.get("rarity") in rarities)

    def relic_pool(self, pools: tuple[str, ...], rarities: tuple[str, ...], exclude_obtain_effects: bool = True) -> list[str]:
        out = []
        for e in self.of("RELIC"):
            if e.get("pool") not in pools or e.get("rarity") not in rarities:
                continue
            # Relics with on-obtain effects (card picks, rewards, etc.) are excluded from the combat curriculum to avoid extra decisions before the fight
            if exclude_obtain_effects and "hook:AfterObtained" in e["signature"]:
                continue
            out.append(e["key"].split(".", 1)[1])
        return sorted(out)

    def potion_pool(self, pools: tuple[str, ...], rarities: tuple[str, ...]) -> list[str]:
        return sorted(e["key"].split(".", 1)[1] for e in self.of("POTION")
                      if set(e.get("pools", [])) & set(pools) and e.get("rarity") in rarities)
