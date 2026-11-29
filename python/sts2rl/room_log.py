"""Room outcome logging (since 2026-10-27, decision record 146): collects data for a "room outcome model" (supervised; predicts HP lost and death per fight, to aid route search).

Actors sample at rate cfg.room_log and log two kinds of fights, one JSON line each:
- run: every real fight in a full run (normal, elite, Boss). Player snapshot from the latest route choice before the fight, encounter, room type, act, floor,
  HP, max HP and potion count at start and end, win/loss;
- practice: curriculum fights replayed from real run snapshots (Boss slots, normal and elite fights per act, mid-run snapshots), same fields plus the curriculum slot
  and potions used. Fights from random builds or estimated decks have no real snapshot and are not logged.
The snapshot is the game's SerializablePlayer (deck, relics, potions, HP, gold, etc., ~3.6 KB), stored as-is; the model's inputs are decided later.

Files: run_dir/room_log/r<actor>_<YYYYMMDDHH>.jsonl.gz, a new file each hour, flushed about every 30 s; losing a few dozen unflushed lines on exit is fine.
"""
from __future__ import annotations

import gzip
import json
import os
import time


class RoomLog:
    def __init__(self, run_dir: str, rank: int, rate: float, rng):
        self.rate, self.rng, self.rank = rate, rng, rank
        self.dir = os.path.join(run_dir, "room_log")
        self.hour, self.f, self.last_flush, self.n = None, None, time.time(), 0
        if rate > 0:
            os.makedirs(self.dir, exist_ok=True)

    def sample(self) -> bool:
        return self.rate > 0 and (self.rate >= 1 or self.rng.random() < self.rate)

    def write(self, rec: dict) -> None:
        try:
            hour = time.strftime("%Y%m%d%H")
            if hour != self.hour:
                if self.f is not None:
                    self.f.close()
                self.f = gzip.open(os.path.join(self.dir, f"r{self.rank}_{hour}.jsonl.gz"), "at", encoding="utf-8")
                self.hour = hour
            rec["t"] = round(time.time(), 1)
            self.f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            self.n += 1
            if time.time() - self.last_flush > 30:
                self.f.flush(); self.last_flush = time.time()
        except Exception as e:      # logging failures do not affect collection
            print(f"Actor {self.rank}: could not write room result: {e}", flush=True)
            self.rate = 0.0
