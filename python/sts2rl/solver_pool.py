"""Boss practice filtered by the solver (since 2026-10-25).

When an actor reaches an act Boss in a full run (act 3 since 2026-10-26; A10's last act has two Bosses in a row, the second is exported too), the pre-fight player snapshot is exported at intervals to run_dir/solver/pending/ (one file each),
solved locally with the Combat Solver mod (tools/solver/label_loop.py), and results are appended to run_dir/solver/labeled.jsonl.
The solver knows all of the fight's randomness, so "winnable" only means this deck and HP have a win under perfect information (an upper bound); it is used only to pick practice positions, never as an imitation target.

Within the curriculum's Boss slots, the real-snapshot share is drawn from "solver says winnable" positions at rate solver_share:
positions the model has never won get the highest weight, decreasing with wins; half use the solver's seed (a win is known to exist), half a new seed (to avoid memorizing the fight).
Each actor reads labels and tracks wins on its own.
"""
from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np


class SolverPool:
    def __init__(self, cfg, rank: int):
        self.cfg, self.rank = cfg, rank
        self.dir = Path(cfg.run_dir) / "solver"
        self.pending = self.dir / "pending"
        self.pending.mkdir(parents=True, exist_ok=True)
        self.labeled = self.dir / "labeled.jsonl"
        self.offset = 0
        self.items = [deque(maxlen=cfg.solver_pool) for _ in range(3)]   # winnable positions per act Boss
        self.by_id: dict[str, dict] = {}
        self.last_export = [0.0, 0.0, 0.0]
        self.exported = 0
        # Positions in the fixed exam are not used for practice (see tools/exam_build.py)
        try:
            self.exam_ids = {it["id"] for it in json.loads((Path(cfg.run_dir) / "exam.json").read_text(encoding="utf-8"))["items"]}
        except Exception:
            self.exam_ids = set()

    def maybe_export(self, combat: dict, snap: str) -> None:
        """A Boss fight starts in a full run: export the pre-fight snapshot at the act's interval (skipped when the backlog is too large)."""
        act = combat["act"]
        if combat["room"] != "Boss" or act >= len(self.cfg.solver_export_every_s):
            return
        every = self.cfg.solver_export_every_s[act]
        now = time.time()
        if every <= 0 or now - self.last_export[act] < every:
            return
        try:
            if len(os.listdir(self.pending)) >= self.cfg.solver_pending_max:
                return
        except OSError:
            return
        self.last_export[act] = now
        self.exported += 1
        sid = f"r{self.rank}_{int(now)}_{self.exported}"
        rec = {"id": sid, "label": {"act": act, "encounter": combat["encounter"], "deck": combat.get("deck"), "hp": combat.get("hp"),
                                    "max_hp": combat.get("max_hp")},
               "spec": {"character": self.cfg.character, "ascension": 10, "seed": f"V{sid}", "act": act, "encounter": combat["encounter"],
                        "player_snapshot": snap}}
        tmp = self.pending / f".{sid}.tmp"
        tmp.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.pending / f"{sid}.json")

    def refresh(self) -> None:
        """Read newly appended labels (up to the last complete line); winnable ones go into the practice pool."""
        try:
            size = self.labeled.stat().st_size
        except OSError:
            return
        if size <= self.offset:
            return
        with open(self.labeled, "rb") as f:
            f.seek(self.offset)
            data = f.read(size - self.offset)
        end = data.rfind(b"\n")
        if end < 0:
            return
        self.offset += end + 1
        for line in data[:end].split(b"\n"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("win") and r.get("act") in (0, 1, 2) and r["id"] not in self.by_id and r["id"] not in self.exam_ids:
                item = {"id": r["id"], "spec": r["spec"], "end_hp": r.get("end_hp"), "attempts": 0, "wins": 0}
                pool = self.items[r["act"]]
                if len(pool) == pool.maxlen:
                    self.by_id.pop(pool[0]["id"], None)
                pool.append(item)
                self.by_id[r["id"]] = item

    def sample(self, act: int, rng: np.random.Generator, counter: int) -> dict | None:
        """Draw a winnable position by weight: 1 if never won by the model, 1/(1+2k) after k wins; None if empty."""
        if act > 2 or not self.items[act]:
            return None
        pool = list(self.items[act])
        w = np.array([1.0 if x["wins"] == 0 else 1.0 / (1 + 2 * x["wins"]) for x in pool])
        x = pool[int(rng.choice(len(pool), p=w / w.sum()))]
        spec = dict(x["spec"])
        if rng.random() >= self.cfg.solver_same_seed:
            spec["seed"] = f"W{counter}_{int(rng.integers(1 << 30))}"
        spec.update(room="Boss", slot="boss", cert=x["id"])
        return spec

    def record(self, cert: str, win: bool) -> None:
        x = self.by_id.get(cert)
        if x is not None:
            x["attempts"] += 1
            x["wins"] += int(win)


class LabelStats:
    """For the learner: incrementally count labeled positions and winnable ones (per act) in the label file."""

    def __init__(self, run_dir: str):
        self.path = Path(run_dir) / "solver" / "labeled.jsonl"
        self.pending = Path(run_dir) / "solver" / "pending"
        self.offset = 0
        self.counts = [[0, 0], [0, 0], [0, 0]]       # [act][winnable, labeled]

    def update(self) -> dict:
        try:
            size = self.path.stat().st_size
            if size > self.offset:
                with open(self.path, "rb") as f:
                    f.seek(self.offset)
                    data = f.read(size - self.offset)
                end = data.rfind(b"\n")
                if end >= 0:
                    self.offset += end + 1
                    for line in data[:end].split(b"\n"):
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if r.get("act") in (0, 1, 2):
                            self.counts[r["act"]][0] += int(bool(r.get("win")))
                            self.counts[r["act"]][1] += 1
        except OSError:
            pass
        try:
            pending = sum(1 for p in self.pending.iterdir() if p.suffix == ".json")
        except OSError:
            pending = None
        return {"solver_labels": [list(c) for c in self.counts], "solver_pending": pending}
