"""KL auxiliary loss on search labels (2026-11-17, pilot of using search during training).

Pilot: search results as an auxiliary training target. Collection is still played by the current policy and PPO is unchanged;
searched states get an extra KL(search-improved distribution ‖ current policy) term (see section 6 of reports/整夜搜索探究总结.md, plan A).

Labels come from tools/future/search_stream.py (which calls run_search.py --labels): full-run mode, greedy out of combat; Boss and elite decisions with top prob < 0.9 get a 32-simulation tree search,
and each searched root writes one line {"v": network version that produced it, "frame": raw root frame bytes (base64), "tgt": improved distribution (length = #candidates), ...}.
The improved distribution uses the same operator as the search's final choice (tree_distill.py): candidates with >= 4 visits are grouped by semantic key, group k gets mass ∝ P_k · exp(Q_k / λ) (λ 0.06), total mass unchanged, split within a group by prior prob.

This module: one thread scans new lines of all labels_*.jsonl under label_dir every few seconds into a buffer (at most buffer entries, oldest evicted); another samples batch entries (only from
the latest max_age network versions when max_age > 0), parses and collates them (same collate_ragged / packed_meta as learner minibatches) onto a queue. The learner fetches one batch per minibatch without blocking and skips the term if none is ready.
"""
from __future__ import annotations

import base64
import glob
import json
import os
import queue
import random
import threading
import time
from collections import deque

import numpy as np
import torch

from sts2env.protocol import parse

from .actor import MODE_RUN
from .features import Ragged, collate_ragged
from .model import packed_meta


class SearchKL:
    def __init__(self, label_dir: str, batch: int, buffer: int, max_age: int, min_n: int, packed: bool, device, seed: int = 0):
        self.dir, self.batch, self.max_age, self.min_n, self.packed, self.device = label_dir, batch, max_age, min_n, packed, device
        self.buf: deque = deque(maxlen=buffer)
        self.lock = threading.Lock()
        self.offsets: dict[str, int] = {}
        self.version = 0            # learner's current version (for max_age filtering), updated each version
        self.rng = random.Random(seed)
        self.q: queue.Queue = queue.Queue(maxsize=4)
        self.stat = {"read": 0, "bad": 0, "batches": 0, "empty": 0, "err": ""}
        threading.Thread(target=self._scan_loop, daemon=True, name="search_kl_scan").start()
        threading.Thread(target=self._produce_loop, daemon=True, name="search_kl_batch").start()

    # ------------------------------------------------------------------ Reading labels
    def _scan_once(self) -> None:
        files = sorted(glob.glob(os.path.join(self.dir, "**", "labels_*.jsonl"), recursive=True), key=lambda f: os.path.getmtime(f))
        for f in files:
            off = self.offsets.get(f, 0)
            try:
                size = os.path.getsize(f)
            except OSError:
                continue
            if size <= off:
                continue
            with open(f, "rb") as fh:
                fh.seek(off)
                data = fh.read(size - off)
            end = data.rfind(b"\n")
            if end < 0:
                continue
            self.offsets[f] = off + end + 1
            new = []
            for line in data[:end].split(b"\n"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    new.append((base64.b64decode(r["frame"]), np.asarray(r["tgt"], np.float32), int(r.get("v", 0))))
                except Exception:
                    self.stat["bad"] += 1
            with self.lock:
                self.buf.extend(new)
            self.stat["read"] += len(new)

    def _scan_loop(self) -> None:
        while True:
            try:
                if self.dir and os.path.isdir(self.dir):
                    self._scan_once()
            except Exception as e:      # never let label-reading errors interrupt training
                self.stat["err"] = f"reading labels: {e}"[:200]
            time.sleep(10.0)

    # ------------------------------------------------------------------ Batching
    def _sample(self):
        with self.lock:
            n = len(self.buf)
            if n < self.min_n:
                return None
            lo = self.version - self.max_age if self.max_age > 0 else None
            out, tries = [], 0
            while len(out) < self.batch and tries < self.batch * 20:
                it = self.buf[self.rng.randrange(n)]
                tries += 1
                if lo is None or it[2] >= lo:
                    out.append(it)
        return out if len(out) >= max(8, self.batch // 4) else None

    def _produce_loop(self) -> None:
        while True:
            try:
                items = self._sample()
                if items is None:
                    time.sleep(5.0)
                    continue
                obs = [parse(raw) for raw, _, _ in items]
                bt = collate_ragged(Ragged.from_obs(obs, np.full(len(obs), MODE_RUN)))
                d = dict(bt.__dict__)
                if self.packed:
                    d.update(packed_meta(bt.core_idx, bt.core_mask))
                width = max(len(t) for _, t, _ in items)
                tgt = np.zeros((len(items), width), np.float32)
                for j, (_, t, _) in enumerate(items):
                    tgt[j, :len(t)] = t
                ages = np.array([self.version - v for _, _, v in items], np.float32)

                def cpu(v):
                    return torch.from_numpy(np.ascontiguousarray(v)).pin_memory() if torch.cuda.is_available() else torch.from_numpy(np.ascontiguousarray(v))
                dc = {k: (cpu(v) if isinstance(v, np.ndarray) else [(cpu(i), kg) for i, kg in v] if k == "groups" else v) for k, v in d.items()}
                self.q.put((dc, cpu(tgt), float(ages.mean())))
            except Exception as e:
                self.stat["err"] = f"batching: {e}"[:200]
                time.sleep(5.0)

    def next_batch(self):
        """Non-blocking: if a batch is ready, copy it to GPU and return (batch, target distribution, mean label age); otherwise None."""
        try:
            dc, tgt, age = self.q.get_nowait()
        except queue.Empty:
            self.stat["empty"] += 1
            return None
        dev = self.device
        d = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else [(i.to(dev, non_blocking=True), kg) for i, kg in v] if k == "groups" else v)
             for k, v in dc.items()}
        self.stat["batches"] += 1
        return d, tgt.to(dev, non_blocking=True), age

    def size(self) -> int:
        with self.lock:
            return len(self.buf)


def kl_loss(logits: torch.Tensor, tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """KL(tgt ‖ softmax(logits)), averaged over rows; also returns the fraction where the top choice matches the target's. Illegal candidates are -inf in logits and 0 in tgt."""
    a = logits.shape[1]
    t = tgt[:, :a] if tgt.shape[1] >= a else torch.nn.functional.pad(tgt, (0, a - tgt.shape[1]))
    lp = torch.log_softmax(logits.float(), -1)
    pos = t > 0
    ce = -(t * torch.where(pos, lp, torch.zeros_like(lp))).sum(-1)
    ent = -(t * torch.log(t.clamp(min=1e-12))).sum(-1)
    agree = (logits.argmax(-1) == t.argmax(-1)).float().mean()
    return (ce - ent).mean(), agree
