"""Search distillation (since 2026-10-27): use actions chosen by determinized Boss-fight search as an auxiliary policy target.

Labels come from tools/distill/label_worker.py on A (one per searched decision: observation, the network's original choice, the search's choice),
relayed locally by tools/distill/relay.py into run_dir/distill/inbox/*.pkl.gz. The learner collects them every distill_poll_s seconds and
deletes the files; labels are aged by the checkpoint version that produced them, and the oldest are dropped beyond distill_max_age versions or distill_cap total.

After each PPO update (as with the deck-scoring head) sample distill_batch labels and take one step:
loss = distill_coef x weighted cross-entropy (target = search choice; weight 1 where search changed the choice, distill_same_w otherwise).
An unchanged label only says "no candidate was clearly better", so it gets a small weight to avoid merely sharpening the policy.

Diagnostics (each new batch is checked before training): fraction where the current network's top choice matches the search, tracked separately for changed and unchanged.
The producing network's top choice at changed labels is by definition the original one (0% agreement), so rising agreement there means the network learned the search's choice on unseen states.
"""
from __future__ import annotations

import gzip
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sts2env.protocol import FORMAT_VERSION

from .features import Ragged, collate_ragged


class DistillBuffer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.inbox = Path(cfg.run_dir) / "distill" / "inbox"
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.chunks: list[dict] = []      # one chunk per label file: view, label, weight, version, changed, act
        self.last_poll = 0.0
        self.fresh = [0, 0, 0, 0]         # new since last log: [changed, of which net agrees, unchanged, of which agrees]
        self.new_files = self.bad_files = 0
        self.steps = 0

    def __len__(self) -> int:
        return sum(len(c["label"]) for c in self.chunks)

    @torch.no_grad()
    def _agree(self, net, view: Ragged, label: np.ndarray, device, bf16: bool) -> np.ndarray:
        out = []
        for s in range(0, len(label), 512):
            idx = np.arange(s, min(len(label), s + 512))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
                logits, _ = net(collate_ragged(view.select(idx)).to(device))
            out.append(logits.float().argmax(-1).cpu().numpy())
        return np.concatenate(out) == label

    def poll(self, net, version: int, device, bf16: bool) -> None:
        """Collect new label files (recording agreement first) and drop stale labels."""
        if time.time() - self.last_poll < self.cfg.distill_poll_s:
            return
        self.last_poll = time.time()
        for f in sorted(self.inbox.glob("*.pkl.gz")):
            try:
                with gzip.open(f, "rb") as fh:
                    rec = pickle.load(fh)
                ok = rec.get("obs_format") == FORMAT_VERSION and len(rec["label"]) > 0
            except Exception:
                ok, rec = False, None
            f.unlink(missing_ok=True)
            if not ok:
                self.bad_files += 1      # wrong observation format or corrupt file: drop and count
                continue
            label, changed = rec["label"], rec["changed"]
            was = net.training
            net.eval()
            agree = self._agree(net, rec["view"], label, device, bf16)
            net.train(was)
            self.fresh[0] += int(changed.sum()); self.fresh[1] += int((agree & changed).sum())
            self.fresh[2] += int((~changed).sum()); self.fresh[3] += int((agree & ~changed).sum())
            self.chunks.append({"view": rec["view"], "label": label, "changed": changed, "act": rec["act"], "version": int(rec["version"]),
                                "weight": np.where(changed, 1.0, self.cfg.distill_same_w).astype(np.float32)})
            self.new_files += 1
        self.chunks = [c for c in self.chunks if version - c["version"] <= self.cfg.distill_max_age]
        while len(self.chunks) > 1 and len(self) > self.cfg.distill_cap:
            self.chunks.pop(0)

    def step(self, net, opt, device, bf16: bool) -> dict:
        """Sample a batch and take one step; returns the loss and hit rate (before the step). No training if there are fewer labels than a batch."""
        n = len(self)
        if not self.chunks or n < self.cfg.distill_batch or self.cfg.distill_coef <= 0:
            return {}
        sizes = np.array([len(c["label"]) for c in self.chunks])
        pick = np.sort(np.random.choice(n, self.cfg.distill_batch, replace=False))
        which = np.searchsorted(np.cumsum(sizes), pick, side="right")
        base = np.concatenate([[0], np.cumsum(sizes)])[which]
        parts, labels, weights, changed = [], [], [], []
        for ci in np.unique(which):
            idx = pick[which == ci] - base[which == ci]
            c = self.chunks[ci]
            parts.append(c["view"].select(idx)); labels.append(c["label"][idx]); weights.append(c["weight"][idx]); changed.append(c["changed"][idx])
        b = collate_ragged(Ragged.concat(parts)).to(device)
        y = torch.from_numpy(np.concatenate(labels)).to(device)
        w = torch.from_numpy(np.concatenate(weights)).to(device)
        ch = np.concatenate(changed)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            logits, _ = net(b)
        logits = logits.float()
        ce = F.cross_entropy(logits, y, reduction="none")
        loss = (w * ce).sum() / w.sum()
        opt.zero_grad(set_to_none=True); (self.cfg.distill_coef * loss).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), self.cfg.max_grad_norm); opt.step()
        self.steps += 1
        with torch.no_grad():
            hit = (logits.argmax(-1) == y).cpu().numpy()
        return {"distill_loss": round(loss.item(), 4), "distill_acc": [round(float(hit[ch].mean()), 4) if ch.any() else None,
                                                                     round(float(hit[~ch].mean()), 4) if (~ch).any() else None]}

    def stats(self) -> dict:
        """Log to log.jsonl: labels in buffer (changed ones), agreement counts since last log, files received, bad files, training steps."""
        out = {"distill_n": [len(self), int(sum(c["changed"].sum() for c in self.chunks))], "distill_fresh": self.fresh,
               "distill_files": self.new_files, "distill_bad": self.bad_files, "distill_steps": self.steps}
        self.fresh = [0, 0, 0, 0]; self.new_files = 0
        return out
