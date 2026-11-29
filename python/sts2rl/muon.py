"""Muon optimizer (Regent decision record 25, 2026-11-09): 2D weight updates use the orthogonalized momentum.

Jordan et al. 2024 (modded-nanogpt): momentum -> five Newton-Schulz iterations approximating U·Vᵀ (pushes the update's singular values near 1) -> update.
Liu et al. 2025 (Moonlight, "Muon is Scalable for LLM Training"): also scale by 0.2·√max(rows, cols), so per-step update RMS is about 0.2 x lr, on the same scale as AdamW.
Momentum is interpolated, buf <- μ·buf + (1 − μ)·g, the same quantity as Adam's first moment exp_avg, so switching from Adam continues from it (see init_from_adam).

Schedule-free averaging (sf=True, 2026-11-15, Fool decision record 16): as in schedulefree.AdamScheduleFree, the parameters hold y (the gradient point),
z follows Muon's orthogonalized direction at a fixed lr, and the average x = (y − (1−β)·z)/β is computed only on export; each step y <- (1−c)·y + c·z, y <- y + lr·(β·(1−c) − 1)·d, z <- z − lr·d,
where d is the orthogonalized direction (already scaled by rms·√max(rows, cols)) and c = lr_max^power·k^r / Σ. Muon's own momentum is kept (orthogonalization acts on it) and stacked with the schedule-free interpolation;
there is no existing theory or precedent for this combination, so it is validated empirically.

Handles only hidden 2D weights (select): encoder attention (in_proj_weight orthogonalized separately per Q, K, V block) and feed-forward, head hidden layers, intermediate projections.
Embeddings, feature projections with tiny input dims, head output layers, biases, LayerNorm and gate scalars stay with the original Adam: guarded_step runs Muon first,
then clears those parameters' grads so fused Adam skips parameters without grads (the same mechanism as value-only training). Their old Adam state is kept as-is.
"""
from __future__ import annotations

from collections import defaultdict

import torch
from torch import nn


def select(net: nn.Module, min_dim: int = 64) -> list[tuple[str, nn.Parameter, int]]:
    """Parameters handed to Muon: [(name, param, number of chunks along dim 0)]. nn.Linear weights (incl. attention out_proj) with both dims >= min_dim
    that are not the last layer (output layer) of an nn.Sequential head; attention in_proj_weight is split into 3 chunks.
    The candidate future-readout head (fh_ prefix, model.future_head) has its own Adam and is not given to Muon."""
    last = set()
    for mn, m in net.named_modules():
        if isinstance(m, nn.Sequential):
            lins = [f"{mn}.{cn}" if mn else cn for cn, c in m.named_children() if isinstance(c, nn.Linear)]
            if lins:
                last.add(lins[-1])
    out = []
    for mn, m in net.named_modules():
        if isinstance(m, nn.MultiheadAttention) and m.in_proj_weight is not None and m.in_proj_weight.requires_grad:
            out.append((f"{mn}.in_proj_weight", m.in_proj_weight, 3))
        elif isinstance(m, nn.Linear) and mn not in last and min(m.weight.shape) >= min_dim and m.weight.requires_grad and not mn.startswith("fh_") and not mn.endswith("_v29"):
            out.append((f"{mn}.weight", m.weight, 1))
    return out


def orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Newton-Schulz iteration per matrix on [B, m, n] (quintic coefficients from Jordan et al. 2024, bfloat16), approximating U·Vᵀ."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class Muon:
    def __init__(self, items: list[tuple[str, nn.Parameter, int]], lr: float, momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5, rms: float = 0.2, sf: bool = False, sf_beta: float = 0.9, sf_warmup: int = 0, sf_power: float = 2.0,
                 sf_r: float = 0.0):
        self.items = items
        self.params = [p for _, p, _ in items]
        self.lr, self.momentum, self.nesterov, self.ns_steps, self.rms = lr, momentum, nesterov, ns_steps, rms
        self.buf = {n: torch.zeros_like(p, dtype=torch.float32) for n, p, _ in items}
        self.sf, self.sf_beta, self.sf_warmup, self.sf_power, self.sf_r = sf, sf_beta, int(sf_warmup), sf_power, sf_r
        self.sf_k, self.sf_weight_sum, self.sf_lr_max = 0, 0.0, -1.0
        self.z = {n: p.detach().float().clone() for n, p, _ in items} if sf else {}
        self.by_shape: dict[tuple[int, int], list[tuple[str, nn.Parameter, int]]] = defaultdict(list)
        for n, p, k in items:
            self.by_shape[(p.shape[0] // k, p.shape[1])].append((n, p, k))

    def init_from_adam(self, opt: torch.optim.Optimizer) -> int:
        """Continue momentum from Adam's first moment (both are gradient EMAs with μ around 0.9); returns how many were continued, others start from zero."""
        n_ok = 0
        for n, p, _ in self.items:
            st = opt.state.get(p) or {}
            m = st.get("exp_avg")
            if m is not None and m.shape == p.shape:
                self.buf[n].copy_(m.float()); n_ok += 1
        return n_ok

    @torch.no_grad()
    def step(self, ok: torch.Tensor) -> None:
        """ok: 0-dim tensor on GPU, 1 for a normal update, 0 to skip this step (non-finite grads) -- momentum and params unchanged, no host sync needed.
        Parameters with grad None (value-only training) are left untouched."""
        mu = self.momentum
        okf = ok.float()
        if self.sf:     # schedule-free: this step's lr and averaging coefficient (warmup is linear in steps)
            k = self.sf_k
            lr = self.lr * ((k + 1) / self.sf_warmup if k < self.sf_warmup else 1.0)
            self.sf_lr_max = max(lr, self.sf_lr_max)
            w = ((k + 1) ** self.sf_r) * (self.sf_lr_max ** self.sf_power)
            self.sf_weight_sum += w
            ckp1 = w / self.sf_weight_sum if self.sf_weight_sum > 0 else 0.0
            self.sf_k = k + 1
        for (m, n), its in self.by_shape.items():
            its = [x for x in its if x[1].grad is not None]
            if not its:
                continue
            us = []
            for name, p, k in its:
                g = torch.nan_to_num(p.grad.float(), nan=0.0, posinf=0.0, neginf=0.0)
                buf = self.buf[name]
                buf.lerp_(g, okf * (1.0 - mu))
                us.append((g.lerp(buf, mu) if self.nesterov else buf).view(k, m, n))
            o = orthogonalize(torch.cat(us), self.ns_steps)
            off = 0
            if self.sf:
                scale = self.rms * max(m, n) ** 0.5
                for name, p, kk in its:
                    d = o[off:off + kk].reshape(p.shape).float() * scale
                    z = self.z[name]
                    p.lerp_(z.to(p.dtype), (okf * ckp1).to(p.dtype))
                    p.add_((d * (okf * lr * (self.sf_beta * (1.0 - ckp1) - 1.0))).to(p.dtype))
                    z.sub_(d * (okf * lr))
                    off += kk
                continue
            step = okf * (-self.lr * self.rms * max(m, n) ** 0.5)
            for name, p, k in its:
                p.add_(o[off:off + k].reshape(p.shape).to(p.dtype) * step)
                off += k

    @torch.no_grad()
    def x_of(self, name: str, p: torch.Tensor) -> torch.Tensor:
        """Schedule-free average x; just p itself if schedule-free is off or no step has been taken."""
        if not self.sf or not self.sf_k or name not in self.z:
            return p.detach()
        return ((p.detach().float() - (1.0 - self.sf_beta) * self.z[name]) / self.sf_beta).to(p.dtype)

    @torch.no_grad()
    def restart_average(self) -> int:
        """Restart schedule-free averaging from the current average (config.sf_restart, Fool decision record 19), as AdamScheduleFree.restart_average:
        params (y) and z become x, accumulated weight reset, lr_max re-recorded; step count sf_k kept (no new warmup), momentum kept. No-op without schedule-free. Returns the number of params processed."""
        if not self.sf:
            return 0
        n = 0
        for name, p, _ in self.items:
            if name not in self.z:
                continue
            if self.sf_k:
                p.copy_(self.x_of(name, p))
            self.z[name].copy_(p.detach().float())
            n += 1
        self.sf_weight_sum, self.sf_lr_max = 0.0, -1.0
        return n

    def state_dict(self) -> dict:
        sd = {"buf": {n: b.detach().cpu() for n, b in self.buf.items()}, "lr": self.lr, "momentum": self.momentum}
        if self.sf:
            sd["sf"] = {"z": {n: z.detach().cpu() for n, z in self.z.items()}, "k": self.sf_k, "weight_sum": self.sf_weight_sum,
                        "lr_max": self.sf_lr_max}
        return sd

    def load_state_dict(self, sd: dict) -> int:
        """Returns how many momenta were continued; with schedule-free, continues from sf state in the checkpoint (z and averaging progress) if present, otherwise starts from current params (set in the constructor)."""
        n_ok = 0
        for n, b in (sd.get("buf") or {}).items():
            if n in self.buf and self.buf[n].shape == b.shape:
                self.buf[n].copy_(b.to(self.buf[n].device)); n_ok += 1
        sf = sd.get("sf")
        if self.sf and sf:
            for n, z in (sf.get("z") or {}).items():
                if n in self.z and self.z[n].shape == z.shape:
                    self.z[n].copy_(z.to(self.z[n].device))
            self.sf_k, self.sf_weight_sum, self.sf_lr_max = int(sf.get("k", 0)), float(sf.get("weight_sum", 0.0)), float(sf.get("lr_max", -1.0))
        return n_ok
