"""Shared parts of the first future-rollout trials: candidate representations from the frozen policy network, and a small residual head on the candidate scores.

Candidate representation z = input of the candidate head cand_mlp, [ha, hb, act, g] (4d = 1,024 dims, see model.py forward_all), wired as in section 6.3 of the report:
the new head reads the public g and the candidate references, not the privileged value-side path. The residual head's last layer is zeroed, so attaching it leaves the logits unchanged.

Only in-combat candidates are handled (cand_mlp; the out-of-combat cand_mlp_m is untouched): every decision in the act 3 double-boss exam is a combat decision.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ResidualHead(nn.Module):
    """z -> residual logit; with kind=pred it outputs m future readouts and residual = alpha * readout[0] (dim 0 is a value estimate on the same scale as the rollout score)."""

    def __init__(self, d_in: int = 1024, hidden: int = 128, out: int = 1, kind: str = "residual", alpha: float = 1.0, zero: bool = True):
        super().__init__()
        self.kind, self.alpha = kind, float(alpha)
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, out))
        if zero:
            nn.init.zeros_(self.net[2].weight); nn.init.zeros_(self.net[2].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.float())

    def logit(self, z: torch.Tensor) -> torch.Tensor:
        y = self.forward(z)
        return y[:, :1] if self.kind == "residual" else self.alpha * y[:, :1]

    def save(self, path: str, **meta) -> None:
        torch.save({"kind": self.kind, "alpha": self.alpha, "shape": [self.net[0].in_features, self.net[0].out_features, self.net[2].out_features],
                    "state": self.state_dict(), **meta}, path)

    @staticmethod
    def load(path: str, device="cpu") -> "ResidualHead":
        b = torch.load(path, map_location="cpu", weights_only=False)
        d_in, h, out = b["shape"]
        m = ResidualHead(d_in, h, out, kind=b["kind"], alpha=b.get("alpha", 1.0), zero=False)
        m.load_state_dict(b["state"])
        return m.to(device).eval()


def attach_residual(net, path: str, device, scale: float = 1.0):
    """Attach the residual head to the output of net.cand_mlp (forward hook); afterwards net's combat candidate score = original score + scale * residual. Returns the head (hook handle in head._hook)."""
    head = ResidualHead.load(path, device)

    def hook(mod, inp, out):
        with torch.no_grad():
            return out + (scale * head.logit(inp[0])).to(out.dtype)
    head._hook = net.cand_mlp.register_forward_hook(hook)
    return head


class Capture:
    """Record the combat candidates' z (the cand_mlp input) during forward. The whole batch must be combat decisions (macro decisions use cand_mlp_m, not seen here)."""

    def __init__(self, net):
        self.z = None
        self.h = net.cand_mlp.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.z = inp[0].detach()

    def close(self):
        self.h.remove()


@torch.no_grad()
def extract(net, frames, device, mode: int = 0, chunk: int = 256):
    """frames: list of Obs (all in-combat decisions). Returns [(z: float16[n_i, 1024], logits: float32[n_i]), ...] and values float32[N].
    Runs forward in chunks; checks that the rows captured by the hook equal the total candidate count (order as Ragged: by frame, then by candidate)."""
    from sts2rl.features import Ragged, collate_ragged
    import sim_pimc as X
    cap = Capture(net)
    out, vals = [], []
    try:
        for i in range(0, len(frames), chunk):
            fs = [X._no_priv(o) for o in frames[i:i + chunk]]
            b = collate_ragged(Ragged.from_obs(fs, np.full(len(fs), mode))).to(device)
            logits, values = net(b)
            z = cap.z
            ns = [int(o.num_actions) for o in fs]
            if z.shape[0] != sum(ns):
                raise RuntimeError(f"hook captured {z.shape[0]} rows but there are {sum(ns)} candidates (out-of-combat decisions in the batch?)")
            zz = z.half().cpu().numpy()
            lg = logits.float().cpu().numpy()
            s = 0
            for j, n in enumerate(ns):
                out.append((zz[s:s + n], lg[j, :n].copy()))
                s += n
            vals.append(values.float().cpu().numpy())
    finally:
        cap.close()
    return out, np.concatenate(vals) if vals else np.zeros(0, np.float32)
