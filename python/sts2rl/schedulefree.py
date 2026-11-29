"""Schedule-Free Adam (Defazio et al. 2024, "The Road Less Scheduled"; follows AdamWScheduleFreeReference in facebookresearch/schedule_free,
without weight decay). Added 2026-11-15 to validate schedule-free averaging on Adam before Muon.

Three parameter sets: z is the base iterate updated with a fixed lr (state["z"]), x is the weighted average of z (for eval and release), y = (1−β1)·z + β1·x is where gradients are taken.
Model parameters always hold y, and the learner's forward/backward runs on y; x = (y − (1−β1)·z) / β1 is computed only on export (x_state), with no parameter swapping.
Each step (k from 0):
    lr_k = lr x warmup factor; weight c_k = lr_max^weight_lr_power x (k+1)^r, ckp1 = c_k / Σc
    v <- β2·v + (1−β2)·g²; ĝ = g / (√(v / (1 − β2^n)) + eps), n = this parameter's own update count (second moments taken over from Adam get a huge n, i.e. no correction;
    new parameters start at 0 and are corrected as usual, so early steps are not too large while v is small)
    y ← (1−ckp1)·y + ckp1·z；y ← y + lr_k·(β1·(1−ckp1) − 1)·ĝ；z ← z − lr_k·ĝ
Parameters without grads are skipped and get no state (Muon-managed 2D weights: guarded_step updates them with Muon first, then clears their grads); exported as-is.
"""
from __future__ import annotations

import torch


class AdamScheduleFree(torch.optim.Optimizer):
    def __init__(self, params, lr: float, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-5, warmup_steps: int = 0,
                 r: float = 0.0, weight_lr_power: float = 2.0):
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, warmup_steps=int(warmup_steps), r=r, weight_lr_power=weight_lr_power,
                        k=0, weight_sum=0.0, lr_max=-1.0)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            beta1, beta2 = g["betas"]
            k, warm = g["k"], g["warmup_steps"]
            sched = (k + 1) / warm if k < warm else 1.0
            lr = g["lr"] * sched
            g["lr_max"] = lr_max = max(lr, g["lr_max"])
            weight = ((k + 1) ** g["r"]) * (lr_max ** g["weight_lr_power"])
            g["weight_sum"] = ws = g["weight_sum"] + weight
            ckp1 = weight / ws if ws > 0 else 0.0
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "z" not in st:
                    st["z"] = p.detach().clone()
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    st["n"] = 0
                z, v = st["z"], st["exp_avg_sq"]
                st["n"] += 1
                st["sf_steps"] = st.get("sf_steps", 0) + 1
                v.mul_(beta2).addcmul_(p.grad, p.grad, value=1.0 - beta2)
                bc2 = 1.0 - beta2 ** min(st["n"], 100_000)
                gh = p.grad / (v / bc2).sqrt().add_(g["eps"])
                p.lerp_(z, ckp1)
                p.add_(gh, alpha=lr * (beta1 * (1.0 - ckp1) - 1.0))
                z.sub_(gh, alpha=lr)
            g["k"] = k + 1
        return loss

    # ---- Export and conversion

    @torch.no_grad()
    def x_of(self, p: torch.Tensor) -> torch.Tensor:
        """Average x of parameter p; p itself if never updated by schedule-free (Muon-managed, or no grad since switching)."""
        st = self.state.get(p)
        if not st or "z" not in st or not st.get("sf_steps"):
            return p.detach()
        beta1 = next(g["betas"][0] for g in self.param_groups if any(q is p for q in g["params"]))
        return (p.detach() - (1.0 - beta1) * st["z"]) / beta1

    @torch.no_grad()
    def x_state(self, net: torch.nn.Module) -> dict[str, torch.Tensor]:
        """State dict of the whole network with parameters replaced by the average x (buffers as-is), on CPU: for checkpoints and tests."""
        named = dict(net.named_parameters())
        return {k: (self.x_of(named[k]).to(v.dtype) if k in named else v).detach().cpu() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def restart_average(self) -> int:
        """Restart averaging from the current average (config.sf_restart, Fool decision record 19): params (y) and z become x, accumulated weight reset, lr_max re-recorded;
        the next averaging coefficient is 1 (x is the new z), after which x averages only later z. Step k and per-param sf_steps and n are kept (no new warmup or bias correction), second moments kept.
        Returns the number of params processed."""
        n = 0
        for g in self.param_groups:
            beta1 = g["betas"][0]
            for p in g["params"]:
                st = self.state.get(p)
                if not st or "z" not in st:
                    continue
                if st.get("sf_steps"):
                    p.copy_((p - (1.0 - beta1) * st["z"]) / beta1)
                st["z"].copy_(p)
                n += 1
            g["weight_sum"], g["lr_max"] = 0.0, -1.0
        return n

    def adam_state_dict(self) -> dict:
        """State loadable by plain Adam when switching back (first moment 0, second moment copied, step k): checkpoints from the schedule-free branch can go back to mainline training."""
        sd = self.state_dict()
        state = {}
        for i, st in sd["state"].items():
            if "exp_avg_sq" in st:
                state[i] = {"step": torch.tensor(float(max(1, self.param_groups[0]["k"]))), "exp_avg": torch.zeros_like(st["exp_avg_sq"]),
                            "exp_avg_sq": st["exp_avg_sq"]}
        groups = [{"params": g["params"], "lr": g["lr"], "betas": g["betas"], "eps": g["eps"], "weight_decay": 0, "amsgrad": False,
                   "maximize": False, "foreach": None, "capturable": False, "differentiable": False, "fused": None} for g in sd["param_groups"]]
        return {"state": state, "param_groups": groups}

    @classmethod
    def from_adam(cls, adam: torch.optim.Optimizer, lr: float, betas=(0.9, 0.999), warmup_steps: int = 0, r: float = 0.0,
                  weight_lr_power: float = 2.0, sf_state: dict | None = None, exclude: set[int] | None = None) -> tuple["AdamScheduleFree", str]:
        """Build schedule-free Adam from Adam's param groups. Continue from sf_state (the schedule-free branch's own checkpoint) if present; otherwise z starts from current params, second moments continue from Adam's
        (already converged, no bias correction), and averaging accumulates from zero. exclude = param ids updated by another optimizer (Muon's 2D weights), no state for them. Returns (optimizer, message)."""
        eps = adam.param_groups[0].get("eps", 1e-5)
        sf = cls([{"params": g["params"]} for g in adam.param_groups], lr=lr, betas=betas, eps=eps, warmup_steps=warmup_steps, r=r,
                 weight_lr_power=weight_lr_power)
        if sf_state:
            sf.load_state_dict(sf_state)
            for g in sf.param_groups:
                g["lr"], g["warmup_steps"] = lr, int(warmup_steps)
            n = sum(1 for st in sf.state.values() if "z" in st)
            return sf, f"resuming schedule-free state from checkpoint ({n} params, {sf.param_groups[0]['k']} steps taken)"
        n = 0
        for g in sf.param_groups:
            for p in g["params"]:
                v = (adam.state.get(p) or {}).get("exp_avg_sq")
                if v is not None and v.shape == p.shape and id(p) not in (exclude or set()):
                    sf.state[p] = {"z": p.detach().clone(), "exp_avg_sq": v.detach().clone(), "n": 100_000}
                    n += 1
        return sf, f"switched from Adam: z from current params, second moments continued from Adam for {n}, averaging from zero"
