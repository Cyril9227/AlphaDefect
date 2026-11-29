"""Grouped boss rollouts and their relative policy advantages."""

from __future__ import annotations

import numpy as np

MODE_COMBAT = 0


class BossRolloutGroup:
    """Collect complete rollouts from one saved pre-fight position."""

    def __init__(self, spec: dict, view, value, size: int):
        if size < 2:
            raise ValueError("A GRPO group needs at least two rollouts")
        self.spec = dict(spec)
        self.view = view
        self.value = value
        self.size = size
        self.pending = size
        self.active = 0
        self.episodes: list[dict] = []
        self.failed = False

    def next_spec(self, rng, rank: int) -> dict:
        if self.pending <= 0 or self.failed:
            raise RuntimeError("No GRPO rollout is waiting to start")
        self.pending -= 1
        self.active += 1
        return {**self.spec, "seed": f"G{rank}_{int(rng.integers(1 << 62))}"}

    def finish(self, episode: dict | None, failed: bool) -> bool:
        if self.active <= 0:
            raise RuntimeError("GRPO rollout finished without being started")
        self.active -= 1
        if failed or episode is None:
            self.failed = True
            self.pending = 0
            self.episodes.clear()
        elif not self.failed:
            self.episodes.append(episode)
        return self.pending == 0 and self.active == 0


def prepare_group(episodes: list[dict], size: int, version: int, max_policy_lag: int,
                  std_floor: float = 0.0, length_normalize: bool = True) -> list[dict] | None:
    """Validate a complete same-policy group and attach its policy advantages.

    Stale groups return None. Value targets remain the learner's ordinary GAE
    targets. The optional standard-deviation floor prevents tiny return differences
    from being scaled up to unit advantage. Length normalization is optional.
    """
    if size < 2 or len(episodes) != size:
        raise ValueError("Incomplete GRPO group")
    if not np.isfinite(std_floor) or std_floor < 0:
        raise ValueError("GRPO return standard-deviation floor must be finite and nonnegative")
    versions = []
    rewards = []
    lengths = []
    for episode in episodes:
        length = int(episode["len"])
        steps_version = np.asarray(episode["vers"])
        if episode["mode"] != MODE_COMBAT or episode.get("segment") or episode.get("stuck") or length < 1:
            raise ValueError("GRPO groups require complete combat episodes")
        if steps_version.shape != (length,):
            raise ValueError("GRPO rollout version information is incomplete")
        versions.extend(steps_version.tolist())
        rewards.append(float(episode["reward"]))
        lengths.append(length)
    if len(set(versions)) != 1:
        raise ValueError("GRPO rollouts used different policy versions")
    lag = version - int(versions[0])
    if lag < 0 or lag > max_policy_lag:
        return None
    returns = np.asarray(rewards, dtype=np.float64)
    if not np.isfinite(returns).all():
        raise ValueError("GRPO rollout returns must be finite")
    advantages = (returns - returns.mean()) / (max(returns.std(), std_floor) + 1e-8)
    mean_length = float(np.mean(lengths))
    return [
        {**episode, "grpo_advantage": float(advantage),
         "grpo_policy_weight": mean_length / length if length_normalize else 1.0}
        for episode, advantage, length in zip(episodes, advantages, lengths)
    ]


def policy_advantages(adv: np.ndarray, episodes: list[dict], fresh: np.ndarray,
                      macro: np.ndarray, legacy: np.ndarray,
                      gae_mix: float = 0.0, excluded: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mix grouped outcome advantages with decision-level critic advantages.

    `excluded` marks combat decisions left out of the ordinary normalization
    (the learner's search-distillation rows).
    """
    if not np.isfinite(gae_mix) or not 0.0 <= gae_mix <= 1.0:
        raise ValueError("GRPO GAE mix must be between 0 and 1")
    grpo_mask = np.concatenate([np.full(t["len"], "grpo_advantage" in t, bool) for t in episodes])
    normalized = np.zeros_like(adv)
    keep = ~excluded if excluded is not None else np.ones_like(fresh)
    for mask in (fresh & macro & ~legacy, fresh & ~macro & ~grpo_mask & keep):
        if mask.any():
            normalized[mask] = (adv[mask] - adv[mask].mean()) / (adv[mask].std() + 1e-8)
    weights = np.ones_like(adv, dtype=np.float32)
    if grpo_mask.any():
        relative = np.concatenate([np.full(t["len"], t.get("grpo_advantage", 0.0), np.float32) for t in episodes])
        weights = np.concatenate([np.full(t["len"], t.get("grpo_policy_weight", 1.0), np.float32) for t in episodes])
        grouped = grpo_mask & fresh & ~legacy
        normalized[grouped] = (1.0 - gae_mix) * relative[grouped]
        if gae_mix and grouped.any():
            values = adv[grouped]
            normalized[grouped] += gae_mix * (values - values.mean()) / (values.std() + 1e-8)
    return normalized, weights
