"""Small, testable helpers for the learner's optimizer schedule."""

import numpy as np


def actor_random_seed(seed: int, rank: int, resumed_version: int | None) -> int:
    """Keep fresh-run seeds stable and derive new actor streams after a resume."""
    if resumed_version is None:
        return seed * 1000 + rank
    return int(np.random.SeedSequence([seed, rank, resumed_version]).generate_state(1, dtype=np.uint64)[0])


def scheduled_learning_rate(lr: float, version: int, decay_until: int | None,
                            final_fraction: float, warmup_left: int,
                            warmup_total: int) -> tuple[float, int, bool]:
    """Return the rate for this update, remaining warmup, and whether it was active."""
    if warmup_total < 0 or not 0 <= warmup_left <= warmup_total:
        raise ValueError("Optimizer warmup progress does not match the configured duration")
    rate = lr * (1.0 - (1.0 - final_fraction) * min(1.0, version / decay_until)) if decay_until else lr
    active = warmup_left > 0
    if active:
        rate *= 0.1 + 0.9 * (warmup_total - warmup_left + 1) / warmup_total
        warmup_left -= 1
    return rate, warmup_left, active
