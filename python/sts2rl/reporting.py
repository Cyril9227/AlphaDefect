"""Compact console summaries for training updates."""


def training_progress(record: dict, session_start: int, target: int) -> str:
    """Summarize one update; the complete record remains in log.jsonl."""
    completed = max(0, int(record["total_steps"]) - session_start)
    goal = max(0, target - session_start)
    percent = min(100.0, 100.0 * completed / goal) if goal else 100.0
    parts = [
        f"Update {record['version']}",
        f"session decisions {completed:,}/{goal:,} ({percent:.1f}%)",
        f"{record['sps']:,} decisions/s",
        f"policy loss {record['loss_pi']:.4f}",
        f"value loss {record['loss_v']:.4f}",
    ]
    if record.get("anchor_kl") is not None:
        parts.append(f"reference KL {record['anchor_kl']:.4f}")
    grpo = record.get("grpo")
    if grpo is not None:
        groups = grpo.get("groups", 0)
        rollouts = grpo.get("rollouts", 0)
        no_signal = grpo.get("zero_variance_groups", 0)
        parts.append(f"GRPO {groups} groups / {rollouts} fights ({no_signal} with equal rewards)")
        if grpo.get("stale_groups", 0):
            parts.append(f"stale groups {grpo['stale_groups']}")
    boss_n = record.get("boss_n", [0, 0, 0])[2]
    if boss_n:
        parts.append(f"Act 3 practice wins {record['boss_wins'][2]}/{boss_n}")
    if record.get("nan_skipped", 0):
        parts.append(f"WARNING: {record['nan_skipped']} non-finite gradient batches skipped")
    if record.get("stuck", 0):
        parts.append(f"stuck fights {record['stuck']}")
    return " | ".join(parts)
