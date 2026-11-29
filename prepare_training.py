"""Create a local training run from the released Defect checkpoint."""

import argparse
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "weights" / "files_v1" / "student_e_v165018.pt"


def training_config(checkpoint: dict, args: argparse.Namespace, output: Path) -> dict:
    """Build a small-GPU configuration without changing the released checkpoint."""
    config = dict(checkpoint["config"])
    config.update(
        run_dir=str(output),
        actors=1,
        envs_per_actor=4,
        actor_device="cuda",
        learner_device="cuda",
        actor_threads=1,
        learner_threads=1,
        actor_nice=0,
        batch_steps=2048,
        minibatch=32,
        grad_accum=16,
        lr=2e-5,
        opt_warmup=10,
        target_kl=0.005,
        combat_anchor_coef=0.1,
        combat_anchor_rows="all",
        combat_anchor_until=None,
        combat_anchor_ckpt=str(CHECKPOINT),
        run_fraction=1.0,
        run_segment_steps=32,
        grpo_group_size=0,
        grpo_practice_fraction=1.0,
        grpo_return_std_floor=0.0,
        grpo_length_normalize=True,
        grpo_gae_mix=0.0,
        grpo_policy_as_run=False,
        act3_boss_practice=False,
        chain_problems="",
        learner_fast=False,
        learner_compile=False,
        collate_workers=0,
        eval_runs=0,
        eval_envs=0,
        total_steps=checkpoint["total_steps"] + args.decisions,
    )
    if args.grpo or args.act3_practice or args.boss_positions:
        config.update(run_fraction=0.75, act3_boss_practice=True)
    if args.grpo:
        config["grpo_group_size"] = args.group_size
    if getattr(args, "grpo_hybrid", False):
        config.update(run_fraction=0.5, grpo_return_std_floor=0.25,
                      grpo_length_normalize=False, grpo_gae_mix=0.5,
                      second_boss_share=0.0)
    if getattr(args, "grpo_run_mode", False):
        config["grpo_policy_as_run"] = True
    if getattr(args, "seed", None) is not None:
        config["seed"] = args.seed
    if args.boss_positions:
        config["chain_problems"] = str(args.boss_positions.resolve())
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out" / "training")
    parser.add_argument("--decisions", type=int, default=100_000)
    parser.add_argument("--grpo", action="store_true", help="Use grouped Act 3 boss practice")
    parser.add_argument("--group-size", type=int, default=4, help="Rollouts per GRPO boss position")
    parser.add_argument("--grpo-hybrid", action="store_true", help="Experimental grouped outcome and critic-advantage mix")
    parser.add_argument("--grpo-run-mode", action="store_true", help="Train grouped combat actions in full-game policy mode")
    parser.add_argument("--seed", type=int, help="Training random seed")
    parser.add_argument("--act3-practice", action="store_true", help="Use Act 3 boss practice with PPO")
    parser.add_argument("--boss-positions", type=Path, help="Optional JSONL file of saved Act 3 boss positions")
    args = parser.parse_args()
    if args.decisions < 1:
        parser.error("--decisions must be positive")
    if args.grpo and args.group_size < 2:
        parser.error("--group-size must be at least 2")
    if args.grpo_hybrid and not args.grpo:
        parser.error("--grpo-hybrid requires --grpo")
    if args.grpo_run_mode and not args.grpo:
        parser.error("--grpo-run-mode requires --grpo")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.boss_positions and not args.boss_positions.is_file():
        parser.error("--boss-positions must name an existing file")
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Training directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = training_config(checkpoint, args, output)
    # The export omits training progress and optimizer state. Start a fresh
    # optimizer at the advanced curriculum used for this mature checkpoint.
    checkpoint["progress"] = 1.0
    temporary = output / "latest.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(output / "latest.pt")
    (output / "starter-config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared a run targeting {args.decisions:,} additional decisions in {output}")
    print("Start training from the project folder with:")
    config_path = output / "starter-config.json"
    print(f'  .\\.venv\\Scripts\\python.exe -X utf8 -I python\\train_defect.py --config "{config_path}"')


if __name__ == "__main__":
    main()
