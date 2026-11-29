"""Prepare a longer run from an existing training checkpoint without overwriting it."""

import argparse
import json
import shutil
from pathlib import Path

import torch


def continuation_config(checkpoint: dict, output: Path, decisions: int) -> dict:
    if decisions < 1:
        raise ValueError("Additional decisions must be positive")
    if "opt" not in checkpoint:
        raise ValueError("Checkpoint has no optimizer state; prepare a fresh run instead")
    if "config" not in checkpoint or "total_steps" not in checkpoint or "version" not in checkpoint:
        raise ValueError("Checkpoint is missing its training configuration or progress")
    config = dict(checkpoint["config"])
    config.update(run_dir=str(output), total_steps=int(checkpoint["total_steps"]) + decisions)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Existing training checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory for the continuation")
    parser.add_argument("--decisions", type=int, required=True, help="Additional decisions to train")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("--checkpoint must name an existing training checkpoint")
    if args.decisions < 1:
        parser.error("--decisions must be positive")
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Training directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "latest.tmp"
    try:
        shutil.copyfile(args.checkpoint, temporary)
        checkpoint = torch.load(temporary, map_location="cpu", weights_only=False)
        config = continuation_config(checkpoint, output, args.decisions)
        version = checkpoint["version"]
    except (TypeError, ValueError) as e:
        temporary.unlink(missing_ok=True)
        parser.error(str(e))
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    del checkpoint
    temporary.replace(output / "latest.pt")
    config_path = output / "continuation-config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {args.decisions:,} additional decisions from version {version} in {output}")
    print("Start training from the project folder with:")
    print(f'  .\\.venv\\Scripts\\python.exe -X utf8 -I python\\train_defect.py --config "{config_path}"')


if __name__ == "__main__":
    main()
