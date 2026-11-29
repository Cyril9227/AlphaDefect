import sys
import subprocess
import json
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from extend_training import continuation_config


def test_continuation_preserves_recipe_and_advances_from_saved_progress():
    checkpoint = {"config": {"lr": 0.00002, "grpo_gae_mix": 0.5, "run_dir": "old", "total_steps": 200},
                  "version": 1, "total_steps": 175, "opt": {"state": {}}}
    result = continuation_config(checkpoint, Path("new"), 500)
    assert result == {"lr": 0.00002, "grpo_gae_mix": 0.5, "run_dir": "new", "total_steps": 675}
    assert checkpoint["config"]["run_dir"] == "old"


def test_continuation_rejects_missing_optimizer_or_invalid_budget():
    with pytest.raises(ValueError, match="no optimizer"):
        continuation_config({"config": {}, "total_steps": 100}, Path("new"), 10)
    with pytest.raises(ValueError, match="positive"):
        continuation_config({"config": {}, "total_steps": 100, "opt": {}}, Path("new"), 0)


def test_preparation_copies_checkpoint_without_overwriting_source(tmp_path):
    source = tmp_path / "source.pt"
    target = tmp_path / "next"
    torch.save({"version": 3, "total_steps": 100, "config": {"lr": 2e-5}, "opt": {"state": {}}}, source)
    before = source.read_bytes()
    script = Path(__file__).resolve().parents[2] / "extend_training.py"
    command = [sys.executable, str(script), "--checkpoint", str(source), "--output", str(target), "--decisions", "500"]
    subprocess.run(command, check=True, capture_output=True, text=True)
    config = json.loads((target / "continuation-config.json").read_text(encoding="utf-8"))
    assert config["total_steps"] == 600 and config["run_dir"] == str(target.resolve())
    assert (target / "latest.pt").read_bytes() == before == source.read_bytes()
    assert subprocess.run(command, capture_output=True).returncode != 0
