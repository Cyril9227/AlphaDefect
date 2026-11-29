# Refactor notes (2026-11-30)

This repo is a fork of [hmty-CHEN/AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public), trimmed to run locally on Windows against Steam game v0.111.1.

## What changed vs upstream
- **One pipeline.** Everything runs from the top-level `engine/`, `python/` and `tools/` folders. The paper ran from `game-v0.111.0/`, which is now deleted.
- **`engine/` is the local port** of upstream's v0.113.1 engine to game v0.111.1. Build it with `build.sh`. Rebuild after moving the repo, because the build stores the absolute path of `engine/catalog/vocab.txt`.
- **Local training work** was merged into the top-level code: GRPO Act 3 boss practice (`python/sts2rl/grpo.py`), regularized optimization (`optimization.py`), console reporting (`reporting.py`), and the root scripts (`prepare_training.py`, `extend_training.py`, `Run-Defect.ps1`, `Compare-Defect.ps1`).
- **Search tools.** `tools/search/` and `tools/checks/` came from the old `game-v0.111.1/` folder. The local edits to the search tools are listed in `tools/LOCAL_CHANGES.md`. `ironclad/` holds the Ironclad experiments.
- **Removed:** `paper/`, `results/`, `docs/`, `data/`, `zh/`, `rust-engine/`, `game-v0.111.0/`, `game-v0.114.0/`, the tools nothing used, and the unit tests. All of it can be read with `git show f77831b:<path>`.
- **Language.** Comments are in English, except under `engine/`, which stays Chinese. Chinese string literals remain where code matches on them or where they name files.

## Known caveats
- **Engine port drift.** The port is not bit-identical to the old v0.111.0 engine. One enemy feature (`et[2]`) is 4.0 where the old engine gave 4.2 or 4.5, so the Defect model's decisions drift slightly. Outcomes on seeds TEST0000 and TEST0001 are unchanged: both are wins.
- **GRPO groups untested.** The GRPO group path has not run end to end, because short runs never reach Act 3. Test it with a longer run or a `--boss-positions` file.
- **Broken checks.** `tools/checks/compare22.py` and `audit_previews.py --engine old` need the deleted old engine.
