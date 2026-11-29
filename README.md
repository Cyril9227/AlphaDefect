# AlphaDefect (local Windows fork)

This is a personal fork of [AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public), the reinforcement-learning agents for **Slay the Spire 2** at Ascension 10 described in *AlphaDefect: Expert-Level AI for Slay the Spire 2* (Chen, Yu, Komiyama and Huang, 2026; [arXiv:2611.31076](https://arxiv.org/abs/2611.31076)). All credit for the engine, the training system, the search and the released networks goes to the upstream authors. To cite their work, use [CITATION.cff](CITATION.cff). The license and third-party notices are in [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).

The fork runs one pipeline on Windows against the installed Steam game **v0.111.1**:

| Path | Content |
|---|---|
| `engine/` | the upstream v0.113.1 headless engine, ported to game v0.111.1 |
| `python/` | observation parser, model, training (PPO plus grouped Act 3 boss practice) and evaluation |
| `tools/` | evaluation (`ability_test.py`), comparison (`ability_compare.py`), replay viewer, Act 3 boss exam, search tools (`sim_pimc.py`, `future/`, `search/`) and engine checks (`checks/`) |
| `ironclad/` | an Ironclad full-run reward experiment ([README](ironclad/README.md)) |
| `weights/`, `seeds/` | model card, manifests and checksums, and the paper's seed lists |

Local edits to the upstream search tools are listed in [tools/LOCAL_CHANGES.md](tools/LOCAL_CHANGES.md).

## Setup

Everything machine-specific lives in the ignored `.local/` folder:

- `.local/dotnet/`: a .NET 9 SDK.
- `.local/game-v0.111.1/`: the game assemblies copied from the Steam installation.
- `.local/game-user/`: the engine's user directory.

`.venv/` is a Python environment with PyTorch, NumPy and Pillow. Download the released networks into `weights/` (for example, `weights/files_v1/student_e_v165018.pt` for the Defect) as described in [weights/README.md](weights/README.md).

Build the engine from Git Bash:

```bash
./build.sh
```

Rebuild after you move or clone the repository. The build records the absolute path of `engine/catalog/vocab.txt`. If that path is stale, every token becomes `<unk>` and the engine exits with code 3.

On this setup, Triton can warn `Failed to find CUDA`. PyTorch can still use the GPU. To check, run `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"`.

## Play, view replays and compare

From PowerShell in the project folder:

```powershell
.\Run-Defect.ps1 -Runs 2 -Envs 2
```

The script evaluates the released Defect network and prints the locations of the results and the replay viewer. Open the viewer's `index.html` in a browser. The viewer uses artwork from the Steam installation. Use `-Checkpoint` for another network, `-SeedPrefix` for other seeds, `-Device cpu` for CPU inference and `-OutputDir` for the output folder.

`tools/ability_test.py` gives each checkpoint the observation format that is recorded in it (format 19 for the Defect). The engine's per-character default can be newer.

To compare a trained checkpoint with the released one on the same seeds:

```powershell
.\Compare-Defect.ps1 -Checkpoint .\out\grpo\latest.pt -Runs 100 -SeedPrefix FIXEVAL
```

The script prints the paired results and saves the details under `out/comparisons/`. Use a new seed prefix for the final comparison after you choose the settings. A few games are enough to check replays, but not to show which model is better.

## Train

Prepare a run from the released checkpoint, then start the trainer from the project folder:

```powershell
.\.venv\Scripts\python.exe -X utf8 .\prepare_training.py --output .\out\training
.\.venv\Scripts\python.exe -X utf8 -I python\train_defect.py --config .\out\training\starter-config.json
```

The preparation leaves the released checkpoint unchanged. It starts a fresh optimizer with a 10-update warmup and sets curriculum progress to 1.0. It targets 100,000 more decisions; change this with `--decisions`. The defaults suit one small GPU: 16 accumulated minibatches per optimizer step, a low learning rate, and a regularizer that keeps the policy close to the released checkpoint on all decisions.

The console prints one summary per update: session decisions, throughput, losses, reference KL, GRPO groups and Act 3 practice wins. Every metric is appended to `log.jsonl` in the run folder. Engine messages go to `engine.log`. Some engine messages are still in Chinese.

### Grouped Act 3 boss practice (GRPO)

```powershell
.\.venv\Scripts\python.exe -X utf8 .\prepare_training.py --grpo --output .\out\grpo
```

- `--group-size N` sets the rollouts per saved boss position (default 4, at least 2). Each group uses one policy version, resamples the game randomness and gives each rollout its normalized relative return. Full-run PPO and the value head stay active.
- `--grpo-hybrid` is an experiment. It uses two of the four engines for boss practice and mixes grouped advantages with critic advantages. It sets a floor of 0.25 on the group return standard deviation and gives each decision equal weight. It also prefers consecutive Act 3 boss fights.
- `--grpo-run-mode` trains grouped combat actions in the full-game policy mode. The critic keeps the combat-practice mode.
- `--act3-practice` uses the same boss practice with plain PPO, for comparison.
- `--boss-positions FILE` supplies saved positions sooner. FILE is JSONL with `snap`, `encounter` and `next` fields, and optional `id` and `w`. Otherwise, full runs fill the Act 3 pool as they reach those fights.
- `--seed` sets the training seed.

Equal-return groups have zero relative advantage. The log records accepted, stale and low-variance groups under `grpo`. Keep evaluation seeds separate from the training positions. Compare checkpoints before you treat a run as an improvement.

### Continue a run

```powershell
.\.venv\Scripts\python.exe -X utf8 .\extend_training.py --checkpoint .\out\grpo\latest.pt --output .\out\grpo-continued --decisions 1000000
.\.venv\Scripts\python.exe -X utf8 -I python\train_defect.py --config .\out\grpo-continued\continuation-config.json
```

The continuation copies the model and optimizer, keeps the training settings and starts a fresh actor random stream. `--decisions` is the number of additional decisions. Practice-position buffers are rebuilt after a restart. A moving-average export has no optimizer state, so continue its raw training checkpoint instead.

## Search

`tools/search/launch.py` sets the engine environment and starts shards of `tools/future/run_search.py` (information-set tree search). For example:

```powershell
.\.venv\Scripts\python.exe -X utf8 tools\search\launch.py --shards 4 --out out\search -- --seeds tools\search\dev512.json --runs 256 --ckpt weights\files_v6\ironclad_ema_v24782.pt --character IRONCLAD --req-extra '{\"obs_format\": 28}' --sims 32 --rooms Boss,Elite --procs 4 --roots
```

`tools/search/compare.py` and `tools/search/diverge.py` compare search runs. `tools/sim_pimc.py` and `tools/future/boss_pimc.py` are the rollout searches. The engine checks in `tools/checks/` use `tools/checks/env.sh` for their environment. `compare22.py`, and `audit_previews.py --engine old`, need an old v0.111.0 engine build that is no longer in this repository.

## Ironclad experiment

See [ironclad/README.md](ironclad/README.md).
