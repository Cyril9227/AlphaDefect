# Local Windows setup

This checkout contains the AlphaDefect v0.111.0 code, benchmark seeds and the released Defect model. It is configured against the installed Steam game v0.111.1. The local .NET 9 SDK and game resources are in `.local/`; `.venv/` uses the existing `C:\Users\cyril\miniconda3\envs\dev` environment for PyTorch and NumPy.

## Play and view a replay

From PowerShell in this folder, run:

```powershell
.\Run-Defect.ps1 -Runs 2 -Envs 2
```

The script prints the locations of the results and the replay viewer. Open the viewer's `index.html` in a browser. It can step through or autoplay recorded decisions and uses artwork from the Steam installation. The viewer controls are in Chinese. Use `-Device cpu` for CPU inference or `-OutputDir` to choose an output folder.

Two sample runs are already available in `out/replay/index.html`.

## Prepare training

```powershell
.\.venv\Scripts\python.exe -X utf8 .\prepare_training.py
cd game-v0.111.0
..\.venv\Scripts\python.exe -X utf8 -I python\train_defect.py --config ..\out\training\starter-config.json
```

The preparation script creates `out/training/` and leaves the released checkpoint intact. It starts a fresh optimizer, assumes advanced curriculum progress of 1.0, and targets 100,000 additional decisions. Use `--decisions` and `--output` to change those. The local defaults accumulate 16 small minibatches before an optimizer step, use a lower learning rate, and regularize the policy toward the released checkpoint across combat and non-combat decisions. These safeguards reduce abrupt drift but do not guarantee an improved model. New checkpoints preserve optimizer warmup progress, and a resumed run derives a fresh actor random stream from the saved version.

For grouped Act 3 boss practice, prepare a separate run with:

```powershell
.\.venv\Scripts\python.exe -X utf8 .\prepare_training.py --grpo --output .\out\grpo-new
cd game-v0.111.0
..\.venv\Scripts\python.exe -X utf8 -I python\train_defect.py --config ..\out\grpo-new\starter-config.json
```

The earlier `out/grpo/starter-config.json` is retained with the regressed run for comparison. It uses the old, overly aggressive optimizer settings; create a new configuration as shown above instead of resuming that run.

GRPO defaults to four rollouts per saved boss position. Set `--group-size` to use another size of at least two. Each group uses one policy version, resamples game randomness, and assigns a normalized relative return to each rollout. The existing value head and full-run PPO updates remain active. Equal-return groups have zero relative policy advantage. The trainer records accepted groups, stale groups, and return variation in `log.jsonl` under `grpo`.

An experimental variant is available with `--grpo --grpo-hybrid`. It uses two of the four engines for boss practice, mixes grouped outcome advantages with normalized per-decision critic advantages, floors the group return standard deviation at 0.25, and gives each decision equal policy weight rather than normalizing each fight by its length. It prioritizes consecutive Act 3 boss fights. This is a hybrid experiment, not a guarantee of improvement; compare it on fresh seeds before choosing a checkpoint. Use `--seed` to choose the training environment seed. The full log records grouped decisions, consecutive-fight groups and low-variance groups.

Add `--grpo-run-mode` to train grouped combat actions with the same policy mode used during full games. Its critic still uses the combat-practice mode and reward scale. This alignment is also experimental and should be evaluated against the original before use.

To train an existing checkpoint longer while keeping the original run intact, prepare a separate continuation from the project folder:

```powershell
.\.venv\Scripts\python.exe -X utf8 .\extend_training.py --checkpoint .\out\grpo-new\latest.pt --output .\out\grpo-continued --decisions 1000000
cd game-v0.111.0
..\.venv\Scripts\python.exe -X utf8 -I python\train_defect.py --config ..\out\grpo-continued\continuation-config.json
```

The continuation copies the saved model and optimizer, keeps the existing training settings, and starts a fresh actor random stream. In-memory practice-position and auxiliary-training buffers are rebuilt after a restart. `--decisions` is the number of additional decisions, not the final total. An inference-only moving-average export has no optimizer state; continue its underlying raw training checkpoint instead. Compare saved checkpoints periodically on development seeds and reserve separate seeds for the final test.

The training console prints one compact summary per update, including session decisions, throughput, policy/value loss, reference-policy KL, GRPO groups and Act 3 practice wins. The decisions counter starts at zero when training starts or resumes and its target is the remaining number of decisions for that session. Group counts and practice wins describe that update, not an evaluation win rate. Loss values and reference KL alone do not show whether the agent is improving.

Every update's full set of metrics is appended to the run's `log.jsonl`, regardless of the console logging interval. For the command above that is `out/grpo-new/log.jsonl`; the engine writes its own diagnostic messages to `out/grpo-new/engine.log`. Some messages from the upstream game engine may still be in Chinese. Existing log files are kept when training resumes.

On this Windows setup, Triton may warn `Failed to find CUDA` while looking for CUDA development files. PyTorch's CUDA runtime can still use the GPU, and the prepared training configuration leaves `learner_compile` disabled. Check CUDA availability with `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` from the project folder. Enabling compiled training in the future may require additional compiler tools.

The positions are saved before combat, so fresh randomness can produce different opening hands and enemy behavior. Full runs populate the Act 3 pool as they reach those fights. An optional `--boss-positions` JSONL file can provide saved positions sooner. Each line needs `snap`, `encounter` and `next` fields, with optional `id` and positive `w` fields. Keep evaluation seeds separate from positions used for training.

For a PPO comparison using the same targeted boss-practice setup, use `--act3-practice` in place of `--grpo` and choose a separate output directory. Both approaches start from the released checkpoint, which contains network weights without the original optimizer state. The GRPO update uses PPO clipping, the reference-policy regularizer and the existing approximate-KL stopping rule. Save and compare checkpoints before treating a training run as an improvement.

To compare a trained checkpoint against the original on the same 100 seeds, run from the project folder:

```powershell
.\Compare-Defect.ps1 -Checkpoint .\out\grpo-new\latest.pt -Runs 100 -SeedPrefix FIXEVAL
```

Use a new seed prefix for a final comparison after choosing settings. The script prints the paired results and saves detailed results and replays in a new folder under `out/comparisons/`.

To watch and evaluate a trained checkpoint, return to the project folder and run:

```powershell
cd ..
.\Run-Defect.ps1 -Checkpoint .\out\grpo-new\latest.pt -Runs 10 -SeedPrefix GRPOHOLDOUT
```

Use the same `-SeedPrefix`, `-Runs` and `-Envs` for the PPO checkpoint to compare them on the same held-out games. Each run writes to a separate output folder by default. A small number of games is useful for checking replays but is not enough to establish which model scores better.

## Version and checkout details

The engine's compatibility check passed against v0.111.1, and two Defect runs completed. During the compatibility check, three starting-event options were mapped to the unknown vocabulary ID. Treat model performance on this game build as unverified until it has been evaluated on a larger seed set.

Git uses a selective checkout. Other game versions, paper data and the authors' machine-specific remote scripts remain available in the repository history. The local `core.protectNTFS` setting is disabled for this checkout because the upstream history contains filenames Windows cannot represent; the selected files avoid those paths. The replay and training output directories are ignored by Git.
