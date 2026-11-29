# Local changes to the upstream search tools

The files in this folder come from `git show HEAD:<path>` and keep the upstream relative layout:

| File | Upstream path |
|---|---|
| `tools/sim_pimc.py` | `tools/sim_pimc.py` |
| `tools/future/boss_pimc.py` | `tools/future/boss_pimc.py` |
| `tools/future/tree_search.py` | `tools/future/tree_search.py` |
| `tools/future/run_search.py` | `tools/future/run_search.py` |

Unmodified copies are in `tools/search/upstream/` for diffing (`diff -u search/upstream/run_search.py tools/future/run_search.py`).
Every local edit carries a `LOCAL` comment.

The search algorithm, its constants and its random seeding are unchanged: root sequential halving over the top 4 candidates (`--k 4`),
32 simulations, Gumbel-style selection below the root, final choice by log prior + Q/λ (`--decide kl`, `--lam 0.06`, `--min-visits 4`),
gate `--tau 0.9`, value-head leaves with privileged tokens zeroed (`strip_priv=True`), worlds restored from a snapshot and reseeded with
`"rewards": true`, `auto_single`, decision seed `crc32(f"{seed}:{step}:{policy_seed}")`.

## Edits

1. `boss_pimc.py`, path setup. Upstream computes `REPO = parents[2]` and adds `REPO/tools` and `REPO/python` to `sys.path`.
   The tools are one level deeper here, so `REPO = parents[3]` (repository root, so the top-level `python/` package is imported,
   the same one `ironclad/` uses, with its v0.113.1 catalog) and `TOOLS = parents[1]` (`game-v0.111.1/tools`, for `sim_pimc`).
2. `sim_pimc.py`: `REPO = parents[2]` for the same reason.
3. `boss_pimc.py`: if `STS2_DOTNET` is set, `sts2env.env.DOTNET` is set to it. Upstream uses `~/.dotnet/dotnet`
   (home-directory default, not present on Windows); the repo's `.local/dotnet/dotnet.exe` is used instead.
4. `boss_pimc.py`, `tree_search.py`, `run_search.py`: `--dll` defaults to `$STS2_DLL` and is required when that is unset
   (upstream default was `REPO/engine/.../Sts2Headless.dll`).
5. `boss_pimc.py`: `--async` (uses `selectors` on pipes, which Windows does not support) raises a clear error on Windows.
   `run_search.py` always sets `async_ = False`, so the measured path never reaches it. No other POSIX-only code is on the
   `run_search` path: the engine pipes are read with blocking reads, there is no `fork`, `os.nice`, or `~/.local/share` use.
6. `run_search.py`: new `--roots` option (see format below). Off by default; the run is unchanged with it on (it only writes).
7. `run_search.py`: every line of `runs_s<k>.jsonl` gets `dll_sha256`, the SHA-256 of the DLL used.
8. Shell wrappers (`run_eval.sh`, `tree_eval.sh`) are replaced by `tools/search/launch.py`, which sets
   `STS2_GAME_DIR` (from the plan file), `STS2_USER_DIR`, `STS2_DOTNET`, `STS2_DLL` (default: `engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll`,
   a copy of the port's build output) and starts N shard processes, writing their PIDs to `<out>/pids.json`.

Run-time arguments used for the Ironclad network (not code changes): `--character IRONCLAD --req-extra '{"obs_format": 28}'`.
`--req-extra` is an upstream option; it is added to the real and the simulation resets.

## Root record format (`--roots`)

`<out>/roots_s<shard>.jsonl`, one JSON object per search (every gated decision in a searched room), written in step order:

| Field | Meaning |
|---|---|
| `v` | network version from the checkpoint |
| `seed`, `step` | run seed; index of the real decision in the run (0-based, counts every engine step including single-candidate frames) |
| `act`, `floor` | from the root frame (`act` 0-based) |
| `room`, `fight_act`, `enc` | room type of the current fight (`Boss`, `Elite`, ...), its act, encounter id |
| `in_combat` | root frame flag |
| `n` | number of candidates |
| `frame` | base64 of the raw engine frame bytes (format 28); decode with `sts2env.protocol.parse(base64.b64decode(frame))` to re-encode |
| `keys` | per candidate: semantic key (`sim_pimc.cand_keys` without the duplicate counter), as a JSON list |
| `p` | per candidate: policy probability (run mode, softmax over the `n` logits) |
| `cands` | candidate indices entered at the root (lowest index for each merged key); always contains the greedy key |
| `q` | `{candidate index: [mean return Q, completed visits]}` for root candidates with at least one completed simulation |
| `greedy` | argmax of `p` |
| `best` | index returned by the search |
| `chosen` | index actually played (`best` if its key differs from the greedy key, otherwise `greedy`) |
| `sims`, `ms` | completed simulations and wall time of the search |

Q is in the whole-run value scale: path rewards in the simulation plus the run-mode value head at the leaf.
