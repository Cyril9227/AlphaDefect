"""Fixed-seed evaluation process: every eval_every_s seconds (0 = start the next round as soon as one ends) load the current weights and play, greedily, a set of fixed-seed
A10 Defect full runs plus a fixed set of curriculum fights (progress 0.5); results are appended to run_dir/eval.jsonl. Evaluation does not affect training; it is for the dashboard and comparisons.
Progress is written to run_dir/eval_progress.json during evaluation for the dashboard.

Evaluation only uses idle resources: inference on CPU (no GPU), and this process and its engines run under SCHED_IDLE, so evaluation yields when training needs CPU.
Single-threaded CPU inference is slow, so eval_workers worker processes run in parallel (threads would be GIL-bound), each managing eval_envs engines;
workers inherit idle scheduling, stay resident, and reload only when the weight version changes (from a snapshot written by this process, so one round uses one version).
SCHED_IDLE only avoids stealing time slices; this machine has 36 threads on 18 physical cores, and saturating hyperthreads would still slow training,
so a cgroup also limits evaluation (workers and engines included) to eval_cpu_cores cores.

All games of a round (full runs first, then fights) go into one shared queue and any idle engine takes the next:
no process sits idle while another finishes a long run, and there is no barrier between runs and fights.

When a round's mean full-run floor ranks in the top best_keep, this version's weights (network params only, no optimizer state) are kept in run_dir/best/,
indexed in best/index.json: if training goes astray it can restart from the best-evaluated version rather than only periodic backups taken during the bad stretch."""
from __future__ import annotations

import contextlib
import gzip
import json
import multiprocessing as mp
import os
import queue
import threading
import time
import shutil
import subprocess
import traceback
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sts2env import EngineError, VecEnv
from sts2env.protocol import ActionKind, DecisionKind, TokenKind

from .greedy import merged_argmax
from .actor import DECK_BINS, MODE_COMBAT, MODE_RUN, ancient_offer, cand_name, card_offer, choice_key, deck_bin, explore_choice, is_macro, load_weights, relic_offer, relic_skip_detail, skipped_free
from .catalog import Catalog
from .curriculum import CombatCurriculum, CurriculumConfig
from .replay import describe
from .features import Ragged, collate_ragged
from .model import PolicyValueNet


def run_evaluator(cfg, weights_path: str, run_dir: str, stop_event) -> None:
    # The error file covers only the current run: delete leftovers at startup so the dashboard can tell whether evaluation is currently failing
    try:
        (Path(run_dir) / "eval_error.txt").unlink()
    except OSError:
        pass
    try:
        _loop(cfg, weights_path, Path(run_dir), stop_event)
    except Exception:
        (Path(run_dir) / "eval_error.txt").write_text(traceback.format_exc(), encoding="utf-8")


def _cpu_cap(cores: float) -> str:
    """Put this process (and children started later) into a capped cgroup using at most cores cores. Returns an empty string on success, otherwise the reason."""
    root = Path("/sys/fs/cgroup")
    try:
        ctl = root / "cgroup.subtree_control"
        if "cpu" not in ctl.read_text().split():
            ctl.write_text("+cpu")
        g = root / "sls2-eval"
        g.mkdir(exist_ok=True)
        (g / "cpu.max").write_text(f"{int(cores * 100_000)} 100000")
        (g / "cgroup.procs").write_text(str(os.getpid()))
        return ""
    except OSError as e:
        return str(e)


def _idle_priority(nice: int | None = None) -> None:
    """Run this process (and engine children started later) only when the CPU is idle; with nice given, use normal scheduling lowered by that much
    (for evaluation on the co-collector machine, whose CPU is always saturated by collection so idle scheduling would never run; decision record 198)."""
    if not hasattr(os, "nice"):
        return
    if nice is not None:
        os.nice(nice)
        return
    try:
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except (AttributeError, OSError):
        os.nice(19)


class _Alive:
    """Stop condition for the game loop: stop signal received, or the parent process is gone."""
    def __init__(self, stop_event, parent: int):
        self.stop_event, self.parent = stop_event, parent

    def is_set(self) -> bool:
        return self.stop_event.is_set() or os.getppid() != self.parent


# ---------------------------------------------------------------- Worker processes

_W: dict = {}


def _watch_parent(parent: int) -> None:
    """Exit immediately if the evaluation process is gone (otherwise idle workers would wait for tasks forever as orphans)."""
    while True:
        time.sleep(2)
        if os.getppid() != parent:
            os._exit(0)


def _worker_init(model_cfg, tasks, counters, stop_event, caps, loop_log, device: str = "cpu", all_dir: str | None = None, merge: bool = False) -> None:
    torch.set_num_threads(1)
    threading.Thread(target=_watch_parent, args=(os.getppid(),), daemon=True).start()
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        # Disable TF32 when evaluating with GPU inference, to match CPU inference as closely as possible (greedy argmax only flips near-ties)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    _W.update(net=PolicyValueNet(model_cfg).eval().to(dev), device=dev, version=None, tasks=tasks, counters=counters,
              stop=_Alive(stop_event, os.getppid()), caps=caps, loop_log=loop_log, all_dir=all_dir, merge=merge)


def _worker_drain(snapshot: str, version: int, envs: int) -> list[dict]:
    """Take games from the shared queue and play them until the queue is empty."""
    if _W["version"] != version:
        _W["net"].load_state_dict(torch.load(snapshot, map_location="cpu"))
        _W["version"] = version

    def next_task():
        try:
            return _W["tasks"].get(timeout=1.0)
        except queue.Empty:
            return None

    def done_one(kind: str) -> None:
        c = _W["counters"][kind]
        with c.get_lock():
            c.value += 1
    return play(_W["net"], _W["device"], next_task, envs, _W["stop"], done_one, _W["caps"], _W["loop_log"], version, all_dir=_W["all_dir"],
                policy={"merge": True} if _W.get("merge") else None, time_cap=_W["caps"].get("_time", 600.0))


# ---------------------------------------------------------------- Main evaluation loop

def _loop(cfg, weights_path: str, run_dir: Path, stop_event) -> None:
    _idle_priority(cfg.eval_nice)
    why = _cpu_cap(cfg.eval_cpu_cores)
    if why:
        print(f"Evaluation: could not set CPU limit ({why}); using idle scheduling", flush=True)
    torch.set_num_threads(1)
    alive = _Alive(stop_event, os.getppid())
    net = PolicyValueNet(cfg.model).eval()
    snapshot = str((Path("/dev/shm") if Path("/dev/shm").exists() else run_dir) / f"sts2rl_eval_{os.getpid()}.pt")
    ctx = mp.get_context("spawn")
    tasks = ctx.Queue()
    counters = {"run": ctx.Value("i", 0), "combat": ctx.Value("i", 0), "exam": ctx.Value("i", 0)}
    caps = {"run": cfg.max_steps_run, "combat": cfg.max_steps_combat, "exam": cfg.max_steps_combat,   # the exam is also single fights
            "_time": cfg.eval_time_cap,     # per-game wall-time cap (play's time_cap)
            "fight": cfg.max_steps_fight}   # step cap for a single fight within a full run (None = unlimited; Necrobinder decision record 10)
    pool = ProcessPoolExecutor(cfg.eval_workers, mp_context=ctx, initializer=_worker_init,
                               initargs=(cfg.model, tasks, counters, stop_event, caps, str(run_dir / "eval_loops.txt"), cfg.eval_device,
                                         str(run_dir / "eval_replays") if cfg.eval_replay_all else None, cfg.eval_merge_equiv))
    try:
        _eval_loop(cfg, weights_path, run_dir, alive, net, snapshot, pool, tasks, counters)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        try:
            os.unlink(snapshot)
        except OSError:
            pass


def _eval_loop(cfg, weights_path, run_dir, alive, net, snapshot, pool, tasks, counters) -> None:
    version = -1
    last = 0.0
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character(cfg.character), seed=4242)        # build once: rebuilding each time would make all 128 fights identical
    combat_specs = [cur.sample(0.5) for _ in range(cfg.eval_combats)]
    eval_seeds = list(cfg.eval_seeds) if cfg.eval_seeds else [f"EVAL{k:03d}" for k in range(cfg.eval_runs)]
    done_versions = {r.get("version") for r in _read_jsonl(run_dir / "eval.jsonl")}   # do not re-evaluate the same version after resuming
    # Fixed exam (exam.json generated by tools/exam_build.py, since 2026-10-26): every exam_every versions, play each frozen Boss position greedily once, results in exam.jsonl
    exam = (_read_json(run_dir / "exam.json") or {}).get("items") or []
    last_exam = max((r.get("version", -10**9) for r in _read_jsonl(run_dir / "exam.jsonl")), default=-10**9)
    while not alive.is_set():
        if time.time() - last < cfg.eval_every_s:
            time.sleep(2)
            continue
        # Do not start a new round while run_dir has a PAUSE file (placed by retest.sh during 1000-seed re-tests on the same machine so they don't slow each other; decision record 199)
        if (run_dir / "PAUSE").exists():
            time.sleep(5)
            continue
        v, _, _ = load_weights(net, weights_path, version, use_ema=cfg.eval_use_ema)
        if v < 0 or v in done_versions:     # no weights yet, or waiting for a new version
            time.sleep(2)
            continue
        version = v
        done_versions.add(v)
        torch.save(net.state_dict(), snapshot)       # workers load from the snapshot, so all games in a round use the same version
        last = time.time()
        status = _read_json(run_dir / "status.json")
        prog = Progress(run_dir / "eval_progress.json", {"version": v, "start": last, "runs": cfg.eval_runs, "combats": len(combat_specs)})
        for c in counters.values():
            with c.get_lock():
                c.value = 0
        # Gold is claimed by the policy (decision record 160): during the transition eval still auto-claims so curves stay comparable; after it (version >= start + span) the policy claims
        manual_gold = cfg.manual_gold_start is not None and v >= cfg.manual_gold_start + cfg.manual_gold_span
        lc = cfg.cut_flags(evaluating=True)     # repeated-state truncation, loss on no progress across turns (threshold eval_stall_turns)
        for k, seed in enumerate(eval_seeds):
            tasks.put(({"mode": "run", "character": cfg.character, "ascension": 10, "seed": seed, "snapshots": True, "tag": k,
                       "route_summary": cfg.route_summary, **({"auto_gold": False} if manual_gold else {}), **lc}, MODE_RUN, "run"))
        for s in combat_specs:
            tasks.put(({"mode": "combat", "spec": s, **lc}, MODE_COMBAT, "combat"))
        do_exam = bool(exam) and cfg.exam_every > 0 and v - last_exam >= cfg.exam_every
        if do_exam:
            last_exam = v
            for k, it in enumerate(exam):
                tasks.put(({"mode": "combat", "spec": it["spec"], "tag": k}, MODE_COMBAT, "exam"))
        futs = [pool.submit(_worker_drain, snapshot, v, cfg.eval_envs) for _ in range(cfg.eval_workers)]
        while True:
            _, pending = wait(futs, timeout=1.0)
            prog.update(counters["run"].value, counters["combat"].value)
            if not pending or alive.is_set():
                break
        if alive.is_set():
            break
        results = [r for f in futs for r in f.result()]
        if do_exam:   # exam result: 0/1 string in problem order, so versions can be paired per problem
            res = ["-"] * len(exam)
            for r in results:
                if r["kind"] == "exam" and r.get("tag") is not None:
                    res[r["tag"]] = "1" if r["win"] else ("x" if r["stuck"] else "0")
            agg = {f"act{a + 1}": [sum(1 for k, it in enumerate(exam) if it["act"] == a and res[k] == "1"),
                                   sum(1 for k, it in enumerate(exam) if it["act"] == a and res[k] in "01")] for a in (1, 2)}
            with open(run_dir / "exam.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "version": v, **agg, "res": "".join(res)}) + "\n")
        # Calibration records (2026-10-26): state and outcome at the start of every Boss and elite fight in full runs, one line per fight in calib.jsonl (not read by the dashboard; for offline fitting of resource marginal values)
        try:
            with open(run_dir / "calib.jsonl", "a", encoding="utf-8") if cfg.calib_log else contextlib.nullcontext() as f:
                for r in (x for x in results if x["kind"] == "run" and cfg.calib_log):
                    cs = r.get("combats") or []
                    for j, c in enumerate(cs):
                        if c.get("room") not in ("Boss", "Elite"):
                            continue
                        lost = j == len(cs) - 1 and c["floor"] == r["floor"] and not r["win"]
                        if lost and r["stuck"]:
                            continue
                        f.write(json.dumps({"v": v, "act": c["act"], "room": c["room"], "enc": c["encounter"], "floor": c["floor"],
                                            "hp": c["hp"], "max_hp": c["max_hp"], "deck": c["deck"], "relics": c["relics"],
                                            "potions": c.get("potions"), "upgrades": c.get("upgrades"), "win": int(not lost)},
                                           ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception as e:
            print(f"Could not write calibration record: {e}", flush=True)
        runs = [r for r in results if r["kind"] == "run"]
        combats = [r for r in results if r["kind"] == "combat"]
        try:        # context of deliberately skipped relics, one line each (since 2026-10-28, decision record 159)
            with open(run_dir / "relic_skip.jsonl", "a", encoding="utf-8") as f:
                for r in runs:
                    for d in r.get("relic_skips") or []:
                        f.write(json.dumps({"v": version, **d}, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception as e:
            print(f"Could not write skipped-relic record: {e}", flush=True)
        prog.update(len(runs), len(combats), force=True)
        floors = [r["floor"] for r in runs]
        by_seed = {r["tag"]: r for r in runs if isinstance(r.get("tag"), int)}
        f192 = [by_seed[k] for k in range(192) if k in by_seed]
        rec = {
            "time": time.time(), "version": version, "total_steps": status.get("total_steps"), "seconds": round(time.time() - last, 1),
            "runs": len(runs), "win_rate": float(np.mean([r["win"] for r in runs])) if runs else 0.0, **({"weights": "ema"} if cfg.eval_use_ema else {}),
            "floor_mean": float(np.mean(floors)) if floors else 0.0, "floor_median": float(np.median(floors)) if floors else 0.0,
            "floor_max": int(max(floors)) if floors else 0, "floor_p90": float(np.percentile(floors, 90)) if floors else 0.0,
            "reach_act2": float(np.mean([r["act"] >= 1 or r["win"] for r in runs])) if runs else 0.0,
            "reach_act3": float(np.mean([r["act"] >= 2 or r["win"] for r in runs])) if runs else 0.0,
            "floors": floors,
            "pos": [run_pos(r) for r in runs],
            # Per-seed outcome (char k is the game for the k-th seed in the seed table: 1 win, 0 loss, - unfinished), so versions can be paired by seed (decision record 198)
            "res": "".join("1" if by_seed[k]["win"] else "0" if k in by_seed else "-" for k in range(len(eval_seeds))) if by_seed else None,
            "seed_set": _seed_set(cfg, eval_seeds),
            # 2026-10-29 games 192 -> 384: the added EVAL192-383 were never tested before and are harder; the first 192 seeds are recorded separately for comparability with earlier evals
            **({"first192": {"runs": len(f192), "win_rate": float(np.mean([r["win"] for r in f192])), "floor_mean": float(np.mean([r["floor"] for r in f192])),
                             "reach_act2": float(np.mean([r["act"] >= 1 or r["win"] for r in f192])),
                             "reach_act3": float(np.mean([r["act"] >= 2 or r["win"] for r in f192]))}} if len(by_seed) > 192 and f192 and not cfg.eval_seeds else {}),
            "combat_win_rate": float(np.mean([c["win"] for c in combats])) if combats else None,
            "combat_hp_delta": float(np.mean([c["hp_delta"] for c in combats])) if combats else None,
            "combat_eval": 2 if combats else 0,     # 2+ means 128 distinct fights (previously all the same by mistake); 0 means none this round (eval_combats = 0)
            "stuck": int(sum(r["stuck"] for r in runs + combats)),
            **_run_diagnostics(runs),
            # Out-of-combat behaviour: totals of each out-of-combat choice over all full runs (actor.choice_key); the dashboard normalizes per game
            "choices": dict(sum((Counter(r["choices"]) for r in runs), Counter())),
            # Card rewards: times each card was offered / picked in acts 1/2/3 (card_counts), to compare with community pick rates
            "cards": merge_cards(r.get("cards") for r in runs),
            # Ancient relics: times each relic was offered / picked by an Ancient in acts 1/2/3 (same format as cards; "_SCREEN" = screens per act and times no relic was taken)
            "ancient": merge_cards(r.get("ancient") for r in runs),
            # Reward-screen and chest relics (skip-relic probe, since 2026-10-28): times each relic appeared / was deliberately skipped in acts 1/2/3; "_REWARDS", "_TREASURE" are totals for the two screens
            "relic": merge_cards(r.get("relic") for r in runs),
            # Routes (only with route summaries on): in acts reaching the Boss, elites, rest sites and campfire-preceded elites actually taken vs the maximum possible at the start of the act
            "route": merge_route(r.get("route") for r in runs),
        }
        prev = _recent_rates(run_dir / "eval.jsonl", rec["runs"], cfg.eval_high_window, rec["seed_set"])
        with open(run_dir / "eval.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        _archive_best(run_dir, snapshot, rec, cfg.best_keep)
        try:
            _archive_high(run_dir, snapshot, rec, prev, cfg.eval_high_margin, cfg.eval_high_keep)
        except Exception as e:
            print(f"Could not archive high-scoring evaluation weights: {e}", flush=True)
        if cfg.eval_keep_runs > 0 and cfg.eval_seeds:
            try:
                _keep_runs(run_dir / "eval_runs", snapshot, version, eval_seeds, runs, cfg.eval_keep_runs)
            except Exception as e:
                print(f"Could not save game results: {e}", flush=True)


def _keep_runs(d: Path, snapshot: str, version: int, seeds: list, runs: list[dict], keep: int) -> None:
    """Write a round's per-game results as d/v<version>.jsonl in tools/ability_test.py format, weights as d/v<version>.pt (decision record 203).
    Eval and the 1000-seed re-test use the same play and RT seeds, so the same weights give identical games (decision record 199 addendum); when re-testing this version, put this file in the results dir
    and ability_test skips seeds already present. Per-game results kept for the last keep rounds, weights for the last 2 (~72 MB each). Written to a temp file then renamed."""
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"v{version}.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in sorted((r for r in runs if isinstance(r.get("tag"), int)), key=lambda r: r["tag"]):
            row = {k: v for k, v in r.items() if k not in ("kind", "tag")}
            f.write(json.dumps({"asc": 10, "seed": seeds[r["tag"]], "version": version, "pos": run_pos(r), **row}, ensure_ascii=False) + "\n")
    tmp.rename(d / f"v{version}.jsonl")
    shutil.copyfile(snapshot, d / f"v{version}.pt.tmp")
    (d / f"v{version}.pt.tmp").rename(d / f"v{version}.pt")
    for pat, n in (("v*.jsonl", keep), ("v*.pt", 2)):
        for old in sorted(d.glob(pat), key=lambda x: x.stat().st_mtime)[:-n]:
            old.unlink(missing_ok=True)


def _seed_set(cfg, eval_seeds: list) -> str:
    """Seed set of this round: EVAL000..., 384 stratified RT seeds (decision record 198), or a seed pool (remote_eval.py sets eval_seed_set by pool name, decision record 240)."""
    if not cfg.eval_seeds:
        return "EVAL"
    return getattr(cfg, "eval_seed_set", None) or f"{len(eval_seeds)} 个分层 RT 种子"  # data value stored in eval.jsonl and compared below; do not translate


def _recent_rates(path: Path, runs: int, window: int, seed_set: str | None = None) -> list[float]:
    """Win rate of the last window rounds in eval.jsonl with the same game count and seed set as this round (read before writing this round)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 3_000_000))
            lines = f.read().decode("utf-8", errors="ignore").splitlines()[1:]
    except OSError:
        return []
    out = []
    for l in reversed(lines):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("runs") == runs and r.get("win_rate") is not None and (seed_set is None or r.get("seed_set") == seed_set):
            out.append(r["win_rate"])
            if len(out) >= window:
                break
    return out


def _archive_high(run_dir: Path, snapshot: str, rec: dict, prev: list[float], margin: float, keep: int) -> None:
    """Archive unusually strong weights to high/ (decision record 208): kept if the win rate is >= the mean of the previous rounds + margin, the latest keep by time,
    with index.json recording version, win rate and the mean at the time. best/ keeps only the all-time top few, so a temporary high outside the top gets evicted; this keeps it separately."""
    if keep <= 0 or len(prev) < 5 or rec.get("win_rate") is None:
        return
    base = sum(prev) / len(prev)
    if rec["win_rate"] < base + margin:
        return
    d = run_dir / "high"; d.mkdir(exist_ok=True)
    name = f"v{rec['version']}.pt"
    shutil.copyfile(snapshot, d / (name + ".part")); os.replace(d / (name + ".part"), d / name)
    idx = [x for x in _read_json(d / "index.json").get("high", []) if x["file"] != name]
    idx.append({"version": rec["version"], "file": name, "win_rate": round(rec["win_rate"], 4), "base": round(base, 4),
                "window": len(prev), "floor_mean": round(rec["floor_mean"], 3), "time": round(rec["time"], 1)})
    idx.sort(key=lambda x: x["time"])
    for x in idx[:-keep]:
        try:
            os.unlink(d / x["file"])
        except OSError:
            pass
    (d / "index.json").write_text(json.dumps({"high": idx[-keep:]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"High evaluation: version {rec['version']} won {rec['win_rate']:.1%} (previous {len(prev)} rounds averaged {base:.1%}); weights archived to high/", flush=True)


def _archive_best(run_dir: Path, snapshot: str, rec: dict, keep: int) -> None:
    """Archive weights whose eval ranks in the top keep to best/. Since 2026-10-29 ranked by win rate, with mean floor only as a tiebreak (decision record 196):
    two versions with nearly equal mean floor can differ by 10 points in 1000-seed re-test win rate (v66,040 vs v82,160). Old entries without a win rate rank last."""
    if keep <= 0 or not rec["runs"]:
        return
    rank = lambda x: (x.get("win_rate", -1.0), x["floor_mean"])
    d = run_dir / "best"; d.mkdir(exist_ok=True)
    # Win rates are not comparable across seed sets (decision record 240): compare and keep top keep only within the same set; entries of other sets are untouched (entries without a set count as stratified RT)
    ss = rec.get("seed_set")
    same = lambda x: x.get("seed_set", "384 个分层 RT 种子") == ss
    all_idx = _read_json(d / "index.json").get("best", [])
    other, idx = [x for x in all_idx if not same(x)], [x for x in all_idx if same(x)]
    if len(idx) >= keep and rank(rec) <= min(map(rank, idx)):
        return
    name = f"v{rec['version']}.pt"
    shutil.copyfile(snapshot, d / (name + ".part")); os.replace(d / (name + ".part"), d / name)
    idx = [x for x in idx if x["file"] != name]     # same version re-entering the top after a rollback: file overwritten, drop the old entry
    idx.append({"version": rec["version"], "file": name, "win_rate": round(rec["win_rate"], 4), "floor_mean": round(rec["floor_mean"], 3),
                "reach_act2": round(rec["reach_act2"], 3), "time": round(rec["time"], 1), **({"seed_set": ss} if ss else {})})
    idx.sort(key=rank, reverse=True)
    for x in idx[keep:]:
        if any(o["file"] == x["file"] for o in other):
            continue
        try:
            os.unlink(d / x["file"])
        except OSError:
            pass
    other = [o for o in other if o["file"] not in {x["file"] for x in idx[:keep]}]
    (d / "index.json").write_text(json.dumps({"best": idx[:keep] + other}, ensure_ascii=False, indent=1), encoding="utf-8")


# Normal floors per act (incl. Ancient and Boss): act 1 17, act 2 16; longer maps have more floors, so each act starts at the previous act's Boss floor
ACT_FLOORS = (17, 16)


def run_pos(r: dict) -> list[int]:
    """Where a game stopped: [act, floor within act (Ancient = 1), which Boss (0 if not in a Boss fight; 1, 2 for act 3's back-to-back Bosses)].
    Floors are counted per act; the two extra floors of a longer act 2 map count toward act 2, so Bosses always sit at the end of each act on the dashboard."""
    cs = r.get("combats") or []
    act, f = int(r["act"]), int(r["floor"])
    start = 1
    if act > 0:
        prev = [c["floor"] for c in cs if c["act"] == act - 1 and c["room"] == "Boss"]
        start = max(prev) + 1 if prev else 1 + sum(ACT_FLOORS[:act])
    last = cs[-1] if cs else None
    boss = 0
    if last and last["room"] == "Boss" and last["act"] == act and last["floor"] == f:
        boss = sum(1 for c in cs if c["act"] == act and c["room"] == "Boss")
    return [act, f - start + 1, boss]


def _run_diagnostics(runs: list[dict]) -> dict:
    """Death causes and deck size (engine combat-start info, see Snapshot.Extra).
    deaths: which fight lost games died in ("act:room type:encounter", act from 0, sorted by count; deaths outside combat are recorded as "非战斗" (non-combat));
    deck_at: [games, mean cards, mean relics, mean starting HP fraction] at several points -- act 1 Boss, act 2 first fight, act 2 Boss,
    plus act 3 first fight, act 3 first and second Boss (since 2026-10-26).
    deck_bins: distribution by deck size (actor.DECK_BINS) at the same points; the two Bosses record [games fought, games], act 2 first fight only games.
    bosses: per Boss [wins, fights] ("act:encounter", act 3's back-to-back Bosses each count as one); the last fight of stuck games is excluded.
    bosses3: act 3's two Bosses split by order ("1:encounter", "2:encounter", also [wins, fights]); fights minus wins = games that died there
    (added 2026-11-07 for the dashboard; deaths keys stay order-agnostic)."""
    deaths = Counter()
    bosses: dict[str, list[int]] = {}
    bosses3: dict[str, list[int]] = {}
    at = {"boss1": [], "act2_first": [], "boss2": [], "act3_first": [], "boss3": [], "boss3b": []}
    nb = len(DECK_BINS) + 1
    bins = {"boss1": [[0, 0] for _ in range(nb)], "act2_first": [0] * nb, "boss2": [[0, 0] for _ in range(nb)]}
    for r in runs:
        cs = r.get("combats") or []
        if not r["win"] and not r["stuck"]:
            last = cs[-1] if cs else None
            deaths[f"{last['act']}:{last['room']}:{last['encounter']}" if last and last["floor"] == r["floor"] else "非战斗"] += 1  # "非战斗" is a data key; keep
        k3 = 0      # which act 3 Boss this game reached
        for j, c in enumerate(cs):
            if c["room"] != "Boss":
                continue
            k3 += c["act"] == 2
            final = j == len(cs) - 1 and c["floor"] == r["floor"] and not r["win"]
            if final and r["stuck"]:
                continue
            b = bosses.setdefault(f"{c['act']}:{c['encounter']}", [0, 0])
            b[0] += int(not final); b[1] += 1
            if c["act"] == 2:
                b = bosses3.setdefault(f"{k3}:{c['encounter']}", [0, 0])
                b[0] += int(not final); b[1] += 1
        first2 = next((c for c in cs if c["act"] == 1), None)
        for key, c in (("boss1", next((c for c in cs if c["room"] == "Boss" and c["act"] == 0), None)), ("act2_first", first2),
                       ("boss2", next((c for c in cs if c["room"] == "Boss" and c["act"] == 1), None))):
            if c:
                at[key].append((c["deck"], c["relics"], c["hp"] / max(1, c["max_hp"])))
        b3 = [c for c in cs if c["room"] == "Boss" and c["act"] == 2]
        for key, c in (("act3_first", next((c for c in cs if c["act"] == 2), None)), ("boss3", b3[0] if b3 else None),
                       ("boss3b", b3[1] if len(b3) > 1 else None)):
            if c:
                at[key].append((c["deck"], c["relics"], c["hp"] / max(1, c["max_hp"])))
        for key, c in (("boss1", next((c for c in cs if c["room"] == "Boss" and c["act"] == 0), None)), ("act2_first", first2),
                       ("boss2", next((c for c in cs if c["room"] == "Boss" and c["act"] == 1), None))):
            if c:
                k = deck_bin(c["deck"])
                if key == "act2_first":
                    bins[key][k] += 1
                else:
                    bins[key][k][0] += int(r["act"] >= (1 if key == "boss1" else 2) or r["win"]); bins[key][k][1] += 1
    return {"deaths": dict(deaths.most_common()), "deck_bins": bins, "bosses": dict(sorted(bosses.items())), "bosses3": dict(sorted(bosses3.items())),
            "deck_at": {k: [len(v), *[round(float(np.mean(x)), 2) for x in zip(*v)]] if v else [0] for k, v in at.items()}}


class Progress:
    """Evaluation progress (full runs and fights completed), written at most every 2 s."""
    def __init__(self, path: Path, base: dict):
        self.path, self.base, self.t = path, base, 0.0
        self.update(0, 0, force=True)

    def update(self, runs_done: int, combats_done: int, force: bool = False) -> None:
        if not force and time.time() - self.t < 2:
            return
        self.t = time.time()
        rec = dict(self.base, done_runs=runs_done, done_combats=combats_done, done=runs_done + combats_done,
                   total=self.base["runs"] + self.base["combats"], time=self.t)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec), encoding="utf-8")
        os.replace(tmp, self.path)


def _read_jsonl(p: Path) -> list[dict]:
    try:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    except Exception:
        return []


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


# ---------------------------------------------------------------- Game loop

def save_replay(rec_dir: str, version, seed, result: dict, steps: list[str]) -> None:
    """Save a game replay as gzipped JSON Lines: the first line is a summary, then one line per step (replay.describe). Written to a temp file then renamed."""
    try:
        os.makedirs(rec_dir, exist_ok=True)
        head = {"version": version, "seed": seed, "time": time.time(), "win": result["win"], "floor": result["floor"], "act": result["act"],
                "combats": result["combats"], "steps": len(steps)}
        name = f"v{version}_{seed}"
        tmp = os.path.join(rec_dir, f".{name}.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(json.dumps(head, ensure_ascii=False) + "\n")
            for s in steps:
                f.write(s + "\n")
        os.replace(tmp, os.path.join(rec_dir, f"{name}.jsonl.gz"))
    except Exception as e:      # failing to save a replay does not affect evaluation
        print(f"Could not save replay: {e}", flush=True)



def card_counts(offers: dict) -> dict[str, list[int]]:
    """A game's card-pick log -> {card: [offers in acts 1/2/3, picks in acts 1/2/3]}; "_SCREEN" records card-pick screens and skips per act.
    offers is keyed by (floor, offered cards); if a reward is skipped and then revisited, only the last visit counts."""
    out: dict[str, list[int]] = {}
    for (_, names), (act, picked) in offers.items():
        if not names:
            continue
        act = min(max(act, 0), 2)
        scr = out.setdefault("_SCREEN", [0] * 6)
        scr[act] += 1
        scr[3 + act] += picked is None
        for n in names:
            out.setdefault(n, [0] * 6)[act] += 1
        if picked is not None:
            out[picked][3 + act] += 1
    return out


def relic_counts(relics: dict) -> dict[str, list[int]]:
    """A game's relic log -> {relic: [appearances in acts 1/2/3, deliberate skips in acts 1/2/3]}; "_REWARDS", "_TREASURE" record totals for the two screens.
    The same relic on the same screen (still there after returning from card rewards) counts once; taking it is not a skip."""
    out: dict[str, list[int]] = {}
    for (_, dec, name), (act, st) in relics.items():
        act = min(max(act, 0), 2)
        for key in (name, "_" + dec):
            v = out.setdefault(key, [0] * 6)
            v[act] += 1
            v[3 + act] += st == 2
    return out


def merge_cards(items) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for c in items:
        for n, v in (c or {}).items():
            acc = out.setdefault(n, [0] * len(v))
            for j, x in enumerate(v):
                acc[j] += x
    return out


class RouteTrack:
    """Per-act route log for one game: at each act's first map decision, take the act's maximum achievable from the next steps' route summaries; then accumulate nodes actually visited.
    Only acts that reached the Boss are counted (acts cut short by death visit fewer nodes and are not comparable)."""

    def __init__(self):
        self.done: list[list[int]] = []
        self.cur = None

    def step(self, o, a: int, vocab: list[str]) -> None:
        rs = np.flatnonzero(o.tok_ints[:, 0] == TokenKind.ROUTE_SUMMARY)
        if not len(rs):
            return
        if self.cur is None or self.cur["act"] != o.act:
            self.cur = None
            if (o.tok_feats[np.flatnonzero(o.tok_ints[:, 0] == TokenKind.MAP_NODE), 2] > 0).sum() > 1:
                return      # not the act's first map decision (nodes beyond the start already visited, e.g. a mid-run start); skip this act
            f = o.tok_feats[rs]
            self.cur = dict(act=int(o.act), e=0, r=0, cov=0, fire=0, best=[int(f[:, 3].max()), int(f[:, 6].max()), int(f[:, 10].max())],
                            tab=[int(x) for x in f[:, 12:16].max(0)])
        if int(o.cand_ints[a][0]) != ActionKind.MAP_MOVE:
            return
        t = cand_name(o, a, vocab).removeprefix("MAPNODE:")
        c = self.cur
        if t == "Elite":
            c["e"] += 1; c["cov"] += c["fire"]; c["fire"] = 0
        elif t == "RestSite":
            c["r"] += 1; c["fire"] = 1
        elif t == "Boss":
            self.done.append([c["act"], c["e"], c["r"], c["cov"], *c["best"], c["tab"][min(c["e"], 3)]])
            self.cur = None

    def result(self) -> list[list[int]]:
        return self.done


def merge_route(items) -> dict[str, list[int]]:
    """Per-game route logs -> {act: totals of [acts, elites, rest sites, campfire-preceded elites, max elites, max rest sites, max campfire-preceded elites, max rest sites at equal elites]}."""
    out: dict[str, list[int]] = {}
    for rows in items:
        for act, *v in rows or []:
            acc = out.setdefault(str(act), [0] * (len(v) + 1))
            acc[0] += 1
            for j, x in enumerate(v):
                acc[j + 1] += x
    return out


def play(net, device, next_task, envs: int, stop_event, on_done=None, caps: dict | None = None, loop_log: str | None = None,
         version: int | None = None, replay_all: bool = False, on_result=None, all_dir: str | None = None, policy: dict | None = None,
         time_cap: float | None = 600.0) -> list[dict]:
    """Play games with the greedy policy: next_task() returns (request, game mode, kind) or None (no more).
    An idle engine takes the next game; returns per-game results (incl. kind); on_done(kind) is called when each game ends.
    caps: per-kind step caps; exceeding one ends the game as stuck (greedy play can loop); the last few dozen decision types go to loop_log.
    time_cap: per-game wall-time cap (s), exceeding it ends the game as stuck; if an in-flight engine has not replied after the cap + 60 s, its process is killed (a new one plays the next game).
      (Added after one v122,770 eval game kept playing and picking cards in an act 3 fight, slowing every step, taking 4,699 steps in 31 minutes and stalling the round; decision record 212.)
    Full runs record a step-by-step replay (replay.describe, one JSON line per step); won games are saved to run_dir/replays/ (run_dir = loop_log's directory).
    on_result(result): called immediately when each game ends (used by the ability test to write results per game, tools/ability_test.py).
    all_dir: if given, every full run (win or lose) also saves a replay here (eval_replay_all, data for the win-rate model, decision record 175).
    policy: how to act when not greedy (sampled split evaluation, decision record 197): {"temp": temperature (>0 samples from softmax(logits / temperature)),
    "explore": forced-exploration explore_probs (full-run out-of-combat decisions perturbed as in training), "seed": random seed,
    "boss3_snap": if true, record the pre-fight snapshot and both Bosses on reaching act 3's first Boss (result field boss3, for the double-Boss diagnostic exam, tools/boss3_exam.py),
    "boss_snaps": if true, also record pre-fight snapshots of act 1 and 2 Bosses (result fields boss1, boss2, same method as boss3; for tree-search eval on the first two Bosses),
    "mode_as": replace the network input's game mode with this (the engine still plays the original mode; mode-consistency check, decision record 204),
    "mode_cmp": also compute each step with this mode, accumulated in policy["_cmp"]: [steps, steps where both modes' greedy actions match, sum of KL(original ‖ comparison)],
    "merge": if true, greedy merges equivalent actions (sts2rl.greedy.merged_argmax, decision record 205) instead of per-candidate argmax,
    "bias": {"cards": set of card vocab names, "delta": bonus} archetype-bias test (decision record 265): in full-run card rewards and shops, add delta to logits of candidates involving these cards (shop: buys only) before argmax,
    other decisions unchanged}."""
    out = []
    vocab = Catalog().vocab
    pol = policy or {}
    rng = np.random.default_rng(pol.get("seed", 0))
    explore = {k: float(v) for k, v in (pol.get("explore") or {}).items() if float(v) > 0}
    snap_of: dict[int, str] = {}; boss3: dict[int, dict] = {}
    boss_snaps: dict[int, dict] = {}     # boss_snaps: pre-fight snapshots of act 1 and 2 Bosses (result fields boss1, boss2)
    stage2: set[int] = set()     # engines whose chain (spec with next_encounter) reached the second fight (header 23 = Bosses beaten this act)
    log = open(os.path.join(os.path.dirname(loop_log), "engine.log"), "ab") if loop_log else subprocess.DEVNULL
    with VecEnv(envs, log=log, engine="csharp") as env:     # evaluation always uses the real game engine (the reference), regardless of the collection engine
        start_hp, mode_of, kind_of, steps, recent, req_of, last, combats, choices, offers, routes = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        ancients: dict[int, dict] = {}
        relics: dict[int, dict] = {}        # skip-relic probe: (floor, screen, relic) -> [act, 0 offered / 1 taken / 2 skipped]
        relic_skips: dict[int, list] = {}   # context of deliberate skips (relic_skip_detail)
        seed_of, tape, tag_of = {}, {}, {}
        sent: dict[int, list[int]] = {}       # actions taken this game and the raw reset request (written to stuck.jsonl when stuck, for reproduction by replay)
        req_full: dict[int, dict] = {}
        rec_dir = os.path.join(os.path.dirname(loop_log), "replays") if loop_log else None
        obs: dict[int, object] = {}
        t0: dict[int, float] = {}            # start time of each game (per-game wall-time cap)
        fight0: dict[int, int] = {}          # full run: step count when last out of combat (single-fight step cap caps["fight"]: consecutive in-combat steps)
        killed: dict[int, str] = {}          # engines killed for in-flight timeout -> stuck reason
        next_check = time.time() + 5.0
        exhausted = False

        def launch(i: int) -> None:
            nonlocal exhausted
            item = None if exhausted else next_task()
            if item is None:
                exhausted = True
                return
            req, mode, kind = item
            mode_of[i], kind_of[i], steps[i], recent[i], combats[i], choices[i] = mode, kind, 0, deque(maxlen=40), [], Counter()
            offers[i] = {}
            ancients[i] = {}
            relics[i] = {}; relic_skips[i] = []
            routes[i] = RouteTrack()
            req_of[i] = json.dumps(req, ensure_ascii=False)[:120]
            req_full[i] = {k: x for k, x in req.items() if k != "tag"}
            sent[i] = []
            seed_of[i] = req.get("seed")
            tag_of[i] = req.get("tag")
            t0[i] = time.time()
            fight0[i] = 0
            killed.pop(i, None)
            tape[i] = [] if (rec_dir or all_dir) and mode == MODE_RUN else None
            env.send(i, dict({k: x for k, x in req.items() if k != "tag"}, op="reset"))

        def finish(i: int, o, stuck: bool, why: str = "") -> None:
            if stuck and loop_log:      # stuck context (since 2026-10-27): stuck.jsonl next to loop_log
                try:
                    with open(os.path.join(os.path.dirname(loop_log), "stuck.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps({"time": round(time.time(), 1), "version": version, "kind": kind_of[i], "reason": why or "engine reported a stuck game",
                                            "act": int(o.act), "floor": int(o.floor), "steps": steps.get(i, 0), "recent": list(recent.get(i, [])),
                                            "req": {"op": "reset", **req_full.get(i, {})}, "actions": sent.get(i, [])},
                                           ensure_ascii=False, separators=(",", ":")) + "\n")
                except Exception as e:
                    print(f"Could not write stuck-game record: {e}", flush=True)
            hp0, mhp = start_hp.pop(i)
            last.pop(i, None)
            out.append({"kind": kind_of[i], "win": bool(o.victory) and not stuck, "floor": int(o.floor), "act": int(o.act),
                        "stuck": stuck, "hp_delta": (o.hp - hp0) / mhp, "combats": combats.pop(i, []), "choices": dict(choices.pop(i, {})),
                        "cards": card_counts(offers.pop(i, {})), "ancient": card_counts(ancients.pop(i, {})), "relic": relic_counts(relics.pop(i, {})), "relic_skips": relic_skips.pop(i, []), "route": routes.pop(i).result() if i in routes else [],
                        "tag": tag_of.pop(i, None), **({"boss3": boss3.pop(i)} if i in boss3 else {}), **boss_snaps.pop(i, {}),
                        **({"stage2": i in stage2 or int(getattr(o, "header", [0] * 24)[23]) >= 1} if mode_of.get(i) == MODE_COMBAT else {})})
            snap_of.pop(i, None); stage2.discard(i)
            steps_rec = tape.pop(i, None)
            if steps_rec and rec_dir and (out[-1]["win"] or replay_all):
                save_replay(rec_dir, version, seed_of.get(i), out[-1], steps_rec)
            if steps_rec and all_dir:
                save_replay(all_dir, version, seed_of.get(i), out[-1], steps_rec)
            if on_done:
                on_done(kind_of[i])
            if on_result:
                on_result(out[-1])
            launch(i)

        def receive(i: int, o) -> None:
            if isinstance(o, EngineError):   # engine error: end the game as stuck, floor from the last observation
                start_hp.setdefault(i, (0, 1))
                p = last.pop(i, None)
                finish(i, SimpleNamespace(victory=False, floor=p.floor if p else 0, act=p.act if p else 0, hp=p.hp if p else 0), True,
                       killed.pop(i, None) or "engine error: " + str(o)[:300])
                return
            last[i] = o
            if mode_of.get(i) == MODE_COMBAT and len(o.header) > 23 and int(o.header[23]) >= 1:
                stage2.add(i)
            if o.extra and "combat" in o.extra:
                combats[i].append(o.extra["combat"])
                c = o.extra["combat"]
                # Act 3 first Boss: no Boss fought yet this act (the game was already recorded when the second Boss starts); header 17 = the second Boss right after (format 15)
                if pol.get("boss3_snap") and c.get("room") == "Boss" and c.get("act") == 2 and i not in boss3 and snap_of.get(i) and 0 < int(o.header[17]) < len(vocab):
                    boss3[i] = {"encounter": c["encounter"], "next_encounter": vocab[int(o.header[17])], "hp": c.get("hp"), "max_hp": c.get("max_hp"),
                                "potions": c.get("potions"), "upgrades": c.get("upgrades"), "deck": c.get("deck"), "snap": snap_of[i]}
                # Act 1 and 2 Bosses (boss_snaps, 2026-11-17, for tree-search eval on the first two Bosses; off by default): same method as boss3, first time per act only
                if pol.get("boss_snaps") and c.get("room") == "Boss" and c.get("act") in (0, 1) and snap_of.get(i):
                    bs = boss_snaps.setdefault(i, {})
                    key = f"boss{int(c['act']) + 1}"
                    if key not in bs:
                        bs[key] = {"encounter": c["encounter"], "hp": c.get("hp"), "max_hp": c.get("max_hp"), "potions": c.get("potions"),
                                   "upgrades": c.get("upgrades"), "deck": c.get("deck"), "snap": snap_of[i]}
            if o.extra and "snapshot" in o.extra:
                snap_of[i] = o.extra["snapshot"]
            if i not in start_hp:
                start_hp[i] = (o.hp, max(1, o.max_hp))
            if o.done or o.stuck or o.num_actions == 0:
                finish(i, o, bool(o.stuck))
                return
            steps[i] += 1
            recent[i].append(f"{o.decision.name}:{o.num_actions}")
            # Single-fight loops in full runs (Necrobinder decision record 10: endlessly reattaching centipede segments where no-progress loss never triggers, which used to run to 20,000 steps or the time cap):
            # more than caps["fight"] consecutive in-combat steps ends the game as stuck (the outcome was a step-cap stuck loss anyway, just earlier); the count resets on leaving combat
            if kind_of[i] == "run" and caps and caps.get("fight"):
                if not o.in_combat:
                    fight0[i] = steps[i]
                elif steps[i] - fight0.get(i, 0) > caps["fight"]:
                    if loop_log:
                        with open(loop_log, "a", encoding="utf-8") as f:
                            f.write(f"{time.strftime('%F %T')} {kind_of[i]} single fight exceeded {caps['fight']} steps (run step {steps[i]}), floor {o.floor}; start {req_of[i]}; "
                                    f"recent decisions {dict(Counter(recent[i]))}\n")
                    finish(i, o, True, f"single fight exceeded {caps['fight']} steps")
                    return
            if caps and steps[i] > caps.get(kind_of[i], float("inf")):
                if loop_log:
                    seen = Counter(recent[i])
                    with open(loop_log, "a", encoding="utf-8") as f:
                        f.write(f"{time.strftime('%F %T')} {kind_of[i]} exceeded {caps[kind_of[i]]} decisions on floor {o.floor}; start {req_of[i]}; "
                                f"recent decisions {dict(seen)}\n")
                finish(i, o, True, f"exceeded {caps[kind_of[i]]} decisions")
                return
            if time_cap and time.time() - t0[i] > time_cap:
                if loop_log:
                    with open(loop_log, "a", encoding="utf-8") as f:
                        f.write(f"{time.strftime('%F %T')} {kind_of[i]} exceeded {time_cap:.0f} seconds ({steps[i]} decisions) on floor {o.floor}; start {req_of[i]}; "
                                f"recent decisions {dict(Counter(recent[i]))}\n")
                finish(i, o, True, f"exceeded {time_cap:.0f} seconds ({steps[i]} decisions)")
                return
            obs[i] = o

        for i in range(len(env)):
            launch(i)
        while (env.pending or obs) and not stop_event.is_set():
            for i, o in env.recv_ready(timeout=1.0):
                receive(i, o)
            if time_cap and time.time() >= next_check:
                next_check = time.time() + 5.0
                for i in list(env.pending):
                    if i not in killed and i in t0 and time.time() - t0[i] > time_cap + 60:
                        killed[i] = f"exceeded {time_cap:.0f} seconds ({steps.get(i, 0)} decisions); stopped unresponsive engine"
                        try:
                            env.envs[i]._proc.p.kill()
                        except Exception as e:
                            print(f"Could not stop timed-out engine: {e}", flush=True)
            # Batching: wait 2 ms for in-flight engines to reduce inference calls
            deadline = time.time() + 0.002
            while obs and env.pending and time.time() < deadline:
                for i, o in env.recv_ready(timeout=max(0.0, deadline - time.time())):
                    receive(i, o)
            if not obs:
                continue
            ids = list(obs)
            modes = np.array([pol.get("mode_as", mode_of[i]) for i in ids])
            with torch.no_grad():
                rg = Ragged.from_obs([obs[i] for i in ids], modes)
                # Ensembles with differing member architectures (EnsembleNet in tools/ability_test.py) collate per member config themselves
                logits, _ = net.from_ragged(rg, device) if hasattr(net, "from_ragged") else net(collate_ragged(rg).to(device))
                if pol.get("mode_cmp") is not None:
                    l2, _ = net(collate_ragged(Ragged.from_obs([obs[i] for i in ids], np.full(len(ids), pol["mode_cmp"]))).to(device))
                    lp1, lp2 = torch.log_softmax(logits.float(), -1), torch.log_softmax(l2.float(), -1)
                    ok = torch.isfinite(lp1)
                    kl = torch.where(ok, lp1.exp() * (lp1 - lp2), torch.zeros_like(lp1)).sum(-1)
                    c = pol.setdefault("_cmp", [0, 0, 0.0])
                    c[0] += len(ids); c[1] += int((logits.argmax(-1) == l2.argmax(-1)).sum()); c[2] += float(kl.sum())
            probs = torch.softmax(logits.float(), -1).cpu().numpy() if any(tape.get(i) is not None for i in ids) else None
            acts = logits.argmax(-1).tolist()
            if pol.get("merge"):
                pm = torch.softmax(logits.float(), -1).cpu().numpy()
                acts = [merged_argmax(obs[i], pm[k]) for k, i in enumerate(ids)]
            if pol.get("bias"):         # archetype-bias test (decision record 265): favour the given archetype's cards in card rewards and shop buys
                bset, bd = pol["bias"]["cards"], float(pol["bias"]["delta"])
                lg = logits.float().cpu().numpy()
                for k, i in enumerate(ids):
                    o = obs[i]
                    if mode_of[i] != MODE_RUN or not is_macro(o) or int(o.decision) not in (int(DecisionKind.CARD_REWARD), int(DecisionKind.SHOP)):
                        continue
                    row = lg[k, :o.num_actions].copy(); hit = False
                    for c in range(o.num_actions):
                        if int(o.decision) == int(DecisionKind.SHOP) and int(o.cand_ints[c, 0]) != int(ActionKind.BUY):
                            continue
                        if cand_name(o, c, vocab) in bset:
                            row[c] += bd; hit = True
                    if hit:
                        acts[k] = int(np.argmax(row))
                        pol.setdefault("_bias_n", [0, 0])[0] += 1
                        pol["_bias_n"][1] += int(acts[k] != int(np.argmax(lg[k, :o.num_actions])))
            if pol.get("temp") or explore:
                if pol.get("temp"):
                    pr = torch.softmax(logits.float() / float(pol["temp"]), -1).cpu().numpy().astype(np.float64)
                    acts = [int(rng.choice(len(row), p=row / row.sum())) for row in pr]
                for k, i in enumerate(ids):
                    if explore and mode_of[i] == MODE_RUN and is_macro(obs[i]) and (ex := explore_choice(obs[i], acts[k], vocab, explore, rng)) is not None:
                        acts[k] = ex[1]
            for k, (i, a) in enumerate(zip(ids, acts)):
                if mode_of[i] == MODE_RUN and is_macro(obs[i]):
                    choices[i][choice_key(obs[i], a, vocab)] += 1
                    nr, ng = skipped_free(obs[i], a, vocab)      # free relics and gold given up (decision record 160)
                    if nr or ng:
                        choices[i]["FREE_SKIP:RELIC"] += nr; choices[i]["FREE_SKIP:GOLD"] += ng
                    if obs[i].decision.name == "EVENT" and (anc := ancient_offer(obs[i], a, vocab)) is not None:
                        ancients[i][(int(obs[i].floor), anc[0])] = (int(obs[i].act), anc[1])
                    if (ro := relic_offer(obs[i], a, vocab)) is not None:
                        names, ks, taken, skipped = ro
                        for n in names:
                            st = relics[i].setdefault((int(obs[i].floor), obs[i].decision.name, n), [int(obs[i].act), 0])
                            if n == taken:
                                st[1] = 1
                            elif skipped and st[1] == 0:
                                st[1] = 2
                        if skipped:
                            p = torch.softmax(logits[k].float(), -1).cpu().numpy()
                            relic_skips[i].append(dict(relic_skip_detail(obs[i], a, vocab, names, ks, p), seed=seed_of.get(i)))
                    if obs[i].decision.name == "CARD_REWARD":
                        names, picked = card_offer(obs[i], a, vocab)
                        offers[i][(int(obs[i].floor), names)] = (int(obs[i].act), picked)
                    elif obs[i].decision.name == "MAP":
                        routes[i].step(obs[i], a, vocab)
                if tape.get(i) is not None:
                    tape[i].append(json.dumps(describe(obs[i], a, probs[k]), separators=(",", ":")))
                sent[i].append(int(a))
                env.send_step(i, a)
            obs.clear()
    return out
