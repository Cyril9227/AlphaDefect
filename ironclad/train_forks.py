"""Train and evaluate Ironclad with paired interventions on fresh full-run seeds."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone

import torch
from filelock import FileLock, Timeout

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import paired
from decision_replays import Names
from experiment import ALPHABET, DEFAULT_OUT, ORIGINAL, ROOT, atomic_json, digest, env, model_at, read_json
from fork_preferences import ALGORITHM, fit_preferences
from fork_rollouts import Game, play
from fork_update import branch_key, fork_fit, load_policy, save_policy

DEFAULT_RUN = ROOT / "out/experiments/ironclad-fork-grpo"
ACTIVE_RUN = ROOT / "out/experiments/ironclad-active.json"


def active_run(pointer=ACTIVE_RUN):
    if not pointer.exists():
        return DEFAULT_RUN
    record = read_json(pointer)
    out = Path(record["directory"])
    if digest(out / "plan.json") != record["plan_sha256"]:
        raise ValueError(f"The active experiment plan changed in {out}")
    return out


def activate_run(out, pointer=ACTIVE_RUN):
    plan = read_json(out / "plan.json")
    if plan["character"] != "IRONCLAD" or plan["format"] not in (1, 2):
        raise ValueError("Choose an initialized Ironclad fork experiment")
    # Activation affects command defaults only. The caller manages worker lifecycle.
    pointer.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(pointer.with_suffix(".lock"), timeout=10):
        atomic_json(pointer, dict(directory=str(out.resolve()), plan_sha256=digest(out / "plan.json")))


def preference_plan(base):
    plan = dict(
        base,
        format=2,
        algorithm=ALGORITHM,
        preference_beta=0.5,
        anchor_kl_weight=0.02,
        selection="Highest development wins among scheduled rounds, the warm start and any inherited checkpoint. Earliest round wins ties.",
        reward="Eventual victory. Return-gap-weighted preferences averaged over informative forks per head. All verified menus contribute to KL.",
    )
    plan.pop("clip", None)
    return plan


def init(args):
    out = args.out
    if (out / "plan.json").exists():
        raise ValueError(f"A locked plan already exists in {out}")
    if args.from_run is not None or args.after_round is not None:
        if args.from_run is None or args.after_round is None:
            raise ValueError("A continuation needs both --from-run and --after-round")
        return prepare_continuation(args.from_run.resolve(), out, args.after_round)
    if min(args.rounds, args.worlds, args.lanes, args.dev, args.test, args.eval_every) < 1:
        raise ValueError("Run sizes and evaluation interval must be positive")
    base = read_json(DEFAULT_OUT / "plan.json")
    prior = read_json(DEFAULT_OUT / "results.json")
    parent = DEFAULT_OUT / "terminal.pt"
    if (
        digest(parent) != prior["models"]["terminal"]["checkpoint"]
        or digest(ORIGINAL) != base["original_sha256"]
    ):
        raise ValueError("Source weights differ from the replay study")
    excluded = set(base["train"] + base["test"] + ["IRONSMOKE1", "IRONSMOKE2"])
    for path in (ROOT / "seeds").glob("*.json"):
        entries = read_json(path)
        excluded.update(entries["seeds"] if isinstance(entries, dict) else entries)
    for path in (ROOT / "seeds").glob("*.txt"):
        excluded.update(path.read_text(encoding="utf-8").splitlines())
    for path in args.exclude_plan:
        previous = read_json(path)
        for key in ("train", "dev", "test", "seeds"):
            excluded.update(previous.get(key, []))
    rng = random.Random(args.seed)

    def draw(count):
        seeds = []
        while len(seeds) < count:
            seed = "".join(rng.choices(ALPHABET, k=10))
            if seed not in excluded:
                seeds.append(seed)
                excluded.add(seed)
        return seeds

    check_rounds = sorted(set(range(args.eval_every, args.rounds + 1, args.eval_every)) | {args.rounds})
    plan = dict(
        character="IRONCLAD",
        ascension=10,
        seed=args.seed,
        rounds=args.rounds,
        worlds=args.worlds,
        lanes=args.lanes,
        dev_rounds=check_rounds,
        train=draw(args.rounds * args.worlds),
        dev=draw(args.dev),
        test=draw(args.test),
        parent=str(parent),
        parent_sha256=digest(parent),
        original=str(ORIGINAL),
        original_sha256=digest(ORIGINAL),
        **{
            k: base[k]
            for k in (
                "game_version",
                "game_dir",
                "game_sha256",
                "engine",
                "engine_sha256",
                "obs_format",
                "action_cap",
            )
        },
        temperature=0.8,
        exploration=0.25,
        epochs=4,
        minibatch=32,
        strategy_lr=3e-5,
        potion_lr=5e-4,
        behavior_kl_weight=0.05,
        max_kl=0.012,
        max_family_kl=0.035,
        sampling="One greedy whole run per fresh seed. Up to four decision states. Greedy action and plausible alternative; one greedy and one coupled exploratory continuation per action.",
        primary="Selected checkpoint versus starting win-only checkpoint on sealed full-run seeds; positive difference, paired 95% interval above zero and two-sided exact McNemar p < 0.05.",
        secondary="Selected checkpoint versus the released Ironclad, same sealed seeds.",
    )
    atomic_json(out / "plan.json", preference_plan(plan))
    print(
        f"Plan locked in {out} ({len(plan['train'])} training, {args.dev} development, {args.test} final seeds).",
        flush=True,
    )


class Records:
    def __init__(self, out, plan_id):
        self.db = sqlite3.connect(out / "games.sqlite3", timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS bindings(stage TEXT PRIMARY KEY, identity TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS games(stage TEXT, key TEXT, result TEXT NOT NULL, observations BLOB, PRIMARY KEY(stage,key));
        """)
        self.bind("plan", plan_id)

    def bind(self, stage, identity):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO bindings VALUES (?,?)", (stage, identity))
            if (
                self.db.execute("SELECT identity FROM bindings WHERE stage=?", (stage,)).fetchone()[0]
                != identity
            ):
                raise RuntimeError(f"Saved {stage} records belong to different weights or plan")

    def keys(self, stage):
        return {r[0] for r in self.db.execute("SELECT key FROM games WHERE stage=?", (stage,))}

    def commit(self, stage, key, row, bank):
        with self.db:
            self.db.execute(
                "INSERT INTO games VALUES (?,?,?,?)",
                (stage, key, json.dumps(row, separators=(",", ":")), bank),
            )

    def rows(self, stage, banks=False):
        cols = "key,result,observations" if banks else "key,result,NULL"
        return {
            k: (json.loads(r), b)
            for k, r, b in self.db.execute(f"SELECT {cols} FROM games WHERE stage=? ORDER BY key", (stage,))
        }


class Log:
    def __init__(self, out):
        self.out = out
        self.state = dict(pid=os.getpid(), state="running")

    def write(self, message, **changes):
        now = datetime.now(timezone.utc)
        self.state.update(changes, updated_utc=now.isoformat(timespec="seconds"), message=message)
        atomic_json(self.out / "status.json", self.state)
        line = f"{now:%Y-%m-%d %H:%M:%S} UTC  {message}"
        with (self.out / "run.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)


def stage(store, log, label, kind, jobs, net, identity, plan, names, device):
    store.bind(label, identity)
    total = len(jobs)
    for attempt in range(3):
        done = store.keys(label)
        pending = [j for j in jobs if j.key not in done]
        if not pending:
            return
        start = time.monotonic()
        last = start
        n0 = count = len(done)
        log.write(f"{label}  {count}/{total}", phase=label, completed=count, total=total)

        def commit(key, row, bank):
            nonlocal count, last
            store.commit(label, key, row, bank)
            count += 1
            now = time.monotonic()
            if count == total or now - last >= 30 or (count == n0 + 1):
                elapsed = max(now - start, 0.001)
                rate = (count - n0) / elapsed
                log.write(
                    f"{label}  {count}/{total}  {rate * 60:.1f} games/min",
                    completed=count,
                    total=total,
                    games_per_minute=round(rate * 60, 1),
                )
                last = now

        try:
            play(pending, kind, net, plan, names, device, commit)
            return
        except (env.EngineError, BrokenPipeError, ConnectionError) as exc:
            if attempt == 2:
                raise
            log.write(f"{label} engine interrupted; resuming saved games (attempt {attempt + 2}/3): {exc}")


def fork_jobs(worlds):
    jobs = []
    for row, _ in worlds:
        if row["status"] != "complete":
            continue
        for node in row["nodes"]:
            prefix = row["tape"][: node["step"]]
            for repeat in range(2):
                for side in range(2):
                    key = branch_key(row["index"], node["family"], repeat, side)
                    jobs.append(Game(key, row["index"], row["seed"], node, prefix, side, repeat))
    return jobs


def policy_eval(store, log, tag, pool, path, plan, names, device):
    identity = digest(path)
    label = f"{pool}-{tag}"
    store.bind(label, identity)
    seeds = plan[pool]
    if len(store.keys(label)) < len(seeds):
        _, net = model_at(path, device)
        tasks = [Game(str(i), i, seed) for i, seed in enumerate(seeds)]
        stage(store, log, label, "eval", tasks, net, identity, plan, names, device)
    rows = store.rows(label)
    ordered = [rows[str(i)][0] for i in range(len(seeds))]
    if [r["seed"] for r in ordered] != seeds:
        raise RuntimeError("Evaluation seeds do not match the locked list")
    return ordered


def round_path(out, n):
    return out / f"round-{n:02d}.pt"


def verify_round(out, n, plan_id, previous_hash, *, record=True):
    path = round_path(out, n)
    summary = path.with_suffix(".json")
    ck_hash = digest(path)
    if summary.is_file():
        row = read_json(summary)
        if (row["sha256"], row["plan_id"], row["parent_sha256"], row["round"]) != (
            ck_hash,
            plan_id,
            previous_hash,
            n,
        ):
            raise RuntimeError(f"Checkpoint changed: {path}")
    else:
        row = torch.load(path, weights_only=True, map_location="cpu")["fork_update"]
        if (row["plan_id"], row["round"], row["parent_sha256"]) != (plan_id, n, previous_hash):
            raise RuntimeError(f"Wrong checkpoint: {path}")
        if record:
            atomic_json(summary, dict(row, sha256=ck_hash))
    return ck_hash


def starting_point(out, plan):
    source = plan.get("continuation")
    if source:
        path = out / "start.pt"
        if digest(path) != source["checkpoint_sha256"]:
            raise ValueError("The inherited checkpoint changed")
        return source["after_round"], path, source["checkpoint_sha256"]
    return 0, Path(plan["parent"]), plan["parent_sha256"]


def import_compatible(store, plan):
    """Copy the immediate next training stage and development games for identical policies."""
    source = plan["continuation"]
    root = Path(source["source_run"])
    db_path = root / "games.sqlite3"
    if not db_path.exists():
        return {}
    if digest(root / "plan.json") != source["source_plan_sha256"]:
        raise ValueError("Source rollout plan changed")
    copied = {}
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=30)) as reader:
        reader.execute("BEGIN")
        bindings = dict(reader.execute("SELECT stage,identity FROM bindings"))
        if bindings.get("plan") != source["source_plan_sha256"]:
            raise ValueError("Source simulation database belongs to a different plan")
        after = source["after_round"]
        boundary = f"round-{after + 1:02d}"
        stages = [
            (f"{boundary}/{kind}", f"{boundary}/{kind}", source["checkpoint_sha256"])
            for kind in ("worlds", "branches")
        ]
        stages.extend(
            [
                ("dev-warm", "dev-warm", plan["parent_sha256"]),
                (f"dev-round-{after:02d}", "dev-inherited", source["checkpoint_sha256"]),
            ]
        )
        for label, destination, identity in stages:
            if label not in bindings:
                continue
            if bindings[label] != identity:
                raise ValueError(f"Source {label} used a different policy")
            store.bind(destination, identity)
            rows = reader.execute(
                "SELECT ?,key,result,observations FROM games WHERE stage=?", (destination, label)
            )
            if label == f"{boundary}/branches":
                # A second GPU replay can break a near-tie differently. Only
                # reuse branches whose complete tape, fork states and actions
                # match the destination world that will supply their labels.
                worlds_label = f"{boundary}/worlds"
                worlds_sql = "SELECT key,result FROM games WHERE stage=?"
                local = dict(store.db.execute(worlds_sql, (worlds_label,)))
                matching = {
                    int(k)
                    for k, result in reader.execute(worlds_sql, (worlds_label,))
                    if local.get(k) == result
                }
                rows = (row for row in rows if int(row[1].partition("/")[0]) in matching)
            before = store.db.total_changes
            with store.db:
                store.db.executemany("INSERT OR IGNORE INTO games VALUES (?,?,?,?)", rows)
            copied[destination] = store.db.total_changes - before
    return copied


def prepare_continuation(source, out, after):
    if source == out:
        raise ValueError("Use a separate output folder for the new learning rule")
    source_plan = read_json(source / "plan.json")
    if source_plan["format"] not in (1, 2):
        raise ValueError("Unsupported source experiment format")
    source_id = digest(source / "plan.json")
    first, _, identity = starting_point(source, source_plan)
    if not first < after < source_plan["rounds"]:
        raise ValueError("Choose a saved training round with at least one scheduled round remaining")
    for n in range(first + 1, after + 1):
        identity = verify_round(source, n, source_id, identity, record=False)
    start = out / "start.pt"
    if start.exists() and digest(start) != identity:
        raise ValueError("Output already contains a different starting checkpoint")
    if not start.exists():
        tmp = out / "start.pt.tmp"
        shutil.copyfile(round_path(source, after), tmp)
        if digest(tmp) != identity:
            raise ValueError("Failed to copy the inherited checkpoint intact")
        tmp.replace(start)
    plan = preference_plan(source_plan)
    plan["continuation"] = dict(
        source_run=str(source), source_plan_sha256=source_id, after_round=after, checkpoint_sha256=identity
    )
    plan["dev_rounds"] = [n for n in source_plan["dev_rounds"] if n > after]
    atomic_json(out / "plan.json", plan)
    store = Records(out, digest(out / "plan.json"))
    try:
        reused = import_compatible(store, plan)
    finally:
        store.db.close()
    print(f"Prepared {out} from round {after}. Saved simulations imported: {reused}", flush=True)


def select_checkpoint(scores, baseline, inherited_round=0, inherited_wins=None):
    candidates = {0: baseline, **scores}
    if inherited_round:
        candidates[inherited_round] = inherited_wins
    return max(candidates, key=lambda n: (candidates[n], -n)), candidates


def run(out, plan, device, log, stop_after_fit=None):
    if plan["format"] not in (1, 2):
        raise ValueError("Unsupported training plan format")
    audited = plan["format"] == 2
    plan_id = digest(out / "plan.json")
    for name, checksum in (
        ("original", "original_sha256"),
        ("parent", "parent_sha256"),
        ("engine", "engine_sha256"),
    ):
        if digest(Path(plan[name])) != plan[checksum]:
            raise ValueError(f"The locked {name} file changed")
    game = Path(plan["game_dir"])
    if digest(game / "sts2.dll") != plan["game_sha256"]:
        raise ValueError("The locked game build changed")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    os.environ["STS2_GAME_DIR"] = str(game)
    os.environ["STS2_USER_DIR"] = str(ROOT / ".local/game-user")
    env.DOTNET = Path(os.environ.get("STS2_DOTNET", ROOT / ".local/dotnet/dotnet.exe"))
    store = Records(out, plan_id)
    names = Names(game)
    parent = Path(plan["parent"])
    first_round, inherited, initial_hash = starting_point(out, plan)
    if stop_after_fit is not None and not first_round < stop_after_fit <= plan["rounds"]:
        raise ValueError("Choose a fit within the remaining rounds")
    previous, previous_hash = inherited, initial_hash
    torch.set_num_threads(1)
    _, anchor = model_at(parent, device)
    anchor.requires_grad_(False)
    log.write(
        f"Ironclad A10 | {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'} | {plan['rounds']} rounds | {plan['lanes']} engines",
        phase="starting",
        round=first_round,
        rounds=plan["rounds"],
    )
    dev_scores = {}
    base_wins = inherited_wins = None
    if first_round:
        log.write(f"Reused completed simulations from the source run: {import_compatible(store, plan)}")
    for n in range(first_round + 1, plan["rounds"] + 1):
        log.state.update(round=n)
        path = round_path(out, n)
        if not path.is_file():
            blob, net = load_policy(previous, device, plan["seed"])
            first = (n - 1) * plan["worlds"]
            seeds = plan["train"][first : first + plan["worlds"]]
            worlds = [Game(str(i + first), i + first, seed) for i, seed in enumerate(seeds)]
            prefix = f"round-{n:02d}/"
            stage(store, log, prefix + "worlds", "worlds", worlds, net, previous_hash, plan, names, device)
            records = list(store.rows(prefix + "worlds", banks=True).values())
            jobs = fork_jobs(records)
            stage(
                store, log, prefix + "branches", "branches", jobs, net, previous_hash, plan, names, device
            )
            outcomes = {k: x[0] for k, x in store.rows(prefix + "branches").items()}
            log.write(f"Round {n}: fitting {len(jobs) // 4} decision groups", phase=prefix + "fit")
            optimizers = None
            if audited:
                prior = blob.get("fork_optimizers")
                if blob.get("fork_update", {}).get("algorithm") == ALGORITHM and prior is None:
                    raise ValueError("Audited checkpoint has no Adam states")
                info, optimizers = fit_preferences(net, anchor, records, outcomes, plan, n, device, prior)
                summaries = []
                for name, head in info["heads"].items():
                    value = head["preference_loss"]
                    loss = f"loss {value:.4f}" if value is not None else "all ties"
                    summaries.append(
                        f"{name.replace('_', ' ')} {head['accepted_epochs']}/{plan['epochs']} epochs, {loss}"
                    )
                detail = " | ".join(summaries)
            else:
                info = fork_fit(net, anchor, records, outcomes, plan, n, device)
                accepted = [epoch for epoch in info["epochs"] if epoch["accepted"]]
                loss = f"{accepted[-1]['loss']:.5f}" if accepted else "no update"
                detail = f"epochs {info['accepted_epochs']}/{plan['epochs']} | loss {loss}"
            decisions = sum(w["played"] for w, _ in records) + sum(w["played"] for w in outcomes.values())
            save_policy(path, blob, net, plan_id, n, info, decisions, previous_hash, optimizers)
            log.write(
                f"Round {n} | outcomes differed at {info['informative']}/{info['groups']} decisions | "
                f"{detail} | KL {info['behavior_kl']:.5f}",
                phase=prefix + "checkpoint",
                last_update=info,
            )
            del net, blob
        previous_hash = verify_round(out, n, plan_id, previous_hash)
        previous = path
        if n == stop_after_fit:
            log.write(
                f"Round {n} checkpoint verified. Run again to continue with scheduled evaluation and training.",
                state="ready",
                phase="checkpoint saved",
            )
            store.db.close()
            return
        if n in plan["dev_rounds"]:
            results = policy_eval(store, log, f"round-{n:02d}", "dev", path, plan, names, device)
            dev_scores[n] = sum(r["win"] for r in results)
            if base_wins is None:
                base = policy_eval(store, log, "warm", "dev", parent, plan, names, device)
                base_wins = sum(r["win"] for r in base)
                if first_round:
                    base = policy_eval(store, log, "inherited", "dev", inherited, plan, names, device)
                    inherited_wins = sum(r["win"] for r in base)
            log.write(
                f"Development {n}: {dev_scores[n]}/{len(results)} wins | starting model {base_wins}/{len(results)}",
                phase="development",
                development_wins=dev_scores,
                development_parent_wins=base_wins,
            )
    if audited:
        selected, dev_scores = select_checkpoint(dev_scores, base_wins, first_round, inherited_wins)
    else:
        selected = max(dev_scores, key=lambda n: (dev_scores[n], -n))
    chosen = (
        parent if selected == 0 else inherited if selected == first_round else round_path(out, selected)
    )
    selection = dict(
        round=selected,
        checkpoint=str(chosen),
        sha256=digest(chosen),
        development_wins=dev_scores,
        development_parent_wins=base_wins,
        plan_id=plan_id,
    )
    atomic_json(out / "selection.json", selection)
    log.write(
        f"Round {selected} selected on development seeds. Starting sealed {len(plan['test'])}-seed comparison.",
        phase="final evaluation",
        selected_round=selected,
    )
    paths = dict(trained=chosen, warm=parent, original=Path(plan["original"]))
    if first_round:
        paths["inherited"] = inherited
    evaluated, by_hash = {}, {}
    for tag, path in paths.items():
        identity = digest(path)
        if identity not in by_hash:
            by_hash[identity] = policy_eval(store, log, tag, "test", path, plan, names, device)
        evaluated[tag] = by_hash[identity]
    wins = {k: [r["win"] for r in rows] for k, rows in evaluated.items()}
    pairs = {k: paired(wins["trained"], wins[k]) for k in paths if k != "trained"}
    primary = pairs["warm"]
    result = dict(
        selection=selection,
        plan_id=plan_id,
        game_version=plan["game_version"],
        n=len(plan["test"]),
        wins={k: sum(values) for k, values in wins.items()},
        hashes={k: digest(v) for k, v in paths.items()},
        technical={k: sum(r["status"] != "complete" for r in rows) for k, rows in evaluated.items()},
        comparisons=pairs,
        supports_improvement=bool(primary["ci95_pp"][0] > 0 and primary["exact_p"] < 0.05),
        per_seed=[
            dict(
                seed=seed,
                **{
                    k: {"win": v[i]["win"], "status": v[i]["status"], "floor": v[i]["floor"]}
                    for k, v in evaluated.items()
                },
            )
            for i, seed in enumerate(plan["test"])
        ],
    )
    atomic_json(out / "results.json", result)
    for opponent, other in (("warm", "starting win-only Ironclad"), ("original", "released Ironclad")):
        comparison = pairs[opponent]
        lo, hi = comparison["ci95_pp"]
        log.write(
            f"Versus {other} | gained {comparison['gained']}, lost {comparison['lost']} | "
            f"{comparison['difference_pp']:+.2f} points (95% CI {lo:+.2f} to {hi:+.2f}), p={comparison['exact_p']:.4g}"
        )
    log.write(
        f"Finished | wins on {result['n']} seeds | selected {result['wins']['trained']} | "
        f"starting win-only {result['wins']['warm']} | released {result['wins']['original']}",
        state="complete",
        phase="complete",
    )
    store.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "run", "status", "activate"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--lanes", type=int, default=48, help="Parallel game engines for a fresh plan (default: 48)")
    parser.add_argument("--dev", type=int, default=512)
    parser.add_argument("--test", type=int, default=2048)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112817)
    parser.add_argument("--exclude-plan", type=Path, action="append", default=[])
    parser.add_argument("--from-run", type=Path, help="Source experiment for an audited continuation")
    parser.add_argument("--after-round", type=int, help="Last completed round to inherit")
    parser.add_argument(
        "--stop-after-fit", type=int, help="Save and verify this round, then return before its evaluation"
    )
    args = parser.parse_args()
    if args.command != "init" and (args.from_run is not None or args.after_round is not None):
        parser.error("--from-run and --after-round apply to init")
    if args.command != "run" and args.stop_after_fit is not None:
        parser.error("--stop-after-fit applies to run")
    if args.command == "activate":
        if args.out is None:
            parser.error("activate requires --out")
        activate_run(args.out.resolve())
        print(f"Default run and status now use {args.out.resolve()}.")
        return
    if args.out is None:
        args.out = DEFAULT_RUN if args.command == "init" else active_run()
    args.out = args.out.resolve()
    if args.command == "status":
        if not (args.out / "status.json").exists():
            print("The worker has not recorded progress yet.")
            return
        s = read_json(args.out / "status.json")
        if s["state"] == "running":
            try:
                with FileLock(args.out / ".run.lock", timeout=0):
                    s["state"] = "stopped"
            except Timeout:
                pass
        print(
            f"{s['state'].upper()} | {s['updated_utc']} | PID {s['pid']} | round {s.get('round', 0)}/{s.get('rounds', '?')}\n{s['message']}"
        )
        return
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(args.out / ".run.lock", timeout=0):
            if args.command == "init":
                return init(args)
            log = Log(args.out)
            try:
                run(args.out, read_json(args.out / "plan.json"), args.device, log, args.stop_after_fit)
            except BaseException:
                with (args.out / "error.log").open("a", encoding="utf-8") as f:
                    traceback.print_exc(file=f)
                log.write(
                    "Training interrupted. See error.log; run the same command to resume.",
                    state="interrupted",
                )
                raise
    except Timeout as exc:
        raise SystemExit(f"A worker already owns {args.out}") from exc


if __name__ == "__main__":
    main()
