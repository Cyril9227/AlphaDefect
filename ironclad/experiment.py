"""Paired full-run reward experiment for the released Ironclad policy."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sts2env import env  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, macro_rows  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402

ORIGINAL = ROOT / "weights/files_v6/ironclad_ema_v24782.pt"
SHA256 = "78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20"
ARMS = ("original", "terminal", "milestones")
DEFAULT_OUT = ROOT / "out/experiments/ironclad-full-runs"
ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def init_plan(args):
    path = args.out / "plan.json"
    if path.exists():
        raise SystemExit(f"Plan already exists at {path}")
    if args.groups < 2 or args.holdout < 2 or args.lanes < 1:
        raise ValueError("Specify at least two groups, two evaluation seeds and one engine.")
    if digest(ORIGINAL) != SHA256:
        raise ValueError("Unexpected starting checkpoint checksum")
    game = args.game_dir.resolve()
    engine = args.engine.resolve()
    stamp = game / "release_info.json"
    release = read_json(stamp)["version"] if stamp.is_file() else args.game_version
    if release != args.game_version:
        raise ValueError(f"Game folder contains {release}, expected {args.game_version}")
    rng = random.Random(args.seed)
    reserved = {"IRONSMOKE1", "IRONSMOKE2"}
    for seed_file in (ROOT / "seeds").glob("*.json"):
        published = read_json(seed_file)
        reserved.update(published["seeds"] if isinstance(published, dict) else published)

    def draw(n):
        seeds = []
        while len(seeds) < n:
            seed = "".join(rng.choices(ALPHABET, k=10))
            if seed not in reserved:
                seeds.append(seed)
                reserved.add(seed)
        return seeds

    plan = dict(
        character="IRONCLAD",
        ascension=10,
        original_sha256=SHA256,
        game_version=release,
        game_dir=str(game),
        game_sha256=digest(game / "sts2.dll"),
        engine=str(engine),
        engine_sha256=digest(engine),
        obs_format=args.obs_format,
        seed=args.seed,
        copies=4,
        lanes=args.lanes,
        train=draw(args.groups),
        test=draw(args.holdout),
        primary=["terminal", "milestones"],
        secondary=[["terminal", "original"], ["milestones", "original"]],
        policy="greedy combat, sampled strategic training actions, greedy evaluation",
        rewards="Win = 1 in both arms. Terminal losses = 0. Milestone losses earn (0.02*floor gain + 0.1*act 2 + 0.5*act 3 + 1.5*first act 3 boss) / 7.08.",
        objective="Full-episode leave-one-out advantages, no within-seed scaling; one shared behavior dataset",
        epochs=2,
        minibatch=128,
        lr=1e-5,
        clip=0.1,
        kl=0.1,
        action_cap=5000,
    )
    atomic_json(path, plan)
    print(
        f"Locked {len(plan['train'])} training seeds x 4 and {len(plan['test'])} independent test seeds in {path}.",
        flush=True,
    )


def model_at(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["character"].upper() != "IRONCLAD":
        raise ValueError("Expected an Ironclad checkpoint")
    net = PolicyValueNet(ModelConfig(**state["config"]["model"]))
    load_state(net, state["state"], state["content_names"])
    return state, net.to(device).eval().infer_ready()


def model_path(out, arm):
    return ORIGINAL if arm == "original" else out / f"{arm}.pt"


def rewards(result):
    if result["victory"]:
        return 1.0, 1.0
    milestone = (
        0.02 * (result["floor"] - result["start_floor"])
        + 0.1 * (result["act"] >= 1)
        + 0.5 * (result["act"] >= 2)
        + 1.5 * result["first_act3_boss"]
    )
    return 0.0, milestone / 7.08


class Episode:
    def __init__(self, index, seed, replica, rng_seed):
        self.index, self.seed, self.replica = index, seed, replica
        self.rng = np.random.default_rng(np.random.SeedSequence([rng_seed, index, replica]))
        self.actions, self.states, self.logps = [], [], []
        self.steps = self.act = self.floor = 0
        self.start_floor = None
        self.bosses = set()

    def observe(self, obs):
        if self.start_floor is None:
            self.start_floor = obs.floor
        self.act = max(self.act, obs.act)
        self.floor = max(self.floor, obs.floor)
        combat = (obs.extra or {}).get("combat", {})
        if combat.get("act") == 2 and combat["room"] == "Boss":
            self.bosses.add((combat["floor"], combat["encounter"]))

    def save(self, folder, status, obs, training, plan_id, model_id):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.index:05d}-{self.replica}.json"
        result = dict(
            index=self.index,
            seed=self.seed,
            replica=self.replica,
            status=status,
            victory=bool(status == "complete" and obs.victory),
            decisions=self.steps,
            act=self.act,
            floor=self.floor,
            start_floor=self.start_floor,
            first_act3_boss=bool(len(self.bosses) >= 2 or obs.victory),
            strategic=len(self.actions),
            plan_id=plan_id,
            checkpoint=model_id,
        )
        if training and self.actions:
            bank = Ragged.from_obs(self.states, np.ones(len(self.states), np.int64))
            tmp = path.with_suffix(".npz.tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    **{f.name: getattr(bank, f.name) for f in fields(Ragged)},
                    choice=np.asarray(self.actions, np.int64),
                    old_logp=np.concatenate(self.logps),
                )
            tmp.replace(path.with_suffix(".npz"))
        atomic_json(path, result)
        return result


def run_games(args, plan, training):
    game = Path(plan["game_dir"])
    engine = Path(plan["engine"])
    if digest(game / "sts2.dll") != plan["game_sha256"] or digest(engine) != plan["engine_sha256"]:
        raise ValueError("The environment changed since the plan was locked")
    os.environ["STS2_GAME_DIR"] = str(game)
    os.environ["STS2_USER_DIR"] = str(ROOT / ".local/game-user")
    env.DOTNET = Path(os.environ.get("STS2_DOTNET", ROOT / ".local/dotnet/dotnet.exe"))
    path = model_path(args.out, "original" if training else args.arm)
    plan_id, model_id = digest(args.out / "plan.json"), digest(path)
    state, net = model_at(path, args.device)
    if path == ORIGINAL and model_id != plan["original_sha256"]:
        raise ValueError("The original checkpoint changed")
    if path != ORIGINAL and state["full_run_update"]["plan_id"] != plan_id:
        raise ValueError("The checkpoint belongs to a different experiment")
    del state
    folder = args.out / ("rollouts" if training else f"eval-{args.arm}")
    seeds = plan["train" if training else "test"]
    copies = plan["copies"] if training else 1
    jobs = deque()
    for i, seed in enumerate(seeds):
        for k in range(copies):
            saved = folder / f"{i:05d}-{k}.json"
            if saved.is_file():
                row = read_json(saved)
                if (row["seed"], row["replica"], row["plan_id"], row["checkpoint"]) != (
                    seed,
                    k,
                    plan_id,
                    model_id,
                ):
                    raise ValueError(f"Stale result at {saved}")
                if training and row["strategic"] and not saved.with_suffix(".npz").is_file():
                    raise ValueError(f"Missing rollout data for {saved}")
            else:
                jobs.append((i, seed, k))
    total = len(seeds) * copies
    completed = total - len(jobs)
    if not jobs:
        return
    n = min(plan["lanes"], len(jobs))
    print(f"{folder.name}: starting at {completed}/{total}, {n} engines.", flush=True)
    spec = dict(
        mode="run",
        character="IRONCLAD",
        ascension=10,
        obs_format=plan["obs_format"],
        route_summary=True,
        snapshots=True,
        stall_turns=20,
        loop_cut=True,
    )
    active, obs = {}, {}
    start = time.monotonic()
    with env.VecEnv(n, dll=engine, engine="csharp") as vec, torch.inference_mode():
        while jobs or active:
            resets = {}
            for slot in range(n):
                if slot not in active and jobs:
                    i, seed, k = jobs.popleft()
                    active[slot] = Episode(i, seed, k, plan["seed"])
                    resets[slot] = dict(spec, seed=seed)
            if resets:
                obs.update(vec.reset_some(resets))
            actions = [None] * n
            live = []
            for slot, episode in list(active.items()):
                o = obs[slot]
                if int(o.header[0]) != plan["obs_format"]:
                    raise RuntimeError(f"Received observation format {o.header[0]}")
                episode.observe(o)
                if o.stuck or o.done or o.num_actions == 0 or episode.steps >= plan["action_cap"]:
                    status = (
                        "stuck"
                        if o.stuck
                        else "complete"
                        if o.done
                        else "no_actions"
                        if not o.num_actions
                        else "cap"
                    )
                    episode.save(folder, status, o, training, plan_id, model_id)
                    del active[slot], obs[slot]
                    completed += 1
                    if completed % 32 == 0 or completed == total:
                        print(
                            f"{folder.name}: {completed}/{total}, elapsed {time.monotonic() - start:.0f}s",
                            flush=True,
                        )
                elif o.num_actions == 1:
                    actions[slot] = 0
                else:
                    live.append(slot)
            if live:
                rows = [obs[s] for s in live]
                data = Ragged.from_obs(rows, np.ones(len(rows), np.int64))
                logits = net.policy_logits(collate_ragged(data).to(args.device, policy_indices=True))
                greedy = logits.argmax(-1).cpu().tolist()
                macro = macro_rows(data.header, data.modes()) if training else np.zeros(len(rows), bool)
                policy = logits.float().log_softmax(-1).cpu().numpy() if macro.any() else None
                for j, slot in enumerate(live):
                    choice = greedy[j]
                    if macro[j]:
                        ep = active[slot]
                        lp = policy[j, : rows[j].num_actions].copy()
                        probs = np.exp(lp.astype(np.float64))
                        choice = int(ep.rng.choice(len(lp), p=probs / probs.sum()))
                        ep.states.append(rows[j])
                        ep.actions.append(choice)
                        ep.logps.append(lp)
                    actions[slot] = choice
            if any(a is not None for a in actions):
                stepped = vec.step(actions)
                for slot in active:
                    active[slot].steps += 1
                    obs[slot] = stepped[slot]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("init", "collect", "fit", "eval", "report"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arm", choices=ARMS, default="original")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--groups", type=int, default=128)
    parser.add_argument("--holdout", type=int, default=512)
    parser.add_argument("--lanes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026112803)
    parser.add_argument("--game-version", default="v0.111.1")
    parser.add_argument("--game-dir", type=Path, default=ROOT / ".local/game-v0.111.1")
    parser.add_argument(
        "--engine",
        type=Path,
        default=ROOT / "game-v0.111.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll",
    )
    parser.add_argument("--obs-format", type=int, default=22)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    name = f"{args.stage}-{args.arm}" if args.stage in ("fit", "eval") else args.stage
    try:
        with FileLock(args.out / f".{name}.lock", timeout=0):
            if args.stage == "init":
                return init_plan(args)
            plan = read_json(args.out / "plan.json")
            if args.stage in ("collect", "eval"):
                return run_games(args, plan, args.stage == "collect")
            from analysis import fit, report

            return fit(args, plan) if args.stage == "fit" else report(args, plan)
    except Timeout as exc:
        raise SystemExit(f"{name} is already running in {args.out}") from exc


if __name__ == "__main__":
    main()
