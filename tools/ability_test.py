"""Model ability test: one checkpoint, pure greedy, ascension 0 through 10, --runs games per ascension, with replays kept for every game.

Seeds TEST0000...: every ascension uses the same seeds (same map and encounter RNG, different ascension); they do not overlap the training EVAL seeds.
--seed-prefix selects another seed set (e.g. RT0000... for paired re-tests, disjoint from TEST and EVAL).
One line per game goes to <out>/runs_s<shard>.jsonl (ascension, seed, win, floor, each fight, out-of-combat choices, card picks, ancient relics, route; same as evaluator.play results);
replays go to <out>/A<asc>/replays/v<version>_<seed>.jsonl.gz (replay page format; engine logs and step-limit records sit alongside). Multi-process: each process takes a share of (ascension, seed) with --shard k/n; finished ones are skipped.

    .venv/bin/python -I tools/ability_test.py --ckpt CKPT.pt --out DIR --shard 0/16 --envs 5 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

import torch  # noqa: E402

from sts2rl.actor import MODE_RUN  # noqa: E402
from sts2rl.evaluator import play, run_pos  # noqa: E402
from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state, zero_new_vocab  # noqa: E402

VOCAB_N_LEGACY = 1873      # as in train.py: before checkpoints recorded the vocab size (vocab_n), the vocab always had 1,873 entries


def load_net(path: str):
    """Load a checkpoint and handle cross-version inputs the way training resume and live play (play_live.load_model) do: content priors aligned by feature name (load_state),
    and embedding rows for vocab IDs added after the checkpoint zeroed (IDs that existed but mapped to <unk> take the <unk> row). Without this,
    evaluating an old checkpoint on a newer game version left new cards and relics with random init embeddings."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
    load_state(net, blob["state"], blob.get("content_names"))
    old_n, vocab_n = blob.get("vocab_n") or VOCAB_N_LEGACY, Catalog().vocab_size
    if old_n < vocab_n:
        with torch.no_grad():
            n_unk = zero_new_vocab(net, old_n, vocab_n)
        print(f"vocab {old_n} -> {vocab_n} entries: embedding rows of new IDs zeroed ({n_unk} of them, formerly <unk>, take the <unk> row)", flush=True)
    return net, blob


class EnsembleNet(torch.nn.Module):
    """Multi-snapshot decision averaging: at each step every snapshot computes policy probabilities; the average is handed to play as one network's output.
    Returns log(mean probability) as logits (illegal candidates have probability 0, i.e. -inf), so greedy argmax picks the highest mean probability,
    and temperature sampling and equivalent-action merging also use the mean probability; value is the snapshots' mean (unused in greedy games)."""

    def __init__(self, nets: list, method: str = "prob"):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)
        self.method = method

    def forward(self, b: dict):
        return self.combine([m(b) for m in self.nets])

    def from_ragged(self, rg, device):
        """Members with different architectures (e.g. some with out-of-combat frame attention extension) batch with their own config:
        batching defaults follow only the last network built, so mixing them would feed some members wrong inputs."""
        from sts2rl.features import collate_ragged
        batches = {}
        outs = []
        for m in self.nets:
            att = bool(getattr(m, "cfg", None) and m.cfg.macro_attend)
            if att not in batches:
                batches[att] = collate_ragged(rg, attend=att).to(device)
            outs.append(m(batches[att]))
        return self.combine(outs)

    def combine(self, outs: list):
        """method (ensemble methods over dozens of snapshots): prob = mean probability (original); logit = mean log-probability (geometric mean, renormalized);
        vote = majority vote (each snapshot's top choice; ties broken by mean probability); median = per-candidate median probability; trim = per-candidate mean after dropping the top and bottom 20%.
        All return log scores with -inf for illegal candidates, so greedy argmax is the action chosen by that method."""
        v = torch.stack([v.float() for _, v in outs]).mean(0)
        lp = torch.stack([torch.log_softmax(lg.float(), -1) for lg, _ in outs])     # [K, B, A]
        p = lp.exp()
        valid = torch.isfinite(lp[0])
        if self.method == "logit":
            s = torch.where(valid, lp, 0.0).mean(0)
            return torch.where(valid, torch.log_softmax(torch.where(valid, s, -1e30), -1), float("-inf")), v
        if self.method == "vote":
            top = lp.argmax(-1)                                          # [K, B]
            cnt = torch.zeros_like(p[0]).scatter_add_(-1, top.t(), torch.ones_like(top.t(), dtype=p.dtype))
            score = cnt + 1e-3 * p.mean(0)
            return torch.where(valid, torch.log(score.clamp(min=1e-30)), float("-inf")), v
        if self.method == "median":
            score = p.median(0).values + 1e-6 * p.mean(0)
            return torch.where(valid, torch.log(score.clamp(min=1e-30)), float("-inf")), v
        if self.method == "trim":
            k = len(self.nets); cut = int(k * 0.2)
            srt = p.sort(0).values
            score = srt[cut:k - cut].mean(0) if k - 2 * cut > 0 else p.mean(0)
            return torch.where(valid, torch.log(score.clamp(min=1e-30)), float("-inf")), v
        return torch.log(p.mean(0)), v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--asc", default="0-10", help="ascension range, e.g. 0-10")
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--envs", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed-prefix", default="TEST")
    ap.add_argument("--seeds-file", default=None, help="seed pool (tools/seed_pool.py): if given, play the first --runs seeds of the pool instead of --seed-prefix")
    ap.add_argument("--character", default="DEFECT", help="character (DEFECT, IRONCLAD, SILENT, REGENT, NECROBINDER)")
    # Sampling evaluations: greedy by default; --temp samples with temperature; --explore re-picks out-of-combat decisions with the training explore_probs (from the checkpoint config)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--boss-snaps", action="store_true", help="also record snapshots before the act 1 and act 2 bosses (boss1, boss2 in results; used to build tree-search evaluation questions)")
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--merge-equiv", action="store_true", help="greedy merges equivalent actions (two identical cards sum their probabilities)")
    ap.add_argument("--ensemble", default=None,
                    help="multi-snapshot decision averaging: extra checkpoints, comma-separated, averaged with --ckpt at every step; "
                         "result rows record --ckpt's version as version and all versions as ensemble")
    ap.add_argument("--ensemble-file", default=None, help="file listing ensemble member checkpoints (one per line), merged with --ensemble")
    ap.add_argument("--ens-method", default="prob", choices=["prob", "logit", "vote", "median", "trim"], help="ensemble method (see EnsembleNet.forward)")
    ap.add_argument("--time-cap", type=float, default=600.0, help="per-game time limit (seconds), beyond which the game ends as stuck; raise it for slow ensembles of dozens of snapshots")
    ap.add_argument("--req-extra", default=None,
                    help="extra fields (JSON) merged into each game's reset request, e.g. the Regent standard-eval cut flags {\"loop_cut\": true, \"stall_turns\": 20} (config.cut_flags(evaluating=True)), to match standard evaluation game for game")
    ap.add_argument("--policy-seed", type=int, default=None,
                    help="RNG seed for sampled play (--temp > 0): defaults to the shard index, so rerunning a shard draws the same random sequence")
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="weight perturbation: add normal noise x the tensor's std x this factor to every parameter tensor, to see how sensitive greedy results are to small changes")
    ap.add_argument("--perturb-seed", type=int, default=0)
    ap.add_argument("--bias", default=None, help="archetype deviation test: an archetype name from tools/defect_archetypes.json; card rewards and shop purchases are biased toward its cards for the whole game")
    ap.add_argument("--bias-delta", type=float, default=2.0, help="bias bonus added to the log-odds (2 is roughly x7.4 in probability)")
    ap.add_argument("--explore-probs", default=None,
                    help="forced out-of-combat exploration probabilities (JSON, e.g. {\"card_reward\": 0.1}; categories in config.explore_probs); overrides the checkpoint config; "
                         "data for the deck value model needs decks the model would not normally build")
    a = ap.parse_args()
    torch.set_num_threads(2)
    net, blob = load_net(a.ckpt)
    net = net.to(a.device)
    version = int(blob["version"])
    members = [version]
    ens_paths = (a.ensemble.split(",") if a.ensemble else []) + ([l.strip() for l in open(a.ensemble_file) if l.strip()] if a.ensemble_file else [])
    ens_paths = [x for x in ens_paths if os.path.abspath(x) != os.path.abspath(a.ckpt)]     # --ckpt is already a member
    if ens_paths:
        nets = [net]
        for path in ens_paths:
            m, b2 = load_net(path)
            m = m.to(a.device)
            nets.append(m); members.append(int(b2["version"]))
        net = EnsembleNet(nets, a.ens_method).eval()
        print(f"Checkpoint ensemble ({a.ens_method}): {len(members)} models, {members[:3]}...{members[-3:]}", flush=True)
    if a.perturb > 0:
        g = torch.Generator().manual_seed(a.perturb_seed)
        with torch.no_grad():
            for prm in net.parameters():
                if prm.numel() > 1:
                    prm.add_(torch.randn(prm.shape, generator=g).to(prm.device) * prm.float().std() * a.perturb)
        print(f"Weight perturbation {a.perturb} (seed {a.perturb_seed})", flush=True)
    req_extra = json.loads(a.req_extra) if a.req_extra else {}
    # Feed the checkpoint the observation format it was trained on (the engine's per-character default may be newer).
    if blob.get("obs_format") is not None:
        req_extra.setdefault("obs_format", int(blob["obs_format"]))
    lo, hi = map(int, a.asc.split("-"))
    k, n = map(int, a.shard.split("/"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res_path = out / f"runs_s{k}.jsonl"
    done = set()
    for f in out.glob("runs_s*.jsonl"):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); done.add((r["asc"], r["seed"]))
    names = (json.loads(Path(a.seeds_file).read_text(encoding="utf-8"))["seeds"][:a.runs] if a.seeds_file
             else [f"{a.seed_prefix}{j:04d}" for j in range(a.runs)])
    todo = [(asc, sd) for asc in range(lo, hi + 1) for sd in names]
    todo = [x for i, x in enumerate(todo) if i % n == k and x not in done]
    print(f"Checkpoint version {version}: {len(todo)} games remaining in this shard", flush=True)
    fh = open(res_path, "a", encoding="utf-8")
    stop = threading.Event()
    caps = {"run": 6000}
    for asc in range(lo, hi + 1):
        items = [s for x, s in todo if x == asc]
        if not items:
            continue
        rd = out / f"A{asc:02d}"; rd.mkdir(parents=True, exist_ok=True)      # play writes replays to rd/replays/
        it = iter(items)

        def next_task():
            # play returns results in completion order; the request carries tag (= seed), echoed back in the result
            s = next(it, None)
            return None if s is None else ({"mode": "run", "character": a.character, "ascension": asc, "seed": s, "snapshots": True,
                                            "route_summary": True, "tag": s, **req_extra}, MODE_RUN, "run")
        t0 = time.time()

        def write(r: dict, asc=asc) -> None:      # write one line as soon as each game ends (live report)
            r = {k: v for k, v in r.items() if k != "kind"}
            seed = r.pop("tag")
            fh.write(json.dumps({"asc": asc, "seed": seed, "character": a.character, "version": version, **({"ensemble": members, "ens_method": a.ens_method} if len(members) > 1 else {}),
                                 "pos": run_pos(r), **r}, ensure_ascii=False) + "\n")
            fh.flush()
        policy = {"temp": a.temp, "explore": json.loads(a.explore_probs) if a.explore_probs else (blob["config"].get("explore_probs") if a.explore else None), "seed": k * 7919 + 1 + (a.policy_seed or 0) * 100003, "boss3_snap": True, "boss_snaps": a.boss_snaps,
                  "merge": a.merge_equiv}
        if a.bias:
            arch = json.loads((Path(__file__).with_name("defect_archetypes.json")).read_text(encoding="utf-8"))[a.bias]
            policy["bias"] = {"cards": {"CARD." + c for c in arch["cards"]}, "delta": a.bias_delta}
        res = play(net, a.device, next_task, a.envs, stop, None, caps, str(rd / "loops.txt"), version, replay_all=True, on_result=write, policy=policy,
                   time_cap=a.time_cap)
        print(f"{time.strftime('%H:%M:%S')} Ascension {asc}: {len(res)} games, {sum(r['win'] for r in res)} wins, {time.time() - t0:.0f} seconds"
              + (f", bias: {policy['_bias_n'][0]} opportunities and {policy['_bias_n'][1]} changed choices" if policy.get("_bias_n") else ""), flush=True)


if __name__ == "__main__":
    main()
