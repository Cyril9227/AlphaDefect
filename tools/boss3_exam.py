"""Double-boss diagnostic exam: positions from frozen 1000-seed re-tests that reached the first act 3 boss; fight both bosses back to back and compare versions per question.

The old fixed exam (exam.json, 256 single fights before each of the act 2 and act 3 bosses) could not separate "saved more resources" from "plays better with the same resources" and had no back-to-back fights,
so it is retired. These questions come from full games of a single version's 1000-seed re-test (the boss3 entry recorded by tools/ability_test.py: a snapshot before the first act 3 boss plus both bosses),
stratified by boss order (6) x entry HP (3 bands) x potions (2 bands), at most --per per stratum; each question gets a fixed fresh seed and fights both bosses (same spec as the back-to-back training drill).

  python3 tools/boss3_exam.py build RETEST_DIR [--per 12] [--out ~/.local/share/sls2/boss3_exam.json]
  .venv/bin/python -I tools/boss3_exam.py run --ckpt CKPT.pt --exam EXAM.json --out RESULTS.jsonl [--envs 40] [--device cuda]
  python3 tools/boss3_exam.py compare A.jsonl B.jsonl [--exam EXAM.json]

One line per question: id, win (both fights won), whether the second fight was reached. compare pairs by question (count of one-sided wins, sign test), split by boss order and HP band.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT = Path.home() / ".local/share/sls2/boss3_exam.json"
HP_BINS = ((0.0, 0.4, "HP <40%"), (0.4, 0.7, "HP 40-70%"), (0.7, 9.0, "HP >=70%"))


def hp_bin(f: float) -> str:
    return next(name for lo, hi, name in HP_BINS if lo <= f < hi)


def cell(it: dict) -> tuple[str, str, str]:
    nxt = it["next_encounter"].removeprefix("ENCOUNTER.")     # the header gives a vocab key (prefixed); the spec uses it bare, as the training drill does
    return f'{it["encounter"]} -> {nxt}', hp_bin(it["hp_frac"]), "Potions 0-1" if (it["potions"] or 0) <= 1 else "Potions >=2"


def build(a) -> None:
    import random
    rng = random.Random(a.seed)
    src = []
    for f in sorted(Path(a.dir).glob("runs_s*.jsonl")):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                b = r.get("boss3")
                if b and b.get("snap") and b.get("next_encounter"):
                    src.append({"from_seed": r["seed"], "version": r.get("version"), "encounter": b["encounter"], "next_encounter": b["next_encounter"],
                                "hp_frac": (b.get("hp") or 0) / max(1, b.get("max_hp") or 1), "potions": b.get("potions"), "upgrades": b.get("upgrades"),
                                "deck": b.get("deck"), "snap": b["snap"]})
    if not src:
        sys.exit(f"No Act 3 boss snapshots in {a.dir}; evaluate full runs with ability_test first")
    groups: dict[tuple, list] = defaultdict(list)
    for it in src:
        groups[cell(it)].append(it)
    items = []
    for key in sorted(groups):
        g = groups[key]
        items += rng.sample(g, min(a.per, len(g)))
    for k, it in enumerate(items):
        it["id"] = k
        it["spec"] = {"character": "DEFECT", "ascension": 10, "seed": f"BX{k:04d}", "act": 2, "encounter": it["encounter"], "room": "Boss",
                      "next_encounter": it["next_encounter"], "player_snapshot": it.pop("snap")}
    out = Path(a.out).expanduser()
    out.write_text(json.dumps({"built_from": str(a.dir), "per": a.per, "cells": len(groups), "items": items}, ensure_ascii=False), encoding="utf-8")
    print(f"Selected {len(items)} boss positions from {len(src)} snapshots across {len(groups)} groups: {out}")


def run(a) -> None:
    import threading
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from sts2rl.actor import MODE_COMBAT, MODE_RUN
    from sts2rl.evaluator import play
    from sts2rl.model import ModelConfig, PolicyValueNet, load_state
    exam = json.loads(Path(a.exam).expanduser().read_text(encoding="utf-8"))["items"]
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval().to(a.device)
    load_state(net, blob["state"])
    if a.perturb > 0:      # Test the effect of small weight perturbations on the policy.
        g = torch.Generator().manual_seed(a.perturb_seed)
        with torch.no_grad():
            for prm in net.parameters():
                if prm.numel() > 1:
                    prm.add_(torch.randn(prm.shape, generator=g).to(prm.device) * prm.float().std() * a.perturb)
    it = iter(exam)

    def next_task():
        e = next(it, None)
        if e is None:
            return None
        spec = {**e["spec"], "seed": f"{e['spec']['seed']}R{a.reseed}"} if a.reseed is not None else e["spec"]
        return {"mode": "combat", "spec": spec, "tag": e["id"]}, MODE_COMBAT, "exam"
    # Mode consistency check: --mode-as run makes the network see these boss fights as part of a full run (the engine still plays them as a combat drill); --mode-cmp also scores every step in the other mode for comparison
    modes = {"combat": MODE_COMBAT, "run": MODE_RUN}
    pol = {**({"mode_as": modes[a.mode_as]} if a.mode_as else {}), **({"mode_cmp": modes[a.mode_cmp]} if a.mode_cmp else {}),
           **({"merge": True} if a.merge_equiv else {})}
    res = play(net, a.device, next_task, a.envs, threading.Event(), None, {"exam": 3000}, None, int(blob["version"]), policy=pol or None)
    if pol.get("_cmp"):
        n, same, kl = pol["_cmp"]
        print(f"Mode comparison: {n} decisions, same greedy action {same / max(n, 1):.1%}, mean KL {kl / max(n, 1):.4f}")
    with open(a.out, "w", encoding="utf-8") as f:
        for r in sorted(res, key=lambda r: r["tag"]):
            f.write(json.dumps({"id": r["tag"], "version": int(blob["version"]), "win": int(r["win"]), "stage2": int(bool(r.get("stage2"))),
                                "stuck": int(r["stuck"])}, ensure_ascii=False) + "\n")
    print(f"Version {blob['version']}: won both bosses on {sum(r['win'] for r in res)}/{len(res)} positions; reached the second boss on {sum(bool(r.get('stage2')) for r in res)}")


def load(p: str) -> dict[int, dict]:
    return {r["id"]: r for r in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}


def sign_p(x: int, y: int) -> float:
    """Two-sided sign test (questions only one side won)."""
    n = x + y
    if n == 0:
        return 1.0
    k = min(x, y)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(a) -> None:
    A, B = load(a.a), load(a.b)
    exam = {e["id"]: e for e in json.loads(Path(a.exam).expanduser().read_text(encoding="utf-8"))["items"]} if a.exam else {}
    ids = [i for i in A if i in B and not A[i]["stuck"] and not B[i]["stuck"]]
    va, vb = next(iter(A.values()))["version"], next(iter(B.values()))["version"]
    x = sum(A[i]["win"] and not B[i]["win"] for i in ids); y = sum(B[i]["win"] and not A[i]["win"] for i in ids)
    out = {"a": va, "b": vb, "n": len(ids), "win_a": sum(A[i]["win"] for i in ids), "win_b": sum(B[i]["win"] for i in ids),
           "only_a": x, "only_b": y, "p": round(sign_p(x, y), 4), "by": {}}
    print(f"Version {va}: {out['win_a']}/{len(ids)}; version {vb}: {out['win_b']}/{len(ids)}; only first won {x}, only second won {y}, paired p = {out['p']:.3f}")
    if exam:
        for dim, f in (("boss order", lambda e: cell(e)[0]), ("HP", lambda e: cell(e)[1]), ("potions", lambda e: cell(e)[2])):
            g: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
            for i in ids:
                c = g[f(exam[i])]; c[0] += 1; c[1] += A[i]["win"]; c[2] += B[i]["win"]
            out["by"][dim] = dict(g)
            print(f"  {dim}: " + "; ".join(f"{k} {wa}/{n} vs {wb}/{n}" for k, (n, wa, wb) in sorted(g.items())))
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("dir"); b.add_argument("--per", type=int, default=12); b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default=str(DEFAULT))
    r = sub.add_parser("run"); r.add_argument("--ckpt", required=True); r.add_argument("--exam", default=str(DEFAULT)); r.add_argument("--out", required=True)
    r.add_argument("--envs", type=int, default=40); r.add_argument("--device", default="cuda")
    r.add_argument("--mode-as", choices=("combat", "run"), default=None, help="Policy input mode (default: combat practice)")
    r.add_argument("--mode-cmp", choices=("combat", "run"), default=None, help="Compare action agreement and KL with this other input mode")
    r.add_argument("--merge-equiv", action="store_true", help="Merge equivalent actions for greedy decisions")
    r.add_argument("--reseed", type=int, default=None, help="Append R<N> to each position's combat seed")
    r.add_argument("--perturb", type=float, default=0.0, help="Weight perturbation coefficient, as in ability_test.py")
    r.add_argument("--perturb-seed", type=int, default=0)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b"); c.add_argument("--exam", default=None); c.add_argument("--json", default=None)
    a = ap.parse_args()
    {"build": build, "run": run, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
