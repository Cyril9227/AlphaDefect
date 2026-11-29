"""Locate why run_search --sims 0 and eval_format.py disagree on a seed.

Plays the run greedily with run_search's path (Runner.ev.forward, batch 1) in engine A (run_search reset: snapshots on), and steps
engine B in lockstep with eval_format's reset (no snapshots, no labels key). At every multi-candidate frame it reports:
frame bytes equal (A vs B)?, argmax of the eval_format network path (model_at + policy_logits) on B's frame, and the top-2 margin.
Prints the first steps where anything differs.
  diverge.py SEED [SEED ...]
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
os.environ.setdefault("STS2_DLL", str(ROOT / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"))
os.environ.setdefault("STS2_DOTNET", str(ROOT / ".local/dotnet/dotnet.exe"))
os.environ.setdefault("STS2_GAME_DIR", str(ROOT / ".local/game-v0.111.1"))
os.environ.setdefault("STS2_USER_DIR", str(ROOT / ".local/game-user"))
sys.path.insert(0, str(ROOT / "tools/future"))
sys.path.insert(0, str(ROOT / "ironclad"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import run_search as RS  # noqa: E402
from experiment import Ragged, collate_ragged, model_at  # noqa: E402
from sts2env.env import _Process  # noqa: E402
from sts2env.protocol import parse  # noqa: E402

a = RS.parse(["--seeds", "x", "--ckpt", str(ROOT / "weights/files_v6/ironclad_ema_v24782.pt"), "--out", str(HERE / "out/diverge"),
              "--character", "IRONCLAD", "--req-extra", '{"obs_format": 28}', "--sims", "0", "--procs", "0"])
a.k_shard = 0; a.warm = False
os.makedirs(a.out, exist_ok=True)
R = RS.RunTreeRunner(a)
_, net2 = model_at(ROOT / "weights/files_v6/ironclad_ema_v24782.pt", "cuda")
dll = Path(a.dll)
for seed in sys.argv[1:]:
    A, B = R.real, _Process(dll, open(os.devnull, "wb"))
    A.send({"op": "reset", "mode": "run", "character": "IRONCLAD", "ascension": 10, "seed": seed, "snapshots": True,
            "route_summary": True, **RS.EXTRA, "obs_format": 28, "labels": False})
    B.send(dict(op="reset", mode="run", character="IRONCLAD", ascension=10, obs_format=28, route_summary=True, stall_turns=20, loop_cut=True, seed=seed))
    step, shown = 0, 0
    while True:
        ra, rb = A.recv(), B.recv()
        oa, ob = parse(ra), parse(rb)
        if oa.done or oa.stuck or oa.num_actions == 0:
            print(seed, "end at step", step, "floor", oa.floor, "victory", oa.victory); break
        n = int(oa.num_actions)
        lg, _ = R.ev.forward([oa], [1])
        p = torch.softmax(lg[0, :n].double(), -1).numpy()
        g1 = int(np.argmax(p))
        g2 = g1
        if int(ob.num_actions) > 1:
            with torch.inference_mode():
                l2 = net2.policy_logits(collate_ragged(Ragged.from_obs([ob], np.ones(1, np.int64))).to("cuda", policy_indices=True))
            g2 = int(l2.argmax(-1).item())
        same = ra == rb
        top = np.sort(p)[::-1]
        if (not same or g1 != g2) and shown < 3:
            print(seed, f"step {step} floor {oa.floor} frames_equal {same} run_search {g1} eval_format {g2} top2 {top[0]:.5f}/{top[1] if n > 1 else 0:.5f}")
            shown += 1
            if g1 != g2:
                print("  -> actions differ; stopping this seed"); break
        A.send({"op": "step", "action": g1}); B.send({"op": "step", "action": g1})
        step += 1
    B.close()
R.close()
