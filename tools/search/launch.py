"""Windows launcher for tools/future/run_search.py (replaces upstream's shell wrappers run_eval.sh / tree_eval.sh).

Sets the environment the local port needs (STS2_GAME_DIR, STS2_USER_DIR, STS2_DOTNET, STS2_DLL = the engine copy in
search/engine-bin/), starts --shards shard processes of run_search.py with the remaining arguments, writes their PIDs to
<out>/pids.json, waits for all of them and reports the exit codes. Every argument after `--` goes to run_search.py.

  .venv/Scripts/python.exe -X utf8 game-v0.111.1/search/launch.py --shards 4 --out DIR -- --seeds game-v0.111.1/search/dev512.json \
      --runs 256 --ckpt weights/files_v6/ironclad_ema_v24782.pt --character IRONCLAD --req-extra '{"obs_format": 28}' --sims 32 --rooms Boss,Elite --procs 4 --roots
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--shards", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dll", default=str(HERE / "engine-bin" / "Sts2Headless.dll"))
ap.add_argument("rest", nargs=argparse.REMAINDER)
a = ap.parse_args()
rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
plan = json.loads((ROOT / "out/experiments/ironclad-preference-r04/plan.json").read_text(encoding="utf-8"))
env = dict(os.environ, STS2_GAME_DIR=plan["game_dir"], STS2_USER_DIR=str(ROOT / ".local/game-user"),
           STS2_DOTNET=str(ROOT / ".local/dotnet/dotnet.exe"), STS2_DLL=a.dll, PYTHONUTF8="1")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
procs = []
for k in range(a.shards):
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "game-v0.111.1/tools/future/run_search.py"), "--out", str(out),
           "--shard", f"{k}/{a.shards}", "--dll", a.dll, *rest]
    log = open(out / f"shard_s{k}.log", "ab")
    procs.append(subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT))
(out / "pids.json").write_text(json.dumps({"pids": [p.pid for p in procs], "cmd_rest": rest, "dll": a.dll, "started": time.time()}), encoding="utf-8")
t0 = time.time()
codes = [p.wait() for p in procs]
print(json.dumps({"exit_codes": codes, "seconds": round(time.time() - t0, 1)}), flush=True)
