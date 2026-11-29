"""Paired comparison of run_search.py result directories.

  compare.py ref DIR_OR_FILE --runs N         # vs the eval_format.py per-seed file (greedy check, --sims 0)
  compare.py pair GREEDY_DIR SEARCH_DIR      # paired search vs greedy: wins, gained/lost, paired diff +- SE, per-boss win rates, time
"""
import glob
import json
import math
from pathlib import Path
import sys


def load(d):
    rows = {}
    for f in glob.glob(str(Path(d) / "runs_s*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                rows[r["seed"]] = r
    return rows


def boss_rates(rows, seeds):
    """Win rate at each boss among runs that reach it (a boss fight is 'won' when the run continues past it)."""
    out = {}
    for name, act in (("act1_boss", 0), ("act2_boss", 1)):
        reach = [s for s in seeds if any(f["room"] == "Boss" and f["act"] == act for f in rows[s]["fights"])]
        won = [s for s in reach if rows[s]["win"] or rows[s]["act"] > act]
        out[name] = (len(won), len(reach))
    reach3 = [s for s in seeds if any(f["room"] == "Boss" and f["act"] == 2 for f in rows[s]["fights"])]
    b1 = [s for s in reach3 if rows[s]["win"] or sum(f["room"] == "Boss" and f["act"] == 2 for f in rows[s]["fights"]) >= 2]
    out["act3_boss1"] = (len(b1), len(reach3))
    out["act3_boss2"] = (sum(rows[s]["win"] for s in b1), len(b1))
    return out


def main():
    if sys.argv[1] == "ref":
        ref = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))["per_seed"]
        n = int(sys.argv[5]) if len(sys.argv) > 5 else 64
        rows = load(sys.argv[2])
        diff = []
        for r in ref[:n]:
            m = rows.get(r["seed"])
            if m is None:
                diff.append((r["seed"], "missing"))
            elif int(r["win"]) != m["win"] or r["floor"] != m["floor"]:
                diff.append((r["seed"], f"ref win {int(r['win'])} floor {r['floor']} / search win {m['win']} floor {m['floor']}"))
        print(f"{n} seeds: ref wins {sum(int(r['win']) for r in ref[:n])}, run_search wins {sum(rows[r['seed']]['win'] for r in ref[:n] if r['seed'] in rows)}, "
              f"mismatches {len(diff)}")
        for d in diff:
            print(" ", *d)
        return
    g, s = load(sys.argv[2]), load(sys.argv[3])
    seeds = [x for x in g if x in s]
    n = len(seeds)
    d = [s[x]["win"] - g[x]["win"] for x in seeds]
    m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    print(f"paired seeds {n}: greedy wins {sum(g[x]['win'] for x in seeds)}, search wins {sum(s[x]['win'] for x in seeds)}, "
          f"gained {d.count(1)}, lost {d.count(-1)}, diff {100 * m:+.2f} pp +- {100 * se:.2f} (SE)")
    print("errors/stuck: greedy", sum(g[x]["stuck"] for x in seeds), "search", sum(s[x]["stuck"] for x in seeds))
    for arm, rows in (("greedy", g), ("search", s)):
        br = boss_rates(rows, seeds)
        print(arm, {k: f"{a}/{b} = {100 * a / max(b, 1):.1f}%" for k, (a, b) in br.items()},
              f"mean wall {sum(rows[x]['s'] for x in seeds) / n:.1f} s/run, search time {sum(rows[x]['s_search'] for x in seeds) / n:.1f} s/run, "
              f"searches/run {sum(rows[x]['searches'] for x in seeds) / n:.1f}, changed/run {sum(rows[x]['changed'] for x in seeds) / n:.2f}")


main()
