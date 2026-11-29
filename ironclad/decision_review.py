"""Build and report the paired, same-seed Ironclad decision interventions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision_replays import (
    DEFAULT_OUT,
    POLICIES,
    STUDY,
    TRACE_VERSION,
    atomic_json,
    digest,
    other,
    packed,
    read_json,
    trace_path,
)


def category(frame, alt):
    choices = [frame["choice"], alt]
    types = {c["kind"] for c in choices}
    if types & {"USE_POTION", "DISCARD_POTION"} or any(c["key"].startswith("POTION.") for c in choices):
        return "Potion management"
    screen = frame["screen"]
    if screen == "SHOP":
        return "Shop"
    if screen == "CARD_SELECT":
        verbs = [c["text"].split()[0] for c in choices if c["kind"] == "SELECT_CARD"]
        return {
            "Upgrade": "Upgrade",
            "Remove": "Card removal",
            "Transform": "Card transform",
            "Enchant": "Card enchantment",
        }.get(next(iter(verbs), ""), "Card selection")
    if screen == "REWARDS":
        if any("card reward" in c["text"].lower() for c in choices):
            return "Card reward"
        return "Reward collection"
    return {
        "MAP": "Route",
        "BUNDLE": "Card reward",
        "CARD_REWARD": "Card reward",
        "REST_SITE": "Rest site",
        "EVENT": "Event or Ancient",
        "TREASURE": "Relic",
        "MINIGAME": "Event minigame",
    }.get(screen, screen.title())


def paired_traces():
    plan = read_json(DEFAULT_OUT / "plan.json")
    results = read_json(DEFAULT_OUT / "results.json")
    for i, record in enumerate(results["per_seed"]):
        if record["original"]["win"] == record["terminal"]["win"]:
            continue
        seed = record["seed"]
        traces = {}
        for arm in POLICIES:
            t = packed(trace_path(arm, seed))
            archived = read_json(DEFAULT_OUT / f"eval-{arm}" / f"{i:05d}-0.json")
            if (t.get("trace_version"), t["seed"], t["arm"], t["plan_id"], t["checkpoint"]) != (
                TRACE_VERSION,
                seed,
                arm,
                results["plan_id"],
                results["models"][arm]["checkpoint"],
            ):
                raise ValueError(f"Wrong replay for {seed} {arm}")
            if (t["win"], t["floor"], t["status"]) != (
                archived["victory"],
                archived["floor"],
                archived["status"],
            ):
                raise ValueError(f"Archived outcome did not reproduce for {seed} {arm}")
            t["matches_steps"] = t["steps"] == archived["decisions"]
            traces[arm] = t
        if plan["test"][i] != seed:
            raise ValueError("Seed order changed")
        yield seed, traces


def first_difference(traces):
    for i, (a, b) in enumerate(zip(traces["original"]["frames"], traces["terminal"]["frames"])):
        if a["state"] != b["state"]:
            raise ValueError(
                f"Same action history produced different observations at {traces['original']['seed']} step {i}"
            )
        if a["action"] != b["action"]:
            return i
    raise ValueError("Discordant results have no divergent action")


def encounters(t):
    for boss in t["bosses"]:
        drinks = []
        for i in range(boss["step"], len(t["frames"])):
            f = t["frames"][i]
            if f["floor"] != boss["floor"] or not f["in_combat"]:
                break
            if f["choice"]["kind"] == "USE_POTION":
                drinks.append((i, f["choice"]["key"]))
        yield boss, drinks


def build_plan():
    jobs = []
    groups = []
    for seed, traces in paired_traces():
        first = first_difference(traces)
        shared = []
        original = {
            f["state"]: (i, f) for i, f in enumerate(traces["original"]["frames"]) if not f["in_combat"]
        }
        for i, f in enumerate(traces["terminal"]["frames"]):
            if f["in_combat"] or f["state"] not in original:
                continue
            old_i, g = original[f["state"]]
            if f["action"] != g["action"]:
                shared.append(dict(original=old_i, terminal=i))
        groups.append(
            dict(
                seed=seed,
                first=first,
                shared=shared,
                winner="terminal" if traces["terminal"]["win"] else "original",
            )
        )
        for arm, t in traces.items():
            frames = t["frames"]
            pool = {}

            def add(i, mode, force=None, potion=None):
                f = frames[i]
                j = dict(
                    seed=seed,
                    arm=arm,
                    at=i,
                    state=f["state"],
                    mode=mode,
                    act=f["act"],
                    floor=f["floor"],
                    prefix=[r["action"] for r in frames[:i]],
                )
                if force is not None:
                    j.update(
                        force=force["index"],
                        force_text=force["text"],
                        force_kind=force["kind"],
                        force_key=force["key"],
                    )
                if potion is not None:
                    j["potion"] = potion
                pool[i, mode] = j

            for i, f in enumerate(frames):
                alt = f.get("alternative")
                witness = next((point[other(arm)] for point in shared if point[arm] == i), None)
                if i == first or witness is not None:
                    witnessed = traces[other(arm)]["frames"][i if witness is None else witness]
                    alt = dict(index=witnessed["action"], **witnessed["choice"])
                if alt:
                    add(i, "keep", dict(index=f["action"], **f["choice"]))
                    add(i, "swap", alt)
            for boss, drinks in encounters(t):
                seen = set()
                for i, potion in drinks:
                    if potion in seen:
                        continue
                    seen.add(potion)
                    add(i, "keep", dict(index=frames[i]["action"], **frames[i]["choice"]))
                    add(i, "hold", potion=potion)
            jobs.extend(pool.values())
    data = dict(
        source=digest(DEFAULT_OUT / "results.json"), trace_version=TRACE_VERSION, groups=groups, jobs=jobs
    )
    atomic_json(STUDY / "interventions.json", data)
    print(
        f"{len(groups)} paired seeds. Interventions and controls: {dict(Counter(j['mode'] for j in jobs))}"
    )


def comparable_menus(trace):
    location = {}
    menus = defaultdict(list)
    for i, f in enumerate(trace["frames"]):
        if f["in_combat"]:
            continue
        act, screen = f["act"], f["screen"]
        kind = f["choice"]["kind"]
        if screen not in ("MAP", "CARD_REWARD", "CARD_SELECT", "REST_SITE", "SHOP") or kind in (
            "USE_POTION",
            "DISCARD_POTION",
        ):
            continue
        if screen == "MAP":
            if kind != "MAP_MOVE":
                continue
            options = [x for x in f["options"] if x.startswith("Go to ")]
        elif screen == "CARD_SELECT":
            # A discard prompt is distinct from discarding a held potion.
            options = f["options"]
        else:
            options = [x for x in f["options"] if not x.startswith(("Drink ", "Discard "))]
        key = (act, f["floor"], location.get(act, "Opening"), screen, tuple(sorted(options)))
        menus[key].append((i, f))
        if screen == "MAP":
            location[act] = f["choice"]["text"]
    return menus


def matched_plan():
    main = read_json(STUDY / "interventions.json")
    lookup = {(j["seed"], j["arm"], j["at"], j["mode"]): j for j in main["jobs"]}
    jobs, links = [], []
    for seed, traces in paired_traces():
        menus = {arm: comparable_menus(t) for arm, t in traces.items()}
        for key in sorted(menus["original"].keys() & menus["terminal"].keys()):
            if any(len(menus[a][key]) != 1 for a in POLICIES):
                continue
            points = {a: menus[a][key][0] for a in POLICIES}
            if points["original"][1]["choice"]["text"] == points["terminal"][1]["choice"]["text"]:
                continue
            if any(
                points[a][1]["options"].count(points[other(a)][1]["choice"]["text"]) != 1 for a in POLICIES
            ):
                continue
            for arm in POLICIES:
                i, f = points[arm]
                alt = points[other(arm)][1]["choice"]
                force = f["options"].index(alt["text"])
                k = (seed, arm, i)
                duplicate = lookup.get((*k, "swap"))
                mode = "swap" if duplicate and duplicate["force"] == force else "matched"
                links.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        step=i,
                        other_step=points[other(arm)][0],
                        mode=mode,
                        screen=f["screen"],
                    )
                )
                if mode == "swap":
                    continue
                j = dict(
                    seed=seed,
                    arm=arm,
                    at=i,
                    act=f["act"],
                    floor=f["floor"],
                    state=f["state"],
                    prefix=[x["action"] for x in traces[arm]["frames"][:i]],
                )
                if (*k, "keep") not in lookup:
                    jobs.append(
                        dict(
                            **j,
                            mode="keep",
                            force=f["action"],
                            force_text=f["choice"]["text"],
                            force_kind=f["choice"]["kind"],
                            force_key=f["choice"]["key"],
                        )
                    )
                jobs.append(
                    dict(
                        **j,
                        mode="matched",
                        force=force,
                        force_text=alt["text"],
                        force_kind=alt["kind"],
                        force_key=alt["key"],
                    )
                )
    atomic_json(STUDY / "matched-choices.json", dict(source=main["source"], links=links, jobs=jobs))
    print(f"{len(links) // 2} matched menus, {len(jobs)} additional control and alternative runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "matched", "report"])
    args = parser.parse_args()
    if args.stage == "plan":
        build_plan()
    elif args.stage == "matched":
        matched_plan()
    else:
        from decision_report import report

        report()


if __name__ == "__main__":
    main()
