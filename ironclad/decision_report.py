"""Summarize decision swaps, boss inventories and potion-withholding experiments."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import shutil
import statistics

from decision_replays import (
    DEFAULT_OUT,
    POLICIES,
    ROOT,
    STUDY,
    Names,
    atomic_json,
    branch_path,
    digest,
    other,
    read_json,
)
from decision_review import category, encounters, paired_traces


def boss_info(t, names):
    bosses = []
    for boss, ds in encounters(t):
        pl = boss["player"]
        cards = []
        for c in pl.get("deck", []):
            name = names.title(c["id"])
            up = c.get("current_upgrade_level", 0)
            if up:
                name += "+" if up == 1 else f"+{up}"
            enchant = c.get("enchantment")
            if isinstance(enchant, dict) and enchant.get("id"):
                name += " [" + names.title(enchant["id"]) + "]"
            cards.append(name)
        counts = dict(Counter(cards).most_common())
        bosses.append(
            dict(
                step=boss["step"],
                floor=boss["floor"],
                encounter=names.title("ENCOUNTER." + boss["encounter"]),
                hp=boss["hp"],
                max_hp=boss["max_hp"],
                cards=counts,
                deck_size=len(cards),
                upgrades=boss["upgrades"],
                potions=[names.title(p) for p in boss["held"]],
                drinks=[names.title(p) for _, p in ds],
                relics=[names.title(v["id"]) for v in pl.get("relics", [])],
                route=[
                    f["choice"]["text"]
                    for f in t["frames"][: boss["step"]]
                    if f["choice"]["kind"] == "MAP_MOVE"
                ],
                elites=sum(room["room"] == "Elite" and room["step"] < boss["step"] for room in t["rooms"]),
            )
        )
    return bosses


def summarize_test(job, base, control, branch, names):
    f = base["frames"][job["at"]]
    keep_ok = (control["status"], control["win"], control["floor"]) == (
        base["status"],
        base["win"],
        base["floor"],
    )
    valid = keep_ok and branch["status"] == "complete" and (job["mode"] != "hold" or branch["masked"] > 0)
    alt = (
        {"kind": job["force_kind"], "key": job["force_key"], "text": job["force_text"]}
        if job["mode"] != "hold"
        else {
            "kind": "HOLD",
            "key": job["potion"],
            "text": "Withhold " + names.title(job["potion"]) + " throughout this boss",
        }
    )
    typ = "Boss potion use" if job["mode"] == "hold" else category(f, alt)
    if typ == "Combat" and alt["text"] == f["choice"]["text"]:
        typ = "Same-label combat choice"
    return dict(
        arm=job["arm"],
        step=job["at"],
        act=f["act"],
        floor=f["floor"],
        mode=job["mode"],
        category=typ,
        actual=f["choice"]["text"],
        alternative=alt["text"],
        state=f["state"],
        potion=job.get("potion"),
        control_win=control["win"],
        control_floor=control["floor"],
        control_steps_match=control["steps"] == base["steps"],
        branch_win=branch["win"],
        branch_floor=branch["floor"],
        masked=branch["masked"],
        valid=valid,
        flip=bool(valid and branch["win"] != control["win"]),
    )


def group_counts(cases):
    by_type = defaultdict(list)
    for case in cases:
        for test in case["tests"]:
            by_type[test["category"]].append((case["seed"], case["winner"], test))
    out = {}
    for typ, joined in sorted(by_type.items()):
        valid = [x for x in joined if x[2]["valid"]]
        flipped = [x for x in valid if x[2]["flip"]]
        out[typ] = dict(
            tests=len(joined),
            valid=len(valid),
            flips=len(flipped),
            tested_seeds=len({s for s, _, _ in valid}),
            gain_seeds=len({s for s, w, _ in flipped if w == "terminal"}),
            loss_seeds=len({s for s, w, _ in flipped if w == "original"}),
        )
    return out


def boss_pairs(cases, position):
    pairs = [
        (c["bosses"][c["winner"]][position], c["bosses"][other(c["winner"])][position])
        for c in cases
        if min(map(len, c["bosses"].values())) > position
    ]
    out = dict(
        both=len(pairs),
        same_encounter=sum(win["encounter"] == loss["encounter"] for win, loss in pairs),
        same_deck=sum(win["cards"] == loss["cards"] for win, loss in pairs),
        same_route=sum(win["route"] == loss["route"] for win, loss in pairs),
        same_potions=sum(Counter(win["potions"]) == Counter(loss["potions"]) for win, loss in pairs),
    )
    for name, func in dict(
        hp=lambda b: b["hp"],
        potions=lambda b: len(b["potions"]),
        cards=lambda b: b["deck_size"],
        upgrades=lambda b: b["upgrades"],
        elites=lambda b: b["elites"],
    ).items():
        diffs = [func(win) - func(loss) for win, loss in pairs]
        out[name] = dict(
            higher=sum(d > 0 for d in diffs),
            equal=diffs.count(0),
            lower=sum(d < 0 for d in diffs),
            median_difference=statistics.median(diffs) if diffs else None,
        )
    return out


def write_javascript(path, name, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        "window." + name + "=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def first_test(case, arm):
    if not case["shared"]:
        return None
    i = case["shared"][0][arm]
    return next(t for t in case["tests"] if t["arm"] == arm and t["step"] == i and t["mode"] == "swap")


def first_result(case):
    winner = first_test(case, case["winner"])
    loser = first_test(case, other(case["winner"]))
    if not winner or not loser or not winner["valid"] or not loser["valid"]:
        return "Unverified pair"
    if winner["flip"] and loser["flip"]:
        return "Reversed both"
    if winner["flip"]:
        return "Reversed winner only"
    if loser["flip"]:
        return "Rescued loser only"
    return "Same outcomes"


def write_findings(summary, cases):
    t = summary
    first = t["first_shared_control_results"]
    both = first.get("Reversed both", 0)
    one = first.get("Reversed winner only", 0) + first.get("Rescued loser only", 0)
    verified = len(cases) - first.get("Unverified pair", 0)
    lines = [
        "# Ironclad decision replay study",
        "",
        "Both policies replayed all 58 seeds on Ascension 10 in game v0.111.1. All 116 recorded winners and ending floors reproduced. "
        f"The exact number of actions reproduced on {t['exact_steps']} runs. [Open the paired replay player](index.html)",
        "",
        "Every alternative run starts from the same game seed and recorded action history as its control. The engine verifies the observation, ordered legal actions and private feature arrays at the decision. Two process-wide diagnostic counters are excluded from the check. After the intervention the same checkpoint plays greedily. "
        f"The original action reproduced the factual winner and ending floor in {t['outcome_controls_matched']} of {t['controls']} control runs. An outcome change is counted only when its control reproduced and both branches finished normally.",
        "",
        f"Switching the first shared strategic disagreement reversed at least one outcome on {both + one} of the {verified} seeds with verified controls on both sides. On {both} seeds, the winner lost and the loser won after switching. The other {one} reversals depended on which policy continued the run.",
        "",
        "The study tests strategic disagreements on either policy's path, the first differing action, and each distinct potion type actually used in each Act 3 boss by each policy. "
        f"It also compares choices at {t['matched_menus']} unique matching route, card, shop or rest menus. These menus share an act, floor, previous map node and legal alternatives. Each crossover holds that policy's own state fixed, including its resources. Potion tests withhold one type from its first drink until that encounter ends. Later bosses can still use it.",
        "",
        "## What changed the outcome",
        "",
        "| Decision type | Tested seeds | Seeds where a switch mattered among the 35 gains | Among the 23 losses | Verified changes / tested branches |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in sorted(t["types"].items(), key=lambda x: -(x[1]["gain_seeds"] + x[1]["loss_seeds"])):
        lines.append(
            f"| {name} | {row['tested_seeds']} | {row['gain_seeds']} | {row['loss_seeds']} | {row['flips']}/{row['valid']} |"
        )
    lines += [
        "",
        "A seed can appear under several choices. Each branch changes one decision or one potion rule. Deck composition, future offers, encounter draws and later actions can all change as a consequence. Counts describe these 58 opposite-outcome seeds.",
        "",
        "## Boss entry",
        "",
        "| Same-seed comparison | Both entered | Winner had more / equal / less HP | Median HP difference | Identical card loadouts | Identical potion inventories | Identical routes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n, b in [("First Act 3 boss", t["first_boss"]), ("Second Act 3 boss", t["second_boss"])]:
        hp = b["hp"]
        lines.append(
            f"| {n} | {b['both']} | {hp['higher']} / {hp['equal']} / {hp['lower']} | {hp['median_difference']:+g} | {b['same_deck']} | {b['same_potions']} | {b['same_route']} |"
        )
    lines += [
        "",
        "HP and inventory are recorded at the first playable state in each boss. Deck comparisons count card copies, upgrades and named enchantments. Boss-entry comparisons require both branches to reach that encounter.",
        "",
        "## Potion tests in the Act 3 bosses",
        "",
        "| Potion | Winning uses tested | Withholding caused a loss | Losing uses tested | Withholding caused a win |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for p, r in sorted(t["potion_holds"].items(), key=lambda x: -x[1]["lost_when_withheld"]):
        lines.append(
            f"| {p} | {r['winning_uses']} | {r['lost_when_withheld']} | {r['losing_uses']} | {r['won_when_withheld']} |"
        )
    checks = STUDY / "example-check"
    if (checks / "interventions.json").is_file():
        chosen = read_json(checks / "interventions.json")["jobs"]
        reproduced = 0
        for j in chosen:
            baseline = branch_path(j)
            copy = checks / "branches" / baseline.name
            if copy.is_file():
                a, b = read_json(baseline), read_json(copy)
                reproduced += all(a[k] == b[k] for k in ("status", "win", "floor", "steps"))
        lines += [
            "",
            "## Examples replayed a second time",
            "",
            f"On fresh engine processes, {reproduced} of {len(chosen)} illustrative control and alternative runs reproduced their outcome, ending floor and action count.",
            "",
        ]
        for c in cases:
            seed = c["seed"]
            if any(j["seed"] == seed for j in chosen):
                w = first_test(c, c["winner"])
                policy = "Win-only" if c["winner"] == "terminal" else "Original"
                lines.append(
                    f"- {policy} won on **{seed}**. At floor {w['floor']} the winning choice was **{w['actual']}** and its alternative was **{w['alternative']}**. [Open this pair](index.html#{seed})"
                )
    lines += [
        "",
        "## First shared strategic choice on every seed",
        "",
        "The final column reports what happened when each policy took the other option once, then resumed its own play. The replay player also lists downstream tests.",
        "",
        "| Seed | Winning policy | Act / floor | Original choice | Win-only choice | Switch outcome |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in cases:
        a, b = first_test(c, "original"), first_test(c, "terminal")
        s = c["seed"]
        winner = "Win-only" if c["winner"] == "terminal" else "Original"
        if a and b:
            lines.append(
                f"| [{s}](index.html#{s}) | {winner} | {a['act']} / {a['floor']} | {a['actual']} | {b['actual']} | {first_result(c)} |"
            )
    (STUDY / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report():
    study = read_json(STUDY / "interventions.json")
    matched = read_json(STUDY / "matched-choices.json")
    if study["source"] != digest(DEFAULT_OUT / "results.json") or matched["source"] != study["source"]:
        raise ValueError("Archived evaluation changed")
    plan = read_json(DEFAULT_OUT / "plan.json")
    names = Names(ROOT / plan["game_dir"])
    groups = {g["seed"]: g for g in study["groups"]}
    jobs = defaultdict(list)
    all_jobs = study["jobs"] + matched["jobs"]
    menu_links = {(r["seed"], r["arm"], r["step"], r["mode"]): r for r in matched["links"]}
    for j in all_jobs:
        jobs[j["seed"]].append(j)
    cases = []
    controls_matched = 0
    shared_types = Counter()
    for seed, traces in paired_traces():
        group = groups[seed]
        results = {}
        for j in jobs[seed]:
            result = read_json(branch_path(j))
            t = traces[j["arm"]]
            if (
                result["seed"],
                result["arm"],
                result["mode"],
                result["at"],
                result["verified_state"],
                result["plan_id"],
                result["checkpoint"],
            ) != (
                seed,
                j["arm"],
                j["mode"],
                j["at"],
                t["frames"][j["at"]]["state"],
                t["plan_id"],
                t["checkpoint"],
            ):
                raise ValueError("Mismatched branch result")
            results[j["arm"], j["at"], j["mode"]] = result
            if j["mode"] == "keep":
                controls_matched += (result["status"], result["win"], result["floor"]) == (
                    t["status"],
                    t["win"],
                    t["floor"],
                )
        if group["shared"]:
            first = group["shared"][0]
            a = traces["original"]["frames"][first["original"]]
            b = traces["terminal"]["frames"][first["terminal"]]
            shared_types[category(a, b["choice"])] += 1
        tests = [
            summarize_test(
                j,
                traces[j["arm"]],
                results[j["arm"], j["at"], "keep"],
                results[j["arm"], j["at"], j["mode"]],
                names,
            )
            for j in jobs[seed]
            if j["mode"] != "keep"
        ]
        for test in tests:
            link = menu_links.get((seed, test["arm"], test["step"], test["mode"]))
            if link:
                test["matched_other_step"] = link["other_step"]
        bosses = {arm: boss_info(t, names) for arm, t in traces.items()}
        case = dict(
            **group,
            bosses=bosses,
            tests=tests,
            outcomes={
                arm: {k: t[k] for k in ("win", "floor", "steps", "matches_steps")}
                for arm, t in traces.items()
            },
        )
        cases.append(case)
        playdata = {}
        for arm, t in traces.items():
            # Parallel columns keep all action-level replay frames compact on disk.
            frames = []
            for f in t["frames"]:
                frames.append(
                    [
                        f["floor"],
                        f["act"],
                        f["hp"],
                        f["max_hp"],
                        f["gold"],
                        f["screen"],
                        f["choice"]["text"],
                        [names.title(p) for p in f["held"]],
                        f.get("turn"),
                        f.get("energy"),
                        f.get("enemies", []),
                        f.get("hand", []),
                        f.get("options", []),
                        f.get("alternative", {}).get("text", ""),
                    ]
                )
            playdata[arm] = frames
        write_javascript(STUDY / "data" / f"{seed}.js", "ironcladReplay", dict(case=case, frames=playdata))
    types = group_counts(cases)
    summary = dict(
        seeds=len(cases),
        wins=sum(c["winner"] == "terminal" for c in cases),
        losses=sum(c["winner"] == "original" for c in cases),
        exact_steps=sum(x["matches_steps"] for c in cases for x in c["outcomes"].values()),
        controls=sum(j["mode"] == "keep" for j in all_jobs),
        matched_menus=len(matched["links"]) // 2,
        outcome_controls_matched=controls_matched,
        types=types,
        first_boss=boss_pairs(cases, 0),
        second_boss=boss_pairs(cases, 1),
    )
    summary["direct_choices"] = group_counts(
        [dict(c, tests=[t for t in c["tests"] if t["mode"] == "swap"]) for c in cases]
    )
    summary["matched_choices"] = group_counts(
        [dict(c, tests=[t for t in c["tests"] if "matched_other_step" in t]) for c in cases]
    )
    summary["first_shared_strategy"] = dict(shared_types)
    summary["by_direction"] = {}
    summary["first_shared_control_results"] = dict(Counter(first_result(c) for c in cases))
    for winner in POLICIES:
        cohort = [c for c in cases if c["winner"] == winner]
        summary["by_direction"][winner] = dict(
            n=len(cohort),
            both_first=sum(len(c["bosses"][other(winner)]) >= 1 for c in cohort),
            both_second=sum(len(c["bosses"][other(winner)]) >= 2 for c in cohort),
            strategic_flip_seeds=sum(
                any(
                    x["flip"]
                    and x["mode"] == "swap"
                    and x["category"] not in ("Combat", "Same-label combat choice")
                    for x in c["tests"]
                )
                for c in cohort
            ),
        )
    summary["potion_holds"] = {}
    potions = defaultdict(list)
    for c in cases:
        for t in c["tests"]:
            if t["mode"] == "hold" and t["valid"]:
                potions[names.title(t["potion"])].append(t)
    for pot, rows in sorted(potions.items()):
        summary["potion_holds"][pot] = dict(
            winning_uses=sum(t["control_win"] for t in rows),
            lost_when_withheld=sum(t["control_win"] and t["flip"] for t in rows),
            losing_uses=sum(not t["control_win"] for t in rows),
            won_when_withheld=sum(not t["control_win"] and t["flip"] for t in rows),
        )
    atomic_json(STUDY / "analysis.json", dict(summary=summary, cases=cases))
    write_findings(summary, cases)
    write_javascript(
        STUDY / "manifest.js", "ironcladSeeds", [{"seed": c["seed"], "winner": c["winner"]} for c in cases]
    )
    shutil.copyfile(ROOT / "ironclad/decision_replay.html", STUDY / "index.html")
    print(json.dumps(summary, indent=2))
