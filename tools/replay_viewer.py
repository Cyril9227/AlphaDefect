"""Builds the replay player: pulls evaluation replays (won games) from the rented machine running the main line (main in lines.json, default A) and generates a local web page with the Chinese name table.

  python3 tools/replay_viewer.py              # pull and build: 回放/ under the Windows directory (open index.html) and replay/ in the dashboard's public copy
  python3 tools/replay_viewer.py --no-pull --src DIR --out DIR

Names and descriptions come from the Chinese localization of the local game files, art from the local game pack (neither is committed). The copy in the dashboard's public mirror is pushed with the dashboard
to the remote server (unlisted link, for viewing on a phone).
The page works offline: replay data is written as .js files loaded with <script>, so opening the file in a browser is enough.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOME = Path.home()
_local_game = REPO / ".local" / "game-v0.111.1"
_game_dir = Path(os.environ.get("STS2_GAME_DIR") or (
    _local_game if _local_game.is_dir() else HOME / ".local/share/sls2/game/v0.111.0"
))
LOC = _game_dir / "res/localization"
LOCAL = HOME / ".local/share/sls2/runs/remote/replays"
OUT = Path("/mnt/c/主存储文件/脚本开发/sls2/回放")
PUBLIC = HOME / ".local/share/sls2/runs/remote/public/replay"     # dashboard public-copy subpage, pushed to the server by tools/remote/publish_replay.sh
KEEP = 300      # how many of the latest games the player keeps
PULL_N = 2 * KEEP   # pull only this many latest games per machine and replay directory (pull_recent)


def load_loc(lang: str) -> dict[str, dict]:
    d = LOC / lang
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*.json")} if d.exists() else {}


def clean(text: str | None) -> str:
    """Strip rich-text markup ([gold]...[/gold] etc.); variable placeholders and conditional text are kept for the player to substitute with the game's format syntax."""
    if not text:
        return ""
    return re.sub(r"\[/?[a-zA-Z_]+[^\]]*\]", "", text).strip()


def names(vocab: list[str]) -> list[list]:
    """Vocab index -> [name, description, tags, values]. Falls back to English when there is no Chinese, then to the key itself.
    Tags: "type|rarity" for cards (Attack, Skill, Power, Curse, Status...), Buff / Debuff for powers; values are the card's base values (description placeholders);
    then the key name and the card's base cost (-1 for X cost)."""
    zh, en = load_loc("zhs"), load_loc("eng")
    cat_doc = json.loads((REPO / "engine/catalog/v0.111.0/catalog.json").read_text(encoding="utf-8"))
    ents = {e["key"]: e for e in cat_doc["entities"]}

    def get(table: str, key: str) -> str | None:
        return zh.get(table, {}).get(key) or en.get(table, {}).get(key)

    out = []
    for k in vocab:
        name, desc = None, None
        if "." in k and ":" not in k:
            cat, entry = k.split(".", 1)
            table = {"CARD": "cards", "RELIC": "relics", "POTION": "potions", "POWER": "powers", "ORB": "orbs", "ENCHANTMENT": "enchantments",
                     "AFFLICTION": "afflictions", "ENCOUNTER": "encounters", "CHARACTER": "characters"}.get(cat)
            if cat == "MONSTER":
                # segmented monsters (DECIMILLIPEDE_SEGMENT_FRONT etc.) share one name
                name = get("monsters", f"{entry}.name") or get("monsters", f"{re.sub(r'_(FRONT|BACK|MIDDLE|LEFT|RIGHT)$', '', entry)}.name")
            elif cat == "EVENT":
                name = get("events", f"{entry}.title") or get("ancients", f"{entry}.title")
            elif table:
                name = get(table, f"{entry}.title") or get(table, f"{entry}.name")
                # a power's smartDescription has an amount placeholder ({Amount}); description is the version without it
                desc = (get(table, f"{entry}.smartDescription") if cat == "POWER" else None) or get(table, f"{entry}.description")
                if cat == "POWER" and not name:
                    # temporary powers attached to cards, potions and relics (ANTICIPATE_POWER, FLEX_POTION_POWER, HYPERBEAM_FOCUS_DOWN_POWER etc.) have no name of their own;
                    # use the source's name: strip trailing segments one at a time and look again
                    parts = entry.removesuffix("_POWER").split("_")
                    for n in range(len(parts), 0, -1):
                        base = "_".join(parts[:n])
                        src = next((t for t in ("cards", "potions", "relics") if get(t, f"{base}.title")), None)
                        if src:
                            name = get(src, f"{base}.title"); desc = desc or get(src, f"{base}.description")
                            break
        elif k.startswith("MOVE:"):
            mon, mv = k[5:].split(".", 1)
            mon = re.sub(r"_(FRONT|BACK|MIDDLE|LEFT|RIGHT)$", "", mon)
            moves = zh.get("monsters", {})
            base = re.sub(r"_?\d+$", "", mv.removesuffix("_MOVE").replace("_MOVE_", "_"))
            name = get("monsters", f"{mon}.moves.{mv.removesuffix('_MOVE')}.title") or get("monsters", f"{mon}.moves.{base}.title")
            if not name:   # when the state machine's move ID does not match the localization key (SWING_1 vs BIG_SWING), take the move whose name contains it
                cand = [key for key in moves if key.startswith(f"{mon}.moves.") and key.endswith(".title")
                        and (base in key or key.split(".")[2] in base)]
                name = moves[cand[0]] if cand else {"STUN": "眩晕", "NOTHING": "无行动"}.get(base, base.replace("_", " ").title())
        elif k.startswith("EVENTOPT:"):
            key = k[9:]
            name = get("events", f"{key}.title") or get("ancients", f"{key}.title")
            desc = get("events", f"{key}.description") or get("ancients", f"{key}.description")
            ev = key.split(".")[0]
            evname = get("events", f"{ev}.title") or get("ancients", f"{ev}.title")
            if evname and name:
                name = f"{evname} · {name}"
        elif k.startswith("REST:"):
            name = get("rest_site_ui", f"OPTION_{k[5:]}.name")
            desc = get("rest_site_ui", f"OPTION_{k[5:]}.description")
        elif k.startswith("ALT:"):
            name = get("card_reward_ui", f"OPTION_{k[4:]}.name")
        elif k.startswith("INTENT:"):
            name = get("intents", re.sub(r"(?<!^)(?=[A-Z])", "_", k[7:]).upper() + ".title") or {"Hidden": "未知", "StatusCard": "塞状态牌"}.get(k[7:])
        elif k.startswith("REWARD:"):
            name = {"GoldReward": "金币", "CardReward": "卡牌奖励", "PotionReward": "药水", "RelicReward": "遗物", "SpecialCardReward": "特殊卡牌奖励",
                    "CardRemovalReward": "删牌", "LinkedRewardSet": "成组奖励"}.get(k[7:], k[7:])
        elif k.startswith("MAPNODE:"):
            name = {"Monster": "普通战斗", "Elite": "精英", "Boss": "Boss", "RestSite": "休息处", "Shop": "商店", "Treasure": "宝箱",
                    "Unknown": "问号", "Ancient": "古神", "Unassigned": "未定"}.get(k[8:], k[8:])
        elif k.startswith("SHOP:"):
            name = "删牌服务"
        e = ents.get(k, {})
        tag = f"{e.get('type', '')}|{e.get('rarity', '')}" if k.startswith("CARD.") else e.get("type", "")
        cost = (-1 if e.get("cost_x") else e.get("cost")) if k.startswith("CARD.") else None
        out.append([clean(name) or k, clean(desc), tag, e.get("vars") or {}, k, cost])
    return out


def main_remote() -> tuple[str, str, str]:
    """Rented machine running the main line (main in ~/.local/share/sls2/runs/remote/lines.json, a if the file is missing; hosts registered in tools/remote/hosts.json).
    Returns (ssh command for rsync -e, user@host, remote run directory). Raises RuntimeError if the host has no address yet (pending)."""
    hosts = json.loads((REPO / "tools/remote/hosts.json").read_text(encoding="utf-8"))["hosts"]
    try:
        name = json.loads((HOME / ".local/share/sls2/runs/remote/lines.json").read_text(encoding="utf-8"))["main"]["host"]
    except (OSError, ValueError, KeyError, TypeError):
        name = "a"
    h = hosts[name]
    if h.get("pending") or h.get("ssh_host") in (None, "", "待填"):
        raise RuntimeError(f"No address is registered for the main host {name}")
    key = os.path.expanduser(h.get("key") or "")
    ssh = f"ssh -p {h['port']}" + (f" -i {key} -o IdentitiesOnly=yes" if key else "") + " -o ConnectTimeout=30 -o ServerAliveInterval=30"
    return ssh, f"{h['user']}@{h['ssh_host']}", h["run_dir"]


def pull_recent(ssh: str, addr: str, rdir: str, n: int = PULL_N) -> subprocess.CompletedProcess:
    """Pull only the latest n replays from a remote directory, to save transfer: a full-directory rsync listed hundreds of thousands of files
    and downloaded GBs a day, while the player only uses the latest KEEP games. List the newest n file names remotely by mtime, then pull only those with --files-from."""
    ls = subprocess.run(ssh.split() + [addr, f"cd {rdir} 2>/dev/null && ls -t | grep '\\.jsonl\\.gz$' | head -{n}"],
                        capture_output=True, text=True, timeout=120)
    names = [x for x in ls.stdout.splitlines() if x.endswith(".jsonl.gz") and "/" not in x]
    if not names:
        return subprocess.CompletedProcess(ls.args, 0 if ls.returncode in (0, 1) else ls.returncode, "", ls.stderr)
    lst = LOCAL / ".pull_list.tmp"
    lst.write_text("\n".join(names) + "\n", encoding="utf-8")
    return subprocess.run(["rsync", "-az", f"--files-from={lst}", "-e", ssh, f"{addr}:{rdir}/", f"{LOCAL}/"],
                          capture_output=True, text=True, timeout=600)


def pull() -> None:
    if not (REPO / "tools/remote/hosts.json").exists():
        print("Replay download skipped: no remote hosts are configured (use --no-pull for local replays)")
        return
    LOCAL.mkdir(parents=True, exist_ok=True)
    try:
        ssh, addr, run = main_remote()
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        print("Replay download skipped:", e)
        return
    r = pull_recent(ssh, addr, f"{run}/replays")
    if r.returncode not in (0, 23):
        print("Replay download failed:", r.stderr.strip()[:300])
    # Standard evaluation runs on the helper collection machine (tools/remote/remote_eval.py); won replays are in its defect-eval/replays/
    hosts = json.loads((REPO / "tools/remote/hosts.json").read_text(encoding="utf-8"))["hosts"]
    for h in hosts.values():
        if h.get("pending") or h.get("ssh_host") in (None, "", "待填"):
            continue
        key = os.path.expanduser(h.get("key") or "")
        hs = f"ssh -p {h['port']}" + (f" -i {key} -o IdentitiesOnly=yes" if key else "") + " -o ConnectTimeout=30 -o ServerAliveInterval=30"
        pull_recent(hs, f"{h['user']}@{h['ssh_host']}", ".local/share/sls2/runs/defect-eval/replays")


def write_if_changed(p: Path, text: str) -> None:
    """Skip the write when content is unchanged (the publish script decides what to push by mtime)."""
    if not p.exists() or p.read_text(encoding="utf-8") != text:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(p)


def build(src: Path, out: Path, home: str, keep: int = KEEP) -> None:
    """Build the player: the latest keep games (by time), deleting other data files; home is the page's "back to dashboard" link."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    vocab = (REPO / "engine/catalog/vocab.txt").read_text(encoding="utf-8").split("\n")
    nm = names(vocab)
    enc = {k.split(".", 1)[1]: nm[i][0] for i, k in enumerate(vocab) if k.startswith("ENCOUNTER.")}
    write_if_changed(out / "names.js", "window.NAMES=" + json.dumps(nm, ensure_ascii=False, separators=(",", ":")) + ";\nwindow.ENC="
                     + json.dumps(enc, ensure_ascii=False) + ";\n")
    heads = []
    for p in src.glob("*.jsonl.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            head = json.loads(f.readline())
        heads.append((head.get("time") or 0, p, head))
    heads.sort(key=lambda x: -x[0])
    manifest = []
    for _, p, head in heads[:keep]:
        rid = p.name.removesuffix(".jsonl.gz")
        target = out / "data" / f"{rid}.js"
        if not target.exists() or target.stat().st_mtime < p.stat().st_mtime:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                lines = f.read().splitlines()
            target.write_text(f"window.REPLAY_LOADED({json.dumps(rid)},{lines[0]},[{','.join(lines[1:])}]);\n", encoding="utf-8")
        manifest.append({"id": rid, **{k: head.get(k) for k in ("version", "seed", "time", "win", "floor", "act", "steps")}})
    ids = {m["id"] for m in manifest}
    for f in (out / "data").glob("*.js"):
        if f.stem not in ids:
            f.unlink()
    write_if_changed(out / "replays.js", "window.REPLAYS=" + json.dumps(manifest, ensure_ascii=False) + ";\nwindow.HOME_URL=" + json.dumps(home) + ";\n")
    page = (REPO / "tools/replay_player.html").read_text(encoding="utf-8")
    write_if_changed(out / "index.html", page)
    # game art (taken from the local game pack, existing files skipped; needs Pillow in the venv)
    r = subprocess.run([sys.executable, "-X", "utf8", str(REPO / "tools/replay_assets.py"), str(out)], capture_output=True, text=True, encoding="utf-8")
    print(r.stdout.strip() or r.stderr.strip()[-300:])
    print(f"Wrote {len(manifest)} replays to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pull", action="store_true")
    ap.add_argument("--src", default=str(LOCAL))
    ap.add_argument("--out", help="build only into this directory (default: both 回放/ on the Windows side and replay/ in the dashboard public copy)")
    a = ap.parse_args()
    if not a.no_pull:
        pull()
    if a.out:
        build(Path(a.src), Path(a.out), "../训练看板.html")
    else:
        build(Path(a.src), OUT, "../训练看板.html")
        build(Path(a.src), PUBLIC, "../")     # on the server the dashboard is at the site root (/), which only accepts / and not /index.html
