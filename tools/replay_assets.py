"""Game art for the replay player: pulls card portraits, relics, powers, potions, intents, map nodes and top-bar icons from the locally installed game pack (.pck),
downscales them and saves WebP files under the player's assets/ directory (not committed). Existing files are skipped.

  .venv/bin/python tools/replay_assets.py <out_dir>        # normally called by replay_viewer.py

A Godot texture (.ctex, not GPU-compressed) embeds a WebP or PNG directly; atlas sprites are cropped using the region in the .tres.
"""
from __future__ import annotations

import io
import os
import re
import struct
import sys
from pathlib import Path

from PIL import Image

if os.name == "nt":
    _default_pck = (Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
                    / "Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.pck")
else:
    _default_pck = Path("/mnt/c/Program Files (x86)/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.pck")
PCK = Path(os.environ.get("STS2_PCK") or _default_pck)


class Pck:
    def __init__(self, path: Path = PCK):
        self.f = open(path, "rb")
        magic, fmt, *_ , flags = struct.unpack("<4s5I", self.f.read(24))
        if magic != b"GDPC":
            raise ValueError("Not a PCK file")
        base = struct.unpack("<Q", self.f.read(8))[0]
        if fmt >= 3:
            d = struct.unpack("<Q", self.f.read(8))[0]
        else:
            self.f.read(64); d = self.f.tell()
        rel = base if flags & 2 else 0
        self.f.seek(d)
        self.files: dict[str, tuple[int, int]] = {}
        for _ in range(struct.unpack("<I", self.f.read(4))[0]):
            n = struct.unpack("<I", self.f.read(4))[0]
            p = self.f.read(n).rstrip(b"\0").decode("utf-8").removeprefix("res://")
            off, size = struct.unpack("<QQ", self.f.read(16)); self.f.read(20)
            self.files[p] = (off + rel, size)
        self._img: dict[str, Image.Image] = {}

    def read(self, p: str) -> bytes:
        off, size = self.files[p]
        self.f.seek(off)
        return self.f.read(size)

    def image(self, png: str) -> Image.Image:
        """.png at a res path (find the imported .ctex via .import) -> image."""
        if png not in self._img:
            imp = self.read(png + ".import").decode("utf-8")
            ctex = re.search(r'path(?:\.bptc|\.s3tc)?="res://([^"]+\.ctex)"', imp).group(1)
            data = self.read(ctex)
            w, h = struct.unpack("<II", data[8:16])
            data_format, fmt = struct.unpack("<I", data[36:40])[0], struct.unpack("<I", data[48:52])[0]
            bcn = {17: 1, 18: 2, 19: 3, 22: 7}.get(fmt) if data_format == 0 else None
            if bcn:   # GPU-compressed (atlas): decode 4x4 blocks, pad width/height to a multiple of 4, then crop back
                pw, ph = (w + 3) // 4 * 4, (h + 3) // 4 * 4
                self._img[png] = Image.frombytes("RGBA", (pw, ph), data[52:], "bcn", bcn).crop((0, 0, w, h))
            else:     # not GPU-compressed: the file embeds a WebP or PNG directly
                k = min(i for i in (data.find(b"RIFF"), data.find(b"\x89PNG")) if i >= 0)
                self._img[png] = Image.open(io.BytesIO(data[k:])).convert("RGBA")
        return self._img[png]

    def sprite(self, tres: str) -> Image.Image:
        """Atlas sprite (AtlasTexture .tres) -> cropped image."""
        t = self.read(tres).decode("utf-8")
        atlas = re.search(r'path="res://([^"]+)"', t).group(1)
        x, y, w, h = (float(v) for v in re.search(r"region = Rect2\(([^)]+)\)", t).group(1).split(","))
        return self.image(atlas).crop((int(x), int(y), int(x + w), int(y + h)))


def save(img: Image.Image, out: Path, width: int | None = None, quality: int = 78) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if width and img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    img.save(out, "WEBP", quality=quality, method=6)


def build(out: Path, vocab: list[str]) -> int:
    pck = Pck()
    files = pck.files
    n = 0

    def put(dest: Path, make, width=None):
        nonlocal n
        if dest.exists():
            return
        try:
            save(make(), dest, width)
            n += 1
        except Exception:
            pass

    portraits = {}
    for p in files:
        # Since v0.113.0 the new Fool character's portraits live under card_portraits/fool/beta/ (one level deeper, BPTC-compressed, decoded by Pck.image)
        m = re.match(r"images/packed/card_portraits/((?:[a-z_]+/)+)([a-z0-9_]+)\.png\.import$", p)
        if m:
            portraits.setdefault(m.group(2), p.removesuffix(".import"))
    # Relic, power and potion images outside the atlas (relics new in v0.113.0 exist only as images/relics/<name>.png or images/relics/beta/<name>.png)
    loose = {}
    for p in files:
        m = re.match(r"images/(relics|powers|potions)/(?:beta/)?([a-z0-9_]+)\.png\.import$", p)
        if m:
            loose.setdefault((m.group(1), m.group(2)), p.removesuffix(".import"))
    for key in vocab:
        if "." not in key or ":" in key:
            continue
        cat, entry = key.split(".", 1)
        low = entry.lower()
        if cat == "CARD" and low in portraits:
            put(out / "cards" / f"{entry}.webp", lambda: pck.image(portraits[low]), 240)
        elif cat in ("RELIC", "POWER", "POTION"):
            tres = f"images/atlases/{cat.lower()}_atlas.sprites/{low}.tres"
            if tres in files:
                put(out / cat.lower() / f"{entry}.webp", lambda: pck.sprite(tres), 96)
            elif (cat.lower() + "s", low) in loose:
                put(out / cat.lower() / f"{entry}.webp", lambda: pck.image(loose[(cat.lower() + "s", low)]), 96)
    for p in files:   # intents (first frame of each type and the overall icon), map nodes, boss icons, top bar, energy
        m = re.match(r"images/packed/intents/(intent_[a-z_]+|attack/intent_attack_\d)\.png\.import$", p)
        if m:
            put(out / "intents" / f"{m.group(1).split('/')[-1]}.webp", lambda: pck.image(p.removesuffix(".import")), 96)
        m = re.match(r"images/atlases/ui_atlas\.sprites/(map/icons/map_[a-z_]+|map/placeholder/[a-z_]+|top_bar/top_bar_[a-z]+|card/energy_defect)\.tres$", p)
        if m:
            put(out / "ui" / f"{m.group(1).split('/')[-1]}.webp", lambda: pck.sprite(p), 96)
        # Boss icons: use the run_history set (all 12 bosses, consistent style). The map placeholder icons (map/placeholder) cover only 8;
        # the map nodes of three bosses are skeletal animations with no static image
        m = re.match(r"images/ui/run_history/([a-z_]+_boss)\.png\.import$", p)
        if m:
            put(out / "ui" / f"{m.group(1)}.webp", lambda: pck.image(p.removesuffix(".import")), 96)
        m = re.match(r"images/atlases/ui_atlas\.sprites/map/ancients/(ancient_node_[a-z]+)\.tres$", p)
        if m:
            put(out / "ui" / f"{m.group(1)}.webp", lambda: pck.sprite(p), 96)
        # Neow's map node is not in the atlas, only a standalone image
        m = re.match(r"images/packed/map/ancients/(ancient_node_[a-z]+)\.png\.import$", p)
        if m and not (out / "ui" / f"{m.group(1)}.webp").exists():
            put(out / "ui" / f"{m.group(1)}.webp", lambda: pck.image(p.removesuffix(".import")), 96)
    # Per-class relic images (atlas names are <relic>_<class>, with no class-less version): saved as relic/<relic>_<class>.webp; share images pick by character
    for p in files:
        m = re.match(r"images/atlases/relic_atlas\.sprites/([a-z0-9_]+)_(defect|ironclad|necro|regent|silent)\.tres$", p)
        if m:
            put(out / "relic" / f"{m.group(1).upper()}_{m.group(2).upper()}.webp", lambda: pck.sprite(p), 96)
    # Cost badges for card share images (tools/share_images.py): each class's energy orb (Defect uses the blue orb) and the star icon
    for ch in ("regent", "defect", "silent", "ironclad", "necrobinder"):
        put(out / "share" / f"energy_{ch}.webp", lambda ch=ch: pck.sprite(f"images/atlases/ui_atlas.sprites/card/energy_{ch}.tres"), 96)
    put(out / "share" / "star_icon.webp", lambda: pck.image("images/packed/sprite_fonts/star_icon.png"), 96)
    return n


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    vocab = (repo / "engine/catalog/vocab.txt").read_text(encoding="utf-8").split("\n")
    print(f"Added {build(Path(sys.argv[1]) / 'assets', vocab)} images")
