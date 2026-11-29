"""Game version and per-version paths (the version lives only in engine/game_version.txt; see section 5 of 引擎模块与游戏更新适配.md).

On a game update change that one file; the content dir engine/catalog/<version>/ and game files ~/.local/share/sls2/game/<version>/ are found from it.
If the file is missing (machines with only python/ deployed) fall back to v0.111.0, so training does not fail over one missing text file.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_FALLBACK = "v0.111.0"


def game_version() -> str:
    try:
        v = (REPO / "engine" / "game_version.txt").read_text(encoding="utf-8").strip()
        return v or _FALLBACK
    except OSError:
        return _FALLBACK


GAME_VERSION = game_version()


def catalog_path(version: str | None = None) -> Path:
    """Content catalog engine/catalog/<version>/catalog.json."""
    return REPO / "engine" / "catalog" / (version or GAME_VERSION) / "catalog.json"


def game_dir(version: str | None = None) -> Path:
    """Game assemblies and resources (copied from the install dir, not committed)."""
    return Path.home() / ".local/share/sls2/game" / (version or GAME_VERSION)


def localization_dir(lang: str = "zhs", version: str | None = None) -> Path:
    """The game's bundled localization text (res/localization/<language>)."""
    return game_dir(version) / "res" / "localization" / lang
