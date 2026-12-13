"""Snapshots for bug reports: one key press saves what the app saw and drew.

F9 (``SNAP_KEY``, anywhere in Windows while the app runs, also with the
mirror window in front) saves into ``outputs/snaps/<date-time>/``:

- ``game.png``   the mirror window's own picture (no guide in it),
- ``screen.png`` the guide's area on screen as the player sees it (guide drawn),
- ``info.json``  what the app detected: table, balls, cue ball, aim, the top
  bar's reading, the recommendations and the switches.

``outputs/`` is never committed (the pictures show Miniclip's game and a
player's profile). The key is only listened for (``RegisterHotKey``): this
module sends no input anywhere, as the whole app never does.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
# Where snapshots go; POOL_OVERLAY_SNAP_DIR moves them (the tests use it).
SNAP_DIR = ROOT / "outputs" / "snaps"
SNAP_KEY = 0x78           # VK_F9
SNAP_KEY_NAME = "F9"
HOTKEY_ID = 0x5A01
WM_HOTKEY = 0x0312
MOD_NOREPEAT = 0x4000     # holding the key down saves once


def snap_root() -> Path:
    return Path(os.environ.get("POOL_OVERLAY_SNAP_DIR") or SNAP_DIR)


def new_folder(now: datetime | None = None) -> Path:
    """A fresh folder for one snapshot (date and time, a number added when
    two land in the same second)."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    root = snap_root()
    folder, n = root / stamp, 1
    while folder.exists():
        n += 1
        folder = root / f"{stamp}-{n}"
    folder.mkdir(parents=True)
    return folder


def _plain(value):
    """``value`` with numpy numbers and tuples turned into JSON's own."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and value != value:
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def describe(detection, hud=None, **extra) -> dict:
    """What the app knew at the key press, as JSON-ready data."""
    info = {"saved": datetime.now().isoformat(timespec="seconds")}
    if detection is not None:
        info["detection"] = {
            "note": detection.note,
            "table": detection.table,
            "table_source": getattr(detection, "table_source", None),
            "cue": detection.cue,
            "balls": detection.balls,
            "eight": getattr(detection, "eight", None),
            "in_hand": getattr(detection, "in_hand", None),
            "aim_found": bool(detection.aim_segments),
            "ghost": detection.ghost,
            "target": detection.target,
            "pot": detection.pot,
            "power_percent": detection.power_percent,
            "recommendations": [
                {"ball": r.ball, "pocket": getattr(r, "pocket_index", None),
                 "kind": getattr(r, "kind", None), "first": getattr(r, "first", None),
                 "cushion": getattr(r, "cushion", None), "place": getattr(r, "place", None),
                 "chance": getattr(r, "chance", None), "cut_deg": getattr(r, "cut_deg", None),
                 "lined_up": getattr(r, "lined_up", None)}
                for r in (detection.recommendations or [])],
        }
    if hud is not None:
        import hud_reader
        info["top_bar"] = {"reads": hud_reader.describe(hud), "mode": hud.mode, "turn": hud.turn,
                           "mine": None if hud.mine is None else hud.mine.slots,
                           "theirs": None if hud.theirs is None else hud.theirs.slots}
    info.update(extra)
    return _plain(info)


def save(folder: Path, pictures: dict, info: dict) -> list[str]:
    """Write ``pictures`` (name -> BGR array or None) and ``info.json``;
    the names of the files written."""
    written = []
    for name, picture in pictures.items():
        if picture is not None and picture.size and cv2.imwrite(str(folder / f"{name}.png"), picture):
            written.append(f"{name}.png")
    info = dict(info, files=written + ["info.json"])
    (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return written + ["info.json"]


def register_key(hwnd: int) -> bool:
    """Listen for ``SNAP_KEY`` everywhere; Windows then sends ``WM_HOTKEY``
    to ``hwnd``. False when another program already has the key."""
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.user32.RegisterHotKey(ctypes.c_void_p(hwnd), HOTKEY_ID,
                                                    MOD_NOREPEAT, SNAP_KEY))


def unregister_key(hwnd: int):
    if sys.platform == "win32":
        ctypes.windll.user32.UnregisterHotKey(ctypes.c_void_p(hwnd), HOTKEY_ID)


def is_snap_message(message) -> bool:
    """Whether a native Windows message (``nativeEvent``'s pointer) is the
    snapshot key."""
    if sys.platform != "win32":
        return False
    from ctypes import wintypes
    msg = wintypes.MSG.from_address(int(message))
    return msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID
