"""The snapshot key (``snapshot``, F9): saves the game picture, the guide's
area as shown and what was detected, for bug reports."""
import ctypes
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("POOL_OVERLAY_NO_PROCESS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import snapshot
from detector import Detection
from hud_reader import Hud, Row
from shot_finder import Recommendation

WINDOWS = sys.platform == "win32"


class SnapshotFilesTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        os.environ["POOL_OVERLAY_SNAP_DIR"] = self.folder
        self.addCleanup(os.environ.pop, "POOL_OVERLAY_SNAP_DIR", None)

    def test_saves_pictures_and_what_was_detected(self):
        shot = Recommendation(ball=(np.float64(300.5), 200.0, 15.0), pocket=(10.0, 10.0), pocket_index=0,
                              ghost=(280.0, 190.0), aim_deg=200.0, window=(199.0, 201.0), cut_deg=12.0,
                              chance=.9, scratch=False, lined_up=True, kind="combo",
                              first=(np.float64(330.0), 180.0, 15.0))
        detection = Detection(table=(10, 10, 600, 300), balls=[(np.int64(300), 200, 15, "ball")],
                              cue=(100, 100, 15), aim_segments=[((1, 1), (2, 2))], recommendations=[shot],
                              note="Aim found")
        hud = Hud("match", "me", Row((1, 2) + (None,) * 5, False), Row((9,) + (None,) * 6, True))
        info = snapshot.describe(detection, hud, guide_on=True, guide_area={"left": 1, "top": 2})
        folder = snapshot.new_folder()
        picture = np.full((20, 30, 3), 90, np.uint8)
        files = snapshot.save(folder, {"game": picture, "screen": None}, info)
        self.assertEqual(files, ["game.png", "info.json"])
        saved = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["detection"]["table"], [10, 10, 600, 300])
        self.assertTrue(saved["detection"]["aim_found"])
        self.assertEqual(saved["detection"]["recommendations"][0]["ball"], [300.5, 200.0, 15.0])
        self.assertEqual(saved["detection"]["recommendations"][0]["kind"], "combo")
        self.assertEqual(saved["detection"]["recommendations"][0]["first"], [330.0, 180.0, 15.0])
        self.assertEqual(saved["top_bar"]["turn"], "me")
        self.assertIn("solids", saved["top_bar"]["reads"])
        self.assertTrue((folder / "game.png").exists())
        # A second snapshot in the same second gets its own folder.
        self.assertNotEqual(snapshot.new_folder(), folder)

    def test_nothing_detected(self):
        info = snapshot.describe(None, None, guide_on=False)
        self.assertNotIn("detection", info)
        self.assertFalse(info["guide_on"])
        json.dumps(info)


# Run in its own process: the tests run Qt off-screen, where the panel has
# no real window for Windows to send the key's message to.
KEY_SCRIPT = r'''
import ctypes, json, os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
os.environ["POOL_OVERLAY_NO_PROCESS"] = "1"
from PySide6.QtWidgets import QApplication
app = QApplication([])
import snapshot
from overlay import Control
control = Control()
control.timer.stop()
hwnd = int(control.winId())
post = ctypes.windll.user32.PostMessageW
def pump(seconds, until=lambda: False):
    end = time.time() + seconds
    while time.time() < end and not until():
        app.processEvents()
        time.sleep(.02)
folder = Path(os.environ["POOL_OVERLAY_SNAP_DIR"])
saved = lambda: list(folder.glob("*/info.json"))
post(ctypes.c_void_p(hwnd), snapshot.WM_HOTKEY, snapshot.HOTKEY_ID, 0)
pump(10, lambda: saved() and control._snap_task is None)
first = len(saved())
post(ctypes.c_void_p(hwnd), snapshot.WM_HOTKEY, 1, 0)   # another id: not ours
pump(1)
print(json.dumps({"first": first, "after_other": len(saved()), "note": getattr(control, "last_snapshot", ""),
                  "label": control.snap_label.text()}))
control.close()
'''


@unittest.skipUnless(WINDOWS, "the key is a Windows hotkey")
class SnapshotKeyTest(unittest.TestCase):
    def test_key_message_saves_a_snapshot(self):
        """Windows' message for the key (posted to the panel's window, no key
        is pressed) makes the panel save a snapshot and say where."""
        import subprocess
        folder = tempfile.mkdtemp()
        env = dict(os.environ, POOL_OVERLAY_SNAP_DIR=folder, QT_ENABLE_HIGHDPI_SCALING="0")
        env.pop("QT_QPA_PLATFORM", None)
        out = subprocess.run([sys.executable, "-c", KEY_SCRIPT, str(Path(__file__).resolve().parents[1])],
                             env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        result = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(result["first"], 1, result)
        self.assertEqual(result["after_other"], 1, result)
        self.assertIn("Snapshot saved", result["note"])
        self.assertIn("F9", result["label"])
        saved = json.loads(next(Path(folder).glob("*/info.json")).read_text(encoding="utf-8"))
        self.assertIn("recommend_practice", saved)


if __name__ == "__main__":
    unittest.main()
