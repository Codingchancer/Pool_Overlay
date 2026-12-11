"""The app reads the game's top bar above the guide's area and limits the
recommendations by it (end to end, on a real window with a synthetic table).

The guide's area is the table plus 6%; the bar lies above it, so the app
grabs that strip on its own (``overlay.HudTask``) from the mirror window's
picture. Here a window titled like the test tables shows a synthetic table
with a bar drawn by ``fake_game.draw_hud``; the picture is swapped to play
through a practice bar, the other player's turn, the player's own turn (only
the player's solids recommended), the game asking for the pocket to be
called (no aim line) and a new game.
"""
import ctypes
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("POOL_OVERLAY_NO_PROCESS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataclasses import replace

import cv2
import numpy as np

import fake_game
from fake_game import HudLook, draw_hud
from shot_finder import find_shots

WINDOWS = sys.platform == "win32"
TITLE = "Synthetic top bar test table"
X, Y = 30, 40

# Shows the picture in argv[1] and shows it again whenever the file changes.
HELPER = r'''
import os, sys
import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel
app = QApplication([])
label = QLabel()
label.setWindowTitle(sys.argv[2])
label.setWindowFlags(Qt.WindowType.FramelessWindowHint)
state = {"stamp": None}
def load():
    try:
        stamp = os.stat(sys.argv[1]).st_mtime_ns
    except OSError:
        return
    if stamp == state["stamp"]:
        return
    frame = cv2.imread(sys.argv[1])
    if frame is None:
        return
    state["stamp"] = stamp
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    label.setPixmap(QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], int(rgb.strides[0]),
                                             QImage.Format.Format_RGB888).copy()))
    label.setFixedSize(rgb.shape[1], rgb.shape[0])
load()
label.move(int(sys.argv[3]), int(sys.argv[4]))
label.show()
timer = QTimer(); timer.timeout.connect(load); timer.start(100)
app.exec()
'''


def _find_window(title, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if hwnd:
            return hwnd
        time.sleep(.2)
    return None


def _scene_with_shots():
    """A live-window scene (room above the table for the bar) with at least
    one straight pot on a solid. Returns the frame, the same frame without
    the game's aim line, the table, the solids and stripes on it and the
    solids' centres."""
    for seed in range(60):
        scene = fake_game.live_scene(seed, 1100)
        frame, truth = fake_game.render(scene)
        if truth.ghost is None:
            continue
        r = truth.radius
        numbers = sorted(truth.balls)
        balls = [(*truth.balls[n], r, "ball") for n in numbers]
        solids = [i for i, n in enumerate(numbers) if n < 8]
        if find_shots(truth.table, (*truth.cue, r), balls, solids, radius=r):
            no_aim, _ = fake_game.render(replace(scene, show_guide=False))
            return (frame, no_aim, scene.table, tuple(n for n in numbers if n < 8),
                    tuple(n for n in numbers if n > 8), [truth.balls[n] for n in numbers if n < 8])
    raise unittest.SkipTest("no scene with a straight pot on a solid")


@unittest.skipUnless(WINDOWS, "window capture is Windows only")
class LiveTopBarTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])
        cls.frame, cls.no_aim, cls.table, cls.solids, cls.stripes, cls.solid_spots = _scene_with_shots()
        cls.folder = tempfile.mkdtemp()
        cls.path = os.path.join(cls.folder, "table.png")
        cls.show(HudLook("practice", "me"))
        env = dict(os.environ)
        env.pop("QT_QPA_PLATFORM", None)
        env["QT_ENABLE_HIGHDPI_SCALING"] = "0"
        cls.helper = subprocess.Popen([sys.executable, "-c", HELPER, cls.path, TITLE, str(X), str(Y)], env=env)
        cls.hwnd = _find_window(TITLE)
        time.sleep(.8)  # first paint
        if not cls.hwnd:
            cls.helper.kill()
            raise unittest.SkipTest("test window did not open")

    @classmethod
    def tearDownClass(cls):
        cls.helper.kill()
        cls.helper.wait(5)

    @classmethod
    def show(cls, look, aim=True):
        temporary = cls.path + ".tmp.png"
        cv2.imwrite(temporary, draw_hud(cls.frame if aim else cls.no_aim, cls.table, look))
        os.replace(temporary, cls.path)

    def setUp(self):
        # Fitting the guide saves its area in the user's settings; the next
        # real start would then put the guide over this test window.
        from PySide6.QtCore import QSettings
        settings = QSettings("Codex", "PoolPracticeOverlay")
        saved = settings.value("overlay/geometry_v2")

        def restore():
            if saved is None:
                settings.remove("overlay/geometry_v2")
            else:
                settings.setValue("overlay/geometry_v2", saved)
            settings.sync()
        self.addCleanup(restore)

    def pump(self, until, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            self.app.processEvents()
            if until():
                return True
            time.sleep(.02)
        return False

    def test_bar_is_read_and_limits_the_recommendations(self):
        from overlay import Control
        control = Control()
        try:
            control.timer.stop()
            self.pump(lambda: False, timeout=1.2)   # the fit at start
            control.fit_table()
            control.toggle_guide()

            def hud():
                return control.hud_watch.current(time.monotonic())

            def shown():
                return control.overlay.detection.recommendations or []

            # Practice (its switch is on at start): recommendations show.
            self.assertTrue(control.recommend.isChecked())
            self.assertFalse(control.recommend_game.isChecked())
            self.assertTrue(self.pump(lambda: hud() is not None and hud().mode == "practice"),
                            f"bar read as {hud()}")
            self.assertTrue(self.pump(lambda: bool(shown())), "no recommendations in practice")
            self.assertIn("practice", control.label.text())

            # A two-player game: nothing without the game switch.
            self.show(HudLook("match", "them", self.solids, self.stripes))
            self.assertTrue(self.pump(lambda: hud() is not None and hud().mode == "match"
                                      and hud().turn == "them"), f"bar read as {hud()}")
            self.assertTrue(self.pump(lambda: not shown()))
            control.recommend_game.setChecked(True)
            # Their turn: still nothing.
            self.pump(lambda: False, timeout=1.5)
            self.assertEqual(shown(), [])
            self.assertIn("their turn", control.label.text())

            # My turn: recommendations come back, on my solids only.
            self.show(HudLook("match", "me", self.solids, self.stripes))
            self.assertTrue(self.pump(lambda: hud().turn == "me" and bool(shown())),
                            f"bar read as {hud()}, {len(shown())} shown")
            self.assertIn("solids " + " ".join(map(str, self.solids)), control.label.text())
            area = control.overlay.capture_rect()
            for shot in shown():
                spot = (shot.ball[0] + area["left"] - X, shot.ball[1] + area["top"] - Y)
                self.assertLess(min(np.hypot(spot[0] - sx, spot[1] - sy) for sx, sy in self.solid_spots), 4,
                                f"{shot.ball} is no solid")

            # The game asks for the pocket to be called: no aim line, the
            # recommendations stay.
            self.show(HudLook("match", "me", self.solids, self.stripes), aim=False)
            self.assertTrue(self.pump(lambda: not control.overlay.detection.aim_segments and bool(shown()),
                                      timeout=15.0),
                            f"aim line {bool(control.overlay.detection.aim_segments)}, {len(shown())} shown")

            # A new game (both rows empty again): the game switch turns itself off.
            self.show(HudLook("match", "me", (), ()))
            self.assertTrue(self.pump(lambda: not control.recommend_game.isChecked()))
        finally:
            control.timer.stop()
            control.close()


if __name__ == "__main__":
    unittest.main()
