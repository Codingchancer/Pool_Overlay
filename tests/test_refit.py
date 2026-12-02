"""The guide finds the table again when its area stops showing it.

Real case (gold-rails screenshot, 2560x1440 screen): the guide's area had been
fitted while the mirror window was smaller; with the mirror maximised it held
only the left two thirds of the table, so every frame said "Table not found"
and no guide was drawn. A smaller move leaves part of the table in the area,
and the detector fits a smaller table cut off at the area's border. After a
second of either, the table is now looked for in the whole mirror window and
the guide is moved onto it.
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

import cv2

import detector
import fake_game
from overlay import RefitWatch, table_inside, table_whole

WINDOWS = sys.platform == "win32"
TITLE = "Synthetic refit test table"
X, Y = 40, 60

HELPER = r'''
import sys
import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel
app = QApplication([])
frame = cv2.imread(sys.argv[1])
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
table = QLabel()
table.setWindowTitle(sys.argv[2])
table.setWindowFlags(Qt.WindowType.FramelessWindowHint)
table.setPixmap(QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], int(rgb.strides[0]),
                                         QImage.Format.Format_RGB888).copy()))
table.setFixedSize(rgb.shape[1], rgb.shape[0])
table.move(int(sys.argv[3]), int(sys.argv[4]))
table.show()
app.exec()
'''


class RefitWatchTests(unittest.TestCase):
    def test_due_after_a_second_without_a_table(self):
        watch = RefitWatch()
        watch.seen(False, 10.0)
        self.assertFalse(watch.due(10.5))
        self.assertTrue(watch.due(11.0))

    def test_a_table_seen_again_cancels_it(self):
        watch = RefitWatch()
        watch.seen(False, 10.0)
        watch.seen(True, 10.6)
        self.assertFalse(watch.due(12.0))
        watch.seen(False, 12.0)
        self.assertFalse(watch.due(12.5))
        self.assertTrue(watch.due(13.0))

    def test_retried_only_every_few_seconds_while_it_stays_missing(self):
        # Menus and the game's full-screen pictures show no table for long.
        watch = RefitWatch()
        watch.seen(False, 0.0)
        self.assertTrue(watch.due(1.0))
        watch.tried(1.0)
        watch.seen(False, 1.5)
        self.assertFalse(watch.due(3.9))
        self.assertTrue(watch.due(1.0 + RefitWatch.RETRY_SECONDS))

    def test_never_before_any_frame(self):
        self.assertFalse(RefitWatch().due(100.0))


class TableWholeTests(unittest.TestCase):
    def test_a_fitted_area_leaves_a_margin(self):
        self.assertTrue(table_whole((48, 24, 727, 364), 815, 452))

    def test_a_table_cut_off_at_the_border_is_not_whole(self):
        # The synthetic table window moved by (260, 120): the old area held
        # part of it and the detector fitted a smaller table ending at its edge.
        self.assertFalse(table_whole((304, 164, 510, 255), 815, 452))
        self.assertFalse(table_whole((0, 20, 500, 250), 815, 452))
        self.assertFalse(table_whole(None, 815, 452))


class TableInsideTests(unittest.TestCase):
    def test_inside_and_outside(self):
        area = {"left": 100, "top": 50, "width": 800, "height": 500}
        self.assertTrue(table_inside((140, 80, 700, 350), area))
        self.assertTrue(table_inside((99, 49, 802, 502), area))  # within the slack
        self.assertFalse(table_inside((140, 80, 900, 350), area))
        self.assertFalse(table_inside((50, 80, 700, 350), area))

    def test_the_real_stale_area(self):
        # Gold-rails screenshot at 2560x1440: the saved area against the table.
        stale = {"left": 321, "top": 341, "width": 1192, "height": 660}
        self.assertFalse(table_inside((522, 380, 1516, 760), stale))


GOLD = ROOT / "outputs" / "bad" / "gold-rails" / "screen_2560.png"


@unittest.skipUnless(GOLD.is_file(), "real screenshot not in outputs/ (not in git)")
class RealStaleAreaTests(unittest.TestCase):
    def test_table_found_in_the_whole_window_not_in_the_stale_area(self):
        frame = cv2.imread(str(GOLD))
        self.assertIsNone(detector.find_table_bounds(frame[341:1001, 321:1513]))
        x, y, w, h = detector.find_table_bounds(frame)
        self.assertLessEqual(abs(x - 522), 3)
        self.assertLessEqual(abs(x + w - 2038), 3)
        self.assertLessEqual(abs(y - 380), 3)
        self.assertLessEqual(abs(y + h - 1140), 3)


def _find_window(title, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if hwnd:
            return hwnd
        time.sleep(.2)
    return None


@unittest.skipUnless(WINDOWS, "window capture is Windows only")
class MovedMirrorTests(unittest.TestCase):
    """A real window with the synthetic table, moved after the guide was fitted."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])
        frame, _ = fake_game.render(fake_game.random_scene(11))
        cls.frame = frame
        cls.table = detector.find_table_bounds(frame)
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "table.png")
        cv2.imwrite(path, frame)
        env = dict(os.environ)
        env.pop("QT_QPA_PLATFORM", None)
        env["QT_ENABLE_HIGHDPI_SCALING"] = "0"
        cls.helper = subprocess.Popen([sys.executable, "-c", HELPER, path, TITLE, str(X), str(Y)], env=env)
        cls.hwnd = _find_window(TITLE)
        time.sleep(.8)  # first paint
        if not cls.hwnd:
            cls.helper.kill()
            raise unittest.SkipTest("test window did not open")

    @classmethod
    def tearDownClass(cls):
        cls.helper.kill()
        cls.helper.wait(5)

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

    def screen_table(self):
        from window_capture import _client_rect
        left, top, _, _ = _client_rect(self.hwnd)
        x, y, w, h = self.table
        return left + x, top + y, w, h

    def move_window(self, x, y):
        ctypes.windll.user32.SetWindowPos(self.hwnd, 0, x, y, 0, 0, 0x0001 | 0x0004 | 0x0010)  # NOSIZE|NOZORDER|NOACTIVATE
        time.sleep(.5)

    def pump(self, until, timeout=8.0):
        end = time.time() + timeout
        while time.time() < end:
            self.app.processEvents()
            if until():
                return True
            time.sleep(.02)
        return False

    def test_mirror_window_found_by_title_and_its_table(self):
        from overlay import table_in_window
        from window_capture import find_mirror_window
        self.move_window(X, Y)
        self.assertEqual(find_mirror_window(), self.hwnd)
        found = table_in_window(self.hwnd)
        self.assertIsNotNone(found)
        for a, b in zip(found, self.screen_table()):
            self.assertLessEqual(abs(a - b), 1)

    def test_guide_follows_the_moved_mirror(self):
        from overlay import Control
        self.move_window(X, Y)
        control = Control()
        try:
            control.timer.stop()
            # Let the fit at start (0.7 s after opening) run before the move,
            # so only the re-fit can follow the window.
            self.pump(lambda: False, timeout=1.2)
            control.fit_table()
            self.assertTrue(table_inside(self.screen_table(), control.overlay.capture_rect()))
            before = control.overlay.capture_rect()
            # The mirror is moved (as when it is maximised or resized).
            self.move_window(X + 260, Y + 120)
            self.assertFalse(table_inside(self.screen_table(), before))
            control.toggle_guide()  # guide on, positioning off
            control.refit_watch.NO_TABLE_SECONDS = 0.0
            control.timer.start()
            # No table in the old area -> looked for in the whole mirror -> guide moved.
            moved = self.pump(lambda: table_inside(self.screen_table(), control.overlay.capture_rect()))
            self.assertTrue(moved, f"guide still at {control.overlay.capture_rect()}")
            # And then the table is read in the new area.
            self.assertTrue(self.pump(lambda: control.overlay.detection.table is not None))
            area = control.overlay.capture_rect()
            # Found where it lies: nothing moves again.
            control.refit_watch.seen(False, 0.0)
            control.refit_watch.tried_at = float("-inf")
            control._maybe_refit()
            self.pump(lambda: not control._refit_pending)
            self.assertEqual(control.overlay.capture_rect(), area)
        finally:
            control.timer.stop()
            control.close()
            self.move_window(X, Y)


if __name__ == "__main__":
    unittest.main()
