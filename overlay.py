"""The live overlay: transparent guide window, control panel, cue tracking and background analysis."""
from __future__ import annotations

import dataclasses

import ctypes
import os
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import mss
import numpy as np
from PySide6.QtCore import Qt, QTimer, QRect, QSettings, QObject, Signal, QRunnable, QThreadPool
from PySide6.QtGui import QPainter, QGuiApplication
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QWidget, QMainWindow, QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QDialog,
                               QComboBox, QCheckBox, QFormLayout)

from capture import (GUIDE_COLOURS, GUIDE_THICKNESS, PAINT_SETTLE, DEFAULT_STYLE, GuideStyle, _debug_dump,
                     load_guide_style, logical_to_physical, paint_guide, physical_to_logical, remove_overlay,
                     render_guide_layer, save_guide_style, shown_layer)
from detector import Detection, find_table_bounds
import hud_reader
from hud_reader import HudWatch, read_hud, strip_rect
from shot_finder import ShotAdvisor, recommend_allowed
import snapshot
from tracking import ShotTracker, change_thumbnail, screen_changed  # noqa: F401 (re-exported)
from window_capture import WindowCapture, find_mirror_window, window_picture, window_under
from analysis_process import AnalysisProcess
from simulator_ui import ScreenshotTester, ShotSimulator


class CueTracker:
    """Keep cue-ball identity stable across brief visual occlusions."""
    def __init__(self):
        self.last: tuple[float, float, int] | None = None
        self.last_seen = 0.0
        self.geometry: tuple[int, int, int, int] | None = None

    def reset(self):
        self.last = None
        self.last_seen = 0.0
        self.geometry = None

    def update(self, detection: Detection, geometry: QRect) -> Detection:
        rect = geometry.getRect()
        if self.geometry != rect:
            self.reset()
            self.geometry = rect
        now = time.monotonic()
        if detection.cue:
            current = detection.cue
            if self.last:
                distance = float(np.hypot(current[0] - self.last[0], current[1] - self.last[1]))
                if distance <= max(12, current[2] * 2.0):
                    current = (round(self.last[0] * .3 + current[0] * .7),
                               round(self.last[1] * .3 + current[1] * .7), current[2])
            self.last = current
            self.last_seen = now
            detection.cue = current
            detection.balls = [(current[0], current[1], current[2], "cue") if kind == "cue"
                               else (bx, by, br, kind)
                               for bx, by, br, kind in detection.balls or []]
        elif self.last and now - self.last_seen <= .30:
            detection.cue = self.last
            detection.balls = [(bx, by, br, kind) for bx, by, br, kind in detection.balls or []
                               if kind != "cue"]
            detection.balls.append((*self.last, "cue"))
            detection.note = "Cue briefly obscured · holding its last position"
        else:
            self.last = None
        return detection


def _near(a, b, tolerance: float) -> bool:
    """Both missing, or both present with centres within ``tolerance`` px."""
    if a is None or b is None:
        return a is None and b is None
    return float(np.hypot(a[0] - b[0], a[1] - b[1])) <= tolerance


def _angle_between(u, v) -> float:
    if u is None or v is None:
        return 0.0 if u is None and v is None else 180.0
    dot = max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))
    return float(np.degrees(np.arccos(dot)))


class GuideStabilizer:
    """Keep the drawn guide still while the shot on screen hasn't changed.

    Every analysed frame gives slightly different numbers (stream noise moves
    the fitted lines by a fraction of a pixel), and a frame can miss the aim
    line now and then. Redrawing for each of those makes the guide shimmer.
    This keeps showing the same guide while the new frame agrees with it
    within the detector's own noise, and bridges a short gap with no aim line.
    The shot is decided by the table, the cue ball, the ghost ball, the target
    and the aim. While those agree, the whole guide stays as drawn, including
    the rings around other balls and the short after-impact lines: those follow
    from the shot but jitter more (a boxed-in rack ball by up to ~10 px, the
    cue-ball line by a few degrees). A real change of the shot is shown at once.
    """
    # Frame-to-frame noise on noisy, JPEG-compressed synthetic frames of a
    # still shot (max): table 1 px, cue ball 2.8 px, ghost 1.4 px, target 2.8 px,
    # aim 0.1 deg. Tolerances sit just above that and below a visible change.
    CUE_PX = 3.0
    GHOST_PX = 2.0
    TARGET_PX = 3.0
    TABLE_PX = 2
    AIM_DEG = .3
    HOLD_SECONDS = .5
    # While the player turns the stick, each frame moves the aim by less than
    # AIM_DEG, so holding the guide made it trail the game's line by up to
    # that much and then jump (sweep simulation: 0.20 deg median at 5 deg/s).
    # The stick is turning when the last TURNING_STEPS aim changes all go the
    # same way and add up to more than TURNING_DEG (random frame noise, up to
    # ~0.1 deg, goes both ways); every frame is then drawn.
    TURNING_STEPS = 4
    TURNING_DEG = .16

    def __init__(self):
        self.reset()

    def reset(self):
        self.shown: Detection | None = None
        self.confirmed_at = 0.0
        self.last_angle: float | None = None
        self.steps: list[float] = []

    @staticmethod
    def has_shot(d: Detection | None) -> bool:
        return d is not None and d.cue is not None and bool(d.aim_segments)

    def same_shot(self, a: Detection, b: Detection) -> bool:
        if a.table is None or b.table is None or \
                max(abs(p - q) for p, q in zip(a.table, b.table)) > self.TABLE_PX:
            return False
        if not _near(a.cue, b.cue, self.CUE_PX) or not _near(a.ghost, b.ghost, self.GHOST_PX):
            return False
        if not _near(a.target, b.target, self.TARGET_PX):
            return False
        return _angle_between(a.aim_dir, b.aim_dir) <= self.AIM_DEG

    def _turning(self, detection: Detection) -> bool:
        """Is the aim drifting steadily one way (the stick being turned)?"""
        if detection.aim_dir is None:
            self.last_angle, self.steps = None, []
            return False
        angle = float(np.degrees(np.arctan2(detection.aim_dir[1], detection.aim_dir[0])))
        if self.last_angle is not None:
            self.steps = (self.steps + [(angle - self.last_angle + 180) % 360 - 180])[-self.TURNING_STEPS:]
        self.last_angle = angle
        if len(self.steps) < self.TURNING_STEPS:
            return False
        same_way = all(step > 0 for step in self.steps) or all(step < 0 for step in self.steps)
        return same_way and abs(sum(self.steps)) > self.TURNING_DEG

    def update(self, detection: Detection, now: float | None = None) -> Detection:
        """The detection to draw: the one already shown if nothing really changed."""
        now = time.monotonic() if now is None else now
        shown = self.shown
        turning = self._turning(detection)
        if self.has_shot(detection):
            if self.has_shot(shown) and not turning and self.same_shot(shown, detection):
                self.confirmed_at = now
                return shown
            self.shown, self.confirmed_at = detection, now
            return detection
        # No aim line in this frame: keep the last guide briefly, unless the
        # cue ball visibly moved (then the shot is over or being set up anew).
        if self.has_shot(shown) and now - self.confirmed_at <= self.HOLD_SECONDS and \
                (detection.cue is None or _near(detection.cue, shown.cue, shown.cue[2])):
            return shown
        self.shown = detection
        return detection


@dataclass
class GrabPlan:
    """What to capture and how to clean it, gathered on the window thread.

    ``paints`` are the guide drawings that may be on screen, newest first
    (empty when the overlay is hidden), as ``Overlay.paintEvent`` records them.
    """
    region: dict
    overlay: dict
    panel: dict | None
    paints: list
    # The mirror window under the guide, captured on its own (no guide in
    # the picture). None: capture the screen and remove the guide instead.
    window: int | None = None


def grab_clean(capture, plan: GrabPlan) -> np.ndarray | None:
    """Capture ``plan.region`` (physical pixels) and undo the guide's own drawing.

    Safe to run off the window thread. Returns None when the capture shows
    none of the recent guide drawings exactly (the screen was mid-update), so
    the subtraction would not match.
    """
    region = plan.region
    shot = capture.grab(region)
    # Straight from mss's BGRA bytes (a third of the time of np.asarray(shot)).
    frame = cv2.cvtColor(np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4),
                         cv2.COLOR_BGRA2BGR)
    # The control panel is always on top and dark; where it overlaps the
    # capture (often right above the table) it can merge with a pocket.
    # Neutral grey is neither dark, felt nor white, so analysis ignores it.
    if plan.panel is not None:
        panel = plan.panel
        shadow = 8  # Windows 11 draws a soft drop shadow outside the frame.
        px0 = max(0, panel["left"] - shadow - region["left"])
        py0 = max(0, panel["top"] - shadow - region["top"])
        px1 = min(frame.shape[1], panel["left"] + panel["width"] + shadow - region["left"])
        py1 = min(frame.shape[0], panel["top"] + panel["height"] + shadow - region["top"])
        if px1 > px0 and py1 > py0:
            frame[py0:py1, px0:px1] = 128
    if not plan.paints:
        return frame
    overlay = plan.overlay
    size = (overlay["width"], overlay["height"])
    # Drawings made at another overlay size cannot be what is on screen now.
    paints = [paint for paint in plan.paints if (paint[3], paint[4]) == size]
    if not paints or paints[0] is not plan.paints[0]:
        return None
    layers = [_layer_for(paint) for paint in paints]
    # Place the layer where the overlay sits inside the captured region.
    x0 = overlay["left"] - region["left"]
    y0 = overlay["top"] - region["top"]
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1 = min(frame.shape[1], x0 + size[0])
    fy1 = min(frame.shape[0], y0 + size[1])
    if fx1 <= fx0 or fy1 <= fy0:
        return frame
    parts = [layer[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] for layer in layers]
    index = shown_layer(frame[fy0:fy1, fx0:fx1], parts)
    debug_dir = os.environ.get("POOL_OVERLAY_DEBUG_DIR")
    if debug_dir:
        # Opt-in diagnostics: what the screen showed, the guide layer that
        # is subtracted, and the frame the detector actually analyses.
        _debug_dump(debug_dir, "capture.png", frame)
        _debug_dump(debug_dir, "layer.png", layers[0 if index is None else index])
    if index is None:
        return None
    frame[fy0:fy1, fx0:fx1] = remove_overlay(frame[fy0:fy1, fx0:fx1], parts[index])
    if debug_dir:
        _debug_dump(debug_dir, "cleaned.png", frame)
    return frame


_layers_lock = threading.Lock()
_layers: dict[int, tuple] = {}


def _layer_for(paint: tuple) -> np.ndarray:
    """The rendered pixels of a recorded drawing, kept between frames.

    The same drawing stays on screen for many frames; drawing it again for
    each capture was a large part of the per-frame time.
    """
    with _layers_lock:
        cached = _layers.get(id(paint))
        if cached is not None and cached[0] is paint:
            return cached[1]
    d, adjusting, active, w, h, ui_scale, style = paint
    layer = render_guide_layer(d, w, h, adjusting, active, ui_scale, style)
    layer.setflags(write=False)
    with _layers_lock:
        _layers[id(paint)] = (paint, layer)
        while len(_layers) > 6:
            _layers.pop(next(iter(_layers)))
    return layer


# One mss capture per worker thread, kept by the thread's id. (A
# threading.local does not work here: PySide clears it after every
# QRunnable, so a new capture was opened for each frame and never closed;
# its screen DC, memory DC and bitmap leaked until Windows' limit of 10,000
# GDI objects was reached after a few minutes and the guide froze.)
_captures: dict[int, object] = {}
_captures_lock = threading.Lock()


def _capture_for_this_thread():
    """An mss capture must stay on the thread that opened it: one per worker."""
    key = threading.get_ident()
    with _captures_lock:
        capture = _captures.get(key)
        if capture is None:
            capture = _captures[key] = mss.MSS()
    return capture


# One window capture per worker thread too (same reason: its GDI objects
# are made once and reused, never once per frame).
_window_captures: dict[int, WindowCapture] = {}


def _window_capture_for_this_thread(hwnd: int) -> WindowCapture:
    key = threading.get_ident()
    with _captures_lock:
        capture = _window_captures.get(key)
        if capture is not None and capture.hwnd != hwnd:
            capture.close()
            capture = None
        if capture is None:
            capture = _window_captures[key] = WindowCapture(hwnd)
    return capture


def grab_window(plan: GrabPlan) -> np.ndarray | None:
    """The guide area from the mirror window's own picture, or None if that fails.

    The guide and the control panel are not in this picture at all, so
    nothing has to be removed and no recent drawing has to be matched.
    """
    if plan.window is None:
        return None
    frame = _window_capture_for_this_thread(plan.window).grab(plan.region)
    if frame is not None:
        debug_dir = os.environ.get("POOL_OVERLAY_DEBUG_DIR")
        if debug_dir:
            # Same three files as the screen path; here the capture is already clean.
            _debug_dump(debug_dir, "capture.png", frame)
            if plan.paints:
                _debug_dump(debug_dir, "layer.png", _layer_for(plan.paints[0]))
            _debug_dump(debug_dir, "cleaned.png", frame)
    return frame


def close_captures():
    """Close every worker's capture (on exit)."""
    with _captures_lock:
        for capture in list(_captures.values()) + list(_window_captures.values()):
            try:
                capture.close()
            except Exception:
                pass
        _captures.clear()
        _window_captures.clear()


class AnalysisSignals(QObject):
    completed = Signal(object, object, object, str)
    skipped = Signal()
    failed = Signal(str)


class AnalysisTask(QRunnable):
    """Capture, clean and analyse one frame away from the window thread.

    The window thread only gathers the ``GrabPlan`` (a few rectangles and the
    recent drawings), so the controls and the guide stay smooth while frames
    are processed back to back.
    """
    def __init__(self, plan: GrabPlan, geometry: QRect, tracker: ShotTracker, last_thumbnail):
        super().__init__()
        self.plan = plan
        self.geometry = QRect(geometry)
        self.tracker = tracker
        self.last_thumbnail = last_thumbnail
        self.signals = AnalysisSignals()

    def run(self):
        try:
            source = "window capture"
            shot = grab_window(self.plan)
            if shot is None:
                source = "screen capture"
                shot = grab_clean(_capture_for_this_thread(), self.plan)
            if shot is None:
                self.signals.skipped.emit()
                return
            thumbnail = change_thumbnail(shot)
            if not screen_changed(thumbnail, self.last_thumbnail):
                self.signals.skipped.emit()
                return
            self.signals.completed.emit(self.tracker.detect(shot), self.geometry, thumbnail, source)
        except Exception as exc:
            self.signals.failed.emit(str(exc))


def table_whole(table: tuple[int, int, int, int] | None, width: int, height: int, edge: int = 3) -> bool:
    """Whether a table found in a ``width`` x ``height`` area lies clear of its border.

    The guide's area is fitted with a margin round the table. A table that
    reaches the area's border is one the area cuts off: with part of the
    real table in it the detector fits a smaller one ending there (moved
    mirror window: 510 px wide instead of 727).
    """
    if table is None:
        return False
    x, y, w, h = table
    return x > edge and y > edge and x + w < width - edge and y + h < height - edge


class RefitWatch:
    """When to look for the table outside the guide's area.

    The guide only analyses its own area. When the mirror window is moved,
    resized or maximised after the table was fitted (or the fit at start ran
    before the game showed the table), that area no longer holds the whole
    table: every frame says "Table not found", or a table cut off at the
    area's border is fitted (``table_whole``). After ``NO_TABLE_SECONDS`` of
    that, the table is looked for in the whole mirror window, at most once
    every ``RETRY_SECONDS`` while it stays missing (menus and the game's
    full-screen pictures show no table: nothing is found, nothing moves).
    """
    NO_TABLE_SECONDS = 1.0
    RETRY_SECONDS = 3.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.missing_since: float | None = None
        self.tried_at = float("-inf")

    def seen(self, whole_table: bool, now: float):
        """Record whether the last analysed frame showed the whole table."""
        if whole_table:
            self.missing_since = None
        elif self.missing_since is None:
            self.missing_since = now

    def due(self, now: float) -> bool:
        return (self.missing_since is not None and now - self.missing_since >= self.NO_TABLE_SECONDS
                and now - self.tried_at >= self.RETRY_SECONDS)

    def tried(self, now: float):
        self.tried_at = now


def table_inside(table: tuple[int, int, int, int], area: dict, slack: int = 2) -> bool:
    """Whether a table (physical x, y, w, h) lies within ``area`` (physical rect dict)."""
    x, y, w, h = table
    return (x >= area["left"] - slack and y >= area["top"] - slack
            and x + w <= area["left"] + area["width"] + slack and y + h <= area["top"] + area["height"] + slack)


def table_in_window(hwnd: int | None) -> tuple[int, int, int, int] | None:
    """The table in a window's whole picture, in physical screen px, or None."""
    if hwnd is None:
        return None
    picture = window_picture(hwnd)
    if picture is None:
        return None
    frame, left, top = picture
    table = find_table_bounds(frame)
    if table is None:
        return None
    x, y, width, height = table
    return left + x, top + y, width, height


class HudSignals(QObject):
    done = Signal(object, float)


class HudTask(QRunnable):
    """Read the game's top bar (``hud_reader``) away from the window thread.

    The bar lies above the guide's area, so it is a grab of its own: the
    strip above the table from the mirror window's own picture (else the
    screen; the guide is not drawn there), ~10 ms every half second.
    ``table`` is the table in physical screen px.
    """
    def __init__(self, hwnd: int | None, table: tuple, asked_at: float):
        super().__init__()
        self.hwnd = hwnd
        self.table = table
        self.asked_at = asked_at
        self.signals = HudSignals()

    def run(self):
        hud = hud_reader.Hud()
        try:
            x, y, w, h = strip_rect(self.table)
            if w > 0 and h > 0:
                region = {"left": x, "top": y, "width": w, "height": h}
                strip = None
                if self.hwnd is not None:
                    strip = _window_capture_for_this_thread(self.hwnd).grab(region)
                if strip is None:
                    shot = _capture_for_this_thread().grab(region)
                    strip = cv2.cvtColor(np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4),
                                         cv2.COLOR_BGRA2BGR)
                tx, ty, tw, th = self.table
                hud = read_hud(strip, (tx - x, ty - y, tw, th))
        except Exception:
            hud = hud_reader.Hud()
        self.signals.done.emit(hud, self.asked_at)


class RefitSignals(QObject):
    done = Signal(object)


class RefitTask(QRunnable):
    """Look for the table outside the guide's area, away from the window thread.

    In the mirror window's own picture when the mirror is known by title
    (only there: a pool video on another monitor must not pull the guide
    away); otherwise in the whole desktop with the guide removed, as Fit
    table does. A fit on a 2560 px picture takes ~0.2 s.
    """
    def __init__(self, hwnd: int | None, plan: GrabPlan | None):
        super().__init__()
        self.hwnd = hwnd
        self.plan = plan
        self.signals = RefitSignals()

    def run(self):
        table = None
        try:
            if self.hwnd is not None:
                table = table_in_window(self.hwnd)
            elif self.plan is not None:
                frame = grab_clean(_capture_for_this_thread(), self.plan)
                found = None if frame is None else find_table_bounds(frame)
                if found is not None:
                    table = (self.plan.region["left"] + found[0], self.plan.region["top"] + found[1],
                             found[2], found[3])
        except Exception:
            table = None
        self.signals.done.emit(table)


class SnapSignals(QObject):
    done = Signal(str, object)   # folder (empty when it failed), files or the error


class SnapTask(QRunnable):
    """Save a snapshot (``snapshot``) away from the window thread: the mirror
    window's own picture, the guide's area on screen with the guide drawn
    (``area``, physical px) and ``info``."""
    def __init__(self, hwnd: int | None, area: dict | None, info: dict):
        super().__init__()
        self.hwnd = hwnd
        self.area = area
        self.info = info
        self.signals = SnapSignals()

    def run(self):
        try:
            game = screen = None
            if self.hwnd is not None:
                got = window_picture(self.hwnd)
                if got is not None:
                    game = got[0]
                    self.info["mirror_window"] = [got[1], got[2], game.shape[1], game.shape[0]]
            if self.area is not None and self.area["width"] > 0 and self.area["height"] > 0:
                shot = _capture_for_this_thread().grab(self.area)
                screen = cv2.cvtColor(np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4),
                                      cv2.COLOR_BGRA2BGR)
            folder = snapshot.new_folder()
            self.signals.done.emit(str(folder), snapshot.save(folder, {"game": game, "screen": screen}, self.info))
        except Exception as error:
            self.signals.done.emit("", str(error))


class Overlay(QWidget):
    def __init__(self):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.settings = QSettings("Codex", "PoolPracticeOverlay")
        # The earlier geometry was saved against a smaller AirPlay window. Use
        # a fresh key so the current full-screen mirror starts over the whole
        # table once, then remember the user's later adjustments.
        saved_geometry = self.settings.value("overlay/geometry_v2")
        if not saved_geometry or not self.restoreGeometry(saved_geometry):
            # Match the complete table visible in the current 1808x1080 mirror.
            self.setGeometry(308, 280, 1190, 660)
        self.active = False
        self.adjusting = True
        self.detection = Detection()
        self.guide_style = load_guide_style(self.settings)
        self._drag = None
        self._resize = False
        # What the last paintEvent drew, so analysis can subtract exactly that.
        self._painted = None
        self.painted_at = 0.0
        # Recent drawings, oldest first, each with the time it was replaced
        # (None for the current one): the compositor may still show a replaced one.
        self._paint_history: list[list] = []
        self.setWindowTitle("Pool Practice Guide")
        self.show()
        self._allow_capture()

    def _allow_capture(self):
        """Keep the guide in screenshots, recordings and screen shares.

        WDA_NONE explicitly; the analysis removes the guide's own pixels with
        ``remove_overlay`` instead of hiding the window from capture.
        """
        if sys.platform == "win32":
            try:
                ctypes.windll.user32.SetWindowDisplayAffinity(int(self.winId()), 0x00000000)
            except Exception:
                pass

    def scale(self) -> float:
        screen = self.screen()
        return float(screen.devicePixelRatio()) if screen else 1.0

    def capture_rect(self) -> dict:
        """The overlay's area in physical screen pixels (what mss captures)."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        return logical_to_physical(self.geometry(), screen)

    def render_layer(self) -> np.ndarray | None:
        """Pixels the overlay currently shows on screen, or None if it is hidden."""
        if not self.isVisible() or self._painted is None:
            return None
        detection, adjusting, active, width, height, ui_scale, style = self._painted
        return render_guide_layer(detection, width, height, adjusting, active, ui_scale, style)

    def set_style(self, style: GuideStyle):
        """Change how the guide looks and remember it for the next start."""
        self.guide_style = style
        save_guide_style(self.settings, style)
        self.update()

    def set_active(self, active: bool):
        self.active = active
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not self.adjusting)
        self.update()

    def set_adjusting(self, adjusting: bool):
        self.adjusting = adjusting
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not adjusting)
        self.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus, not adjusting)
        self.show()
        if not adjusting:
            self.settings.setValue("overlay/geometry_v2", self.saveGeometry())
        self.update()

    def closeEvent(self, event):
        self.settings.setValue("overlay/geometry_v2", self.saveGeometry())
        super().closeEvent(event)

    def mousePressEvent(self, e):
        if not self.adjusting or e.button() != Qt.MouseButton.LeftButton:
            return
        self._resize = e.position().x() > self.width()-26 and e.position().y() > self.height()-26
        self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if not self.adjusting or self._drag is None:
            return
        p = e.globalPosition().toPoint()
        if self._resize:
            self.resize(max(300, p.x()-self.x()), max(200, p.y()-self.y()))
        else:
            self.move(p-self._drag)

    def mouseReleaseEvent(self, e):
        self._drag = None
        self._resize = False

    def paintEvent(self, _):
        # Detection coordinates are physical capture pixels; draw in that space
        # so the guide lines up at any Windows display scaling.
        scale = self.scale()
        width, height = round(self.width() * scale), round(self.height() * scale)
        p = QPainter(self)
        p.scale(1 / scale, 1 / scale)
        style = self.guide_style
        paint_guide(p, self.detection, width, height, self.adjusting, self.active, scale, style)
        p.end()
        # The style is part of what was painted: the subtracted layer must match it.
        painted = (self.detection, self.adjusting, self.active, width, height, scale, style)
        now = time.monotonic()
        if self._painted is None or painted != self._painted:
            if self._paint_history:
                self._paint_history[-1][1] = now
            self._paint_history = self._paint_history[-3:] + [[painted, None]]
        self._painted = painted
        self.painted_at = now

    # How long a replaced drawing may still be on screen (measured up to
    # ~70 ms; a little wider to be safe, each extra candidate costs ~3 ms).
    REPLACED_VISIBLE = .12

    def recent_paints(self) -> list:
        """Drawings that may be on screen right now, newest first."""
        if not self.isVisible() or self._painted is None:
            return []
        now = time.monotonic()
        paints = [self._painted]
        for painted, replaced_at in reversed(self._paint_history[:-1]):
            if replaced_at is None or now - replaced_at > self.REPLACED_VISIBLE:
                break
            paints.append(painted)
        return paints


def _swatch(name: str) -> QIcon:
    pixmap = QPixmap(14, 14)
    pixmap.fill(QColor(*GUIDE_COLOURS[name]))
    return QIcon(pixmap)


class GuideSettings(QDialog):
    """Colours, thickness and bounce for the guide; changes show at once and are saved."""

    def __init__(self, overlay, parent=None, on_change=None):
        super().__init__(parent)
        self.setWindowTitle("Guide style")
        self.overlay = overlay
        self.on_change = on_change
        self.colour_boxes = {}
        form = QFormLayout()
        for which, label in (("aim", "Aim line (cue ball → ghost)"), ("object", "Object ball path"),
                             ("cue", "Cue ball after impact")):
            box = QComboBox()
            for name in GUIDE_COLOURS:
                box.addItem(_swatch(name), name.capitalize(), name)
            box.currentIndexChanged.connect(self.apply)
            self.colour_boxes[which] = box
            form.addRow(label, box)
        self.thickness = QComboBox()
        for name, value in GUIDE_THICKNESS.items():
            self.thickness.addItem(name, value)
        self.thickness.currentIndexChanged.connect(self.apply)
        form.addRow("Line thickness", self.thickness)
        self.bounce = QCheckBox("Show the path after a cushion bounce")
        self.bounce.toggled.connect(self.apply)
        form.addRow("Length", self.bounce)
        reset = QPushButton("Reset to default"); reset.clicked.connect(lambda: self.show_style(DEFAULT_STYLE, apply=True))
        note = QLabel("Opacity stays fixed so the guide can be removed from screen captures. "
                      "White is not offered because the game's own lines are white.")
        note.setWordWrap(True); note.setStyleSheet("color:#667085")
        layout = QVBoxLayout(self); layout.addLayout(form); layout.addWidget(reset); layout.addWidget(note)
        self.show_style(overlay.guide_style)

    def show_style(self, style: GuideStyle, apply: bool = False):
        widgets = list(self.colour_boxes.values()) + [self.thickness, self.bounce]
        for widget in widgets:
            widget.blockSignals(True)
        for which, box in self.colour_boxes.items():
            box.setCurrentIndex(box.findData(getattr(style, f"{which}_colour")))
        self.thickness.setCurrentIndex(self.thickness.findData(style.thickness))
        self.bounce.setChecked(style.show_bounce)
        for widget in widgets:
            widget.blockSignals(False)
        if apply:
            self.apply()

    def current_style(self) -> GuideStyle:
        return GuideStyle(self.colour_boxes["aim"].currentData(), self.colour_boxes["object"].currentData(),
                          self.colour_boxes["cue"].currentData(), float(self.thickness.currentData()),
                          self.bounce.isChecked())

    def apply(self, *_):
        self.overlay.set_style(self.current_style())
        if self.on_change:
            self.on_change()


class Control(QMainWindow):
    # Results from the analysis process arrive on a reader thread; this signal
    # hands them to the window thread.
    process_result = Signal(object)

    def __init__(self):
        super().__init__()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setWindowTitle("Pool Practice Overlay")
        self.setMinimumWidth(350)
        self.overlay = Overlay()
        self.capture = mss.MSS()
        self.last_thumbnail = None
        self.analysis_pending = False
        self.analysis_task = None
        self.thread_pool = QThreadPool.globalInstance()
        self.tracker = ShotTracker()
        self.cue_tracker = CueTracker()
        self.stabilizer = GuideStabilizer()
        self._stabilized_rect = None
        self._mirror_hwnd: int | None = None
        # Analysis in its own process while a mirror window can be captured.
        self.process: AnalysisProcess | None = None
        self._process_job = None
        self._generation = 0
        self._job_geometry = QRect()
        self._window_failed_at = -1e9
        self._no_table_count = 0
        self.process_result.connect(self._process_message)
        self._mirror_checked_at = 0.0
        self._mirror_overlay: dict | None = None
        self._analysed_at: list[float] = []
        # Finds the table again when the guide's area stops showing it.
        self.refit_watch = RefitWatch()
        self._refit_pending = False
        self._refit_task = None
        self.label = QLabel("Position the guide over the complete pool table, then enable it.")
        self.label.setWordWrap(True)
        self.toggle = QPushButton("Enable guide")
        self.adjust = QPushButton("Finish positioning")
        self.fit = QPushButton("Fit table")
        self.simulator = QPushButton("Shot simulator")
        self.simulator.clicked.connect(self.open_simulator)
        self.simulator_window = None
        self.screenshot_test = QPushButton("Test a screenshot")
        self.screenshot_test.clicked.connect(self.open_screenshot_tester)
        self.screenshot_window = None
        self.synthetic = QPushButton("Synthetic test table")
        self.synthetic.setToolTip("A generated pool table with a white aim guide, for checking the overlay "
                                  "without AirPlay. Space or → shows the next shot.")
        self.synthetic.clicked.connect(self.open_synthetic_table)
        self.synthetic_window = None
        self.redetect = QPushButton("Re-detect")
        self.redetect.setEnabled(False)
        self.style_button = QPushButton("Guide style…")
        self.style_button.setToolTip("Line colours, thickness and length. Saved for the next start.")
        self.style_button.clicked.connect(self.open_guide_settings)
        self.style_window = None
        # Shot recommendations. The game's top bar (read twice a second,
        # ``hud_reader``) tells practice from a two-player game, whose turn it
        # is and which balls the player has left. In practice they show while
        # this switch is on (on at start); in a two-player game only with the
        # second switch, turned on for a game against a friend or a bot, never
        # a ranked online game (the screen cannot tell them apart); it turns
        # itself off when a new game starts.
        self.recommend = QCheckBox("Recommend shots in practice")
        self.recommend.setChecked(True)
        self.recommend.setToolTip("Draws the best straight pots, numbered, with the chance they go in. Line the "
                                  "game's aim up on one: it turns green.")
        self.recommend.toggled.connect(self._recommend_toggled)
        self.recommend_game = QCheckBox("… and in this game (a friend or a bot, never ranked)")
        self.recommend_game.setToolTip("Only on your turn, read from the game's top bar. Open table: every ball but "
                                       "the 8; on the 8: only the 8. Turns itself off when a new game starts.")
        self.recommend_game.toggled.connect(self._recommend_toggled)
        self.advisor = ShotAdvisor()
        self.hud_watch = HudWatch()
        self._hud_pending = False
        self._hud_task = None
        self._status = None     # the status line's analysis part (the bar's reading follows it)
        # The bar is read on its own timer: the analysis skips frames whose
        # table area did not change, but the bar changes without it.
        self.hud_timer = QTimer(self)
        self.hud_timer.setInterval(int(HudWatch.READ_SECONDS * 1000))
        self.hud_timer.timeout.connect(self._hud_tick)
        self.hud_timer.start()
        # The snapshot key (F9) works anywhere in Windows, also with the
        # mirror window in front: Windows sends WM_HOTKEY to this window.
        self._snap_task = None
        self._snap_note: tuple[str, float] | None = None
        self._snap_key = snapshot.register_key(int(self.winId()))
        self.snap_label = QLabel(
            f"{snapshot.SNAP_KEY_NAME}: save a snapshot for a bug report (outputs\\snaps)" if self._snap_key
            else f"{snapshot.SNAP_KEY_NAME} is taken by another program: no snapshot key")
        self.snap_label.setStyleSheet("color:#667085")
        self.toggle.clicked.connect(self.toggle_guide)
        self.adjust.clicked.connect(self.toggle_adjust)
        self.fit.clicked.connect(self.fit_table)
        self.redetect.clicked.connect(self.redetect_now)
        row = QHBoxLayout(); row.addWidget(self.toggle); row.addWidget(self.adjust); row.addWidget(self.fit)
        layout = QVBoxLayout(); layout.addWidget(QLabel("Miniclip 8 Ball Pool · practice overlay")); layout.addLayout(row)
        layout.addWidget(self.simulator)
        layout.addWidget(self.screenshot_test)
        layout.addWidget(self.synthetic)
        tools = QHBoxLayout(); tools.addWidget(self.redetect); tools.addWidget(self.style_button)
        layout.addLayout(tools); layout.addWidget(self.recommend); layout.addWidget(self.recommend_game)
        layout.addWidget(self.label)
        layout.addWidget(self.snap_label)
        note = QLabel("Visual estimates only. No gameplay inputs are sent.")
        note.setStyleSheet("color:#667085")
        layout.addWidget(note)
        root = QWidget(); root.setLayout(layout); self.setCentralWidget(root)
        # Frames are analysed back to back (each finished analysis starts the
        # next one); this timer only restarts the chain after a pause.
        self.timer = QTimer(self); self.timer.setInterval(100); self.timer.timeout.connect(self.analyze)
        self.resize(420, 190)
        # Keep the controls in the black letterbox area above the table so
        # they cannot hide cue/object balls from the screen analysis.
        self.move(12, 18)
        QTimer.singleShot(700, self.fit_table)

    def open_simulator(self):
        if self.simulator_window is None:
            self.simulator_window=ShotSimulator()
            self.simulator_window.closed.connect(self.restore_overlay)
        self.suspend_overlay()
        self.simulator_window.show();self.simulator_window.raise_();self.simulator_window.activateWindow()

    def open_synthetic_table(self):
        """Open a generated table to try the live overlay without a phone.

        The overlay stays visible (that is the point): press Fit table, then
        Enable guide, and compare the guide with the white game-style lines.
        """
        import random
        import fake_game
        if self.synthetic_window is None:
            screen = QGuiApplication.primaryScreen().availableGeometry()
            width = int(min(1836, screen.width() * .85))
            self.synthetic_window = fake_game.make_table_window(seed=random.randint(0, 10 ** 6),
                                                                interval_ms=4000, width=width)
            self.synthetic_window.move(screen.x() + (screen.width() - width) // 2,
                                       screen.y() + max(0, (screen.height() - int(width * .6)) // 2))
        self.synthetic_window.show()
        self.synthetic_window.raise_()
        self.label.setText("Synthetic test table open · press Fit table, then Enable guide")

    def open_guide_settings(self):
        if self.style_window is None:
            self.style_window = GuideSettings(self.overlay, self, on_change=self._style_changed)
        self.style_window.show(); self.style_window.raise_(); self.style_window.activateWindow()

    def _style_changed(self):
        if self.screenshot_window is not None:
            self.screenshot_window.canvas.guide_style = self.overlay.guide_style
            self.screenshot_window.canvas.update()

    def open_screenshot_tester(self):
        if self.screenshot_window is None:
            self.screenshot_window = ScreenshotTester()
            self.screenshot_window.closed.connect(self.restore_overlay)
        # The tester draws exactly what the live guide would, in the same style.
        self.screenshot_window.canvas.guide_style = self.overlay.guide_style
        self.screenshot_window.canvas.update()
        self.suspend_overlay()
        self.screenshot_window.show(); self.screenshot_window.raise_(); self.screenshot_window.activateWindow()

    def suspend_overlay(self):
        self.overlay.hide()
        if self.overlay.active:
            self.timer.stop()

    def restore_overlay(self):
        self.overlay.show()
        self.overlay.raise_()
        if self.overlay.active:
            self.timer.start()
            self.analyze()

    def _grab_plan(self, region: dict) -> GrabPlan:
        panel = None
        if self.isVisible() and not self.isMinimized():
            panel = logical_to_physical(self.frameGeometry(), self.screen() or QGuiApplication.primaryScreen())
        overlay = self.overlay.capture_rect()
        return GrabPlan(region, overlay, panel, self.overlay.recent_paints(), self._mirror_window(overlay))

    # How often to look again for the window under the guide (it is cheap to
    # check that the known one still exists, but a full search walks every window).
    MIRROR_SEARCH_SECONDS = 1.0

    def _mirror_window(self, overlay: dict) -> int | None:
        """The mirror window under the guide, if window capture is allowed."""
        if os.environ.get("POOL_OVERLAY_SCREEN_CAPTURE"):
            return None  # force the old screen capture (for comparisons)
        now = time.monotonic()
        if now - self._mirror_checked_at > self.MIRROR_SEARCH_SECONDS or self._mirror_overlay != overlay:
            self._mirror_checked_at, self._mirror_overlay = now, dict(overlay)
            try:
                self._mirror_hwnd = window_under(overlay)
            except Exception:
                self._mirror_hwnd = None
        return self._mirror_hwnd

    def _grab_without_overlay(self, region: dict) -> np.ndarray | None:
        """Capture ``region`` (physical pixels) and undo the guide's own drawing.

        Returns None when the capture matches none of the overlay's recent
        drawings, so the subtraction would not match what the screen shows.
        """
        return grab_clean(self.capture, self._grab_plan(region))

    def _place_overlay_on_table(self, x: int, y: int, width: int, height: int):
        """Cover a table found at a physical desktop rect, plus a pocket margin.

        The margin keeps the six pockets inside each analysis frame, so every
        frame refits the table from its pockets instead of the felt colour.
        """
        margin = round(width * .06)
        desktop = self.capture.monitors[0]
        left = max(desktop["left"], x - margin)
        top = max(desktop["top"], y - margin)
        right = min(desktop["left"] + desktop["width"], x + width + margin)
        bottom = min(desktop["top"] + desktop["height"], y + height + margin)
        self.overlay.setGeometry(physical_to_logical(left, top, right - left, bottom - top))
        self.overlay.settings.setValue("overlay/geometry_v2", self.overlay.saveGeometry())
        self.overlay.update()
        self.refit_watch.reset()

    def fit_table(self):
        """Find the table (in the mirror window, else on the full desktop) and resize the guide around it."""
        if time.monotonic() - self.overlay.painted_at < PAINT_SETTLE:
            QTimer.singleShot(100, self.fit_table)
            return
        try:
            # The mirror window's own picture first: no guide in it, and a
            # pool picture on another monitor cannot be taken for the table.
            table = table_in_window(find_mirror_window())
            if table is not None:
                self._place_overlay_on_table(*table)
                self.label.setText("Table fitted · finish positioning, then enable the guide")
                if self.overlay.active:
                    self.last_thumbnail = None
                    QTimer.singleShot(150, self.analyze)
                return
            desktop = self.capture.monitors[0]
            frame = self._grab_without_overlay(desktop)
            if frame is None:
                QTimer.singleShot(100, self.fit_table)
                return
            table = find_table_bounds(frame)
            if table is None:
                if self._fit_airplay_layout():
                    self.label.setText("Table fitted to AirPlay view · check alignment, then enable guide")
                else:
                    self.label.setText("Table not found on screen · move the mirrored pool table into view")
                return
            x, y, width, height = table
            self._place_overlay_on_table(desktop["left"] + x, desktop["top"] + y, width, height)
            self.label.setText("Table fitted · finish positioning, then enable the guide")
            if self.overlay.active:
                self.last_thumbnail = None
                QTimer.singleShot(150, self.analyze)
        except Exception as exc:
            if self._fit_airplay_layout():
                self.label.setText("Table fitted to AirPlay view · check alignment, then enable guide")
                if self.overlay.active:
                    QTimer.singleShot(150, self.analyze)
            else:
                self.label.setText(f"Could not fit table: {exc}")

    def _fit_airplay_layout(self) -> bool:
        """Fallback fit for the known UxPlay window when desktop capture fails."""
        if sys.platform != "win32":
            return False
        try:
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            class RECT(ctypes.Structure):
                _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                            ("right", ctypes.c_long), ("bottom", ctypes.c_long)]
            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
            user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
            user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
            user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
            user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(POINT)]
            found = []
            enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            def visit(hwnd, _):
                size = user32.GetWindowTextLengthW(hwnd)
                if size:
                    title = ctypes.create_unicode_buffer(size + 1)
                    user32.GetWindowTextW(hwnd, title, size + 1)
                    if title.value in ("AirPlay Video Stream", "uxplay-windows") and not user32.IsIconic(hwnd):
                        found.append(hwnd)
                return True
            user32.EnumWindows(enum_proc(visit), 0)
            if not found:
                return False
            valid=[]
            for hwnd in found:
                client=RECT()
                if user32.GetClientRect(hwnd,ctypes.byref(client)):
                    width,height=client.right-client.left,client.bottom-client.top
                    if width>=900 and height>=500:valid.append((width*height,hwnd,width,height))
            if not valid:return False
            _,hwnd,width,height=max(valid,key=lambda item:item[0])
            origin = POINT(0, 0)
            if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
                return False
            # UxPlay's Miniclip view places the felt inside fixed dark side
            # panels. These proportions follow the visible 2:1 playing area.
            x, y = origin.x + int(width*.205), origin.y + int(height*.225)
            table_w, table_h = int(width*.594), int(height*.642)
            # Win32 client rects are physical pixels, like the mss capture.
            self._place_overlay_on_table(x, y, table_w, table_h)
            return True
        except Exception:
            return False

    def toggle_guide(self):
        active = not self.overlay.active
        if active and self.overlay.adjusting:
            self.overlay.set_adjusting(False)
            self.adjust.setText("Adjust overlay")
        self.overlay.set_active(active)
        self.toggle.setText("Disable guide" if active else "Enable guide")
        self.redetect.setEnabled(active)
        self.refit_watch.reset()
        if active:
            self.last_thumbnail = None
            self.analyze(); self.timer.start()
        else:
            self.timer.stop(); self.last_thumbnail = None; self.overlay.detection = Detection(note="Guide is off")
            self.cue_tracker.reset(); self.stabilizer.reset(); self.tracker = ShotTracker()
            self._pause_process(); self._generation += 1
            self.overlay.update(); self.label.setText("Guide is off")

    def toggle_adjust(self):
        adjusting = not self.overlay.adjusting
        self.overlay.set_adjusting(adjusting)
        self.adjust.setText("Finish positioning" if adjusting else "Adjust overlay")

    def analyze(self):
        if not self.overlay.active:
            self._pause_process()
            return
        if self.overlay.adjusting:
            self._pause_process()
            self.label.setText("Positioning mode · analysis paused")
            return
        self._maybe_refit()
        if self._use_process(self.overlay.capture_rect()):
            return
        self._pause_process()
        if self.analysis_pending:
            return
        # No waiting for the compositor after a repaint: the worker checks
        # which recent drawing the capture shows and subtracts that one.
        try:
            # Capture in physical pixels; detection coordinates stay in that
            # space and the overlay paints in it too (see Overlay.paintEvent).
            plan = self._grab_plan(self.overlay.capture_rect())
            self.analysis_pending = True
            self.analysis_task = AnalysisTask(plan, self.overlay.geometry(), self.tracker, self.last_thumbnail)
            self.analysis_task.signals.completed.connect(self._analysis_completed)
            self.analysis_task.signals.skipped.connect(self._analysis_skipped)
            self.analysis_task.signals.failed.connect(self._analysis_failed)
            self.thread_pool.start(self.analysis_task)
        except Exception as exc:
            self.analysis_pending = False
            self.label.setText(f"Screen capture failed: {exc}")

    # After the mirror window gave no picture (or no table), use screen capture this long.
    WINDOW_RETRY_SECONDS = 2.0
    NO_TABLE_FRAMES = 15

    def _use_process(self, overlay: dict) -> bool:
        """Keep the analysis process working on the mirror window; False if it cannot."""
        if os.environ.get("POOL_OVERLAY_NO_PROCESS"):
            return False
        if time.monotonic() - self._window_failed_at < self.WINDOW_RETRY_SECONDS:
            return False
        hwnd = self._mirror_window(overlay)
        if hwnd is None:
            return False
        if self.process is None or not self.process.alive():
            try:
                self.process = AnalysisProcess(self.process_result.emit)
            except Exception as exc:
                self.process = None
                self._window_failed_at = time.monotonic()
                self.label.setText(f"Analysis process failed to start: {exc}")
                return False
            self._process_job = None
        job = (hwnd, tuple(sorted(overlay.items())))
        if job != self._process_job:
            if self._process_job is None or self._process_job[1] != job[1]:
                # New area (or a fresh start): old coordinates no longer apply.
                self._generation += 1
                self._job_geometry = QRect(self.overlay.geometry())
                self.stabilizer.reset()
            self.process.send_job(hwnd, overlay, self._generation)
            self._process_job = job
        return True

    def _pause_process(self):
        if self.process is not None and self._process_job is not None:
            self.process.pause()
        self._process_job = None

    def _process_message(self, message):
        kind, generation = message[0], message[1]
        if generation != self._generation or self._process_job is None:
            return  # from before a Re-detect, a move, or a pause
        if kind == "detection":
            detection = message[2]
            # The captured window shows no table for a second: probably not the
            # mirror (another app's window under the guide). Screen capture
            # sees what the player sees, so use that for a while.
            self._no_table_count = 0 if detection.table is not None else self._no_table_count + 1
            if self._no_table_count >= self.NO_TABLE_FRAMES:
                self._no_table_count = 0
                self._window_failed_at = time.monotonic()
                self._pause_process()
                self.analyze()
                return
            if self.overlay.active and not self.overlay.adjusting and self.overlay.geometry() == self._job_geometry:
                self._show(detection, self._job_geometry, "window capture")
        elif kind == "no picture":
            # The mirror window gives no picture: screen capture for a while.
            self._window_failed_at = time.monotonic()
            self._process_job = None
            self.analyze()
        elif kind == "failed" and self.overlay.active:
            self.label.setText(f"Image analysis failed: {message[2]}")

    def redetect_now(self):
        """Find the table and every ball again on the next frame."""
        self._generation += 1
        self._process_job = None
        self.tracker = ShotTracker()
        self.last_thumbnail = None
        self.analyze()

    # Pause before trying again when a frame was skipped (screen unchanged or
    # mid-update), so an idle table does not keep a CPU core busy.
    IDLE_RETRY_MS = 16

    def _next_frame(self, delay_ms: int = 0):
        if self.overlay.active and not self.overlay.adjusting:
            QTimer.singleShot(delay_ms, self.analyze)

    def _analysis_skipped(self):
        self.analysis_pending = False
        self.analysis_task = None
        self._next_frame(self.IDLE_RETRY_MS)

    def _analysis_completed(self, detection: Detection, geometry: QRect, thumbnail, source: str = ""):
        self.analysis_pending = False
        self.analysis_task = None
        if not self.overlay.active or self.overlay.adjusting or self.overlay.geometry() != geometry:
            return
        self.last_thumbnail = thumbnail
        self._show(detection, geometry, source)
        self._next_frame()

    def _maybe_refit(self):
        """No table in the guide's area for a while: look for it outside (``RefitWatch``)."""
        now = time.monotonic()
        if self._refit_pending or not self.overlay.active or self.overlay.adjusting \
                or not self.refit_watch.due(now):
            return
        self.refit_watch.tried(now)
        hwnd = find_mirror_window()
        plan = None if hwnd is not None else self._grab_plan(self.capture.monitors[0])
        task = RefitTask(hwnd, plan)
        task.signals.done.connect(self._refit_done)
        self._refit_pending = True
        self._refit_task = task  # keep its signals alive until it reports
        self.thread_pool.start(task)

    def _refit_done(self, table):
        self._refit_pending = False
        self._refit_task = None
        if table is None or not self.overlay.active or self.overlay.adjusting:
            return
        if table_inside(table, self.overlay.capture_rect()):
            return  # already looking there: the table is hidden for another reason
        self._place_overlay_on_table(*table)
        self.label.setText("Table moved · guide fitted to it again")
        self.last_thumbnail = None
        # The mirror window was right, only the area was wrong: back to
        # window capture at once rather than after the screen-capture spell.
        self._no_table_count = 0
        self._window_failed_at = -1e9
        self.analyze()

    def _show(self, detection: Detection, geometry: QRect, source: str):
        """Steady the new detection and draw it (shared by both analysis paths)."""
        area = self.overlay.capture_rect()
        self.refit_watch.seen(table_whole(detection.table, area["width"], area["height"]), time.monotonic())
        detection = self.cue_tracker.update(detection, geometry)
        if geometry.getRect() != self._stabilized_rect:
            # The overlay moved or was resized: old coordinates no longer apply.
            self.stabilizer.reset()
            if self._stabilized_rect is not None:
                self.tracker = ShotTracker()
            self._stabilized_rect = geometry.getRect()
        now = time.monotonic()
        if self._recommending():
            self._read_hud(detection, now)
        recommendations = self._recommendations_for(detection, now)
        if recommendations is not None:
            detection.recommendations = recommendations
        before = self.stabilizer.shown
        if before is not None and bool(getattr(before, "recommendations", None)) != bool(detection.recommendations):
            # Recommendations came or went (the turn passed, the bar was read):
            # draw this frame even if the shot itself is unchanged.
            self.stabilizer.reset()
        shown = self.stabilizer.update(detection)
        # Analysed frames in the last second, shown so the speed is visible.
        self._analysed_at = [t for t in self._analysed_at if now - t < 1.0] + [now]
        self._status = f"{shown.note} · {len(self._analysed_at)} updates/s · {source}"
        self._show_status(now)
        # Same shot as on screen: no repaint, so the guide stays perfectly still.
        if shown is not self.overlay.detection:
            self.overlay.detection = shown
            # Paint now rather than later, so the next capture's plan already
            # knows this drawing (the screen may show it by then).
            self.overlay.repaint()

    def _recommending(self) -> bool:
        return self.recommend.isChecked() or self.recommend_game.isChecked()

    def _recommendations_for(self, detection: Detection, now: float):
        """The shots to draw with ``detection``, or None (switched off, not
        allowed here, no cue ball, or not the player's shot). Also with no
        aim line, as while the game asks for the pocket to be called first:
        the advisor then waits for the balls to stand still."""
        if not self._recommending() or detection is None or detection.cue is None:
            return None
        hud = self.hud_watch.current(now)
        if not recommend_allowed(hud, self.recommend.isChecked(), self.recommend_game.isChecked()):
            return None
        return self.advisor.update(detection, hud, now)

    def _show_status(self, now: float):
        if self._status is None:
            return
        bar = f" · {hud_reader.describe(self.hud_watch.current(now))}" if self._recommending() else ""
        if self._snap_note is not None and now < self._snap_note[1]:
            bar += f"\n{self._snap_note[0]}"
        self.label.setText(self._status + bar)

    # How long the status line says where a snapshot went.
    SNAP_NOTE_SECONDS = 6.0

    def nativeEvent(self, event_type, message):
        if snapshot.is_snap_message(message):
            self.save_snapshot()
            return True, 0
        return super().nativeEvent(event_type, message)

    def save_snapshot(self):
        """Save what the app sees and draws now (``snapshot``), off the window thread."""
        if self._snap_task is not None:
            return
        now = time.monotonic()
        area = self.overlay.capture_rect() if self.overlay.isVisible() else None
        hwnd = self._mirror_window(area) if area is not None else None
        if hwnd is None:
            try:
                hwnd = find_mirror_window(os.getpid())
            except Exception:
                hwnd = None
        detection = self.overlay.detection if self.overlay.active else None
        info = snapshot.describe(
            detection, self.hud_watch.current(now) if self._recommending() else None,
            guide_on=self.overlay.active, guide_area=area, status=self.label.text(),
            recommend_practice=self.recommend.isChecked(), recommend_game=self.recommend_game.isChecked())
        task = SnapTask(hwnd, area, info)
        task.signals.done.connect(self._snap_done)
        self._snap_task = task
        self._set_snap_note("Saving a snapshot…")
        self.thread_pool.start(task)

    def _snap_done(self, folder: str, result):
        self._snap_task = None
        if folder:
            shown = os.path.relpath(folder, snapshot.ROOT) if folder.startswith(str(snapshot.ROOT)) else folder
            self._set_snap_note(f"Snapshot saved: {shown} ({', '.join(result)})")
        else:
            self._set_snap_note(f"Snapshot failed: {result}")

    def _set_snap_note(self, text: str):
        now = time.monotonic()
        self._snap_note = (text, now + self.SNAP_NOTE_SECONDS)
        self.last_snapshot = text
        if self._status is not None:
            self._show_status(now)
        else:
            self.label.setText(text)

    def _refresh_recommendations(self):
        """Work the recommendations out again for the guide on screen: the
        bar's reading or a switch changed while the table stayed still, and
        no new frame would come to show it."""
        shown = self.overlay.detection
        if shown is None:
            return
        recommendations = self._recommendations_for(shown, time.monotonic()) if self.overlay.active else None
        if (recommendations or None) == (shown.recommendations or None):
            return
        new = dataclasses.replace(shown, recommendations=recommendations or None)
        if self.stabilizer.shown is shown:
            self.stabilizer.shown = new
        self.overlay.detection = new
        self.overlay.repaint()

    def _hud_tick(self):
        shown = self.overlay.detection
        if self.overlay.active and self._recommending() and shown is not None and shown.table is not None:
            self._read_hud(shown, time.monotonic())
            # The table area may not change while the game waits for the
            # pocket to be called: no new frame comes, so the balls standing
            # still long enough is noticed here.
            self._refresh_recommendations()

    def _read_hud(self, detection: Detection, now: float):
        """Start reading the top bar above the table when it is due."""
        if self._hud_pending or detection.table is None or not self.hud_watch.due(now):
            return
        area = self.overlay.capture_rect()
        x, y, w, h = detection.table
        task = HudTask(self._mirror_window(area), (area["left"] + x, area["top"] + y, w, h), now)
        task.signals.done.connect(self._hud_done)
        self.hud_watch.asked(now)
        self._hud_pending = True
        self._hud_task = task  # keep its signals alive until it reports
        self.thread_pool.start(task)

    def _hud_done(self, hud, asked_at: float):
        self._hud_pending = False
        self._hud_task = None
        now = time.monotonic()
        before = self.hud_watch.current(now)
        if self.hud_watch.update(hud, asked_at) and self.recommend_game.isChecked():
            # A new game: the friend-game switch was for the last one.
            self.recommend_game.setChecked(False)
        if self.hud_watch.current(now) != before:
            self._refresh_recommendations()
            if self.overlay.active:
                self._show_status(now)

    def _recommend_toggled(self, on: bool):
        """Show or hide the recommendations at once."""
        # (The bar's reading is kept: while both switches were off it was not
        # read, and a reading older than HudWatch.HOLD_SECONDS starts afresh.)
        self.advisor.reset()
        self.stabilizer.reset()
        self._refresh_recommendations()

    def _analysis_failed(self, message: str):
        self.analysis_pending = False
        self.analysis_task = None
        if self.overlay.active:
            self.label.setText(f"Image analysis failed: {message}")
            self._next_frame(100)

    def closeEvent(self, e):
        self.timer.stop()
        self.hud_timer.stop()
        if self._snap_key:
            snapshot.unregister_key(int(self.winId()))
            self._snap_key = False
        self.overlay.close()
        if self.synthetic_window is not None:
            self.synthetic_window.close()
        self.capture.close()
        if self.process is not None:
            self.process.stop()
        self.thread_pool.waitForDone(2000)
        close_captures()
        super().closeEvent(e)
