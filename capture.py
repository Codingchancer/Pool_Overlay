"""Guide drawing, overlay un-blending, and screen-coordinate helpers.

The guide is visible in screen captures, so every analysed frame contains it.
``remove_overlay`` subtracts the exact layer that was painted before detection."""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPoint, QPointF, QRect, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QFont, QImage, QGuiApplication, QPolygonF

from detector import Detection


# Every guide stroke stays at or below this opacity. The overlay is visible in
# screenshots and screen shares, so its own drawing is in every analysis frame.
# Partial opacity lets ``remove_overlay`` recover the game pixels underneath
# exactly instead of having to guess them.
GUIDE_ALPHA = 150
# Seconds to wait after an overlay repaint before reading the screen, so the
# desktop compositor is showing that repaint (the layer we subtract).
PAINT_SETTLE = .07

# Colours the user can pick for the guide lines. White and grey are left out on
# purpose: the detector reads Miniclip's own white lines, so the guide must
# never look like them, even where un-blending is not perfect.
GUIDE_COLOURS = {
    "cyan": (45, 225, 255),
    "yellow": (255, 210, 55),
    "magenta": (255, 70, 180),
    "green": (60, 230, 90),
    "orange": (255, 140, 40),
    "red": (240, 60, 60),
    "blue": (70, 120, 255),
    "purple": (170, 90, 255),
}
# Recommended shots (``shot_finder``): purple, green once the game's own aim
# lies on one. The best is drawn at RECOMMEND_ALPHA_BEST of the guide's
# opacity, the others fainter.
RECOMMEND_COLOUR = GUIDE_COLOURS["purple"]
RECOMMEND_ON_COLOUR = GUIDE_COLOURS["green"]
RECOMMEND_ALPHA_BEST = .8
RECOMMEND_ALPHA_OTHER = .45
GUIDE_THICKNESS = {"Thin": .75, "Normal": 1.0, "Thick": 1.5, "Extra thick": 2.0}


@dataclass(frozen=True)
class GuideStyle:
    """How the guide looks. Opacity is fixed (``GUIDE_ALPHA``) for un-blending."""
    aim_colour: str = "cyan"
    object_colour: str = "yellow"
    cue_colour: str = "magenta"
    thickness: float = 1.0
    show_bounce: bool = True

    def colour(self, which: str, alpha: int) -> QColor:
        name = getattr(self, f"{which}_colour")
        return QColor(*GUIDE_COLOURS.get(name, GUIDE_COLOURS[getattr(DEFAULT_STYLE, f"{which}_colour")]), alpha)


DEFAULT_STYLE = GuideStyle()


def load_guide_style(settings) -> GuideStyle:
    """Read the saved style from QSettings; unknown or broken values fall back to defaults."""
    def text(key, default):
        value = settings.value(f"guide/{key}", default)
        return value if isinstance(value, str) and value in GUIDE_COLOURS else default
    try:
        thickness = float(settings.value("guide/thickness", DEFAULT_STYLE.thickness))
    except (TypeError, ValueError):
        thickness = DEFAULT_STYLE.thickness
    if thickness not in GUIDE_THICKNESS.values():
        thickness = DEFAULT_STYLE.thickness
    bounce = settings.value("guide/show_bounce", DEFAULT_STYLE.show_bounce)
    if isinstance(bounce, str):
        bounce = bounce.lower() not in ("false", "0", "no")
    return GuideStyle(text("aim_colour", DEFAULT_STYLE.aim_colour),
                      text("object_colour", DEFAULT_STYLE.object_colour),
                      text("cue_colour", DEFAULT_STYLE.cue_colour),
                      thickness, bool(bounce))


def save_guide_style(settings, style: GuideStyle):
    settings.setValue("guide/aim_colour", style.aim_colour)
    settings.setValue("guide/object_colour", style.object_colour)
    settings.setValue("guide/cue_colour", style.cue_colour)
    settings.setValue("guide/thickness", style.thickness)
    settings.setValue("guide/show_bounce", style.show_bounce)


def paint_guide(p: QPainter, d: Detection, width: int, height: int, adjusting: bool,
                active: bool, ui_scale: float = 1.0, style: GuideStyle = DEFAULT_STYLE):
    """Draw the guide in detection (capture-pixel) coordinates.

    Shared by the live overlay, the offscreen layer used to undo the overlay's
    own pixels before analysis, and the screenshot tester, so all three match.
    """
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    a = GUIDE_ALPHA

    def pen(color, w, style=Qt.PenStyle.SolidLine):
        return QPen(color, w * ui_scale, style)

    if adjusting:
        p.fillRect(QRect(0, 0, width, height), QColor(20, 170, 170, 13))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(pen(QColor(45, 220, 205, a), 2, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(2, 2, width - 5, height - 5))
        p.setPen(pen(QColor(255, 255, 255, a), 1))
        font = QFont("Arial")
        font.setPixelSize(max(10, round(13 * ui_scale)))
        p.setFont(font)
        p.drawText(QPoint(round(14 * ui_scale), round(24 * ui_scale)),
                   "Drag to position · drag lower-right corner to resize")
        handle = 12 * ui_scale
        p.drawRect(QRectF(width - handle - 7 * ui_scale, height - handle - 7 * ui_scale, handle, handle))
    if not active:
        return
    if d.table:
        x, y, w, h = d.table
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(pen(QColor(60, 255, 180, 110), 2))
        p.drawRect(x, y, w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 220, 70, 110))
        for px, py in ((x, y), (x+w//2, y), (x+w, y), (x, y+h), (x+w//2, y+h), (x+w, y+h)):
            p.drawEllipse(QPointF(px, py), 6 * ui_scale, 6 * ui_scale)
    p.setBrush(Qt.BrushStyle.NoBrush)
    thick = style.thickness
    for bx, by, br, kind in d.balls or []:
        color = style.colour("aim", a) if kind == "cue" else QColor(255, 255, 255, 110)
        p.setPen(pen(color, 2 * thick if kind == "cue" else 2))
        # Ring just outside the ball so the ball itself stays clear.
        p.drawEllipse(QPointF(bx, by), br + 3, br + 3)
    # With a bank recommended the struck ball's path off its cushion, with a
    # kick the cue ball's, is drawn as strong as before the cushion: it is
    # what the player lines up against the recommended line.
    kinds = {getattr(shot, "kind", "straight") for shot in getattr(d, "recommendations", None) or []}
    for segments, color, line, width_px, strong in (
        (d.aim_segments, style.colour("aim", a), Qt.PenStyle.SolidLine, 3, "kick" in kinds),
        (d.object_segments, style.colour("object", a), Qt.PenStyle.SolidLine, 3, "bank" in kinds),
        (d.cue_segments, style.colour("cue", a), Qt.PenStyle.DashLine, 2.5, False),
    ):
        # Later segments are the path after a cushion bounce.
        for index, (start, end) in enumerate((segments or [])[:None if style.show_bounce or strong else 1]):
            segment_color = QColor(color)
            if index and not strong:
                segment_color.setAlpha(round(a * .75))
            p.setPen(pen(segment_color, width_px * thick, Qt.PenStyle.DashLine if index and not strong else line))
            p.drawLine(QPoint(*start), QPoint(*end))
    for bx, by, br in d.blockers or []:
        p.setPen(pen(QColor(255, 140, 40, a), 2, Qt.PenStyle.DotLine))
        p.drawEllipse(QPointF(bx, by), br + 5, br + 5)
    # The first ball in the way: where that ball goes (orange, like its
    # dotted ring) and where the moving ball deflects to (dash-dot in the
    # colour of the path it was on). Entry 0 follows the object path, entry 1
    # the cue path.
    limit = None if style.show_bounce else 1
    # Fainter than the main lines: they start on a ball that already has its
    # ring, blocker ring and a path end, and overlapping strokes add up; the
    # whole layer must stay under the opacity remove_overlay can undo.
    knock_alpha = round(a * .5)
    for segments in getattr(d, "knock_paths", None) or []:
        for start, end in (segments or [])[:limit]:
            p.setPen(pen(QColor(255, 140, 40, knock_alpha), 2.5 * thick, Qt.PenStyle.DashLine))
            p.drawLine(QPoint(*start), QPoint(*end))
    for index, segments in enumerate(getattr(d, "deflect_paths", None) or []):
        colour = style.colour("object" if index == 0 else "cue", knock_alpha)
        for start, end in (segments or [])[:limit]:
            p.setPen(pen(colour, 2 * thick, Qt.PenStyle.DashDotLine))
            p.drawLine(QPoint(*start), QPoint(*end))
    # The next ball along (a knock or deflect path runs into it, maybe after
    # a cushion): where it goes, dotted and fainter still, as it is the
    # least sure. No cushion outlines for these, to keep the table readable.
    for segments in getattr(d, "chain_paths", None) or []:
        for start, end in (segments or [])[:limit]:
            p.setPen(pen(QColor(255, 140, 40, round(a * .4)), 2.5 * thick, Qt.PenStyle.DotLine))
            p.drawLine(QPoint(*start), QPoint(*end))
    # Where a path meets a cushion, a thin ball outline: the path follows the
    # ball's centre, which turns one radius before the cushion, while the
    # outline shows the ball actually touching it.
    radii = [b[2] for b in d.balls or []]
    ball_r = sorted(radii)[len(radii) // 2] if radii else (d.cue[2] if d.cue else 0)
    outlines = [(d.aim_segments, style.colour("aim", round(a * .6))),
                (d.object_segments, style.colour("object", round(a * .6))),
                (d.cue_segments, style.colour("cue", round(a * .6)))]
    outlines += [(path, QColor(255, 140, 40, round(a * .5))) for path in getattr(d, "knock_paths", None) or []]
    outlines += [(path, style.colour("object" if index == 0 else "cue", round(a * .5)))
                 for index, path in enumerate(getattr(d, "deflect_paths", None) or [])]
    for segments, colour in outlines:
        p.setPen(pen(colour, 1.2))
        for cx_, cy_ in cushion_contacts((segments or [])[:limit], d.table, ball_r):
            p.drawEllipse(QPointF(cx_, cy_), ball_r, ball_r)
    if d.target:
        tx, ty, tr = d.target
        p.setPen(pen(style.colour("object", a), 3 * thick))
        p.drawEllipse(QPointF(tx, ty), tr + 5, tr + 5)
    paint_recommendations(p, d, ui_scale, thick)


def paint_recommendations(p: QPainter, d: Detection, ui_scale: float = 1.0, thick: float = 1.0):
    """Recommended shots, numbered best first: the ghost spot where the cue
    ball must touch the first ball (a ball-sized ring), the potted ball's line
    to the pocket (off its cushion in a bank), a faint line from the cue ball
    (off its cushion in a kick), in a combination the first ball's line to
    where it knocks the other in (a ring there too), and the chance it goes
    in with the kind of shot. A kick's path from the cue ball is as strong as
    the ball's, with a ring where it meets the cushion: there the game draws
    its own ring when aimed at the cushion. With ball in hand each shot has
    its own spot for the cue ball (``place``): a ball-sized ring with a cross,
    the cue ball's line from there, and the label beside it. The one the
    game's aim lies on is green, and the others fade.

    Drawn with ``CompositionMode_Source``: where lines cross (a shot's own,
    another shot's, the guide's) the pixel is the last line's, never the
    sum, so the layer stays as see-through as one line and the capture's
    un-blending (``remove_overlay``) stays exact. The best is drawn last, and
    each shot's faint lines before its strong ones."""
    shots = getattr(d, "recommendations", None) or []
    if not shots or d.cue is None:
        return
    any_on = any(shot.lined_up for shot in shots)
    font = QFont("Arial")
    font.setBold(True)
    font.setPixelSize(max(12, round(16 * ui_scale)))
    p.setFont(font)
    p.setBrush(Qt.BrushStyle.NoBrush)
    cx, cy = d.cue[0], d.cue[1]

    def line(points):
        p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))

    p.save()
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
    for rank, shot in reversed(list(enumerate(shots))):
        share = RECOMMEND_ALPHA_BEST if (shot.lined_up or (rank == 0 and not any_on)) else RECOMMEND_ALPHA_OTHER
        colour = QColor(*(RECOMMEND_ON_COLOUR if shot.lined_up else RECOMMEND_COLOUR), round(GUIDE_ALPHA * share))
        faint = QColor(colour)
        faint.setAlpha(round(GUIDE_ALPHA * share * .5))
        gx, gy = shot.ghost
        fx, fy, fr = getattr(shot, "first", None) or shot.ball
        kind = getattr(shot, "kind", "straight")
        place = getattr(shot, "place", None)
        # The cue ball's path from where it lies now (the shots stay while it
        # only jitters), by its cushion in a kick; with ball in hand from the
        # spot to put it on.
        start = place if place is not None else (cx, cy)
        cue_path = [start] + list(getattr(shot, "cue_path", ())[1:-1]) + [(gx, gy)]
        ball_path = getattr(shot, "ball_path", ()) or (shot.ball[:2], shot.pocket)
        first_path = getattr(shot, "first_path", ())
        kick = kind == "kick" and len(cue_path) > 2
        if first_path:
            p.setPen(QPen(faint, 1.5 * ui_scale * thick, Qt.PenStyle.DashLine))
            p.drawEllipse(QPointF(*first_path[-1]), fr, fr)
        p.setPen(QPen(colour if kick else faint, 1.5 * ui_scale * thick, Qt.PenStyle.DotLine))
        line(cue_path)
        p.setPen(QPen(colour, 2.5 * ui_scale * thick, Qt.PenStyle.DashLine))
        line(ball_path)
        if first_path:
            line(first_path)
        p.setPen(QPen(colour, 2 * ui_scale * thick, Qt.PenStyle.DashLine))
        p.drawEllipse(QPointF(gx, gy), fr, fr)
        if kick:
            p.drawEllipse(QPointF(*cue_path[1]), fr, fr)
        if place is not None:
            # Where to put the cue ball: its outline and a cross at its centre.
            px, py = place
            p.setPen(QPen(colour, 2 * ui_scale * thick))
            p.drawEllipse(QPointF(px, py), fr, fr)
            arm = fr * .45
            p.drawLine(QPointF(px - arm, py), QPointF(px + arm, py))
            p.drawLine(QPointF(px, py - arm), QPointF(px, py + arm))
        p.setPen(QPen(colour, 1))
        percent = round(100 * shot.chance)
        label = f"{rank + 1}  {percent}%" if percent >= 1 else f"{rank + 1}  <1%"
        label += {"bank": "  bank", "kick": "  kick", "combo": "  combo"}.get(kind, "")
        label += "  scratch?" if shot.scratch else ""
        if place is not None:
            # Beside the spot, away from the ghost it is aimed at.
            ox, oy = place[0] - gx, place[1] - gy
            ax, ay = place
        else:
            # Beside the ghost, away from the ball it touches.
            ox, oy = gx - fx, gy - fy
            ax, ay = gx, gy
        n = max(1e-6, (ox * ox + oy * oy) ** .5)
        p.drawText(QPointF(ax + ox / n * fr * 1.6 - 8 * ui_scale, ay + oy / n * fr * 1.6 + 5 * ui_scale), label)
    p.restore()


def cushion_contacts(segments, table, radius: float):
    """End points of ``segments`` where the ball touches a cushion: its
    centre one radius inside the cushion nose (the paths follow the centre)."""
    if not segments or not table or not radius:
        return []
    x, y, w, h = table
    limits = (x + radius, y + radius, x + w - radius, y + h - radius)
    points = []
    for _, (ex, ey) in segments:
        if min(abs(ex - limits[0]), abs(ey - limits[1]), abs(ex - limits[2]), abs(ey - limits[3])) <= 1.5:
            points.append((ex, ey))
    return points


def render_guide_layer(d: Detection, width: int, height: int, adjusting: bool, active: bool,
                       ui_scale: float = 1.0, style: GuideStyle = DEFAULT_STYLE) -> np.ndarray:
    """The overlay's drawing as premultiplied BGRA pixels (what the compositor blends)."""
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    p = QPainter(image)
    paint_guide(p, d, width, height, adjusting, active, ui_scale, style)
    p.end()
    stride = image.bytesPerLine() // 4
    pixels = np.frombuffer(image.constBits(), np.uint8, count=image.sizeInBytes())
    return pixels.reshape(height, stride, 4)[:, :width].copy()


def composite_overlay(frame: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Blend a premultiplied layer over a BGR frame like the desktop compositor."""
    alpha = layer[:, :, 3:4].astype(np.float32) / 255.0
    blended = layer[:, :, :3].astype(np.float32) + frame.astype(np.float32) * (1.0 - alpha)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def remove_overlay(frame: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Recover the game pixels under the overlay's own (known) drawing.

    The capture shows ``C = P + B * (1 - a)``, where P/a are the overlay's
    premultiplied colour/alpha and B the game. Solving for B undoes the guide,
    so the analysis never mistakes its own lines for Miniclip's. Pixels the
    guide covers almost completely (overlapping strokes) are inpainted.
    """
    frame = np.ascontiguousarray(frame)
    alpha = layer[:, :, 3]
    # Work on the guide's own pixels only (a few percent of the frame).
    ys, xs = np.nonzero(alpha)
    if len(ys) == 0:
        return frame
    out = frame.copy()
    a = alpha[ys, xs].astype(np.float32)[:, None] / 255.0
    c = frame[ys, xs].astype(np.float32)
    premul = layer[ys, xs, :3].astype(np.float32)
    background = (c - premul) / np.maximum(1.0 - a, .06)
    out[ys, xs] = np.clip(np.rint(background), 0, 255).astype(np.uint8)
    solid = (alpha >= 240).astype(np.uint8)
    if solid.any():
        # Inpaint only around the solid spots: the same result as the whole
        # frame (it reads 3 px around each spot), without the full-frame cost.
        sx, sy, sw, sh = cv2.boundingRect(solid)
        m = 8
        y0, y1 = max(0, sy - m), min(out.shape[0], sy + sh + m)
        x0, x1 = max(0, sx - m), min(out.shape[1], sx + sw + m)
        out[y0:y1, x0:x1] = cv2.inpaint(np.ascontiguousarray(out[y0:y1, x0:x1]),
                                        np.ascontiguousarray(solid[y0:y1, x0:x1]), 3, cv2.INPAINT_TELEA)
    return out


def shown_layer(frame: np.ndarray, layers: list[np.ndarray]) -> int | None:
    """Which of several recent guide drawings the captured ``frame`` shows.

    Right after a repaint the desktop compositor may still show the previous
    drawing for a frame or two. Instead of waiting a fixed time, test each
    candidate: where a drawing has a stroke, un-blending it from the capture
    gives a real game colour (inside 0..255) only if that stroke is really on
    screen; plain game pixels un-blended as if covered land far outside. Only
    pixels where the candidates differ are tested. Returns the index into
    ``layers``, or None when the capture matches none of them (mid-update).
    """
    if len(layers) == 1:
        return 0
    # Only pixels some drawing touches matter (a few percent of the frame).
    touched = layers[0][:, :, 3].copy()
    for layer in layers[1:]:
        np.maximum(touched, layer[:, :, 3], out=touched)
    ys, xs = np.nonzero(touched)
    colours = [layer[ys, xs] for layer in layers]
    pixels = frame[ys, xs]
    scores = []
    for i, layer in enumerate(colours):
        differs = np.zeros(len(layer), bool)
        for j, other in enumerate(colours):
            if j != i:
                differs |= np.any(layer != other, axis=1)
        # Stroke cores only: faint anti-aliased edges fit almost any colour.
        test = differs & (layer[:, 3] >= 100)
        if np.count_nonzero(test) < 20:
            scores.append(None)
            continue
        a = layer[test, 3:4].astype(np.float32) / 255.0
        background = (pixels[test].astype(np.float32) - layer[test, :3]) / (1.0 - a)
        outside = np.any((background < -12) | (background > 267), axis=1)
        scores.append(float(outside.mean()))
    tested = [(score, i) for i, score in enumerate(scores) if score is not None]
    if tested:
        score, best = min(tested)
        if score < .15:
            return best
    # No drawing with strokes of its own fits. If exactly one candidate has
    # nothing of its own to test (e.g. an empty drawing) and every other was
    # ruled out, the screen shows that one.
    untested = [i for i, score in enumerate(scores) if score is None]
    if len(untested) == 1 and all(score > .5 for score, _ in tested):
        return untested[0]
    return None


def _debug_dump(folder: str, name: str, image: np.ndarray):
    """Write a diagnostics image atomically (readers never see half a file)."""
    try:
        temporary = os.path.join(folder, "~" + name)
        if cv2.imwrite(temporary, image):
            os.replace(temporary, os.path.join(folder, name))
    except Exception:
        pass


def _screen_scale(screen) -> tuple[QRect, float]:
    return screen.geometry(), float(screen.devicePixelRatio())


def logical_to_physical(rect: QRect, screen) -> dict:
    """Qt logical window rect → physical-pixel capture rect (mss coordinates).

    Qt keeps each screen's top-left at its native position and scales within
    the screen. At 100% scaling this is the identity.
    """
    origin, scale = _screen_scale(screen)
    left = origin.x() + round((rect.x() - origin.x()) * scale)
    top = origin.y() + round((rect.y() - origin.y()) * scale)
    return {"left": left, "top": top, "width": max(1, round(rect.width() * scale)),
            "height": max(1, round(rect.height() * scale))}


def physical_to_logical(x: int, y: int, width: int, height: int) -> QRect:
    """Physical desktop rect (from a full-desktop capture) → Qt logical rect."""
    screens = QGuiApplication.screens()
    chosen = QGuiApplication.primaryScreen()
    cx, cy = x + width / 2, y + height / 2
    for screen in screens:
        origin, scale = _screen_scale(screen)
        if (origin.x() <= cx < origin.x() + origin.width() * scale
                and origin.y() <= cy < origin.y() + origin.height() * scale):
            chosen = screen
            break
    origin, scale = _screen_scale(chosen)
    return QRect(origin.x() + round((x - origin.x()) / scale), origin.y() + round((y - origin.y()) / scale),
                 max(1, round(width / scale)), max(1, round(height / scale)))
