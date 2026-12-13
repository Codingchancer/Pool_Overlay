"""Synthetic pool-table frames with exactly known geometry, for testing the overlay.

This is a test fixture, not a game. It draws a generic pool table in the
visual language the detector relies on: cloth (blue by default, any hue via
``cloth_hue``) with lighter cushions,
dark pockets, numbered solid/striped balls with shading, a decorated cue
stick, and a white aim guide (ray, hollow ghost ball, short object-ball and
cue-ball lines). Because every frame is drawn from known numbers, a test can
check the detector's table fit, ball list, aim angle, contact point and
predicted directions against the truth.

Run ``python fake_game.py`` for a window that shows such frames for a live
overlay test (see ``FakeTableWindow``); it never reads or controls any game.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

import cv2
import numpy as np

# Cushion nose sits this fraction of the corner-pocket span inside each pocket
# centre (same constant the detector uses; measured on real frames).
POCKET_TO_CUSHION = .0095

# Ball colours (RGB) by number; stripes 9-15 reuse 1-7.
PALETTE = {1: (246, 190, 31), 2: (43, 108, 196), 3: (204, 54, 55), 4: (122, 70, 167),
           5: (230, 123, 36), 6: (42, 142, 68), 7: (133, 55, 45), 8: (28, 30, 36)}


def _bgr(rgb):
    return np.array(rgb[::-1], np.float32)


def _hsv_bgr(h, s, v):
    pixel = np.uint8([[[h, s, v]]])
    return cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


@dataclass
class Scene:
    width: int
    height: int
    table: tuple[float, float, float, float]          # cushion-nose rect x, y, w, h
    radius: float
    balls: dict[int, tuple[float, float]]             # number -> centre
    cue: tuple[float, float]
    aim_degrees: float
    show_guide: bool = True
    stick_pull: float = 0.0                           # extra stick gap (in radii)
    show_stick: bool = True                           # False: opponent's turn, no stick
    power: float | None = None                        # power slider left of the table (0..1), None: not drawn
    cloth_black: bool = False                         # colourless near-black cloth (Lucky Shot table)
    cloth_hsv: tuple | None = None                    # any cloth: OpenCV (hue, saturation, value) mid-table
    jpeg_quality: int | None = None
    blur: float = 0.0
    # Real AirPlay mirror effects (all off by default):
    mirror_scale: float = 1.0                         # picture streamed at this scale, shown back at full size
    chroma_420: bool = False                          # H.264 colour at half resolution (colour bleeds at edges)
    tone: tuple[float, float, float] = (1.0, 0.0, 1.0)  # contrast, brightness offset, gamma of the display
    letterbox: float = .07
    seed: int = 0
    cloth_hue: int = 98                               # OpenCV hue; Miniclip's default blue
    # Balls turned as in the real game (``draw_ball``): the number badge is
    # mostly off-centre, at the rim or round the back, and a stripe is a belt
    # round the ball. False: the old flat look (number up, straight band).
    turned: bool = True
    # How each ball is turned (number, 0 the cue ball -> 3x3 rotation, ball
    # to camera, row by row); a ball not in it is turned at random, by its
    # number and position (``ball_turn``).
    turns: dict[int, tuple[float, ...]] | None = None
    # Draw the ghost here instead of where the cue ball meets a cushion: the
    # real game puts it in a pocket's mouth, past the cushion line, when the
    # cue ball lies beside the pocket aimed into it (no struck ball then).
    ghost_at: tuple[float, float] | None = None
    # Ball in hand: a white glove holding the cue ball (``draw_glove``), as
    # the real game draws one after a foul and at the break.
    glove: bool = False


@dataclass
class Truth:
    table: tuple[float, float, float, float]
    radius: float
    cue: tuple[float, float]
    balls: dict[int, tuple[float, float]]
    aim_degrees: float
    ghost: tuple[float, float] | None
    target: int | None
    object_dir: tuple[float, float] | None
    cue_dir: tuple[float, float] | None
    pockets: list[tuple[float, float]] = field(default_factory=list)
    # Does the struck ball drop: "pot", "jaw" (hits the pocket's jaw) or None,
    # which pocket, and how far (px) the decision is from flipping.
    pot: str | None = None
    pot_pocket: tuple[float, float] | None = None
    pot_margin: float = 0.0


# Pocket hole radius as a share of the pocket-to-pocket span.
CORNER_POCKET_SPAN = .032
MIDDLE_POCKET_SPAN = .024
# A ball drops when its centre passes within the hole radius minus
# POT_DROP_RADII ball radii of the pocket centre, and hits the jaw within the
# hole radius plus POT_JAW_RADII. An approximation of Miniclip's pockets.
POT_DROP_RADII = .4
POT_JAW_RADII = .5
# How far past the end of a leg (where it meets the cushion) a pocket counts.
POT_REACH_RADII = 6.0


# Gap from the cue ball's rim to the stick tip at zero pull, in radii.
STICK_REST = 1.25 - .16 - 1.0


def pocket_holes(table):
    """(x, y, hole radius) of the six pockets."""
    span = table[2] / (1 - 2 * POCKET_TO_CUSHION)
    return [(px, py, span * (MIDDLE_POCKET_SPAN if i in (1, 4) else CORNER_POCKET_SPAN))
            for i, (px, py) in enumerate(pocket_centres(table))]


def truth_knock(start, direction, table, radius, balls=(), bounces=3):
    """Exact one-level knock-on: when the path from ``start`` runs into one of
    ``balls``, return (that ball, its direction, the moving ball's direction
    after the hit or None, margin), else None. ``margin`` is how far (px)
    the line of travel is from just missing that ball (a near-graze is
    ill-conditioned: a tiny angle change swings the knock direction)."""
    points, stop = truth_path(start, direction, table, radius, bounces=bounces, balls=balls)
    if stop != "ball" or len(points) < 2:
        return None
    (sx, sy), (ex, ey) = points[-2], points[-1]
    hit = min(balls, key=lambda b: abs(np.hypot(b[0] - ex, b[1] - ey) - 2 * radius))
    length = float(np.hypot(ex - sx, ey - sy))
    ux, uy = (ex - sx) / length, (ey - sy) / length
    nx, ny = hit[0] - ex, hit[1] - ey
    n = float(np.hypot(nx, ny))
    nx, ny = nx / n, ny / n
    dot = ux * nx + uy * ny
    tx, ty = ux - dot * nx, uy - dot * ny
    t = float(np.hypot(tx, ty))
    across = abs((hit[0] - sx) * uy - (hit[1] - sy) * ux)
    return hit, (nx, ny), ((tx / t, ty / t) if t > .12 else None), 2 * radius - across


def truth_chain(start, direction, table, radius, balls=(), bounces=(3, 2, 1), hits=2, min_cut=.25):
    """Exact chain of knock-ons for a ball sent from ``start`` along
    ``direction``, ``hits`` balls deep (the rule of ``detector.knock_chain``,
    solved with ``truth_path``). ``bounces`` are the cushion bounces of the
    first path and of the lines after the first and second hit.

    Returns one dict per ball hit: ``level`` (1 the first hit), ``ball``
    (its spot), ``dir`` (the direction it leaves in), ``contact`` (the
    moving ball's centre at the hit), ``travel`` (px the moving ball covered
    on its own line), ``margin`` (px: the smallest, along the chain, of how
    far the line of travel is from just missing the ball it hits) and
    ``deflected``: True when the moving ball was itself deflected off an
    earlier hit. After the first hit the moving ball's deflection is followed
    too, when the hit is at least ``min_cut`` (sine of the cut) from full;
    after the second only the hit ball."""
    found = []

    def follow(s, d, still, level, margin, deflected):
        points, stop = truth_path(s, d, table, radius, bounces=bounces[level], balls=still)
        if stop != "ball" or len(points) < 2:
            return
        (sx, sy), (ex, ey) = points[-2], points[-1]
        hit = min(still, key=lambda b: abs(np.hypot(b[0] - ex, b[1] - ey) - 2 * radius))
        length = float(np.hypot(ex - sx, ey - sy))
        ux, uy = (ex - sx) / length, (ey - sy) / length
        nx, ny = hit[0] - ex, hit[1] - ey
        n = float(np.hypot(nx, ny))
        nx, ny = nx / n, ny / n
        across = abs((hit[0] - sx) * uy - (hit[1] - sy) * ux)
        margin = min(margin, 2 * radius - across)
        travel = sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(points, points[1:]))
        found.append({"level": level + 1, "ball": tuple(hit), "dir": (nx, ny), "contact": (ex, ey),
                      "travel": travel, "margin": float(margin), "deflected": deflected})
        if level + 1 >= hits:
            return
        rest = [b for b in still if tuple(b) != tuple(hit)]
        follow(hit, (nx, ny), rest, level + 1, margin, deflected)
        dot = ux * nx + uy * ny
        tx, ty = ux - dot * nx, uy - dot * ny
        if level == 0 and np.hypot(tx, ty) > min_cut:
            follow((ex, ey), (tx, ty), rest, level + 1, margin, True)

    follow(start, direction, [tuple(b) for b in balls], 0, float("inf"), False)
    return found


def truth_pot(start, direction, table, radius, balls=(), bounces=3):
    """Exact pot decision for a ball sent from ``start`` along ``direction``.

    Follows the exact path (``truth_path``); on each leg, a pocket ahead of
    the ball near where the leg meets the cushion decides it by how close the
    ball's centre line passes the pocket centre. Returns (outcome, pocket,
    margin): margin is how far (px) the decision is from flipping, counting
    pockets just missed and a ball grazed on the way.
    """
    points, stop = truth_path(start, direction, table, radius, bounces=bounces, balls=balls)
    holes = pocket_holes(table)
    margin = float("inf")
    for i in range(len(points) - 1):
        (sx, sy), (ex, ey) = points[i], points[i + 1]
        length = float(np.hypot(ex - sx, ey - sy))
        if length < 1e-6:
            continue
        ux, uy = (ex - sx) / length, (ey - sy) / length
        # Balls the leg passes close by could block it with a slightly
        # different angle (or are only just clipped).
        for bx, by in balls:
            along = (bx - sx) * ux + (by - sy) * uy
            if 0 < along < length + 2 * radius:
                margin = min(margin, abs(abs((bx - sx) * uy - (by - sy) * ux) - 2 * radius))
        blocked = stop == "ball" and i == len(points) - 2
        best = None
        for px, py, hole in holes:
            t = (px - sx) * ux + (py - sy) * uy
            d = abs((px - sx) * uy - (py - sy) * ux)
            drop, jaw = hole - POT_DROP_RADII * radius, hole + POT_JAW_RADII * radius
            reach = length + POT_REACH_RADII * radius
            if d <= jaw and not blocked:
                # A pocket right at the reach limit could fall either side.
                margin = min(margin, abs(t - reach))
            if t <= 0 or t > reach or (blocked and t > length):
                continue
            if d <= drop:
                outcome, edge = "pot", drop - d
            elif d <= jaw:
                outcome, edge = "jaw", min(d - drop, jaw - d)
            else:
                margin = min(margin, d - jaw)
                continue
            if best is None or t < best[0]:
                best = (t, outcome, (px, py), edge)
        if best is not None:
            return best[1], best[2], float(min(margin, best[3]))
        if blocked:
            break
    return None, None, float(margin)


def pocket_centres(table):
    x, y, w, h = table
    inset = POCKET_TO_CUSHION * w / (1 - 2 * POCKET_TO_CUSHION)
    return [(x - inset, y - inset), (x + w / 2, y - 2 * inset), (x + w + inset, y - inset),
            (x - inset, y + h + inset), (x + w / 2, y + h + 2 * inset), (x + w + inset, y + h + inset)]


def truth_path(start, direction, table, radius, bounces=3, balls=(), pockets=None):
    """Exact path of a ball's centre: cushion bounces as mirrors, ending in a
    pocket mouth (rail contact within two radii of where the cushion nose
    meets the pocket) or where it first touches one of ``balls``.

    Returns (points, stop) with stop "bounces", "pocket" or "ball". Solved by
    unfolding the table (the path is a straight line in mirrored copies),
    independently of the detector's step-by-step tracer.
    """
    x0, y0, w, h = table
    lo_x, lo_y, span_x, span_y = x0 + radius, y0 + radius, w - 2 * radius, h - 2 * radius
    ux, uy = direction
    n = float(np.hypot(ux, uy))
    ux, uy = ux / n, uy / n
    sx = min(max(start[0] - lo_x, 0.0), span_x)
    sy = min(max(start[1] - lo_y, 0.0), span_y)

    def fold(v, span):
        v = v % (2 * span)
        return v if v <= span else 2 * span - v

    def crossings(s0, u, span):
        # Distances along the line at which it crosses a cushion line.
        if abs(u) < 1e-12:
            return []
        k = np.floor(s0 / span) + (1 if u > 0 else 0)
        if u < 0 and s0 <= 0:
            k = -1.0
        out = []
        for _ in range(bounces + 2):
            t = (k * span - s0) / u
            if t > .5:  # a ball already on that cushion rebounds at once
                out.append(t)
            k += 1 if u > 0 else -1
        return out

    events = sorted(set(round(t, 6) for t in crossings(sx, ux, span_x) + crossings(sy, uy, span_y)))
    corners = [(lo_x, lo_y), (lo_x + span_x / 2, lo_y), (lo_x + span_x, lo_y),
               (lo_x, lo_y + span_y), (lo_x + span_x / 2, lo_y + span_y), (lo_x + span_x, lo_y + span_y)]
    points = [(lo_x + sx, lo_y + sy)]
    travelled = 0.0
    for t in events[:bounces + 1]:
        px, py = points[-1]
        # Direction on this leg, from the fold of a point just past its start.
        e = travelled + 1e-3
        qx, qy = lo_x + fold(sx + ux * e, span_x), lo_y + fold(sy + uy * e, span_y)
        lx, ly = qx - px, qy - py
        ln = float(np.hypot(lx, ly)) or 1.0
        lx, ly = lx / ln, ly / ln
        leg = t - travelled
        hit = None
        for bx, by in balls:
            dx, dy = bx - px, by - py
            along = dx * lx + dy * ly
            across2 = dx * dx + dy * dy - along * along
            if along > 0 and across2 < (2 * radius) ** 2:
                d = along - np.sqrt((2 * radius) ** 2 - across2)
                if 1e-3 < d < leg and (hit is None or d < hit):
                    hit = d
        if hit is not None:
            points.append((px + lx * hit, py + ly * hit))
            return points, "ball"
        end = (lo_x + fold(sx + ux * t, span_x), lo_y + fold(sy + uy * t, span_y))
        points.append(end)
        if min(np.hypot(end[0] - cx, end[1] - cy) for cx, cy in corners) <= radius * 2.0:
            return points, "pocket"
        travelled = t
    return points, "bounces"


def solve_truth(scene: Scene) -> Truth:
    """Where the cue ball first touches a ball or cushion along the aim."""
    x, y, w, h = scene.table
    r = scene.radius
    cx, cy = scene.cue
    a = np.radians(scene.aim_degrees)
    ux, uy = float(np.cos(a)), float(np.sin(a))
    # Distance to the first cushion contact (ball centre one radius from nose).
    limits = []
    if ux > 1e-9:
        limits.append((x + w - r - cx) / ux)
    if ux < -1e-9:
        limits.append((x + r - cx) / ux)
    if uy > 1e-9:
        limits.append((y + h - r - cy) / uy)
    if uy < -1e-9:
        limits.append((y + r - cy) / uy)
    best_s, target = min(limits), None
    for number, (bx, by) in scene.balls.items():
        dx, dy = bx - cx, by - cy
        along = dx * ux + dy * uy
        across2 = dx * dx + dy * dy - along * along
        if along <= 0 or across2 >= (2 * r) ** 2:
            continue
        s = along - np.sqrt((2 * r) ** 2 - across2)
        if 0 < s < best_s:
            best_s, target = float(s), number
    ghost = (cx + ux * best_s, cy + uy * best_s)
    if scene.ghost_at is not None:
        ghost, target = (float(scene.ghost_at[0]), float(scene.ghost_at[1])), None
    object_dir = cue_dir = None
    if target is not None:
        bx, by = scene.balls[target]
        nx, ny = bx - ghost[0], by - ghost[1]
        n = float(np.hypot(nx, ny))
        nx, ny = nx / n, ny / n
        object_dir = (nx, ny)
        dot = ux * nx + uy * ny
        tx, ty = ux - dot * nx, uy - dot * ny
        t = float(np.hypot(tx, ty))
        cue_dir = (tx / t, ty / t) if t > 1e-6 else None
    pot = (None, None, 0.0)
    if target is not None:
        others = [p for n, p in scene.balls.items() if n != target]
        pot = truth_pot(scene.balls[target], object_dir, scene.table, r, others)
    return Truth(scene.table, r, scene.cue, dict(scene.balls), scene.aim_degrees,
                 ghost if scene.show_guide else None, target, object_dir, cue_dir,
                 pocket_centres(scene.table), *pot)


# --- antialiased primitives on a float32 BGR canvas -------------------------

def _patch(canvas, cx, cy, reach):
    h, w = canvas.shape[:2]
    x0, x1 = max(0, int(np.floor(cx - reach))), min(w, int(np.ceil(cx + reach)) + 1)
    y0, y1 = max(0, int(np.floor(cy - reach))), min(h, int(np.ceil(cy + reach)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    return (slice(y0, y1), slice(x0, x1)), xx, yy


def _blend(canvas, region, coverage, color):
    view = canvas[region]
    cov = coverage[..., None]
    if np.ndim(color) == 3:
        view[:] = view * (1 - cov) + color * cov
    else:
        view[:] = view * (1 - cov) + np.asarray(color, np.float32) * cov


def fill_disc(canvas, cx, cy, radius, color, alpha=1.0):
    got = _patch(canvas, cx, cy, radius + 2)
    if got is None:
        return
    region, xx, yy = got
    d = np.hypot(xx - cx, yy - cy)
    _blend(canvas, region, np.clip(radius + .5 - d, 0, 1) * alpha, color)


def stroke_ring(canvas, cx, cy, radius, width, color):
    got = _patch(canvas, cx, cy, radius + width + 2)
    if got is None:
        return
    region, xx, yy = got
    d = np.abs(np.hypot(xx - cx, yy - cy) - radius)
    _blend(canvas, region, np.clip(width / 2 + .5 - d, 0, 1), color)


def stroke_line(canvas, p0, p1, width, color, alpha=1.0):
    (x0, y0), (x1, y1) = p0, p1
    reach = width + 2
    h, w = canvas.shape[:2]
    bx0, bx1 = max(0, int(min(x0, x1) - reach)), min(w, int(max(x0, x1) + reach) + 1)
    by0, by1 = max(0, int(min(y0, y1) - reach)), min(h, int(max(y0, y1) + reach) + 1)
    if bx1 <= bx0 or by1 <= by0:
        return
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy
    t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / max(length2, 1e-9), 0, 1)
    d = np.hypot(xx - (x0 + t * dx), yy - (y0 + t * dy))
    _blend(canvas, (slice(by0, by1), slice(bx0, bx1)), np.clip(width / 2 + .5 - d, 0, 1) * alpha, color)


# A turned ball (``draw_ball``): the stripe is the belt within this |cosine|
# of its axis (0.52 r wide seen side-on, as the flat band); the number badge
# (one, as on Miniclip's balls) and the cue ball's red dot are caps 0.45 r
# and 0.13 r across seen face-on.
TURN_BAND = .52
TURN_BADGE = .45
TURN_DOT = .13


def random_turn(rng) -> np.ndarray:
    """A rotation drawn uniformly (from a random unit quaternion)."""
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def ball_turn(scene: Scene, number: int, x: float, y: float) -> np.ndarray | None:
    """How ball ``number`` (0: the cue ball) at (x, y) is turned: from
    ``scene.turns``, else at random by its number and position (a ball that
    stays put keeps its look), or None when ``scene.turned`` is False."""
    if not scene.turned:
        return None
    if scene.turns and number in scene.turns:
        return np.asarray(scene.turns[number], np.float64).reshape(3, 3)
    return random_turn(np.random.default_rng([number, int(round(x * 64)) % 2 ** 31,
                                              int(round(y * 64)) % 2 ** 31, 7]))


def roll(turn: np.ndarray, dx: float, dy: float, r: float) -> np.ndarray:
    """``turn`` after the ball rolled (dx, dy) px without slipping (camera:
    x right, y down, z into the table)."""
    step = float(np.hypot(dx, dy))
    if step < 1e-9:
        return turn
    ax, ay = dy / step, -dx / step
    a = step / r
    c, s = np.cos(a), np.sin(a)
    k = np.array([[0, 0, ay], [0, 0, -ax], [-ay, ax, 0]])
    return (np.eye(3) + s * k + (1 - c) * k @ k) @ turn


def _number_stamp(number: int, r: float):
    """The number as printed on the badge (text alpha 0..1, centred) and the
    stamp's centre."""
    text = str(number)
    scale = r / 30
    thickness = max(1, int(round(r / 14)))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    half = int(np.ceil(max(r * TURN_BADGE, tw / 2, th / 2))) + 3
    stamp = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
    cv2.putText(stamp, text, (int(round(half - tw / 2)), int(round(half + th / 2))),
                cv2.FONT_HERSHEY_SIMPLEX, scale, 1.0, thickness, cv2.LINE_AA)
    return stamp, half


def _turned_base(dx, dy, d, r, number, turn, colour, white):
    """Unshaded colours of a turned ball: each pixel's point on the sphere
    taken back into the ball's own axes (z: the stripe's axis; x: the badge
    or the cue ball's dot, the number upright along z). Edges antialiased
    from each feature's gradient across the picture."""
    k = np.maximum(d, r)
    nx, ny = dx / k, dy / k
    nz = -np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))     # facing the camera
    nzc = np.minimum(nz, -.08)                              # (gradients at the rim)

    def along(axis):
        g = nx * axis[0] + ny * axis[1] + nz * axis[2]
        slope = np.hypot(axis[0] - axis[2] * nx / nzc, axis[1] - axis[2] * ny / nzc) / r
        return g, np.maximum(slope, 1e-6)

    if number == 0:
        base = np.broadcast_to(white, dx.shape + (3,)).copy()
        g, slope = along(turn[:, 0])
        dot = np.clip((g - np.sqrt(1 - TURN_DOT ** 2)) / slope + .5, 0, 1)[..., None]
        return base * (1 - dot) + np.array([40, 40, 200], np.float32) * dot
    base = np.broadcast_to(colour, dx.shape + (3,)).copy()
    if number >= 9:
        g, slope = along(turn[:, 2])
        band = np.clip((TURN_BAND - np.abs(g)) / slope + .5, 0, 1)[..., None]
        base = base * band + white * (1 - band)
    g, slope = along(turn[:, 0])
    cap = np.clip((g - np.sqrt(1 - TURN_BADGE ** 2)) / slope + .5, 0, 1)
    if cap.max() <= 0:
        return base
    base = base * (1 - cap[..., None]) + np.array([240, 242, 242], np.float32) * cap[..., None]
    stamp, half = _number_stamp(number, r)
    right, down = turn[:, 1], -turn[:, 2]
    map_x = (half + (nx * right[0] + ny * right[1] + nz * right[2]) * r).astype(np.float32)
    map_y = (half + (nx * down[0] + ny * down[1] + nz * down[2]) * r).astype(np.float32)
    ink = cv2.remap(stamp, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ink = (ink * cap)[..., None]
    return base * (1 - ink) + np.array([25, 25, 25], np.float32) * ink


def draw_ball(canvas, cx, cy, r, number, rng, turn=None):
    """Shaded ball: solid, striped, 8 ball or cue ball (number 0).

    ``turn`` (3x3 rotation, ball to camera; see ``ball_turn``) turns it as
    the real game's balls are: the stripe is a belt round the ball (curved,
    its white caps grow and shrink, end-on a white ball with a coloured
    ring), the one number badge (on the belt of a stripe) and the cue ball's
    red dot can face up, sit at the rim, squashed, or be round the back, and
    the number turns with its badge. None draws it flat: a straight band,
    the badge near the middle facing up. Shading, highlight and drop shadow
    stay where the light puts them either way.
    """
    # Soft drop shadow first.
    got = _patch(canvas, cx + r * .2, cy + r * .25, r * 1.4)
    if got is not None:
        region, xx, yy = got
        d = np.hypot(xx - cx - r * .2, yy - cy - r * .25)
        _blend(canvas, region, np.clip((r * 1.12 - d) / (r * .35), 0, 1) * .35, (8, 12, 20))
    got = _patch(canvas, cx, cy, r + 2)
    if got is None:
        return
    region, xx, yy = got
    dx, dy = xx - cx, yy - cy
    d = np.hypot(dx, dy)
    white = np.array([236, 240, 240], np.float32)
    if turn is not None:
        colour = None if number == 0 else _bgr(PALETTE[number if number <= 8 else number - 8])
        base = _turned_base(dx, dy, d, r, number, turn, colour, white)
        shade = 1 - .38 * np.clip(d / r, 0, 1) ** 2.5
        base *= shade[..., None]
        spot = np.exp(-((dx + r * .35) ** 2 + (dy + r * .38) ** 2) / (2 * (r * .18) ** 2)) * .55
        base += (255 - base) * spot[..., None]
        _blend(canvas, region, np.clip(r + .5 - d, 0, 1), base.astype(np.float32))
        return
    if number == 0:
        base = np.broadcast_to(white, dx.shape + (3,)).copy()
    else:
        colour = _bgr(PALETTE[number if number <= 8 else number - 8])
        base = np.broadcast_to(colour, dx.shape + (3,)).copy()
        if number >= 9:
            # Stripe: coloured band across a white ball at a random tilt.
            tilt = rng.uniform(-.6, .6)
            band = np.abs(-dx * np.sin(tilt) + dy * np.cos(tilt)) < r * .52
            base[~band] = white
    # Shading towards the rim and a specular highlight.
    shade = 1 - .38 * np.clip(d / r, 0, 1) ** 2.5
    base *= shade[..., None]
    spot = np.exp(-((dx + r * .35) ** 2 + (dy + r * .38) ** 2) / (2 * (r * .18) ** 2)) * .55
    base += (255 - base) * spot[..., None]
    _blend(canvas, region, np.clip(r + .5 - d, 0, 1), base)
    if number == 0:
        ox, oy = rng.uniform(-.35, .35) * r, rng.uniform(-.35, .35) * r
        fill_disc(canvas, cx + ox, cy + oy, r * .13, (40, 40, 200))
        return
    # Number badge with the number on it.
    bx, by = cx + rng.uniform(-.12, .12) * r, cy + rng.uniform(-.12, .12) * r
    fill_disc(canvas, bx, by, r * .45, (240, 242, 242))
    text = str(number)
    scale = r / 30
    thickness = max(1, int(round(r / 14)))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(canvas, text, (int(round(bx - tw / 2)), int(round(by + th / 2))),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), thickness, cv2.LINE_AA)


def draw_pocket(canvas, px, py, pr):
    """Pocket mouth as on the real frames: a black core (brightness ~0) on the
    pocket centre and a dark-red rim (brightness ~55-80) on its upper-left."""
    fill_disc(canvas, px - pr * .18, py - pr * .18, pr * 1.12, (6, 10, 72))
    fill_disc(canvas, px, py, pr * .86, (2, 2, 4))


# Power slider as on a real frame: slot size and place relative to the table,
# and where the cue's shaft starts at rest / where the slot's inside ends.
SLIDER_W, SLIDER_H, SLIDER_LEFT = .052, .794, .183
SLIDER_REST, SLIDER_END = .098, .965


def slider_rect(table):
    x, y, w, h = table
    sw, sh = w * SLIDER_W, h * SLIDER_H
    return (x - w * SLIDER_LEFT - sw / 2, y + h / 2 - sh / 2, sw, sh)


def draw_power_slider(canvas, table, power):
    """Grey-framed slot with a cue that slides down by ``power`` of its travel."""
    sx, sy, sw, sh = slider_rect(table)
    x0, y0, x1, y1 = int(round(sx)), int(round(sy)), int(round(sx + sw)), int(round(sy + sh))
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (126, 107, 108), -1)
    border = max(2, int(round(sw * .2)))
    inner_top, inner_bottom = y0 + border, int(round(sy + sh * SLIDER_END))
    for row in range(inner_top, inner_bottom):
        k = (row - inner_top) / max(1, inner_bottom - inner_top)
        canvas[row, x0 + border:x1 - border + 1] = (20 * (1 - k) + 15 * k, 45 * (1 - k) + 15 * k, 50 * (1 - k) + 60 * k)
    shift = power * (SLIDER_END - SLIDER_REST) * sh
    cx, half = sx + sw / 2, sw * .09
    parts = [(.042, .062, (227, 227, 227)), (.062, SLIDER_REST, (40, 40, 40)), (SLIDER_REST, 2.0, (113, 180, 250))]
    for start, end, colour in parts:
        a = sy + sh * start + shift
        b = min(sy + sh * end + shift, sy + sh * SLIDER_END)
        if b <= a:
            continue
        ya, yb = int(round(a)), int(round(b))
        canvas[max(ya, inner_top):yb, int(round(cx - half)):int(round(cx + half)) + 1] = colour


def _cloth_part(scene, part):
    """Colours of the table parts for an arbitrary cloth (``cloth_hsv``):
    cushions a little lighter and more saturated (darker on a very light
    cloth), a nose highlight, a faint head string, darker lettering."""
    h, s, v = scene.cloth_hsv
    h = int(h) % 180
    light = v > 200
    if part == "cushion":
        return _hsv_bgr(h, int(min(255, s + 35)), int(v - 45 if light else min(255, v + 25)))
    if part == "highlight":
        return _hsv_bgr(h, int(s * .9), int(v - 70 if light else min(255, v + 60)))
    if part == "string":
        return _hsv_bgr(h, int(s * .85), int(v - 30 if light else min(255, v + 25)))
    # A darker shade of the cloth itself (adding saturation to a colourless
    # cloth would tint it red).
    return _hsv_bgr(h, int(min(255, s * 1.15)), int(v * .72))


def render(scene: Scene) -> tuple[np.ndarray, Truth]:
    """Draw the scene; return (BGR uint8 frame, truth)."""
    rng = np.random.default_rng(scene.seed)
    W, H = scene.width, scene.height
    x, y, w, h = scene.table
    r = scene.radius
    span = w / (1 - 2 * POCKET_TO_CUSHION)
    canvas = np.empty((H, W, 3), np.float32)
    # Cloth, cushions and table art share the cloth hue (offsets as measured
    # on the real blue table); other tables are green, red, purple...
    def tint(offset):
        return int(round(scene.cloth_hue + offset)) % 180

    canvas[:] = _hsv_bgr(tint(14), 150, 62)               # dark surround
    bar = int(H * scene.letterbox)
    canvas[:bar] = 0                                      # letterbox bars
    canvas[H - bar:] = 0
    if scene.power is not None and slider_rect(scene.table)[0] > 0:
        draw_power_slider(canvas, scene.table, scene.power)
    # Wooden rail.
    rail = span * .062
    rail_rect = (int(x - rail), int(y - rail), int(x + w + rail), int(y + h + rail))
    cv2.rectangle(canvas, rail_rect[:2], rail_rect[2:], tuple(float(v) for v in _bgr((150, 32, 26))), -1)
    cv2.rectangle(canvas, rail_rect[:2], rail_rect[2:], (40, 25, 60), 2)
    pockets = pocket_centres(scene.table)
    corner_r, middle_r = span * CORNER_POCKET_SPAN, span * MIDDLE_POCKET_SPAN
    for i, (px, py) in enumerate(pockets):
        pr = middle_r if i in (1, 4) else corner_r
        fill_disc(canvas, px, py, pr * 1.22, (178, 172, 176))   # metal rim
    # Cushions: a lighter blue band inside the rail, open at the pockets.
    cushion = span * .02
    cv2.rectangle(canvas, (int(round(x - cushion)), int(round(y - cushion))),
                  (int(round(x + w + cushion)), int(round(y + h + cushion))),
                  tuple(float(v) for v in (_hsv_bgr(0, 0, 90) if scene.cloth_black
                                           else _cloth_part(scene, "cushion") if scene.cloth_hsv
                                           else _hsv_bgr(tint(1), 175, 205))), -1)
    for i, (px, py) in enumerate(pockets):
        pr = middle_r if i in (1, 4) else corner_r
        draw_pocket(canvas, px, py, pr)
    # Cloth: lighter in the middle, faint noise. HSV measured on the real
    # frame: hue ~98, saturation ~135-150, value ~185 mid to ~137 at the rails.
    yy, xx = np.mgrid[0:int(np.ceil(h)) + 2, 0:int(np.ceil(w)) + 2].astype(np.float32)
    radial = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    value = (188 - 46 * np.clip(radial, 0, 1.4) + rng.normal(0, 2.2, radial.shape)).clip(0, 255)
    saturation = (134 + 14 * np.clip(radial, 0, 1.4)).clip(0, 255)
    if scene.cloth_black:
        # Measured on the real Lucky Shot frame: no colour, brightness ~58 in
        # the middle down to ~12 at the rails.
        value = (58 - 46 * np.clip(radial, 0, 1.0) + rng.normal(0, 1.2, radial.shape)).clip(10, 255)
        saturation = np.zeros_like(value)
    cloth_hue = tint(0)
    if scene.cloth_hsv is not None:
        # Any colour: the same lighter-middle shading, scaled to the cloth.
        ch, cs, cv = scene.cloth_hsv
        cloth_hue = int(ch) % 180
        value = (cv - .22 * cv * np.clip(radial, 0, 1.4) + rng.normal(0, 2.0, radial.shape)).clip(0, 255)
        saturation = (cs * (1 + .1 * np.clip(radial, 0, 1.4))).clip(0, 255)
    cloth = np.dstack([np.full_like(value, cloth_hue), saturation, value]).astype(np.uint8)
    cloth = cv2.cvtColor(cloth, cv2.COLOR_HSV2BGR).astype(np.float32)
    x0i, y0i = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - x0i, y - y0i
    ch, cw = cloth.shape[:2]
    gy, gx = np.mgrid[y0i:y0i + ch, x0i:x0i + cw].astype(np.float32)
    # Antialiased cloth edge exactly on the nose rect.
    cov = (np.clip(gx - x + .5, 0, 1) * np.clip(x + w - gx + .5, 0, 1)
           * np.clip(gy - y + .5, 0, 1) * np.clip(y + h - gy + .5, 0, 1))
    region = (slice(y0i, y0i + ch), slice(x0i, x0i + cw))
    _blend(canvas, region, cov, cloth)
    # Bright cushion-nose highlight just outside the cloth.
    for p0, p1 in (((x, y - 1.2), (x + w, y - 1.2)), ((x, y + h + 1.2), (x + w, y + h + 1.2)),
                   ((x - 1.2, y), (x - 1.2, y + h)), ((x + w + 1.2, y), (x + w + 1.2, y + h))):
        stroke_line(canvas, p0, p1, 1.6, tuple(float(v) for v in (_hsv_bgr(0, 0, 120) if scene.cloth_black
                                                                   else _cloth_part(scene, "highlight") if scene.cloth_hsv
                                                                   else _hsv_bgr(tint(0), 150, 245))))
    # Re-open the pocket mouths over cushion and highlight.
    for i, (px, py) in enumerate(pockets):
        pr = middle_r if i in (1, 4) else corner_r
        draw_pocket(canvas, px, py, pr)
    # Diamonds on the rail.
    for k in range(1, 8):
        if k == 4:
            continue
        fill_disc(canvas, x + w * k / 8, y - rail * .55, r * .18, (235, 235, 235))
        fill_disc(canvas, x + w * k / 8, y + h + rail * .55, r * .18, (235, 235, 235))
    for k in (1, 2, 3):
        fill_disc(canvas, x - rail * .55, y + h * k / 4, r * .18, (235, 235, 235))
        fill_disc(canvas, x + w + rail * .55, y + h * k / 4, r * .18, (235, 235, 235))
    # Faint table decorations that must not become balls or aim lines:
    # a head-string line and a large watermark ring with lettering.
    stroke_line(canvas, (x + w / 4, y + 2), (x + w / 4, y + h - 2), 1.4,
                tuple(float(v) for v in (_hsv_bgr(0, 0, 70) if scene.cloth_black
                                         else _cloth_part(scene, "string") if scene.cloth_hsv
                                         else _hsv_bgr(tint(0), 120, 215))), alpha=.7)
    darker = tuple(float(v) for v in (_hsv_bgr(0, 0, 32) if scene.cloth_black
                                      else _cloth_part(scene, "lettering") if scene.cloth_hsv
                                      else _hsv_bgr(tint(3), 165, 140)))
    stroke_ring(canvas, x + w * .55, y + h * .52, r * 3.2, r * .45, darker)
    cv2.putText(canvas, "PRACTICE", (int(x + w * .36), int(y + h * .6)), cv2.FONT_HERSHEY_DUPLEX,
                r / 9, darker, max(2, int(r / 3)), cv2.LINE_AA)
    # Balls.
    for number, (bx, by) in scene.balls.items():
        draw_ball(canvas, bx, by, r, number, rng, ball_turn(scene, number, bx, by))
    cx, cy = scene.cue
    draw_ball(canvas, cx, cy, r, 0, rng, ball_turn(scene, 0, cx, cy))
    truth = solve_truth(scene)
    a = np.radians(scene.aim_degrees)
    ux, uy = float(np.cos(a)), float(np.sin(a))
    # Cue stick behind the cue ball, with decorative rings and joints. Its
    # tip (round cap, half its 0.32 r width) is STICK_REST + stick_pull radii
    # from the cue ball's rim.
    if scene.show_stick:
        start = r * (1.25 + scene.stick_pull)
        length = span * .52
        steps = 48
        for k in range(steps):
            t0 = start + length * k / steps
            t1 = start + length * (k + 1) / steps
            width = r * (.32 + .45 * k / steps)
            colour = (235, 235, 230) if k == 0 else ((70, 80, 40) if k % 9 < 6 else (160, 90, 30))
            stroke_line(canvas, (cx - ux * t0, cy - uy * t0), (cx - ux * t1, cy - uy * t1), width, colour)
        for frac in (.18, .31, .62, .78):
            t = start + length * frac
            stroke_ring(canvas, cx - ux * t, cy - uy * t, r * .42, r * .12, (200, 205, 200))
        # Round metal joints on the shaft, about 0.8 ball radii, like the real
        # stick's decorations (the real frame has one the detector saw as a ball).
        for frac in (.1, .45):
            t = start + length * frac
            jx, jy = cx - ux * t, cy - uy * t
            fill_disc(canvas, jx, jy, r * .8, (95, 100, 95))
            stroke_ring(canvas, jx, jy, r * .62, r * .14, (40, 45, 40))
            fill_disc(canvas, jx, jy, r * .3, (190, 195, 190))
    if scene.show_guide:
        stroke = max(2.0, r * .17)
        gx, gy = truth.ghost
        lines = [((cx, cy), (gx, gy))]
        if truth.target is not None:
            bx, by = scene.balls[truth.target]
            cos_cut = float(np.dot(truth.object_dir, (ux, uy)))
            lines.append(((bx, by), (bx + truth.object_dir[0] * r * (1.2 + 4.2 * cos_cut),
                                     by + truth.object_dir[1] * r * (1.2 + 4.2 * cos_cut))))
            if truth.cue_dir is not None:
                sin_cut = float(np.sqrt(max(0.0, 1 - cos_cut ** 2)))
                if sin_cut > .12:
                    lines.append(((gx, gy), (gx + truth.cue_dir[0] * r * (1.2 + 4.2 * sin_cut),
                                             gy + truth.cue_dir[1] * r * (1.2 + 4.2 * sin_cut))))
        ring_r = r - stroke * .5
        # Dark outlines first, then white strokes on top.
        for p0, p1 in lines:
            stroke_line(canvas, p0, p1, stroke + 2.4, (20, 22, 26))
        stroke_ring(canvas, gx, gy, ring_r, stroke + 2.4, (20, 22, 26))
        for p0, p1 in lines:
            stroke_line(canvas, p0, p1, stroke, (250, 250, 250))
        stroke_ring(canvas, gx, gy, ring_r, stroke, (250, 250, 250))
    if scene.glove:
        draw_glove(canvas, cx, cy, r)
    frame = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    if scene.blur > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), scene.blur)
    frame = _mirror_effects(frame, scene)
    if scene.jpeg_quality:
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, scene.jpeg_quality])
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return frame, truth


def draw_glove(canvas: np.ndarray, cx: float, cy: float, r: float) -> None:
    """A white cartoon glove holding the ball at (cx, cy), the same way up as
    the real game's: the ball's left part shows, the palm covers its right
    half and the cuff runs down to the right, with grey outlines and finger
    lines and a little shading (drawn on its own terms: a palm ellipse and a
    cuff, not the detector's outline). As on the real screenshots it lies
    over the stick and the game's lines (they show only past it) and is one
    white piece with the ball: no outline where the palm meets the ball."""
    h, w = canvas.shape[:2]
    s = 4   # sub-pixel drawing
    hand = np.zeros((h, w), np.uint8)

    def pt(dx, dy):
        return int(round((cx + dx * r) * s)), int(round((cy + dy * r) * s))

    cv2.ellipse(hand, pt(.5, .05), (int(1.02 * r * s), int(.86 * r * s)), 28, 0, 360, 255, -1, cv2.LINE_AA, 2)
    cuff = cv2.boxPoints(((((cx + 1.5 * r) * s), ((cy + .85 * r) * s)), (1.1 * r * s, .86 * r * s), 35))
    cv2.fillPoly(hand, [np.round(cuff).astype(np.int32)], 255, cv2.LINE_AA, 2)
    # The ball's left part shows.
    yy, xx = np.mgrid[:h, :w]
    hand[((xx - cx) ** 2 + (yy - cy) ** 2 <= (r * .98) ** 2) & (xx < cx - .12 * r)] = 0
    share = hand.astype(np.float32)[..., None] / 255
    # Lit upper left, a little darker down towards the cuff.
    shade = np.clip(1 - .1 * ((xx - cx) / r + (yy - cy) / r) / 3, .86, 1.0)[..., None]
    canvas[:] = canvas * (1 - share) + share * (np.array([246.0, 246.0, 244.0]) * shade)
    edge = cv2.morphologyEx((hand > 127).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge[(xx - cx) ** 2 + (yy - cy) ** 2 <= (r * .98 - 1.5) ** 2] = 0
    canvas[edge > 0] = canvas[edge > 0] * .35 + np.array([80.0, 80.0, 84.0]) * .65
    for (x0, y0), (x1, y1) in (((.12, -.66), (.45, -.05)), ((.4, -.6), (.72, 0.0)), ((.68, -.45), (.95, .05))):
        stroke_line(canvas, (cx + x0 * r, cy + y0 * r), (cx + x1 * r, cy + y1 * r), max(1.0, r * .07), (185, 185, 190))


def _mirror_effects(frame: np.ndarray, scene: Scene) -> np.ndarray:
    """What an AirPlay mirror does to the picture: streamed at a lower
    resolution and scaled back up, colour at half resolution (H.264 4:2:0),
    and the receiver/display's own contrast, brightness and gamma."""
    h, w = frame.shape[:2]
    if scene.mirror_scale != 1.0:
        small = cv2.resize(frame, (max(1, int(round(w * scene.mirror_scale))),
                                   max(1, int(round(h * scene.mirror_scale)))), interpolation=cv2.INTER_AREA)
        frame = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if scene.chroma_420:
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        for c in (1, 2):
            half = cv2.resize(ycc[:, :, c], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
            ycc[:, :, c] = cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR)
        frame = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    contrast, brightness, gamma = scene.tone
    if (contrast, brightness, gamma) != (1.0, 0.0, 1.0):
        x = np.arange(256, dtype=np.float32) / 255
        lut = np.clip((x ** gamma) * 255 * contrast + brightness + (1 - contrast) * 128, 0, 255)
        frame = cv2.LUT(frame, lut.astype(np.uint8))
    return frame


def harsh(scene: Scene, seed: int | None = None) -> Scene:
    """The same scene as a real mirror might show it: random stream scale,
    4:2:0 colour, JPEG, blur and display tone (its own random stream, so the
    layout is unchanged)."""
    rng = np.random.default_rng(10_000_019 + (scene.seed if seed is None else seed))
    return replace(scene,
                   # An iPhone mirror streams ~1600-2000 px wide; a bigger
                   # window shows it scaled up (a smaller one, scaled down,
                   # loses nothing that matters here).
                   mirror_scale=float(min(1.0, rng.uniform(1600, 2000) / scene.width)),
                   chroma_420=bool(rng.random() < .8),
                   jpeg_quality=int(rng.choice([65, 75, 85, 92])),
                   blur=float(rng.choice([0, .4, .7])),
                   tone=(float(rng.uniform(.85, 1.12)), float(rng.uniform(-14, 14)),
                         float(rng.uniform(.85, 1.15))))


# --- random scenes ---------------------------------------------------------

def _free(point, others, gap):
    return all(np.hypot(point[0] - ox, point[1] - oy) >= gap for ox, oy in others)


# Cloth colours to test with (OpenCV hue). Miniclip's tables come in these.
CLOTH_HUES = {"blue": 98, "green": 60, "red": 176, "purple": 140, "brown": 12, "teal": 85}
# Cloths a hue alone does not describe: pale, colourless or very light.
CLOTH_HSV = {"white": (0, 0, 228), "light grey": (0, 0, 175), "grey": (0, 0, 120),
             "beige": (20, 60, 200), "pink": (170, 90, 215), "yellow": (28, 170, 220),
             "orange": (12, 200, 220), "navy": (115, 200, 90), "lime": (40, 180, 200),
             "dark green": (65, 180, 80), "maroon": (175, 190, 90), "sky": (100, 80, 225)}


# Whether random scenes (and ``sim_game``'s games) turn their balls; tests
# written for the old flat look switch it off for their module.
TURN_BALLS = True


def random_scene(seed: int, kind: str | None = None, cloth: str | int = "blue") -> Scene:
    """Random scene; ``cloth`` is a CLOTH_HUES name, "black" (colourless
    Lucky Shot cloth) or an OpenCV hue. The same seed gives the same layout
    whatever the cloth colour. Its balls are turned unless TURN_BALLS is
    off."""
    scene = replace(_random_scene(seed, kind), turned=TURN_BALLS)
    if cloth == "black":
        return replace(scene, cloth_black=True)
    if isinstance(cloth, tuple):
        return replace(scene, cloth_hsv=tuple(cloth))
    if cloth in CLOTH_HSV:
        return replace(scene, cloth_hsv=CLOTH_HSV[cloth])
    hue = CLOTH_HUES[cloth] if isinstance(cloth, str) else int(cloth)
    return replace(scene, cloth_hue=hue)


def _random_scene(seed: int, kind: str | None = None) -> Scene:
    """A random but plausible table state with a guided aim.

    kinds: "pot" (object ball sent at a pocket), "scatter" (balls anywhere), "rack" (tight cluster), "cushion"
    (several balls frozen on cushions), "miss" (aim at an empty cushion).
    """
    rng = np.random.default_rng(seed)
    kind = kind or rng.choice(["scatter", "scatter", "rack", "cushion", "miss"])
    width = int(rng.choice([1280, 1500, 1836, 1920, 2200]))
    height = int(round(width * rng.uniform(.56, .62)))
    tw = width * rng.uniform(.52, .6)
    th = tw / 2
    x0 = (width - tw) / 2 + rng.uniform(-.02, .02) * width
    y0 = (height - th) / 2 + rng.uniform(-.015, .015) * height
    table = (float(x0), float(y0), float(tw), float(th))
    r = tw * .01545
    pockets = pocket_centres(table)

    def inside(px, py, margin=0.0):
        return (x0 + r + margin <= px <= x0 + tw - r - margin
                and y0 + r + margin <= py <= y0 + th - r - margin)

    def clear_of_pockets(px, py):
        return min(np.hypot(px - qx, py - qy) for qx, qy in pockets) > r * 3.2

    placed: dict[int, tuple[float, float]] = {}
    numbers = list(range(1, 16))
    rng.shuffle(numbers)
    if kind == "rack":
        apex = (x0 + tw * rng.uniform(.62, .75), y0 + th * rng.uniform(.4, .6))
        spots = []
        gap = 2.06 * r      # touching-but-not-overlapping rack spacing
        for row in range(5):
            for slot in range(row + 1):
                spots.append((apex[0] + row * gap * np.sqrt(3) / 2, apex[1] + (slot - row / 2) * gap))
        for number, spot in zip(numbers, spots):
            jitter = rng.uniform(-.02, .02, 2) * r
            placed[number] = (spot[0] + jitter[0], spot[1] + jitter[1])
        # Spread a few out so the rack is partly broken.
        for number in numbers[:int(rng.integers(0, 6))]:
            del placed[number]
    if kind == "cushion":
        for number in numbers[:5]:
            for _ in range(200):
                side = rng.integers(4)
                if side < 2:
                    px = rng.uniform(x0 + r * 4, x0 + tw - r * 4)
                    py = y0 + r if side == 0 else y0 + th - r
                else:
                    px = x0 + r if side == 2 else x0 + tw - r
                    py = rng.uniform(y0 + r * 4, y0 + th - r * 4)
                if clear_of_pockets(px, py) and _free((px, py), placed.values(), 2.15 * r):
                    placed[number] = (float(px), float(py))
                    break
    for number in numbers:
        if number in placed:
            continue
        for _ in range(400):
            px, py = rng.uniform(x0 + r, x0 + tw - r), rng.uniform(y0 + r, y0 + th - r)
            if inside(px, py, r * .1) and clear_of_pockets(px, py) and _free((px, py), placed.values(), 2.2 * r):
                placed[number] = (float(px), float(py))
                break
    cue = None
    for _ in range(400):
        px, py = rng.uniform(x0 + r * 2, x0 + tw - r * 2), rng.uniform(y0 + r * 2, y0 + th - r * 2)
        if clear_of_pockets(px, py) and _free((px, py), placed.values(), 2.6 * r):
            cue = (float(px), float(py))
            break
    if cue is None:
        cue = (x0 + tw * .25, y0 + th * .5)
    scene = Scene(width, height, table, float(r), placed, cue, 0.0, seed=seed,
                  stick_pull=float(rng.uniform(0, 2.5)),
                  jpeg_quality=int(rng.choice([0, 72, 85, 92])) or None,
                  blur=float(rng.choice([0, 0, .5, .8])),
                  letterbox=float(rng.uniform(.04, .1)))
    # Choose an aim: at a reachable target with a random cut, or at an empty cushion.
    order = list(placed)
    rng.shuffle(order)
    if kind == "near":
        # The struck ball right next to the cue ball, so the game's ghost ring
        # lies on top of the cue ball (the aim must come from its object line).
        for number in order:
            for _ in range(40):
                a = float(rng.uniform(-np.pi, np.pi))
                dist = float(rng.uniform(2.3, 3.6)) * r
                bx, by = cue[0] + dist * np.cos(a), cue[1] + dist * np.sin(a)
                if not inside(bx, by) or not clear_of_pockets(bx, by):
                    continue
                if not all(np.hypot(bx - ox, by - oy) >= 2.1 * r for k, (ox, oy) in placed.items() if k != number):
                    continue
                old = placed[number]
                placed[number] = (float(bx), float(by))
                cut = float(rng.uniform(-.6, .6))
                scene.aim_degrees = float(np.degrees(a - np.arcsin(cut * 2 * r / dist)))
                truth = solve_truth(scene)
                if truth.target == number:
                    return scene
                placed[number] = old
    if kind == "pot":
        # Send a ball at a pocket, a little off its centre, so the scene is a
        # pot, a jaw hit or a near miss.
        holes = pocket_holes(table)
        for number in order:
            bx, by = placed[number]
            for i in rng.permutation(len(holes)):
                px, py, hole = holes[i]
                aim_x, aim_y = px - bx, py - by
                n = float(np.hypot(aim_x, aim_y))
                lateral = float(rng.uniform(-1.6, 1.6)) * r
                ux, uy = (aim_x - aim_y / n * lateral) , (aim_y + aim_x / n * lateral)
                m = float(np.hypot(ux, uy))
                ux, uy = ux / m, uy / m
                gx, gy = bx - 2 * r * ux, by - 2 * r * uy
                dist = float(np.hypot(gx - cue[0], gy - cue[1]))
                if dist < 2.5 * r or not inside(gx, gy):
                    continue
                # The cue ball must strike from behind (cut under ~75 deg).
                if ((gx - cue[0]) * ux + (gy - cue[1]) * uy) / dist < .26:
                    continue
                scene.aim_degrees = float(np.degrees(np.arctan2(gy - cue[1], gx - cue[0])))
                truth = solve_truth(scene)
                if truth.target == number and np.hypot(truth.ghost[0] - gx, truth.ghost[1] - gy) < .5 and                         all(np.hypot(gx - ox, gy - oy) >= 2 * r * .999
                            for k, (ox, oy) in placed.items() if k != number):
                    return scene
    for number in order if kind != "miss" else []:
        bx, by = placed[number]
        dist = float(np.hypot(bx - cue[0], by - cue[1]))
        if dist < r * 5:
            continue
        cut = rng.uniform(-.9, .9)
        offset = cut * 2 * r
        base = np.arctan2(by - cue[1], bx - cue[0])
        scene.aim_degrees = float(np.degrees(base - np.arcsin(offset / dist)))
        truth = solve_truth(scene)
        if truth.target == number:
            gx, gy = truth.ghost
            # Keep the ghost ring off the cue ball: when they overlap the game's
            # guide is hidden under the cue ball (a known limit of reading it).
            if np.hypot(gx - cue[0], gy - cue[1]) < 2.2 * r:
                continue
            # Ghost ring must not overlap a third ball (the game would hit it).
            if all(np.hypot(gx - ox, gy - oy) >= 2 * r * .999 for n, (ox, oy) in placed.items() if n != number):
                return scene
    for _ in range(200):
        scene.aim_degrees = float(rng.uniform(-180, 180))
        truth = solve_truth(scene)
        if np.hypot(truth.ghost[0] - cue[0], truth.ghost[1] - cue[1]) < 2.2 * r:
            continue
        if truth.target is None and kind == "miss":
            return scene
        if truth.target is not None and kind != "miss":
            return scene
    return scene


def fit_scene_to(scene: Scene, table: tuple[float, float, float, float], width: int, height: int) -> Scene:
    """Map a scene onto a fixed frame size and table rectangle (same layout,
    scaled), so a sequence of scenes keeps the table where the overlay is."""
    x0, y0, w0, _ = scene.table
    x1, y1, w1, _ = table
    s = w1 / w0

    def move(point):
        return (x1 + (point[0] - x0) * s, y1 + (point[1] - y0) * s)

    scene.balls = {n: move(p) for n, p in scene.balls.items()}
    scene.cue = move(scene.cue)
    scene.radius = scene.radius * s
    scene.table = table
    scene.width, scene.height = width, height
    return scene


def live_scene(seed: int, width: int = 1836) -> Scene:
    """Scene for the live window: same table rectangle every time, like a real
    mirror, so the overlay is fitted once and must stay aligned."""
    height = int(round(width * .6))
    table_w = width * .58
    table = ((width - table_w) / 2, (height - table_w / 2) / 2, table_w, table_w / 2)
    return fit_scene_to(random_scene(seed), table, width, height)


def truth_json(truth: Truth) -> str:
    data = asdict(truth)
    data["balls"] = {str(k): v for k, v in truth.balls.items()}
    return json.dumps(data)


# --- the game's top bar (HUD) -------------------------------------------------

@dataclass
class HudLook:
    """What a drawn top bar shows (``draw_hud``): ``mode`` "match" or
    "practice"; ``turn`` "me" / "them" / None (no timer, both names grey);
    each player's balls left, packed from the outer end, lowest first (the
    waiting player's icons dimmed); ``timer``: how much of the active
    player's green frame is left (0..1)."""
    mode: str = "match"
    turn: str | None = "me"
    mine: tuple = ()
    theirs: tuple = ()
    timer: float = .8
    names: tuple = ("Player", "Rival")


_BAR_NAVY = _hsv_bgr(112, 140, 66)
_SLOT_DARK = _hsv_bgr(112, 90, 28)
_TIMER_GREEN = _hsv_bgr(60, 230, 220)


def _hud_icon(canvas, x, y, r, number, dimmed):
    """A ball icon as the bar draws it: coloured body (white caps on a
    stripe), white number circle in the middle; the 8 black."""
    import hud_reader as hr
    if number == 8:
        body = _hsv_bgr(0, 0, 18)
    else:
        base = number - 8 if number > 8 else number
        body = _hsv_bgr(hr.ICON_HUES[base], 210, int(round(250 * hr.ICON_RATIOS[base])))
    white = _hsv_bgr(0, 0, 250)
    shade = .42 if dimmed else 1.0
    fill_disc(canvas, x, y, r * 1.08, _hsv_bgr(112, 60, 150) * shade + _BAR_NAVY * (1 - shade))  # light rim
    fill_disc(canvas, x, y, r, body * shade + _BAR_NAVY * (1 - shade) * .3)
    if number > 8:
        patch = _patch(canvas, x, y, r)
        if patch is not None:
            region, xs, ys = patch
            dy = (ys - y) / r
            d = np.hypot(xs - x, ys - y) / r
            caps = ((np.abs(dy) > .52) & (d < 1)).astype(np.float32)
            _blend(canvas, region, caps, white * shade)
    fill_disc(canvas, x, y, r * .42, white * shade)
    text = str(number)
    scale = r / 28
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(r / 12)))
    cv2.putText(canvas, text, (int(x - tw / 2), int(y + th / 2)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (20 * shade, 20 * shade, 20 * shade), max(1, int(r / 12)), cv2.LINE_AA)


def draw_hud(frame: np.ndarray, table, look: HudLook) -> np.ndarray:
    """Draw the game's top bar above ``table`` (cushion-nose rect) into a
    uint8 BGR frame, laid out as on the real game (``hud_reader``'s
    measured layout). Needs ~0.2 table widths of room above the table."""
    import hud_reader as hr
    x, y, w, _ = table
    cx = x + w / 2
    canvas = frame.astype(np.float32)
    top = int(max(0, y - .2 * w))
    bottom = int(y - .045 * w)
    canvas[top:bottom, int(max(0, cx - .6 * w)):int(min(frame.shape[1], cx + .6 * w))] = _BAR_NAVY

    def box(side, inner, outer, top_, bottom_):
        xs = sorted((cx + side * inner * w, cx + side * outer * w))
        return int(xs[0]), int(y - top_ * w), int(xs[1]), int(y - bottom_ * w)

    sides = (-1,) if look.mode == "practice" else (-1, 1)
    active = {"me": -1, "them": 1}.get(look.turn) if look.mode == "match" else None
    for side in sides:
        x0, y0, x1, y1 = box(side, hr.AVATAR_INNER, hr.AVATAR_OUTER, hr.AVATAR_TOP, hr.AVATAR_BOTTOM)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), tuple(float(v) for v in _hsv_bgr(20, 150, 200)), -1)   # frame
        pad = int(.008 * w)
        cv2.rectangle(canvas, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad),
                      tuple(float(v) for v in _hsv_bgr(150 if side < 0 else 10, 120, 150)), -1)   # picture
        if side == active and look.timer > 0:
            # The timer runs down clockwise from the top middle.
            band = int(.006 * w)
            mask = np.zeros(canvas.shape[:2], np.uint8)
            cv2.rectangle(mask, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), 255, band)
            ys, xs = np.nonzero(mask)
            ang = (np.degrees(np.arctan2(xs - (x0 + x1) / 2, -(ys - (y0 + y1) / 2))) % 360) / 360
            keep = ang <= look.timer
            canvas[ys[keep], xs[keep]] = _TIMER_GREEN
        name = look.names[0 if side < 0 else 1]
        level = 250 if (look.mode == "practice" or side == active) else 105
        scale = w / 1500 * 1.1
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(w / 700)))
        nx = int(cx - .19 * w - tw) if side < 0 else int(cx + .19 * w)
        cv2.putText(canvas, name, (nx, int(y - .11 * w)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (level, level, level), max(1, int(w / 700)), cv2.LINE_AA)
        if look.mode != "match":
            continue
        balls = look.mine if side < 0 else look.theirs
        dimmed = active is not None and side != active
        r = hr.SLOT_RADIUS * w
        for k in range(hr.SLOTS):
            sx = cx + side * (hr.SLOT_OUTER - k * hr.SLOT_STEP) * w
            sy = y - hr.SLOT_Y * w
            if k < len(balls):
                _hud_icon(canvas, sx, sy, r, balls[k], dimmed)
            else:
                fill_disc(canvas, sx, sy, r * 1.06, _hsv_bgr(112, 90, 18))
                fill_disc(canvas, sx, sy, r * .92, _SLOT_DARK)
    if look.mode == "practice":
        x0, y0, x1, y1 = box(1, .03, .22, .145, .085)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), tuple(float(v) for v in _hsv_bgr(14, 220, 245)), -1)
        cv2.putText(canvas, "Rewind Shot", (x0 + int(.012 * w), int((y0 + y1) / 2 + .008 * w)), cv2.FONT_HERSHEY_SIMPLEX,
                    w / 1500 * .9, (250, 250, 250), max(1, int(w / 700)), cv2.LINE_AA)
        x0, y0, x1, y1 = box(1, .245, .36, .145, .085)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), tuple(float(v) for v in _hsv_bgr(106, 220, 235)), -1)
        cv2.putText(canvas, "Edit", (x0 + int(.02 * w), int((y0 + y1) / 2 + .008 * w)), cv2.FONT_HERSHEY_SIMPLEX,
                    w / 1500 * .9, (250, 250, 250), max(1, int(w / 700)), cv2.LINE_AA)
    return np.clip(canvas, 0, 255).astype(np.uint8)


# --- live window for overlay tests ------------------------------------------

def make_table_window(seed: int = 1, interval_ms: int = 2500, truth_path: str | None = None,
                      width: int = 1836, frameless: bool = False):
    """A window that shows synthetic shots for testing the overlay live.

    A new random shot appears every ``interval_ms`` (0 = only on demand);
    Space or the right arrow shows the next one. The table stays in the same
    place, like a real mirror. With ``truth_path`` the current truth is
    written there as JSON (with the window's screen position) for a harness.
    """
    from PySide6.QtCore import QPoint, Qt, QTimer
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import QLabel

    class TableWindow(QLabel):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Synthetic test table (not a game, no inputs)")
            if frameless:
                self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
            self.seed = seed
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.show_next)
            if interval_ms > 0:
                self.timer.start(interval_ms)
            self.show_next()

        def show_next(self):
            scene = live_scene(self.seed, width)
            self.seed += 1
            frame, truth = render(scene)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], int(rgb.strides[0]),
                           QImage.Format.Format_RGB888).copy()
            self.setPixmap(QPixmap.fromImage(image))
            self.setFixedSize(image.size())
            if truth_path:
                data = json.loads(truth_json(truth))
                origin = self.mapToGlobal(QPoint(0, 0))
                data["window"] = [origin.x(), origin.y()]
                data["seed"] = scene.seed
                Path(truth_path).write_text(json.dumps(data))

        def keyPressEvent(self, event):
            if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Right):
                self.show_next()
            else:
                super().keyPressEvent(event)

        def closeEvent(self, event):
            self.timer.stop()
            super().closeEvent(event)

    return TableWindow()


def run_window(seed: int = 1, interval_ms: int = 2500, truth_path: str | None = None,
               position: tuple[int, int] = (0, 120), width: int = 1836):
    """Run the synthetic table window on its own (used by live_check.py)."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    window = make_table_window(seed, interval_ms, truth_path, width, frameless=True)
    window.move(*position)
    window.show()
    # Redraw the first scene now that the window is placed, so the truth file
    # records the real screen position.
    window.seed -= 1
    window.show_next()
    app.exec()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--interval", type=int, default=2500, help="ms between scenes")
    parser.add_argument("--truth", help="write the current truth JSON here")
    args = parser.parse_args()
    run_window(args.seed, args.interval, args.truth)
