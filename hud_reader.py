"""Read Miniclip 8 Ball Pool's top bar (HUD): practice or a two-player game,
whose turn it is, and which balls each player has left.

Pure OpenCV/numpy, no Qt. The bar is laid out from the table: on the user's
own mirror frames and on public screenshots (2560, 1919 and 640 px wide)
every piece sits at the same place in units of the table's width from the
middle of its top cushion line (``table`` is the detector's cushion-nose
rectangle), and the bar scales with the table. A table fit a few % off is
corrected on the slot circles themselves (``fit_layout``). The local player
is always on the left.

Two-player 8-ball (both players' pictures beside the stake in the middle):

* whose turn: the waiting player's name is drawn grey, the active one's
  white (``name_whiteness``); while a player aims a green timer frame runs
  down round their picture (``timer_share``, used when a name is hidden);
* which balls: seven slots beside each picture, a player's balls packed at
  the outer end, lowest number first, the waiting player's icons dimmed;
  all seven empty until the groups are decided; a single 8 once the group
  is cleared; all empty again once the player has potted the 8.

Practice: one picture, an orange "Rewind Shot" button where the other
player's would be. Anything else (9-ball's single row of balls in the
middle, menus, a popup over the bar) reads as ``mode None`` or a row None.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

# --- layout, in table widths from the middle of the top cushion line -----
# Each player's picture: x from AVATAR_INNER to AVATAR_OUTER (mirrored for
# the right player), y from AVATAR_TOP to AVATAR_BOTTOM above the cushion.
AVATAR_INNER, AVATAR_OUTER = .068, .164
AVATAR_TOP, AVATAR_BOTTOM = .163, .068
# Group slots: the outermost at SLOT_OUTER, the others SLOT_STEP inwards,
# SLOT_Y above the cushion line, icons SLOT_RADIUS round.
SLOTS = 7
SLOT_OUTER, SLOT_STEP, SLOT_Y, SLOT_RADIUS = .498, .0487, .083, .0192
# Slot circles are looked for with the bar shrunk so a slot is at most this
# many pixels round (the real sets' bars: 6-20 px).
SLOT_LOOK_RADIUS = 12.0
# Names (the left one right-aligned, the right one left-aligned).
NAME_INNER, NAME_OUTER, NAME_TOP, NAME_BOTTOM = .178, .405, .133, .105
# Practice's orange "Rewind Shot" button and the blue "Edit" button right of
# it, somewhere in this band right of the middle (their places differ with
# the phone: 0.02-0.23 and 0.25-0.36 on the user's, 0.09-0.34 and 0.36-0.53
# on another), each at least BUTTON_MIN wide, at most BUTTON_GAP apart.
BUTTONS_FROM, BUTTONS_TO, BUTTONS_TOP, BUTTONS_BOTTOM = 0.0, .62, .138, .092
BUTTON_MIN, BUTTON_GAP = .06, .05
BUTTON_JOIN = .03             # gaps in a button's colour narrower than this are its lettering

# Fine fit: the table fit can be a few % off (an edge on a covered pocket),
# which moves the outer slots by up to half a slot. Slot circles are matched
# for scales and shifts within these limits; FIT_MIN of the 14 must match.
FIT_SCALES = np.arange(.95, 1.0501, .005)
FIT_SHIFT = .035
FIT_MIN = 10

# --- turn ----------------------------------------------------------------
NAME_WHITE = 160              # active player's name: median text level (190-255; grey 90-130)
NAME_GAP = 50                 # ... and this much brighter than the other name
GREEN_HUE = (45, 80)          # the timer frame (avatars' cyan glows lie above)
GREEN_MIN_S, GREEN_MIN_V = 150, 120
TURN_GREEN = .05              # share of the picture's frame band that is timer-green
                              # (a fresh timer .1-.3; a green decorated frame up to .04)
TURN_RATIO = 3.0              # ... and this many times the other side's
ORANGE_HUE = (5, 22)
BLUE_HUE = (95, 118)
BUTTON_FILL = .5              # a button column: this share of the band its colour

# --- slots ---------------------------------------------------------------
EMPTY_INNER = .7              # empty slot: inside darker than this share of the background
EMPTY_CENTRE = 1.3            # ... with no bright number circle
EIGHT_BODY = .6               # the 8: colourless body darker than this share of the background
EIGHT_CENTRE = 2.2            # ... round a number circle this much brighter than the body
COLOURED_MIN = .25            # share of the body's sides that must be coloured for a coloured ball
COLOURED_V = 30               # ... coloured: saturated and brighter than this (a dimmed maroon 7 or 15: 37-41)
# The 8's black body is tinted like the bar (saturation ~80): it is the 8
# while less than EIGHT_COLOURED of the body's sides are strongly coloured
# (saturation above EIGHT_S, brightness above EIGHT_V). Public sets: 8s up to
# 0.23, dark (dimmed) maroon, purple and green balls 0.32 and more.
EIGHT_S, EIGHT_V, EIGHT_COLOURED = 100, 25, .28
STRIPE_CAPS = .45             # stripe: white caps, saturation below this share of the body's
# Icon colours by OpenCV hue, measured on the real icons (solids 1-7, the
# stripes 9-15 the same colours): maroon 0-3, orange 9-11, yellow 15-21,
# green 51-57, blue 105-111, purple 132-137, red 171-180. Red and maroon
# share a hue: maroon's body is about half as bright as its number circle
# (0.40-0.61), red's nearly as bright (0.83-1.0), dimmed rows included.
# Each colour's body is a given share as bright as the number circle in its
# middle (medians over 7700 icons; maroon 0.46, red 0.84), which also tells a
# gold cue stick across an empty slot (0.42) from the yellow 1 (0.92).
ICON_HUES = {1: 19, 2: 108, 3: 176, 4: 134, 5: 10, 6: 55, 7: 179}
ICON_RATIOS = {1: .92, 2: .70, 3: .84, 4: .60, 5: .91, 6: .58, 7: .46}
HUE_SPREAD = 4.0
RATIO_SPREAD = .1
UNREAD_COST = 4.0             # a slot whose colour does not read: every number costs this
COLOUR_LIMIT = 12.0           # a ball no colour fits better than this: something over the slot


@dataclass(frozen=True)
class Row:
    """One player's group slots, from the outer end inwards: ``None`` an
    empty slot, else the ball's number. ``stripes``: the balls are stripes
    (None: no coloured ball)."""
    slots: tuple
    stripes: bool | None = None

    @property
    def balls(self) -> list[int]:
        return [n for n in self.slots if n is not None]

    @property
    def group(self) -> str:
        """"empty" (no group yet, or none left after the 8), "eight" (group
        cleared, on the 8), "solids" or "stripes"."""
        balls = self.balls
        if not balls:
            return "empty"
        if balls == [8]:
            return "eight"
        return "stripes" if self.stripes else "solids"


@dataclass(frozen=True)
class Hud:
    """What the top bar says. ``mode``: "practice", "match" (two-player
    8-ball) or None (not read). ``turn``: "me", "them" or None (not read).
    ``mine`` / ``theirs``: the players' rows (None when a row does not read)."""
    mode: str | None = None
    turn: str | None = None
    mine: Row | None = None
    theirs: Row | None = None

    @property
    def my_group(self) -> str | None:
        """"open" (no groups yet), "solids", "stripes", "eight", or None:
        not a match, my row unread, or nothing left for me (I potted the 8)."""
        if self.mode != "match" or self.mine is None:
            return None
        group = self.mine.group
        if group != "empty":
            return group
        # Both rows empty: open table. Mine empty beside a group: I potted the 8.
        if self.theirs is not None and self.theirs.group == "empty":
            return "open"
        return None

    @property
    def my_balls(self) -> list[int]:
        return self.mine.balls if self.mine is not None else []


def strip_rect(table, width: int | None = None, height: int | None = None) -> tuple[int, int, int, int]:
    """The part of the picture the bar lies in (x, y, w, h), from the table's
    cushion-nose rectangle: what to grab above the table (clipped to a
    picture of ``width`` x ``height`` when given)."""
    x, y, w, _ = table
    cx = x + w / 2
    reach = SLOT_OUTER + 1.6 * SLOT_RADIUS + FIT_SHIFT
    x0, x1 = int(np.floor(cx - reach * w)), int(np.ceil(cx + reach * w))
    y0, y1 = int(np.floor(y - (AVATAR_TOP + .03) * w)), int(np.ceil(y - .04 * w))
    if width is not None:
        x0, x1 = max(0, x0), min(width, x1)
    if height is not None:
        y0, y1 = max(0, y0), min(height, y1)
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


class _Frame:
    """The picture and where the bar's pieces lie in it."""

    def __init__(self, picture: np.ndarray, table):
        self.bgr = picture
        self.hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV)
        x, y, w, _ = table
        self.cx, self.top, self.w = x + w / 2, float(y), float(w)
        self.h_img, self.w_img = picture.shape[:2]

    def rect(self, side: int, inner: float, outer: float, top: float, bottom: float):
        """Pixel rectangle (x0, y0, x1, y1) of a piece on the left (side -1)
        or right (+1)."""
        xs = sorted((self.cx + side * inner * self.w, self.cx + side * outer * self.w))
        return (int(round(xs[0])), int(round(self.top - top * self.w)),
                int(round(xs[1])), int(round(self.top - bottom * self.w)))

    def inside(self, rect) -> bool:
        x0, y0, x1, y1 = rect
        return x0 >= 0 and y0 >= 0 and x1 <= self.w_img and y1 <= self.h_img and x1 > x0 and y1 > y0

    def crop(self, rect) -> np.ndarray:
        x0, y0, x1, y1 = rect
        return self.hsv[y0:y1, x0:x1]


# --- where the bar lies ----------------------------------------------------

def slot_centres(frame: _Frame, side: int) -> list[tuple[float, float]]:
    """Slot centres from the outer end inwards."""
    y = frame.top - SLOT_Y * frame.w
    return [(frame.cx + side * (SLOT_OUTER - k * SLOT_STEP) * frame.w, y) for k in range(SLOTS)]


def slot_circles(frame: _Frame) -> np.ndarray:
    """Round things of a slot's size in the band of the slot rows (x, y)."""
    r = SLOT_RADIUS * frame.w
    y_mid = frame.top - SLOT_Y * frame.w
    y0, y1 = int(max(0, y_mid - 2.6 * r)), int(min(frame.h_img, y_mid + 2.6 * r))
    if y1 - y0 < 2 * r or r < 3:
        return np.zeros((0, 2))
    grey = cv2.cvtColor(frame.bgr[y0:y1], cv2.COLOR_BGR2GRAY)
    # A big bar is looked at shrunk to SLOT_LOOK_RADIUS: blurred at its own
    # size its slots' edges grew too soft for the edge threshold.
    scale = min(1.0, SLOT_LOOK_RADIUS / r)
    if scale < 1.0:
        grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rs = r * scale
    grey = cv2.GaussianBlur(grey, (0, 0), max(.8, rs / 12))
    found = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, dp=1, minDist=SLOT_STEP * frame.w * scale * .7,
                             param1=60, param2=max(8.0, rs * .55),
                             minRadius=int(round(rs * .82)), maxRadius=int(round(rs * 1.2)) + 1)
    if found is None:
        return np.zeros((0, 2))
    return np.array([(x / scale, y / scale + y0) for x, y, _ in found[0]])


def fit_layout(frame: _Frame) -> int:
    """Move and scale the layout onto the slot circles in the picture (both
    rows); returns how many of the 14 slots matched (below 4: the layout is
    left as the table put it)."""
    circles = slot_circles(frame)
    if len(circles) < 4:
        return 0
    w0, cx0 = frame.w, frame.cx
    ks = np.arange(SLOTS)
    offsets = np.concatenate([-(SLOT_OUTER - ks * SLOT_STEP), SLOT_OUTER - ks * SLOT_STEP])
    best = (0, 0.0, cx0, w0)
    for scale in FIT_SCALES:
        w = w0 * scale
        tol = .3 * SLOT_RADIUS * w
        for shift in np.arange(-FIT_SHIFT, FIT_SHIFT + 1e-9, .002):
            xs = cx0 + shift * w0 + offsets * w
            gap = np.abs(circles[:, :1] - xs[None, :]).min(axis=0)
            hits = int((gap < tol).sum())
            err = float(np.minimum(gap, tol).sum())
            if hits > best[0] or hits == best[0] and err < best[1]:
                best = (hits, err, cx0 + shift * w0, w)
    hits, _, cx, w = best
    if hits < 4:
        return 0
    # Least squares on the matched circles: x = cx + offset * w.
    a, xs_seen, ys_seen = [], [], []
    for offset in offsets:
        d = np.abs(circles[:, 0] - (cx + offset * w))
        i = int(np.argmin(d))
        if d[i] < .3 * SLOT_RADIUS * w:
            a.append((1.0, offset))
            xs_seen.append(circles[i, 0])
            ys_seen.append(circles[i, 1])
    (cx, w), *_ = np.linalg.lstsq(np.array(a), np.array(xs_seen), rcond=None)
    frame.cx, frame.w = float(cx), float(w)
    frame.top = float(np.median(ys_seen) + SLOT_Y * w)
    return len(a)


# --- turn and mode ---------------------------------------------------------

def name_whiteness(frame: _Frame, side: int) -> float | None:
    """How white the player's name is: the median level of the colourless
    text pixels (white 190-255, grey 90-130); None when there is none."""
    rect = frame.rect(side, NAME_INNER, NAME_OUTER, NAME_TOP, NAME_BOTTOM)
    if not frame.inside(rect):
        return None
    box = frame.crop(rect)
    text = (box[..., 1] < 70) & (box[..., 2] > 90)
    if text.sum() < max(6, .004 * text.size):
        return None
    return float(np.median(box[..., 2][text]))


def timer_share(frame: _Frame, side: int) -> float:
    """Share of the band round the player's picture that is timer-green
    (the frame runs down: from most of it to a few %)."""
    margin = .018
    x0, y0, x1, y1 = frame.rect(side, AVATAR_INNER - margin, AVATAR_OUTER + margin,
                                AVATAR_TOP + margin, AVATAR_BOTTOM - margin)
    # The box may reach past the picture's top (a picture cut just above the bar).
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(frame.w_img, x1), min(frame.h_img, y1)
    if cx1 - cx0 < .5 * (x1 - x0) or cy1 - cy0 < .5 * (y1 - y0):
        return 0.0
    box = frame.hsv[cy0:cy1, cx0:cx1]
    yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
    edge = np.minimum(np.minimum(yy - y0, y1 - 1 - yy), np.minimum(xx - x0, x1 - 1 - xx)) / frame.w
    band = edge < margin + .022
    h, s, v = box[..., 0], box[..., 1], box[..., 2]
    green = (h >= GREEN_HUE[0]) & (h <= GREEN_HUE[1]) & (s >= GREEN_MIN_S) & (v >= GREEN_MIN_V)
    return float(green[band].mean()) if band.any() else 0.0


def _runs(columns: np.ndarray, join: float) -> list[tuple[int, int]]:
    """(start, end) of the runs of True, runs less than ``join`` apart (a
    button's lettering) joined."""
    padded = np.concatenate([[False], columns, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    runs: list[list[int]] = []
    for a, b in zip(edges[::2], edges[1::2]):
        if runs and a - runs[-1][1] < join:
            runs[-1][1] = int(b)
        else:
            runs.append([int(a), int(b)])
    return [(a, b) for a, b in runs]


def is_practice(frame: _Frame) -> bool:
    """Practice's buttons where the other player's picture would be: an
    orange "Rewind Shot" with a blue "Edit" right after it (an orange cloth
    under a wrong table fit has no blue button beside it)."""
    x0, y0, x1, y1 = frame.rect(1, BUTTONS_FROM, BUTTONS_TO, BUTTONS_TOP, BUTTONS_BOTTOM)
    x0, x1 = max(0, x0), min(frame.w_img, x1)
    if y0 < 0 or y1 > frame.h_img or x1 - x0 < 10:
        return False
    box = frame.hsv[y0:y1, x0:x1]
    h, s, v = box[..., 0], box[..., 1], box[..., 2]
    strong = (s >= 150) & (v >= 150)
    orange = (((h >= ORANGE_HUE[0]) & (h <= ORANGE_HUE[1]) & strong).mean(axis=0) >= BUTTON_FILL)
    blue = (((h >= BLUE_HUE[0]) & (h <= BLUE_HUE[1]) & strong).mean(axis=0) >= BUTTON_FILL)
    least, gap, join = BUTTON_MIN * frame.w, BUTTON_GAP * frame.w, BUTTON_JOIN * frame.w
    blues = [(a, b) for a, b in _runs(blue, join) if b - a >= least]
    for a, b in _runs(orange, join):
        if b - a >= least and any(0 <= c - b <= gap for c, _ in blues):
            return True
    return False


def read_turn(frame: _Frame) -> str | None:
    """The timer frame when it clearly runs round one picture (it agreed with
    the names on 1117 public frames; the 9 disagreements were names spoilt
    by noise specks), else the whiter name."""
    left, right = timer_share(frame, -1), timer_share(frame, 1)
    if left >= TURN_GREEN and left >= TURN_RATIO * right:
        return "me"
    if right >= TURN_GREEN and right >= TURN_RATIO * left:
        return "them"
    left, right = name_whiteness(frame, -1), name_whiteness(frame, 1)
    if left is not None and right is not None and max(left, right) >= NAME_WHITE:
        if left - right >= NAME_GAP:
            return "me"
        if right - left >= NAME_GAP:
            return "them"
    return None


# --- slots -----------------------------------------------------------------

def _circular_hue(h: np.ndarray) -> float:
    ang = h / 90.0 * np.pi
    return float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180


def slot_features(frame: _Frame, x: float, y: float) -> dict | None:
    """Brightness and colour of a slot's parts: the background round it, its
    inside, the number circle in its middle, the body's sides (a stripe's
    band) and its top and bottom (a stripe's white caps)."""
    r = SLOT_RADIUS * frame.w
    reach = 1.45 * r
    x0, y0 = int(np.floor(x - reach)), int(np.floor(y - reach))
    x1, y1 = int(np.ceil(x + reach)) + 1, int(np.ceil(y + reach)) + 1
    if not frame.inside((x0, y0, x1, y1)):
        return None
    hsv = frame.hsv[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = (xx - x) / r, (yy - y) / r
    d = np.hypot(dx, dy)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ring = (d > 1.2) & (d < 1.4)
    inner, centre = d < .7, d < .3
    caps = (np.abs(dy) > .5) & (d < .82) & (np.abs(dx) < .4)
    body = (np.abs(dy) < .28) & (np.abs(dx) > .48) & (d < .82)
    coloured = body & (s > 70) & (v > COLOURED_V)
    strong = body & (s > EIGHT_S) & (v > EIGHT_V)
    disc = d < .85
    hollow = disc & (v < EMPTY_INNER * np.median(v[ring])) & (s < 110)
    return dict(hollow=float(hollow.sum() / max(1, disc.sum())),
                ring_v=float(np.median(v[ring])), inner_v=float(np.median(v[inner])),
                centre_v=float(np.percentile(v[centre], 75)),
                body_v=float(np.median(v[body])), body_s=float(np.median(s[body])),
                caps_s=float(np.median(s[caps])),
                hue=_circular_hue(h[coloured]) if coloured.sum() >= 4 else None,
                coloured=float(coloured.sum() / max(1, body.sum())),
                strong=float(strong.sum() / max(1, body.sum())))


def slot_kind(f: dict | None) -> str:
    """"empty", "eight", "solid", "stripe", or "unread" (something over the
    slot, or no slot there)."""
    if f is None:
        return "unread"
    colourless = f["hue"] is None or f["coloured"] < COLOURED_MIN
    # The 8: a dark colourless body round its number circle (on a dimmed row
    # as dark as an empty slot but for the grey circle).
    if (f["strong"] < EIGHT_COLOURED and f["body_v"] < EIGHT_BODY * f["ring_v"]
            and f["centre_v"] >= max(EIGHT_CENTRE * f["body_v"], .9 * f["ring_v"])):
        return "eight"
    if f["inner_v"] < EMPTY_INNER * f["ring_v"] and f["centre_v"] < EMPTY_CENTRE * f["ring_v"]:
        return "empty"
    if colourless:
        return "unread"
    return "stripe" if f["caps_s"] < STRIPE_CAPS * f["body_s"] else "solid"


def colour_costs(f: dict) -> dict[int, float]:
    """How badly the slot's colour fits each of the colours 1-7."""
    if f["hue"] is None or f["coloured"] < COLOURED_MIN:
        return {c: UNREAD_COST for c in ICON_HUES}
    ratio = f["body_v"] / max(1.0, f["centre_v"])
    costs = {}
    for c, hue in ICON_HUES.items():
        dh = abs(f["hue"] - hue) % 180
        cost = (min(dh, 180 - dh) / HUE_SPREAD) ** 2
        cost += ((ratio - ICON_RATIOS[c]) / RATIO_SPREAD) ** 2
        costs[c] = min(cost, 4 * UNREAD_COST)
    return costs


def read_row(frame: _Frame, side: int) -> Row | None:
    """One player's slots from the outer end inwards; None when they do not
    read as a row the game draws (a popup or the stick over them)."""
    feats = [slot_features(frame, x, y) for x, y in slot_centres(frame, side)]
    kinds = [slot_kind(f) for f in feats]
    if "unread" in kinds:
        return None
    count = sum(k != "empty" for k in kinds)
    # The game packs a player's balls at the outer end.
    if any(k != "empty" for k in kinds[count:]):
        return None
    if count == 0:
        return Row((None,) * SLOTS)
    if kinds[:count] == ["eight"]:
        return Row((8,) + (None,) * (SLOTS - 1))
    if "eight" in kinds[:count]:
        return None
    stripes = sum(k == "stripe" for k in kinds[:count])
    if 2 * stripes == count:
        return None
    is_stripes = 2 * stripes > count
    # Numbers: the ascending set of colours (lowest at the outer end) that
    # fits the icons best.
    costs = [colour_costs(f) for f in feats[:count]]
    if any(min(c.values()) > COLOUR_LIMIT for c in costs):
        return None
    best = min(combinations(range(1, 8), count), key=lambda cs: sum(c[n] for c, n in zip(costs, cs)))
    numbers = tuple(n + 8 if is_stripes else n for n in best)
    return Row(numbers + (None,) * (SLOTS - count), stripes=is_stripes)


# --- the whole bar ---------------------------------------------------------

def read_hud(picture: np.ndarray, table) -> Hud:
    """Read the bar from a picture holding the strip above the table
    (``strip_rect``); ``table`` is the cushion-nose rectangle in the
    picture's own coordinates (it may reach past the picture's bottom)."""
    if table is None or table[2] < 100:
        return Hud()
    frame = _Frame(picture, table)
    if is_practice(frame):
        return Hud(mode="practice", turn="me")
    if fit_layout(frame) < FIT_MIN:
        return Hud()
    mine, theirs = read_row(frame, -1), read_row(frame, 1)
    if mine is not None and theirs is not None and mine.group == theirs.group in ("solids", "stripes"):
        mine = theirs = None    # both players cannot have the same group: one row is misread
    return Hud(mode="match", turn=read_turn(frame), mine=mine, theirs=theirs)


# --- readings over time ------------------------------------------------------

class HudWatch:
    """The bar as last read, for the overlay: read every ``READ_SECONDS``.

    A part is taken when it reads the same twice in a row (a ball flying into
    its slot, the stick sweeping past; a misread practice bar would show
    recommendations in a match). A part that does not read (the cue stick or
    a popup over a row, a name hidden) keeps the value held for
    ``HOLD_SECONDS``. The start of a new game is noticed (both rows empty
    again after a group was held), so a switch meant for one game can turn
    itself off."""
    READ_SECONDS = .5
    HOLD_SECONDS = 4.0

    def __init__(self):
        self.reset()

    def reset(self):
        self._parts: dict[str, tuple] = {}
        self._pending: dict[str, tuple] = {}
        self.asked_at = float("-inf")
        self._grouped = False

    def due(self, now: float) -> bool:
        return now - self.asked_at >= self.READ_SECONDS

    def asked(self, now: float):
        self.asked_at = now

    def _take(self, name: str, value, now: float) -> bool:
        """Hold ``value`` for ``name`` if it is the one held or the one read
        last time; True when it is held now."""
        held = self._parts.get(name)
        pending = self._pending.get(name)
        if (held is not None and held[0] == value and now - held[1] <= self.HOLD_SECONDS) or \
                (pending is not None and pending[0] == value and now - pending[1] <= self.HOLD_SECONDS):
            self._parts[name] = (value, now)
            self._pending.pop(name, None)
            return True
        self._pending[name] = (value, now)
        return False

    def update(self, hud: Hud, now: float) -> bool:
        """Take a new reading; True when it shows a new game has started."""
        if hud.mode is None:
            return False
        if self._parts and self.current(now) is None:
            self._parts, self._grouped = {}, False      # nothing held any more: start afresh
        before = self._parts.get("mode", (None, 0.0))[0]
        mode_taken = self._take("mode", hud.mode, now)
        if mode_taken and before is not None and before != hud.mode:
            for name in ("turn", "mine", "theirs"):
                self._parts.pop(name, None)
            self._grouped = False
        for name in ("turn", "mine", "theirs"):
            value = getattr(hud, name)
            if value is None:
                continue
            if mode_taken:
                self._take(name, value, now)
            else:
                self._pending[name] = (value, now)
        if not mode_taken or hud.mode != "match":
            return False
        group = self.current(now).my_group
        if group in ("solids", "stripes", "eight"):
            self._grouped = True
        elif group == "open" and self._grouped:
            self._grouped = False
            return True
        return False

    def current(self, now: float) -> Hud | None:
        """The part readings held, none older than ``HOLD_SECONDS``."""
        def part(name):
            value, at = self._parts.get(name, (None, float("-inf")))
            return value if now - at <= self.HOLD_SECONDS else None
        mode = part("mode")
        if mode is None:
            return None
        return Hud(mode=mode, turn=part("turn"), mine=part("mine"), theirs=part("theirs"))


def describe(hud: Hud | None) -> str:
    """A few words for the control panel."""
    if hud is None or hud.mode is None:
        return "top bar not read"
    if hud.mode == "practice":
        return "practice"
    turn = {"me": "your turn", "them": "their turn"}.get(hud.turn, "turn not read")
    group = hud.my_group
    if group in ("solids", "stripes"):
        return f"{turn} · {group} " + " ".join(str(n) for n in hud.my_balls)
    words = {"open": "open table", "eight": "on the 8", None: "your balls not read"}
    return f"{turn} · {words.get(group, group)}"
