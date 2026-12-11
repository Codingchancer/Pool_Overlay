"""Shot recommender, step 1: straight pots ranked by how much aim error they allow.

Pure numpy, no Qt. For each ball the player may pot and each of the six
pockets: the line from the ball to the pocket, the ghost spot two radii behind
the ball on that line (where the cue ball must be when it touches the ball),
and the cue ball's line to the ghost. A shot is offered when the cue ball
reaches the ball first, the cut is not too thin and the ball drops.

How likely it is to go in is measured as the **aim window**: how far the cue
ball's direction can be turned either way and the ball still drop in that
pocket (balls in the way, the cut, the distances and the pocket's opening are
all in it). The recommended aim is the middle of that window; the chance shown
is the share of aims within it for a player whose aim is off by
``AIM_SPREAD_DEG`` (typical). A cue ball that follows a pocket after the hit
(a scratch) lowers it.

Equal-mass, no-spin, no-throw geometry with the detector's pocket model
(``detector.pocket_holes``, a ball drops when its centre line passes within
the hole radius less ``POT_DROP_RADII`` radii of the pocket centre) and the
simulator's jaws (``MOUTH_REACH_RADII``), which narrow a middle pocket for a
ball coming in at an angle. Bank
shots, combinations and where the cue ball ends up are later steps.

A visual aid only: nothing here sends input to the game.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np

from detector import POT_DROP_RADII, POT_REACH_RADII, pocket_holes

# Thinner cuts than this are not offered (the ball barely moves and the
# window is tiny anyway).
MAX_CUT_DEG = 80.0
# Where the ball's centre reaches the cushion line (the cushion nose inset by
# a radius) it must be within MOUTH_REACH_RADII radii of the pocket's mouth
# point there, or the jaw turns it away: the simulator's rule for the drawn
# table (``pool_physics.simulate_shot``'s ``pocket_reach``). It narrows a
# middle pocket for a ball coming in at an angle (a line through its centre
# drops up to ~42 deg off straight across).
MOUTH_REACH_RADII = 2.0
# Typical aim error of a player lining up the game's ghost ring, in degrees of
# cue ball direction. A guess, to be fitted on logged real shots.
AIM_SPREAD_DEG = .2
# A cue ball that would follow a pocket after the hit (straight on with a
# stun shot, or after a full hit with follow) keeps this share of its chance.
SCRATCH_FACTOR = .6
# Cushions the scratch check follows the cue ball through.
SCRATCH_BOUNCES = 1
# Cuts thinner than this send the cue ball forward along the aim too (follow).
FOLLOW_CUT_DEG = 10.0
# Shots below this chance are not shown, and at most SHOW of the rest.
MIN_CHANCE = .05
SHOW = 3
# How far the window search turns the aim either way (degrees).
WINDOW_REACH_DEG = 12.0


@dataclass(frozen=True)
class Recommendation:
    """One shot: pot ``ball`` (x, y, r) in the pocket at ``pocket`` (x, y).

    ``ghost`` is where the cue ball's centre is when it touches the ball,
    aimed at the middle of the window; ``aim_deg`` the cue ball's direction
    there (image coordinates: 0 = right, 90 = down); ``window`` the aim
    directions (lo, hi) that still pot it; ``cut_deg`` the cut angle; ``chance``
    0..1; ``scratch`` whether the cue ball may follow a pocket; ``lined_up``
    whether the game's own aim (its ghost ring) lies in the window now."""
    ball: tuple[float, float, float]
    pocket: tuple[float, float]
    pocket_index: int
    ghost: tuple[float, float]
    aim_deg: float
    window: tuple[float, float]
    cut_deg: float
    chance: float
    scratch: bool = False
    lined_up: bool = False

    @property
    def window_deg(self) -> float:
        """Half the window: how far off the aim may be either way."""
        return (self.window[1] - self.window[0]) / 2


def _unit(dx: float, dy: float) -> tuple[float, float]:
    length = math.hypot(dx, dy)
    return (dx / length, dy / length) if length > 1e-9 else (0.0, 0.0)


def _to_bounds(x: float, y: float, ux: float, uy: float, bounds) -> float:
    """Distance along the ray until the ball's centre reaches a cushion."""
    left, top, right, bottom = bounds
    options = []
    if ux > 1e-9:
        options.append((right - x) / ux)
    elif ux < -1e-9:
        options.append((left - x) / ux)
    if uy > 1e-9:
        options.append((bottom - y) / uy)
    elif uy < -1e-9:
        options.append((top - y) / uy)
    return max(0.0, min(options)) if options else 0.0


def _first_contact(x: float, y: float, ux: float, uy: float, limit: float, radius: float, balls):
    """(distance, index) where a ball moving along the ray first touches one of
    ``balls`` (x, y, r) within ``limit``, or None."""
    best = None
    for index, (bx, by, br) in enumerate(balls):
        dx, dy = bx - x, by - y
        along = dx * ux + dy * uy
        reach2 = (radius + br) ** 2
        across2 = dx * dx + dy * dy - along * along
        if along <= 0 or across2 >= reach2:
            continue
        s = along - math.sqrt(reach2 - across2)
        if s < limit and (best is None or s < best[0]):
            best = (max(0.0, s), index)
    return best


def mouth_points(table, radius: float) -> list[tuple[float, float]]:
    """Where the ball's centre line along the cushions meets each pocket, in
    the order of ``pocket_holes``."""
    left, top, width, height = table
    l, t, r, b = left + radius, top + radius, left + width - radius, top + height - radius
    mid = left + width / 2
    return [(l, t), (mid, t), (r, t), (l, b), (mid, b), (r, b)]


def ball_drops(start, direction, pocket_index: int, table, radius: float, others) -> bool:
    """Does a ball sent from ``start`` along ``direction`` drop in that pocket
    (straight, no cushion first), with ``others`` (x, y, r) in the way?"""
    left, top, width, height = table
    bounds = (left + radius, top + radius, left + width - radius, top + height - radius)
    px, py, hole = pocket_holes(table)[pocket_index]
    x, y = start
    ux, uy = direction
    s_pocket = (px - x) * ux + (py - y) * uy
    if s_pocket <= 0:
        return False
    s_exit = _to_bounds(x, y, ux, uy, bounds)
    if s_pocket > s_exit + POT_REACH_RADII * radius:
        return False  # the cushion before it
    if abs((px - x) * uy - (py - y) * ux) > hole - POT_DROP_RADII * radius:
        return False
    mx, my = mouth_points(table, radius)[pocket_index]
    if math.hypot(x + ux * s_exit - mx, y + uy * s_exit - my) > MOUTH_REACH_RADII * radius:
        return False  # the jaw
    return _first_contact(x, y, ux, uy, min(s_exit, s_pocket), radius, others) is None


def _scratches(start, direction, table, radius: float, others, bounces: int = SCRATCH_BOUNCES) -> bool:
    """Would the cue ball sent from ``start`` along ``direction`` reach a
    pocket, straight or after up to ``bounces`` cushions (mirror rebounds)?
    No jaw test: a scratch counts on any part of the pocket."""
    left, top, width, height = table
    bounds = (left + radius, top + radius, left + width - radius, top + height - radius)
    x, y = start
    ux, uy = direction
    if ux == 0 and uy == 0:
        return False
    holes = pocket_holes(table)
    for _ in range(bounces + 1):
        s_exit = _to_bounds(x, y, ux, uy, bounds)
        if _first_contact(x, y, ux, uy, s_exit, radius, others) is not None:
            return False
        for px, py, hole in holes:
            s = (px - x) * ux + (py - y) * uy
            if 0 < s <= s_exit + POT_REACH_RADII * radius and                     abs((px - x) * uy - (py - y) * ux) <= hole - POT_DROP_RADII * radius:
                return True
        x, y = x + ux * s_exit, y + uy * s_exit
        if abs(x - bounds[0]) < 1e-6 or abs(x - bounds[2]) < 1e-6:
            ux = -ux
        if abs(y - bounds[1]) < 1e-6 or abs(y - bounds[3]) < 1e-6:
            uy = -uy
    return False


class _Shot:
    """The cue ball at ``cue`` aimed at ball ``target`` of ``balls`` (every
    ball but the cue ball) for pocket ``pocket_index``."""

    def __init__(self, table, cue, balls, target: int, pocket_index: int, radius: float):
        self.table, self.cue, self.balls, self.target = table, cue, balls, target
        self.pocket_index, self.radius = pocket_index, radius
        left, top, width, height = table
        self.bounds = (left + radius, top + radius, left + width - radius, top + height - radius)
        self.others = [b for i, b in enumerate(balls) if i != target]

    def contact(self, aim_deg: float):
        """(ghost, object direction, cue direction, cut) for this aim, or None
        when the cue ball does not reach the target first."""
        ux, uy = math.cos(math.radians(aim_deg)), math.sin(math.radians(aim_deg))
        cx, cy = self.cue
        limit = _to_bounds(cx, cy, ux, uy, self.bounds) + 1e-6
        hit = _first_contact(cx, cy, ux, uy, limit, self.radius, self.balls)
        if hit is None or hit[1] != self.target:
            return None
        gx, gy = cx + ux * hit[0], cy + uy * hit[0]
        bx, by, _ = self.balls[self.target]
        vx, vy = _unit(bx - gx, by - gy)
        cut = math.degrees(math.acos(float(np.clip(ux * vx + uy * vy, -1.0, 1.0))))
        return (gx, gy), (vx, vy), (ux, uy), cut

    def pots(self, aim_deg: float) -> bool:
        found = self.contact(aim_deg)
        if found is None:
            return False
        _, direction, _, cut = found
        if cut > MAX_CUT_DEG:
            return False
        bx, by, _ = self.balls[self.target]
        return ball_drops((bx, by), direction, self.pocket_index, self.table, self.radius, self.others)

    def edge(self, aim_deg: float, sign: float) -> float:
        """How far (degrees) the aim can turn towards ``sign`` and still pot."""
        step, good = .005, 0.0
        while good < WINDOW_REACH_DEG:
            if not self.pots(aim_deg + sign * (good + step)):
                break
            good += step
            step *= 2
        else:
            return WINDOW_REACH_DEG
        lo, hi = good, good + step
        for _ in range(12):
            mid = (lo + hi) / 2
            if self.pots(aim_deg + sign * mid):
                lo = mid
            else:
                hi = mid
        return lo


def find_shots(table, cue, balls, targets=None, radius: float | None = None,
               show: int = SHOW) -> list[Recommendation]:
    """The best straight pots for the cue ball at ``cue`` (x, y[, r]).

    ``balls``: every ball on the table but the cue ball, (x, y, r[, ...]);
    ``targets``: indexes into ``balls`` the player may pot (default all).
    Ranked by chance, at most ``show``, none below ``MIN_CHANCE``."""
    if table is None or cue is None or not balls:
        return []
    plain = [(float(b[0]), float(b[1]), float(b[2])) for b in balls]
    if radius is None:
        radius = float(np.median([b[2] for b in plain] + ([cue[2]] if len(cue) > 2 else [])))
    cue_xy = (float(cue[0]), float(cue[1]))
    holes = pocket_holes(table)
    found = []
    for target in range(len(plain)) if targets is None else targets:
        bx, by, _ = plain[target]
        for pocket_index, (px, py, _) in enumerate(holes):
            vx, vy = _unit(px - bx, py - by)
            gx, gy = bx - 2 * radius * vx, by - 2 * radius * vy
            if math.hypot(gx - cue_xy[0], gy - cue_xy[1]) < radius:
                continue
            shot = _Shot(table, cue_xy, plain, target, pocket_index, radius)
            aim = math.degrees(math.atan2(gy - cue_xy[1], gx - cue_xy[0]))
            if not shot.pots(aim):
                continue
            lo, hi = aim - shot.edge(aim, -1), aim + shot.edge(aim, 1)
            middle = (lo + hi) / 2
            contact = shot.contact(middle)
            if contact is None:
                continue
            ghost, direction, (ux, uy), cut = contact
            half = (hi - lo) / 2
            chance = math.erf(half / (AIM_SPREAD_DEG * math.sqrt(2)))
            # Stun: the cue ball leaves along the tangent; nearly full hits
            # follow on along the aim too.
            others = [b for i, b in enumerate(plain) if i != target]
            tx, ty = ux - (ux * direction[0] + uy * direction[1]) * direction[0], \
                uy - (ux * direction[0] + uy * direction[1]) * direction[1]
            scratch = math.hypot(tx, ty) > .05 and _scratches(ghost, _unit(tx, ty), table, radius, others)
            if cut < FOLLOW_CUT_DEG:
                scratch = scratch or _scratches(ghost, (ux, uy), table, radius, others)
            if scratch:
                chance *= SCRATCH_FACTOR
            if chance < MIN_CHANCE:
                continue
            found.append(Recommendation(ball=plain[target], pocket=(px, py), pocket_index=pocket_index,
                                        ghost=ghost, aim_deg=middle, window=(lo, hi), cut_deg=cut,
                                        chance=chance, scratch=scratch))
    found.sort(key=lambda r: -r.chance)
    return found[:show]


def _angle_off(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def lined_up(recommendations, cue, ghost, target=None) -> list[Recommendation]:
    """Mark the recommendation the game's own aim lies on: the direction from
    the cue ball to the game's ghost ring inside its window (and the game's
    target, when known, that ball)."""
    if not recommendations or cue is None or ghost is None:
        return list(recommendations or [])
    aim = math.degrees(math.atan2(ghost[1] - cue[1], ghost[0] - cue[0]))
    out = []
    for rec in recommendations:
        inside = _angle_off(aim, rec.window[0]) >= 0 and _angle_off(rec.window[1], aim) >= 0
        if inside and target is not None:
            inside = math.hypot(target[0] - rec.ball[0], target[1] - rec.ball[1]) <= rec.ball[2] * 1.5
        out.append(replace(rec, lined_up=inside) if inside != rec.lined_up else rec)
    return out


def practice_targets(balls, eight=None) -> list[int]:
    """Practice: every ball but the 8 may be potted; the 8 once it is the last.
    ``balls`` as in ``find_shots``; ``eight`` (x, y[, r]) the 8 when known."""
    if eight is None:
        return list(range(len(balls)))
    rest = [i for i, b in enumerate(balls) if math.hypot(b[0] - eight[0], b[1] - eight[1]) > b[2] * .5]
    return rest if rest else list(range(len(balls)))


def game_targets(balls, eight=None, hud=None, looks=None) -> list[int] | None:
    """Which balls may be recommended, from the game's top bar
    (``hud_reader.Hud``); None: recommend nothing now.

    Practice (or no bar read): every ball but the 8, the 8 once last. A
    two-player game: nothing on the other player's turn or when the turn is
    not read; on an open table every ball but the 8; with the group cleared
    only the 8; with a group (solids or stripes) only the balls surely the
    player's (``ball_identity.my_balls`` from the balls' ``looks``: colour
    and white matched to the numbers the bar lists), nothing when that
    cannot be told."""
    if hud is None or hud.mode != "match":
        return practice_targets(balls, eight)
    if hud.turn != "me":
        return None
    group = hud.my_group
    if group == "eight":
        if eight is None:
            return None
        found = [i for i, b in enumerate(balls) if math.hypot(b[0] - eight[0], b[1] - eight[1]) <= b[2] * .5]
        return found or None
    if group == "open":
        # The 8 is never a target here, even when it is the only ball found.
        rest = [i for i, b in enumerate(balls)
                if eight is None or math.hypot(b[0] - eight[0], b[1] - eight[1]) > b[2] * .5]
        return rest or None
    if group in ("solids", "stripes"):
        from ball_identity import my_balls
        mine = my_balls(balls, looks, hud)
        return mine or None
    return None


def recommend_allowed(hud, practice: bool, game: bool) -> bool:
    """Whether to recommend at all: in practice with its switch on, in a
    two-player game only with the game switch on (the player turns it on for a
    game against a friend or a bot; the screen cannot tell that from a ranked
    game), and with the bar not read only with the game switch on."""
    mode = hud.mode if hud is not None else None
    if mode == "practice":
        return practice
    return game


class ShotAdvisor:
    """Recommendations for the overlay, worked out again only when the balls,
    the cue ball (``MOVE_PX``) or the balls that may be potted changed; the
    lining up is checked every frame.

    While the game draws its aim line the balls are still and it is a shot.
    Without it (games where the pocket is called first: no aim line until it
    is; or the balls still rolling) the balls must have stayed put for
    ``STILL_SECONDS`` first: the turn read from the top bar can lag the
    balls stopping by up to a second (two readings half a second apart)."""

    MOVE_PX = 2.0
    STILL_SECONDS = 1.5

    def __init__(self):
        self.reset()

    def reset(self):
        self._key = None
        self._since = 0.0
        self._targets = None
        self._shots: list[Recommendation] = []

    def _same(self, key) -> bool:
        if self._key is None or key[0] != self._key[0] or len(key[1]) != len(self._key[1]):
            return False
        return all(math.hypot(a[0] - b[0], a[1] - b[1]) <= self.MOVE_PX
                   for a, b in zip(key[1], self._key[1]))

    def update(self, detection, hud=None, now: float | None = None) -> list[Recommendation]:
        """The shots to draw for this detection (empty without a cue ball,
        when the top bar ``hud`` says it is not the player's shot, or with no
        aim line before the balls have been still ``STILL_SECONDS``)."""
        now = time.monotonic() if now is None else now
        if detection.table is None or detection.cue is None or not detection.balls:
            return []
        cue = detection.cue
        balls = [b for b in detection.balls
                 if b[3] != "cue" and math.hypot(b[0] - cue[0], b[1] - cue[1]) > cue[2] * .5]
        key = (tuple(detection.table), [tuple(cue[:2])] + sorted((b[0], b[1]) for b in balls))
        if not self._same(key):
            self._key, self._since, self._targets = key, now, None
        # Still rolling: no shots, and no work telling the balls apart.
        if not getattr(detection, "aim_segments", None) and now - self._since < self.STILL_SECONDS:
            return []
        targets = game_targets(balls, getattr(detection, "eight", None), hud, getattr(detection, "ball_looks", None))
        if targets is None:
            return []
        if targets != self._targets:
            self._targets = targets
            self._shots = find_shots(detection.table, cue, balls, targets)
        return lined_up(self._shots, cue, getattr(detection, "ghost", None), getattr(detection, "target", None))
