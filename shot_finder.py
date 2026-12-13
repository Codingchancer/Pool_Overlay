"""Shot recommender: pots ranked by how much aim error they allow.

Pure numpy, no Qt. For each ball the player may pot and each of the six
pockets, four kinds of shot:

* **straight**: the cue ball hits the ball, the ball goes straight in;
* **bank**: the ball goes in off one cushion;
* **kick**: the cue ball goes off one cushion first, then hits the ball;
* **combination**: the cue ball hits another ball the player may pot, which
  knocks the ball in.

A shot is followed for a cue ball direction (``_Shot.play``: balls in the way,
the cuts, where a ball meets a cushion, whether the ball drops) and offered
when some direction pots it. Where to look first comes from mirror images (the
pocket mirrored in the cushion for a bank, the ghost spot for a kick) and, for
a combination, from the pocket back through both balls; each with the ball
sent at points across the pocket's opening (``ACROSS``).

How likely it is to go in is measured as the **aim window**: how far the cue
ball's direction can be turned either way and the same shot still pot (balls
in the way, the cuts, the distances, a combination's lever and the pocket's
opening are all in it). The recommended aim is the middle of that window; the
chance shown is the share of aims within it for a player whose aim is off by
``AIM_SPREAD_DEG`` (typical) on balls the detector read
``POSITION_SPREAD_RADII`` off (``_aim_spread``: a short shot, a bank's narrow
window and a combination's second ball suffer most). A bounce is planned as
a mirror (angle in = angle out, as the overlay draws its own paths:
``detector.trace_bounces``), but a real rebound also depends on speed and
spin, so the chance of a bank or kick also counts how far the rebound may
turn and still pot, for a rebound off by ``CUSHION_SPREAD_DEG`` (typical, at
45 degrees to the cushion). A cue
ball that follows a pocket after the hit (a scratch) lowers it. Per ball and
pocket only the best kind is kept; at most ``SHOW`` shots are shown, and when
none reaches ``MIN_CHANCE`` the best one alone: a layout gets a shot whenever
one of these kinds pots at all.

Equal-mass, no-spin, no-throw geometry with the detector's pocket model
(``detector.pocket_holes``, a ball drops when its centre line passes within
the hole radius less ``POT_DROP_RADII`` radii of the pocket centre) and the
simulator's jaws (``MOUTH_REACH_RADII``), which narrow a middle pocket for a
ball coming in at an angle. Two cushions, kicks into combinations and where
the cue ball ends up are later steps.

A visual aid only: nothing here sends input to the game.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np

from detector import POT_DROP_RADII, POT_REACH_RADII, pocket_holes

# Thinner cuts than this are not offered (the ball barely moves and the
# window is tiny anyway); in a combination, at either ball.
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
# How far off a ball's centre is read, per axis, in radii (typical): on the
# user's real frames the detector is 1.0 px typical from a ball's outline at
# a radius of ~20 px. A ball read that far off moves the ghost the cue ball
# must reach as far, and so the aim by that over the cue ball's way there: on
# synthetic layouts read 0.05 radii off, aimed at the middle, straight pots
# dropped 85%, combinations 64%, banks 37% (their cue ball's way is short,
# ~10 radii, and their windows narrow), kicks 90% (a long way). The chance
# takes it in as more aim error (``_aim_spread``).
POSITION_SPREAD_RADII = .04
# How far a real rebound typically turns from the mirror one, in degrees, for
# a ball meeting the cushion at 45 deg; it shrinks towards straight on and
# along the cushion (sin of twice the angle), to CUSHION_SPREAD_FLOOR of it.
# A guess, as AIM_SPREAD_DEG, to be fitted on logged real banks: none yet
# (2026-12-12), and the game draws no line past a cushion (its ring sits at
# the cushion: 64 public screenshots aimed into one). The simulator's cushion
# (``pool_physics``: 0.84 of the speed across it kept, friction along it)
# sends a ball back up to ~4.5 deg nearer straight out than a mirror; banks
# planned as mirrors drop 31 of 32 with a mirror cushion there and 15 of 32
# with its own (``shot_finder_check.py``). The spread is set wide so a bank or
# kick is offered over a straight pot only when it is clearly better.
CUSHION_SPREAD_DEG = 2.0
CUSHION_SPREAD_FLOOR = .25
# A bounce closer than this (ball radii) to where a cushion meets a pocket
# (``mouth_points``) is the pocket or its jaw, not a clean rebound (on the
# drawn table a ball drops within 2 radii of it: ``fake_game.truth_path``).
BOUNCE_CLEAR_RADII = 3.0
# A combination's first ball at most this far (centre to centre, radii) from
# the ball it knocks in; the window decides the rest (a long combination's is
# tiny).
COMBO_REACH_RADII = 30.0
# A cue ball that would follow a pocket after the hit (straight on with a
# stun shot, or after a full hit with follow) keeps this share of its chance.
SCRATCH_FACTOR = .6
# Cushions the scratch check follows the cue ball through.
SCRATCH_BOUNCES = 1
# Cuts thinner than this send the cue ball forward along the aim too (follow).
FOLLOW_CUT_DEG = 10.0
# At most SHOW shots are shown, none below MIN_CHANCE unless no shot reaches
# it: then the best one alone.
MIN_CHANCE = .05
SHOW = 3
# How far the window searches turn the aim, or a rebound, either way, and to
# what precision (degrees).
WINDOW_REACH_DEG = 12.0
REACH_PRECISION_DEG = .002
# Where across the pocket's opening the ball is first sent, as shares of the
# hole's radius either side of its centre, the centre first: a ball coming in
# at an angle drops only for directions past the near jaw, off the line to the
# pocket's centre (the user's black table, 2026-12-12: the 3 going in at 16
# deg to the top cushion dropped only 2-3 deg off that line, and the one shot
# that was there was never offered). The window is then measured from there.
ACROSS = (0.0, .125, -.125, .25, -.25, .375, -.375, .5, -.5, .625, -.625, .75, -.75, .875, -.875)
KINDS = ("straight", "bank", "kick", "combo")
# A kick or combination is tried from at most this many of the ways the ball
# goes straight in (the nearest the pocket's centre, then the outermost two):
# what blocks one blocks them all, and each costs a whole shot followed.
START_WAYS = 3
# A ball and pocket whose straight pot has this chance or more are not tried
# as a bank, kick or combination (they would not beat it; time on the
# window's thread).
STRAIGHT_IS_ENOUGH = .8
# Cushions: 0 left, 1 top, 2 right, 3 bottom; the pockets on each (in the
# order of ``pocket_holes``), which no ball is banked into off it.
POCKETS_ON = ({0, 3}, {0, 1, 2}, {2, 5}, {3, 4, 5})
# Ball in hand (``find_placements``: after a foul the cue ball may be put
# anywhere on the table): behind where the cue ball must touch the first
# ball, it is tried at these distances (ball radii from that spot) and cuts
# (degrees, either way), and each spot's shot is measured as any other
# (``_measure``). Spots straight behind get the follow scratch (the cue ball
# sent straight on follows the ball in) and short ones the reading error
# (``_aim_spread``: a ball read off turns a short aim the most), so the best
# lie ~6-9 radii back at a slight cut; whole layouts are in
# ``shot_finder_check.py --in-hand``.
PLACE_RADII = (8.0, 5.0, 12.0)
PLACE_CUTS_DEG = (15.0, -15.0, 25.0, -25.0, 6.0, -6.0, 40.0, -40.0)
# A spot keeps this much room (radii) between the cue ball and every ball and
# cushion line, and stays off the pockets.
PLACE_ROOM_RADII = .3
# Ways a ball goes in are tried in order of how far its direction may turn
# and still drop; one is skipped when even its best spot could not reach
# the shots kept (``_placement_scale``, with this much to spare).
PLACE_BOUND_SPARE = 1.5
# A combination's first ball frozen to the potted one is tried pushed these
# ways (degrees from the line of centres).
FROZEN_PUSH_DEG = (0.0, 30.0, -30.0, 55.0, -55.0)
# The game shows the glove at the break too, where the cue ball goes behind
# the head string and the shot is the break: no spots while the balls are
# racked (``racked``: RACK_BALLS or more within RACK_RADII of their median
# place, a full rack's within 4.6; on the real breaks the detector found 9
# to 15 of the rack, and false balls elsewhere, up to 4).
RACK_BALLS = 8
RACK_RADII = 5.5


@dataclass(frozen=True)
class Recommendation:
    """One shot: pot ``ball`` (x, y, r) in the pocket at ``pocket`` (x, y).

    ``kind``: "straight", "bank", "kick" or "combo"; ``cushion`` the one a
    bank or kick goes off (0 left, 1 top, 2 right, 3 bottom); ``first`` the
    ball the cue ball hits first (``ball`` but in a combination). ``ghost`` is
    where the cue ball's centre is when it touches that ball, aimed at the
    middle of the window; ``aim_deg`` the cue ball's direction from where it
    lies (image coordinates: 0 = right, 90 = down); ``window`` the aim
    directions (lo, hi) that still pot it; ``cut_deg`` the cut at the first
    ball; ``chance`` 0..1 (``aim_chance``: from the aim window alone, before
    the rebound's and the scratch's share); ``scratch`` whether the cue ball
    may follow a pocket; ``lined_up`` whether the game's own aim (its ghost
    ring) lies in the window now. Paths are points of a ball's centre:
    ``cue_path`` the cue ball's to the ghost (by its cushion in a kick),
    ``ball_path`` the potted ball's to the pocket (by its cushion in a bank),
    ``first_path`` a combination's first ball's to where it touches the
    potted one. ``place``: with ball in hand, where to put the cue ball (its
    centre; ``cue_path`` starts there), else None."""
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
    kind: str = "straight"
    first: tuple[float, float, float] | None = None
    cushion: int | None = None
    cue_path: tuple = ()
    ball_path: tuple = ()
    first_path: tuple = ()
    aim_chance: float | None = None
    place: tuple[float, float] | None = None

    @property
    def window_deg(self) -> float:
        """Half the window: how far off the aim may be either way."""
        return (self.window[1] - self.window[0]) / 2


def _unit(dx: float, dy: float) -> tuple[float, float]:
    length = math.hypot(dx, dy)
    return (dx / length, dy / length) if length > 1e-9 else (0.0, 0.0)


def _angle(ux: float, uy: float, vx: float, vy: float) -> float:
    """Degrees between two unit directions."""
    return math.degrees(math.acos(max(-1.0, min(1.0, ux * vx + uy * vy))))


def _turned(ux: float, uy: float, degrees: float) -> tuple[float, float]:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return ux * c - uy * s, ux * s + uy * c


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


def _side(x: float, y: float, bounds) -> int | None:
    """The cushion (0 left, 1 top, 2 right, 3 bottom) whose line a ball's
    centre at (x, y) lies on; None off them, or on two (a corner)."""
    left, top, right, bottom = bounds
    eps = 1e-6 * max(1.0, right - left)
    on = [i for i, d in enumerate((x - left, y - top, right - x, bottom - y)) if abs(d) < eps]
    return on[0] if len(on) == 1 else None


def _mirror(x: float, y: float, cushion: int, bounds) -> tuple[float, float]:
    """(x, y) mirrored in a cushion's line (where a ball's centre is when it
    touches that cushion)."""
    left, top, right, bottom = bounds
    if cushion == 0:
        return 2 * left - x, y
    if cushion == 1:
        return x, 2 * top - y
    if cushion == 2:
        return 2 * right - x, y
    return x, 2 * bottom - y


def _first_contact(x: float, y: float, ux: float, uy: float, limit: float, radius: float, balls,
                   skip: int | None = None):
    """(distance, index) where a ball moving along the ray first touches one of
    ``balls`` (x, y, r) within ``limit``, ball ``skip`` left out; or None."""
    best = None
    for index, (bx, by, br) in enumerate(balls):
        if index == skip:
            continue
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
            if 0 < s <= s_exit + POT_REACH_RADII * radius and \
                    abs((px - x) * uy - (py - y) * ux) <= hole - POT_DROP_RADII * radius:
                return True
        x, y = x + ux * s_exit, y + uy * s_exit
        if abs(x - bounds[0]) < 1e-6 or abs(x - bounds[2]) < 1e-6:
            ux = -ux
        if abs(y - bounds[1]) < 1e-6 or abs(y - bounds[3]) < 1e-6:
            uy = -uy
    return False


def _reach(test, limit: float = WINDOW_REACH_DEG) -> float:
    """How far x can go from 0 (at most ``limit``) with ``test(x)`` still
    true, ``test(0)`` being true: doubling steps, then halving to
    ``REACH_PRECISION_DEG``."""
    step, good = .005, 0.0
    while good < limit:
        if not test(good + step):
            break
        good += step
        step *= 2
    else:
        return limit
    lo, hi = good, good + step
    while hi - lo > REACH_PRECISION_DEG:
        mid = (lo + hi) / 2
        if test(mid):
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class _Play:
    """A shot followed for one cue ball direction (``_Shot.play``)."""
    ghost: tuple[float, float]
    cut: float
    cue_dir: tuple[float, float]       # the cue ball's direction at the first ball
    first_dir: tuple[float, float]     # the first ball's direction after it
    cue_path: tuple
    ball_path: tuple
    first_path: tuple = ()
    incidence: float | None = None     # a bounce's angle to straight on (degrees)


class _Shot:
    """The cue ball at ``cue`` potting ball ``target`` of ``balls`` (every
    ball but the cue ball) in pocket ``pocket_index``: ``kind`` "straight",
    "bank" or "kick" (off ``cushion``: 0 left, 1 top, 2 right, 3 bottom), or
    "combo" (the cue ball hits ball ``first``, which knocks it in)."""

    def __init__(self, table, cue, balls, target: int, pocket_index: int, radius: float,
                 kind: str = "straight", cushion: int | None = None, first: int | None = None):
        self.table, self.cue, self.balls, self.target = table, cue, balls, target
        self.pocket_index, self.radius = pocket_index, radius
        self.kind, self.cushion = kind, cushion
        self.first = target if first is None else first
        left, top, width, height = table
        self.bounds = (left + radius, top + radius, left + width - radius, top + height - radius)
        self.mouths = mouth_points(table, radius)
        self.pocket = pocket_holes(table)[pocket_index][:2]
        # In the potted ball's way: every ball but it and the first ball (a
        # combination's has moved on).
        self.others = [b for i, b in enumerate(balls) if i not in (target, self.first)]

    def _bounce(self, x: float, y: float, ux: float, uy: float, turn: float):
        """(distance, point, rebound, angle to straight on) where a ball's
        centre going from (x, y) along (ux, uy) meets the cushion line: the
        rebound mirrored, then turned by ``turn`` degrees. None unless that
        is this shot's cushion, a radius away or more (a ball frozen to it is
        pinched) and clear of the pockets."""
        s = _to_bounds(x, y, ux, uy, self.bounds)
        if s < self.radius:
            return None
        bx, by = x + ux * s, y + uy * s
        if _side(bx, by, self.bounds) != self.cushion:
            return None
        clear = BOUNCE_CLEAR_RADII * self.radius
        if any(math.hypot(bx - self.mouths[i][0], by - self.mouths[i][1]) < clear for i in POCKETS_ON[self.cushion]):
            return None
        if self.cushion in (0, 2):
            incidence = math.degrees(math.acos(min(1.0, abs(ux))))
            ux = -ux
        else:
            incidence = math.degrees(math.acos(min(1.0, abs(uy))))
            uy = -uy
        if turn:
            ux, uy = _turned(ux, uy, turn)
        return s, (bx, by), (ux, uy), incidence

    def contact(self, aim_deg: float, turn: float = 0.0):
        """(ghost, first ball's direction, cue ball's direction there, cut,
        cue ball's path, its bounce's angle or None) for this aim; None when
        the cue ball does not reach the first ball first (by the cushion, in a
        kick). ``turn``: a kick's rebound turned that far from the mirror."""
        r = self.radius
        ux, uy = math.cos(math.radians(aim_deg)), math.sin(math.radians(aim_deg))
        cx, cy = self.cue
        path = [(cx, cy)]
        incidence = None
        if self.kind == "kick":
            s = _to_bounds(cx, cy, ux, uy, self.bounds)
            if _first_contact(cx, cy, ux, uy, s, r, self.balls) is not None:
                return None
            hit = self._bounce(cx, cy, ux, uy, turn)
            if hit is None:
                return None
            _, (cx, cy), (ux, uy), incidence = hit
            path.append((cx, cy))
        limit = _to_bounds(cx, cy, ux, uy, self.bounds) + 1e-6
        hit = _first_contact(cx, cy, ux, uy, limit, r, self.balls)
        if hit is None or hit[1] != self.first:
            return None
        gx, gy = cx + ux * hit[0], cy + uy * hit[0]
        path.append((gx, gy))
        fx, fy, _ = self.balls[self.first]
        vx, vy = _unit(fx - gx, fy - gy)
        return (gx, gy), (vx, vy), (ux, uy), _angle(ux, uy, vx, vy), tuple(path), incidence

    def play(self, aim_deg: float, turn: float = 0.0) -> _Play | None:
        """The shot for this cue ball direction, or None when it does not pot
        this way (the same first ball, cushion and pocket). ``turn`` turns the
        rebound of a bank or kick that far (degrees) from the mirror one."""
        found = self.contact(aim_deg, turn if self.kind == "kick" else 0.0)
        if found is None:
            return None
        ghost, (vx, vy), cue_dir, cut, cue_path, incidence = found
        if cut > MAX_CUT_DEG:
            return None
        r = self.radius
        first_dir = (vx, vy)
        first_path = ()
        if self.kind == "combo":
            fx, fy, _ = self.balls[self.first]
            limit = _to_bounds(fx, fy, vx, vy, self.bounds) + 1e-6
            hit = _first_contact(fx, fy, vx, vy, limit, r, self.balls, skip=self.first)
            if hit is None or hit[1] != self.target:
                return None
            ax, ay = fx + vx * hit[0], fy + vy * hit[0]
            bx, by, _ = self.balls[self.target]
            wx, wy = _unit(bx - ax, by - ay)
            if _angle(vx, vy, wx, wy) > MAX_CUT_DEG:
                return None
            first_path = ((fx, fy), (ax, ay))
            vx, vy = wx, wy
        bx, by, _ = self.balls[self.target]
        ball_path = [(bx, by)]
        start = (bx, by)
        if self.kind == "bank":
            s = _to_bounds(bx, by, vx, vy, self.bounds)
            if _first_contact(bx, by, vx, vy, s, r, self.others) is not None:
                return None
            hit = self._bounce(bx, by, vx, vy, turn)
            if hit is None:
                return None
            _, start, (vx, vy), incidence = hit
            ball_path.append(start)
        if not ball_drops(start, (vx, vy), self.pocket_index, self.table, r, self.others):
            return None
        ball_path.append(self.pocket)
        return _Play(ghost, cut, cue_dir, first_dir, cue_path, tuple(ball_path), first_path, incidence)

    def pots(self, aim_deg: float) -> bool:
        return self.play(aim_deg) is not None

    def edge(self, aim_deg: float, sign: float) -> float:
        """How far (degrees) the aim can turn towards ``sign`` and still pot."""
        return _reach(lambda x: self.pots(aim_deg + sign * x))


def _ghost(ball, direction, radius: float) -> tuple[float, float]:
    """Where the hitting ball's centre is when it sends ``ball`` along ``direction``."""
    return ball[0] - 2 * radius * direction[0], ball[1] - 2 * radius * direction[1]


def _aim_at(cue, point, radius: float) -> float | None:
    """The cue ball's direction (degrees) to ``point``; None when it is on it."""
    if math.hypot(point[0] - cue[0], point[1] - cue[1]) < radius:
        return None
    return math.degrees(math.atan2(point[1] - cue[1], point[0] - cue[0]))


def _across(start, aim_point, hole: float):
    """Directions from ``start`` to the points across a pocket's opening
    (``ACROSS``) round ``aim_point`` (the pocket, or its mirror image)."""
    vx, vy = _unit(aim_point[0] - start[0], aim_point[1] - start[1])
    for share in ACROSS:
        yield _unit(aim_point[0] - share * hole * vy - start[0], aim_point[1] + share * hole * vx - start[1])


def _start_aims(shot: _Shot, straight_in, hole: float):
    """Cue ball directions to try first for ``shot``, from its geometry for
    each way the ball can be sent in (``straight_in``: directions from the
    ball that drop straight; a bank's are worked out here), one at a time."""
    r, cue = shot.radius, shot.cue
    ball = shot.balls[shot.target][:2]
    if shot.kind == "straight":
        for u in straight_in:
            yield _aim_at(cue, _ghost(ball, u, r), r)
        return
    ways = straight_in
    if len(straight_in) > START_WAYS:
        cx, cy = straight_in[0]
        turned = sorted(straight_in, key=lambda u: cx * u[1] - cy * u[0])
        ways = [straight_in[0], turned[0], turned[-1]]
    if shot.kind == "kick":
        for u in ways:
            gx, gy = _ghost(ball, u, r)
            mx, my = _mirror(gx, gy, shot.cushion, shot.bounds)
            # The cue ball comes back off the cushion as from the mirror
            # image of where it lies: too thin a cut from there, no kick.
            cx, cy = _mirror(*cue, shot.cushion, shot.bounds)
            if _angle(*_unit(gx - cx, gy - cy), *u) <= MAX_CUT_DEG:
                yield _aim_at(cue, (mx, my), r)
        return
    if shot.kind == "combo":
        fx, fy, _ = shot.balls[shot.first]
        for u in ways:
            gx, gy = _ghost(ball, u, r)
            w = _unit(gx - fx, gy - fy)
            ax, ay = _ghost((fx, fy), w, r)
            if _angle(*w, *u) <= MAX_CUT_DEG and _angle(*_unit(ax - cue[0], ay - cue[1]), *w) <= MAX_CUT_DEG:
                yield _aim_at(cue, (ax, ay), r)
        return
    # A bank: the ball sent at the pocket's mirror image; only directions
    # whose bounce and drop work for the ball alone are tried with the cue ball.
    mirrored = _mirror(*shot.pocket, shot.cushion, shot.bounds)
    # The cut along the line to the mirror image first: the points across the
    # pocket turn it by less than twice their spread (and a degree).
    ux, uy = _unit(mirrored[0] - ball[0], mirrored[1] - ball[1])
    gx, gy = _ghost(ball, (ux, uy), r)
    spread = math.degrees(math.atan2(max(map(abs, ACROSS)) * hole,
                                     math.hypot(mirrored[0] - ball[0], mirrored[1] - ball[1])))
    if _angle(*_unit(gx - cue[0], gy - cue[1]), ux, uy) > MAX_CUT_DEG + 2 * spread + 1:
        return
    for ux, uy in _across(ball, mirrored, hole):
        gx, gy = _ghost(ball, (ux, uy), r)
        if _angle(*_unit(gx - cue[0], gy - cue[1]), ux, uy) > MAX_CUT_DEG:
            continue  # the cue ball cannot send it that way
        hit = shot._bounce(ball[0], ball[1], ux, uy, 0.0)
        if hit is None or _first_contact(ball[0], ball[1], ux, uy, hit[0], r, shot.others) is not None:
            continue
        if ball_drops(hit[1], hit[2], shot.pocket_index, shot.table, r, shot.others):
            yield _aim_at(cue, _ghost(ball, (ux, uy), r), r)


def _length(points) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def _aim_spread(shot: _Shot, play: _Play) -> float:
    """The aim's typical error for this shot (degrees): ``AIM_SPREAD_DEG``
    and the balls' read positions (``POSITION_SPREAD_RADII``) turned into aim.

    The cue ball and the first ball read off sideways to the cue ball's way
    move the aim by that over the way (unfolded off a kick's cushion). In a
    combination the first ball and the potted one read off sideways to the
    first ball's way turn that way by that over its leg, and the aim by that
    times how much less the aim turns than the first ball's way (``ratio``:
    the cue ball sends the first ball off at a cut, which magnifies the aim's
    turn by the way over the balls' diameter)."""
    r = shot.radius
    reach = max(r, _length(play.cue_path))
    sideways = 2 / reach ** 2
    if play.first_path:
        lever = 2 * r * math.cos(math.radians(play.cut))
        ratio = lever / (lever + reach)
        sideways += 2 * (ratio / max(r, _length(play.first_path))) ** 2
    position = math.degrees(POSITION_SPREAD_RADII * r)
    return math.sqrt(AIM_SPREAD_DEG ** 2 + position ** 2 * sideways)


def _along(points, distance: float) -> tuple[float, float]:
    """The point ``distance`` along a polyline (its end past that)."""
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        length = math.hypot(bx - ax, by - ay)
        if distance <= length and length > 0:
            return ax + (bx - ax) * distance / length, ay + (by - ay) * distance / length
        distance -= length
    return points[-1]


def _cue_after(shot: _Shot, start, direction, length: float):
    """The cue ball's path from ``start`` along ``direction``, mirrored off
    the cushions, ``length`` long."""
    x, y = start
    ux, uy = direction
    points = [(x, y)]
    left, top, right, bottom = shot.bounds
    while length > 1e-6 and len(points) < 4:
        s = min(_to_bounds(x, y, ux, uy, shot.bounds), length)
        x, y = x + ux * s, y + uy * s
        points.append((x, y))
        length -= s
        if abs(x - left) < 1e-6 or abs(x - right) < 1e-6:
            ux = -ux
        if abs(y - top) < 1e-6 or abs(y - bottom) < 1e-6:
            uy = -uy
    return points


def _kisses(shot: _Shot, play: _Play) -> bool:
    """Would the cue ball meet a banked ball coming back off its cushion?

    Both are followed from the hit at even speeds: the ball at cos(cut) of
    the cue ball's speed along its path to the pocket; the cue ball along the
    tangent at sin(cut) (a stun shot: at a full hit it stays where it touched
    the ball) and, rolling, towards where its natural roll takes it (5/7 of
    the tangent and 2/7 of its own direction), off the cushions as mirrors.
    A real bank of a ball near its cushion kissed the cue ball this way in
    the simulator: the cue ball ran off along the cushion beside it."""
    r = shot.radius
    ux, uy = play.cue_dir
    vx, vy = play.first_dir
    along = ux * vx + uy * vy
    tx, ty = ux - along * vx, uy - along * vy
    ball_path = play.ball_path
    ball_length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(ball_path, ball_path[1:]))
    if along <= 1e-6:
        return False
    duration = ball_length / along
    for cx, cy in ((tx, ty), (5 / 7 * tx + 2 / 7 * ux, 5 / 7 * ty + 2 / 7 * uy)):
        speed = math.hypot(cx, cy)
        cue_path = _cue_after(shot, play.ghost, _unit(cx, cy), speed * duration) if speed > 1e-6 else [play.ghost]
        step = .5 * r / max(along, speed)
        t = step
        while t < duration:
            bx, by = _along(ball_path, along * t)
            qx, qy = _along(cue_path, speed * t) if speed > 1e-6 else play.ghost
            if math.hypot(bx - qx, by - qy) < 1.9 * r:
                return True
            t += step
    return False


def _measure(shot: _Shot, aim: float, floor: float = 0.0) -> Recommendation | None:
    """The shot's window round ``aim`` (which pots) and what to show; None
    when its chance cannot be above ``floor`` (its aim window alone says so:
    the rebound and a scratch only lower it)."""
    lo, hi = aim - shot.edge(aim, -1), aim + shot.edge(aim, 1)
    middle = (lo + hi) / 2
    play = shot.play(middle)
    if play is None:
        return None
    root2 = math.sqrt(2)
    aim_chance = math.erf((hi - lo) / 2 / (_aim_spread(shot, play) * root2))
    if aim_chance <= floor or shot.kind == "bank" and _kisses(shot, play):
        return None
    chance = aim_chance
    if play.incidence is not None:
        spread = CUSHION_SPREAD_DEG * max(CUSHION_SPREAD_FLOOR, math.sin(math.radians(2 * play.incidence)))
        below = _reach(lambda d: shot.play(middle, turn=-d) is not None)
        above = _reach(lambda d: shot.play(middle, turn=d) is not None)
        chance *= .5 * (math.erf(below / (spread * root2)) + math.erf(above / (spread * root2)))
    if play.first_path and _length(play.first_path) < 1e-6:
        # A combination frozen together: the potted ball goes along the line
        # of centres whatever the aim, as the two balls are read
        # (POSITION_SPREAD_RADII each, sideways over their 2 radii apart).
        spread = math.degrees(math.sqrt(2) * POSITION_SPREAD_RADII / 2)
        start = play.ball_path[0]
        way = _unit(start[0] - play.first_path[0][0], start[1] - play.first_path[0][1])

        def drops(turn: float) -> bool:
            return ball_drops(start, _turned(*way, turn), shot.pocket_index, shot.table, shot.radius, shot.others)

        below, above = _reach(lambda d: drops(-d)), _reach(lambda d: drops(d))
        chance *= .5 * (math.erf(below / (spread * root2)) + math.erf(above / (spread * root2)))
    # Stun: the cue ball leaves along the tangent; nearly full hits follow on
    # along the aim too.
    r = shot.radius
    others = [b for i, b in enumerate(shot.balls) if i != shot.first]
    ux, uy = play.cue_dir
    vx, vy = play.first_dir
    along = ux * vx + uy * vy
    tx, ty = ux - along * vx, uy - along * vy
    scratch = math.hypot(tx, ty) > .05 and _scratches(play.ghost, _unit(tx, ty), shot.table, r, others)
    if play.cut < FOLLOW_CUT_DEG:
        scratch = scratch or _scratches(play.ghost, (ux, uy), shot.table, r, others)
    if scratch:
        chance *= SCRATCH_FACTOR
    return Recommendation(ball=shot.balls[shot.target], pocket=shot.pocket, pocket_index=shot.pocket_index,
                          ghost=play.ghost, aim_deg=middle, window=(lo, hi), cut_deg=play.cut, chance=chance,
                          scratch=scratch, kind=shot.kind, first=shot.balls[shot.first], cushion=shot.cushion,
                          cue_path=play.cue_path, ball_path=play.ball_path, first_path=play.first_path,
                          aim_chance=aim_chance)


def find_shots(table, cue, balls, targets=None, radius: float | None = None,
               show: int = SHOW, kinds=KINDS) -> list[Recommendation]:
    """The best pots for the cue ball at ``cue`` (x, y[, r]).

    ``balls``: every ball on the table but the cue ball, (x, y, r[, ...]);
    ``targets``: indexes into ``balls`` the player may pot, and so hit first
    (default all); ``kinds``: of ``KINDS``. The best kind per ball and pocket,
    ranked by chance, at most ``show``; below ``MIN_CHANCE`` only the best
    one, and only when no shot reaches it."""
    if table is None or cue is None or not balls:
        return []
    plain = [(float(b[0]), float(b[1]), float(b[2])) for b in balls]
    if radius is None:
        radius = float(np.median([b[2] for b in plain] + ([cue[2]] if len(cue) > 2 else [])))
    cue_xy = (float(cue[0]), float(cue[1]))
    targets = list(range(len(plain))) if targets is None else [int(t) for t in targets]
    best: dict[tuple[int, int], Recommendation] = {}

    def floor(key) -> float:
        """What a shot must beat to be shown: its ball and pocket's best so
        far, and the ``show``-th best shot (or MIN_CHANCE, or with none
        reaching that, the best)."""
        chances = sorted((rec.chance for rec in best.values()), reverse=True)
        good = [c for c in chances if c >= MIN_CHANCE]
        level = good[show - 1] if len(good) >= show else \
            MIN_CHANCE - 1e-9 if good else chances[0] if chances else 0.0
        return max(level, best[key].chance) if key in best else level

    def consider(shot, key, straight_in, hole):
        aim = next((a for a in _start_aims(shot, straight_in, hole) if a is not None and shot.pots(a)), None)
        if aim is None:
            return
        found = _measure(shot, aim, floor(key))
        if found is not None and (key not in best or found.chance > best[key].chance):
            best[key] = found

    # Straight pots first: they set what the others must beat.
    ways = []
    for target in targets:
        ball = plain[target][:2]
        others = [b for i, b in enumerate(plain) if i != target]
        for pocket_index, (px, py, hole) in enumerate(pocket_holes(table)):
            # Ways the ball goes straight in: straight shots', kicks' and
            # combinations' last leg.
            straight_in = [u for u in _across(ball, (px, py), hole)
                           if ball_drops(ball, u, pocket_index, table, radius, others)]
            ways.append((target, pocket_index, hole, straight_in))
            if "straight" in kinds and straight_in:
                consider(_Shot(table, cue_xy, plain, target, pocket_index, radius), (target, pocket_index),
                         straight_in, hole)
    for target, pocket_index, hole, straight_in in ways:
        key = (target, pocket_index)
        if key in best and best[key].chance >= STRAIGHT_IS_ENOUGH:
            continue
        ball = plain[target][:2]
        shots = []
        if "bank" in kinds:
            shots += [_Shot(table, cue_xy, plain, target, pocket_index, radius, "bank", cushion)
                      for cushion in range(4) if pocket_index not in POCKETS_ON[cushion]]
        if "kick" in kinds and straight_in:
            shots += [_Shot(table, cue_xy, plain, target, pocket_index, radius, "kick", cushion)
                      for cushion in range(4)]
        if "combo" in kinds and straight_in:
            shots += [_Shot(table, cue_xy, plain, target, pocket_index, radius, "combo", first=first)
                      for first in targets if first != target
                      and math.hypot(plain[first][0] - ball[0], plain[first][1] - ball[1])
                      <= COMBO_REACH_RADII * radius]
        for shot in shots:
            consider(shot, key, straight_in, hole)
    ranked = sorted(best.values(), key=lambda rec: -rec.chance)
    return [rec for rec in ranked if rec.chance >= MIN_CHANCE][:show] or ranked[:1]


def _spot_free(point, table, balls, radius: float) -> bool:
    """Can the cue ball be put with its centre at ``point``: inside the
    cushion lines and clear of every ball, with ``PLACE_ROOM_RADII`` to spare?"""
    left, top, width, height = table
    room = PLACE_ROOM_RADII * radius
    x, y = point
    if not (left + radius + room <= x <= left + width - radius - room
            and top + radius + room <= y <= top + height - radius - room):
        return False
    return all(math.hypot(x - b[0], y - b[1]) >= radius + b[2] + room for b in balls)


def _bank_ways(shot: _Shot, hole: float) -> list[tuple[float, float]]:
    """Directions ``shot``'s ball can be sent off its cushion that drop (the
    ball alone, before any cue ball: ``_start_aims`` for a bank, without the
    cuts)."""
    x, y = shot.balls[shot.target][:2]
    mirrored = _mirror(*shot.pocket, shot.cushion, shot.bounds)
    ways = []
    for ux, uy in _across((x, y), mirrored, hole):
        hit = shot._bounce(x, y, ux, uy, 0.0)
        if hit is None or _first_contact(x, y, ux, uy, hit[0], shot.radius, shot.others) is not None:
            continue
        if ball_drops(hit[1], hit[2], shot.pocket_index, shot.table, shot.radius, shot.others):
            ways.append((ux, uy))
    return ways


def _way_spread(ways, hole: float, reach: float) -> float:
    """How far (degrees) a ball's direction may roughly turn from the middle
    of ``ways`` (directions across a pocket's opening that drop, ``ACROSS``
    apart, ``reach`` from the ball to the pocket or its mirror image) and
    still drop: half their spread and one step."""
    mx, my = _unit(sum(u[0] for u in ways), sum(u[1] for u in ways))
    widest = max(_angle(mx, my, *u) for u in ways)
    step = math.degrees(math.atan2((ACROSS[1] - ACROSS[0]) * hole, max(reach, 1e-6)))
    return widest + step


def _placement_scale() -> float:
    """The most a spot's chance can draw from each degree its ball may turn:
    erf of the turn times this, over the cue ball's way to the touching spot
    (straight on, any distance: the window there is the turn times 2/(d + 2),
    d the way in radii, against ``_aim_spread``). A bank's rebound and a
    combination's second ball only take from it."""
    position = math.degrees(POSITION_SPREAD_RADII)
    best = 0.0
    for d in np.linspace(.5, 60.0, 600):
        best = max(best, 2 / (d + 2) / math.sqrt(AIM_SPREAD_DEG ** 2 + position ** 2 * 2 / d ** 2))
    return best / math.sqrt(2)


_PLACEMENT_SCALE = _placement_scale()


def racked(balls, radius: float) -> bool:
    """Are the object balls ``balls`` (x, y, ...) still racked for the break
    (see ``RACK_RADII``)? Balls found elsewhere do not matter."""
    if len(balls) < RACK_BALLS:
        return False
    packed = balls
    for _ in range(2):   # the median of all, then of those round it
        mx, my = float(np.median([b[0] for b in packed])), float(np.median([b[1] for b in packed]))
        packed = [b for b in balls if math.hypot(b[0] - mx, b[1] - my) <= RACK_RADII * radius]
        if len(packed) < RACK_BALLS:
            return False
    return True


def find_placements(table, balls, targets=None, radius: float | None = None,
                    show: int = SHOW, kinds=("straight", "bank", "combo")) -> list[Recommendation]:
    """Ball in hand: where to put the cue ball for the best pots.

    ``balls``: every ball on the table but the cue ball, (x, y, r[, ...]);
    ``targets`` as in ``find_shots``. Each way a ball can go in (straight;
    a ball that goes in straight from nowhere also off one cushion, or
    knocked in by another ball the player may hit) is tried behind where the
    cue ball must touch the first ball, at ``PLACE_RADII`` and
    ``PLACE_CUTS_DEG``, on spots the cue ball may take (``_spot_free``), and
    each spot's shot is measured as in ``find_shots``. Ways are tried in
    order of how far the ball may turn (``_way_spread``) until none could
    beat the shots kept (``_placement_scale``). The best spot per ball and
    pocket, ranked by chance, at most ``show``, with the same MIN_CHANCE
    rule; each recommendation's ``place`` is its spot."""
    if table is None or not balls:
        return []
    plain = [(float(b[0]), float(b[1]), float(b[2])) for b in balls]
    r = float(np.median([b[2] for b in plain])) if radius is None else float(radius)
    targets = list(range(len(plain))) if targets is None else [int(t) for t in targets]
    holes = pocket_holes(table)
    best: dict[tuple[int, int], Recommendation] = {}

    def level() -> float:
        """What a spot must beat to be among the shots kept."""
        good = sorted((rec.chance for rec in best.values() if rec.chance >= MIN_CHANCE), reverse=True)
        return good[show - 1] if len(good) >= show else 0.0

    def place(kind, target, pocket_index, cushion, first, way):
        """The best spot behind the first ball for sending it along ``way``."""
        fx, fy = plain[first][:2]
        gx, gy = fx - 2 * r * way[0], fy - 2 * r * way[1]
        key = (target, pocket_index)
        found = None
        for distance in PLACE_RADII:
            for cut in PLACE_CUTS_DEG:
                vx, vy = _turned(way[0], way[1], cut)
                spot = (gx - vx * distance * r, gy - vy * distance * r)
                if not _spot_free(spot, table, plain, r):
                    continue
                shot = _Shot(table, spot, plain, target, pocket_index, r, kind, cushion,
                             first if kind == "combo" else None)
                aim = math.degrees(math.atan2(gy - spot[1], gx - spot[0]))
                if not shot.pots(aim):
                    continue
                floor = max(level(), best[key].chance if key in best else 0.0,
                            found.chance if found is not None else 0.0)
                rec = _measure(shot, aim, floor)
                if rec is not None and (found is None or rec.chance > found.chance):
                    found = replace(rec, place=spot)
        if found is not None and (key not in best or found.chance > best[key].chance):
            best[key] = found

    def run(plans):
        for spread, kind, target, pocket_index, cushion, first, way in sorted(plans, key=lambda p: -p[0]):
            if math.erf(spread * _PLACEMENT_SCALE * PLACE_BOUND_SPARE) <= level():
                break
            place(kind, target, pocket_index, cushion, first, way)

    straight_ways = {}
    for target in targets:
        ball = plain[target][:2]
        others = [b for i, b in enumerate(plain) if i != target]
        for pocket_index, (px, py, hole) in enumerate(holes):
            ways = [u for u in _across(ball, (px, py), hole) if ball_drops(ball, u, pocket_index, table, r, others)]
            if ways:
                straight_ways[target, pocket_index] = (ways, hole)
    if "straight" in kinds:
        run([(_way_spread(ways, hole, math.hypot(holes[p][0] - plain[t][0], holes[p][1] - plain[t][1])),
              "straight", t, p, None, t, _unit(sum(u[0] for u in ways), sum(u[1] for u in ways)))
             for (t, p), (ways, hole) in straight_ways.items()])
    # A ball no spot pots straight: off a cushion, or knocked in.
    stuck = [t for t in targets if not any(key[0] == t for key in best)]
    plans = []
    for target in stuck:
        ball = plain[target][:2]
        for pocket_index, (px, py, hole) in enumerate(holes):
            if "bank" in kinds:
                for cushion in range(4):
                    if pocket_index in POCKETS_ON[cushion]:
                        continue
                    shot = _Shot(table, ball, plain, target, pocket_index, r, "bank", cushion)
                    ways = _bank_ways(shot, hole)
                    if ways:
                        mirrored = _mirror(px, py, cushion, shot.bounds)
                        plans.append((_way_spread(ways, hole, math.hypot(mirrored[0] - ball[0], mirrored[1] - ball[1])),
                                      "bank", target, pocket_index, cushion, target,
                                      _unit(sum(u[0] for u in ways), sum(u[1] for u in ways))))
            if "combo" in kinds and (target, pocket_index) in straight_ways:
                ways, hole = straight_ways[target, pocket_index]
                ux, uy = _unit(sum(u[0] for u in ways), sum(u[1] for u in ways))
                gx, gy = _ghost(ball, (ux, uy), r)
                spread = _way_spread(ways, hole, math.hypot(px - ball[0], py - ball[1]))
                for first in targets:
                    fx, fy = plain[first][:2]
                    leg = math.hypot(gx - fx, gy - fy)
                    if first == target or leg > COMBO_REACH_RADII * r:
                        continue
                    if leg >= r:
                        w = _unit(gx - fx, gy - fy)
                        cut = _angle(*w, ux, uy)
                        if cut > MAX_CUT_DEG:
                            continue
                        # The potted ball turns by the first ball's turn
                        # times (leg + lever) / lever (as in
                        # ``_aim_spread``): the first ball may turn that
                        # much less.
                        lever = 2 * r * math.cos(math.radians(cut))
                        plans.append((spread * lever / (lever + leg), "combo", target, pocket_index, None, first, w))
                        continue
                    # A first ball already where it must touch the potted one
                    # (frozen to it on the line in) sends it along the line
                    # of centres whichever way it is pushed: pushed straight
                    # along it, or at an angle where that way is blocked.
                    for turn in FROZEN_PUSH_DEG:
                        plans.append((spread, "combo", target, pocket_index, None, first, _turned(ux, uy, turn)))
    run(plans)
    ranked = sorted(best.values(), key=lambda rec: -rec.chance)
    return [rec for rec in ranked if rec.chance >= MIN_CHANCE][:show] or ranked[:1]


def _angle_off(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def lined_up(recommendations, cue, ghost, target=None) -> list[Recommendation]:
    """Mark the recommendation the game's own aim lies on: the direction from
    the cue ball to the game's ghost ring inside its window (and the game's
    target, when known, the ball the cue ball hits first). A kick's ring lies
    where the cue ball meets the cushion; one drawn past the bounce, at the
    ball, is mirrored back in the kick's cushion.

    With ball in hand (``place``) the direction is taken from the spot: the
    ring always touches the first ball, so a ring inside the window seen from
    there is on the stretch of that ball's side that pots, wherever the cue
    ball was really put (on the near side: seen from the spot, the far side
    lies in the same directions)."""
    if not recommendations or cue is None or ghost is None:
        return list(recommendations or [])
    out = []
    for rec in recommendations:
        origin = rec.place if rec.place is not None else cue
        points = [(ghost[0], ghost[1])]
        if rec.kind == "kick" and rec.cushion is not None and len(rec.cue_path) > 2:
            bx, by = rec.cue_path[1]
            points.append((2 * bx - ghost[0], ghost[1]) if rec.cushion in (0, 2) else (ghost[0], 2 * by - ghost[1]))
        inside = False
        for gx, gy in points:
            aim = math.degrees(math.atan2(gy - origin[1], gx - origin[0]))
            inside = inside or (_angle_off(aim, rec.window[0]) >= 0 and _angle_off(rec.window[1], aim) >= 0)
        first = rec.first or rec.ball
        if inside and rec.place is not None:
            inside = (math.hypot(ghost[0] - origin[0], ghost[1] - origin[1])
                      < math.hypot(first[0] - origin[0], first[1] - origin[1]))
        if inside and target is not None:
            inside = math.hypot(target[0] - first[0], target[1] - first[1]) <= first[2] * 1.5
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


def _unmatched(balls, others, reach: float) -> int:
    """How many of ``balls`` and ``others`` ((x, y) each) are left without a
    partner within ``reach`` when the closest pairs are matched first."""
    pairs = sorted((math.hypot(a[0] - b[0], a[1] - b[1]), i, j)
                   for i, a in enumerate(balls) for j, b in enumerate(others))
    used_a, used_b = set(), set()
    for distance, i, j in pairs:
        if distance > reach:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return len(balls) + len(others) - 2 * len(used_a)


class ShotAdvisor:
    """Recommendations for the overlay, worked out again only when the
    layout or the balls that may be potted changed; the lining up is checked
    every frame.

    While the game draws its aim line the balls are still and it is a shot.
    Without it (games where the pocket is called first: no aim line until it
    is; or the balls still rolling) the balls must have stayed put for
    ``STILL_SECONDS`` first: the turn read from the top bar can lag the
    balls stopping by up to a second (two readings half a second apart).

    Put means: the table within ``TABLE_RADII`` ball radii of where it was
    when the wait began, the cue ball and every other ball within
    ``MOVE_RADII``. A single ball found or lost on its own (a false ball in
    one detection) is no change; a ball that moved is (lost there and found
    here). Without an aim line the app runs a full detection about every half
    second, and on the stream those differ (the user's black and gold tables,
    20 copies each with stream noise, any two detections: table up to 1 px,
    balls ~0.3 radii, the worst one 0.53; a false ball in 4 of 20): a
    whole-pixel test (2 px, the table exact) started the wait again every
    time and nothing was ever recommended (2026-12-12, a game on the black
    table). ``MOVE_RADII`` leaves room for a noisier stream than that.

    Which ball is the cue ball is not part of that: with no aim line the
    detector can take a stripe turned end-on for it in one detection (1 of
    20 copies of that frame), which swapped two balls and started the wait
    again. The cue ball is the one most detections of the still layout took
    (``_vote``); a detection that took another changes nothing and keeps the
    shots shown. With an aim line the detection's own cue ball is used (its
    aim ray ends in the game's ghost ring)."""

    MOVE_RADII = .8
    TABLE_RADII = .5
    STILL_SECONDS = 1.5
    # Ball in hand: a detection that missed the glove (dragged fast, a
    # blurred frame) keeps the spots shown for this long while the other
    # balls stay put, rather than showing shots from where the ball is.
    HAND_HOLD_SECONDS = .6

    def __init__(self):
        self.reset()

    def reset(self):
        self._key = None
        self._since = 0.0
        self._votes: list[list] = []
        self._targets = None
        self._shot_cue = None
        self._shots: list[Recommendation] = []
        self._hand_key = None
        self._hand_targets = None
        self._hand_shots: list[Recommendation] = []
        self._hand_at = -math.inf

    def _in_hand(self, detection, cue, balls, radius: float, hud) -> list[Recommendation]:
        """Ball in hand: where to put the cue ball (``find_placements``),
        worked out again only when the other balls or the balls that may be
        potted changed; the cue ball itself moves as the player drags it.
        The balls stand still then (the glove shows once they stopped), so
        there is no wait."""
        key = (tuple(detection.table), [(b[0], b[1]) for b in balls], radius)
        reach = self.MOVE_RADII * radius
        # Normal shots are worked out afresh after the ball is placed.
        self._key, self._targets = None, None
        targets = game_targets(balls, getattr(detection, "eight", None), hud, getattr(detection, "ball_looks", None))
        if targets is None or racked(balls, radius):
            return []
        wanted = [(balls[i][0], balls[i][1]) for i in targets]
        old = self._hand_key
        same = (old is not None
                and max(abs(a - b) for a, b in zip(key[0], old[0])) <= self.TABLE_RADII * radius
                and _unmatched(key[1], old[1], reach) <= 1)
        if (not same or self._hand_targets is None or len(wanted) != len(self._hand_targets)
                or _unmatched(wanted, self._hand_targets, reach) > 0):
            self._hand_key, self._hand_targets = key, wanted
            self._hand_shots = find_placements(detection.table, balls, targets, radius)
        return lined_up(self._hand_shots, cue, getattr(detection, "ghost", None), getattr(detection, "target", None))

    def _same(self, key) -> bool:
        if self._key is None:
            return False
        table, points, radius = key
        old_table, old_points, _ = self._key
        if max(abs(a - b) for a, b in zip(table, old_table)) > self.TABLE_RADII * radius:
            return False
        return _unmatched(points, old_points, self.MOVE_RADII * radius) <= 1

    def _vote(self, cue, reach: float) -> tuple[float, float]:
        """Count this detection's cue ball; the place most detections of this
        layout took (the first of equals)."""
        for vote in self._votes:
            if math.hypot(cue[0] - vote[0], cue[1] - vote[1]) <= reach:
                vote[2] += 1
                break
        else:
            self._votes.append([float(cue[0]), float(cue[1]), 1])
        best = max(self._votes, key=lambda v: v[2])
        return best[0], best[1]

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
        radius = float(np.median([cue[2]] + [b[2] for b in balls]))
        if getattr(detection, "in_hand", None) is not None:
            self._hand_at = now
            return self._in_hand(detection, cue, balls, radius, hud) if balls else []
        if (self._hand_key is not None and balls and now - self._hand_at <= self.HAND_HOLD_SECONDS
                and _unmatched([(b[0], b[1]) for b in balls], self._hand_key[1], self.MOVE_RADII * radius) <= 1):
            return self._in_hand(detection, cue, balls, radius, hud)
        self._hand_key, self._hand_targets, self._hand_shots = None, None, []
        reach = self.MOVE_RADII * radius
        key = (tuple(detection.table), [tuple(cue[:2])] + [(b[0], b[1]) for b in balls], radius)
        if not self._same(key):
            self._key, self._since, self._votes, self._targets = key, now, [], None
        aimed = bool(getattr(detection, "aim_segments", None))
        voted = self._vote(cue, reach)
        ghost, target = getattr(detection, "ghost", None), getattr(detection, "target", None)
        # Still rolling: no shots, and no work telling the balls apart.
        if not aimed and now - self._since < self.STILL_SECONDS:
            return []
        targets = game_targets(balls, getattr(detection, "eight", None), hud, getattr(detection, "ball_looks", None))
        if targets is None:
            return []
        # Shots shown keep being shown while the layout stays (they would
        # shift with each detection's noise); they are worked out again when
        # the balls that may be potted or the cue ball changed, from a
        # detection that took the voted cue ball and found the layout's balls,
        # no more and no fewer.
        wanted = [(balls[i][0], balls[i][1]) for i in targets]
        same_cue = aimed or math.hypot(cue[0] - voted[0], cue[1] - voted[1]) <= reach
        whole = same_cue and _unmatched(key[1], self._key[1], reach) == 0
        changed = (self._targets is None or len(wanted) != len(self._targets)
                   or _unmatched(wanted, self._targets, reach) > 0
                   or math.hypot(cue[0] - self._shot_cue[0], cue[1] - self._shot_cue[1]) > reach)
        if self._targets is None and same_cue or changed and whole:
            self._targets, self._shot_cue = wanted, (float(cue[0]), float(cue[1]))
            self._shots = find_shots(detection.table, cue, balls, targets)
        if self._targets is None:
            return []
        return lined_up(self._shots, cue if same_cue else self._shot_cue, ghost, target)
