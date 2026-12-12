"""Check the shot recommender (``shot_finder``) on synthetic tables.

For random layouts (``fake_game.random_scene``, exact ball positions) every
recommended shot (straight pots, banks, kicks and combinations) is played
three ways:

* exact geometry (``fake_game.truth_path`` and ``truth_pot``: mirror bounces,
  independent of the finder's own code): aimed at the middle of its window,
  does the cue ball hit the shot's first ball (off its cushion in a kick), a
  combination's first ball the potted one, and does that drop in the
  recommended pocket (off its cushion in a bank)?
* aim and reading error: aimed at the middle plus a random error of
  ``AIM_SPREAD_DEG`` (typical), on the layout with the cue ball and every
  ball moved ``POSITION_SPREAD_RADII`` (typical, each way) as the detector
  reads them off, how often does it drop, against the chance shown (before
  the rebound's share)?
* the simulator's physics (``pool_physics``, its own pockets and collisions,
  power from ``sim_game``'s rule, then 80% and 95% when the ball stops
  short: power is not part of a recommendation yet): does the ball drop, and
  does the cue ball follow it when no scratch was warned of? Banks and kicks
  are played twice: with the simulator's cushion (0.84 of the speed across it
  kept, friction along it: it sends a ball back nearer straight out than a
  mirror) and with a mirror cushion (all the speed kept, no friction), as the
  finder plans them. Which of the two the game is like is not measured yet.

With ``--in-hand`` the cue ball is in hand (``find_placements``): every
shot is played the same three ways with the cue ball put on its spot, and
each spot is checked to be on the table and clear of every ball.

    python shot_finder_check.py --count 300
    python shot_finder_check.py --count 300 --kinds straight     # as before banks
    python shot_finder_check.py --count 300 --in-hand
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

import fake_game
from pool_physics import Ball as PhysicsBall, simulate_shot
from shot_finder import AIM_SPREAD_DEG, KINDS, POSITION_SPREAD_RADII, find_placements, find_shots
from sim_game import PHYSICS_WIDTH

SHOT_KINDS = ("pot", "cut", "bank", "scatter", "rack")
MIRROR_CUSHION = dict(cushion_restitution=1.0, cushion_friction=0.0)


def _power(table, reach: float, dist: float, cut: float) -> float:
    """``sim_game.SimGame._power_for``: the struck ball sent ~1.4x the way."""
    scale = PHYSICS_WIDTH / table[2]
    drag = 125.0
    v_object = np.sqrt(2 * drag * dist * scale * 1.4)
    v_contact = v_object / (.965 * max(.25, np.cos(np.radians(cut))))
    v_start = np.sqrt(v_contact ** 2 + 2 * drag * reach * scale) * 1.2
    return float(np.clip((v_start - 150) / 480, .2, .8))


def _length(points) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def _unit(dx: float, dy: float):
    n = math.hypot(dx, dy)
    return dx / n, dy / n


def _touched(point, balls: dict, radius: float):
    """The number of the ball a moving ball's centre at ``point`` touches."""
    return min(balls, key=lambda n: abs(math.hypot(balls[n][0] - point[0], balls[n][1] - point[1]) - 2 * radius))


def _truth_drops(scene, shot, number: int, first: int, aim_deg: float) -> bool:
    """Does ``shot`` pot ball ``number`` (first hitting ball ``first``) on the
    exact geometry, the cue ball sent along ``aim_deg``?"""
    r, table, balls = scene.radius, scene.table, scene.balls
    a = math.radians(aim_deg)
    kick = shot.kind == "kick"
    points, stop = fake_game.truth_path(scene.cue, (math.cos(a), math.sin(a)), table, r,
                                        bounces=1 if kick else 0, balls=list(balls.values()))
    if stop != "ball" or len(points) != (3 if kick else 2) or _touched(points[-1], balls, r) != first:
        return False
    direction = _unit(balls[first][0] - points[-1][0], balls[first][1] - points[-1][1])
    if shot.kind == "combo":
        rest = {n: p for n, p in balls.items() if n != first}
        (fx, fy), (bx, by) = balls[first], balls[number]
        toward = _unit(bx - fx, by - fy)
        if math.hypot(bx - fx, by - fy) < 2 * r + 1e-2:
            # Frozen to it (or read as overlapping it): pushed into it, it
            # goes along the line of centres.
            if direction[0] * toward[0] + direction[1] * toward[1] <= 0:
                return False
            direction = toward
        else:
            points, stop = fake_game.truth_path(balls[first], direction, table, r, bounces=0, balls=list(rest.values()))
            if stop != "ball" or _touched(points[-1], rest, r) != number:
                return False
            direction = _unit(bx - points[-1][0], by - points[-1][1])
    others = [p for n, p in balls.items() if n not in (number, first)]
    outcome, where, _ = fake_game.truth_pot(balls[number], direction, table, r, balls=others,
                                            bounces=1 if shot.kind == "bank" else 0)
    return outcome == "pot" and where is not None and math.hypot(where[0] - shot.pocket[0],
                                                                 where[1] - shot.pocket[1]) < 3


def _physics(scene, aim_deg, power, cushion=None):
    x0, y0, w, h = scene.table
    scale = PHYSICS_WIDTH / w
    order = [0] + sorted(scene.balls)
    points = [scene.cue] + [scene.balls[n] for n in order[1:]]
    balls = [PhysicsBall(n, (px - x0) * scale, (py - y0) * scale, scene.radius * scale)
             for n, (px, py) in zip(order, points)]
    result = simulate_shot(balls, (0.0, 0.0, w * scale, h * scale), aim_deg, power, **(cushion or {}))
    return result.first_contact, set(result.pocket_order)


def _play_in_physics(scene, shot, number: int, cushion=None):
    """(first ball hit, balls potted) with the power that pots ``number``, if
    any does."""
    reach = _length(shot.cue_path) if shot.cue_path else math.hypot(shot.ghost[0] - scene.cue[0],
                                                                      shot.ghost[1] - scene.cue[1])
    dist = _length(shot.ball_path) + _length(shot.first_path)
    cut = shot.cut_deg
    if shot.kind == "combo" and _length(shot.first_path) > 1e-6:   # frozen: no leg between them
        (fx, fy), (ax, ay) = shot.first_path
        u, v = _unit(ax - fx, ay - fy), _unit(shot.ball[0] - ax, shot.ball[1] - ay)
        cut = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(math.radians(cut)) * (u[0] * v[0] + u[1] * v[1])))))
    for power in (_power(scene.table, reach, dist, cut), .8, .95):
        first, dropped = _physics(scene, shot.aim_deg, power, cushion)
        if number in dropped:
            break
    return first, dropped


def _read_off(scene, rng):
    """The layout as it may really be when the detector read ``scene``: the
    cue ball and every ball ``POSITION_SPREAD_RADII`` off (typical, each way)."""
    spread = POSITION_SPREAD_RADII * scene.radius

    def moved(point):
        return float(point[0] + rng.normal(0, spread)), float(point[1] + rng.normal(0, spread))

    return SimpleNamespace(table=scene.table, radius=scene.radius, cue=moved(scene.cue),
                           balls={n: moved(p) for n, p in scene.balls.items()})


def _number(scene, ball) -> int:
    return next(n for n, p in scene.balls.items() if math.hypot(p[0] - ball[0], p[1] - ball[1]) < 1e-6)


def _spot_ok(scene, spot) -> bool:
    """Is ``spot`` a place the cue ball may be put: inside the cushion lines,
    touching no ball?"""
    x0, y0, w, h = scene.table
    r = scene.radius
    inside = x0 + r <= spot[0] <= x0 + w - r and y0 + r <= spot[1] <= y0 + h - r
    return inside and all(math.hypot(spot[0] - p[0], spot[1] - p[1]) >= 2 * r for p in scene.balls.values())


def run(count: int, seed0: int = 0, quiet: bool = False, kinds=KINDS, in_hand: bool = False) -> dict:
    rng = np.random.default_rng(12345)
    stats = dict(scenes=0, with_shot=0, shots=0, truth_ok=0, noisy=0, noisy_pot=0, chance_sum=0.0,
                 physics_ok=0, physics_first=0, scratch_warned=0, scratch_unwarned=0, top_physics_ok=0,
                 seconds=0.0, low=0, spots_ok=0, slowest=0.0)
    by_kind = defaultdict(lambda: defaultdict(float))
    stats["kinds"] = by_kind
    for i in range(count):
        seed = seed0 + i
        scene = fake_game.random_scene(seed, SHOT_KINDS[i % len(SHOT_KINDS)])
        numbers = sorted(scene.balls)
        balls = [(*scene.balls[n], scene.radius) for n in numbers]
        targets = [k for k, n in enumerate(numbers) if n != 8] or list(range(len(numbers)))
        started = time.perf_counter()
        if in_hand:
            shots = find_placements(scene.table, balls, targets, radius=scene.radius,
                                    kinds=tuple(k for k in kinds if k != "kick"))
        else:
            shots = find_shots(scene.table, (*scene.cue, scene.radius), balls, targets, radius=scene.radius,
                               kinds=kinds)
        took = time.perf_counter() - started
        stats["seconds"] += took
        stats["slowest"] = max(stats["slowest"], took)
        stats["scenes"] += 1
        stats["with_shot"] += bool(shots)
        layout = scene
        for rank, shot in enumerate(shots):
            if in_hand:
                stats["spots_ok"] += _spot_ok(layout, shot.place)
                scene = SimpleNamespace(table=layout.table, radius=layout.radius, cue=shot.place, balls=layout.balls)
            number = _number(scene, shot.ball)
            first = _number(scene, shot.first) if shot.first is not None else number
            kind = by_kind[shot.kind]
            stats["shots"] += 1
            kind["shots"] += 1
            stats["low"] += shot.chance < .05
            truth = _truth_drops(scene, shot, number, first, shot.aim_deg)
            stats["truth_ok"] += truth
            kind["truth_ok"] += truth
            for _ in range(20):
                aim = shot.aim_deg + float(rng.normal(0, AIM_SPREAD_DEG))
                dropped = _truth_drops(_read_off(scene, rng), shot, number, first, aim)
                stats["noisy"] += 1
                stats["noisy_pot"] += dropped
                kind["noisy_pot"] += dropped
            aim_chance = shot.aim_chance if shot.aim_chance is not None else shot.chance
            stats["chance_sum"] += aim_chance * 20
            kind["aim_chance_sum"] += aim_chance
            kind["chance_sum"] += shot.chance
            hit, dropped = _play_in_physics(scene, shot, number)
            stats["physics_first"] += hit == first
            ok = number in dropped
            stats["physics_ok"] += ok
            kind["physics_ok"] += ok
            stats["top_physics_ok"] += ok and rank == 0
            if shot.kind in ("bank", "kick"):
                _, mirror_dropped = _play_in_physics(scene, shot, number, MIRROR_CUSHION)
                kind["mirror_ok"] += number in mirror_dropped
            if 0 in dropped:
                stats["scratch_warned" if shot.scratch else "scratch_unwarned"] += 1
            label = f"seed {seed}: {shot.kind} ball {number}" + (f" by {first}" if first != number else "") + \
                f" pocket {shot.pocket_index}"
            if not quiet and not ok:
                print(f"{label} stays out in the physics (cut {shot.cut_deg:.1f}, window {shot.window_deg:.2f} deg)")
            if not quiet and not truth:
                print(f"{label} misses on the exact geometry (window {shot.window_deg:.2f} deg, cut {shot.cut_deg:.1f})")
    return stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--kinds", default=",".join(KINDS), help="of " + ", ".join(KINDS))
    parser.add_argument("--in-hand", action="store_true", help="the cue ball in hand: where to put it")
    args = parser.parse_args(argv)
    s = run(args.count, args.seed, args.quiet, tuple(args.kinds.split(",")), args.in_hand)
    print(f"{s['scenes']} layouts, {s['with_shot']} with a shot, {s['shots']} shots shown "
          f"({1000 * s['seconds'] / max(1, s['scenes']):.1f} ms a layout, slowest {1000 * s['slowest']:.0f} ms; "
          f"{s['low']} below 5%, shown as nothing better was found)")
    if args.in_hand:
        print(f"ball in hand: {s['spots_ok']}/{s['shots']} spots on the table and clear of every ball")
    print(f"exact geometry, aimed at the window's middle: {s['truth_ok']}/{s['shots']} drop")
    print(f"with aim error ({AIM_SPREAD_DEG} deg typical) and balls read {POSITION_SPREAD_RADII} radii off: "
          f"{s['noisy_pot']}/{s['noisy']} drop, "
          f"chance from the aim window {s['chance_sum'] / max(1, s['noisy']):.1%} on average")
    print(f"physics: {s['physics_ok']}/{s['shots']} drop ({s['physics_first']} hit the first ball first), "
          f"best shot {s['top_physics_ok']}/{s['with_shot']}; cue ball potted {s['scratch_warned']} warned, "
          f"{s['scratch_unwarned']} not warned")
    for name in KINDS:
        k = s["kinds"].get(name)
        if not k:
            continue
        n = int(k["shots"])
        line = (f"  {name}: {n} shown, chance {k['chance_sum'] / n:.0%} on average (aim window "
                f"{k['aim_chance_sum'] / n:.0%}, with aim and reading error {k['noisy_pot'] / (20 * n):.0%} drop); "
                f"exact {int(k['truth_ok'])}/{n}, physics {int(k['physics_ok'])}/{n}")
        if name in ("bank", "kick"):
            line += f", mirror cushion {int(k['mirror_ok'])}/{n}"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
