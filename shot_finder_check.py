"""Check the shot recommender (``shot_finder``) on synthetic tables.

For random layouts (``fake_game.random_scene``, exact ball positions) every
recommended shot is played three ways:

* exact geometry (``fake_game.truth_pot``, independent of the detector's
  pocket code): aimed at the middle of its window, does the ball drop in the
  recommended pocket?
* aim error: aimed at the middle plus a random error of ``AIM_SPREAD_DEG``
  (typical), how often does it drop, against the chance shown?
* the simulator's physics (``pool_physics``, its own pockets and collisions,
  power from ``sim_game``'s rule, then 80% and 95% when the ball stops
  short: power is not part of a recommendation yet): does the ball drop, and does the cue ball
  follow it when no scratch was warned of?

    python shot_finder_check.py --count 300
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

import fake_game
from pool_physics import Ball as PhysicsBall, simulate_shot
from shot_finder import AIM_SPREAD_DEG, find_shots
from sim_game import PHYSICS_WIDTH

SHOT_KINDS = ("pot", "cut", "bank", "scatter", "rack")


def _power(table, reach: float, dist: float, cut: float) -> float:
    """``sim_game.SimGame._power_for``: the struck ball sent ~1.4x the way."""
    scale = PHYSICS_WIDTH / table[2]
    drag = 125.0
    v_object = np.sqrt(2 * drag * dist * scale * 1.4)
    v_contact = v_object / (.965 * max(.25, np.cos(np.radians(cut))))
    v_start = np.sqrt(v_contact ** 2 + 2 * drag * reach * scale) * 1.2
    return float(np.clip((v_start - 150) / 480, .2, .8))


def _object_direction(cue, aim_deg, ball, radius):
    """Exact contact for the cue ball sent along ``aim_deg`` at ``ball``."""
    ux, uy = math.cos(math.radians(aim_deg)), math.sin(math.radians(aim_deg))
    dx, dy = ball[0] - cue[0], ball[1] - cue[1]
    along = dx * ux + dy * uy
    across2 = dx * dx + dy * dy - along * along
    if along <= 0 or across2 >= (2 * radius) ** 2:
        return None
    s = along - math.sqrt((2 * radius) ** 2 - across2)
    gx, gy = cue[0] + ux * s, cue[1] + uy * s
    n = math.hypot(ball[0] - gx, ball[1] - gy)
    return (ball[0] - gx) / n, (ball[1] - gy) / n


def _truth_drops(scene, number, aim_deg, others, pocket):
    ball = scene.balls[number]
    direction = _object_direction(scene.cue, aim_deg, ball, scene.radius)
    if direction is None:
        return False
    outcome, where, _ = fake_game.truth_pot(ball, direction, scene.table, scene.radius, balls=others, bounces=0)
    return outcome == "pot" and where is not None and math.hypot(where[0] - pocket[0], where[1] - pocket[1]) < 3


def _physics(scene, aim_deg, power):
    x0, y0, w, h = scene.table
    scale = PHYSICS_WIDTH / w
    order = [0] + sorted(scene.balls)
    points = [scene.cue] + [scene.balls[n] for n in order[1:]]
    balls = [PhysicsBall(n, (px - x0) * scale, (py - y0) * scale, scene.radius * scale)
             for n, (px, py) in zip(order, points)]
    result = simulate_shot(balls, (0.0, 0.0, w * scale, h * scale), aim_deg, power)
    return result.first_contact, set(result.pocket_order)


def run(count: int, seed0: int = 0, quiet: bool = False) -> dict:
    rng = np.random.default_rng(12345)
    stats = dict(scenes=0, with_shot=0, shots=0, truth_ok=0, noisy=0, noisy_pot=0, chance_sum=0.0,
                 physics_ok=0, physics_first=0, scratch_warned=0, scratch_unwarned=0, top_physics_ok=0,
                 seconds=0.0)
    for i in range(count):
        seed = seed0 + i
        scene = fake_game.random_scene(seed, SHOT_KINDS[i % len(SHOT_KINDS)])
        numbers = sorted(scene.balls)
        balls = [(*scene.balls[n], scene.radius) for n in numbers]
        targets = [k for k, n in enumerate(numbers) if n != 8] or list(range(len(numbers)))
        started = time.perf_counter()
        shots = find_shots(scene.table, (*scene.cue, scene.radius), balls, targets, radius=scene.radius)
        stats["seconds"] += time.perf_counter() - started
        stats["scenes"] += 1
        stats["with_shot"] += bool(shots)
        for rank, shot in enumerate(shots):
            number = next(n for n in numbers if math.hypot(scene.balls[n][0] - shot.ball[0],
                                                           scene.balls[n][1] - shot.ball[1]) < 1e-6)
            others = [p for n, p in scene.balls.items() if n != number]
            stats["shots"] += 1
            truth = _truth_drops(scene, number, shot.aim_deg, others, shot.pocket)
            stats["truth_ok"] += truth
            for _ in range(20):
                aim = shot.aim_deg + float(rng.normal(0, AIM_SPREAD_DEG))
                stats["noisy"] += 1
                stats["noisy_pot"] += _truth_drops(scene, number, aim, others, shot.pocket)
            stats["chance_sum"] += shot.chance * 20
            reach = math.hypot(shot.ghost[0] - scene.cue[0], shot.ghost[1] - scene.cue[1])
            dist = math.hypot(shot.pocket[0] - shot.ball[0], shot.pocket[1] - shot.ball[1])
            # Power is not part of the recommendation yet (the power task):
            # the rule's power, else stronger, until the ball drops.
            for power in (_power(scene.table, reach, dist, shot.cut_deg), .8, .95):
                first, dropped = _physics(scene, shot.aim_deg, power)
                if number in dropped:
                    break
            stats["physics_first"] += first == number
            ok = number in dropped
            stats["physics_ok"] += ok
            stats["top_physics_ok"] += ok and rank == 0
            if 0 in dropped:
                stats["scratch_warned" if shot.scratch else "scratch_unwarned"] += 1
            if not quiet and not ok:
                print(f"seed {seed}: ball {number} pocket {shot.pocket_index} stays out in the physics "
                      f"(cut {shot.cut_deg:.1f}, window {shot.window_deg:.2f} deg)")
            if not quiet and not truth:
                print(f"seed {seed}: ball {number} pocket {shot.pocket_index} misses on the exact geometry "
                      f"(window {shot.window_deg:.2f} deg, cut {shot.cut_deg:.1f})")
    return stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    s = run(args.count, args.seed, args.quiet)
    shots = max(1, s["shots"])
    print(f"{s['scenes']} layouts, {s['with_shot']} with a shot, {s['shots']} shots shown "
          f"({1000 * s['seconds'] / max(1, s['scenes']):.1f} ms a layout)")
    print(f"exact geometry, aimed at the window's middle: {s['truth_ok']}/{s['shots']} drop")
    print(f"with aim error ({AIM_SPREAD_DEG} deg typical): {s['noisy_pot']}/{s['noisy']} drop, "
          f"chance shown {s['chance_sum'] / max(1, s['noisy']):.1%} on average")
    print(f"physics: {s['physics_ok']}/{s['shots']} drop ({s['physics_first']} hit the ball first), "
          f"best shot {s['top_physics_ok']}/{s['with_shot']}; cue ball potted {s['scratch_warned']} warned, "
          f"{s['scratch_unwarned']} not warned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
