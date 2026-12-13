"""Shot recommender (``shot_finder``): straight pots, banks, kicks and
combinations ranked by their aim window."""
import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

import fake_game
import main
import shot_finder
from shot_finder import (ShotAdvisor, ball_drops, find_placements, find_shots, lined_up, mouth_points,
                         practice_targets)

APP = QApplication.instance() or QApplication([])

TABLE = (100, 100, 1000, 500)
R = 15.0


def _pocket(table, index):
    from detector import pocket_holes
    return pocket_holes(table)[index][:2]


def _shot_for(rec, table, cue, balls, radius):
    """The ``_Shot`` a recommendation was measured on."""
    def index(ball):
        return next(i for i, b in enumerate(balls) if math.hypot(b[0] - ball[0], b[1] - ball[1]) < 1e-6)
    return shot_finder._Shot(table, cue[:2], [b[:3] for b in balls], index(rec.ball), rec.pocket_index, radius,
                             rec.kind, rec.cushion, index(rec.first))


class StraightPotTest(unittest.TestCase):
    def test_easy_pot_is_offered_with_the_ghost_two_radii_behind_the_ball(self):
        px, py = _pocket(TABLE, 2)  # top right
        ball = (px - 300 / math.sqrt(2), py + 300 / math.sqrt(2), R)
        cue = (ball[0] - 300 / math.sqrt(2), ball[1] + 300 / math.sqrt(2), R)
        shots = find_shots(TABLE, cue, [ball], radius=R)
        self.assertTrue(shots)
        best = shots[0]
        self.assertEqual(best.pocket_index, 2)
        self.assertLess(best.cut_deg, 1.0)
        ux, uy = (px - ball[0]) / math.hypot(px - ball[0], py - ball[1]), (py - ball[1]) / math.hypot(px - ball[0], py - ball[1])
        self.assertLess(math.hypot(best.ghost[0] - (ball[0] - 2 * R * ux), best.ghost[1] - (ball[1] - 2 * R * uy)), .5)
        self.assertGreater(best.window_deg, .3)
        # Straight into a corner the cue ball follows on: a scratch warning
        # costs it SCRATCH_FACTOR.
        self.assertTrue(best.scratch)
        self.assertGreater(best.chance, .9 * shot_finder.SCRATCH_FACTOR)

    def test_ball_in_the_way_of_the_object_line_removes_that_pocket(self):
        px, py = _pocket(TABLE, 2)
        ball = (px - 300 / math.sqrt(2), py + 300 / math.sqrt(2), R)
        block = (px - 150 / math.sqrt(2), py + 150 / math.sqrt(2), R)
        cue = (ball[0] - 300 / math.sqrt(2), ball[1] + 300 / math.sqrt(2), R)
        shots = find_shots(TABLE, cue, [ball, block], targets=[0], radius=R, show=10)
        self.assertNotIn(2, [s.pocket_index for s in shots])

    def test_ball_in_the_way_of_the_cue_ball_removes_the_shot(self):
        ball = (600.0, 350.0, R)
        cue = (300.0, 350.0, R)
        block = (450.0, 350.0, R)
        self.assertEqual(find_shots(TABLE, cue, [ball, block], targets=[0], radius=R, show=10,
                                    kinds=("straight", "bank", "combo")), [])

    def test_cut_thinner_than_the_limit_is_not_offered(self):
        px, py = _pocket(TABLE, 1)  # top middle
        ball = (px, py + 150, R)
        # The cue ball beside the ball, level with it: the pot needs a 90 deg cut.
        cue = (px + 300, py + 150, R)
        shots = find_shots(TABLE, cue, [ball], radius=R, show=10, kinds=("straight",))
        self.assertNotIn(1, [s.pocket_index for s in shots])

    def test_middle_pocket_turns_away_a_ball_coming_in_at_a_steep_angle(self):
        px, py = _pocket(TABLE, 4)  # bottom middle
        for angle, drops in ((0, True), (30, True), (55, False)):
            ux, uy = math.sin(math.radians(angle)), math.cos(math.radians(angle))
            start = (px - ux * 250, py - uy * 250)
            self.assertEqual(ball_drops(start, (ux, uy), 4, TABLE, R, []), drops, angle)

    def test_mouth_points_lie_on_the_cushion_lines(self):
        points = mouth_points(TABLE, R)
        self.assertEqual(points[0], (TABLE[0] + R, TABLE[1] + R))
        self.assertEqual(points[4], (TABLE[0] + TABLE[2] / 2, TABLE[1] + TABLE[3] - R))

    def test_window_middle_drops_and_its_edges_bound_it(self):
        kinds = set()
        for seed in (3, 10, 20, 39):
            scene = fake_game.random_scene(seed, ("pot", "cut", "bank", "scatter", "rack")[seed % 5])
            numbers = sorted(scene.balls)
            balls = [(*scene.balls[n], scene.radius) for n in numbers]
            for shot in find_shots(scene.table, (*scene.cue, scene.radius), balls, radius=scene.radius, show=6):
                kinds.add(shot.kind)
                check = _shot_for(shot, scene.table, scene.cue, balls, scene.radius)
                self.assertTrue(check.pots(shot.aim_deg), (seed, shot.kind))
                self.assertTrue(check.pots(shot.window[0] + 1e-3) and check.pots(shot.window[1] - 1e-3))
                self.assertFalse(check.pots(shot.window[0] - .02) and check.pots(shot.window[1] + .02))
        self.assertEqual(kinds, set(shot_finder.KINDS))

    def test_shallow_pot_past_the_near_jaw_is_offered(self):
        """A ball going into a corner at ~16 deg to the cushion drops only when
        sent past the near jaw, not along the line to the pocket's centre (the
        user's black table: the one shot there was never offered)."""
        px, py = _pocket(TABLE, 2)
        ball = (566.0, 250.0, R)
        cue = (196.0, 402.0, R)
        ux, uy = shot_finder._unit(px - ball[0], py - ball[1])
        self.assertFalse(ball_drops(ball[:2], (ux, uy), 2, TABLE, R, []))   # the centre line: the jaw
        shots = [s for s in find_shots(TABLE, cue, [ball], radius=R, show=10, kinds=("straight",))
                 if s.pocket_index == 2]
        self.assertEqual(len(shots), 1)
        check = shot_finder._Shot(TABLE, cue[:2], [ball], 0, 2, R)
        self.assertTrue(check.pots(shots[0].aim_deg))
        direction = check.contact(shots[0].aim_deg)[1]
        self.assertTrue(ball_drops(ball[:2], direction, 2, TABLE, R, []))
        self.assertGreater(shots[0].chance, shot_finder.MIN_CHANCE)

    def test_shots_are_ranked_best_first(self):
        scene = fake_game.random_scene(7, "scatter")
        balls = [(*scene.balls[n], scene.radius) for n in sorted(scene.balls)]
        shots = find_shots(scene.table, (*scene.cue, scene.radius), balls, radius=scene.radius, show=10)
        self.assertEqual([s.chance for s in shots], sorted((s.chance for s in shots), reverse=True))
        self.assertTrue(all(s.chance >= shot_finder.MIN_CHANCE for s in shots))


def _truth_pots(shot, cue, balls, number):
    """Does ``shot`` pot ``balls[number]`` on the exact geometry
    (``fake_game.truth_path`` / ``truth_pot``, mirror bounces)?"""
    import shot_finder_check
    scene = SimpleNamespace(table=TABLE, radius=R, cue=cue[:2], balls={i: b[:2] for i, b in enumerate(balls)})
    first = next(i for i, b in enumerate(balls) if math.hypot(b[0] - shot.first[0], b[1] - shot.first[1]) < 1e-6)
    return shot_finder_check._truth_drops(scene, shot, number, first, shot.aim_deg)


class BanksKicksAndCombinationsTest(unittest.TestCase):
    """Shots off one cushion and through a second ball: when no straight pot
    is there, a layout still gets a shot (the user: "EVERYTHING IS
    POTTABLE")."""

    def test_a_bank_bounces_off_the_cushion_and_drops(self):
        ball, cue = (450.0, 250.0, R), (420.0, 140.0, R)
        shots = find_shots(TABLE, cue, [ball], radius=R, show=10, kinds=("bank",))
        bank = next(s for s in shots if s.pocket_index == 2)
        self.assertEqual((bank.kind, bank.cushion, len(bank.ball_path)), ("bank", 3, 3))
        self.assertAlmostEqual(bank.ball_path[1][1], TABLE[1] + TABLE[3] - R, places=6)   # on the cushion line
        self.assertTrue(_truth_pots(bank, cue, [ball], 0))
        self.assertLess(bank.chance, bank.aim_chance)   # the rebound's share

    def test_a_kick_reaches_a_ball_hidden_behind_another(self):
        ball, cue, block = (800.0, 300.0, R), (250.0, 300.0, R), (450.0, 300.0, R)
        self.assertEqual(find_shots(TABLE, cue, [ball, block], targets=[0], radius=R, show=10,
                                    kinds=("straight", "bank")), [])
        shots = find_shots(TABLE, cue, [ball, block], targets=[0], radius=R, show=10)
        self.assertTrue(shots)
        for kick in shots:
            self.assertEqual(kick.kind, "kick")
            self.assertEqual(len(kick.cue_path), 3)
            self.assertIn(round(kick.cue_path[1][1], 6), (TABLE[1] + R, TABLE[1] + TABLE[3] - R))
            self.assertTrue(_truth_pots(kick, cue, [ball, block], 0))

    def test_a_combination_through_the_ball_in_front_of_the_pocket(self):
        px, py = _pocket(TABLE, 2)
        d = (-1 / math.sqrt(2), 1 / math.sqrt(2))
        near, far = (px + 260 * d[0], py + 260 * d[1], R), (px + 330 * d[0], py + 330 * d[1], R)
        cue = (px + 480 * d[0] - 20, py + 480 * d[1] - 10, R)
        shots = find_shots(TABLE, cue, [far, near], radius=R, show=10)
        combo = shots[0]
        self.assertEqual((combo.kind, combo.pocket_index, combo.first, combo.ball), ("combo", 2, far, near))
        (sx, sy), (ex, ey) = combo.first_path
        self.assertEqual((sx, sy), far[:2])
        self.assertAlmostEqual(math.hypot(near[0] - ex, near[1] - ey), 2 * R, places=6)   # touching it
        self.assertTrue(_truth_pots(combo, cue, [far, near], 1))
        # The straight pots of either ball in that pocket are blocked.
        self.assertNotIn(2, [s.pocket_index for s in find_shots(TABLE, cue, [far, near], radius=R, show=10,
                                                                 kinds=("straight",))])

    def test_a_bank_back_into_the_cue_ball_is_not_offered(self):
        """A ball near the cushion banked almost straight back: it comes off
        the cushion into the cue ball that hit it (a kiss)."""
        ball = (1020.0, 555.0, R)
        ux, uy = shot_finder._unit(1110 - 1020, 1080 - 555)
        cue = (1020 - 230 * ux, 555 - 230 * uy, R)

        def banks():
            return [s for s in find_shots(TABLE, cue, [ball], radius=R, show=10, kinds=("bank",))
                    if s.pocket_index == 2 and s.cushion == 3]

        self.assertEqual(banks(), [])
        real = shot_finder._kisses
        shot_finder._kisses = lambda *args: False
        try:
            self.assertTrue(banks())   # it pots on its own: the kiss is what rules it out
        finally:
            shot_finder._kisses = real

    def test_with_nothing_above_the_least_chance_the_best_shows_alone(self):
        ball, cue = (450.0, 250.0, R), (420.0, 140.0, R)
        shots = find_shots(TABLE, cue, [ball], radius=R, show=10)
        real = shot_finder.MIN_CHANCE
        shot_finder.MIN_CHANCE = 1.01
        try:
            self.assertEqual(find_shots(TABLE, cue, [ball], radius=R, show=10), shots[:1])
        finally:
            shot_finder.MIN_CHANCE = real

    def test_a_combination_is_lined_up_on_its_first_ball(self):
        px, py = _pocket(TABLE, 2)
        d = (-1 / math.sqrt(2), 1 / math.sqrt(2))
        near, far = (px + 260 * d[0], py + 260 * d[1], R), (px + 330 * d[0], py + 330 * d[1], R)
        cue = (px + 480 * d[0] - 20, py + 480 * d[1] - 10, R)
        combo = find_shots(TABLE, cue, [far, near], radius=R, show=10)[0]
        ghost = (*combo.ghost, R)
        self.assertTrue(lined_up([combo], cue, ghost, far)[0].lined_up)
        self.assertFalse(lined_up([combo], cue, ghost, near)[0].lined_up)

    def test_a_kick_is_lined_up_with_the_games_ring_at_the_cushion(self):
        ball, cue, block = (800.0, 300.0, R), (250.0, 300.0, R), (450.0, 300.0, R)
        kick = find_shots(TABLE, cue, [ball, block], targets=[0], radius=R)[0]
        # Aimed into a cushion the game draws its ring there, touching nothing.
        self.assertTrue(lined_up([kick], cue, (*kick.cue_path[1], R), None)[0].lined_up)
        # A ring drawn past the bounce, at the ball, is mirrored back.
        self.assertTrue(lined_up([kick], cue, (*kick.ghost, R), ball)[0].lined_up)
        self.assertFalse(lined_up([kick], cue, (kick.cue_path[1][0] + 60, kick.cue_path[1][1], R), None)[0].lined_up)


class TargetsAndLiningUpTest(unittest.TestCase):
    def test_practice_leaves_the_eight_out_until_it_is_the_last(self):
        balls = [(100, 100, R), (200, 200, R), (300, 300, R)]
        self.assertEqual(practice_targets(balls, (200, 200, R)), [0, 2])
        self.assertEqual(practice_targets([(200, 200, R)], (200, 200, R)), [0])
        self.assertEqual(practice_targets(balls, None), [0, 1, 2])

    def test_lined_up_when_the_games_ghost_lies_in_the_window(self):
        px, py = _pocket(TABLE, 2)
        ball = (px - 300 / math.sqrt(2), py + 300 / math.sqrt(2), R)
        cue = (ball[0] - 300 / math.sqrt(2), ball[1] + 300 / math.sqrt(2), R)
        shot = find_shots(TABLE, cue, [ball], radius=R)[0]
        on = lined_up([shot], cue, shot.ghost, ball)
        self.assertTrue(on[0].lined_up)
        aim = math.radians(shot.window[1] + 1.0)
        far = (cue[0] + 400 * math.cos(aim), cue[1] + 400 * math.sin(aim))
        self.assertFalse(lined_up([shot], cue, far, ball)[0].lined_up)


def _frozen_layout():
    """A ball 200 px from the top-right pocket with another frozen to it on
    the far side of its line in (where the cue ball would have to touch it),
    and balls on its lines to the other pockets but the bottom middle one."""
    from detector import pocket_holes
    holes = pocket_holes(TABLE)
    px, py = holes[2][:2]
    d = (-1 / math.sqrt(2), 1 / math.sqrt(2))
    ball = (px + 200 * d[0], py + 200 * d[1], R)
    behind = (ball[0] + 2 * R * d[0], ball[1] + 2 * R * d[1], R)
    blockers = []
    for i, (hx, hy, _) in enumerate(holes):
        if i not in (2, 4):
            n = math.hypot(hx - ball[0], hy - ball[1])
            blockers.append((ball[0] + 5 * R * (hx - ball[0]) / n, ball[1] + 5 * R * (hy - ball[1]) / n, R))
    return [ball, behind] + blockers


class BallInHandTest(unittest.TestCase):
    """After the other player's foul the cue ball may be put anywhere: where
    to put it for the surest pot (``find_placements``)."""

    def _one_ball(self):
        px, py = _pocket(TABLE, 2)
        return [(px - 300 / math.sqrt(2), py + 300 / math.sqrt(2), R)]

    def test_the_cue_ball_is_put_where_the_ball_pots(self):
        balls = self._one_ball()
        shots = find_placements(TABLE, balls, radius=R)
        self.assertTrue(shots)
        best = shots[0]
        self.assertEqual(best.pocket_index, 2)
        self.assertTrue(shot_finder._spot_free(best.place, TABLE, balls, R))
        self.assertEqual(best.cue_path[0], best.place)
        self.assertTrue(_truth_pots(best, best.place, balls, 0))
        # Off straight, so the cue ball does not follow the ball in.
        self.assertFalse(best.scratch)
        self.assertGreater(best.chance, .9)

    def test_a_ball_whose_ghost_is_covered_goes_in_by_the_ball_frozen_to_it(self):
        balls = _frozen_layout()
        best = find_placements(TABLE, balls, targets=[0, 1], radius=R)[0]
        self.assertEqual((best.kind, best.ball, best.first, best.pocket_index), ("combo", balls[0], balls[1], 2))
        self.assertTrue(_truth_pots(best, best.place, balls, 0))
        # The ball behind may not be hit first: off a cushion then.
        self.assertEqual([s.kind for s in find_placements(TABLE, balls, targets=[0], radius=R)], ["bank"])

    def test_lined_up_seen_from_the_spot(self):
        """The game's ring touches the first ball wherever the cue ball was
        really put: inside the window seen from the spot, on the near side."""
        balls = self._one_ball()
        shot = find_placements(TABLE, balls, radius=R)[0]
        elsewhere = (300.0, 450.0, R)
        self.assertTrue(lined_up([shot], elsewhere, shot.ghost, balls[0])[0].lined_up)
        bx, by = balls[0][:2]
        far = (2 * bx - shot.ghost[0], 2 * by - shot.ghost[1])
        self.assertFalse(lined_up([shot], elsewhere, far, balls[0])[0].lined_up)
        aim = math.radians(shot.window[1] + 3.0)
        px, py = shot.place
        off = (px + 300 * math.cos(aim), py + 300 * math.sin(aim))
        self.assertFalse(lined_up([shot], elsewhere, off, None)[0].lined_up)

    def test_the_advisor_shows_spots_at_once_and_keeps_them_while_the_ball_is_dragged(self):
        table, cue, balls = _still_layout()
        advisor = ShotAdvisor()
        seen = _seen(table, cue, balls)
        seen.in_hand = cue[:2]
        shots = advisor.update(seen, None, now=0.0)
        self.assertTrue(shots)
        self.assertTrue(all(s.place is not None for s in shots))
        dragged = _seen(table, (cue[0] + 6 * cue[2], cue[1], cue[2]), balls)
        dragged.in_hand = dragged.cue[:2]
        self.assertEqual([s.place for s in advisor.update(dragged, None, now=.1)], [s.place for s in shots])
        # No glove seen: the spots stay a moment (a detection can miss it),
        # then the shots from where the ball lies, once the balls stood still.
        dragged.in_hand = None
        self.assertEqual([s.place for s in advisor.update(dragged, None, now=.2)], [s.place for s in shots])
        gone = .1 + ShotAdvisor.HAND_HOLD_SECONDS + .05
        self.assertEqual(advisor.update(dragged, None, now=gone), [])
        later = advisor.update(dragged, None, now=gone + ShotAdvisor.STILL_SECONDS)
        self.assertTrue(later)
        self.assertTrue(all(s.place is None for s in later))

    def test_no_spots_at_the_break(self):
        """The glove shows at the break too: the cue ball goes behind the
        head string and the shot is the break."""
        table, cue, _ = _still_layout()
        r = cue[2]
        apex = (table[0] + table[2] * .7, table[1] + table[3] / 2)
        rack = [(apex[0] + row * math.sqrt(3) * r, apex[1] + (k - row / 2) * 2 * r, r, "ball")
                for row in range(5) for k in range(row + 1)]
        seen = _seen(table, cue, rack)
        seen.in_hand = cue[:2]
        self.assertEqual(ShotAdvisor().update(seen, None, now=0.0), [])
        # A false ball or a few elsewhere change nothing; once broken (ten
        # balls spread out, five left together) there are spots again.
        seen = _seen(table, cue, rack + [(table[0] + 3 * r, table[1] + 2 * r, r, "ball")])
        seen.in_hand = cue[:2]
        self.assertEqual(ShotAdvisor().update(seen, None, now=0.0), [])
        broken = [(table[0] + table[2] * (.12 + .075 * i), table[1] + table[3] * (.25 if i % 2 else .75), r, "ball")
                  for i in range(10)] + rack[10:]
        seen = _seen(table, cue, broken)
        seen.in_hand = cue[:2]
        self.assertTrue(ShotAdvisor().update(seen, None, now=0.0))

    def test_the_spots_go_with_the_glove_once_the_balls_move(self):
        table, cue, balls = _still_layout()
        advisor = ShotAdvisor()
        seen = _seen(table, cue, balls)
        seen.in_hand = cue[:2]
        self.assertTrue(advisor.update(seen, None, now=0.0))
        # The shot is taken: the glove goes and the balls roll.
        rolled = [(bx + 3 * br, by, br, kind) for bx, by, br, kind in balls]
        self.assertEqual(advisor.update(_seen(table, cue, rolled), None, now=.1), [])


def _still_layout(seed=5):
    """A practice layout as the detector gives it, with no aim line (the game
    asks for the pocket to be called first): (table, cue, balls)."""
    scene = fake_game.random_scene(seed)
    _, truth = fake_game.render(scene)
    r = truth.radius
    cue = (*truth.cue, r)
    balls = [(x, y, r, "ball") for x, y in truth.balls.values() if (x, y) != tuple(truth.cue)]
    return tuple(int(v) for v in truth.table), cue, balls


def _seen(table, cue, balls):
    return SimpleNamespace(table=table, cue=cue, balls=[(*cue, "cue")] + list(balls), aim_segments=None,
                           ghost=None, target=None, eight=None, ball_looks=None)


class StillBallsTest(unittest.TestCase):
    """Without an aim line the shots wait until the balls stood still
    ``STILL_SECONDS``; the app then runs a full detection about every half
    second, and on the stream those differ a little."""

    def test_stream_noise_keeps_the_shots_shown(self):
        table, cue, balls = _still_layout()
        r = cue[2]
        rng = np.random.default_rng(3)
        advisor = ShotAdvisor()
        shown = []
        for i in range(12):
            # Measured between detections of a still layout on the stream
            # (the user's frames): table 0-1 px, balls up to 0.53 radii apart.
            t = tuple(v + int(rng.integers(-1, 2)) for v in table)
            moved = []
            for x, y, br, kind in balls:
                a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0, .27 * r)
                moved.append((x + d * math.cos(a), y + d * math.sin(a), br, kind))
            seen_cue = cue
            if i == 6:      # a false ball for one detection
                moved.append((t[0] + 40.0, t[1] + 40.0, r, "ball"))
            if i == 8:      # another ball taken for the cue ball once
                seen_cue = (*moved[0][:2], r)
                moved[0] = (*cue[:2], r, "ball")
            shown.append(advisor.update(_seen(t, seen_cue, moved), None, now=i * .5))
        wait = math.ceil(ShotAdvisor.STILL_SECONDS / .5)
        self.assertEqual(shown[:wait], [[]] * wait)
        self.assertTrue(all(shown[wait:]), [len(s) for s in shown])
        # The same shots throughout, not shifted with each detection's noise.
        self.assertTrue(all(s == shown[wait] for s in shown[wait:]))

    def test_a_rolling_ball_holds_them_back(self):
        table, cue, balls = _still_layout()
        r = cue[2]
        advisor = ShotAdvisor()
        for i in range(8):
            rolled = [(balls[0][0] + i * r, *balls[0][1:])] + balls[1:]
            self.assertEqual(advisor.update(_seen(table, cue, rolled), None, now=i * .5), [], i)
        # Stopped at 3.5 s: shown once it stood still long enough.
        stopped = 3.5
        self.assertEqual(advisor.update(_seen(table, cue, rolled), None, now=stopped + ShotAdvisor.STILL_SECONDS - .1), [])
        self.assertTrue(advisor.update(_seen(table, cue, rolled), None, now=stopped + ShotAdvisor.STILL_SECONDS))

    def test_the_cue_ball_placed_elsewhere_starts_the_wait_again(self):
        table, cue, balls = _still_layout()
        advisor = ShotAdvisor()
        advisor.update(_seen(table, cue, balls), None, now=0.0)
        self.assertTrue(advisor.update(_seen(table, cue, balls), None, now=2.0))
        placed = (cue[0] + 4 * cue[2], cue[1], cue[2])
        self.assertEqual(advisor.update(_seen(table, placed, balls), None, now=2.5), [])


REAL_FRAME = Path(__file__).resolve().parents[1] / "outputs" / "bad" / "black-call-pocket" / "screen.webp"


@unittest.skipUnless(REAL_FRAME.exists(), "the user's black-table frame (outputs/bad/black-call-pocket) is not here")
class RealGameFrameTest(unittest.TestCase):
    """The user's game on the black table (2026-12-12): the game asks for the
    pocket to be called (no aim line), the bar says it is the player's turn
    with solids 2 3 4 5 7 left, and nothing was recommended. The one clear pot
    is the 3 into the top-right corner, sent past the near jaw."""

    @classmethod
    def setUpClass(cls):
        import cv2
        from hud_reader import read_hud

        cls.frame = cv2.imread(str(REAL_FRAME))
        tx, ty, tw, th = main.detect(cls.frame).table
        # What the live app analyses: the guide's area, the table + 6%.
        x0, y0 = max(0, int(tx - tw * .06)), max(0, int(ty - th * .06))
        x1 = min(cls.frame.shape[1], int(tx + tw * 1.06))
        y1 = min(cls.frame.shape[0], int(ty + th * 1.06))
        cls.origin, cls.area = (x0, y0), cls.frame[y0:y1, x0:x1]
        cls.detection = main.detect(cls.area)
        table = cls.detection.table
        cls.hud = read_hud(cls.frame, (table[0] + x0, table[1] + y0, table[2], table[3]))

    def _three(self, shots):
        x0, y0 = self.origin
        return [s for s in shots if s.pocket_index == 2
                and math.hypot(s.ball[0] + x0 - 1018, s.ball[1] + y0 - 458) < s.ball[2]]

    def test_the_bar_and_the_balls_are_read(self):
        self.assertEqual((self.hud.mode, self.hud.turn, self.hud.my_group), ("match", "me", "solids"))
        self.assertIsNotNone(self.detection.cue)
        self.assertFalse(self.detection.aim_segments)

    def test_the_three_is_recommended(self):
        advisor = ShotAdvisor()
        self.assertEqual(advisor.update(self.detection, self.hud, now=0.0), [])   # waits for still balls
        shots = advisor.update(self.detection, self.hud, now=ShotAdvisor.STILL_SECONDS)
        self.assertTrue(self._three(shots), shots)

    def test_shown_through_stream_noise(self):
        """Detections of copies with the stream's noise (a sub-pixel shift,
        noise, JPEG), half a second apart: the shots show once the wait is
        over and stay."""
        import cv2

        rng = np.random.default_rng(1)
        advisor = ShotAdvisor()
        shown = []
        for i in range(6):
            dx, dy = rng.uniform(-.5, .5, 2)
            moved = cv2.warpAffine(self.area, np.float32([[1, 0, dx], [0, 1, dy]]),
                                   (self.area.shape[1], self.area.shape[0]), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
            noisy = np.clip(moved.astype(np.float32) + rng.normal(0, 2.0, moved.shape), 0, 255).astype(np.uint8)
            _, jpeg = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 92))])
            shown.append(advisor.update(main.detect(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)), self.hud, now=i * .5))
        wait = math.ceil(ShotAdvisor.STILL_SECONDS / .5)
        self.assertTrue(all(self._three(s) for s in shown[wait:]), [len(s) for s in shown])


class SyntheticTablesTest(unittest.TestCase):
    def test_recommended_shots_drop_on_the_exact_geometry_and_in_the_physics(self):
        import shot_finder_check
        stats = shot_finder_check.run(60, quiet=True)
        kinds = stats["kinds"]
        self.assertGreater(stats["shots"], 100)
        self.assertEqual(stats["truth_ok"], stats["shots"])
        # Straight pots and combinations in the simulator's physics; banks
        # and kicks with a mirror cushion, as they are planned (the
        # simulator's own sends a ball back nearer straight out).
        for name in ("straight", "combo"):
            self.assertGreaterEqual(kinds[name]["physics_ok"], .95 * kinds[name]["shots"], name)
        for name in ("bank", "kick"):
            self.assertGreater(kinds[name]["shots"], 0, name)
            self.assertGreaterEqual(kinds[name]["mirror_ok"], .85 * kinds[name]["shots"], name)
        # The chance shown is honest: noisy aims drop about that often.
        self.assertLess(abs(stats["noisy_pot"] / stats["noisy"] - stats["chance_sum"] / stats["noisy"]), .12)

    def test_the_eight_is_found_and_left_out(self):
        for seed in range(6):
            scene = fake_game.random_scene(seed, "scatter")
            frame, _ = fake_game.render(scene)
            detection = main.detect(frame)
            ex, ey = scene.balls[8]
            self.assertIsNotNone(detection.eight, seed)
            self.assertLess(math.hypot(detection.eight[0] - ex, detection.eight[1] - ey), scene.radius, seed)
            for shot in ShotAdvisor().update(detection):
                self.assertGreater(math.hypot(shot.ball[0] - ex, shot.ball[1] - ey), scene.radius, seed)


class DrawingTest(unittest.TestCase):
    def test_drawn_recommendations_are_undone_from_a_capture(self):
        scene = fake_game.random_scene(2, "pot")
        frame, _ = fake_game.render(scene)
        detection = main.detect(frame)
        detection.recommendations = ShotAdvisor().update(detection)
        self.assertTrue(detection.recommendations)
        h, w = frame.shape[:2]
        layer = main.render_guide_layer(detection, w, h, adjusting=False, active=True)
        self.assertLessEqual(int(layer[:, :, 3].max()), 239)
        recovered = main.remove_overlay(main.composite_overlay(frame, layer), layer)
        self.assertLessEqual(int(np.abs(recovered.astype(int) - frame).max()), 4)
        again = main.detect(recovered)
        self.assertEqual(again.table, detection.table)
        self.assertEqual(len(again.balls), len(detection.balls))
        self.assertLessEqual(math.hypot(again.ghost[0] - detection.ghost[0], again.ghost[1] - detection.ghost[1]), 2)

    def test_banks_kicks_and_combinations_are_drawn(self):
        """A bank bends at its cushion, a kick's path from the cue ball is as
        strong as the ball's with a ring where it meets the cushion, a
        combination shows its first ball's line; in the guide's colours only
        (no white or grey) and no stronger than the guide."""
        from detector import Detection
        from capture import GUIDE_ALPHA, RECOMMEND_COLOUR

        bank = find_shots(TABLE, (420.0, 140.0, R), [(450.0, 250.0, R)], radius=R, show=10, kinds=("bank",))[0]
        kick = find_shots(TABLE, (250.0, 300.0, R), [(800.0, 300.0, R), (450.0, 300.0, R)], targets=[0], radius=R)[0]
        px, py = _pocket(TABLE, 2)
        d = (-1 / math.sqrt(2), 1 / math.sqrt(2))
        combo = find_shots(TABLE, (px + 480 * d[0] - 20, py + 480 * d[1] - 10, R),
                           [(px + 330 * d[0], py + 330 * d[1], R), (px + 260 * d[0], py + 260 * d[1], R)], radius=R)[0]
        w, h = 1200, 700

        def drawn(shot, cue):
            """The shot's own pixels: the layer where it differs from the guide without it."""
            def layer(recommendations):
                return main.render_guide_layer(Detection(table=TABLE, cue=cue, recommendations=recommendations),
                                               w, h, adjusting=False, active=True)
            with_shot, without = layer([shot]), layer([])
            changed = (with_shot != without).any(axis=2)
            # Crossing lines are not summed: no pixel of the shot is more
            # opaque than one line, or than the guide was there already.
            self.assertTrue(np.all(with_shot[changed, 3] <= np.maximum(GUIDE_ALPHA, without[changed, 3])), shot.kind)
            return np.where(changed[:, :, None], with_shot, 0)

        def near(layer, point, reach):
            x, y = (int(round(v)) for v in point)
            return int((layer[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1, 3] > 0).sum())

        for shot, cue in ((bank, (420.0, 140.0, R)), (kick, (250.0, 300.0, R)),
                          (combo, (px + 480 * d[0] - 20, py + 480 * d[1] - 10, R))):
            layer = drawn(shot, cue)
            seen = layer[:, :, 3] > 0
            colours = layer[seen].astype(int)
            # Premultiplied BGRA: no stroke is a grey (all three channels alike).
            spread = colours[:, :3].max(axis=1) - colours[:, :3].min(axis=1)
            self.assertGreater(float(np.median(spread)), 10, shot.kind)
            self.assertGreater(abs(int(np.median(colours[:, 2])) - int(np.median(colours[:, 1]))), 5, shot.kind)
            for point in shot.ball_path:
                self.assertGreater(near(layer, point, 4), 0, (shot.kind, point))
        kick_layer = drawn(kick, (250.0, 300.0, R))
        bx, by = kick.cue_path[1]
        ring = sum(near(kick_layer, (bx + R * math.cos(a), by + R * math.sin(a)), 2) > 0
                   for a in np.linspace(0, 2 * math.pi, 16, endpoint=False))
        self.assertGreaterEqual(ring, 8)   # a ring at the cushion
        self.assertGreater(near(drawn(combo, (px + 480 * d[0] - 20, py + 480 * d[1] - 10, R)),
                                combo.first_path[1], 3), 0)
        self.assertEqual(RECOMMEND_COLOUR, main.GUIDE_COLOURS["purple"])

    def test_a_spot_for_the_cue_ball_is_drawn_there(self):
        """With ball in hand: a ball-sized ring at the spot, in the guide's
        colours, no stronger than the guide, and the cue ball's line from the
        spot rather than from where the cue ball lies."""
        from detector import Detection
        from capture import GUIDE_ALPHA

        px, py = _pocket(TABLE, 2)
        ball = (px - 300 / math.sqrt(2), py + 300 / math.sqrt(2), R)
        shot = find_placements(TABLE, [ball], radius=R)[0]
        cue = (300.0, 500.0, R)
        w, h = 1200, 700

        def layer(recommendations):
            return main.render_guide_layer(Detection(table=TABLE, cue=cue, recommendations=recommendations),
                                           w, h, adjusting=False, active=True)

        with_shot, without = layer([shot]), layer([])
        changed = (with_shot != without).any(axis=2)
        self.assertTrue(np.all(with_shot[changed, 3] <= np.maximum(GUIDE_ALPHA, without[changed, 3])))
        drawn = np.where(changed[:, :, None], with_shot, 0)
        sx, sy = shot.place

        def near(point, reach):
            x, y = (int(round(v)) for v in point)
            return int((drawn[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1, 3] > 0).sum())

        ring = sum(near((sx + R * math.cos(a), sy + R * math.sin(a)), 2) > 0
                   for a in np.linspace(0, 2 * math.pi, 16, endpoint=False))
        self.assertGreaterEqual(ring, 12)
        gx, gy = shot.ghost
        self.assertGreater(near(((sx + gx) / 2, (sy + gy) / 2), 3), 0)    # the line from the spot
        mx, my = (cue[0] + gx) / 2, (cue[1] + gy) / 2
        self.assertEqual(near((mx, my), 3), 0)                           # none from the cue ball
        colours = drawn[changed].astype(int)
        spread = colours[:, :3].max(axis=1) - colours[:, :3].min(axis=1)
        self.assertGreater(float(np.median(spread)), 10)

    def test_a_lined_up_shot_is_drawn_green(self):
        scene = fake_game.random_scene(2, "pot")
        frame, _ = fake_game.render(scene)
        detection = main.detect(frame)
        shots = ShotAdvisor().update(detection)
        detection.recommendations = [shots[0].__class__(**{**shots[0].__dict__, "lined_up": True})] + shots[1:]
        h, w = frame.shape[:2]
        layer = main.render_guide_layer(detection, w, h, adjusting=False, active=True)
        gx, gy = (int(round(v)) for v in detection.recommendations[0].ghost)
        r = int(detection.recommendations[0].ball[2])
        patch = layer[max(0, gy - r - 3):gy + r + 4, max(0, gx - r - 3):gx + r + 4].astype(int)
        green = (patch[:, :, 1] > patch[:, :, 0] + 20) & (patch[:, :, 1] > patch[:, :, 2] + 20)
        self.assertGreater(int(green.sum()), 10)


if __name__ == "__main__":
    unittest.main()
