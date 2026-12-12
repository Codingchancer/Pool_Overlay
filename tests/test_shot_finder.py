"""Shot recommender, step 1 (``shot_finder``): straight pots ranked by their aim window."""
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
from shot_finder import (ShotAdvisor, ball_drops, find_shots, lined_up, mouth_points, practice_targets)

APP = QApplication.instance() or QApplication([])

TABLE = (100, 100, 1000, 500)
R = 15.0


def _pocket(table, index):
    from detector import pocket_holes
    return pocket_holes(table)[index][:2]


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
        self.assertEqual(find_shots(TABLE, cue, [ball, block], targets=[0], radius=R, show=10), [])

    def test_cut_thinner_than_the_limit_is_not_offered(self):
        px, py = _pocket(TABLE, 1)  # top middle
        ball = (px, py + 150, R)
        # The cue ball beside the ball, level with it: the pot needs a 90 deg cut.
        cue = (px + 300, py + 150, R)
        shots = find_shots(TABLE, cue, [ball], radius=R, show=10)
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
        scene = fake_game.random_scene(3, "scatter")
        numbers = sorted(scene.balls)
        balls = [(*scene.balls[n], scene.radius) for n in numbers]
        for shot in find_shots(scene.table, (*scene.cue, scene.radius), balls, radius=scene.radius, show=6):
            target = balls.index(shot.ball)
            check = shot_finder._Shot(scene.table, scene.cue, balls, target, shot.pocket_index, scene.radius)
            self.assertTrue(check.pots(shot.aim_deg))
            self.assertTrue(check.pots(shot.window[0] + 1e-3) and check.pots(shot.window[1] - 1e-3))
            self.assertFalse(check.pots(shot.window[0] - .02) and check.pots(shot.window[1] + .02))

    def test_shallow_pot_past_the_near_jaw_is_offered(self):
        """A ball going into a corner at ~16 deg to the cushion drops only when
        sent past the near jaw, not along the line to the pocket's centre (the
        user's black table: the one shot there was never offered)."""
        px, py = _pocket(TABLE, 2)
        ball = (566.0, 250.0, R)
        cue = (196.0, 402.0, R)
        ux, uy = shot_finder._unit(px - ball[0], py - ball[1])
        self.assertFalse(ball_drops(ball[:2], (ux, uy), 2, TABLE, R, []))   # the centre line: the jaw
        shots = [s for s in find_shots(TABLE, cue, [ball], radius=R, show=10) if s.pocket_index == 2]
        self.assertEqual(len(shots), 1)
        check = shot_finder._Shot(TABLE, cue[:2], [ball], 0, 2, R)
        self.assertTrue(check.pots(shots[0].aim_deg))
        _, direction, _, _ = check.contact(shots[0].aim_deg)
        self.assertTrue(ball_drops(ball[:2], direction, 2, TABLE, R, []))
        self.assertGreater(shots[0].chance, shot_finder.MIN_CHANCE)

    def test_shots_are_ranked_best_first(self):
        scene = fake_game.random_scene(7, "scatter")
        balls = [(*scene.balls[n], scene.radius) for n in sorted(scene.balls)]
        shots = find_shots(scene.table, (*scene.cue, scene.radius), balls, radius=scene.radius, show=10)
        self.assertEqual([s.chance for s in shots], sorted((s.chance for s in shots), reverse=True))
        self.assertTrue(all(s.chance >= shot_finder.MIN_CHANCE for s in shots))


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
        stats = shot_finder_check.run(40, quiet=True)
        self.assertGreater(stats["shots"], 60)
        self.assertEqual(stats["truth_ok"], stats["shots"])
        self.assertGreaterEqual(stats["physics_ok"], .95 * stats["shots"])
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
