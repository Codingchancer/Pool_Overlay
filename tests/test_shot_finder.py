"""Shot recommender, step 1 (``shot_finder``): straight pots ranked by their aim window."""
import math
import os
import unittest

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
