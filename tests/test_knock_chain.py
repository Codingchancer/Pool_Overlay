"""Chained paths: a predicted path that runs into a ball, also after a
cushion bounce, shows where that ball goes, and a ball that one runs into
in turn shows where it goes too (``detector.knock_chain``,
``Detection.chain_paths``). Checked against the exact geometry
(``fake_game.truth_chain``), on rendered synthetic shots, and through the
detect -> draw -> capture loop."""
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PySide6.QtWidgets import QApplication

import detector
import fake_game as fg
import main
from capture import DEFAULT_STYLE, GuideStyle

APP = QApplication.instance() or QApplication([])

WIDTH, HEIGHT = 1836, 1100
TW = 1028.0
TABLE = ((WIDTH - TW) / 2, (HEIGHT - TW / 2) / 2, TW, TW / 2)
R = TW * .01545


def assert_paths_close(test, got, want, px=2.0):
    """Same paths (each a list of segments, in a list) to within ``px``."""
    test.assertEqual([len(p or []) for p in got or []], [len(p or []) for p in want or []])
    for path_a, path_b in zip(got or [], want or []):
        for (a0, a1), (b0, b1) in zip(path_a or [], path_b or []):
            for p, q in ((a0, b0), (a1, b1)):
                test.assertLessEqual(float(np.hypot(p[0] - q[0], p[1] - q[1])), px, (got, want))


def unit(degrees):
    a = np.radians(degrees)
    return float(np.cos(a)), float(np.sin(a))


def rotate(u, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return float(u[0] * c - u[1] * s), float(u[0] * s + u[1] * c)


def angle(u):
    return float(np.degrees(np.arctan2(u[1], u[0])))


def angle_between(a, b):
    return abs((angle(a) - angle(b) + 180) % 360 - 180)


def bounds(radius=R):
    x, y, w, h = TABLE
    return (x + radius, y + radius, x + w - radius, y + h - radius)


def place_on(start, direction, distance, side, radius=R):
    """The centre of a ball a moving ball sent from ``start`` along
    ``direction`` meets after ``distance`` (centre travel), hit off-centre by
    ``side`` radii (positive: to the left of the travel)."""
    ux, uy = direction
    cx, cy = start[0] + ux * distance, start[1] + uy * distance
    across = side * radius
    along = np.sqrt((2 * radius) ** 2 - across ** 2)
    return cx + ux * along + uy * across, cy + uy * along - ux * across


def bank_point(start, direction, radius=R):
    """Where a ball from ``start`` meets the bottom cushion (centre one
    radius from the nose), and its direction after the bounce."""
    x, y, w, h = TABLE
    ux, uy = direction
    s = (y + h - radius - start[1]) / uy
    return (start[0] + ux * s, start[1] + uy * s), (ux, -uy)


def shot_scene(cue, aim, balls):
    return fg.Scene(width=WIDTH, height=HEIGHT, table=TABLE, radius=R, balls=balls, cue=cue,
                    aim_degrees=angle(aim), turned=False, seed=7)


def bank_scene():
    """The struck ball (1) is sent down-right, banks off the bottom cushion
    and runs into ball 2, which is sent into ball 3 standing close in front
    of it (a combination, the second hit after the first contact)."""
    x, y, w, h = TABLE
    struck = (x + .30 * w, y + .35 * h)
    obj = unit(40)
    bounce, after = bank_point(struck, obj)
    second = place_on(bounce, after, 10 * R, .5)
    n = np.array(second) - _contact(bounce, after, second)
    n = tuple(n / np.linalg.norm(n))
    third = place_on(second, n, .8 * R, -.6)
    ghost = (struck[0] - 2 * R * obj[0], struck[1] - 2 * R * obj[1])
    aim = rotate(obj, -15)
    cue = (ghost[0] - 9 * R * aim[0], ghost[1] - 9 * R * aim[1])
    return shot_scene(cue, aim, {1: struck, 2: second, 3: third}), {"struck": struck, "obj": obj,
                                                                    "second": second, "third": third}


def _contact(start, direction, ball, radius=R):
    """Where a ball moving from ``start`` along ``direction`` touches ``ball``."""
    ux, uy = direction
    dx, dy = ball[0] - start[0], ball[1] - start[1]
    along = dx * ux + dy * uy
    across2 = dx * dx + dy * dy - along * along
    s = along - np.sqrt((2 * radius) ** 2 - across2)
    return np.array((start[0] + ux * s, start[1] + uy * s))


def cue_scene():
    """The cue ball leaves the struck ball (1) and runs into ball 4."""
    x, y, w, h = TABLE
    struck = (x + .55 * w, y + .30 * h)
    obj = unit(-20)
    ghost = (struck[0] - 2 * R * obj[0], struck[1] - 2 * R * obj[1])
    aim = rotate(obj, 40)
    cue = (ghost[0] - 8 * R * aim[0], ghost[1] - 8 * R * aim[1])
    dot = aim[0] * obj[0] + aim[1] * obj[1]
    after = np.array(aim) - dot * np.array(obj)
    after = tuple(after / np.linalg.norm(after))
    fourth = place_on(ghost, after, 9 * R, .6)
    return shot_scene(cue, aim, {1: struck, 4: fourth}), {"ghost": ghost, "after": after, "fourth": fourth}


class ChainGeometryTests(unittest.TestCase):
    """``knock_chain`` on hand-made paths, against ``fake_game.truth_chain``."""

    def chain(self, start, direction, balls, bounces=detector.PATH_BOUNCES):
        blockers, legs = [], []
        obstacles = [(bx, by, R) for bx, by in balls]
        path = detector.trace_bounces(start, direction, bounds(), R, max_bounces=bounces,
                                      obstacles=obstacles, blocked=blockers, exact=legs)
        knock, deflect, chain = detector.knock_chain([path], blockers, obstacles, bounds(), R, exact=[legs])
        return path, knock[0], deflect[0], chain

    def test_bank_off_a_cushion_into_a_ball_shows_where_it_goes(self):
        x, y, w, h = TABLE
        start, direction = (x + .30 * w, y + .35 * h), unit(40)
        bounce, after = bank_point(start, direction)
        ball = place_on(bounce, after, 12 * R, .5)
        path, knock, deflect, _ = self.chain(start, direction, [ball])
        self.assertEqual(len(path), 2, "the path banks once and stops at the ball")
        truth = fg.truth_chain(start, direction, TABLE, R, [ball])
        self.assertEqual(len(truth), 1)
        self.assertTrue(knock, "no path for the ball the bank runs into")
        self.assertLess(np.hypot(knock[0][0][0] - ball[0], knock[0][0][1] - ball[1]), 1.0)
        got = np.subtract(knock[0][1], knock[0][0]).astype(float)
        self.assertLess(angle_between(got, truth[0]["dir"]), 1.0)
        # The moving ball glances off too (a half-ball hit is far from full).
        self.assertTrue(deflect)

    def test_second_hit_shows_where_the_next_ball_goes(self):
        x, y, w, h = TABLE
        start, direction = (x + .2 * w, y + .5 * h), unit(0)
        first = place_on(start, direction, 10 * R, .3)
        contact = _contact(start, direction, first)
        n = (np.array(first) - contact) / (2 * R)
        second = place_on(first, n, 1.5 * R, -.4)
        _, knock, _, chain = self.chain(start, direction, [first, second])
        self.assertTrue(knock)
        self.assertEqual(len(chain), 1, chain)
        self.assertLess(np.hypot(chain[0][0][0][0] - second[0], chain[0][0][0][1] - second[1]), 1.0)
        truth = [t for t in fg.truth_chain(start, direction, TABLE, R, [first, second]) if t["level"] == 2]
        self.assertEqual(len(truth), 1)
        got = np.subtract(chain[0][0][1], chain[0][0][0]).astype(float)
        self.assertLess(angle_between(got, truth[0]["dir"]), 1.5)

    def test_at_most_two_hits_after_the_first_contact(self):
        # Four balls in a row: the path runs into the first (hit 1), that
        # one into the second (hit 2), whose line stops at the third: the
        # third hit is not followed.
        x, y, w, h = TABLE
        start = (x + .15 * w, y + .5 * h)
        row = [(start[0] + k * 3 * R, start[1]) for k in range(3, 7)]
        _, knock, _, chain = self.chain(start, unit(0), row)
        self.assertTrue(knock)
        self.assertEqual(len(chain), 1)
        self.assertLess(abs(chain[0][0][0][0] - row[1][0]), 1.5)
        self.assertLess(abs(chain[0][-1][1][0] - (row[2][0] - 2 * R)), 1.5)

    def test_far_or_after_two_cushions_no_knock_on(self):
        x, y, w, h = TABLE
        # A path that reaches the ball only after two cushions.
        start, direction = (x + .10 * w, y + .35 * h), unit(55)
        bounce, after = bank_point(start, direction)
        top = y + R
        s = (top - bounce[1]) / after[1]
        second_bounce = (bounce[0] + after[0] * s, top)
        ball = place_on(second_bounce, (after[0], -after[1]), 4 * R, .3)
        if not (x + 2 * R < ball[0] < x + w - 2 * R):
            self.skipTest("geometry left the table")
        path, knock, _, chain = self.chain(start, direction, [ball])
        self.assertEqual(len(path), 3)
        self.assertEqual((knock, chain), ([], []))

    def test_knocked_line_stops_at_a_pocket(self):
        # The hit ball is sent straight at the top-left corner pocket: its
        # line ends there instead of bouncing on.
        x, y, w, h = TABLE
        corner = np.array((x + R, y + R))
        ball = corner + np.array(unit(45)) * 8 * R
        hit_dir = -np.array(unit(45))
        start = tuple(ball - hit_dir * 12 * R)
        _, knock, _, _ = self.chain(start, tuple(hit_dir), [tuple(ball)])
        self.assertEqual(len(knock), 1, knock)
        self.assertLess(np.hypot(*(np.array(knock[0][1]) - corner)), 2 * R)

    def test_grazed_ball_gets_no_line(self):
        x, y, w, h = TABLE
        start, direction = (x + .2 * w, y + .5 * h), unit(0)
        ball = place_on(start, direction, 10 * R, 1.97)
        _, knock, deflect, _ = self.chain(start, direction, [ball])
        self.assertEqual(knock, [])
        self.assertTrue(deflect, "the moving ball still goes on")


class RenderedChainTests(unittest.TestCase):
    """Rendered synthetic shots through the whole detector."""

    @classmethod
    def setUpClass(cls):
        cls.bank, cls.bank_parts = bank_scene()
        cls.bank_frame, cls.bank_truth = fg.render(cls.bank)
        cls.bank_d = main.detect(cls.bank_frame)
        cls.cue, cls.cue_parts = cue_scene()
        cls.cue_frame, cls.cue_truth = fg.render(cls.cue)
        cls.cue_d = main.detect(cls.cue_frame)

    def test_scenes_are_what_they_claim(self):
        p = self.bank_parts
        self.assertEqual(self.bank_truth.target, 1)
        chain = fg.truth_chain(p["struck"], self.bank_truth.object_dir, TABLE, R, [p["second"], p["third"]])
        self.assertEqual([(t["level"], t["ball"]) for t in chain if not t["deflected"]],
                         [(1, tuple(p["second"])), (2, tuple(p["third"]))])
        self.assertEqual(self.cue_truth.target, 1)
        chain = fg.truth_chain(self.cue_truth.ghost, self.cue_truth.cue_dir, TABLE, R, [self.cue_parts["fourth"]])
        self.assertEqual([t["ball"] for t in chain], [tuple(self.cue_parts["fourth"])])

    def test_struck_ball_banks_into_a_ball(self):
        d, p = self.bank_d, self.bank_parts
        self.assertIsNotNone(d.target)
        self.assertLess(np.hypot(d.target[0] - p["struck"][0], d.target[1] - p["struck"][1]), R * .5)
        self.assertEqual(len(d.object_segments), 2, "the object path banks once")
        knock = d.knock_paths[0]
        self.assertTrue(knock, "no path for the ball the bank runs into")
        self.assertLess(np.hypot(knock[0][0][0] - p["second"][0], knock[0][0][1] - p["second"][1]), R * .5)
        truth = fg.truth_chain(p["struck"], self.bank_truth.object_dir, TABLE, R, [p["second"], p["third"]])
        got = np.subtract(knock[0][1], knock[0][0]).astype(float)
        self.assertLess(angle_between(got, truth[0]["dir"]), 4.0)

    def test_the_next_ball_along_gets_its_own_path(self):
        d, p = self.bank_d, self.bank_parts
        starts = [path[0][0] for path in d.chain_paths or [] if path]
        near = [s for s in starts if np.hypot(s[0] - p["third"][0], s[1] - p["third"][1]) < R * .5]
        self.assertTrue(near, f"no path for ball 3: {d.chain_paths}")
        path = next(c for c in d.chain_paths if c and c[0][0] == near[0])
        truth = [t for t in fg.truth_chain(p["struck"], self.bank_truth.object_dir, TABLE, R,
                                           [p["second"], p["third"]]) if t["level"] == 2]
        got = np.subtract(path[0][1], path[0][0]).astype(float)
        self.assertLess(angle_between(got, truth[0]["dir"]), 8.0)

    def test_cue_ball_after_contact_runs_into_a_ball(self):
        d, p = self.cue_d, self.cue_parts
        self.assertIsNotNone(d.target)
        knock = d.knock_paths[1]
        self.assertTrue(knock, "no path for the ball the cue ball runs into")
        self.assertLess(np.hypot(knock[0][0][0] - p["fourth"][0], knock[0][0][1] - p["fourth"][1]), R * .5)
        truth = fg.truth_chain(self.cue_truth.ghost, self.cue_truth.cue_dir, TABLE, R, [p["fourth"]])
        got = np.subtract(knock[0][1], knock[0][0]).astype(float)
        self.assertLess(angle_between(got, truth[0]["dir"]), 4.0)

    def layer(self, detection, style=DEFAULT_STYLE):
        return main.render_guide_layer(detection, WIDTH, HEIGHT, adjusting=False, active=True, style=style)

    def test_chain_is_drawn_fainter_than_the_first_knock_on(self):
        d = self.bank_d
        with_chain = self.layer(d)
        without = self.layer(replace(d, chain_paths=None))
        added = (with_chain[:, :, 3].astype(int) - without[:, :, 3]) > 0
        (x0, y0), (x1, y1) = d.chain_paths[0][0]
        mx, my = (x0 + x1) // 2, (y0 + y1) // 2
        self.assertTrue(added[my - 4:my + 5, mx - 4:mx + 5].any(), "chain path not drawn")
        chain_only = self.layer(replace(d, aim_segments=None, object_segments=None, cue_segments=None,
                                        knock_paths=None, deflect_paths=None, balls=None, blockers=None,
                                        target=None, table=None))
        knock_only = self.layer(replace(d, aim_segments=None, object_segments=None, cue_segments=None,
                                        chain_paths=None, deflect_paths=None, balls=None, blockers=None,
                                        target=None, table=None))
        self.assertLess(int(chain_only[:, :, 3].max()), int(knock_only[:, :, 3].max()))
        # The bounce setting limits these lines to their first leg too.
        style = GuideStyle(show_bounce=False)
        long_chain = [[((100, 100), (300, 100)), ((300, 100), (300, 300))]]
        bare = replace(d, chain_paths=long_chain, knock_paths=None, deflect_paths=None, aim_segments=None,
                       object_segments=None, cue_segments=None, balls=None, blockers=None, target=None,
                       table=None)
        layer = self.layer(bare, style)
        self.assertTrue((layer[95:106, 150:251, 3] > 0).any())
        self.assertFalse((layer[195:206, 295:306, 3] > 0).any())

    def test_opacity_limit_and_exact_removal(self):
        for style in (DEFAULT_STYLE, GuideStyle(thickness=2.0)):
            layer = self.layer(self.bank_d, style)
            self.assertLessEqual(int(layer[:, :, 3].max()), 239)
            recovered = main.remove_overlay(main.composite_overlay(self.bank_frame, layer), layer)
            error = np.abs(recovered.astype(int) - self.bank_frame)
            self.assertLessEqual(np.percentile(error, 99), 2)
            self.assertLessEqual(int(error.max()), 6)

    def test_detect_draw_capture_loop_is_stable(self):
        layer = self.layer(self.bank_d)
        cleaned = main.remove_overlay(main.composite_overlay(self.bank_frame, layer), layer)
        again = main.detect(cleaned)
        self.assertEqual(again.target[:2], self.bank_d.target[:2])
        # To within a pixel or two (see test_knock_drawing).
        assert_paths_close(self, again.knock_paths, self.bank_d.knock_paths)
        assert_paths_close(self, again.chain_paths, self.bank_d.chain_paths)

    def test_tracker_passes_the_chain_on(self):
        from tracking import ShotTracker

        tracker = ShotTracker()
        first = tracker.detect(self.bank_frame, now=0.0)
        second = tracker.detect(self.bank_frame, now=.1)
        self.assertFalse(tracker.last_was_full, "the second frame is tracked")
        self.assertTrue(first.chain_paths)
        self.assertEqual(second.chain_paths, first.chain_paths)


if __name__ == "__main__":
    unittest.main()
