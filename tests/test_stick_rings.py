"""The real ornate stick's rings are not balls.

The user's snapshot 133649 (ball in hand, the stick drawn across the table
from the glove): circle finding proposed 8 of the stick's rings (15-17 px)
beside 5 balls (22-23 px). The balls' size, the plain median of every
circle, came out 17: the ghost was looked for at the wrong size (aim 9
degrees off, no target) and no ring was smaller than "a ball". With the
size from the larger circles (``ball_size``) the aim is right; the rings
lie ~2 degrees off the aim's axis (the game draws the stick at the glove),
and are dropped as a row (``stick_ring_row``)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import detector

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "outputs" / "bad" / "stick-rings" / "area.png"


class BallSize(unittest.TestCase):
    def test_plain_median_when_nearly_all_are_balls(self):
        balls = [(100 * i, 50 * (i % 2), r) for i, r in enumerate([22, 23, 23, 22, 23])]
        self.assertEqual(detector.ball_size(balls), 23)

    def test_rings_in_a_row_do_not_outvote_the_balls(self):
        # The real frame's circles: 8 rings along the stick, 5 balls.
        balls = [(1293, 512, 23), (484, 265, 23), (1474, 784, 22), (1448, 739, 23), (1188, 715, 15),
                 (1158, 694, 17), (678, 372, 23), (1041, 616, 17), (1121, 668, 17), (1085, 638, 16),
                 (1007, 588, 17), (1305, 790, 16), (1262, 780, 28)]
        self.assertEqual(float(np.median([b[2] for b in balls])), 17)
        self.assertEqual(detector.ball_size(balls), 23)

    def test_small_circles_scattered_keep_the_median(self):
        # As many small circles, but not in a row: no reason to doubt them.
        rng = np.random.default_rng(3)
        balls = [(float(x), float(y), r) for (x, y), r in
                 zip(rng.uniform(0, 1500, (13, 2)), [23, 23, 22, 23, 15, 17, 23, 17, 17, 16, 17, 16, 28])]
        self.assertEqual(detector.ball_size(balls), 17)


class RingRow(unittest.TestCase):
    CUE = (678, 372, 23)
    # The aim read on the real frame (-148.3 degrees): its axis behind the
    # cue ball points at 31.7 degrees, the rings lie at 33.2-34.9.
    AIM = (float(np.cos(np.radians(-148.3))), float(np.sin(np.radians(-148.3))))
    RINGS = [(1007, 588, 17), (1041, 616, 17), (1085, 638, 16), (1121, 668, 17), (1158, 694, 17),
             (1188, 715, 15)]

    def balls(self, extra=()):
        return [(*self.CUE, "cue")] + [(x, y, r, "ball") for x, y, r in self.RINGS] + list(extra)

    def test_rings_off_the_axis_are_a_row(self):
        row = detector.stick_ring_row(self.balls(), self.CUE, self.AIM, 23.0)
        self.assertEqual(row, {(x, y) for x, y, _ in self.RINGS})

    def test_balls_are_never_in_the_row(self):
        # A ball-sized circle on the same line, and balls elsewhere.
        extra = [(1230, 740, 23, "ball"), (1293, 512, 23, "ball"), (484, 265, 23, "ball")]
        row = detector.stick_ring_row(self.balls(extra), self.CUE, self.AIM, 23.0)
        self.assertNotIn((1230, 740), row)
        self.assertNotIn((1293, 512), row)

    def test_no_row_from_two_circles_or_far_off_the_axis(self):
        two = [(*self.CUE, "cue")] + [(x, y, r, "ball") for x, y, r in self.RINGS[:2]]
        self.assertEqual(detector.stick_ring_row(two, self.CUE, self.AIM, 23.0), set())
        # The same rings turned 10 degrees further round the cue ball.
        turn = np.radians(10)
        cx, cy, _ = self.CUE
        turned = [(*self.CUE, "cue")] + [
            (int(round(cx + (x - cx) * np.cos(turn) - (y - cy) * np.sin(turn))),
             int(round(cy + (x - cx) * np.sin(turn) + (y - cy) * np.cos(turn))), r, "ball")
            for x, y, r in self.RINGS]
        self.assertEqual(detector.stick_ring_row(turned, self.CUE, self.AIM, 23.0), set())

    def test_nothing_in_front_of_the_cue_ball(self):
        cx, cy, _ = self.CUE
        front = [(*self.CUE, "cue")] + [(2 * cx - x, 2 * cy - y, r, "ball") for x, y, r in self.RINGS]
        self.assertEqual(detector.stick_ring_row(front, self.CUE, self.AIM, 23.0), set())


@unittest.skipUnless(REAL.is_file(), "real frame not here (outputs/ is not in git)")
class RealStick(unittest.TestCase):
    def test_rings_dropped_aim_and_target_right(self):
        d = detector.detect(cv2.imread(str(REAL)))
        self.assertEqual({b[2] for b in d.balls}, {23})
        # The cue ball lies under the glove (ball in hand), half covered:
        # its centre is good to a few px only.
        self.assertLess(np.hypot(d.cue[0] - 678, d.cue[1] - 375), 6)
        self.assertIsNotNone(d.ghost)
        self.assertLess(np.hypot(d.ghost[0] - 524, d.ghost[1] - 281), 3)
        self.assertIsNotNone(d.target)
        self.assertLess(np.hypot(d.target[0] - 484, d.target[1] - 265), 4.5)
        for x, y, _ in RingRow.RINGS + [(1262, 780, 28)]:
            self.assertFalse(any(np.hypot(b[0] - x, b[1] - y) < 10 for b in d.balls), (x, y))
        # The four other balls stay.
        for x, y in ((1293, 512), (484, 265), (1474, 784), (1448, 739)):
            self.assertTrue(any(np.hypot(b[0] - x, b[1] - y) < 4 for b in d.balls), (x, y))


if __name__ == "__main__":
    unittest.main()
