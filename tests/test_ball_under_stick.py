"""A real ball under the cue stick is not dropped as one of its rings.

Two kinds from the 19-cloth sweep (synthetic, balls turned):
- seed 40025 "rack": ball 7, boxed in by the rack, lies beside the stick's
  axis; its neighbours hide most of its rim, so the open-rim test dropped
  it (``boxed_rim_open`` judges the rim between them);
- seed 40015 "cushion": a joint of the stick lies across the stripe 11, and
  circle finding proposed only the joint, which is rightly dropped
  (``balls_beside_stick_rings`` finds the ball beside it).
Neither may add a false ball on the stick (its joints and butt stay dropped)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import detector
import fake_game as fg

# Cloths on which main dropped the ball (red and maroon: ball 7, maroon, is
# never proposed there at all, under the stick or not).
RACK_CLOTHS = ["blue", "purple", "brown", "black", "grey", "beige", "pink", "navy", "dark green"]
STRIPE_CLOTHS = ["green", "red", "brown", "white", "light grey", "grey", "beige", "pink", "orange", "lime",
                 "dark green", "sky"]


def found_and_false(seed, kind, cloth, number):
    frame, truth = fg.render(fg.random_scene(seed, kind, cloth))
    d = detector.detect(frame)
    r = truth.radius
    balls = [(x, y) for x, y, _, k in d.balls or [] if k != "cue"]
    bx, by = truth.balls[number]
    found = any(np.hypot(x - bx, y - by) <= r * .5 for x, y in balls)
    # False balls on the stick's line, behind the cue ball (elsewhere a
    # frame may have others this change has nothing to do with: 40025 on
    # dark green, ball 14 read off its centre).
    ux, uy = np.cos(np.radians(truth.aim_degrees)), np.sin(np.radians(truth.aim_degrees))
    cx, cy = truth.cue
    false = [(x, y) for x, y in balls
             if not any(np.hypot(x - tx, y - ty) <= r * .5 for tx, ty in truth.balls.values())
             and -((x - cx) * ux + (y - cy) * uy) > r and abs((x - cx) * uy - (y - cy) * ux) < r * 2]
    return found, false


class BallUnderStick(unittest.TestCase):
    def test_ball_boxed_in_by_a_rack(self):
        for cloth in RACK_CLOTHS:
            with self.subTest(cloth=cloth):
                found, false = found_and_false(40025, "rack", cloth, 7)
                self.assertTrue(found, "ball 7 dropped")
                self.assertEqual(false, [])

    def test_stripe_under_a_joint(self):
        for cloth in STRIPE_CLOTHS:
            with self.subTest(cloth=cloth):
                found, false = found_and_false(40015, "cushion", cloth, 11)
                self.assertTrue(found, "ball 11 dropped")
                self.assertEqual(false, [])


class BoxedRim(unittest.TestCase):
    def setUp(self):
        # A cloth-distance image: cloth 0, balls 40, radius 10.
        self.image = np.zeros((120, 120), np.float32)
        yy, xx = np.mgrid[:120, :120]
        self.centre = (60.0, 60.0)
        self.others = [(60 + 20 * np.cos(a), 60 + 20 * np.sin(a), 10.0) for a in np.radians([0, 60, 120, 180, 240])]
        for x, y, _ in [(60, 60, 10)] + self.others:
            self.image[(xx - x) ** 2 + (yy - y) ** 2 <= 100] = 40

    def test_rim_between_neighbours(self):
        # Five neighbours touch it; the open gap (towards 300 deg) is all edge.
        whole = detector.rim_open_fraction(self.image, *self.centre, 10)
        boxed = detector.boxed_rim_open(self.image, *self.centre, 10, self.others)
        self.assertLess(whole, detector.STICK_BALL_RIM)
        self.assertGreater(boxed, .9)

    def test_no_free_rim_left(self):
        others = self.others + [(60 + 20 * np.cos(np.radians(300)), 60 + 20 * np.sin(np.radians(300)), 10.0)]
        self.assertEqual(detector.boxed_rim_open(self.image, *self.centre, 10, others), 0.0)

    def test_overlapping_a_found_ball(self):
        # Balls never overlap: a circle 1.3 radii from a found ball (one on
        # the stick's ornaments between two balls) is no ball boxed in.
        others = self.others[:4] + [(60 + 13 * np.cos(np.radians(240)), 60 + 13 * np.sin(np.radians(240)), 10.0)]
        self.assertEqual(detector.boxed_rim_open(self.image, *self.centre, 10, others), 0.0)

    def test_hole_in_a_rack_is_no_ball(self):
        # Nothing inside the circle: no edge anywhere on its free rim.
        image = self.image.copy()
        yy, xx = np.mgrid[:120, :120]
        image[(xx - 60) ** 2 + (yy - 60) ** 2 <= 100] = 0
        self.assertLess(detector.boxed_rim_open(image, *self.centre, 10, self.others), detector.STICK_BALL_RIM)


if __name__ == "__main__":
    unittest.main()
