"""Which ball is which number (``ball_identity``): colour and white matched
to the numbers the top bar lists, one assignment for the whole table."""
import itertools
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

import ball_identity as bi
import fake_game
from hud_reader import Hud, Row, read_hud

# The user's own mirror frames (never in git): numbers checked by eye.
REAL = {
    # Black table, the game asking for the pocket to be called; mine 1 2 3 5 7.
    "outputs/bad/call-pocket/screen.png": {
        (488, 561): 3, (519, 429): 11, (743, 871): 1, (857, 342): 2, (886, 583): 13, (1457, 779): 9,
        (1445, 746): 15, (1368, 787): 5, (1286, 556): 10, (469, 860): 7, (1182, 723): 12, (1258, 811): 14,
        (524, 651): None},
    # Gold table, every pocket ringed red; mine 1 6 7, theirs 11-15 (the 9 is
    # gone, so the yellow is the 1).
    "outputs/bad/ringed-pockets/screen.png": {
        (515, 339): 6, (620, 390): 13, (961, 551): 12, (1247, 540): 15, (1279, 625): None,
        (1446, 631): 1, (1568, 738): 7, (819, 830): 11, (1221, 872): 14},
}


def look(x, number, white=None):
    base = number - 8 if number > 8 else number
    return {"x": float(x), "y": 100.0, "lab": [float(v) for v in bi.COLOURS[base]],
            "white": (.5 if number > 8 else .05) if white is None else white}


class AssignTest(unittest.TestCase):
    def test_least_cost_assignment(self):
        rng = np.random.default_rng(3)
        for n in range(1, 6):
            for m in range(n, n + 3):     # columns may stay unused
                for _ in range(10):
                    cost = rng.normal(size=(n, m))
                    rows, total = bi._assign(cost)
                    best = min(sum(cost[i, p[i]] for i in range(n))
                               for p in itertools.permutations(range(m), n))
                    self.assertAlmostEqual(total, best)
                    self.assertEqual(len(set(rows)), n)
                    self.assertAlmostEqual(total, sum(cost[i, rows[i]] for i in range(n)))


class IdentifyTest(unittest.TestCase):
    def test_the_whiter_of_a_colour_is_the_stripe(self):
        # Both reds: neither is far from the middle, but one is whiter.
        out = bi.identify([look(0, 3, white=.15), look(50, 11, white=.28)], [3, 11])
        self.assertEqual([n for n, _ in out], [3, 11])

    def test_the_bar_settles_a_lone_ball(self):
        # A purple ball showing little white, the 4 already potted: the 12.
        (number, margin), = bi.identify([look(0, 4, white=.1)], [12, 1, 2])
        self.assertEqual(number, 12)
        self.assertGreaterEqual(margin, bi.SURE_MARGIN)

    def test_a_ball_no_number_fits_stays_without(self):
        black = {"x": 0.0, "y": 0.0, "lab": [2.0, 128.0, 128.0], "white": .05}
        out = bi.identify([black, look(50, 2)], [2, 10])
        self.assertIsNone(out[0][0])
        self.assertEqual(out[1][0], 2)
        self.assertEqual(bi.identify([], [1]), [])
        self.assertEqual(bi.identify([look(0, 1)], []), [(None, float("inf"))])

    def test_my_balls(self):
        balls = [(0.0, 100.0, 15.0, "ball"), (50.0, 100.0, 15.0, "ball"), (100.0, 100.0, 15.0, "ball")]
        looks = [look(0, 3), look(50, 11), look(100, 2)]
        solids = Hud("match", "me", Row((2, 3) + (None,) * 5, False), Row((11,) + (None,) * 6, True))
        self.assertEqual(bi.my_balls(balls, looks, solids), [0, 2])
        stripes = Hud("match", "me", Row((11,) + (None,) * 6, True), Row((2, 3) + (None,) * 5, False))
        self.assertEqual(bi.my_balls(balls, looks, stripes), [1])
        self.assertIsNone(bi.my_balls(balls, None, solids))
        self.assertIsNone(bi.my_balls(balls, looks, Hud("match", "me", None, solids.theirs)))


class SyntheticTablesTest(unittest.TestCase):
    def test_no_sure_ball_is_wrong(self):
        import main
        sure = total = 0
        for seed in range(200, 218):
            cloth = ("blue", "green", "red", "grey", "black", "purple")[seed % 6]
            frame, truth = fake_game.render(fake_game.random_scene(seed, "scatter", cloth))
            detection = main.detect(frame)
            numbers = [n for n in truth.balls if n not in (0, 8)]
            for found, (number, margin) in zip(detection.ball_looks or [],
                                               bi.identify(detection.ball_looks or [], numbers)):
                real = min(truth.balls, key=lambda n: np.hypot(truth.balls[n][0] - found["x"],
                                                                 truth.balls[n][1] - found["y"]))
                if real in (0, 8):
                    continue
                total += 1
                if number is not None and margin >= bi.SURE_MARGIN:
                    sure += 1
                    with self.subTest(seed=seed, ball=real):
                        self.assertEqual(number, real)
        self.assertGreater(total, 150)
        self.assertGreaterEqual(sure, .85 * total, f"{sure} of {total} sure")


class RealFramesTest(unittest.TestCase):
    def test_the_users_frames(self):
        import main
        ran = 0
        for name, want in REAL.items():
            path = ROOT / name
            if not path.exists():
                continue
            ran += 1
            frame = cv2.imread(str(path))
            detection = main.detect(frame)
            hud = read_hud(frame, detection.table)
            numbers = set(hud.mine.balls) | set(hud.theirs.balls)
            got = {(round(f["x"]), round(f["y"])): n
                   for f, (n, m) in zip(detection.ball_looks, bi.identify(detection.ball_looks, numbers))
                   if n is None or m >= bi.SURE_MARGIN}
            for spot, number in want.items():
                with self.subTest(frame=name, ball=spot):
                    near = [g for g in got if np.hypot(g[0] - spot[0], g[1] - spot[1]) <= 6]
                    self.assertEqual(len(near), 1, f"{spot} not found surely")
                    self.assertEqual(got[near[0]], number)
        if not ran:
            self.skipTest("real frames missing (outputs/ is not in git)")


if __name__ == "__main__":
    unittest.main()
