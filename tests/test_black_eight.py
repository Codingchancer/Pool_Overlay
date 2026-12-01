"""The black 8 on the near-black table (and the Lucky Shot cloth): a dark
ball on a dark colourless cloth shows no edge circle finding can use, and
with its number turned away no badge either. It is found from its highlight
(``detector.dark_cloth_balls``). Before: the 8 was missed in 181 of the 250
synthetic black-cloth frames."""
import os
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import detector  # noqa: E402
import fake_game as fg  # noqa: E402


def _frames():
    for kind in ("scatter", "cushion", "miss"):
        for seed in range(40000, 40012):
            yield seed, kind
    for seed in range(40000, 40012):
        yield seed, "near"


class BlackCloth(unittest.TestCase):
    def test_eight_found_without_false_balls(self):
        """48 synthetic black-cloth frames (main: the 8 missed in 33, 2
        false balls): the 8 is found, and no ball is added that is not one."""
        missed = false = 0
        for seed, kind in _frames():
            frame, truth = fg.render(fg.random_scene(seed, kind, "black"))
            d = detector.detect(frame)
            r = truth.radius
            found = [(x, y) for x, y, _, k in d.balls or [] if k != "cue"]
            bx, by = truth.balls[8]
            missed += not any(np.hypot(x - bx, y - by) <= r * .5 for x, y in found)
            false += sum(1 for x, y in found
                         if not any(np.hypot(x - px, y - py) <= r * .5 for px, py in truth.balls.values()))
        self.assertLessEqual(missed, 2)
        self.assertLessEqual(false, 2)

    def test_eight_centre(self):
        """Its centre comes from the highlight's spot: a pixel or two off."""
        errors = []
        for seed in range(40000, 40012):
            frame, truth = fg.render(fg.random_scene(seed, "scatter", "black"))
            d = detector.detect(frame)
            bx, by = truth.balls[8]
            near = [np.hypot(x - bx, y - by) for x, y, _, _ in d.balls or []]
            if near and min(near) <= truth.radius * .5:
                errors.append(min(near) / truth.radius)
        self.assertGreaterEqual(len(errors), 11)
        self.assertLess(float(np.median(errors)), .15)

    def test_only_on_dark_colourless_cloth(self):
        """Other cloths are left to circle finding: the step does not run
        (navy is as dark but coloured; grey colourless but light)."""
        calls = []
        orig = detector.dark_cloth_balls

        def counting(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        detector.dark_cloth_balls = counting
        try:
            for cloth in ("navy", "grey", "white", "blue", "maroon"):
                detector.detect(fg.render(fg.random_scene(40000, "scatter", cloth))[0])
            self.assertEqual(calls, [])
            detector.detect(fg.render(fg.random_scene(40000, "scatter", "black"))[0])
            self.assertEqual(len(calls), 1)
        finally:
            detector.dark_cloth_balls = orig


CHETO = ROOT / "outputs" / "datasets" / "8bp-cheto"
REAL_EIGHTS = {
    # Public "8 BP Cheto" screenshots (CC BY 4.0, not in git), black tables,
    # scaled 2.5x to mirror size: where the black 8 lies (frame px).
    "train/imagem_100_png_png.rf.488e6cd4f44b8bc821a70e8e3de0076f.jpg": (715, 671),
    "train/imagem_129_png_png.rf.512b6d6cb283ffc9710cb9e082343414.jpg": (910, 658),
    "train/imagem_156_png_png.rf.de0fa2d942906c629982f0435cac2766.jpg": (1084, 481),
    "train/imagem_86_png_png.rf.a2f7df3021ff6c016ed6686dc7232e70.jpg": (1048, 550),
    "train/imagem_92_png_png.rf.2d9c39bf6a46c1d791068b9f75978907.jpg": (1043, 552),
    "train/imagem_94_png_png.rf.3298337c05e23fa9c354fe9f11168873.jpg": (718, 238),
}


@unittest.skipUnless(all((CHETO / f).is_file() for f in REAL_EIGHTS), "public screenshots not downloaded (outputs/)")
class RealBlackTables(unittest.TestCase):
    def test_real_black_eights(self):
        """Real black tables: the black 8, number turned away, is found
        (circle finding proposed nothing for it in any of these)."""
        for name, (x, y) in REAL_EIGHTS.items():
            frame = cv2.resize(cv2.imread(str(CHETO / name)), None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            d = detector.detect(frame)
            near = [np.hypot(bx - x, by - y) for bx, by, _, _ in d.balls or []]
            self.assertTrue(near and min(near) <= 4, name)


if __name__ == "__main__":
    unittest.main()
