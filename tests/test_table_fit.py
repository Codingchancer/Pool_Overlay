"""Table fit when the corner pockets or the cushion edges do not look as usual.

A real frame (a dark grey table with both right corner pockets lit red, the
cue ball against the right cushion) came out ~40 px short on the right: with
two corner pockets lit the pocket fit gave up, and the cushion edge was
snapped onto a thin bright line inside the cushion (the guide's own table
border, still in the capture), so the border, once drawn there, held the
table there.
"""
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import detector
import fake_game as fg

ROOT = Path(__file__).resolve().parents[1]
REAL_LIT = ROOT / "outputs/bad/lit-pockets/frame.png"
# The guide's own area on the real blue table with navy rails (what the live
# app analysed: the table plus the guide's 6% margin), and a whole screen of
# the same table with gold rails.
REAL_BLUE_AREA = ROOT / "outputs/bad/blue-live/cleaned.png"
REAL_GOLD = ROOT / "outputs/bad/gold-rails/screen_2560.png"
# The guide's area on the real gold table with every pocket ringed red by
# the game (only a small black core dark): the cloth-colour fallback took
# the table's logo for the table there.
REAL_RINGED = ROOT / "outputs/bad/ringed-pockets/area.png"
# The guide's table border as capture.py draws it: QColor(60, 255, 180, 110), 2 px.
BORDER_BGR = np.array([180, 255, 60], np.float32)
BORDER_ALPHA = 110 / 255
SEEDS = range(9100, 9106)
CLOTHS = ("blue", "grey", "black", "green")


def light_pocket(frame, px, py, hole):
    """A pocket lit as the game does it: a bright red ring round a small dark core."""
    cv2.circle(frame, (int(round(px)), int(round(py))), int(round(hole * 1.2)), (40, 30, 225), -1, cv2.LINE_AA)
    cv2.circle(frame, (int(round(px)), int(round(py))), int(round(hole * .5)), (8, 6, 20), -1, cv2.LINE_AA)


def ring_pocket(frame, px, py, hole):
    """A pocket ringed as on the real gold table (measured from its centre
    out, in shares of the pocket's radius): a black core to .28, a bright red
    ring from .33 to .6, dark red (brightness ~45) to the rim."""
    centre = (int(round(px)), int(round(py)))
    for share, colour in ((1.0, (2, 2, 46)), (.6, (3, 2, 166)), (.33, (1, 0, 60)), (.28, (0, 0, 3))):
        cv2.circle(frame, centre, int(round(hole * share)), colour, -1, cv2.LINE_AA)


def draw_border(frame, table):
    """The guide's table border blended into the frame, as a capture shows it."""
    layer = np.zeros(frame.shape[:2], np.uint8)
    x, y, w, h = (int(round(v)) for v in table)
    cv2.rectangle(layer, (x, y), (x + w, y + h), 255, 2)
    a = layer.astype(np.float32)[:, :, None] / 255 * BORDER_ALPHA
    frame[:] = (frame.astype(np.float32) * (1 - a) + BORDER_BGR * a).round().astype(np.uint8)


def guide_area_with_navy_rails(seed, cloth, value):
    """A frame cropped to the table plus the guide's 6% margin, its rails
    painted dark navy (brightness ``value``) right up to the pockets' black
    cores, as on the real blue table. Returns (crop, table in the crop)."""
    frame, truth = fg.render(fg.random_scene(seed, "scatter", cloth))
    x, y, w, h = truth.table
    span = w / (1 - 2 * fg.POCKET_TO_CUSHION)
    rail, cushion = span * .062, span * .02
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]]
    in_rail = (xx >= x - rail) & (xx <= x + w + rail) & (yy >= y - rail) & (yy <= y + h + rail)
    in_cushion = (xx >= x - cushion) & (xx <= x + w + cushion) & (yy >= y - cushion) & (yy <= y + h + cushion)
    frame[in_rail & ~in_cushion & (hsv[:, :, 2] > 20)] = np.array(fg._hsv_bgr(112, 190, value)).round()
    m = round(w * .06)
    x0, y0 = int(round(x)) - m, int(round(y)) - m
    crop = np.ascontiguousarray(frame[y0:int(round(y + h)) + m, x0:int(round(x + w)) + m])
    return crop, (x - x0, y - y0, w, h)


def scene_against_cushion(seed, cloth, side):
    """A random scene with the cue ball and one object ball against the cushion of ``side``."""
    scene = fg.random_scene(seed, "scatter", cloth)
    x, y, w, h = scene.table
    r = scene.radius
    nose = x + w - r - .5 if side == "right" else x + r + .5
    cue = (nose, y + h * .62)
    balls = {n: p for n, p in scene.balls.items()
             if np.hypot(p[0] - cue[0], p[1] - cue[1]) > 4 * r and abs(p[0] - nose) > 3 * r}
    balls[3] = (nose, y + h * .38)
    aim = 270.0  # along the cushion, as in the real frame
    return replace(scene, cue=cue, balls=balls, aim_degrees=aim)


def error(found, truth):
    return max(abs(a - b) for a, b in zip(found, truth))


def edges(table):
    x, y, w, h = table
    return {"left": x, "top": y, "right": x + w, "bottom": y + h}


def check_edges(case, found, truth, side, side_px=2.0, other_px=3.0):
    """``side`` within ``side_px`` of the truth. The others within ``other_px``:
    a border lying right on a cushion nose moves that edge 1-2.5 px inwards
    (as before this fix)."""
    case.assertIsNotNone(found)
    got, want = edges(found), edges(truth)
    for name in want:
        limit = side_px if name == side else other_px
        case.assertLessEqual(abs(got[name] - want[name]), limit, f"{name}: {found} vs {truth}")


class LitPocketTests(unittest.TestCase):
    def test_both_corners_of_a_short_side_lit(self):
        for cloth in CLOTHS:
            for seed in SEEDS:
                for side in ("left", "right"):
                    frame, truth = fg.render(scene_against_cushion(seed, cloth, side))
                    holes = fg.pocket_holes(truth.table)
                    for corner in ((0, 3) if side == "left" else (2, 5)):
                        light_pocket(frame, *holes[corner])
                    found = detector.find_table_bounds(frame)
                    self.assertIsNotNone(found, f"{cloth} seed {seed} {side}")
                    self.assertLessEqual(error(found, truth.table), 2.0,
                                         f"{cloth} seed {seed} {side}: {found} vs {truth.table}")


    def test_every_pocket_ringed(self):
        """The game rings all six pockets (only their small cores dark): the
        table comes from those cores, not the cloth's colour."""
        for draw in (light_pocket, ring_pocket):
            for cloth in CLOTHS:
                for seed in SEEDS[:3]:
                    frame, truth = fg.render(fg.random_scene(seed, "scatter", cloth))
                    for hole in fg.pocket_holes(truth.table):
                        draw(frame, *hole)
                    with self.subTest(draw=draw.__name__, cloth=cloth, seed=seed):
                        found, source = detector.find_table(frame)
                        # light_pocket's core (brightness 20) is no pocket on
                        # the near-black cloth (limit 8; real cores 0-12):
                        # there the cloth's colour gives the table.
                        if not (draw is light_pocket and cloth == "black"):
                            self.assertEqual(source, "pockets", found)
                        self.assertLessEqual(error(found, truth.table), 2.0, f"{found} vs {truth.table}")

    def test_ringed_cores_count_only_all_six(self):
        """Four ringed corners without both middle pockets' cores are no table."""
        for cloth in CLOTHS:
            frame, truth = fg.render(fg.random_scene(SEEDS[0], "scatter", cloth))
            holes = fg.pocket_holes(truth.table)
            for hole in holes:
                ring_pocket(frame, *hole)
            px, py, hole = holes[4]
            cv2.circle(frame, (int(round(px)), int(round(py))), int(round(hole * .4)), (3, 2, 166), -1)
            with self.subTest(cloth=cloth):
                self.assertIsNone(detector.table_from_pockets(frame))


class TableHoldTests(unittest.TestCase):
    """``ShotTracker`` keeps the table last found from its pockets when a
    later full detection finds one only by the cloth's colour, lying inside
    it (the guide jumped onto the gold table's logo for a moment)."""
    POCKETS = (100, 80, 800, 400)
    LOGO = (400, 230, 200, 100)

    def run_tracker(self, second, later=1.0, second_shape=(600, 1000, 3)):
        from tracking import ShotTracker
        calls = []

        def full(frame, table=None):
            calls.append(table)
            if table is not None:
                return detector.Detection(table=tuple(table), table_source="held")
            if len(calls) == 1:
                return detector.Detection(table=self.POCKETS, table_source="pockets")
            return detector.Detection(table=second, table_source="cloth")
        tracker = ShotTracker(full_detect=full)
        tracker.detect(np.zeros((600, 1000, 3), np.uint8), now=0.0)
        return tracker.detect(np.zeros(second_shape, np.uint8), now=later), calls

    def test_a_cloth_fit_inside_is_not_taken(self):
        found, calls = self.run_tracker(self.LOGO)
        self.assertEqual(found.table, self.POCKETS)
        self.assertEqual(found.table_source, "held")
        self.assertEqual(calls[-1], self.POCKETS)

    def test_other_cloth_fits_are_taken(self):
        for second, kwargs in (((50, 40, 900, 450), {}),            # larger: the table moved
                               ((110, 85, 780, 390), {}),            # nearly the same table
                               ((700, 300, 250, 125), {}),           # sticking out
                               (self.LOGO, {"later": 31.0}),         # held too long
                               (self.LOGO, {"second_shape": (700, 1000, 3)})):  # another area
            with self.subTest(second=second, **kwargs):
                found, _ = self.run_tracker(second, **kwargs)
                self.assertEqual(found.table, second)
                self.assertEqual(found.table_source, "cloth")


class GuideBorderTests(unittest.TestCase):
    def test_border_inside_the_cushion_is_not_the_edge(self):
        """The border drawn ~2% of the table inside a cushion (a table fitted
        too small once) must not hold the next fit there."""
        for cloth in CLOTHS:
            for seed in SEEDS:
                side = "right" if seed % 2 else "left"
                frame, truth = fg.render(scene_against_cushion(seed, cloth, side))
                x, y, w, h = truth.table
                short = w * .022
                drawn = (x, y, w - short, h) if side == "right" else (x + short, y, w - short, h)
                draw_border(frame, drawn)
                with self.subTest(cloth=cloth, seed=seed, side=side):
                    check_edges(self, detector.find_table_bounds(frame), truth.table, side)

    def test_lit_pockets_and_border_together(self):
        for seed in SEEDS:
            frame, truth = fg.render(scene_against_cushion(seed, "grey", "right"))
            holes = fg.pocket_holes(truth.table)
            for corner in (2, 5):
                light_pocket(frame, *holes[corner])
            x, y, w, h = truth.table
            draw_border(frame, (x, y, w * .973, h))
            with self.subTest(seed=seed):
                check_edges(self, detector.find_table_bounds(frame), truth.table, "right")

    def test_cushion_step_and_thin_line(self):
        # Outside (cushion) to inside (cloth).
        nose = np.array([65, 65, 67, 71, 82, 100, 125, 147, 138, 99, 52, 24, 18, 21, 22, 22, 23], float)
        line = np.array([44, 44, 45, 46, 44, 45, 72, 107, 75, 48, 47, 46, 44, 44, 43, 43, 42], float)
        self.assertTrue(detector._edge_is_step(nose, 8, 11))
        self.assertFalse(detector._edge_is_step(line, 7, 8))


class GuideAreaTests(unittest.TestCase):
    """The live app looks only at the guide's own area. Its middle is the
    cloth's bright centre, so the pocket-darkness limit comes out high, and
    dark navy rails joined the pockets: no pocket fit, and the cloth-colour
    fallback gave the wrong table on the real frame (no aim, no guide)."""

    def test_dark_rails_touching_the_pockets(self):
        for cloth in ("blue", "green", "red", "navy"):
            for seed in (0, 1):
                for value in (30, 38):
                    crop, truth = guide_area_with_navy_rails(seed, cloth, value)
                    with self.subTest(cloth=cloth, seed=seed, rails=value):
                        found = detector.table_from_pockets(crop)
                        self.assertIsNotNone(found)
                        self.assertLessEqual(error(found, truth), 2.0, f"{found} vs {truth}")


def check_corners(case, found, want, px=3):
    """``found`` (x, y, w, h) has its corners within ``px`` of ``want`` (x0, y0, x1, y1)."""
    case.assertIsNotNone(found)
    x, y, w, h = found
    for got, expected in zip((x, y, x + w, y + h), want):
        case.assertLessEqual(abs(got - expected), px, found)


class RealGuideAreaTests(unittest.TestCase):
    @unittest.skipUnless(REAL_BLUE_AREA.exists(), "real screenshot not present")
    def test_blue_table_with_navy_rails(self):
        """The frame the live app analysed when no guide was drawn."""
        frame = cv2.imread(str(REAL_BLUE_AREA))
        check_corners(self, detector.find_table_bounds(frame), (91, 91, 1606, 850))

    @unittest.skipUnless(REAL_GOLD.exists(), "real screenshot not present")
    def test_blue_table_with_gold_rails(self):
        """The guide's area cut from a whole screen of the gold-railed table."""
        screen = cv2.imread(str(REAL_GOLD))
        frame = np.ascontiguousarray(screen[289:1231, 431:2129])
        check_corners(self, detector.find_table_bounds(frame), (91, 91, 1607, 851))


@unittest.skipUnless(REAL_RINGED.exists(), "real screenshot not present")
class RealRingedPocketTests(unittest.TestCase):
    def test_gold_table_with_every_pocket_ringed(self):
        """Fitted from the pockets' cores, edges on the cushions' drops
        (measured: left 75, top 70, right 1257, bottom 664), not the logo."""
        found, source = detector.find_table(cv2.imread(str(REAL_RINGED)))
        self.assertEqual(source, "pockets")
        check_corners(self, found, (75, 70, 1257, 664), px=2)


@unittest.skipUnless(REAL_LIT.exists(), "real screenshot not present")
class RealLitPocketTests(unittest.TestCase):
    def test_real_frame_with_lit_pockets_and_drawn_border(self):
        """Both right corner pockets lit red, the cue ball and the 3 against the
        right cushion, the guide's border drawn at x=1473 (40 px short)."""
        frame = cv2.imread(str(REAL_LIT))
        found = detector.find_table_bounds(frame)
        self.assertIsNotNone(found)
        x, y, w, h = found
        for got, want in zip((x, y, x + w, y + h), (77, 267, 1511, 985)):
            self.assertLessEqual(abs(got - want), 3, found)


if __name__ == "__main__":
    unittest.main()
