"""Ball in hand: the game's glove holding the cue ball (``detector.find_glove``,
``Detection.in_hand``) and the spots shown for the cue ball then."""
import json
import math
import os
import unittest
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

import capture
import detector
import fake_game
from shot_finder import ShotAdvisor
from tracking import ShotTracker

APP = QApplication.instance() or QApplication([])

DATASETS = Path(__file__).resolve().parents[1] / "outputs" / "datasets"
LABELS = json.loads(Path(__file__).with_name("glove_labels.json").read_text(encoding="utf-8"))
# Synthetic layouts whose cue ball's glove covers no other ball. (Seed 4 is
# aimed straight down the glove's cuff: the glove, drawn over the game's
# lines as the real one is, hides so much of the aim line there that no aim
# is read; see the README's limits.)
SCENES = ((3, "blue"), (11, "green"), (5, "red"), (6, "navy"))


def _gloved(seed, cloth, glove=True):
    scene = replace(fake_game.random_scene(seed, "scatter", cloth), glove=glove)
    return fake_game.render(scene)


class SyntheticGloveTest(unittest.TestCase):
    def test_the_held_ball_is_the_cue_ball_and_the_glove_no_ball(self):
        for seed, cloth in SCENES:
            frame, truth = _gloved(seed, cloth)
            d = detector.detect(frame)
            self.assertIsNotNone(d.in_hand, cloth)
            self.assertLess(math.hypot(d.cue[0] - truth.cue[0], d.cue[1] - truth.cue[1]), .3 * truth.radius, cloth)
            self.assertEqual(len(d.balls), len(truth.balls) + 1, cloth)
            self.assertTrue(d.aim_segments, cloth)   # the game's aim line still shows

    def test_no_glove_no_ball_in_hand(self):
        for seed, cloth in SCENES:
            frame, _ = _gloved(seed, cloth, glove=False)
            self.assertIsNone(detector.detect(frame).in_hand, cloth)

    def test_spots_for_the_cue_ball_are_shown_at_once(self):
        frame, truth = _gloved(*SCENES[0])
        shots = ShotAdvisor().update(detector.detect(frame), None, now=0.0)
        self.assertTrue(shots)
        for shot in shots:
            self.assertIsNotNone(shot.place)
            # A spot the cue ball may take: on the table, clear of every ball.
            x0, y0, w, h = truth.table
            r = truth.radius
            self.assertTrue(x0 + r <= shot.place[0] <= x0 + w - r and y0 + r <= shot.place[1] <= y0 + h - r)
            for bx, by in truth.balls.values():
                self.assertGreaterEqual(math.hypot(shot.place[0] - bx, shot.place[1] - by), 2 * r - 1)

    def test_the_tracker_sees_the_glove_come_and_go_over_a_still_cue_ball(self):
        """The other player's foul: the glove appears over the cue ball where
        it stopped; too little changes inside the ball for the per-ball check."""
        plain, _ = _gloved(*SCENES[0], glove=False)
        gloved, _ = _gloved(*SCENES[0])
        tracker = ShotTracker()
        seen = []
        for frame in (plain, plain, gloved, gloved, plain):
            detection = tracker.detect(frame, now=1.0)
            seen.append((tracker.last_was_full, detection.in_hand is not None, "ball in hand" in detection.note))
        self.assertEqual(seen, [(True, False, False), (False, False, False), (True, True, True), (False, True, True),
                                (True, False, False)])

    def test_the_spots_drawn_come_out_of_the_capture_again(self):
        """detect -> draw the spots -> capture with the guide on screen ->
        remove the guide -> detect: the same ball in hand."""
        frame, _ = _gloved(*SCENES[1])
        detection = detector.detect(frame)
        detection.recommendations = ShotAdvisor().update(detection, None, now=0.0)
        self.assertTrue(detection.recommendations)
        h, w = frame.shape[:2]
        layer = capture.render_guide_layer(detection, w, h, adjusting=False, active=True)
        bare = capture.render_guide_layer(replace(detection, recommendations=None), w, h, adjusting=False, active=True)
        # The spots and their lines are drawn at the guide's alpha, never more.
        drawn = np.any(layer != bare, axis=2)
        self.assertTrue(drawn.any())
        self.assertTrue(np.all(layer[drawn, 3] <= np.maximum(capture.GUIDE_ALPHA, bare[drawn, 3])))
        cleaned = capture.remove_overlay(capture.composite_overlay(frame, layer), layer)
        self.assertLessEqual(int(np.abs(cleaned.astype(int) - frame).max()), 4)
        again = detector.detect(cleaned)
        self.assertIsNotNone(again.in_hand)
        self.assertLessEqual(math.hypot(again.cue[0] - detection.cue[0], again.cue[1] - detection.cue[1]), 1)


def _table_picture(path):
    """(picture of the table, its offset, the ball radius, scale) as the
    gloves were measured: frames under 1000 px wide doubled."""
    frame = cv2.imread(str(path))
    scale = 2.0 if frame.shape[1] < 1000 else 1.0
    if scale != 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    table, _ = detector.find_table(frame)
    if table is None:
        return None
    x, y, w, h = table
    return frame[y:y + h, x:x + w], (x, y), min(w, h) * detector.GLOVE_TABLE_RADIUS, scale


@unittest.skipUnless(DATASETS.exists(), "the public screenshots (outputs/datasets) are not here")
class PublicScreenshotsTest(unittest.TestCase):
    """Public screenshots checked by eye (``glove_labels.json``): 52 gloves
    (at the break and after fouls, on many cloths, some under a mouse cursor
    or fading) and the frames whose look came nearest to one."""

    def test_the_gloves_are_found(self):
        found, tried = 0, 0
        for rel, (gx, gy) in LABELS["gloves"].items():
            path = DATASETS / rel
            seen = _table_picture(path) if path.exists() else None
            if seen is None:
                continue
            picture, (x, y), radius, scale = seen
            tried += 1
            glove = detector.find_glove(picture, radius)
            found += glove is not None and math.hypot(glove[0] + x - gx * scale, glove[1] + y - gy * scale) <= radius
        if tried < 10:
            self.skipTest("too few of the labelled screenshots are here")
        # A fading glove (one of them) is not white enough to be found.
        self.assertGreaterEqual(found, tried - 2)

    def test_nothing_else_is_taken_for_a_glove(self):
        for rel in LABELS["none"]:
            path = DATASETS / rel
            seen = _table_picture(path) if path.exists() else None
            if seen is not None:
                self.assertIsNone(detector.find_glove(seen[0], seen[2]), rel)

    def test_the_held_ball_is_taken_at_the_break(self):
        """The public Final set's breaks: a rack ball was taken for the cue
        ball in 7 of 8 before."""
        breaks = [rel for rel in LABELS["gloves"] if rel.startswith("miniclip-final/") and "Screenshot_2024102" in rel]
        checked = 0
        for rel in breaks[:4]:
            path = DATASETS / rel
            if not path.exists():
                continue
            frame = cv2.imread(str(path))
            frame = cv2.resize(frame, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            d = detector.detect(frame)
            gx, gy = (v * 2.5 for v in LABELS["gloves"][rel])
            self.assertIsNotNone(d.in_hand, rel)
            self.assertLess(math.hypot(d.cue[0] - gx, d.cue[1] - gy), .6 * d.cue[2], rel)
            checked += 1
        if not checked:
            self.skipTest("the Final set's breaks are not here")


if __name__ == "__main__":
    unittest.main()
