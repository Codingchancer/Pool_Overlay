"""Shot recommender, step 2: the game's top bar (``hud_reader``) and what it
lets the recommender show (``shot_finder.game_targets``)."""
import json
import os
import random
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import fake_game
import hud_reader
from fake_game import HudLook, draw_hud
from hud_reader import Hud, HudWatch, Row, describe, read_hud, strip_rect
from ball_identity import COLOURS
from shot_finder import ShotAdvisor, game_targets, recommend_allowed

ROOT = Path(__file__).resolve().parent.parent
LABELS = Path(__file__).resolve().parent / "hud_labels.json"

_FRAMES = {}


def _table_frame(width):
    """A synthetic table frame (cached per size) and its table rectangle."""
    if width not in _FRAMES:
        scene = fake_game.live_scene(3, width)
        _FRAMES[width] = (fake_game.render(scene)[0], scene.table)
    return _FRAMES[width]


def _read_strip(frame, table):
    """Read the bar as the app does: only the strip above the table."""
    x, y, w, h = strip_rect(table, frame.shape[1], frame.shape[0])
    return read_hud(frame[y:y + h, x:x + w], (table[0] - x, table[1] - y, table[2], table[3]))


def _random_look(rng):
    kind = rng.choice(["group", "group", "group", "eight", "open", "practice"])
    turn = rng.choice(["me", "them", None])
    if kind == "practice":
        return HudLook("practice", "me")
    if kind == "open":
        return HudLook("match", turn, (), (), timer=rng.uniform(.1, .95))
    solids = tuple(sorted(rng.sample(range(1, 8), rng.randint(1, 7))))
    stripes = tuple(sorted(rng.sample(range(9, 16), rng.randint(1, 7))))
    if kind == "eight":
        return HudLook("match", turn, (8,), rng.choice([solids, stripes, (8,)]), timer=rng.uniform(.1, .95))
    mine, theirs = (solids, stripes) if rng.random() < .5 else (stripes, solids)
    return HudLook("match", turn, mine, theirs, timer=rng.uniform(.1, .95))


class SyntheticBarTest(unittest.TestCase):
    """Bars drawn by ``fake_game.draw_hud`` with the game's layout, read back."""

    def assertReads(self, hud, look):
        self.assertEqual(hud.mode, look.mode)
        if look.mode == "practice":
            self.assertEqual(hud.turn, "me")
            return
        self.assertEqual(hud.turn, look.turn)
        self.assertIsNotNone(hud.mine)
        self.assertIsNotNone(hud.theirs)
        self.assertEqual(tuple(hud.mine.balls), look.mine)
        self.assertEqual(tuple(hud.theirs.balls), look.theirs)

    def test_random_bars_read_exactly_at_every_size(self):
        # Slots 6 (a 640-px phone screenshot) to 33 px round (a 4K mirror).
        for width in (700, 1300, 1836, 3400):
            frame, table = _table_frame(width)
            rng = random.Random(width)
            for _ in range(6):
                look = _random_look(rng)
                with self.subTest(width=width, look=look):
                    self.assertReads(_read_strip(draw_hud(frame, table, look), table), look)

    def test_strip_reads_as_the_whole_frame(self):
        frame, table = _table_frame(1300)
        look = HudLook("match", "them", (3, 5, 6), (9, 12))
        drawn = draw_hud(frame, table, look)
        self.assertEqual(read_hud(drawn, table), _read_strip(drawn, table))

    def test_groups_dimmed_row_and_eight(self):
        frame, table = _table_frame(1300)
        for look in (HudLook("match", "me", (9, 10, 12), (2, 3, 4, 5, 7)),
                     HudLook("match", "them", (1, 3, 7), (11, 13, 15)),
                     HudLook("match", "me", (8,), (6,)),
                     HudLook("match", "them", (), ())):
            with self.subTest(look=look):
                hud = _read_strip(draw_hud(frame, table, look), table)
                self.assertReads(hud, look)
        hud = _read_strip(draw_hud(frame, table, HudLook("match", "me", (8,), (6,))), table)
        self.assertEqual(hud.my_group, "eight")

    def test_no_timer_turn_from_the_names(self):
        frame, table = _table_frame(1300)
        for turn in ("me", "them"):
            look = HudLook("match", turn, (2, 4), (9,), timer=0.0)
            self.assertEqual(_read_strip(draw_hud(frame, table, look), table).turn, turn)

    def test_no_bar_reads_nothing(self):
        frame, table = _table_frame(1300)
        self.assertEqual(_read_strip(frame, table), Hud())
        self.assertEqual(read_hud(frame, None), Hud())

    def test_a_ball_hidden_under_something_leaves_its_row_unread(self):
        frame, table = _table_frame(1300)
        drawn = draw_hud(frame, table, HudLook("match", "me", (2, 4, 6), (9, 10)))
        x, y, w, _ = table
        sx = int(x + w / 2 - (hud_reader.SLOT_OUTER - hud_reader.SLOT_STEP) * w)
        sy = int(y - hud_reader.SLOT_Y * w)
        r = int(hud_reader.SLOT_RADIUS * w * 1.3)
        cv2.rectangle(drawn, (sx - r, sy - r), (sx + r, sy + r), (200, 200, 200), -1)  # a popup corner
        hud = _read_strip(drawn, table)
        self.assertIsNone(hud.mine)
        self.assertEqual(hud.theirs.balls, [9, 10])


class HudTest(unittest.TestCase):
    def _row(self, *balls, stripes=None):
        return Row(tuple(balls) + (None,) * (7 - len(balls)), stripes=stripes)

    def test_my_group(self):
        self.assertEqual(Hud("match", "me", self._row(), self._row()).my_group, "open")
        self.assertEqual(Hud("match", "me", self._row(1, 2, stripes=False), self._row(9, stripes=True)).my_group,
                         "solids")
        self.assertEqual(Hud("match", "me", self._row(8), self._row(9, stripes=True)).my_group, "eight")
        # My row empty beside their group: I have potted the 8 (the game is over).
        self.assertIsNone(Hud("match", "me", self._row(), self._row(9, stripes=True)).my_group)
        self.assertIsNone(Hud("match", "me", None, self._row()).my_group)
        self.assertIsNone(Hud("practice", "me").my_group)

    def test_describe(self):
        self.assertEqual(describe(None), "top bar not read")
        self.assertEqual(describe(Hud("practice", "me")), "practice")
        self.assertIn("their turn", describe(Hud("match", "them", self._row(), self._row())))
        self.assertIn("stripes 9 12", describe(Hud("match", "me", self._row(9, 12, stripes=True),
                                                    self._row(1, stripes=False))))


class HudWatchTest(unittest.TestCase):
    def _match(self, turn, mine, theirs):
        def row(balls):
            if balls is None:
                return None
            return Row(tuple(balls) + (None,) * (7 - len(balls)), stripes=bool(balls) and balls[0] > 8)
        return Hud("match", turn, row(mine), row(theirs))

    def _read(self, watch, hud, *times):
        return [watch.update(hud, t) for t in times]

    def test_parts_are_taken_when_read_twice(self):
        watch = HudWatch()
        watch.update(self._match("me", [1, 2], [9]), 0.0)
        self.assertIsNone(watch.current(0.0))
        watch.update(self._match("me", [1, 2], [9]), .5)
        self.assertEqual(watch.current(.5), self._match("me", [1, 2], [9]))

    def test_a_part_that_does_not_read_is_held_for_a_while(self):
        watch = HudWatch()
        self._read(watch, self._match("me", [1, 2], [9]), 0.0, .5)
        self._read(watch, self._match("me", None, [9]), 1.0, 1.5)       # the stick over my row
        self.assertEqual(watch.current(1.5).mine.balls, [1, 2])
        self.assertIsNone(watch.current(1.5 + HudWatch.HOLD_SECONDS + .1))

    def test_a_change_is_taken_when_read_twice(self):
        watch = HudWatch()
        self._read(watch, self._match("them", [1, 2], [9]), 0.0, .5)
        watch.update(self._match("me", [1, 2], [9]), 1.0)
        self.assertEqual(watch.current(1.0).turn, "them")
        watch.update(self._match("me", [1, 2], [9]), 1.5)
        self.assertEqual(watch.current(1.5).turn, "me")

    def test_a_misread_practice_bar_in_a_match_is_not_taken(self):
        watch = HudWatch()
        self._read(watch, self._match("me", [1, 2], [9]), 0.0, .5)
        watch.update(Hud("practice", "me"), 1.0)
        watch.update(self._match("me", [1, 2], [9]), 1.5)
        self.assertEqual(watch.current(1.5).mode, "match")
        self.assertEqual(watch.current(1.5).mine.balls, [1, 2])

    def test_new_game_is_noticed_after_a_group(self):
        watch = HudWatch()
        self.assertEqual(self._read(watch, self._match("me", [], []), 0.0, .5), [False, False])  # open: not new
        self.assertEqual(self._read(watch, self._match("me", [1, 2], [9]), 1.0, 1.5), [False, False])
        self.assertEqual(self._read(watch, self._match("me", [8], [9]), 2.0, 2.5), [False, False])
        self.assertEqual(self._read(watch, self._match("me", [], []), 3.0, 3.5, 4.0), [False, True, False])

    def test_a_long_gap_starts_afresh(self):
        watch = HudWatch()
        self._read(watch, self._match("me", [1, 2], [9]), 0.0, .5)
        # Read again only long after (both switches were off): no new game.
        self.assertEqual(self._read(watch, self._match("me", [], []), 100.0, 100.5), [False, False])
        self.assertEqual(watch.current(100.5).my_group, "open")

    def test_due(self):
        watch = HudWatch()
        self.assertTrue(watch.due(0.0))
        watch.asked(0.0)
        self.assertFalse(watch.due(HudWatch.READ_SECONDS / 2))
        self.assertTrue(watch.due(HudWatch.READ_SECONDS))


class GameTargetsTest(unittest.TestCase):
    BALLS = [(300.0, 300.0, 15.0, "ball"), (500.0, 300.0, 15.0, "ball"), (700.0, 400.0, 15.0, "ball")]
    EIGHT = (500.0, 300.0, 15.0)

    def _hud(self, turn, mine, theirs=(9,)):
        def row(balls):
            return Row(tuple(balls) + (None,) * (7 - len(balls)), stripes=bool(balls) and balls[0] > 8)
        return Hud("match", turn, row(mine), row(theirs))

    def test_practice_or_no_bar(self):
        self.assertEqual(game_targets(self.BALLS, self.EIGHT, Hud("practice", "me")), [0, 2])
        self.assertEqual(game_targets(self.BALLS, self.EIGHT, None), [0, 2])

    def test_only_on_my_turn(self):
        self.assertIsNone(game_targets(self.BALLS, self.EIGHT, self._hud("them", [], [])))
        self.assertIsNone(game_targets(self.BALLS, self.EIGHT, self._hud(None, [], [])))
        self.assertEqual(game_targets(self.BALLS, self.EIGHT, self._hud("me", [], [])), [0, 2])

    def test_with_a_group_only_my_balls(self):
        """A red solid at 300, the 8 at 500, a red stripe at 700."""
        def look(x, y, lab, white):
            return {"x": x, "y": y, "lab": list(lab), "white": white}
        looks = [look(300.0, 300.0, COLOURS[3], .05), look(500.0, 300.0, (2, 128, 128), .05),
                 look(700.0, 400.0, COLOURS[3], .5)]
        self.assertEqual(game_targets(self.BALLS, self.EIGHT, self._hud("me", [3], [11]), looks), [0])
        self.assertEqual(game_targets(self.BALLS, self.EIGHT, self._hud("me", [11], [3]), looks), [2])
        self.assertIsNone(game_targets(self.BALLS, self.EIGHT, self._hud("them", [3], [11]), looks))
        # Balls not told apart: nothing rather than the other player's balls.
        self.assertIsNone(game_targets(self.BALLS, self.EIGHT, self._hud("me", [3], [11])))
        unsure = [dict(f, white=.2) for f in looks]
        self.assertIsNone(game_targets(self.BALLS, self.EIGHT, self._hud("me", [3], [11]), unsure))

    def test_open_table_and_the_eight(self):
        self.assertEqual(game_targets(self.BALLS, self.EIGHT, self._hud("me", [], [])), [0, 2])
        self.assertEqual(game_targets(self.BALLS, self.EIGHT, self._hud("me", [8])), [1])
        self.assertIsNone(game_targets(self.BALLS, None, self._hud("me", [8])))      # the 8 not found
        self.assertIsNone(game_targets(self.BALLS, self.EIGHT, Hud("match", "me", None, None)))

    def test_the_switches(self):
        self.assertTrue(recommend_allowed(Hud("practice", "me"), True, False))
        self.assertFalse(recommend_allowed(Hud("practice", "me"), False, False))
        # A two-player game, or a bar not read: only with the game switch.
        self.assertFalse(recommend_allowed(Hud("match", "me"), True, False))
        self.assertTrue(recommend_allowed(Hud("match", "me"), False, True))
        self.assertFalse(recommend_allowed(None, True, False))
        self.assertTrue(recommend_allowed(None, True, True))

    @staticmethod
    def _detection(aim=True, moved=0.0):
        scene = fake_game.random_scene(5)
        frame, truth = fake_game.render(scene)
        r = truth.radius
        cue = (*truth.cue, r)
        balls = [(x, y, r, "ball") for x, y in truth.balls.values() if (x, y) != tuple(truth.cue)]
        balls[0] = (balls[0][0] + moved, *balls[0][1:])
        return SimpleNamespace(table=truth.table, cue=cue, balls=[(*cue, "cue")] + balls,
                               aim_segments=[((0, 0), (1, 1))] if aim else None,
                               ghost=None, target=None, eight=None)

    def test_advisor_shows_nothing_on_their_turn(self):
        detection = self._detection()
        advisor = ShotAdvisor()
        self.assertTrue(advisor.update(detection, Hud("practice", "me"), now=0.0))
        self.assertEqual(advisor.update(detection, self._hud("them", [], []), now=.1), [])
        self.assertTrue(advisor.update(detection, self._hud("me", [], []), now=.2))

    def test_without_an_aim_line_once_the_balls_stand_still(self):
        """Games where the pocket is called first show no aim line until it
        is: the shots show once the balls have stood still a moment (the
        bar's turn lags them stopping)."""
        still = self._detection(aim=False)
        advisor = ShotAdvisor()
        wait = ShotAdvisor.STILL_SECONDS
        self.assertEqual(advisor.update(still, None, now=10.0), [])
        self.assertEqual(advisor.update(still, None, now=10.0 + wait - .1), [])
        self.assertTrue(advisor.update(still, None, now=10.0 + wait))
        # A ball moved (40 px, 2.5 radii; detections of a still layout on the
        # stream differ by up to ~0.5 radii): the wait starts again.
        moved = self._detection(aim=False, moved=40.0)
        self.assertEqual(advisor.update(moved, None, now=12.0), [])
        self.assertTrue(advisor.update(moved, None, now=12.0 + wait))
        # With the aim line the balls are still: at once.
        self.assertTrue(ShotAdvisor().update(self._detection(aim=True), None, now=0.0))


@unittest.skipUnless(LABELS.exists(), "no labels")
class RealFramesTest(unittest.TestCase):
    """Real screenshots checked by eye (``tests/hud_labels.json``: the user's
    own mirror frames in ``outputs/bad`` and public ones in
    ``outputs/datasets``, never in git). A part may stay unread (the stick or
    a popup over it), but never read wrong."""

    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for label in json.loads(LABELS.read_text(encoding="utf-8")):
            path = ROOT / "outputs" / label["file"]
            if path.exists():
                cls.cases.append((label, cv2.imread(str(path))))
        if not cls.cases:
            raise unittest.SkipTest("real frames missing (outputs/ is not in git)")

    def test_nothing_reads_wrong(self):
        read = {"turn": 0, "rows": 0}
        asked = {"turn": 0, "rows": 0}
        for label, image in self.cases:
            hud = _read_strip(image, label["table"])
            with self.subTest(file=label["file"]):
                self.assertEqual(hud.mode, label["mode"])
                if label.get("turn") is not None:
                    asked["turn"] += 1
                    if hud.turn is not None:
                        read["turn"] += 1
                        self.assertEqual(hud.turn, label["turn"])
                for side in ("mine", "theirs"):
                    want, row = label.get(side), getattr(hud, side)
                    if want is None:
                        continue
                    asked["rows"] += 1
                    if row is None:
                        continue
                    read["rows"] += 1
                    if want == "empty":
                        self.assertEqual(row.balls, [])
                    elif want == "8":
                        self.assertEqual(row.group, "eight")
                    elif want in ("solids", "stripes"):
                        self.assertEqual(row.group, want)
                    else:
                        self.assertEqual(row.balls, [int(n) for n in want.split(",")])
        # All 80 frames present: the turn read on 76 of 76, rows on 116 of 118.
        self.assertGreaterEqual(read["turn"], asked["turn"] - 1)
        self.assertGreaterEqual(read["rows"], asked["rows"] * .95)

    def test_own_frames_read_whole(self):
        """The user's own mirror frames (the live resolution): every part
        labelled reads, none left unread."""
        own = [(label, image) for label, image in self.cases if label["file"].startswith("bad/")]
        if not own:
            self.skipTest("the user's own frames are missing")
        for label, image in own:
            hud = _read_strip(image, label["table"])
            with self.subTest(file=label["file"]):
                for part in ("turn", "mine", "theirs"):
                    if label.get(part) is not None:
                        self.assertIsNotNone(getattr(hud, part))


if __name__ == "__main__":
    unittest.main()
