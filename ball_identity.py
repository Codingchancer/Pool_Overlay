"""Which ball on the table is which number (shot recommender, step 3 start).

The game's top bar (``hud_reader``) lists the numbers still on the table:
each player's group. Every colour has one solid and one stripe (yellow 1 and
9, blue 2 and 10, red 3 and 11, purple 4 and 12, orange 5 and 13, green 6
and 14, maroon 7 and 15). So each ball found on the table is matched to one
of those numbers by its colour and how much white it shows: when both balls
of a colour are still there, the whiter one is the stripe. "White" is the
mean of its white share and the white share along its edge (a stripe's caps
reach the edge, a solid's badge hardly): in the public labelled screenshots
(640 px) the whiter of such a pair is the stripe in 98.4% and 96.7% of pairs
(white share alone 96.5% and 93.5%). An absolute "this much white" limit is
not usable: solids showing their badge and stripes turned band-on overlap
widely. A purple ball when the 4 is gone can only be the 12.

The matching is one assignment for the whole table (least total cost, one
ball per number; a ball may stay without a number, the stick or another ball
can hide one). A ball's number is **sure** when giving it any other costs at
least ``SURE_MARGIN`` more; only sure balls are used for recommendations.
Measured: the user's own two mirror frames (black and gold tables, 21 balls,
the bar's numbers): every ball right, the least sure at margin 3.7. Public
labelled screenshots (640 px, ball radius 5-9 px, every number allowed as
their bar is not read): sure in 52% and 63%, of those right in 95.2% and
99.5% (many of the first set's "wrong" balls are solids labelled stripes,
checked by eye). Synthetic tables: no sure ball wrong.

Pure numpy; the colours are measured with ``shot_recorder.ball_colour``.
A visual aid only: nothing here sends input to the game.
"""
from __future__ import annotations

import numpy as np

# Each colour's coloured part (OpenCV Lab, 0-255), measured on the user's own
# mirror frames (2026-12-11, black and gold tables).
COLOURS = {1: (195, 142, 202), 2: (114, 140, 80), 3: (128, 201, 179), 4: (69, 170, 80),
           5: (145, 175, 190), 6: (142, 94, 151), 7: (50, 158, 151)}
L_WEIGHT = .5          # lightness counts half (shading, the cloth's light)
COLOUR_SCALE = 15.0    # colour cost = (Lab distance / COLOUR_SCALE)^2 ...
COLOUR_CAP = 16.0      # ... at most this
STRIPE_WHITE = .2      # "white" where a ball is as likely a stripe as a solid
STRIPE_SCALE = .1      # one cost unit per this much white beyond it
MISSING_COST = 9.0     # a ball left without a number
SURE_MARGIN = 3.0      # any other number costs at least this much more


def looks_of(frame: np.ndarray, balls) -> list[dict]:
    """Colour and white of every ball but the cue ball: ``{"x", "y", "lab",
    "white"}`` (frame pixels; white: the mean of the white share and the
    white share along the edge)."""
    from shot_recorder import ball_colour
    out = []
    for x, y, r, kind in balls or []:
        if kind == "cue":
            continue
        look = ball_colour(frame, float(x), float(y), float(r))
        white = (float(look["white"]) + float(look.get("edge_white", look["white"]))) / 2
        out.append({"x": float(x), "y": float(y), "lab": [float(v) for v in look["lab"]], "white": white})
    return out


def number_cost(look: dict, number: int) -> float:
    """How badly ``look`` fits ball ``number`` (1-7, 9-15)."""
    base = number - 8 if number > 8 else number
    d = np.subtract(look["lab"], COLOURS[base]) * (L_WEIGHT, 1.0, 1.0)
    colour = min(float((d * d).sum()) / COLOUR_SCALE ** 2, COLOUR_CAP)
    lean = (look["white"] - STRIPE_WHITE) / STRIPE_SCALE
    return colour + (-lean if number > 8 else lean)


def _assign(cost) -> tuple[list[int], float]:
    """Least-cost assignment of each row to its own column (rows <= columns;
    columns may stay unused): the column of each row and the total.
    Hungarian method with potentials, on plain lists (numpy's per-element
    access made it ~10x slower)."""
    a = [[float(v) for v in row] for row in np.asarray(cost, dtype=float)]
    n, m = len(a), len(a[0]) if a else 0
    inf = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            row, ui = a[i0 - 1], u[i0]
            delta, j1 = inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - ui - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows = [0] * n
    for j in range(1, m + 1):
        if p[j]:
            rows[p[j] - 1] = j - 1
    return rows, sum(a[i][rows[i]] for i in range(n))


# The last few answers of ``identify`` (the same balls are asked about every
# frame while they stand still).
_answers: dict = {}


def identify(looks: list[dict], numbers, wanted=None) -> list[tuple[int | None, float]]:
    """Each look's number among ``numbers`` (those still on the table) and
    how sure (the extra cost of the best assignment giving it another number
    or none); ``(None, margin)`` for a ball left without a number. With
    ``wanted``, the sureness is worked out only for balls given one of those
    numbers (the others get NaN): it costs a whole assignment per ball."""
    numbers = sorted({int(n) for n in numbers if n != 8 and 1 <= n <= 15})
    if not looks:
        return []
    if not numbers:
        return [(None, float("inf"))] * len(looks)
    wanted = None if wanted is None else frozenset(wanted)
    key = (tuple((round(f["x"], 1), round(f["y"], 1), tuple(round(c, 1) for c in f["lab"]),
                  round(f["white"], 3)) for f in looks), tuple(numbers), wanted)
    if key in _answers:
        return list(_answers[key])
    nb, nn = len(looks), len(numbers)
    # Rows: balls. Columns: numbers, then one "no number" column per ball;
    # a number no ball takes costs nothing (its ball hidden or not found).
    cost = np.full((nb, nn + nb), MISSING_COST)
    cost[:, :nn] = [[number_cost(look, n) for n in numbers] for look in looks]
    rows, total = _assign(cost)
    out = []
    for i in range(nb):
        column = rows[i]
        number = numbers[column] if column < nn else None
        if wanted is not None and number not in wanted:
            out.append((number, float("nan")))
            continue
        trial = cost.copy()
        if column >= nn:          # left without a number: how sure is that?
            trial[i, nn:] = 1e6
        else:
            trial[i, column] = 1e6
        _, other = _assign(trial)
        out.append((number, other - total))
    if len(_answers) > 16:
        _answers.clear()
    _answers[key] = tuple(out)
    return out


def my_balls(balls, looks: list[dict] | None, hud) -> list[int] | None:
    """Indices of ``balls`` (x, y, r, ...) that are surely the player's own,
    from the top bar's rows (``hud_reader.Hud``); None when that cannot be
    told (no looks, a row not read)."""
    if looks is None or hud is None or hud.mine is None or hud.theirs is None:
        return None
    mine = set(hud.mine.balls) - {8}
    remaining = mine | (set(hud.theirs.balls) - {8})
    numbers = identify(looks, remaining, wanted=mine)
    out = []
    for i, ball in enumerate(balls):
        for look, (number, margin) in zip(looks, numbers):
            if np.hypot(look["x"] - ball[0], look["y"] - ball[1]) <= ball[2] * .5:
                if number in mine and margin >= SURE_MARGIN:
                    out.append(i)
                break
    return out
