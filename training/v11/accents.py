"""Explicit accent and sweep controls. These never run in automatic mode."""

import numpy as np

from geometry import D4, SOURCE_STENCILS

# Two recognized silhouettes have no legal static assignment under our span limit.
# The five everyday stencils are already in the spontaneous vocabulary.
SHAPES = {
    k: pts
    for k, pts in SOURCE_STENCILS.items()
    if k not in {"x8", "diamond8", "diamond4", "plus5", "cross5", "t5", "l5"}
}
SHAPES.update(
    wide_l=(0, 2, 8),
    rect=(0, 2, 8, 10),
    diagline=(0, 5, 10),
    row4=(0, 1, 2, 3),
    col4=(0, 4, 8, 12),
)
MOVES = {
    "three_h": (3, 1, 65, "four_h"),
    "three_v": (3, 1, 65, "four_v"),
    "three_d": (3, 1, 65, "four_v"),
    "bend": (3, 1, 65, "four_h"),
    "roll3": (3, 1, 24, "four_h"),
    "rapid_four": (4, 1, 25, "four_h"),
    "missing_step": (3, 1, 120, "four_h"),
    "weave": (6, 1, 48, "weave4"),
    "parallel": (3, 2, 65, "double_four"),
    "opposed": (3, 2, 65, "double_four"),
    "sweep_corner": (8, 1, 65, "four_h"),
    "sweep16": (4, 4, 100, "double_four"),
}
EXPLICIT = {**{key: (1, len(pts), 300, "knight") for key, pts in SHAPES.items()}, **MOVES}


def restrict(key, t, window, ok, plan):
    """Check the 4x4 budget, concurrent holds and musical spacing before drawing."""
    m, count, _, _ = EXPLICIT[key]
    if key == "sweep_corner":
        # The row and column share exactly one panel, at the two ends.
        ok &= t[7:] - t[:-7] >= 309
    if key == "missing_step":
        a, b = np.diff(t)[:-1], np.diff(t)[1:]
        ok &= (np.minimum(a, b) <= 60) & (abs(np.maximum(a, b) - 2 * np.minimum(a, b)) <= 3)
    if count >= 5 or key == "sweep16":
        start = np.array(list(map(len, plan["releases"])))
        stops = sorted(e for r in plan["releases"] for e in r)
        active = np.cumsum(start) - np.searchsorted(stops, t, side="left")
        ok &= active[: len(ok)] == 0
        before = np.diff(np.r_[-10000, t])
        after = np.diff(np.r_[t, 10**9])
        if count >= 5:
            ok &= (window[:, 0] >= max(2, count - 4)) & (np.minimum(before, after) >= 72)
        else:
            # Each of the sixteen panels is used once. Require real accents
            # and room on either side of the four-chord phrase.
            ok &= (window.sum(1) >= 8) & (before[: len(ok)] >= 85) & (after[m - 1 :] >= 85)
    return ok


def draw_extra(key, rng, place, gaps=None):
    if key in SHAPES:
        return place(SHAPES[key], rng, orient=key not in ("row4", "col4"))
    cells = {
        "three_h": (0, 1, 2),
        "three_v": (0, 4, 8),
        "three_d": (0, 5, 10),
        "bend": (0, 1, 5),
        "roll3": (0, 5, 6),
        "rapid_four": (0, 1, 5, 4),
        "weave": (0, 4, 1, 5, 2, 6),
        "parallel": (0, 4, 1, 5, 2, 6),
        "opposed": (0, 6, 1, 5, 2, 4),
        "sweep_corner": (0, 1, 2, 3, 12, 8, 4, 0),
    }
    if key == "missing_step":
        cells[key] = (0, 2, 3) if gaps is not None and gaps[0] > gaps[1] else (0, 1, 3)
    if key == "sweep16":
        tr = D4[int(rng.choice([0, 1, 2, 3]))]
        return [p for j in rng.permutation(4) for p in sorted(tr[4 * j : 4 * j + 4])]
    seq = place(cells[key], rng, orient=key not in ("three_h", "three_v"), sequence=True)
    if key in ("parallel", "opposed"):
        return [p for j in range(0, len(seq), 2) for p in sorted(seq[j : j + 2])]
    return seq
