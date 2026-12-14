"""Grade- and slot-specific reference ranges. Only aggregate statistics are shipped."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

TABLE = Path(__file__).with_name("hold_curves.json")
KNOTS = {
    "BSC": (2, 3, 4, 5, 6, 7),
    "ADV": (5, 6, 7, 8, 9, 9.5, 10.5),
    "EXT": (7, 8, 9, 9.3, 9.6, 9.8, 10, 10.3, 10.6, 10.9),
}


@lru_cache(maxsize=1)
def table():
    return json.loads(TABLE.read_text())


@lru_cache(maxsize=512)
def curve(slot, level):
    """Interpolate in the original numeric grades, including decimal ratings."""
    levels = KNOTS[slot]
    values = table()["values"][slot]
    right = int(np.clip(np.searchsorted(levels, level), 1, len(levels) - 1))
    left = right - 1
    alpha = float(np.clip((level - levels[left]) / (levels[right] - levels[left]), 0, 1))
    point = {
        k: a + (b - a) * alpha
        for k, a, b in zip(table()["keys"], values[left], values[right], strict=True)
    }
    # A manual EXT 3 should not inherit the burden of EXT 7. Blend into
    # the same grade of the next slot down outside the observed range.
    if level < levels[0] and slot != "BSC":
        lower = curve("ADV" if slot == "EXT" else "BSC", level)
        fraction = min(1.0, levels[0] - level)
        return {k: v + fraction * (lower[k] - v) for k, v in point.items()}
    return point


def release_policy(slot, level):
    """Spend a long note on a phrase or a rest according to expected work per hold."""
    from v11.planning import RELEASE_POLICY

    goal = curve(slot, level)
    density = min(1.0, goal["during_ratio"] / 1.55)
    quiet = max(0.0, 1.0 - 1.30 * density)
    # A long rest and a hold over a run are different kinds of duration.
    # Boost the former without making every dense head carry a long tail.
    sparse = min(1.0, max(0.0, (0.68 - density) / 0.44))
    # Keep the acoustic model's within-song dynamics. A stronger gap bias
    # makes quiet notes more likely to become holds in beginner arrangements.
    # Upper BSC grades have room for a little accompaniment under the
    # sustained finger. The step between ADV 7 and 8 is spread over two
    # grades so that manual ratings near the boundary remain continuous.
    basic = float(np.clip(level - 3, 0, 1)) if slot == "BSC" else 0.0
    middle = float(np.clip(level - 7.5, -1, 0.5)) if slot == "ADV" else 0.0
    return dict(
        RELEASE_POLICY,
        space=1.65 - 0.40 * density - 0.21 * basic - 0.26 * middle,
        crush_cost=2.30
        - density
        + 1.5 * sparse * (1.0 - quiet)
        - 0.28 * quiet
        - 0.65 * basic
        - 0.43 * middle,
        tail_boost=1.35 + 0.35 * sparse + 0.001 * max(0, goal["mean_ms"] - 900) - 0.30 * basic,
        mixed_bias=-1.36 + 1.19 * min(1.0, goal["mixed_ratio"] / 0.22),
        blend=0.44,
        budget_shift=1.05 + 0.05 * (basic + middle),
        sync_cost=0.75,
    )
