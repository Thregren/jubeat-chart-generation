"""Three styles of accompaniment for the same immutable rhythm and releases."""

import numpy as np


def space(t, k, releases, cooldown=309):
    # Each existing head occupies its panel for the larger of its cooldown
    # and its hold duration. Check capacity across the entire added interval.
    expiries = np.sort(
        [
            max(t[i] + cooldown, e)
            for i, ends in enumerate(releases)
            for e in [*ends, *([0] * (int(k[i]) - len(ends)))]
        ]
    )
    live = np.cumsum(k) - np.searchsorted(expiries, t, side="right")
    if live.max() > 16:
        raise ValueError("invalid base plan")
    return 16 - live


def vary(plan, k, h):
    """The baseline, a lighter accompaniment and a more accented one.
    A hold, a time and its release are indivisible. No extra chord may
    occupy a fifth key counting ongoing holds in a new accent.
    """
    variant = plan.get("candidate", 0) % 3
    if not variant:
        return
    t = np.asarray(plan["times"])
    budget = round(min(0.066 * len(t), 0.20 * int((k - 1).sum())))
    if not budget:
        return
    seed = plan.get("noise_id", plan["id"])
    rng = np.random.default_rng([seed, plan.get("candidate", 0), 285])
    pulse = plan["grid"]
    first = pulse["bars"][0] if pulse["bars"] else pulse["phase"]
    phase = (t - first) / pulse["period"]
    strength = (
        np.asarray(plan["accent"])
        + 0.12 * plan["onset_confidence"]
        + 0.20 * np.cos(phase * 2 * np.pi)
        + 0.21 * rng.gumbel(size=len(t))
    )
    if variant == 1:
        ix = np.flatnonzero((h == 0) & (k == 2))
        changes = ix[np.argsort(strength[ix], kind="stable")[:budget]]
        k[changes] -= 1
        return
    ends = np.sort([u for rel in plan["releases"] for u in rel])
    held = h.cumsum() - np.searchsorted(ends, t, side="right")
    possible = (h == 0) & (k == 1) & (held <= 1)
    if plan["slot"] == "BSC":
        possible &= held == 0
    slack = space(t, k, plan["releases"])
    strength -= 0.7 * held + 0.25 * np.maximum(0, 5 - slack)
    ix = np.flatnonzero(possible)
    for i in ix[np.argsort(-strength[ix], kind="stable")]:
        j = np.searchsorted(t, t[i] + 309)
        if slack[i:j].min() <= 2:
            continue
        k[i] += 1
        slack[i:j] -= 1
        budget -= 1
        if not budget:
            break
