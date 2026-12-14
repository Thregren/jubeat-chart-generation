"""Three styles of accompaniment for the same immutable rhythm and releases."""

import numpy as np

from phrase_control import feasible as base_feasible


def feasible(plan, counts):
    """Keep the optional hand budget through copies, replies and accents."""
    if "hand_room" not in plan:
        return base_feasible(plan, counts)
    if not plan.get("requested") and any(counts[i] != 2 for i in plan.get("paired_accents", ())):
        return False
    if "chord_limits" in plan and any(
        np.count_nonzero(counts >= size) > quota for size, quota in plan["chord_limits"].items()
    ):
        return False
    if np.any(counts > plan["hand_room"]) or any(
        len(row) > n for row, n in zip(plan["releases"], counts, strict=True)
    ):
        return False
    return capacity(plan, counts).min() >= 0


def capacity(plan, counts):
    times = np.asarray(plan["times"])
    extra = plan["release_grace"] + 1
    expiry = np.repeat(times + 309, counts)
    off = np.cumsum(counts) - counts
    for j, row in enumerate(plan["releases"]):
        for i, end in enumerate(row):
            k = off[j] + i
            expiry[k] = max(expiry[k], end + extra)
    return 16 - counts.cumsum() + np.searchsorted(np.sort(expiry), times, side="right")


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
    budget = (
        plan["accent_budgets"][variant - 1]
        if "accent_budgets" in plan
        else round(min(0.066 * len(t), 0.20 * int((k - 1).sum())))
    )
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
        removable = (h == 0) & (k == 2)
        if plan.get("paired_accents") and not plan.get("requested"):
            removable[plan["paired_accents"]] = False
        if "accent_space" in plan:
            # Preserve connected doubles as one rhythmic figure, even
            # if the requested reduction exceeds the isolated accents.
            chain = (np.diff(t) <= 95) & (k[:-1] >= 2) & (k[1:] >= 2)
            removable &= ~(np.r_[False, chain] | np.r_[chain, False])
        ix = np.flatnonzero(removable)
        changes = ix[np.argsort(strength[ix], kind="stable")[:budget]]
        k[changes] -= 1
        return
    ends = np.sort([u for rel in plan["releases"] for u in rel])
    held = h.cumsum() - np.searchsorted(ends, t, side="right")
    possible = (h == 0) & (k == 1) & (held <= 1)
    if "accent_space" in plan:
        possible &= plan["accent_space"]
    if plan["slot"] == "BSC":
        possible &= held == 0
    if "hand_room" in plan:
        possible &= k < plan["hand_room"]
        slack = capacity(plan, k)
    else:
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
