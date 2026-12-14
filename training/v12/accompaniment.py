"""Estimate whether this arrangement sustains a voice over other attacks."""

import numpy as np
from scipy.special import softmax

from v12 import SYNC
from v12.curve import curve


def potential(times, heads, tails, ends, valid, groups):
    """Expected interior attacks at the strongest eligible sustained heads.

    The duration distribution is conditional on a *legal* release. Count an
    attack close to that release as a handoff. Overlapping candidates can
    cover the same attack, so this quantity predicts activity, not a cap.
    """
    available = np.flatnonzero(valid.any(axis=1))
    if groups <= 0 or not len(available):
        return 0.0
    chosen = available[np.argsort(-heads[available], kind="stable")[:groups]]
    p = softmax(np.where(valid[chosen], tails[chosen], -np.inf), axis=1)
    stop = np.searchsorted(times, ends[chosen] - SYNC)
    attacks = np.maximum(0, stop - chosen[:, None] - 1)
    return float((attacks * p).sum())


def preference(slot, level, expected, seconds, groups, cost):
    """Tune the existing penalty for holding past the next attack.

    The unfiltered candidate rate is higher than the realized workload.
    Use separate centers for that rate and for attacks per candidate.
    Only BSC and ADV have frequent completely quiet arrangements in
    the fitting set. EXT keeps its original grade and voice policy.
    """
    if slot == "EXT" or level <= 3 or groups <= 0:
        return float(cost)
    if slot == "BSC":
        center, per_head = 11.0, 0.65
    else:
        center = 26.0 + 1.1 * (curve(slot, level)["during"] - 4.0)
        per_head = 1.18
    rate = expected * 120.0 / max(45.0, seconds)
    amount = np.log2((rate + 2) / (center + 2))
    texture = np.log2(max(0.01, expected / groups) / per_head)
    signal = np.clip((0.85 * amount + 0.15 * texture - 0.11) * 1.1, -1, 1)
    # A rest should stay quiet. Opening up dense material is more gradual
    # because the grade and hand solvers still have to place the new work.
    delta = (5.0 * max(-signal, 0) - 1.4 * max(signal, 0)) * min(1.0, level - 3)
    return float(max(0.25, cost + delta))
