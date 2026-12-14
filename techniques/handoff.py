"""Estimate the benefit of transferring a hold across a whole connected phrase.

This is a sensitivity check for review. It does not infer the performer's actual hands.
"""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache

from rules import diameter

# These are explicit heuristics, not anthropometric measurements.
HANDOFF_COST = 6
MIN_CHANGE_GAP = 30
RELEASE_SNAP = 2


@lru_cache(None)
def options(panels, holds, limit):
    """Compress all tap allocations that give the same ownership of held keys."""
    best = {}
    if len(panels) > 10:
        return ()
    for partition in range(1 << len(panels)):
        left = tuple(p for j, p in enumerate(panels) if (partition >> j) & 1)
        right = tuple(p for j, p in enumerate(panels) if not (partition >> j) & 1)
        d1, d2 = diameter(left), diameter(right)
        if max(d1, d2) > limit:
            continue
        cross = sum(p % 4 >= 2 for p in left) + sum(p % 4 < 2 for p in right)
        cost = 3 * cross + d1 + d2
        own = sum(1 << p for p in left) & holds
        best[own] = min(best.get(own, cost), cost)
    return tuple(sorted(best.items()))


def phrases(c):
    """At a relay boundary, include the old and new contacts in the posture test only."""
    starts = defaultdict(list)
    ends = defaultdict(list)
    for a, p, b, _ in c.long:
        starts[a].append((p, (a, p, b)))
        j = bisect_left(c.ts, b)
        stop = b
        if j < len(c.ts) and c.ts[j] - b <= RELEASE_SNAP and p not in c.ps[j]:
            stop = c.ts[j]
        ends[stop].append(p)
    active = {}
    seq = []
    for t in sorted(set(c.ts) | set(ends)):
        if any(p in active for p, _ in starts.get(t, ())):
            # A release and a new head on the very same panel cannot be disambiguated.
            # Exclude this connected component from cost comparisons.
            seq.append(None)
        active.update(starts.get(t, ()))
        if not active:
            continue
        panels = tuple(sorted(set(c.frames.get(t, ())) | set(active)))
        seq.append((t, panels, dict(active)))
        for p in ends.get(t, ()):
            if active[p][0] != t:
                active.pop(p)
        if not active:
            if len(seq) > 1 and None not in seq:
                yield seq
            seq = []


def compare(seq, limit, penalty=HANDOFF_COST):
    """Track fixed and switchable optima, and both the union and intersection of optimal switch locations."""
    base = {0: 0}
    loose = {0: (0, frozenset(), frozenset())}
    previous = 0
    last = 0
    for t, panels, owners in seq:
        current = sum(1 << p for p in owners)
        shared = current & previous
        fixed = {}
        free = {}
        for mask, cost in options(panels, current, limit):
            values = [v + cost for prior, v in base.items() if not ((mask ^ prior) & shared)]
            if values:
                fixed[mask] = min(values)
            best = None
            for prior, (v, common, possible) in loose.items():
                diff = (mask ^ prior) & shared
                if diff and t - last < MIN_CHANGE_GAP:
                    continue
                score = v + cost + diff.bit_count() * penalty
                if best is not None and score > best[0]:
                    continue
                added = frozenset(node for p, node in owners.items() if diff >> p & 1)
                if best is None or score < best[0]:
                    best = (score, common | added, possible | added)
                else:
                    best = (score, best[1] & (common | added), best[2] | possible | added)
            if best is not None:
                free[mask] = best
        if not fixed or not free:
            return None
        base, loose = fixed, free
        previous = current
        last = t
    fixed_cost = min(base.values())
    free_cost = min(x[0] for x in loose.values())
    agreed = frozenset.intersection(
        *(used for cost, used, _ in loose.values() if cost == free_cost)
    )
    possible = frozenset.union(*(used for cost, _, used in loose.values() if cost == free_cost))
    return fixed_cost, free_cost, agreed, possible


def detect(c):
    for seq in phrases(c):
        strict = compare(seq, 5)
        if not strict or strict[0] <= strict[1] or not strict[3]:
            continue
        wide = compare(seq, 8)
        if not wide or wide[0] <= wide[1]:
            continue
        for a, p, b in sorted(strict[3] & wide[3]):
            label = "swap_path" if (a, p, b) in (strict[2] & wide[2]) else "swap_option"
            c.hit(
                label,
                a,
                b,
                f"{p + 1} 号 · 全段固定 / 可换手代价　跨度²≤5 为 {strict[0]} / {strict[1]}，≤8 为 {wide[0]} / {wide[1]}",
            )
