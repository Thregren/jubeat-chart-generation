"""Joint release selection for held notes with a common attack in this song."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from v11.texture import space


def shared(plans):
    sets = [{(a, e) for a, ends in zip(p["times"], p["releases"]) for e in ends} for p in plans]
    if any(not s for s in sets):
        raise ValueError("empty hold set")
    result = {}
    for i, j in combinations(range(3), 2):
        a, b = sets[i], sets[j]
        result[f"{i}{j}"] = len(a & b) / len(a)
        result[f"f_{i}{j}"] = 2 * len(a & b) / (len(a) + len(b))
        x, y = ({t for t, e in g} for g in (a, b))
        result[f"head_{i}{j}"] = 2 * len(x & y) / (len(x) + len(y))
    return result


def align(plans, traces, bonus):
    if not bonus:
        return 0
    links = defaultdict(list)
    active = []
    for s, p in enumerate(plans):
        t = np.array(p["times"])
        k = np.array(p["counts"])
        r = p["releases"]
        for i, (a, ends) in enumerate(zip(t, r, strict=True)):
            if ends:
                links[int(a)].append((s, i))
        used = np.cumsum(list(map(len, r))) - np.searchsorted(
            sorted(e for ends in r for e in ends), t, side="right"
        )
        max_active = 2 if s == 0 else 3 if p["level"] < 9 else 5
        active.append((t, max_active - used, space(t, k, r)))
    changed = 0
    for a, indices in sorted(links.items()):
        if len(indices) < 2:
            continue
        old = [plans[s]["releases"][i][0] for s, i in indices]
        if len(set(old)) == 1:
            continue

        def score(new):
            return bonus * sum(new[i] == new[j] for i, j in combinations(range(len(new)), 2))

        best = score(old)
        chosen = old
        for end in sorted(set(old)):
            edits = []
            for u, (s, i) in enumerate(indices):
                if old[u] == end:
                    continue
                t, room, budget = active[s]
                cost = traces[s][a].get(end)
                # The second slot may have snapped to a slightly different tick.
                if cost is None:
                    cost = min(
                        (
                            v + 0.075 * abs(b - end)
                            for b, v in traces[s][a].items()
                            if abs(b - end) <= 3
                        ),
                        default=None,
                    )
                if cost is None or cost > bonus * 2 or end >= plans[s]["end"]:
                    continue
                if end > old[u]:
                    n = len(plans[s]["releases"][i])
                    lo, split, hi = np.searchsorted(t, [old[u], max(old[u], a + 309), end])
                    if (room[lo:hi] < n).any() or (budget[split:hi] < n).any():
                        continue
                edits.append((u, max(0.0, cost)))
            for size in range(1, len(edits) + 1):
                for positions in combinations(edits, size):
                    new = old.copy()
                    for u, _ in positions:
                        new[u] = end
                    value = score(new) - sum(loss for u, loss in positions)
                    if value > best + 1e-5:
                        chosen, best = new, value
        for (s, i), b, e in zip(indices, old, chosen, strict=True):
            if b == e:
                continue
            t, room, budget = active[s]
            n = len(plans[s]["releases"][i])
            lo, hi = sorted([b, e])
            delta = n if e < b else -n
            p, q, r = np.searchsorted(t, [lo, max(lo, a + 309), hi])
            room[p:r] += delta
            budget[q:r] += delta
            plans[s]["releases"][i] = [int(e)] * n
            changed += 1
    return changed
