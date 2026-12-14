"""Musical release choices for sustained voices entering at different times."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import log2

from v12 import GRACE
from v12.intensity import SYNC


def coordinate(start, ends, scores, busy):
    """Prefer a common cutoff or a clear handoff over a brief accidental overlap."""
    chosen = int(ends[scores.argmax()])
    ranks = scores.copy()
    for a, b, _ in busy:
        if b <= start or chosen <= a:
            # Never lengthen a cleanly separated pair just to make a chord.
            continue
        overlap = ends > max(start, a)
        together = abs(ends - b) <= SYNC
        if start > a:
            # A previous voice will already be sustained at this attack.
            ranks += 2.6 * together
        else:
            # This is the earlier head. It can also release by the next one.
            ranks -= 2.3 * (overlap & ~together)
        short = (ends <= max(start, a) + 60) | (b <= max(start, a) + 60)
        ranks -= 1.2 * (overlap & short)
    return ranks


def cutoff(t, a, b, left, right, starts, period, scores_a, scores_b):
    """Find an endpoint supported by both voices, without adding hand load."""
    first, last = sorted((left, right))
    if first <= b or last - first <= SYNC or left not in scores_a or right not in scores_b:
        return None
    choices = []
    for e in scores_a.keys() & scores_b.keys():
        if e - b < min(85, 0.58 * period) or e > last:
            continue
        if (left in starts and e != left) or (right in starts and e != right):
            continue
        if e > first:
            # Extending the shorter voice is fine only in a rest. Test
            # actual contact, the playback grace and the 10 ms music window.
            if (
                bisect_left(t, e) > bisect_left(t, first)
                or bisect_right(t, e + GRACE) > bisect_right(t, first + GRACE)
                or bisect_left(t, e - SYNC) > bisect_left(t, first - SYNC)
            ):
                continue
        removed = bisect_left(t, last - SYNC) - bisect_left(t, e - SYNC)
        change_a = abs(log2((e - a) / (left - a)))
        change_b = abs(log2((e - b) / (right - b)))
        if removed > 2 or max(change_a, change_b) > 1.4:
            continue
        loss = max(0, scores_a[e] - scores_a[left]) + max(0, scores_b[e] - scores_b[right])
        cost = loss + 0.45 * (change_a + change_b) + 0.42 * removed - 0.24 * (e in (left, right))
        if cost <= 3.2:
            choices.append((cost, e))
    return min(choices, default=None)


def resolve(plan, traces):
    """After hand balancing, let disjoint staggered pairs finish together."""
    if not traces:
        return plan
    times, rows = plan["times"], plan["releases"]
    ids = [i for i, row in enumerate(rows) if row]
    starts = {times[i] for i in ids}
    proposals = []
    for i, j in pairwise(ids):
        a, b = times[i], times[j]
        left, right = rows[i][0], rows[j][0]
        if left <= b:
            continue
        candidate = cutoff(
            times,
            a,
            b,
            left,
            right,
            starts,
            plan["grid"]["period"],
            traces.get(a, {}),
            traces.get(b, {}),
        )
        if candidate:
            proposals.append((*candidate, i, j))
    adjusted = rows.copy()
    claimed = set()
    for _, e, i, j in sorted(proposals):
        if i in claimed or j in claimed:
            continue
        adjusted[i], adjusted[j] = [e] * len(rows[i]), [e] * len(rows[j])
        claimed.update((i, j))
    return dict(plan, releases=adjusted, shared_cutoffs=len(claimed) // 2)
