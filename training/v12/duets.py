"""Short chord phrases played while the other part is sustained."""

from bisect import bisect_left

import numpy as np

from v11.texture import capacity
from v12 import COOLDOWN, GRACE, SYNC
from v12.curve import curve

BEATS = np.array([0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0, 1.5])


def donor(start, times, beat, strength, sources):
    """Replace at most one weak isolated chord within the same eight beats."""
    distance = abs(times[sources] - times[start]) / beat
    gain = strength[start] - strength[sources] - 0.04 * distance
    allowed = np.flatnonzero((distance <= 8.1) & (gain > -0.70))
    if not len(allowed):
        return None
    return int(sources[allowed[gain[allowed].argmax()]]), int(start)


def phrases(t, eligible, offered, near, beat, strength, sources, longest):
    """Score complete short cells. An initial pair needs two real accents.

    A three- or four-step figure can borrow one accent. All its gaps must
    agree, including the gap at a borrowed position. Avoid very fast triples.
    """
    gaps = np.diff(t)
    for start in np.flatnonzero(eligible):
        for size in range(2, min(len(t) - start, longest) + 1):
            stop = start + size
            if not eligible[stop - 2]:
                break
            steps = gaps[start : stop - 1]
            if size > 2 and (np.ptp(steps) > 5 or steps.min() < 60):
                break
            missing = np.flatnonzero(~offered[start:stop])
            if len(missing) > 1:
                break
            move = None
            if len(missing):
                j = start + missing[0]
                if size == 2 or not len(sources) or strength[j] < -0.55:
                    continue
                move = donor(j, t, beat, strength, sources)
                if move is None:
                    continue
            score = (
                strength[start:stop].mean()
                + 0.72 * (size - 2)
                + 0.009 * min(105, near[start:stop].min())
                - 0.15 * bool(move)
            )
            yield -score, int(start), int(stop), move


def accompany(plan, room, moves):
    """Bound optional double density by both grade and actual musical accents.

    The caller commits recorded transfers only after a full cooldown check.
    All existing times and long-note intervals stay unchanged.
    """
    t = np.asarray(plan["times"])
    h = np.array(list(map(len, plan["releases"])))
    ends = np.sort([e for row in plan["releases"] for e in row])
    previous = h.cumsum() - h
    held = previous - np.searchsorted(ends, t + SYNC, side="right")
    contact = previous - np.searchsorted(ends, t - GRACE)
    busy = held > 0
    k = np.array(plan["counts"])
    room = np.array(room)
    slot, level = plan["slot"], plan["level"]
    expert = slot == "EXT" and level >= 9
    gap = np.diff(t)
    near = np.minimum(np.r_[10000, gap], np.r_[gap, 10000])
    valid = busy & (h == 0) & (room >= 2) & (near >= (36 if expert else 54))
    # Two held fingers can leave a free hand. Require a slower pulse and
    # leave that option to EXT. A releasing finger still consumes a contact.
    valid &= (contact == 1) | ((contact == 2) & (held == 2) & (near >= 60) & (slot == "EXT"))
    room[busy] = np.minimum(room[busy], np.maximum(h[busy], 1))
    offered = valid & (k >= 2)
    if not offered.any():
        return room.tolist(), []
    beat = plan["grid"]["period"]
    regular = (gap <= 135) & (abs(gap[:, None] / beat - BEATS).min(1) <= 0.05)
    adjacent = valid[:-1] & valid[1:] & regular
    natural = adjacent & offered[:-1] & offered[1:]
    accent = np.asarray(plan["accent"])
    z = (accent - accent.mean()) / max(0.45, accent.std())
    goal = curve(slot, level)
    target = busy.sum() * goal["chord_ratio"]
    # Some songs never have an answering chord, others spend several beats
    # on the same figure. Use the distribution of proposals to separate them.
    support = natural.sum()
    strong = offered.sum()
    cap = max(1, round(target * (2.75 if support else 1.30)))
    amount = target + 0.36 * (strong - 1.50 * target) + 1.85 * support - 1.25
    budget = min(cap, max(0, round(amount)))
    retry = "hold_intent" in plan
    if retry:
        # These counts have already been pruned on the original plan.
        budget = max(strong, budget)
    if not budget:
        return room.tolist(), []
    donors = []
    if not retry and moves is not None:
        pure = (h == 0) & (k == 2)
        isolated = ~(np.r_[False, pure[:-1]] | np.r_[pure[1:], False])
        donors = np.flatnonzero(pure & isolated & ~busy & (contact == 0))
    longest = min(4 if expert else 2, budget)
    pool = phrases(t, adjacent, offered, near, beat, z, donors, longest)
    kept, paired = [], []
    links = round(budget * goal["linked_ratio"])
    space = 135 if expert else 300
    for _, a, b, move in sorted(pool):
        if links <= 0 or len(kept) + b - a > budget:
            continue
        if any(t[a] - space <= t[j] <= t[b - 1] + space for j in kept):
            continue
        if move is not None:
            i, j = move
            if k[i] != 2 or k[j] != 1:
                continue
            k[i], k[j] = 1, 2
            if capacity(plan, k).min() < 0:
                k[i], k[j] = 2, 1
                continue
            moves.append(move)
        kept.extend(range(a, b))
        paired.extend(range(a, b))
        links -= b - a - 1
    fallback = np.flatnonzero(offered)
    for i in fallback[np.argsort(-accent[fallback], kind="stable")]:
        if len(kept) >= budget:
            break
        if all(abs(t[i] - t[j]) >= space for j in kept):
            kept.append(int(i))
    room[kept] = 2
    return room.tolist(), paired


# Bit flags for a compact two-tap chord, a repeated figure and a free-hand part.
DOUBLE = 1
LINKED = 2
ANSWER = 4
CONTINUE = 8


def cues(plan):
    """Identify actual tap phrases after any directed gestures and variations.

    A short response requires four or more taps, with no new hold and space
    to keep one of the eight panels on the open side available throughout.
    """
    t, r, k = plan["times"], plan["releases"], plan["counts"]
    out = np.zeros(len(t), np.int8)
    paired = set(plan.get("paired_accents", ()))
    seen = False
    for i, row in enumerate(r):
        if not row:
            continue
        stop = bisect_left(t, min(row) - SYNC)
        indices = range(i + 1, stop)
        if not indices:
            continue
        for j in indices:
            if not r[j] and k[j] == 2:
                out[j] |= DOUBLE
        if len(row) != 1 or any(r[j] for j in indices):
            continue
        size = sum(k[i + 1 : stop])
        if not 4 <= size <= 11:
            continue
        if any(sum(k[max(i + 1, bisect_left(t, t[j] - COOLDOWN + 1)) : j + 1]) > 7 for j in indices):
            continue
        if paired.intersection(indices) or (size <= 6 and not seen):
            out[i + 1 : stop] |= ANSWER
            seen = True
    for j in paired:
        if out[j] & DOUBLE:
            out[j] |= LINKED
            if j - 1 in paired and out[j - 1] & DOUBLE and t[j] - t[j - 1] <= 135:
                out[j] |= CONTINUE
    return out
