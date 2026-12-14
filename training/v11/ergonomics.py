"""Static contact repair and joint arrow assignment. No chart timing is edited."""

from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, groupby, product

import numpy as np

from core import SLOTS

from assessment import playback_checks
from rules import assign
from symbolic import ARROWS
from v11.quality import arrow_stats
from v11.style import styles

AR = tuple(tuple(int(x) for x in row) for row in ARROWS)


@lru_cache(None)
def large(contact):
    # A4 4x4 geometry, two hands, five contacts per hand. Use the exact
    # diagnostic implemented by the v0.2 detector, not a playability claim.
    return len(contact) > 2 and assign(contact)[3]


def contacts(notes):
    keep = {}
    metric = Counter(unresolved=0, reach=0, hold_reach=0, equal_release=0)
    for a, group in groupby(notes, key=lambda z: z[0]):
        new = {v[1]: v[2] for v in group}
        metric["equal_release"] += sum(keep.get(p) == a for p in new)
        keep = {p: e for p, e in keep.items() if e > a}
        if keep.keys() & new.keys():
            raise ValueError("hold occupied")
        keep.update({p: e for p, e in new.items() if e})
        together = tuple(sorted(keep.keys() | new.keys()))
        if len(together) > 1:
            _, wide, _, impossible = assign(together)
            metric["unresolved"] += int(impossible)
            metric["reach"] += int(wide)
            metric["hold_reach"] += int(wide and bool(keep))
    return metric


def move_cost(p, q):
    return (p % 4 - q % 4) ** 2 + (p // 4 - q // 4) ** 2


def fix_span(notes):
    """Change as few positions as possible, keeping the note count and times.
    Respect both already played panels and all future original reservations.
    """
    positions = defaultdict(list)
    for a, p, e, q in notes:
        positions[p].append(a)
    until = [-1] * 16
    held = {}
    adjusted = []
    edits = 0
    for tick, grp in groupby(notes, key=lambda z: z[0]):
        block = list(grp)
        held = {p: e for p, e in held.items() if e >= tick}
        old = {v[1] for v in block}
        current = {p for p, e in held.items() if e > tick}
        if (old & held.keys()) or large(tuple(sorted(old | current))):
            free = [p for p in range(16) if p not in old and until[p] <= tick]
            future = {}
            for p in free:
                i = bisect_right(positions[p], tick)
                future[p] = positions[p][i] if i < len(positions[p]) else 10**12
            free = [p for p in free if future[p] >= tick + 309]
            required = {i for i, v in enumerate(block) if v[1] in held}
            best = None
            for r in range(max(1, len(required)), min(4, len(free), len(block)) + 1):
                for ids in combinations(range(len(block)), r):
                    if not required.issubset(ids):
                        continue
                    stable = (old - {block[i][1] for i in ids}) | current
                    if large(tuple(sorted(stable))):
                        continue
                    for dest in combinations(free, r):
                        contact = tuple(sorted(stable | set(dest)))
                        if large(contact):
                            continue
                        # Assign the longest occupied interval first, keeping
                        # each candidate panel clear of all future original hits.
                        choices = list(dest)
                        remap = {}
                        score = 2 * int(assign(contact)[1])
                        for i in sorted(ids, key=lambda j: -block[j][2]):
                            p, e = block[i][1:3]
                            allowed = [a for a in choices if future[a] > e]
                            if not allowed:
                                break
                            q = min(allowed, key=lambda a: move_cost(p, a))
                            choices.remove(q)
                            remap[i] = q
                            score += move_cost(p, q) + 2 * (e > 0)
                        if len(remap) == r and (not best or score < best[0]):
                            best = (score, remap)
                if best:
                    break
            if best:
                for i, q in best[1].items():
                    a, p, e, v = block[i]
                    block[i] = [a, q, e, -1]
                    edits += 1
                block.sort()
        for a, p, e, v in block:
            if e:
                held[p] = e
            until[p] = max(tick + 309, e + 1)
        adjusted.extend(block)
    return adjusted, edits


def vector(p, q):
    return (q % 4 - p % 4, q // 4 - p // 4)


@lru_cache(None)
def interior(p, q):
    step = (1 if p // 4 == q // 4 else 4) * (1 if q > p else -1)
    return frozenset(range(p + step, q, step))


@lru_cache(None)
def angle_prior(slot):
    freq = np.array(styles()["arrows"][SLOTS.index(slot)], float)
    return np.log(freq / freq.sum(1, keepdims=True))


def assign_tips(notes, slot, *, pair_bias=None, full_span_cost=0.0):
    """Optimize a chord of arrows jointly, with all current and ongoing heads known."""
    pressed = defaultdict(list)
    for t, p, e, q in notes:
        pressed[p].append(t)
    freq = angle_prior(slot)
    active = {}
    output = []
    changes = 0
    for t, grp in groupby(notes, key=lambda z: z[0]):
        chord = list(grp)
        heads = [(p, e, q) for a, p, e, q in chord if e]
        if not heads:
            output.extend(chord)
            continue
        active = {p: r for p, r in active.items() if r[0] > t}
        unavailable = {p for a, p, e, q in chord} | set(active)
        drawn = {q for e, q in active.values()}
        tables = []
        for p, e, q0 in heads:
            opts = {}
            for q in AR[p]:
                if q in unavailable:
                    continue
                seq = pressed[q]
                i = bisect_right(seq, t)
                conflict = i < len(seq) and seq[i] < e
                cost = 1.15 * (q != q0) - 0.55 * freq[p, q]
                if full_span_cost and max(map(abs, vector(p, q))) == 3:
                    cost += full_span_cost
                cost += 3.1 * conflict + 2.0 * (conflict and seq[i] - t < 150)
                cost += 0.8 * (q in drawn) + 1.8 * len(interior(p, q) & unavailable)
                opts[q] = float(cost)
            tables.append(opts)
        together, opposed = 2.9, 2.4
        if pair_bias is not None and len(heads) == 2:
            together, opposed = pair_bias(heads[0][0], heads[1][0])
        best = None
        for tips in product(*tables):
            if len(tips) != len(set(tips)):
                continue
            cost = sum(table[q] for q, table in zip(tips, tables))
            if len(tips) > 1:
                vs = [vector(p, q) for (p, e, _), q in zip(heads, tips)]
                same = len(set(vs)) == 1
                opposite = any((-a, -b) in vs for a, b in vs)
                cost -= together * same + opposed * opposite
                cost += 1.5 * sum(bool(interior(p, q) & set(tips)) for (p, e, _), q in zip(heads, tips))
            if best is None or cost < best[0]:
                best = (cost, tips)
        if best is None:
            raise ValueError("no distinct clear arrow tips")
        dest = iter(best[1])
        for a, p, e, q in chord:
            if e:
                tip = next(dest)
                changes += int(tip != q)
                active[p] = (e, tip)
                output.append([a, p, e, tip])
            else:
                output.append([a, p, 0, -1])
    return output, changes


def finish(chart):
    notes, edits = fix_span(chart["notes"])
    before = contacts(notes)
    if before["unresolved"] or before["equal_release"]:
        from v11.exchange import exchange

        notes, changed = exchange(notes)
        edits += changed
    arrows = 0
    if chart["track"] == "hold":
        notes, arrows = assign_tips(notes, chart["slot"])
    new = dict(chart, notes=notes)
    playback_checks(new)
    stats = contacts(notes)
    stats.update(dict(panel_changes=edits, arrow_changes=arrows))
    if chart["track"] == "hold":
        a = arrow_stats(notes)
        if a["tip_blocked"]:
            raise ValueError("blocked tip after repair")
        stats.update(a)
    return new, dict(stats)
