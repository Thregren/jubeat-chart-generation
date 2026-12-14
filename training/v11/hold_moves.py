"""Optional long-note controls. Existing start and end times are immutable."""

from bisect import bisect_right
from collections import defaultdict
from itertools import product

import numpy as np

from assessment import playback_checks
from rules import Chart, even
from v11.ergonomics import AR, interior, vector
from v11.motifs import place_form
from v11.quality import arrow_stats

ARROW_CONTROLS = {"arrow_parallel", "arrow_opposite", "full_arrow"}
LONG_CONTROLS = ARROW_CONTROLS | {
    "hold_line",
    "hold_alternate",
    "hold_slide",
    "hold_opposite",
    "relay_lr",
    "two_sides",
}
SIDES = ([0, 1, 4, 5, 8, 9, 12, 13], [2, 3, 6, 7, 10, 11, 14, 15])


def opportunities(plan, key):
    """Enumerate time windows with an existing compatible solo hold structure."""
    t = plan["times"]
    ends = plan["releases"]
    counts = plan["counts"]
    h = [i for i, e in enumerate(ends) if e]
    solo = {i for i in h if len(ends[i]) == counts[i] == 1}
    if key in ("hold_line", "hold_alternate"):
        for a, b, c in zip(h, h[1:], h[2:]):
            if {a, b, c} <= solo and t[c] - t[a] <= 2.1 * plan["grid"]["period"]:
                yield (a, b, c)
    elif key in ("two_sides", "relay_lr"):
        for a, b in zip(h, h[1:]):
            if a in solo and b in solo:
                end = ends[a][0]
                if (key == "two_sides" and t[b] < end) or (key == "relay_lr" and t[b] == end):
                    yield (a, b)
    elif key in ("hold_slide", "hold_opposite"):
        for a in sorted(solo):
            j = int(np.searchsorted(t, ends[a][0]))
            if key == "hold_slide":
                for i in range(a + 1, j - 2):
                    gaps = (t[i + 1] - t[i], t[i + 2] - t[i + 1])
                    if (
                        max(gaps) <= 65
                        and even(gaps)
                        and counts[i : i + 3] == [1] * 3
                        and not any(ends[i : i + 3])
                    ):
                        yield (a, i, i + 1, i + 2)
            elif (
                4 <= j - a - 1 <= 7
                and not any(ends[a + 1 : j])
                and all(n == 1 for n in counts[a + 1 : j])
            ):
                yield tuple(range(a, j))


def shape(key, m, rng):
    sign = int(rng.integers(2))
    if key == "hold_line":
        if m == 4:
            step = 5 if rng.random() < 0.20 else 1
            return place_form(tuple(range(0, m * step, step)), rng, sequence=True)
        return place_form([(0, 1, 2), (0, 5, 10)][int(rng.random() < 0.20)], rng, sequence=True)
    if key in ("hold_alternate", "two_sides", "relay_lr"):
        if m > 4 and key == "hold_alternate":
            # A longer call and response still uses each panel at most once.
            a, b = (rng.permutation(SIDES[k]) for k in (sign, 1 - sign))
            return [int((a, b)[i % 2][i // 2]) for i in range(m)]
        a, b = rng.choice(SIDES[sign], 2, replace=False)
        if m == 4 and key == "hold_alternate":
            c, d = rng.choice(SIDES[1 - sign], 2, replace=False)
            return [int(a), int(c), int(b), int(d)]
        c = int(rng.choice(SIDES[1 - sign]))
        return [int(a), c, int(b)][:m]
    if key == "hold_slide":
        x = int(rng.choice([1, 0])) + 2 * (1 - sign)
        col = [x + 4 * y for y in range(int(rng.integers(2)), 4)][:3]
        if rng.integers(2):
            col.reverse()
        return [int(rng.choice(SIDES[sign])), *col]
    if key == "hold_opposite":
        first = int(rng.choice(SIDES[sign]))
        run = rng.permutation(SIDES[1 - sign])[: m - 1]
        return [first, *run.tolist()]
    raise ValueError(key)


def guide(plan, key, seed, *, frames=None, pattern=None):
    if key not in LONG_CONTROLS or plan["track"] != "hold":
        raise ValueError("long-note control expected")
    if key in ARROW_CONTROLS:
        return plan
    rng = np.random.default_rng([seed, plan.get("noise_id", plan["id"]), plan.get("candidate", 0), 907])
    first = np.r_[0, np.cumsum(plan["counts"])]
    occupied = set(plan["guide"])
    for move in plan["returns"] + plan["replies"]:
        a, b, m = move[:3]
        occupied.update(range(int(first[b]), int(first[b + m])))
    windows = opportunities(plan, key) if frames is None else (tuple(frames),)
    possible = [v for v in windows if all(first[i] not in occupied for i in v)]
    rng.shuffle(possible)
    mapping = dict(plan["guide"])
    for ix in possible:
        for _ in range(12 if pattern is None else 1):
            panels = shape(key, len(ix), rng) if pattern is None else pattern
            if len(panels) != len(set(panels)) or len(panels) != len(ix):
                raise ValueError("invalid long-note guide")
            # Check known motif reservations, including a sustained head
            # across taps that would have cleared the regular cooldown.
            conflict = False
            grace = max(0, plan.get("release_grace", 0))
            for i, p in zip(ix, panels, strict=True):
                t = plan["times"][i]
                end = max([t + 308, *(e + grace for e in plan["releases"][i])])
                for j, q in mapping.items():
                    if p != q:
                        continue
                    frame = bisect_right(first, j) - 1
                    a = plan["times"][frame]
                    if a <= end and max([a + 308, *(e + grace for e in plan["releases"][frame])]) >= t:
                        conflict = True
                        break
                if conflict:
                    break
            if not conflict:
                mapping.update({int(first[i]): p for i, p in zip(ix, panels, strict=True)})
                return dict(plan, guide=mapping, hold_hint=dict(tag=key, frames=list(ix)))
    return plan


def apply_arrow(row, key):
    """Change the fewest arrow directions needed at one compatible instant."""
    if key not in ARROW_CONTROLS:
        raise ValueError(key)
    c = row["chart"]
    if c["track"] != "hold":
        raise ValueError("requires a hold set")
    if any(k == key for k, a, b, d in Chart(c).detect()):
        return
    by = defaultdict(list)
    holds = defaultdict(list)
    presses = defaultdict(list)
    for i, (t, p, e, q) in enumerate(c["notes"]):
        by[t].append(p)
        presses[p].append(t)
        if e:
            holds[t].append(i)
    active = {}
    best = None
    for t, idx in holds.items():
        active = {p: e for p, e in active.items() if e > t}
        occupied = set(by[t]) | set(active)
        for i in idx:
            _, p, e, q = c["notes"][i]
            active[p] = e
        if len(idx) != (1 if key == "full_arrow" else 2):
            continue
        heads = [c["notes"][i] for i in idx]
        options = []
        for a, p, e, q0 in heads:
            choices = []
            for q in AR[p]:
                if q in occupied or interior(p, q) & occupied:
                    continue
                j = bisect_right(presses[q], a)
                if j < len(presses[q]) and presses[q][j] < e:
                    continue
                if key == "full_arrow" and max(map(abs, vector(p, q))) != 3:
                    continue
                choices.append(q)
            options.append(choices)
        for tips in product(*options):
            if len(set(tips)) != len(tips):
                continue
            vectors = [vector(r[1], q) for r, q in zip(heads, tips)]
            if key == "arrow_parallel" and vectors[0] != vectors[1]:
                continue
            if key == "arrow_opposite" and (
                vectors[0][0] + vectors[1][0],
                vectors[0][1] + vectors[1][1],
            ) != (0, 0):
                continue
            if any(interior(r[1], q) & set(tips) for r, q in zip(heads, tips)):
                continue
            n = sum(r[3] != q for r, q in zip(heads, tips))
            cost = (n, -min(r[2] - t for r in heads), t)
            if best is None or cost < best[0]:
                best = (cost, idx, tips)
    if best is None:
        return
    notes = [list(note) for note in c["notes"]]
    for i, q in zip(best[1], best[2], strict=True):
        notes[i][3] = q
    chart = dict(c, notes=notes)
    playback_checks(chart)
    checks = arrow_stats(notes)
    if checks["tip_blocked"] or checks["near_tip"] > row["checks"]["near_tip"]:
        raise ValueError("arrow obstruction")
    row["chart"] = chart
    row["checks"].update(checks)
    row["checks"]["directed_arrows"] = best[0][0]
