"""Independent event-level checks for releases, arrows, repeats and feasibility."""

from bisect import bisect_right
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from assessment import score_time


def compare_intervals(c, plan, tolerance=15):
    ref = np.asarray(sorted({(a, e) for a, _, e, _ in c["notes"] if e}))
    gen = np.asarray(sorted({(a, e) for a, ends in zip(plan["times"], plan["releases"]) for e in ends}))
    if not len(ref) or not len(gen):
        raise ValueError("missing hold")
    dist = np.max(np.abs(ref[:, None, :] - gen[None, :, :]), axis=-1)
    ok = dist <= tolerance
    i, j = linear_sum_assignment(ok, maximize=True)
    return dict(
        complete=2 * int(ok[i, j].sum()) / (len(ref) + len(gen)),
        release=score_time(np.unique(ref[:, 1]), np.unique(gen[:, 1]), tolerance),
        sustain=score_time(np.unique(ref[:, 0]), np.unique(gen[:, 0]), tolerance),
    )


def interval_stats(plan):
    t = np.asarray(plan["times"])
    n = np.asarray(plan["counts"])
    rel = plan["releases"]
    idx = np.flatnonzero(list(map(bool, rel)))
    held = np.array([len(rel[i]) for i in idx])
    ii = np.repeat(idx, held)
    start = t[ii]
    ends = np.array([e for z in rel for e in z])
    if not len(ends):
        raise ValueError("no long notes")
    ins = np.searchsorted(t, ends)
    d = np.minimum(ends - t[ins - 1], np.where(ins < len(t), t[ins.clip(max=len(t) - 1)] - ends, 10**7))
    inside = ins - ii - 1
    mid = np.r_[0, np.cumsum((n >= 2).astype(int))]
    return dict(
        exact=float((d == 0).mean()),
        near50=float((d <= 15).mean()),
        near10=float((d <= 3).mean()),
        rest=float((inside == 0).mean()),
        busy=float((inside >= 4).mean()),
        chord_during=float((mid[ins] - mid[ii + 1] > 0).mean()),
        mixed=float((held < n[idx]).mean()),
        multiple=float((held > 1).mean()),
        seconds=float(np.mean(ends - start) / 300),
        short=float(((ends - start) <= 90).mean()),
        long=float(((ends - start) >= 450).mean()),
        long_heads=len(ii),
        long_times=len(idx),
    )


def arrow_stats(notes):
    by_time = defaultdict(set)
    held = defaultdict(list)
    pressed = defaultdict(list)
    for a, p, e, q in notes:
        by_time[a].add(p)
        pressed[p].append(a)
        if e:
            held[a].append((p, e, q))
    ts = sorted(by_time)
    active = {}
    tips = {}
    results = dict(
        holds=0,
        same_start=0,
        shared=0,
        occupied=0,
        tip_reuse=0,
        near_tip=0,
        parallel=0,
        opposite=0,
        multitail=0,
        occupied_end=0,
        crowded=0,
        tip_blocked=0,
    )
    for t in ts:
        for p in [p for p, v in active.items() if v <= t]:
            del active[p]
            del tips[p]
        if set(active) & by_time[t]:
            raise ValueError("busy panel")
        results["crowded"] += int(len(active) + len(by_time[t]) >= 5)
        if t not in held:
            continue
        heads = held[t]
        dirs = []
        used = set()
        for p, e, q in heads:
            results["holds"] += 1
            results["same_start"] += int(q in by_time[t])
            results["occupied"] += int(q in active)
            results["shared"] += int(q in used)
            results["tip_blocked"] += int(q in by_time[t] or q in active or q in used)
            results["occupied_end"] += int(e in by_time and p in by_time[e])
            pts = pressed[q]
            j = bisect_right(pts, t)
            if j < len(pts) and pts[j] < e:
                results["tip_reuse"] += 1
                results["near_tip"] += int(pts[j] - t < 150)
            used.add(q)
            dirs.append((q % 4 - p % 4, q // 4 - p // 4))
        if len(heads) > 1:
            results["multitail"] += 1
            results["parallel"] += int(len(set(dirs)) == 1)
            results["opposite"] += int(any((-x, -y) in dirs for x, y in dirs))
        for p, e, q in heads:
            active[p] = e
            tips[p] = q
    return results


def mean_dict(seq):
    return {k: float(np.mean([x[k] for x in seq])) for k in seq[0]}


def stats_holds(refs, plans):
    res = []
    for c, p in zip(refs, plans, strict=True):
        res.append(dict(**compare_intervals(c, p), **interval_stats(p)))
    return mean_dict(res)
