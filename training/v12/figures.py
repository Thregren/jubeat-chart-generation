"""Measure sustained musical figures on the final panels, independent of the planner."""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import groupby, pairwise

from core import SEED, SLOTS, charts, require_run

from compound import holds
from rules import Chart
from v11.ergonomics import vector
from v11.quality import arrow_stats
from v12 import VERSION
from v12.hands import DISTANCE, SIDE, audit
from v12.intensity import SYNC

CHAINS = ("hold_alternate", "hold_line")


def accompaniment(notes):
    """Measure consecutive pure two-tap chords while an earlier finger stays down.

    A held panel and its expiry identify an anchor. Time ties are a single
    group. Geometry is measured from panels, ownership from a continuous
    assignment. A new hold, single tap, or long pause ends the figure.
    """
    counts = Counter(
        pure_doubles=0,
        linked_doubles=0,
        double_runs=0,
        double_runs_three=0,
        double_runs_regular=0,
        linked_free=0,
        linked_both_work=0,
        linked_opposite=0,
        linked_compact=0,
        linked_uniform=0,
        linked_two_holds=0,
    )
    errors, path = audit(notes)
    if errors:
        raise ValueError("a continuous assignment is required to measure accompaniment")
    hands = {t: (left, right) for t, left, right, _ in path}
    active = set()
    last = None
    gaps = []

    def finish():
        if len(gaps) >= 2:
            counts["double_runs_three"] += 1
            counts["double_runs_regular"] += int(max(gaps) - min(gaps) <= 5)
        gaps.clear()

    for t, batch in groupby(sorted(notes), key=lambda n: n[0]):
        hits = list(batch)
        active = {(p, end) for p, end in active if end > t + SYNC}
        if not active or len(hits) != 2 or any(n[2] for n in hits):
            finish()
            last = None
            active.update((p, e) for _, p, e, _ in hits if e)
            continue
        counts["pure_doubles"] += 1
        p, q = hits[0][1], hits[1][1]
        size = DISTANCE[p][q]
        down = (1 << p) | (1 << q)
        held = sum(1 << key for key, _ in active)
        work = any(held & hand and down & hand for hand in hands[t])
        same = any(held & half and down & half for half in (SIDE, ~SIDE))
        if last is not None:
            prev, anchors, effort, side, span = last
            common = anchors & active
            if t - prev <= 135 and common:
                counts["linked_doubles"] += 1
                counts["double_runs"] += int(not gaps)
                counts["linked_free"] += int(not work and not effort)
                counts["linked_both_work"] += int(work and effort)
                counts["linked_opposite"] += int(not same and not side)
                counts["linked_compact"] += int(max(span, size) <= 2)
                # On a 4 x 4 grid, squared length distinguishes all shapes
                # up to translation, reflection and quarter turns.
                counts["linked_uniform"] += int(span == size)
                counts["linked_two_holds"] += int(len(common) >= 2)
                gaps.append(t - prev)
            else:
                finish()
        last = t, active, work, same, size
    finish()
    counts["linked_charts"] = int(counts["linked_doubles"] > 0)
    return counts


def sequences(c, starts, by_time, hits):
    """Distinguish the opportunity to play a figure from its actual geometry.

    The same three consecutive solo sustain starts can be played as a left /
    right exchange, a straight line or neither. Simultaneous taps are allowed.
    Use the local beat at the start of the window, just as compound.holds does.
    """
    kinds = ("solo", *CHAINS)
    taken = {key: {(a, b) for k, a, b, _ in hits if k == key} for key in CHAINS}
    counts = Counter(
        {
            key + suffix: 0
            for key in kinds
            for suffix in ("_half", "_tied", "_intervening", "_mixed", "_six")
        }
    )
    counts.update(solo=0, solo_regular=0, solo_continued=0)
    previous = -2
    for i, (a, b, d) in enumerate(zip(starts, starts[1:], starts[2:])):
        beat = c.beat(a)
        if d - a > 2.1 * beat or any(len(by_time[t]) != 1 for t in (a, b, d)):
            continue
        counts["solo"] += 1
        counts["solo_regular"] += int(abs((d - b) - (b - a)) <= 5)
        counts["solo_continued"] += int(previous + 1 == i)
        previous = i
        half = max(abs(b - a - beat / 2), abs(d - b - beat / 2)) <= 5
        tied = all(abs(by_time[t][0][1] - end) <= SYNC for t, end in ((a, b), (b, d)))
        intervening = bisect_left(c.ts, d) - bisect_left(c.ts, a) > 2
        mixed = any(len(c.frames[t]) > 1 for t in (a, b, d))
        for key in kinds:
            if key == "solo" or (a, d) in taken[key]:
                counts[key + "_half"] += int(half)
                counts[key + "_tied"] += int(tied)
                counts[key + "_intervening"] += int(intervening)
                counts[key + "_mixed"] += int(mixed)
    counts["solo_charts"] = int(counts["solo"] > 0)
    counts["solo_six"] = int(counts["solo"] >= 6)
    for key in CHAINS:
        counts[key + "_six"] = int(len(taken[key]) >= 6)
    return counts


def observe(chart):
    """Each three-head window counts once, including windows inside longer figures."""
    c = Chart(chart)
    c.sustains()
    holds(c)
    hits = sorted(set(c.events))
    tags = Counter(key for key, *_ in hits)
    stats = Counter(charts=1)
    stats.update(accompaniment(chart["notes"]))
    by_time = defaultdict(list)
    for a, p, e, q in c.long:
        by_time[a].append((p, e, q))
    starts = sorted(by_time)
    stats.update(sequences(c, starts, by_time, hits))
    for key in (*CHAINS, "relay", "overlap", "nested", "two_sides", "arrow_parallel", "arrow_opposite"):
        stats[key] = tags[key]
        stats[key + "_charts"] = int(tags[key] > 0)
    for key in CHAINS:
        windows = [(a, b) for k, a, b, _ in hits if k == key]
        stats[key + "_regular"] = 0
        stats[key + "_continued"] = 0
        stats[key + "_uniform"] = 0
        previous = -2
        for a, b in windows:
            i = bisect_left(starts, a)
            mid = starts[i + 1]
            stats[key + "_regular"] += int(abs((mid - a) - (b - mid)) <= 5)
            stats[key + "_continued"] += int(i == previous + 1)
            previous = i
            directions = {vector(p, q) for t in (a, mid, b) for p, _, q in by_time[t]}
            stats[key + "_uniform"] += int(len(directions) == 1)
    stats["two_sides_work"] = sum(
        bisect_right(c.ts, a) < bisect_left(c.ts, b) for k, a, b, _ in hits if k == "two_sides"
    )
    stats["two_sides_short"] = sum(b - a <= 50 for k, a, b, _ in hits if k == "two_sides")
    for k in ("staggered", "shared_cutoff", "shared_cutoff_exact", "staggered_inside"):
        stats[k] = 0
    for (a, _, b, _), (t, _, e, _) in pairwise(c.long):
        if a < t < b:
            stats["staggered"] += 1
            stats["shared_cutoff"] += int(abs(b - e) <= 3)
            stats["shared_cutoff_exact"] += int(b == e)
            stats["staggered_inside"] += int(bisect_right(c.ts, t) < bisect_left(c.ts, min(b, e) - 3))
    for k in ("horizontal_pair", "horizontal_parallel", "corner_pair", "corner_opposite"):
        stats[k] = 0
    for row in by_time.values():
        if len(row) != 2:
            continue
        (p, _, q), (r, _, s) = row
        dx, dy = map(abs, vector(p, r))
        if dx == 1 and dy == 0:
            stats["horizontal_pair"] += 1
            stats["horizontal_parallel"] += int(vector(p, q) == vector(r, s))
        if dx == dy == 3:
            stats["corner_pair"] += 1
            stats["corner_opposite"] += int(vector(p, q) == vector(s, r))
    arrows = arrow_stats(chart["notes"])
    for k in ("tip_reuse", "near_tip", "tip_blocked"):
        stats[k] = arrows[k]
    return stats


def summarize(items):
    counts = {slot: Counter() for slot in (*SLOTS, "all")}
    for item in items:
        stats = observe(item)
        counts[item["slot"]].update(stats)
        counts["all"].update(stats)
    return {k: dict(v) for k, v in counts.items()}


def study(seed, candidates):
    import torch

    from v11.cache import rows
    from v12.benchmark import predict

    torch.set_num_threads(3)
    split = require_run()
    valid = set(split["valid_groups"])
    fit = set(split["fit_groups"]) - valid
    source = rows("hold", True)
    if not source or any(r["family"] not in valid for r in source):
        raise ValueError("expected development songs only")
    official, fitting = {}, {}
    for c in charts():
        if c["track"] != "hold":
            continue
        key = (c["sid"], c["slot"])
        selected, groups = (official, valid) if c["val"] else (fitting, fit)
        if key in selected or c["group"] not in groups:
            raise ValueError("incorrect reference split")
        selected[key] = c
    generated = dict(predict("hold", source, candidates, seed, match_levels=True))
    if generated.keys() != official.keys() or len(generated) != 3 * len(source):
        raise ValueError("incomplete suite comparison")
    for key, (c, _) in generated.items():
        if float(c["level"]) != float(official[key]["level"]):
            raise ValueError("expected matched levels")
    return dict(
        version=VERSION,
        seed=seed,
        candidates=candidates,
        fitting=summarize(fitting.values()),
        official=summarize(official.values()),
        generated=summarize(c for c, _ in generated.values()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    opts = cli.parse_args()
    if opts.seed < 0:
        cli.error("use a non-negative seed")
    print(json.dumps(study(opts.seed, opts.candidates), indent=2, allow_nan=False))
