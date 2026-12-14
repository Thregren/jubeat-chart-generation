"""Measure sustained musical figures on the final panels, independent of the planner."""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise

from core import SEED, SLOTS, charts, require_run

from compound import holds
from rules import Chart
from v11.ergonomics import vector
from v11.quality import arrow_stats
from v12 import VERSION

CHAINS = ("hold_alternate", "hold_line")


def observe(chart):
    """Each three-head window counts once, including windows inside longer figures."""
    c = Chart(chart)
    c.sustains()
    holds(c)
    hits = sorted(set(c.events))
    tags = Counter(key for key, *_ in hits)
    stats = Counter(charts=1)
    by_time = defaultdict(list)
    for a, p, e, q in c.long:
        by_time[a].append((p, e, q))
    starts = sorted(by_time)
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
