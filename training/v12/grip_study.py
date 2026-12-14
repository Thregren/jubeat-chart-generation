"""Measure the best two-plus-two span on each changed chord, independent of hand scoring."""

import argparse
import json
from collections import Counter

from core import SEED, SLOTS

from v12 import VERSION
from v12.form_study import diff, pairs
from v12.forms import accents


def squared(p, q):
    return (p % 4 - q % 4) ** 2 + (p // 4 - q // 4) ** 2


def span(keys):
    """Try all three pairings, without excluding any original stretch."""
    if len(set(keys)) != 4 or len(keys) != 4 or any(not 0 <= p < 16 for p in keys):
        raise ValueError("expected four distinct panels")
    a, b, c, d = keys
    return min(
        max(squared(a, b), squared(c, d)),
        max(squared(a, c), squared(b, d)),
        max(squared(a, d), squared(b, c)),
    )


def measure(samples):
    rows = {s: Counter() for s in SLOTS}
    gaps = {s: [] for s in SLOTS}
    numbers = Counter()
    basic = Counter()
    for old, new, _, plan, protected in samples:
        name = old["slot"]
        numbers[name] += 1
        changed, _ = diff(old, new, plan, protected)
        if not changed:
            continue
        simple = name == "BSC" or float(old["level"]) <= 5
        n = 0
        for a, b in zip(accents(old), accents(new), strict=True):
            if a.panels == b.panels:
                continue
            if a.tick != b.tick or not a.free or not b.free:
                raise ValueError("changed an occupied chord or its timing")
            x, y = span(a.panels), span(b.panels)
            if y > (1 if simple else 4):
                raise ValueError("unexpected spread")
            n += 1
            rows[name][x, y] += 1
            gaps[name].append(a.gap)
            basic[name] += int(simple)
        if n != changed:
            raise ValueError("missing panel changes")
    return {
        s: dict(
            charts=numbers[s],
            changed_chords=sum(rows[s].values()),
            basic_changes=basic[s],
            min_gap_ticks=min(gaps[s], default=None),
            spans=[dict(before=a, after=b, count=n) for (a, b), n in sorted(rows[s].items())],
        )
        for s in SLOTS
    }


def study(seed, candidates):
    return dict(
        version=VERSION,
        seed=seed,
        candidates=candidates,
        results={tr: measure(pairs(tr, seed, candidates)) for tr in ("hold", "tap")},
    )


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    args = cli.parse_args()
    if args.seed < 0:
        cli.error("expected a non-negative seed")
    torch.set_num_threads(3)
    print(json.dumps(study(args.seed, args.candidates), indent=2, allow_nan=False))
