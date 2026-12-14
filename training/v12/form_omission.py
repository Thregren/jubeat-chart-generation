"""Recompute four-key changes after omitting each entire three-chart suite."""

import argparse
import json
from collections import Counter, defaultdict

from core import SEED, SLOTS

from v12 import VERSION
from v12.form_study import distances, pairs, profile
from v12.study import grade_band


def measure(samples):
    """Keep the same grade strata, re-sorting both sides after every omission."""
    buckets = defaultdict(list)
    seen = defaultdict(set)
    for old, new, ref, _, _ in samples:
        slot = ref["slot"]
        key = slot, grade_band(float(ref["level"]))
        sid = ref["sid"]
        if slot in seen[sid]:
            raise ValueError("duplicate suite slot")
        seen[sid].add(slot)
        counts = tuple(profile(c) for c in (old, new, ref))
        buckets[key].append((sid, counts))
    if len(seen) < 2 or any(s != set(SLOTS) for s in seen.values()):
        raise ValueError("need at least two complete suites")
    counters = {"gap": Counter(), "error": Counter()}
    for skip in seen:
        totals = Counter()
        for bucket in buckets.values():
            retained = [counts for sid, counts in bucket if sid != skip]
            totals.update(distances(retained, "known"))
        for name, hist in counters.items():
            change = totals[name + "_before"] - totals[name + "_after"]
            hist[change] += 1
    return dict(
        suites=len(seen),
        retained_charts=(len(seen) - 1) * len(SLOTS),
        **{k: sorted(c.items()) for k, c in counters.items()},
    )


def study(seeds, candidates, source=pairs):
    return dict(
        version=VERSION,
        runs=[
            dict(track=t, seed=s, candidates=candidates, **measure(source(t, s, candidates)))
            for t in ("hold", "tap")
            for s in sorted(seeds)
        ],
    )


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, nargs="+", default=[SEED])
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    args = cli.parse_args()
    if min(args.seed) < 0 or len(set(args.seed)) != len(args.seed):
        cli.error("use distinct non-negative seeds")
    torch.set_num_threads(3)
    print(json.dumps(study(args.seed, args.candidates), indent=2, allow_nan=False))
