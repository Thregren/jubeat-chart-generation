"""Song-level timing, amount and spread. Emit aggregates without individual charts."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from core import SEED, SLOTS, charts, require_run

from assessment import matches
from v11.cache import rows
from v12 import VERSION
from v12.study import measure

QUANTILES = (10, 25, 50, 75, 90)
MEASURES = (
    "groups",
    "holds",
    "mean_hold_ms",
    "during",
    "same_hand",
    "rapid_same_hand",
    "peak_inside_keys",
    "hold_pair",
    "mixed_head",
    "short_hold",
    "long_hold",
)


def sustained(notes):
    groups = defaultdict(list)
    for start, _, end, _ in notes:
        if end:
            groups[start].append(end)
    if not groups:
        raise ValueError("expected a hold chart")
    return groups


def alignment(generated, reference):
    """One-to-one long onset matches, then check the releases of those groups."""
    a, b = sustained(generated), sustained(reference)
    left, right = sorted(a), sorted(b)
    pairs = matches(left, right, 6)
    close = equal = 0
    for i, j in pairs:
        x, y = a[left[i]], b[right[j]]
        close += any(abs(p - q) <= 15 for p in x for q in y)
        equal += len(x) == len(y)
    return dict(
        matched=len(pairs),
        matching_end=close,
        matching_width=equal,
        onset_f1=2 * len(pairs) / (len(a) + len(b)),
        interval_f1=2 * close / (len(a) + len(b)),
    )


def correlation(x, y):
    """Spearman correlation with average ranks. A constant series has no rank order."""
    a, b = rankdata(x), rankdata(y)
    if not np.ptp(a) or not np.ptp(b):
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 5)


def spread(values):
    array = np.asarray(values, dtype=float)
    return dict(
        percentiles=np.percentile(array, QUANTILES).round(3).tolist(),
        zero=int(np.count_nonzero(array == 0)),
    )


def accompaniment(pairs):
    """Cross-tabulate zero-work charts by song, independent of hand assignment."""
    ours = [a["during"] for a, _, _ in pairs]
    theirs = [b["during"] for _, b, _ in pairs]
    table = dict(both_quiet=0, both_active=0, generated_only=0, official_only=0)
    for a, b in zip(ours, theirs, strict=True):
        if bool(a) == bool(b):
            table["both_active" if a else "both_quiet"] += 1
        else:
            table["generated_only" if a else "official_only"] += 1
    return dict(during_rank=correlation(ours, theirs), activity=table)


def summary(pairs):
    """Summarize fully paired (generated measurements, official measurements, timing) rows."""
    if not pairs:
        raise ValueError("no comparisons")
    result = {"charts": len(pairs), **accompaniment(pairs)}
    for index, key in enumerate(("generated", "official")):
        values = [row[index] for row in pairs]
        result[key] = {k: spread([r[k] for r in values]) for k in MEASURES}
    result["mae"] = {k: round(mean(abs(a[k] - b[k]) for a, b, _ in pairs), 5) for k in MEASURES}
    result["group_rank"] = correlation(
        [a["groups"] for a, _, _ in pairs], [b["groups"] for _, b, _ in pairs]
    )
    result["timing"] = {
        k: sum(r[k] for _, _, r in pairs) for k in ("matched", "matching_end", "matching_width")
    }
    result["timing"].update(
        {k: round(mean(r[k] for _, _, r in pairs), 5) for k in ("onset_f1", "interval_f1")}
    )
    return result


def summarize(generated, references):
    """Match by recording and slot before reducing measurements to public statistics."""
    if not generated or generated.keys() != references.keys():
        raise ValueError("missing chart pair")
    songs = defaultdict(dict)
    for key, chart in generated.items():
        recording, slot = key
        other = references[key]
        if not (
            slot in SLOTS
            and slot == chart["slot"] == other["slot"]
            and float(chart["level"]) == float(other["level"])
            and chart["track"] == other["track"] == "hold"
        ):
            raise ValueError("incompatible chart pair")
        songs[recording][slot] = (
            measure(chart),
            measure(other),
            alignment(chart["notes"], other["notes"]),
        )
    if any(set(r) != set(SLOTS) for r in songs.values()):
        raise ValueError("incomplete suite")
    result = {s: summary([r[s] for r in songs.values()]) for s in SLOTS}
    result["all"] = summary([r[s] for r in songs.values() for s in SLOTS])
    cross = {}
    for index, source in enumerate(("generated", "official")):
        counts = {s: [r[s][index]["groups"] for r in songs.values()] for s in SLOTS}
        cross[source] = {
            a + "_" + b: correlation(counts[a], counts[b]) for a, b in combinations(SLOTS, 2)
        }
    return dict(quantiles=list(QUANTILES), by_slot=result, suite_rank=cross)


def study(seed, candidates):
    import torch

    from v12.benchmark import predict

    torch.set_num_threads(3)
    valid = set(require_run()["valid_groups"])
    src = rows("hold", True)
    if not src or any(r["family"] not in valid for r in src):
        raise ValueError("expected development recordings")
    samples = {k: chart for k, (chart, _) in predict("hold", src, candidates, seed, match_levels=True)}
    refs = {(c["sid"], c["slot"]): c for c in charts() if c["track"] == "hold" and c["val"]}
    if len(samples) != 3 * len(src) or not samples.keys() <= refs.keys():
        raise ValueError("incomplete development comparison")
    return dict(
        version=VERSION,
        seed=seed,
        candidates=candidates,
        **summarize(samples, {k: refs[k] for k in samples}),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    args = cli.parse_args()
    if args.seed < 0:
        cli.error("use a non-negative seed")
    print(json.dumps(study(args.seed, args.candidates), indent=2, allow_nan=False))
