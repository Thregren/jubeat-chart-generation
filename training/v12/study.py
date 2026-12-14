"""Within-grade comparisons on held-out development songs. Prints aggregates only."""

import argparse
import json
from collections import Counter, defaultdict
from statistics import mean, median

from core import SEED, SLOTS, charts, require_run

from rules import Chart
from v11.cache import rows
from v11.hold_moves import LONG_CONTROLS
from v11.motifs import CONTROLLED
from v12 import VERSION
from v12.hands import audit
from v12.intensity import load

LOAD = (
    "groups",
    "holds",
    "mean_hold_ms",
    "during",
    "same_side",
    "same_hand",
    "rapid_same_hand",
    "both_sides",
    "chord_during",
    "linked_doubles",
    "release_side",
    "peak_same_side",
    "peak_inside_keys",
)
GESTURES = (
    "hold_pair",
    "mixed_head",
    "hold_busy",
    "hold_chord",
    "hold_slide",
    "hold_opposite",
    "hold_alternate",
    "hold_line",
    "relay",
    "relay_lr",
    "two_sides",
    "arrow_parallel",
    "arrow_opposite",
    "full_arrow",
    "long_hold",
    "short_hold",
)


def grade_band(level):
    """Keep integer grades separate. Pool sparse 9.x and 10.x samples into half levels."""
    if level < 9:
        return str(int(level))
    start = int(level * 2) / 2
    return f"{start:.1f}–{start + 0.4:.1f}"


def measure(chart):
    """Apply the same hand solver and technique detectors to either side of a pair."""
    notes = chart["notes"]
    faults, path = audit(notes)
    if faults or not path:
        raise ValueError("incomplete hand assignment")
    observed = load(notes, path)
    tags = Counter(k for k, *_ in Chart(chart).detect())
    return {
        "level": float(chart["level"]),
        "slot": chart["slot"],
        "groups": len({t for t, _, e, _ in notes if e}),
        "holds": tags["hold"],
        **{k: observed[k] for k in LOAD[2:]},
        **{k: tags[k] for k in GESTURES},
        "variety": sum(tags[k] > 0 for k in CONTROLLED),
        "long_variety": sum(tags[k] > 0 for k in LONG_CONTROLS),
    }


def compare(pairs):
    """A one-dimensional Wasserstein gap within each slot and grade band.

    The two lists in each band have equal length. Pairing by rank keeps the
    spread of official charts relevant, without requiring matching positions
    or copying the composition of a particular song.
    """
    if not pairs:
        raise ValueError("expected at least one pair")
    buckets = defaultdict(list)
    for generated, original in pairs:
        if (generated["level"], generated["slot"]) != (original["level"], original["slot"]):
            raise ValueError("comparison requires the same slot and grade")
        buckets[original["slot"], grade_band(original["level"])].append((generated, original))
    metrics = (*LOAD, *GESTURES, "variety", "long_variety")
    names = ("generated", "official")

    def stats(items):
        counts = {"charts": len(items)}
        for i, name in enumerate(names):
            src = [p[i] for p in items]
            counts[name] = {
                "mean": {k: round(mean(r[k] for r in src), 5) for k in metrics},
                "median": {k: median(r[k] for r in src) for k in LOAD},
                "present": {k: sum(r[k] > 0 for r in src) for k in GESTURES},
            }
        return counts

    def band_order(key):
        slot, band = key
        return SLOTS.index(slot), float(band.split("–")[0])

    result = {}
    gaps = Counter()
    for slot, band in sorted(buckets, key=band_order):
        items = buckets[slot, band]
        row = stats(items)
        result[f"{slot} {band}"] = row
        row.update(gap={}, paired_mae={})
        for k in metrics:
            # Keep the original pairing before sorting. A distribution can
            # match perfectly while the hard passage goes to the wrong song.
            row["paired_mae"][k] = round(mean(abs(a[k] - b[k]) for a, b in items), 5)
            a, b = (sorted(p[i][k] for p in items) for i in range(2))
            total = sum(abs(x - y) for x, y in zip(a, b, strict=True))
            row["gap"][k] = round(total / len(items), 5)
            gaps[k] += total
    slots = {
        s: stats([p for p in pairs if p[0]["slot"] == s])
        for s in SLOTS
        if any(p[0]["slot"] == s for p in pairs)
    }
    return dict(
        overall=stats(pairs),
        slots=slots,
        bands=result,
        within_grade_gap={k: round(gaps[k] / len(pairs), 5) for k in metrics},
    )


def study(seed, candidates):
    import torch

    from v12.benchmark import predict

    torch.set_num_threads(3)
    valid = set(require_run()["valid_groups"])
    source = rows("hold", True)
    if not source or any(r["family"] not in valid for r in source):
        raise ValueError("expected internal development recordings only")
    outputs = dict(predict("hold", source, candidates, seed, match_levels=True))
    refs = {(c["sid"], c["slot"]): c for c in charts() if c["track"] == "hold" and c["val"]}
    if len(outputs) != 3 * len(source) or not outputs.keys() <= refs.keys():
        raise ValueError("missing reference or generated chart")
    pairs = [(measure(c), measure(refs[k])) for k, (c, _) in outputs.items()]
    return dict(version=VERSION, seed=seed, candidates=candidates, **compare(pairs))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--seed", type=int, default=SEED)
    args = cli.parse_args()
    if args.seed < 0:
        cli.error("use a non-negative seed")
    print(json.dumps(study(args.seed, args.candidates), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
