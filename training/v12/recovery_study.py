"""Paired EXT release diagnostics. Emit aggregated counts only, with two timing windows."""

import argparse
import json
from collections import Counter

from core import SEED, charts, require_run

from rules import Chart
from v11.cache import rows
from v12 import VERSION
from v12.recovery import MAX_GROUPS, eligible, evidence, gestures


def measure(chart):
    notes = chart["notes"]
    result = evidence(notes)
    if result is None:
        raise ValueError("missing hand assignment")
    tags = Counter(k for k, *_ in Chart(chart).detect())
    return dict(
        **{
            k: result.musical[k]
            for k in (
                "during",
                "same_side",
                "same_hand",
                "rapid_same_hand",
                "release_side",
                "linked_doubles",
            )
        },
        rapid_charts=int(bool(result.rapid)),
        rapid_with_margin=len(result.through),
        charts_with_margin=int(bool(result.through)),
        hand_with_margin=result.contact["same_hand"],
        hold_alternate=tags["hold_alternate"],
        hold_line=tags["hold_line"],
        four_h=tags["four_h"],
        four_v=tags["four_v"],
        holds=tags["hold"],
        heads=len(notes),
    )


def edits(before, after):
    """Check every attack, panel, arrow, role, and grouped ending independently."""
    changes = {}
    heads = 0
    for x, y in zip(before["notes"], after["notes"], strict=True):
        t, p, e, tip = x
        u, q, new, arrow = y
        if (t, p, bool(e), tip) != (u, q, bool(new), arrow):
            raise ValueError("changed attack, role or panel")
        if e:
            if changes.setdefault((t, e), new) != new:
                raise ValueError("split a release")
            if not t < new <= e or (new - t) * 2 < e - t:
                raise ValueError("unexpected release change")
            heads += int(e != new)
    shifts = [e - new for (_, e), new in changes.items() if new != e]
    if len(shifts) > MAX_GROUPS or (shifts and gestures(before) - gestures(after)):
        raise ValueError("lost protected gesture or moved too many releases")
    return dict(
        changed_charts=int(bool(shifts)),
        changed_groups=len(shifts),
        changed_heads=heads,
        earlier_ticks=sum(shifts),
        largest_shift=max(shifts, default=0),
    )


def compare(previous, current, reference):
    if not current or current.keys() != previous.keys() or reference.keys() != current.keys():
        raise ValueError("expected paired EXT inputs")
    changes = Counter()
    samples = []
    for key, chart in current.items():
        before, official = previous[key], reference[key]
        if any(
            not eligible(c) or float(c["level"]) != float(chart["level"])
            for c in (before, chart, official)
        ):
            raise ValueError("incompatible charts")
        row = edits(before, chart)
        changes["largest_shift"] = max(changes["largest_shift"], row.pop("largest_shift"))
        changes.update(row)
        a = measure(before)
        b = measure(chart) if row["changed_charts"] else a
        if row["changed_charts"] and not evidence(chart["notes"]).improves(evidence(before["notes"])):
            raise ValueError("release did not improve both timing windows")
        samples.append((a, b, measure(official)))
    metrics = {}
    for k in samples[0][0]:
        a, b, z = ([r[i][k] for r in samples] for i in range(3))
        item = dict(before=sum(a), after=sum(b), official=sum(z))
        for name, data in (("before", a), ("after", b)):
            item["error_" + name] = sum(abs(x - y) for x, y in zip(data, z, strict=True))
            item["gap_" + name] = sum(abs(x - y) for x, y in zip(sorted(data), sorted(z), strict=True))
        metrics[k] = item
    return dict(charts=len(samples), **changes, metrics=metrics)


def study(seed, candidates, fitting=False):
    import torch

    from v12.benchmark import predict

    torch.set_num_threads(3)
    valid = set(require_run()["valid_groups"])
    source = [r for r in rows("hold", not fitting) if 10 <= r["levels"][2] < 10.5]
    if not source or any((r["family"] in valid) == fitting for r in source):
        raise ValueError("unexpected data split")
    snapshots = {}
    outputs = predict(
        "hold", source, candidates, seed, match_levels=True, before_recovery=snapshots, use_forms=False
    )
    current = {sid: c for (sid, slot), (c, _) in outputs if slot == "EXT"}
    previous = {sid: c for (sid, slot), c in snapshots.items() if slot == "EXT"}
    reference = {
        c["sid"]: c
        for c in charts()
        if c["track"] == "hold" and c["slot"] == "EXT" and c["sid"] in current
    }
    if len(current) != len(source):
        raise ValueError("missing EXT chart")
    return dict(
        version=VERSION,
        seed=seed,
        candidates=candidates,
        split="fit" if fitting else "dev",
        **compare(previous, current, reference),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--fitting", action="store_true")
    args = cli.parse_args()
    if args.seed < 0:
        cli.error("use a non-negative seed")
    print(json.dumps(study(args.seed, args.candidates, args.fitting), allow_nan=False, indent=2))
