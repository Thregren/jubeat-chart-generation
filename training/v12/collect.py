"""Rebuild aggregate hold preferences on the fitting songs. Never used at inference."""

from collections import Counter, defaultdict

import numpy as np

from core import charts, require_run, save

from compound import holds
from rules import Chart
from v12.curve import KNOTS, TABLE
from v12.hands import audit
from v12.intensity import SYNC, load


def sample(chart):
    """One row per chart. Normalize totals but leave local peaks and durations alone."""
    notes = chart["notes"]
    faults, poses = audit(notes)
    if faults:
        raise ValueError("reference hand statistics need a complete assignment")
    stats = load(notes, poses)
    c = Chart(chart)
    c.sustains()
    holds(c)
    tags = Counter(key for key, *_ in set(c.events))
    t = np.asarray(c.ts)
    a, _, e, _ = np.asarray(c.long).T
    work = np.searchsorted(t, e - SYNC) - np.searchsorted(t, a, side="right")
    duration = max(t[-1], e.max()) - t[0]
    unit = 36000 / max(300, duration)
    starts = len(set(a))
    return dict(
        level=float(chart["level"]),
        mean_ms=stats["mean_hold_ms"],
        peak=int(work.max()),
        peak_keys=stats["peak_inside_keys"],
        peak_side=stats["peak_same_side"],
        groups=unit * starts,
        during=unit * stats["during"],
        side=unit * stats["same_side"],
        hand=unit * stats["same_hand"],
        rapid=unit * stats["rapid_same_hand"],
        both=unit * stats["both_sides"],
        release=unit * stats["release_side"],
        chord=unit * stats["chord_during"],
        linked=unit * stats["linked_doubles"],
        relay=unit * tags["relay"],
        overlap=unit * tags["overlap"],
        mixed=unit * tags["mixed_head"],
        line=int(bool(tags["hold_line"])),
        slide=int(bool(tags["hold_slide"])),
        alternate=int(bool(tags["hold_alternate"])),
        opposite=int(bool(tags["hold_opposite"])),
    )


def quantile(x, w, q):
    order = np.argsort(x, kind="stable")
    weights = w[order]
    return np.interp(q, weights.cumsum() - weights * 0.5, x[order])


def aggregate(samples, grade):
    """Continuous local estimates, with a wider bandwidth for sparse boundary levels."""
    data = {key: np.asarray([s[key] for s in samples]) for key in samples[0]}
    distance = np.abs(data["level"] - grade)
    width = max(0.31 if grade >= 9 else 0.64, np.sort(distance)[min(16, len(samples) - 1)] * 0.74)
    w = np.exp(-0.5 * (distance / width) ** 2)
    w /= w.sum()
    values = {}
    for key in ("peak", "peak_keys", "peak_side", "rapid", "both"):
        values[key] = quantile(data[key], w, 0.8)
    for key in ("mean_ms", "during", "release"):
        values[key] = quantile(data[key], w, 0.5)
    for key, divisor in (
        ("side", "during"),
        ("hand", "during"),
        ("chord", "during"),
        ("linked", "chord"),
        ("mixed", "groups"),
        ("relay", "groups"),
        ("overlap", "groups"),
        ("during", "groups"),
    ):
        values[key + "_ratio"] = (w @ data[key]) / max(1e-6, w @ data[divisor])
    for key in ("line", "slide", "alternate", "opposite"):
        values[key] = w @ data[key]
    return [round(float(v), 5) for v in values.values()], list(values)


def collect():
    split = require_run()
    accepted = set(split["fit_groups"]) - set(split["valid_groups"])
    seen = set()
    slots = defaultdict(list)
    for chart in charts():
        if chart["track"] != "hold" or chart["val"] or chart["sha"] in seen:
            continue
        if chart["group"] not in accepted:
            raise ValueError("expected a fitting song")
        seen.add(chart["sha"])
        slots[chart["slot"]].append(sample(chart))
    table = {}
    for slot, knots in KNOTS.items():
        table[slot] = []
        for grade in knots:
            row, keys = aggregate(slots[slot], grade)
            table[slot].append(row)
    return dict(counts={s: len(v) for s, v in slots.items()}, keys=keys, values=table)


if __name__ == "__main__":
    data = collect()
    save(TABLE, data)
    print(data["counts"])
