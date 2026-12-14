"""Audit placement of every catalog tag around the final release adjustment."""

import argparse
import csv
import io
from collections import Counter, defaultdict

from core import SEED, SLOTS, charts, require_run

from rules import Chart
from taxonomy import TAGS
from v11.cache import rows
from v11.generate import CONTROLS
from v12.recovery import eligible
from v12.recovery_study import edits


def windows(chart):
    """Retain time and multiplicity. Detector detail strings are not identities."""
    hits = Counter((k, a, b) for k, a, b, _ in Chart(chart).detect())
    if any(k not in TAGS for k, _, _ in hits):
        raise ValueError("unknown tag")
    return hits


def counts(hits):
    result = Counter()
    for (tag, _, _), n in hits.items():
        result[tag] += n
    return result


def record_windows(values, old, new, ref, shifted):
    """Count placements per song before combining their errors and coverage."""
    a = windows(old)
    b = windows(new) if shifted else a
    x, y, z = counts(a), counts(b), counts(windows(ref))
    lost, added = counts(a - b), counts(b - a)
    for k in x.keys() | y.keys() | z.keys():
        values[k].update(
            before=x[k],
            after=y[k],
            official=z[k],
            covered_before=int(bool(x[k])),
            covered_after=int(bool(y[k])),
            covered_official=int(bool(z[k])),
            lost=lost[k],
            added=added[k],
            changed=int(bool(added[k] or lost[k])),
            error_before=abs(x[k] - z[k]),
            error_after=abs(y[k] - z[k]),
        )


def compare(before, after, official):
    """Compare within each chart before aggregating. A moved window counts on both sides."""
    if not after or before.keys() != after.keys() or after.keys() != official.keys():
        raise ValueError("missing paired chart")
    values = defaultdict(Counter)
    changes = heads = 0
    for key, new in after.items():
        old, ref = before[key], official[key]
        if any(
            c["track"] != "hold" or c["slot"] != key[1] or float(c["level"]) != float(new["level"])
            for c in (old, new, ref)
        ):
            raise ValueError("unpaired track, slot or level")
        if any(old.get(k) != new.get(k) for k in ("bars", "beats", "tempo", "end", "tick_hz")):
            raise ValueError("changed musical grid")
        shifted = edits(old, new)["changed_charts"]
        if shifted and not eligible(old):
            raise ValueError("changed outside the intended grade")
        changes += shifted
        heads += len(new["notes"])
        record_windows(values, old, new, ref, shifted)
    return dict(charts=len(after), edited=changes, heads=heads, tags=values)


def export(result, seed, candidates):
    out = io.StringIO()
    fields = (
        "before after official covered_before covered_after covered_official "
        "lost added changed error_before error_after"
    ).split()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        ["seed", "candidates", "charts", "edited", "heads", "tag", "name", "control", *fields]
    )
    for k, item in TAGS.items():
        values = result["tags"].get(k, Counter())
        writer.writerow(
            [
                seed,
                candidates,
                result["charts"],
                result["edited"],
                result["heads"],
                k,
                item["name"],
                int(k in CONTROLS),
                *(values[f] for f in fields),
            ]
        )
    return out.getvalue()


def study(seed, candidates):
    import torch

    from v12.benchmark import predict

    torch.set_num_threads(3)
    valid = set(require_run()["valid_groups"])
    source = rows("hold", True)
    if not source or any(r["family"] not in valid for r in source):
        raise ValueError("expected internal development recordings only")
    before = {}
    outputs = predict(
        "hold", source, candidates, seed, match_levels=True, before_recovery=before, use_forms=False
    )
    after = {k: c for k, (c, _) in outputs}
    expected = {(r["sid"], slot) for r in source for slot in SLOTS}
    if len(expected) != len(source) * len(SLOTS) or expected != after.keys():
        raise ValueError("missing difficulty")
    refs = {
        (c["sid"], c["slot"]): c
        for c in charts()
        if c["track"] == "hold" and c["val"] and (c["sid"], c["slot"]) in expected
    }
    return compare(before, after, refs)


def table(seeds, candidates):
    if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
        raise ValueError("expected distinct non-negative seeds")
    blocks = []
    for seed in seeds:
        block = export(study(seed, candidates), seed, candidates)
        blocks.append(block.partition("\n")[2] if blocks else block)
    return "".join(blocks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--seed", type=int, nargs="+", default=[SEED])
    args = cli.parse_args()
    if min(args.seed) < 0 or len(args.seed) != len(set(args.seed)):
        cli.error("use distinct non-negative seeds")
    print(table(args.seed, args.candidates), end="")
