"""Paired comparison of the selected route before and after four-key shaping."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from core import SEED, SLOTS, charts, require_run

from v11.cache import rows
from v12 import VERSION
from v12.forms import KINDS, REPLACEABLE, accents, budget, options, rates, refine_chords
from v12.hands import audit
from v12.intensity import load
from v12.repair import locks
from v12.study import grade_band
from v12.tag_study import export, record_windows

METRICS = (*KINDS, "other", "known")
STAGES = ("before", "after", "official")


def work(c):
    """Compare the actual anchored-hand instants in addition to aggregate totals."""
    faults, poses = audit(c["notes"])
    if faults or not poses:
        raise ValueError("missing hand route")
    instants = {}
    return load(c["notes"], poses, occupied_times=instants), instants


def diff(old, new, plan, protected):
    """Independently locate changed groups and verify the unchanged notes between them."""
    if any(old.get(k) != new.get(k) for k in ("bars", "beats", "tempo", "end", "tick_hz")):
        raise ValueError("changed musical grid")
    if old["notes"] == new["notes"]:
        return 0, 0
    if plan.get("requested") or len(old["notes"]) != len(new["notes"]):
        raise ValueError("directed chart or altered head count")
    for a, b in zip(old["notes"], new["notes"], strict=True):
        if a[0] != b[0] or a[2:] != b[2:] or (a[2] and a[1] != b[1]):
            raise ValueError("changed timing, anchor or arrow")
    free = [a for a in accents(old) if a.free]
    allowed = {(z.slot.tick, z.target) for z in options(old, plan, free, protected)}
    remaining = list(old["notes"])
    changed = moved = 0
    for a in accents(new):
        i = a.start
        prev = old["notes"][i : i + 4]
        now = new["notes"][i : i + 4]
        if now == prev:
            continue
        if (a.tick, a.panels) not in allowed or any(r != [a.tick, r[1], 0, -1] for r in now):
            raise ValueError("ineligible four-key chord")
        moved += len({r[1] for r in prev} - set(a.panels))
        changed += 1
        remaining[i : i + 4] = now
    if remaining != new["notes"] or changed > budget(len(free)):
        raise ValueError("unexpected change outside the four-key budget")
    if old["track"] == "hold" and work(old) != work(new):
        raise ValueError("changed sustained hand workload")
    return changed, moved


def profile(c):
    counts = Counter(a.kind for a in accents(c))
    counts["known"] = sum(counts[k] for k in KINDS)
    return counts


def distances(samples, kind):
    """Integer sums. Divide by chart count only after adding the grade bands."""
    result = {}
    target = [r[2][kind] for r in samples]
    for i, stage in enumerate(STAGES):
        values = [r[i][kind] for r in samples]
        result[stage] = sum(values)
        result["covered_" + stage] = sum(v > 0 for v in values)
        if stage != "official":
            result["error_" + stage] = sum(abs(x - y) for x, y in zip(values, target, strict=True))
            result["gap_" + stage] = sum(
                abs(x - y) for x, y in zip(sorted(values), sorted(target), strict=True)
            )
    return result


def summarize(groups):
    if not groups:
        raise ValueError("no charts")
    bands = {}
    total = Counter()
    shapes = {k: Counter() for k in METRICS}
    for name in sorted(groups):
        samples = groups[name]
        detail = Counter()
        for item in samples:
            detail.update(item[3])
        total.update(detail)
        measures = {k: distances(samples, k) for k in METRICS}
        for k, counts in measures.items():
            shapes[k].update(counts)
        bands[name] = dict(detail, shapes=measures)
    return dict(overall=dict(total, shapes=shapes), bands=bands)


def compare(track, samples):
    """Consume paired rows incrementally. Keep only counts, never song identifiers."""
    groups = defaultdict(list)
    tags = defaultdict(Counter)
    for old, new, ref, plan, protected in samples:
        if any(
            c["track"] != track or c["slot"] != ref["slot"] or float(c["level"]) != float(ref["level"])
            for c in (old, new, ref, plan)
        ):
            raise ValueError("unpaired track, slot or level")
        changed, moved = diff(old, new, plan, protected)
        record_windows(tags, old, new, ref, changed)
        a = profile(old)
        b = profile(new) if changed else a
        c = profile(ref)
        row = dict(
            charts=1,
            edited=int(changed > 0),
            heads=len(old["notes"]),
            fours=a["known"] + a["other"],
            reference_fours=c["known"] + c["other"],
            changed_chords=changed,
            moved_panels=moved,
        )
        name = ref["slot"] + "/" + grade_band(float(ref["level"]))
        groups[name].append((a, b, c, row))
    if any(r["lost"] for k, r in tags.items() if k not in REPLACEABLE):
        raise ValueError("lost protected technique")
    data = summarize(groups)
    return data, dict(data["overall"], tags=tags)


def pairs(track, seed, candidates, *, guard=True):
    from v12.benchmark import predict
    from v12.generate import verify

    valid = set(require_run()["valid_groups"])
    source = rows(track, True)
    if not source or any(r["family"] not in valid for r in source):
        raise ValueError("expected development recordings only")
    before = {}
    refs = {(c["sid"], c["slot"]): c for c in charts() if c["track"] == track and c["val"]}
    if len(refs) != len(source) * len(SLOTS):
        raise ValueError("missing difficulty")
    outputs = predict(
        track, source, candidates, seed, match_levels=True, before_forms=before, use_forms=guard
    )
    for key, (chart, _) in outputs:
        plan, row = before.pop(key)
        if not guard:
            revised = refine_chords(plan, row, rates(guard=False))
            if revised is not None:
                chart = revised["chart"]
                verify(plan, chart)
        yield row["chart"], chart, refs.pop(key), plan, locks(plan)
    if refs or before:
        raise ValueError("unpaired charts")


def study(track, seed, candidates, *, guard=True):
    metrics, tags = compare(track, pairs(track, seed, candidates, guard=guard))
    run = dict(track=track, seed=seed, candidates=candidates, **metrics)
    return run, export(tags, seed, candidates)


def combine(items):
    """Accept individual studies or the same studies split across several workers."""
    runs, lines, seen = [], [], set()
    for run, text in sorted(items, key=lambda r: (r[0]["track"], r[0]["seed"])):
        track = run["track"]
        key = track, run["seed"]
        if key in seen:
            raise ValueError("duplicate run")
        seen.add(key)
        runs.append(run)
        header, *records = text.splitlines()
        if not lines:
            lines.append("track," + header)
        elif lines[0] != "track," + header:
            raise ValueError("inconsistent tag table")
        lines.extend(track + "," + row for row in records)
    if not runs:
        raise ValueError("missing runs")
    return dict(version=VERSION, runs=runs), "\n".join(lines) + "\n"


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--track", choices=("tap", "hold", "both"), default="both")
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--seed", type=int, nargs="+", default=[SEED])
    cli.add_argument("--tags", type=Path, help="write the per-tag csv to a new file")
    cli.add_argument(
        "--allow-surplus",
        action="store_true",
        help="ablation only: allow repeats even when a shape is already too widespread",
    )
    args = cli.parse_args()
    if min(args.seed) < 0 or len(set(args.seed)) != len(args.seed):
        cli.error("use distinct non-negative seeds")
    if args.tags and args.tags.exists():
        cli.error("choose a new tag table path")
    torch.set_num_threads(3)
    tracks = ("hold", "tap") if args.track == "both" else (args.track,)
    result, csv = combine(
        study(t, seed, args.candidates, guard=not args.allow_surplus)
        for t in tracks
        for seed in args.seed
    )
    if args.allow_surplus:
        result["allow_surplus"] = True
    if args.tags:
        with args.tags.open("x", encoding="utf-8", newline="") as f:
            f.write(csv)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
