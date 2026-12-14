"""Offline, paired generator checks. No training, event exports or network services."""

import argparse
import json
from collections import Counter
from itertools import batched
from statistics import mean, median

import torch

from core import SEED, SLOTS, charts, records, require_run

from arrange import listen
from assessment import matches, set_consistency
from evaluate_music import read
from generate import read_models
from v11.cache import rows
from v11.character import describe
from v11.generate import optional_controls
from v11.levels import recommend_levels
from v11.phrases import bar_links, links
from v11.solver import choose
from v12 import VERSION
from v12.generate import PIPELINE
from v12.hands import audit
from v12.intensity import load


def metrics(chart, reference=None):
    notes = chart["notes"]
    counts = Counter(t for t, *_ in notes)
    n = len(counts)
    out = dict(
        attacks=n,
        heads=len(notes),
        chords=sum(k > 1 for k in counts.values()),
        large_chords=sum(k >= 5 for k in counts.values()),
    )
    if chart["track"] == "hold":
        poses = audit(notes)[1] if reference is not None else ()
        out.update(
            holds=sum(bool(e) for _, _, e, _ in notes),
            groups=len({t for t, _, e, _ in notes if e}),
            **load(notes, poses),
        )
        if reference is None:  # Official charts have no recorded hand assignment.
            out.pop("same_hand")
            out.pop("rapid_same_hand")
        elif not poses:
            raise ValueError("generated chart has no feasible hand assignment")
        out["no_inner_attacks"] = int(out["during"] == 0)
    if reference is not None:
        truth = sorted({t for t, *_ in reference["notes"]})
        hit = len(matches(truth, sorted(counts), 6))
        out.update(precision=hit / n, recall=hit / len(truth), f1=2 * hit / (n + len(truth)))
    return out


def summarize(items):
    result = {}
    for slot in (*SLOTS, "all"):
        selected = [v for s, v in items if slot == "all" or s == slot]
        if not selected:
            continue
        result[slot] = dict(
            charts=len(selected),
            mean={k: round(mean(v[k] for v in selected), 5) for k in selected[0]},
            median={k: median(v[k] for v in selected) for k in selected[0]},
        )
    return result


def plans(record, features, models, track, seed, match_levels=False):
    """Optionally supply the three target grades. Reference events never reach inference."""
    x, flux = read(record)
    levels = record["levels"] if match_levels else recommend_levels(track, features, x)[0][0]
    pred, context = listen(models[0], x, levels)
    result = PIPELINE.plan(
        pred,
        context,
        x,
        flux,
        levels,
        track,
        int(record["sha"][:7], 16),
        int(record["sec"] * 300),
        character=describe(track, features, x),
        seed=seed,
    )
    for p in result:
        p.update(link_pool=links(p, x), bar_pool=bar_links(p, x))
    return result


def predict(
    track,
    sources,
    count,
    seed,
    match_levels=False,
    *,
    reservations=None,
    expressions=None,
    before_recovery=None,
    before_forms=None,
    use_forms=True,
):
    features = records()
    models = read_models(track, "cpu")
    for batch in batched(sources, 6):
        groups = [plans(r, features[r["sid"]]["x"], models, track, seed, match_levels) for r in batch]
        flat = [p for group in groups for p in group]
        options, proposals, _ = optional_controls(flat, count, {}, seed, models[1], pipeline=PIPELINE)
        for i, record in enumerate(batch):
            # The decoder packs one copy of all three slots per candidate.
            indices = [k * len(flat) + 3 * i + s for k in range(count) for s in range(3)]
            chosen = choose([options[j] for j in indices], [proposals[j] for j in indices])
            selected = [indices[j] for j in chosen]
            if before_recovery is not None:
                # Both runs use exactly the same winning route. Finalization
                # replaces a row rather than editing the source chart in place.
                for j in selected:
                    chart = proposals[j]["chart"]
                    key = record["sid"], chart["slot"]
                    before_recovery[key] = dict(chart, notes=[list(n) for n in chart["notes"]])
            previous = [] if before_forms is not None else None
            PIPELINE.finalize(options, proposals, selected, previous=previous, use_forms=use_forms)
            if previous is not None:
                for plan, row in previous:
                    before_forms[record["sid"], plan["slot"]] = plan, row
            order = set_consistency([options[j] for j in selected])
            if not (order["event_ordered"] and order["head_ordered"]):
                raise ValueError("unordered generated suite")
            for j in selected:
                chart = proposals[j]["chart"]
                PIPELINE.verify(options[j], chart)
                if expressions is not None:
                    expressions[record["sid"], chart["slot"]] = dict(options[j].get("expression", {}))
                if reservations is not None:
                    info = options[j]["reservation"]
                    reservations.update(info)
                    reservations["scheduled"] += len(options[j]["times"]) + info["unplaced_attacks"]
                    reservations["charts_with_reservations"] += int(info["reserved_attacks"] > 0)
                    reservations["charts_with_omissions"] += int(info["unplaced_attacks"] > 0)
                yield (record["sid"], chart["slot"]), (chart, proposals[j]["estimated"])


def evaluate(track, args):
    if args.official:
        return summarize([(c["slot"], metrics(c)) for c in charts() if c["track"] == track])
    valid = set(require_run()["valid_groups"])
    sources = rows(track, True)[: args.limit]
    if not sources or any(r["family"] not in valid for r in sources):
        raise ValueError("expected internal development recordings only")
    reservations = Counter()
    generated = dict(
        predict(
            track, sources, args.candidates, args.seed, args.match_levels, reservations=reservations
        )
    )
    references = {(c["sid"], c["slot"]): c for c in charts() if c["track"] == track and c["val"]}
    if len(generated) != len(sources) * 3 or not generated.keys() <= references.keys():
        raise ValueError("unpaired reference or missing chart")
    samples = []
    below = large = 0
    for key, (chart, estimate) in generated.items():
        if args.match_levels and float(chart["level"]) != float(references[key]["level"]):
            raise ValueError("target grade differs from the reference grade")
        observed = metrics(chart, references[key])
        observed["estimate_error"] = abs(estimate - float(chart["level"]))
        samples.append((key[1], observed))
        if float(chart["level"]) < 8:
            below += 1
            large += observed["large_chords"]
    return dict(
        official=summarize([(k[1], metrics(references[k])) for k in generated]),
        generated=summarize(samples),
        below_8_charts=below,
        below_8_large_chords=large,
        capacity=dict(reservations),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--track", choices=("tap", "hold", "both"), default="hold")
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--official", action="store_true", help="Only summarize the local reference library"
    )
    group.add_argument(
        "--match-levels",
        action="store_true",
        help="Use the official three grades as manual level inputs on the development split",
    )
    cli.add_argument("--limit", type=int, help="Maximum number of development suites per track")
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--seed", type=int, default=SEED)
    args = cli.parse_args()
    if args.seed < 0 or (args.limit is not None and (args.official or args.limit < 1)):
        cli.error("use a non-negative seed and a positive development suite limit")
    torch.set_num_threads(3)
    tracks = ("hold", "tap") if args.track == "both" else (args.track,)
    result = {track: evaluate(track, args) for track in tracks}
    print(
        json.dumps(dict(version=VERSION, options=vars(args), results=result), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
