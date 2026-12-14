"""Compare EXT sustain with and without the per-song release adjustment."""

import argparse
import json
from collections import Counter, defaultdict
from math import isfinite

from core import SEED, charts, require_run

from v11.cache import rows
from v12 import VERSION
from v12.study import measure

FIELDS = (
    "groups",
    "mean_hold_ms",
    "during",
    "same_side",
    "same_hand",
    "rapid_same_hand",
    "peak_inside_keys",
)


def totals(triples):
    """Report only sums and extrema across recordings, never a song identifier."""
    if not triples:
        raise ValueError("empty comparison")
    metrics = {}
    for k in FIELDS:
        xs, ys, zs = zip(*((x[k], y[k], z[k]) for x, y, z in triples), strict=True)
        a = [abs(x - z) for x, z in zip(xs, zs, strict=True)]
        b = [abs(y - z) for y, z in zip(ys, zs, strict=True)]
        delta = [v - u for u, v in zip(a, b, strict=True)]
        metrics[k] = dict(
            disabled=sum(xs),
            enabled=sum(ys),
            official=sum(zs),
            error_disabled=sum(a),
            error_enabled=sum(b),
            increased=sum(x < y for x, y in zip(xs, ys, strict=True)),
            decreased=sum(x > y for x, y in zip(xs, ys, strict=True)),
            closer=sum(d < 0 for d in delta),
            farther=sum(d > 0 for d in delta),
        )
        if len(triples) > 1:
            # Remove each song in turn. This is sensitivity to a single outlier,
            # not a refit or an estimate of the model's uncertainty.
            net = sum(delta)
            metrics[k]["omit_one_delta"] = [
                round((net - d) / (len(delta) - 1), 5) for d in (max(delta), min(delta))
            ]
    return dict(charts=len(triples), metrics=metrics)


def compare(disabled, enabled, reference, evidence):
    if not disabled or not (disabled.keys() == enabled.keys() == reference.keys() == evidence.keys()):
        raise ValueError("unpaired EXT measurements")
    split = defaultdict(list)
    directions = Counter()
    all_rows = []
    for key in disabled:
        triple = (disabled[key], enabled[key], reference[key])
        level = triple[-1]["level"]
        if any(row["slot"] != "EXT" or row["level"] != level for row in triple):
            raise ValueError("incompatible slot or grade")
        p = evidence[key]["release_concentration"]
        effect = evidence[key]["release_adjustment"]
        if p is None:
            if effect:
                raise ValueError("adjustment without evidence")
            band = "inactive"
        else:
            if not (0 <= p <= 1 and isfinite(effect) and -1 <= effect <= 1 and level > 7.5):
                raise ValueError("invalid release evidence")
            # Descriptive strata, independent of the neutral part of the decoder.
            band = "low" if p < 0.40 else "middle" if p < 0.60 else "high"
        directions["earlier" if effect < 0 else "later" if effect > 0 else "neutral"] += 1
        all_rows.append(triple)
        split[band].append(triple)
    return dict(
        overall=totals(all_rows),
        directions=dict(directions),
        by_concentration={name: totals(split[name]) for name in sorted(split)},
    )


def study(seed, candidates):
    # This offline experiment runs synchronously in its own process. Restrict
    # the temporary override to the control run and restore it even on error.
    from unittest.mock import patch

    import torch

    from v12.benchmark import predict

    torch.set_num_threads(3)
    valid = set(require_run()["valid_groups"])
    source = rows("hold", True)
    if not source or any(row["family"] not in valid for row in source):
        raise ValueError("expected internal development recordings only")

    def run(expressions):
        outputs = predict("hold", source, candidates, seed, match_levels=True, expressions=expressions)
        result = {key: measure(chart) for key, (chart, _) in outputs if key[1] == "EXT"}
        if len(result) != len(source):
            raise ValueError("missing EXT result")
        return result

    with patch("v12.articulation.response", return_value=0.0):
        disabled = run(None)
    evidence = {}
    enabled = run(evidence)
    ref = {
        (c["sid"], c["slot"]): measure(c)
        for c in charts()
        if c["val"] and c["track"] == "hold" and c["slot"] == "EXT" and (c["sid"], "EXT") in enabled
    }
    data = compare(disabled, enabled, ref, {k: evidence[k] for k in enabled})
    return dict(version=VERSION, seed=seed, candidates=candidates, **data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--seed", type=int, default=SEED)
    args = cli.parse_args()
    if args.seed < 0:
        cli.error("use a non-negative seed")
    print(json.dumps(study(args.seed, args.candidates), allow_nan=False, indent=2))
