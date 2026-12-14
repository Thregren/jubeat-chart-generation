"""Probe explicit controls at fixed timing on the fitting set. Skip the listening queue."""

import argparse
from collections import Counter

import torch

from core import SEED, save

from generate import read_models
from rules import Chart
from v11 import ROOT
from v11.motifs import BANK, EXPLICIT, decorate
from v11.pick import verify_layout
from v11.prepare_eval import read_plans
from v11.retention import inspect_motifs
from v11.solver import batched, refine


def examine(track, extra=False):
    base = read_plans(track, "fit")
    _, net = read_models(track, "cpu")
    report = {}
    for k, key in enumerate(sorted(EXPLICIT if extra else BANK)):
        counts = Counter(tried=len(base))
        options = [decorate(dict(p, candidate=0), request=key, seed=SEED) for p in base]
        supported = [p for p in options if any(x["tag"] == key for x in p["phrase_plan"])]
        counts["feasible"] = len(supported)
        if supported:
            raw, _ = batched(supported, net)
            candidates = refine(supported, raw)
            for p, row in zip(supported, candidates, strict=True):
                verify_layout(p, row["chart"])
                if row["checks"].get("imperfect"):
                    continue
                hits = Chart(row["chart"]).detect()
                actual, miss = inspect_motifs(p, hits)
                counts["at_location"] += int(actual[key] > 0)
                counts["anywhere"] += int(any(v[0] == key for v in hits))
        report[key] = counts
        if k % 5 == 0:
            print(track, k + 1, key, counts, flush=True)
    subset = "extra" if extra else "motifs"
    save(ROOT / "inner" / f"{subset}_{track}.json", dict(partition="fit", candidates=1, report=report))
    print(
        track,
        "done",
        sum(r.get("at_location", 0) for r in report.values()),
        sum(r["feasible"] for r in report.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    for tr in ("hold", "tap"):
        examine(tr, args.extra)
