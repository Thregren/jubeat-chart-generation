"""Conditional controls only. Use a diagnostic sample of fitting families, no new songs."""

from collections import Counter

import torch

from core import SEED, save

from generate import read_models
from rules import Chart
from v11 import ROOT
from v11.hold_moves import ARROW_CONTROLS, LONG_CONTROLS, apply_arrow, guide, opportunities
from v11.motifs import decorate
from v11.pick import verify_layout
from v11.prepare_eval import read_plans
from v11.solver import batched, refine


def main():
    torch.set_num_threads(3)
    base = read_plans("hold", "fit")
    _, net = read_models("hold", "cpu")
    # Same seed and timing across controls. An impossible window is not a success.
    counts = {k: Counter(charts=len(base)) for k in LONG_CONTROLS}
    pool = []
    ids = []
    for i, p in enumerate(base):
        for j in range(3):
            a = decorate(dict(p, candidate=j), seed=SEED)
            pool.append(a)
            ids.append((i, None))
            for k in sorted(LONG_CONTROLS - ARROW_CONTROLS):
                if not any(opportunities(a, k)):
                    continue
                g = guide(a, k, SEED)
                if "hold_hint" in g:
                    pool.append(g)
                    ids.append((i, k))
    raw, _ = batched(pool, net)
    print("cases", len(pool))
    out = refine(pool, raw)
    found = {k: set() for k in LONG_CONTROLS}
    prompted = {k: set() for k in LONG_CONTROLS}
    eligible = {k: set() for k in LONG_CONTROLS}
    for (i, key), p, r in zip(ids, pool, out, strict=True):
        if r["checks"].get("imperfect"):
            continue
        verify_layout(p, r["chart"])
        tags = {x[0] for x in Chart(r["chart"]).detect()}
        if key:
            eligible[key].add(i)
            if key in tags:
                prompted[key].add(i)
        else:
            for k in LONG_CONTROLS:
                if k in tags:
                    found[k].add(i)
            for k in ARROW_CONTROLS:
                n = 1 if k == "full_arrow" else 2
                if not any(len(rel) == n for rel in p["releases"]):
                    continue
                eligible[k].add(i)
                item = dict(chart=r["chart"], checks=r["checks"].copy())
                apply_arrow(item, k)
                verify_layout(p, item["chart"])
                if k in {x[0] for x in Chart(item["chart"]).detect()}:
                    prompted[k].add(i)
    for k in sorted(LONG_CONTROLS):
        counts[k].update(
            baseline_present=len(found[k]),
            supported=len(eligible[k]),
            placed=len(prompted[k]),
            new=len(prompted[k] - found[k]),
            either=len(found[k] | prompted[k]),
        )
        print(k, dict(counts[k]))
    save(ROOT / "inner" / "controls.json", dict(partition="fit", candidates=3, report=counts))


if __name__ == "__main__":
    main()
