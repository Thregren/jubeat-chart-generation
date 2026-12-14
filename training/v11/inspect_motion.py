"""Fitting-family layout diagnostics without feedback from the development split."""

import gzip
import json
import sys
from collections import Counter

from core import SLOTS, TAGS, charts, save, sha

from evaluate_route import distance, metrics, reduce_metrics
from rules import Chart
from v11 import ROOT
from v11.ergonomics import finish


def load_layouts(name, track, which):
    d = ROOT / "layouts" / name / track
    raw = d / "raw.jsonl.gz"
    meta = json.loads((d / "finished.json").read_text())
    if meta["config"]["where"] != which or meta["digest"] != sha(raw.read_bytes()):
        raise ValueError("experiment mismatch")
    with gzip.open(raw, "rt") as f:
        vv = list(map(json.loads, f))
    assert len(vv) == meta["config"]["n"] * meta["config"]["candidates"]
    return meta, [v["plan"] for v in vv], [v["chart"] for v in vv]


def inspect(name, tr, cc):
    _, plans, raw = load_layouts(name, tr, "fit")
    stats = []
    ref = []
    add = Counter()
    add0 = Counter()
    check = Counter()
    for p, s in zip(plans, raw):
        original = cc[p["id"]]
        assert not original["val"]
        c, checks = finish(s)
        check.update(checks)
        for lst, source, tally in ((ref, original, add0), (stats, c, add)):
            lst.append(dict(slot=p["slot"], stats=metrics(source, set())))
            tally.update(t[0] for t in Chart(source).detect())
    a, b = reduce_metrics(ref), reduce_metrics(stats)
    print(tr, "tags", *TAGS)
    for s in [*SLOTS, "all"]:
        print(
            s,
            "r8",
            round(a[s]["repeat8"], 3),
            round(b[s]["repeat8"], 3),
            " ".join(f"{a[s]['per_1000'][k]:.1f}/{b[s]['per_1000'][k]:.1f}" for k in TAGS),
        )
    print(
        "techgap",
        distance(b, a),
        {
            k: (add0[k], add[k])
            for k in (
                "bar_copy",
                "bar_mirror",
                "bar_reprise",
                "all16",
                "pairs_run",
                "rows",
                "mirror_run",
                "point_run",
                "span_load",
                "tail_shared",
                "reach",
                "hold_rest",
            )
        },
    )
    save(
        ROOT / "layouts" / name / tr / "fit.json",
        dict(reference=a, stats=b, gap=distance(b, a), ref_tags=add0, tags=add, checks=check),
    )


if __name__ == "__main__":
    cc = {c["id"]: c for c in charts() if not c["val"]}
    for tr in ("hold", "tap"):
        inspect(sys.argv[1], tr, cc)
