"""Compare continuous spatial phrases with within-bar, same-cardinality shuffled nulls."""

import json
from bisect import bisect_right
from collections import Counter, defaultdict
from random import Random
from statistics import mean

from build import charts
from compound import interleaved, sequences
from prepare import ROOT
from rules import Chart

TAGS = "four_h four_v four_d double_four box_turn ring8 ring12 lr_alt scatter point_run point_alternate mirror_alternate side_rush mix_side mix_rail bar_reprise repeat_unit all16 two_lines sweep_reverse parallel mix_side_long mix_rail_long weave4 chord_weave weave_chord".split()


def count(c):
    z = Chart(c)
    z.slides()
    z.rings()
    z.runs()
    z.phrases()
    sequences(z)
    interleaved(z)
    return Counter(k for k, *_ in set(z.events) if k in keep)


def shuffle(c, random):
    frames = defaultdict(list)
    for t, p, r, q in c["notes"]:
        assert not r
        frames[t].append(p)
    piles = defaultdict(list)
    for t, p in frames.items():
        piles[bisect_right(c["bars"], t), len(p)].append(t)
    out = []
    for ts in piles.values():
        order = ts.copy()
        random.shuffle(order)
        for t, u in zip(ts, order):
            out.extend((t, p, 0, -1) for p in frames[u])
    return dict(c, notes=sorted(out))


keep = set(TAGS)
if __name__ == "__main__":
    rng = Random(20261214)
    obs = Counter()
    sh = [Counter() for _ in range(4)]
    n = 0
    for c in charts():
        if c["slot"] != "EXT" or c["track"] != "tap":
            continue
        n += 1
        obs.update(count(c))
        for trial in sh:
            trial.update(count(shuffle(c, rng)))
        if n % 200 == 0:
            print(n, flush=True)
    report = {
        k: dict(actual=obs[k], shuffled=[s[k] for s in sh], mean=mean(s[k] for s in sh))
        for k in TAGS
    }
    report = {"n": n, "seed": 20261214, "counts": report}
    (ROOT / "results" / "controls.json").write_text(json.dumps(report, indent=2))
    print(report)
