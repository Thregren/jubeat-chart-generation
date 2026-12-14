"""Sufficient statistics of the fitting split. Never store an original phrase."""

import json
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from core import DATA, SLOTS, charts, require_run, save

from evaluate_route import masks, strings
from v11 import ROOT
from v11.quality import arrow_stats


def fit():
    split = require_run()
    good = set(split["fit_groups"])
    db = sqlite3.connect((DATA / "library.sqlite").as_uri() + "?mode=ro", uri=True)
    # Fixed-length aggregate counts only, even in the local weights directory.
    bins = defaultdict(list)
    tags = (
        "knight",
        "four_h",
        "four_v",
        "lr_alt",
        "double_four",
        "weave4",
        "ring8",
        "ring12",
        "sweep_reverse",
        "all16",
        "mirror_run",
        "rows",
        "pairs_run",
        "point_run",
        "bar_mirror",
        "bar_reprise",
        "point_chord",
        "mirror_chord",
        "shift_chord",
        "chord_rush",
        "three_h",
        "three_v",
        "three_d",
        "sweep_repeat",
        "four_d",
        "stair",
        "box_turn",
        "rotate_chord",
        "sym_run",
        "columns",
        "mini_l",
        "triangle",
        "square",
        "row3",
        "col3",
        "diamond4",
        "cross5",
        "plus5",
        "t5",
        "l5",
        "arrow_parallel",
        "arrow_opposite",
        "hold_pair",
        "hold_rest",
    )
    stats = defaultdict(Counter)
    angles = np.ones((3, 16, 16), float)
    seen = set()
    for c in charts():
        if c["val"] or c["sha"] in seen:
            continue
        assert c["group"] in good
        seen.add(c["sha"])
        row = db.execute("select sha from charts where id=?", (c["id"],)).fetchone()
        if row[0] != c["sha"]:
            raise ValueError("catalog version")
        hits = dict(db.execute("select tag,n from tally where chart=? and n>0", (c["id"],)))
        slot = c["slot"]
        track = c["track"]
        s = SLOTS.index(slot)
        if track == "hold":
            stats[slot].update(arrow_stats(c["notes"]))
            for a, p, e, q in c["notes"]:
                if e:
                    angles[s, p, q] += 1
        keys = masks(c)
        a = strings(keys, 8)
        r8 = 1.0 - len(set(a)) / max(1, len(a))
        sizes = np.array([v.bit_count() for v in keys])
        consistent = float(((sizes[1:] > 1) & (sizes[:-1] > 1)).sum() / max(1, (sizes > 1).sum()))
        bins[(track, slot)].append(
            [float(c["level"]), len(keys), r8, consistent, *[hits.get(t, 0) for t in tags]]
        )
    db.close()
    results = {}
    for (track, slot), rows in bins.items():
        pts = np.array(rows)
        print(
            track,
            slot,
            len(pts),
            "avg windows and repeat",
            round(pts[:, 1].mean(), 2),
            round(pts[:, 2].mean(), 3),
        )
        bank = {}
        for tick in range(10, 110):
            lv = tick / 10
            d = np.abs(pts[:, 0] - lv)
            sigma = max(0.55 if lv >= 9 else 0.80, np.sort(d)[min(18, len(d) - 1)] * 0.74)
            w = np.exp(-0.5 * (d / sigma) ** 2)
            w /= w.sum()
            mean = w @ pts
            prevalence = w @ (pts[:, 4:] > 0)
            params = dict(
                length=int(round(mean[1])),
                r8=round(float(mean[2]), 5),
                adjacent=round(float(mean[3]), 5),
            )
            for key, rate, prob in zip(tags, mean[4:], prevalence):
                params[key] = [round(float(1000.0 * rate / mean[1]), 5), round(float(prob), 5)]
            bank[str(tick)] = params
        results[f"{track}-{slot}"] = bank
    (ROOT / "weights").mkdir(parents=True, exist_ok=True)
    save(
        ROOT / "weights" / "phrases.json",
        dict(n=len(seen), table=results, arrows=angles.astype(int).tolist()),
    )
    save(ROOT / "inner" / "fit_arrows.json", stats)
    print("arrows", stats)


@lru_cache(None)
def styles():
    return json.loads((ROOT / "weights" / "phrases.json").read_text())


def prior(p):
    return styles()["table"][p["track"] + "-" + p["slot"]][
        str(int(np.clip(round(p["level"] * 10), 10, 109)))
    ]


if __name__ == "__main__":
    fit()
