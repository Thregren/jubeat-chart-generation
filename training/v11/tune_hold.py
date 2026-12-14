"""Calibrate sustain sampling on predictions held out of each small scorer's fit.

v1 itself already saw the fitting families. These diagnostic figures do not
claim independent validation.
"""

import numpy as np

from core import SEED, SLOTS, charts, save

from arrange import choose_sizes, hold_plan, schedule, tempo_grid
from music_data import read_features
from profiles import profile
from routing import plan_from_chart
from v11 import ROOT
from v11.cache import cached, rows
from v11.meter import improve_grid
from v11.quality import compare_intervals, interval_stats, mean_dict
from v11.sustain import plan_holds

MODES = [
    ("reference", None),
    ("v1", None),
    ("flat", dict(temperature=0.25, sync_cost=0.5, mixed_bias=-0.4)),
    ("gap", dict(temperature=0.25, sync_cost=0.6, crush_cost=0.6, space=0.45, mixed_bias=-0.4)),
    (
        "flow",
        dict(
            temperature=0.25,
            sync_cost=0.65,
            crush_cost=0.95,
            space=0.65,
            mixed_bias=-0.55,
            tail_boost=0.18,
        ),
    ),
    (
        "firm",
        dict(
            temperature=0.15,
            sync_cost=0.7,
            crush_cost=1.4,
            space=0.8,
            mixed_bias=-0.55,
            tail_boost=0.35,
        ),
    ),
    (
        "pulse",
        dict(
            temperature=0.25,
            sync_cost=0.9,
            crush_cost=1.4,
            space=0.65,
            mixed_bias=-0.55,
            tail_boost=0.25,
        ),
    ),
    (
        "breath",
        dict(
            temperature=0.35,
            sync_cost=0.95,
            crush_cost=1.8,
            space=1.0,
            mixed_bias=-0.55,
            tail_boost=0.45,
        ),
    ),
    (
        "len",
        dict(
            temperature=0.35,
            sync_cost=0.5,
            crush_cost=1.0,
            space=0.8,
            mixed_bias=-0.55,
            tail_boost=0.45,
        ),
    ),
    (
        "gap2",
        dict(
            temperature=0.15,
            sync_cost=0.65,
            crush_cost=0.95,
            space=0.4,
            mixed_bias=-0.55,
            tail_boost=0.1,
        ),
    ),
]


def main():
    cc = {c["id"]: c for c in charts() if c["track"] == "hold" and not c["val"]}
    fit = rows("hold", False)
    with np.load(ROOT / "inner/hold_oof.npz") as a:
        H, D = a["heads"], a["dur"]
    with np.load(ROOT / "hold-proposals.npz") as a:
        idx = a["sid"]
    results = {key: [] for key, _ in MODES}
    offset = 0
    for j, r in enumerate(fit):
        x = read_features(r["sha"])
        levels, pred, flux = cached(r)
        stop = int(r["sec"] * 300)
        uid = int(r["sha"][:7], 16)
        base = tempo_grid(pred, flux)
        g = improve_grid(pred, flux)
        fr, ts = schedule(pred, x, g, "hold", levels, stop)
        fr0, ts0 = schedule(pred, x, base, "hold", levels, stop)
        for s, slot in enumerate(SLOTS):
            c = cc[3 * r["sid"] + s + 1]
            prior = profile("hold", slot, float(levels[s]))
            sl = slice(offset, offset + len(ts[s]))
            assert np.all(idx[sl] == r["sid"])
            h = H[sl]
            d = D[sl]
            offset += len(ts[s])
            for name, params in MODES:
                rng = np.random.default_rng([SEED, uid, s])
                t, ff = (ts0[s], fr0[s]) if name == "v1" else (ts[s], fr[s])
                k = choose_sizes(pred[s, ff], prior["counts"], levels[s], rng)
                if name == "reference":
                    plan = plan_from_chart(c)
                else:
                    if name == "v1":
                        rel = hold_plan(t, ff, k, pred[s], x, prior, base, s, levels[s], stop, rng)
                    else:
                        rel = plan_holds(
                            t, k, g, s, levels[s], len(x) / 50, stop, prior, h, d, rng, **params
                        )
                    plan = dict(times=t, counts=k, releases=rel)
                results[name].append(dict(**compare_intervals(c, plan), **interval_stats(plan)))
        if j % 50 == 0:
            print(j, flush=True)
    assert offset == len(H)
    summary = {
        k: {s: mean_dict(seq[i::3]) for i, s in enumerate(SLOTS)} | {"all": mean_dict(seq)}
        for k, seq in results.items()
    }
    fields = [
        "sustain",
        "release",
        "complete",
        "exact",
        "near50",
        "rest",
        "busy",
        "mixed",
        "multiple",
        "seconds",
        "short",
        "long",
        "long_heads",
    ]
    print("mode", *fields)
    for k in summary:
        print(k, *[round(summary[k]["all"][f], 3) for f in fields])
    save(ROOT / "inner/hold_tradeoffs.json", dict(config=dict(MODES), summary=summary))


if __name__ == "__main__":
    main()
