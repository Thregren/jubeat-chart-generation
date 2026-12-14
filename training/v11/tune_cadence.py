"""Choose confidence level for sharing a release using inner-fold emissions only."""

import json

import numpy as np

from core import SEED, SLOTS, charts, save

from arrange import budget_capacity, choose_sizes, schedule
from music_data import read_features
from profiles import profile
from routing import plan_from_chart
from v11 import ROOT
from v11.cache import cached, rows
from v11.cadence import align, shared
from v11.meter import improve_grid
from v11.planning import RELEASE_POLICY
from v11.quality import compare_intervals, interval_stats, mean_dict
from v11.sustain import plan_holds


def trials():
    with np.load(ROOT / "inner/hold_oof.npz") as a:
        H, D = a["heads"], a["dur"]
    with np.load(ROOT / "hold-proposals.npz") as a:
        idx = a["sid"]
    pending = ROOT / "待试听曲目.json"
    exclude = (
        {r["sha256"] for r in json.loads(pending.read_text())["tracks"]} if pending.exists() else set()
    )
    src = {c["id"]: c for c in charts() if c["track"] == "hold" and not c["val"]}
    for row in rows("hold", False):
        if row["sha"] in exclude:
            continue
        x = read_features(row["sha"])
        levels, pred, flux = cached(row)
        g = improve_grid(pred, flux)
        stop = int(300 * row["sec"])
        ff, t = schedule(pred, x, g, "hold", levels, stop)
        indexes = np.flatnonzero(idx == row["sid"])
        assert len(indexes) == sum(len(t[s]) for s in range(3))
        off = 0
        plans = []
        traces = []
        refs = []
        uid = int(row["sha"][:7], 16)
        for s, slot in enumerate(SLOTS):
            prior = profile("hold", slot, levels[s])
            selected = indexes[off : off + len(t[s])]
            off += len(selected)
            h = H[selected]
            d = D[selected]
            rng = np.random.default_rng([SEED, uid, s])
            k = choose_sizes(pred[s, ff[s]], prior["counts"], levels[s], rng)
            trace = {}
            rel = plan_holds(
                t[s],
                k,
                g,
                s,
                levels[s],
                len(x) / 50,
                stop,
                prior,
                h,
                d,
                rng,
                trace=trace,
                **RELEASE_POLICY,
            )
            times, sizes, ends, _ = budget_capacity(t[s], k, rel)
            plans.append(dict(times=times, counts=sizes, releases=ends, level=levels[s], end=stop))
            traces.append(trace)
            refs.append(src[3 * row["sid"] + s + 1])
        yield plans, traces, refs


def main():
    results = {k: [] for k in ("ref", 0.0, 0.25, 0.55, 0.9, 1.5, 2.4)}
    for j, (plans, traces, cc) in enumerate(trials()):
        for mode, bucket in results.items():
            current = [dict(p, releases=p["releases"].copy()) for p in plans]
            if mode == "ref":
                current = [plan_from_chart(c) for c in cc]
                n = 0
            else:
                n = align(current, traces, mode)
            metrics = [
                dict(**compare_intervals(c, p), **interval_stats(p))
                for c, p in zip(cc, current, strict=True)
            ]
            bucket.append(dict(**shared(current), changed=n, **mean_dict(metrics)))
        if j % 50 == 0:
            print(j)
    summary = {str(k): mean_dict(vals) for k, vals in results.items()}
    fields = [
        "01",
        "02",
        "12",
        "f_01",
        "f_02",
        "f_12",
        "release",
        "complete",
        "rest",
        "near50",
        "seconds",
        "changed",
    ]
    print("mode", *fields)
    for m, x in summary.items():
        print(m, *[round(x[f], 4) for f in fields])
    save(ROOT / "inner/cadence.json", dict(sets=len(results["ref"]), summary=summary))


if __name__ == "__main__":
    main()
