"""Fit-only density priors and an independent layout-to-difficulty diagnostic."""

import json
from functools import lru_cache

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from core import OUT, SEED, SLOTS, charts, log, require_run, save


def load_metrics(notes):
    a = np.array(notes, dtype=int)
    time, p, e, q = a.T
    ts, idx, k = np.unique(time, return_index=True, return_counts=True)
    duration = max(1.0, (max(e.max(), ts[-1]) - ts[0]) / 300)
    gap = np.diff(ts) / 300
    if not len(gap):
        gap = np.ones(1)
    result = [len(a) / duration, len(ts) / duration, len(a) / len(ts), len(a), len(ts), duration]
    result.extend(np.quantile(gap, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.95]))
    for threshold in (26, 45, 60, 90, 120, 180):
        result.append(float(np.mean(gap * 300 <= threshold)))
    result.extend(
        [np.std(gap), np.mean(k), np.std(k), k.max(), (k >= 2).mean(), (k >= 3).mean(), (k >= 4).mean()]
    )
    x, y = p % 4, p // 4
    span = (
        np.maximum.reduceat(x, idx)
        - np.minimum.reduceat(x, idx)
        + np.maximum.reduceat(y, idx)
        - np.minimum.reduceat(y, idx)
    )
    result.extend([span.mean(), (span >= 3).mean(), (span >= 5).mean()])
    dx, dy = np.diff(x), np.diff(y)
    if len(dx):
        d = np.abs(dx) + np.abs(dy)
        result.extend(
            [d.mean(), (d >= 4).mean(), (d == 1).mean(), np.mean((x[1:] < 2) != (x[:-1] < 2))]
        )
    else:
        result.extend([0.0] * 4)
    hold = e > time
    release = np.sort(e[hold])
    active = np.searchsorted(np.sort(time[hold]), ts, side="left") - np.searchsorted(
        release, ts, side="right"
    )
    result.extend(
        [
            hold.mean(),
            hold.sum() / duration,
            ((e - time)[hold] / 300).sum() / duration,
            np.mean(active >= 1),
            np.mean(active >= 2),
            np.max(active + k),
            np.mean(active + k > 2),
        ]
    )
    for length in (120, 300, 600, 1200, 2400):
        for sequence in (ts, time):
            n = np.searchsorted(sequence, ts + length) - np.searchsorted(sequence, ts)
            rate = n * 300 / length
            result.extend(
                [np.max(rate), np.std(rate), *np.quantile(rate, [0.25, 0.5, 0.75, 0.9, 0.95, 0.99])]
            )
    return np.asarray(result, dtype="f")


def build(track):
    labels = json.load(open(OUT / "symbol_index.json"))
    audio = json.load(open(OUT / "audio_index.json"))
    seen = set()
    fit = []
    val = []
    for c in charts():
        if c["track"] != track or (c["sha"] in seen and not c["val"]):
            continue
        seen.add(c["sha"])
        a = np.asarray(c["notes"])
        ts, counts = np.unique(a[:, 0], return_counts=True)
        ls = a[a[:, 2] > 0, 0]
        h, count_l = np.unique(ls, return_counts=True)
        sec = audio.get(str(c["sid"]), {}).get("sec", max(ts) / 300 + 2.0)
        item = dict(
            slot=c["slot"],
            lv=float(c["level"]),
            rates=[len(ts) / sec, len(a) / sec, len(h) / sec],
            counts=np.bincount(counts, minlength=12)[1:].tolist(),
            long_counts=np.bincount(count_l, minlength=9)[1:].tolist(),
            tags=labels[str(c["id"])]["tags"],
            metrics=load_metrics(c["notes"]),
        )
        (val if c["val"] else fit).append(item)
    est = ExtraTreesRegressor(
        n_estimators=160, max_features=0.72, min_samples_leaf=4, random_state=SEED, n_jobs=4
    )
    est.fit([r.pop("metrics") for r in fit], [r["lv"] for r in fit])
    prediction = est.predict([r["metrics"] for r in val])
    err = np.abs(prediction - [r["lv"] for r in val])
    d = OUT / track / "levels"
    joblib.dump(est, d / "check.joblib", compress=3)
    save(d / "profiles.json", fit)
    stats = dict(
        n=len(err),
        mae=float(err.mean()),
        within_one=float(np.mean(err <= 1)),
        per_slot={
            s: float(err[[i for i, v in enumerate(val) if v["slot"] == s]].mean()) for s in SLOTS
        },
        feature_count=est.n_features_in_,
        target="level from layout, no input level or slot",
    )
    save(d / "check.json", stats)
    log("independent_rating", track=track, **stats)


@lru_cache(None)
def read_profiles(track, slot):
    return [r for r in json.load(open(OUT / track / "levels" / "profiles.json")) if r["slot"] == slot]


@lru_cache(1024)
def profile(track, slot, level):
    rows = read_profiles(track, slot)
    lv = np.array([r["lv"] for r in rows])
    bandwidth = 0.53 if level >= 9 else 0.78
    d = np.abs(lv - level)
    bandwidth = max(bandwidth, np.sort(d)[min(len(rows) - 1, 18)] * 0.72)
    w = np.exp(-0.5 * (d / bandwidth) ** 2)
    w /= w.sum()

    def mean(key):
        return w @ np.array([r[key] for r in rows])

    counts = mean("counts")
    longs = mean("long_counts")
    tags = mean("tags")
    return dict(
        rates=mean("rates"),
        counts=counts / max(1, counts.sum()),
        longs=longs / max(1, longs.sum()),
        tags=tags,
        prevalence=w @ (np.asarray([r["tags"] for r in rows]) > 0),
    )


@lru_cache(None)
def models(track):
    d = OUT / track / "levels"
    m = joblib.load(d / "model.joblib")
    e = joblib.load(d / "check.joblib")
    m.n_jobs = 1
    e.n_jobs = 1
    return m, e


def recommend(track, descriptors, direction="auto"):
    from difficulty import index

    m, _ = models(track)
    x = np.asarray(descriptors, dtype="f")[None]
    pred = m.predict(x)[0]
    cat, policy = index(track)
    levels = cat.rank(pred, m.apply(x)[0], policy, direction)
    return levels.tolist(), np.round(pred, 3).tolist()


if __name__ == "__main__":
    require_run()
    for track in ("tap", "hold"):
        build(track)
