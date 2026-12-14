"""Causal panel state shared by the encoder, training and generation."""

import os
import sqlite3
from collections import defaultdict

import numpy as np

from core import DATA, OUT, SLOTS, TAGS, charts, log, require_run, save

DIM = 144
SPAN = 64
MEM = 8
PANEL = np.eye(16, dtype="f")
ARROWS = np.array(
    [[q for q in range(16) if q != p and (q // 4 == p // 4 or q % 4 == p % 4)] for p in range(16)]
)
DUR = np.rint(np.geomspace(30, 6600, 32)).astype(int)
GRID = np.arange(16)


def timing(ts, ns, nh, slot, level, track):
    """All fields here are available from an upstream proposed rhythm plan."""
    n = len(ts)
    x = np.zeros((n, 32), "f")
    x[:, SLOTS.index(slot)] = 1
    x[:, 3] = (level - 7) / 3
    x[:, 4] = track == "hold"
    x[np.arange(n), 4 + np.minimum(ns, 5)] = 1
    x[:, 10] = ns / 4
    x[:, 11] = nh / 4
    x[:, 12] = nh > 0
    x[:, 13] = np.clip(ts / 36000, 0, 1.5)
    gaps = np.pad(np.diff(ts), (3, 3), constant_values=1200)
    g = np.lib.stride_tricks.sliding_window_view(gaps, 6)
    x[:, 14:20] = np.clip(np.log2(np.maximum(g, 1) / 90) / 2, -3, 2)
    x[:, 20:25] = np.abs(np.diff(g, axis=1)) <= np.maximum(2, g[:, 1:] * 0.07)
    x[:, 25] = np.r_[0, ns[:-1]] / 4
    x[:, 26] = np.r_[ns[1:], 0] / 4
    x[:, 27] = np.r_[nh[1:], 0] > 0
    x[:, 28] = np.r_[0, nh[:-1]] > 0
    x[:, 29] = ts - ts[0] < 300
    return x


def allowed(active, prior, left):
    """Legal next sorted key with room for the rest of this chord."""
    valid = (~active) & (GRID > prior[..., None])
    enough = np.cumsum(valid[..., ::-1], axis=-1)[..., ::-1] >= left[..., None]
    return valid & enough


def encode(c, tags=None):
    a = np.asarray(c["notes"], dtype=np.int32)
    t, p, e, q = a.T
    ts, first, inv, ns = np.unique(t, return_index=True, return_inverse=True, return_counts=True)
    n = len(a)
    j = np.arange(n) - first[inv]
    k = ns[inv]
    nh = np.bincount(inv, weights=(e > 0).astype(int), minlength=len(ts)).astype(int)
    x = np.zeros((n, DIM), "f")
    x[:, :32] = timing(ts, ns, nh, c["slot"], float(c["level"]), c["track"])[inv]
    x[:, 30] = j / 4
    x[:, 31] = (k - j) / 4
    masks = np.zeros((len(ts), 16), "f")
    masks[inv, p] = 1
    for d in (1, 2, 3):
        x[:, 16 + 16 * d : 32 + 16 * d] = np.pad(masks, ((d, 0), (0, 0)))[inv]
    ends = np.zeros((len(ts) + 1, 16), np.int32)
    ends[inv + 1, p] = e
    latest = np.full_like(ends, -1200)
    latest[inv + 1, p] = t
    until = np.maximum.accumulate(ends, axis=0)[inv] - t[:, None]
    last = t[:, None] - np.maximum.accumulate(latest, axis=0)[inv]
    active = until > 0
    x[:, 80:96] = active
    x[:, 96:112] = np.clip((600 - last) / 300, 0, 2)
    x[:, 112:128] = np.clip(until / 600, 0, 2)
    prev = np.where(j > 0, np.roll(p, 1), -1)
    x[:, 128:144] = masks[inv] * (GRID <= prev[:, None])
    legal = allowed(active, prev, k - j)
    assert legal[np.arange(n), p].all()
    role = e > 0
    dest = np.argmax(ARROWS[p] == q[:, None], 1)
    duration = np.argmin(abs(DUR[None, :] - (e - t)[:, None]), axis=1)
    flag = np.zeros(len(ts), bool)
    if len(ts) >= 4:
        gaps = np.lib.stride_tricks.sliding_window_view(np.diff(ts), 3)
        flag[3:] = (
            (gaps.max(1) <= 60)
            & (np.ptp(gaps, axis=1) <= 2)
            & (np.lib.stride_tricks.sliding_window_view(ns, 4).max(1) == 1)
            & (np.lib.stride_tricks.sliding_window_view(nh, 4).max(1) == 0)
        )
    y = np.column_stack([p, role, dest, duration, k, j, flag[inv]]).astype("i2")
    z = np.zeros((n, len(TAGS)), np.uint8)
    if tags:
        for tick, tag in tags:
            f = np.searchsorted(ts, tick)
            assert ts[f] == tick
            z[first[f], tag] = 1
    return x, y, z, legal, t


def tag_source():
    db = sqlite3.connect((DATA / "library.sqlite").as_uri() + "?mode=ro", uri=True)
    labels = defaultdict(list)
    codes = {k: i for i, k in enumerate(TAGS)}
    for i, t, key in db.execute(
        "select chart,start,tag from hits where tag in (" + ",".join("?" * len(TAGS)) + ")", TAGS
    ):
        labels[i].append((t, codes[key]))
    index = dict(db.execute("select id,sha from charts"))
    db.close()
    return labels, index


def probe(train, valid):
    """Same input restrictions as the v0.1 three-key frequency baseline."""
    a = np.concatenate(train).astype(int)
    b = np.concatenate(valid).astype(int)
    prob = np.full((len(b), 16), 1 / 16)
    i, j = np.zeros(len(a), int), np.zeros(len(b), int)
    for depth in range(4):
        if depth:
            i = i * 16 + a[:, 3 - depth]
            j = j * 16 + b[:, 3 - depth]
        n = np.bincount(i * 16 + a[:, 3], minlength=16 ** (depth + 1)).reshape(-1, 16)[j]
        prob = (n + 16 * prob) / (n.sum(1, keepdims=True) + 16)
    return dict(
        n=len(b),
        train=len(a),
        top1=float((prob.argmax(1) == b[:, 3]).mean()),
        bits=float(-np.log2(prob[np.arange(len(b)), b[:, 3]]).mean()),
    )


def make_cache():
    require_run()
    log("symbols_start", pid=os.getpid())
    hits, index = tag_source()
    root = OUT / "symbol_cache"
    root.mkdir(exist_ok=True)
    summary = {}
    probes = defaultdict(list)
    seen = set()
    dup = 0
    for c in charts():
        assert index[c["id"]] == c["sha"]
        key = c["track"]
        if c["sha"] in seen and not c["val"]:
            dup += 1
            continue
        seen.add(c["sha"])
        x, y, z, legal, t = encode(c, hits.get(c["id"]))
        if c["slot"] == "EXT":
            end = np.where(y[:, 6])[0]
            probes[key, c["val"]].append(y[end[:, None] + np.arange(-3, 1), 0])
        summary[c["id"]] = dict(
            track=key,
            sid=c["sid"],
            slot=c["slot"],
            level=float(c["level"]),
            valid=c["val"],
            family=c["group"],
            n=len(y),
            tags=z.sum(0).tolist(),
        )
        dest = root / f"{c['id']:04d}.npz"
        with dest.with_suffix(".tmp").open("wb") as b:
            np.savez(b, x=x.astype("f2"), y=y, z=z, legal=legal, t=t)
        dest.with_suffix(".tmp").replace(dest)
        if c["id"] % 500 == 0:
            log("symbols_prepare", done=c["id"])
    base = {k: probe(probes[k, False], probes[k, True]) for k in ("tap", "hold")}
    assert base["tap"]["n"] + base["tap"]["train"] == 87688
    save(OUT / "symbol_index.json", summary)
    save(OUT / "frequency.json", base)
    log("symbols_ready", charts=len(summary), dedup=dup, baseline=base)


if __name__ == "__main__":
    make_cache()
