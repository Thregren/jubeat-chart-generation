"""Onset features and a small, beat-relative release vocabulary.

Only the proposed attacks and audio are visible here. No original timing map,
positions or source notes are arguments of either inference function.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.special import expit, softmax

from symbolic import DUR

# Quarter-beat resolution near the onset, longer beats and a few triplets.
BEATS = np.array(
    [
        0.25,
        1 / 3,
        0.5,
        2 / 3,
        0.75,
        1,
        1.25,
        4 / 3,
        1.5,
        5 / 3,
        1.75,
        2,
        2.25,
        2.5,
        2.75,
        3,
        3.5,
        4,
        4.5,
        5,
        5.5,
        6,
        7,
        7.5,
        8,
        9,
        10,
        11,
        12,
        14,
        15,
        16,
        20,
        24,
        32,
    ],
    float,
)


def scale(a):
    return np.clip(np.log2(np.maximum(0.05, a)), -4, 5)


def avg(x, a, b):
    s = np.r_[0.0, np.cumsum(x, dtype=float)]
    a, b = np.clip(a, 0, len(x) - 1), np.clip(b, 1, len(x))
    return (s[b] - s[a]) / np.maximum(1, b - a)


def beat_features(t, grid):
    start = grid["bars"][0] if grid["bars"] else grid["phase"]
    y = (t - start) / grid["period"]
    return [np.cos(np.pi * y * s) for s in (0.5, 1.0, 2.0, 4.0)]


def candidates(t, grid, max_tick):
    """Try musical durations, aligning equivalent endpoints to common attacks."""
    per = grid["period"]
    raw = t[:, None] + per * BEATS
    right = np.searchsorted(t, raw).clip(0, len(t) - 1)
    left = (right - 1).clip(0)
    ix = np.where(abs(t[left] - raw) < abs(t[right] - raw), left, right)
    nearest = t[ix]
    gap = np.abs(nearest - raw)
    ends = np.rint(np.where(gap <= min(11, per * 0.085), nearest, raw)).astype(int)
    valid = (ends < max_tick) & (ends - t[:, None] >= max(33, min(51, 0.36 * per)))
    return ends, valid


def build(pred, x, s, level, grid, ff, t, max_tick):
    t = np.array(t, int)
    ff = np.array(ff, int)
    n = len(t)
    per = grid["period"]
    z = pred[s]
    raw = z[ff]
    ends, valid = candidates(t, grid, max_tick)
    fft = np.minimum(len(z) - 1, np.rint(ends / 6).astype(int))
    times = np.r_[t, max_tick]
    nxt = np.r_[t[1:], max_tick]
    prev = np.r_[0, t[:-1]]
    gaps = np.diff(np.r_[0, t, max_tick, max_tick + per, max_tick + per * 2]) / per
    pitch = x[:, 128:216].astype("f")
    envelope = x[:, 124].astype("f")
    trans = x[:, 126].astype("f")
    power = pitch.max(1)
    rel = maximum_filter1d(z[:, 55], 3)
    onset = maximum_filter1d(z[:, 0], 3)
    role = maximum_filter1d(z[:, 14], 3)
    hot = expit(z[:, 0])
    strength = expit(z[:, 1])
    count = softmax(raw[:, 3:14], axis=1)
    dur = softmax(raw[:, 23:55], axis=1)
    melodic = uniform_filter1d(pitch, 16, axis=0, origin=-8).max(1)
    pos = np.arange(n)
    target = (nxt - t) / per
    # Pitch-envelope continuations and local silence matter even when the gap is noisy.
    forward = [np.minimum(len(z) - 1, ff + max(1, round(per * k / 6))) for k in (0.5, 1, 2)]
    head = [
        np.full(n, s),
        np.full(n, level),
        np.full(n, per / 120),
        np.full(n, grid["coherence"]),
        t / max_tick,
        scale((max_tick - t) / per),
        scale(target),
        scale((t - prev) / per),
        scale(gaps[2 : n + 2]),
        scale(gaps[3 : n + 3]),
        np.minimum(1, abs(gaps[:n] - target)),
        np.minimum(1, abs(gaps[2 : n + 2] - target)),
        *beat_features(t, grid),
        raw[:, 0],
        raw[:, 1],
        raw[:, 14],
        raw[:, 55],
        raw[:, 56],
        raw[:, 57],
        raw[:, 15] - raw[:, 16],
        count[:, 0],
        count[:, 1],
        count[:, 2:].sum(1),
        dur @ np.log(DUR),
        dur.max(1),
        rel[np.minimum(len(z) - 1, nxt // 6)],
        role[ff],
        melody_log(melodic[ff]),
        envelope[ff],
        trans[ff],
        np.maximum(0, np.minimum(16, np.searchsorted(t, t + per * 4) - pos)),
        np.maximum(0, np.minimum(16, pos - np.searchsorted(t, t - per * 4))),
        *[pred[a, ff, 14] for a in range(3)],
        *[pred[a, ff, 0] for a in range(3)],
    ]
    for stop in forward:
        head.extend(
            [
                avg(power, ff, stop),
                avg(envelope, ff, stop),
                avg(hot, ff + 2, np.maximum(stop, ff + 2)),
                avg(strength, ff, stop),
                avg(trans, ff, stop),
                rel[stop],
                power[stop] - power[ff],
            ]
        )
    for k in (1, 2):
        head.extend(
            [
                role[ff[np.minimum(n - 1, pos + k)]],
                role[ff[np.maximum(0, pos - k)]],
                raw[np.minimum(n - 1, pos + k), 0],
            ]
        )
    # Only relative quantities and downstream emissions. No ground-truth grid.
    dur_ticks = ends - t[:, None]
    bins = np.clip(
        np.rint(np.log(np.maximum(1, dur_ticks) / DUR[0]) * 31 / np.log(DUR[-1] / DUR[0])), 0, 31
    ).astype(int)
    logd = np.log(np.maximum(1e-7, dur[pos[:, None], bins]))
    ins = np.searchsorted(t, ends)
    after = (times[ins] - ends) / per
    before = (ends - times[(ins - 1).clip(0)]) / per
    busy = ins - pos[:, None] - 1
    exact = after == 0
    margin = (nxt[:, None] - ends) / per
    off = np.minimum(len(z) - 1, fft + 3)
    prior = np.maximum(0, fft - 3)
    u = BEATS[None, :] + np.zeros((n, 1))
    rank = [
        np.log(u),
        np.log(np.maximum(1, dur_ticks)),
        np.cos(2 * np.pi * u),
        np.cos(np.pi * u),
        np.cos(4 * np.pi * u),
        np.cos(np.pi * 0.5 * u),
        *beat_features(ends, grid),
        logd,
        np.exp(logd),
        rel[fft],
        onset[fft],
        role[fft],
        z[fft, 56],
        z[fft, 57],
        *[maximum_filter1d(pred[a, :, 55], 3)[fft] for a in range(3)],
        np.minimum(8, busy),
        np.log1p(busy.clip(0)),
        exact,
        busy == 0,
        np.clip(margin, -2, 3),
        np.isclose(margin, 0, atol=0.04),
        np.minimum(abs(margin - 1), 1),
        np.minimum(abs(margin - 0.5), 1),
        np.minimum(3, after),
        np.minimum(3, before),
        np.minimum(1, abs(after - 0.5)),
        np.minimum(1, abs(after - 1)),
        np.cos(2 * np.pi * after),
        avg(envelope, prior, fft) - avg(envelope, fft, off),
        avg(power, prior, fft) - avg(power, fft, off),
        avg(power, ff[:, None], fft),
        avg(envelope, ff[:, None], fft),
        trans[fft],
        avg(hot, ff[:, None], fft),
        avg(strength, ff[:, None], fft),
        np.minimum(5.0, (max_tick - ends) / per),
    ]
    features = np.stack(head, axis=-1).astype("f")
    pairs = np.stack(rank, axis=-1).astype("f")
    if not (np.isfinite(features).all() and np.isfinite(pairs).all()):
        raise ValueError("non-finite acoustic data")
    return features, pairs, ends, valid


def melody_log(v):
    return np.log1p(v)
