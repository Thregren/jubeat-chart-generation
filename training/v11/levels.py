"""Shared, track-centred audio regression with ordered three-level recommendations."""

import json
from functools import lru_cache

import joblib
import numpy as np

from core import sha

from v11 import ROOT
from v11.song_features import character

TRACKS = ("tap", "hold")
DIRECTIONS = {"casual": -1.25, "auto": 0.0, "challenge": 1.25}


def normalize(x, center, scale):
    return np.clip((np.asarray(x, dtype="f") - center) / scale, -4.0, 4.0)


def components(model, x, track):
    z = normalize(x, model[track]["center"], model["scale"])
    return model["trees"].predict(z), model["ridge"].predict(z)


def decode(model, track, parts, ridge_weight, stretch):
    a, b = parts
    means = model[track]["mean"]
    return means + stretch * model[track]["std"] * ((1 - ridge_weight) * a + ridge_weight * b)


def rank(choices, pred, direction="auto"):
    """Snap to one observed rating triplet. Direction changes are slot-wise monotone."""
    y = np.asarray(pred, float)
    if direction not in DIRECTIONS or y.shape != (3,) or not np.isfinite(y).all():
        raise ValueError("invalid direction or level prediction")
    candidates = np.asarray(choices, float)
    if (
        candidates.ndim != 2
        or candidates.shape[1] != 3
        or not len(candidates)
        or not np.all((candidates >= 1.0) & (candidates <= 10.9))
        or not np.all(np.diff(candidates, axis=1) >= 0)
    ):
        raise ValueError("unordered level vocabulary")
    first = candidates[np.square(candidates - y).sum(1).argmin()]
    move = DIRECTIONS[direction]
    if move:
        candidates = candidates[((candidates - first) * move >= 0).all(1)]
        distinct = candidates[np.any(candidates != first, axis=1)]
        if len(distinct):
            candidates = distinct
    costs = np.square(candidates - (y + move)).sum(1)
    best = int(costs.argmin())
    picked = [best]
    # Alternatives must remain playable sets in the requested direction.
    # Prefer alternatives covering different rating ranges.
    for _ in range(min(2, len(candidates) - 1)):
        dist = np.abs(candidates[:, None, :] - candidates[picked]).max(2).min(1)
        value = costs - 1.3 * np.minimum(dist, 2)
        value[picked] = np.inf
        picked.append(int(value.argmin()))
    return candidates[picked]


@lru_cache(None)
def read_regressor():
    root = ROOT / "weights"
    meta = json.loads((root / "levels.json").read_bytes())
    p = root / "levels.joblib"
    if sha(p.read_bytes()) != meta["sha256"]:
        raise ValueError("incorrect shared level weights")
    m = joblib.load(p)
    m["trees"].n_jobs = 1
    return m


def infer(model, track, features, direction="auto"):
    if track not in TRACKS:
        raise ValueError("unknown track")
    x = np.asarray(features, "f")
    if x.shape != model["scale"].shape or not np.isfinite(x).all():
        raise ValueError("expected finite audio features")
    parts = components(model, x[None], track)
    pred = decode(model, track, parts, **model["policy"][track])[0]
    return rank(model[track]["vocab"], pred, direction).tolist(), pred.round(3).tolist()


def from_audio(track, stats, x, direction="auto"):
    return infer(read_regressor(), track, np.r_[stats, character(x)], direction)


def recommend_levels(track, stats, x, direction="auto", original=False):
    """Use the shared predictor only where it passed the paired evaluation."""
    if track not in TRACKS or direction not in DIRECTIONS:
        raise ValueError("unknown track or direction")
    if track == "tap" and not original:
        return (*from_audio(track, stats, x, direction), "shared-tap")
    from profiles import recommend

    return (*recommend(track, stats, direction), "v1")
