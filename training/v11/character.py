"""Estimate relative difficulty tendencies. The labels are derived from suite levels."""

import json
from functools import lru_cache

import joblib
import numpy as np

from core import sha

from v11 import ROOT
from v11.song_features import character

LABELS = ("light", "middle", "intense")


def probabilities(model, features, track):
    x = np.asarray(features, dtype="f").reshape(1, -1)
    # The instrument class (tap or hold) has its own reference range.
    # Only the two extremes are modelled. Low-confidence calls may abstain.
    x = np.column_stack([x, np.full(len(x), float(track == "hold"))])
    forest = model["forest"]
    forest.n_jobs = 1
    tree = forest.predict(x)
    z = np.clip((x - model["center"]) / model["scale"], -4, 4)
    linear = model["linear"].predict_proba(z)
    weight = model["mixture"]
    return (tree * weight + linear * (1 - weight))[0]


@lru_cache(None)
def read_character():
    d = ROOT / "weights"
    info = json.loads((d / "character.json").read_bytes())
    path = d / "character.joblib"
    if info["sha256"] != sha(path.read_bytes()):
        raise ValueError("invalid character model")
    return joblib.load(path)


def describe(track, inputs, x):
    if track not in ("tap", "hold"):
        raise ValueError("invalid track")
    model = read_character()
    scores = probabilities(model, np.r_[inputs, character(x)], track)
    i = int(scores.argmax())
    return dict(
        tendency=LABELS[i] if scores[i] >= 0.55 else "uncertain",
        scores={k: round(float(v), 4) for k, v in zip(LABELS, scores, strict=True)},
        boundaries=model["thresholds"][track],
        basis="mean of three chart levels, relative to fitting quartiles",
        decision="descriptive only",
    )
