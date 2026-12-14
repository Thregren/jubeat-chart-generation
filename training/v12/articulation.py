"""Balance EXT accompaniment using the spread of plausible releases."""

import numpy as np
from scipy.special import softmax


def response(confidence, level):
    """Leave the middle range alone. Increase the effect gradually by grade."""
    difference = min(0.0, confidence - 0.44) + max(0.0, confidence - 0.52)
    strength = min(1.0, max(-1.0, difference / 0.14))
    return strength * min(1.0, max(0.0, (level - 7.5) / (9.6 - 7.5)))


def refine(times, end, heads, raw, tails, ends, valid, expected, level, parts, cost):
    """Adjust the private tail scores and return the evidence used.

    A single legal release would appear certain even with no musical
    evidence. Estimate the song's concentration only at strong heads with
    a choice. The prior sets the sample size, independently of any extra
    heads added later to form a phrase.
    """
    rows = np.flatnonzero(valid.sum(1) > 1)
    if level <= 7.5 or not len(rows):
        return None, 0.0
    probabilities = softmax(np.where(valid[rows], raw[rows], -np.inf), axis=1)
    maxima = probabilities.max(axis=1)
    take = np.argsort(-heads[rows], kind="stable")[: max(1, round(expected))]
    confidence = float(maxima[take].mean())
    amount = response(confidence, level)
    if not amount:
        return confidence, amount

    # A confident song can still have locally ambiguous notes. Apply the
    # correction there, protecting clear endings and measured handoffs.
    weight = np.zeros(len(times))
    weight[rows] = np.clip((0.90 - maxima.astype(float)) / (0.90 - 0.60), 0, 1)
    for _, frames in parts:
        weight[list(frames[:-1])] = 0.0

    # Use the same duration and crossing features as v11.sustain. Bound the
    # crossing correction symmetrically when a grade is already near its floor.
    duration = np.clip(np.log2(np.maximum(1, ends - times[:, None]) / 300), -1, 1.5)
    crosses = ends > np.r_[times[1:], end][:, None]
    room = max(0.0, cost - 0.25)
    crossing = min(room, max(-room, 0.45 * amount))
    boost = amount * (0.75 if amount > 0 else 0.45)
    shift = boost * duration + crossing * crosses
    tails += np.where(valid, weight[:, None] * shift, 0.0)
    return confidence, amount
