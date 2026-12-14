"""Structured decoding of onset, duration and simultaneous long-note classes."""

import numpy as np
from scipy.special import expit, log_softmax

from v11.hold_features import build, candidates
from v11.hold_net import load_heads, predict


def plan_holds(
    t,
    n,
    grid,
    slot,
    level,
    seconds,
    limit_tick,
    prior,
    h,
    d,
    rng,
    temperature=0.52,
    blend=0.65,
    sync_cost=0.0,
    crush_cost=0.0,
    budget_shift=1.0,
    space=0.0,
    tail_boost=0.0,
    mixed_bias=0.0,
    trace=None,
    coordinate=None,
):
    ends, valid = candidates(t, grid, limit_tick)
    feasible = valid.any(1)
    if not feasible.any():
        raise ValueError("no sustained interval within track bounds")
    # Blend expected event density with the audio prediction. Lock all timers
    # before panel placement, with one common end for simultaneous held heads.
    expected = prior["rates"][2] * seconds
    predicted = float(expit(h[:, 0]).sum())
    predicted = np.clip(predicted, 0.40 * expected, 2.0 * expected)
    budget = int(round(budget_shift * (blend * expected + (1.0 - blend) * predicted)))
    budget = int(np.clip(budget, 1, max(1, len(t) // 3)))
    max_active = 2 if slot == 0 else (3 if level < 9 else 5)
    out = [[] for _ in t]
    busy = []
    onset_score = h[:, 0] + 0.17 * rng.gumbel(size=len(t))
    if space:
        ahead = np.diff(np.r_[t, limit_tick]) / grid["period"]
        onset_score += space * np.clip(np.log2(ahead + 0.016), -2, 2.8)
    choice = h[:, 1:5] + rng.gumbel(size=(len(t), 4)) * 0.98
    mixture = rng.random(len(t))
    dur = log_softmax(d, axis=1)
    dur += rng.gumbel(size=d.shape) * temperature
    if tail_boost:
        dur += tail_boost * np.clip(np.log2((ends - t[:, None]) / 300.0), -1, 1.5)
    if sync_cost:
        dur -= sync_cost * np.isin(ends, t)
    if crush_cost:
        upcoming = np.r_[t[1:], limit_tick]
        dur -= crush_cost * (ends > upcoming[:, None])
    dur[~valid] = -1e6
    ordered = np.argsort(-np.where(feasible, onset_score, -np.inf))
    for i in ordered:
        if len(busy) >= budget or not feasible[i]:
            break
        start = int(t[i])
        if any(abs(a - start) < (85 if slot == 0 else 42) for a, b, k in busy):
            continue
        chord = 1 + int(choice[i].argmax())
        # A policy may reorder musical endpoints. Keep the acoustic losses
        # in the trace independent of which other heads were already chosen.
        ranks = coordinate(start, ends[i], dur[i], busy) if coordinate and busy else dur[i]
        for q in np.argsort(-ranks)[:6]:
            if not valid[i, q]:
                break
            end = int(ends[i, q])
            overlap = [(a, b, k) for a, b, k in busy if b > start and a < end]
            active = max(
                sum(k for a, b, k in overlap if a <= now < b)
                for now in [start] + [a for a, b, k in overlap if a > start]
            )
            if active >= max_active:
                continue
            nh = min(chord, max_active - active)
            if not nh:
                continue
            busy.append((start, end, nh))
            out[i] = [end] * nh
            if trace is not None:
                trace[start] = {
                    int(ends[i, u]): float(dur[i, q] - dur[i, u]) for u in np.flatnonzero(valid[i])
                }
            # Most easy long chords are all holds. Do not convert random
            # simultaneous taps into mixed heads at every sustained chord.
            mixed = mixture[i] < expit(h[i, 5] + mixed_bias)
            n[i] = min(4, max(nh + 1, int(n[i]))) if mixed else nh
            break
    if not busy:
        raise ValueError("no feasible sustained passage")
    return out


def infer(
    t,
    ff,
    n,
    pred,
    x,
    pr,
    grid,
    s,
    levels,
    max_tick,
    rng,
    models=None,
    *,
    scores=None,
    adapt=None,
    **opts,
):
    head, pairs, ends, valid = build(pred, x, s, levels[s], grid, ff, t, max_tick)
    h, d = predict(models or load_heads(), head, pairs, valid)
    if scores is not None:
        scores[s] = (h[:, 0], d, ends, valid)
    if adapt is not None:
        h, d, opts = adapt(t, grid, s, len(x) / 50, pr, h, d, ends, valid, opts)
    return plan_holds(t, n, grid, s, levels[s], len(x) / 50, max_tick, pr, h, d, rng, **opts)
