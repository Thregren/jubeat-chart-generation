"""Frozen v1 onset network, phase refinement and conditional release decoding."""

import numpy as np
from scipy.special import expit

from core import SEED, SLOTS

from arrange import budget_capacity, choose_sizes, schedule
from profiles import profile
from v11.cadence import align
from v11.meter import improve_grid
from v11.sustain import infer

# Selected on the internal scorer folds of the 169 fitting suites only.
RELEASE_POLICY = dict(
    temperature=0.35, sync_cost=0.5, crush_cost=1.0, space=0.8, mixed_bias=-0.55, tail_boost=0.45
)


def plan_suite(
    pred,
    ctx,
    x,
    flux,
    levels,
    track,
    uid,
    max_tick,
    seed=SEED,
    models=None,
    policy=None,
    balance=None,
    scheduler=None,
    hold_scores=None,
    allocate=None,
):
    if track not in ("tap", "hold") or len(levels) != 3 or not all(1 <= v <= 10.9 for v in levels):
        raise ValueError("invalid track or difficulty range")
    if np.any(np.diff(levels) < 0):
        raise ValueError("unordered levels")
    grid = improve_grid(pred, flux)
    if scheduler is None:
        frames, times = schedule(pred, x, grid, track, levels, max_tick)
        revisions = {}
    else:
        frames, times, revisions = scheduler(pred, x, flux, grid, track, levels, max_tick)
    plans = []
    traces = [{}, {}, {}]
    for s, slot in enumerate(SLOTS):
        rng = np.random.default_rng([seed, uid, s])
        ff, t = frames[s], times[s]
        pr = profile(track, slot, float(levels[s]))
        k = choose_sizes(pred[s, ff], pr["counts"], levels[s], rng)
        if s in revisions:
            ff, t, k, pickups = revisions[s](k)
        releases = [[] for _ in t]
        if track == "hold":
            settings = policy(slot, float(levels[s])) if callable(policy) else policy
            releases = infer(
                t,
                ff,
                k,
                pred,
                x,
                pr,
                grid,
                s,
                levels,
                max_tick,
                rng,
                models,
                scores=hold_scores,
                trace=traces[s],
                **(RELEASE_POLICY if settings is None else settings),
            )
        if allocate is None:
            time, counts, ends, keep = budget_capacity(t, k, releases)
        else:
            accent = pred[s, ff, 4] - pred[s, ff, 3]
            (time, counts, ends, keep), reservation = allocate(t, k, releases, accent)
        if hold_scores is not None and len(time) != len(t):
            # The endpoint grid was computed on all proposed attacks.
            # Recompute if capacity changed that grid.
            hold_scores.pop(s, None)
        if not time or (track == "hold") != any(ends):
            raise ValueError("lost required events")
        ids = ff[keep]
        item = dict(
            id=3 * uid + s + 1,
            track=track,
            slot=slot,
            level=float(levels[s]),
            times=time,
            counts=counts,
            releases=ends,
            frames=ids,
            grid=grid,
            end=int(max_tick),
            tag_scores=expit(pred[s, ids, 58:66]),
            accent=pred[s, ids, 4] - pred[s, ids, 3],
            onset_confidence=pred[s, ids, 1],
        )
        if ctx is not None:
            item["context"] = ctx[s, ids].astype("f")
        if allocate is not None:
            item["reservation"] = reservation
        if s in revisions:
            if len(time) != len(t):
                raise ValueError("a timing repair displaced another attack")
            item["pickups"] = pickups
        plans.append(item)
    if track == "hold":
        align(plans, traces, 0.25)
        if balance is not None:
            plans = [balance(p, trace) for p, trace in zip(plans, traces, strict=True)]
    return plans
