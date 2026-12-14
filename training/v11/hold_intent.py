"""Constrained, explicit requests before locking the hold plan for panel placement."""

from bisect import bisect_left
from itertools import combinations

import numpy as np

from core import SLOTS

from rules import even
from v11.hold_features import build
from v11.hold_moves import ARROW_CONTROLS, LONG_CONTROLS, opportunities
from v11.hold_net import load_heads, predict
from v11.texture import space

SCENES = LONG_CONTROLS - ARROW_CONTROLS


def acoustic_scores(plan, pred, x):
    s = SLOTS.index(plan["slot"])
    head, pairs, ends, valid = build(
        pred, x, s, plan["level"], plan["grid"], plan["frames"], plan["times"], plan["end"]
    )
    h, d = predict(load_heads(), head, pairs, valid)
    return h[:, 0], d, ends, valid


def limits(plan):
    t = np.asarray(plan["times"])
    counts = np.asarray(plan["counts"])
    rel = plan["releases"]
    n = np.array(list(map(len, rel)))
    active = np.cumsum(n) - np.searchsorted(sorted(e for r in rel for e in r), t, side="right")
    return active, active + counts - n


def valid_change(p, rel):
    base, contacts = limits(p)
    capacity = 2 if p["slot"] == "BSC" else (3 if p["level"] < 9 else 5)
    test, hands = limits(dict(p, releases=rel))
    if (test > np.maximum(capacity, base)).any() or (hands > np.maximum(4, contacts)).any():
        return False
    try:
        space(np.asarray(p["times"]), np.asarray(p["counts"]), rel)
    except ValueError:
        return False
    return True


def windows(p, key, eligible, original, ends):
    t = p["times"]
    n = p["counts"]
    period = p["grid"]["period"]
    gap = 85 if p["slot"] == "BSC" else 42
    if key in ("hold_line", "hold_alternate", "two_sides", "relay_lr"):
        group = 3 if key in ("hold_line", "hold_alternate") else 2
        span = 2.08 if group == 3 else 4.0
        times = [t[i] for i in eligible]
        top = np.searchsorted(times, np.asarray(times) + period * span, side="right")
        for pos, i in enumerate(eligible):
            for tail in combinations(eligible[pos + 1 : top[pos]], group - 1):
                frames = (i, *tail)
                if original.isdisjoint(frames) or any(
                    j in original and j not in frames for j in range(i, tail[-1])
                ):
                    continue
                if any(t[b] - t[a] < gap for a, b in zip(frames, tail)):
                    continue
                second = t[frames[1]]
                first = next(
                    (
                        (loss, e)
                        for loss, e in ends[i]
                        if (key != "relay_lr" or e == second) and (key != "two_sides" or e > second)
                    ),
                    None,
                )
                if first is None:
                    continue
                result = (first, *(ends[j][0] for j in tail))
                yield frames, result
        return
    for i in eligible:
        for penalty, e in ends[i]:
            j = bisect_left(t, e)
            if key == "hold_opposite":
                if 4 <= j - i - 1 <= 7 and not any(a in original or n[a] != 1 for a in range(i + 1, j)):
                    yield (i,), ((penalty, e),)
                    break
            elif key == "hold_slide":
                for a in range(i + 1, j - 2):
                    ds = (t[a + 1] - t[a], t[a + 2] - t[a + 1])
                    if (
                        max(ds) <= 65
                        and even(ds)
                        and n[a : a + 3] == [1, 1, 1]
                        and original.isdisjoint((a, a + 1, a + 2))
                    ):
                        yield (i,), ((penalty, e),)
                        break
                else:
                    continue
                break


def propose(plan, key, scores, shared=frozenset()):
    """Prefer the existing plan. Exchange at most two solo roles when the music supports it."""
    if key not in SCENES or plan["track"] != "hold" or any(opportunities(plan, key)):
        return plan
    t = np.asarray(plan["times"])
    original = plan["releases"]
    held = {i for i, r in enumerate(original) if r}
    singles = {i for i in held if len(original[i]) == plan["counts"][i] == 1}
    if not singles:
        return plan
    h, d, ends, valid = scores
    options = {}
    strength = {}
    for i, k in enumerate(plan["counts"]):
        if k != 1 or (i not in singles and h[i] < -3.0):
            continue
        costs = {}
        if i in singles:
            costs[original[i][0]] = 0.0
        best = d[i].max()
        for j in np.flatnonzero(valid[i] & (d[i] >= best - 2.0)):
            e = int(ends[i, j])
            if not t[i] < e < plan["end"]:
                continue
            cost = float(best - d[i, j]) + 0.55 * (i in singles)
            costs[e] = min(cost, costs.get(e, np.inf))
        if costs:
            options[i] = sorted((cost, e) for e, cost in costs.items())
            strength[i] = float(h[i])
    gap = 85 if plan["slot"] == "BSC" else 42
    period = plan["grid"]["period"]
    proposals = []
    for ix, choices in windows(plan, key, list(options), held, options):
        add = [i for i in ix if i not in held]
        if len(add) > 2 or any(min(abs(t[i] - t[j]) for j in held) < gap for i in add):
            continue
        donors = []
        for j in singles.difference(ix):
            distance = abs(t[j] - t[ix[0]]) / period
            if distance > 48:
                continue
            penalty = 1.7 * ((int(t[j]), original[j][0]) in shared)
            donors.append((float(h[j]) + 0.04 * distance + penalty, j))
        if len(add) > len(donors):
            continue
        loss = sum(a for a, b in choices)
        displaced = sorted(donors)[: len(add)]
        if add:
            confidence = sum(float(h[j]) for _, j in displaced) - sum(strength[i] for i in add)
            if confidence > 2.5 * len(add):
                continue
            loss += 1.25 * len(add) + max(
                -0.5, sum(cost for cost, _ in displaced) - sum(strength[i] for i in add)
            )
        updates = [(j, 0) for _, j in displaced]
        for i, (_, e) in zip(ix, choices, strict=True):
            if original[i] != [e]:
                if original[i] and (int(t[i]), original[i][0]) in shared:
                    loss += 1.7
                updates.append((i, e))
        if updates:
            proposals.append((loss, ix, updates))
    for loss, ix, updates in sorted(proposals)[:100]:
        rel = original.copy()
        for j, e in updates:
            rel[j] = [e] if e else []
        q = dict(plan, releases=rel)
        if not valid_change(plan, rel) or not any(opportunities(q, key)):
            continue
        if sorted(map(len, rel)) != sorted(map(len, original)):
            raise ValueError("a requested move changed the hold count")
        q["hold_intent"] = dict(
            tag=key,
            frames=list(ix),
            changes=[dict(tick=int(t[j]), before=original[j], after=rel[j]) for j, _ in updates],
        )
        # These links depend on the previous long-note counts. Recompute them before routing.
        q.pop("link_pool", None)
        q.pop("bar_pool", None)
        return q
    return plan


def prepare(plans, controls, pred, x):
    """Intent conditioning is opt-in and is complete before any guide is placed."""
    out = []
    for p in plans:
        key = controls.get(p["slot"])
        if p["track"] == "hold" and key in SCENES and not any(opportunities(p, key)):
            shared = {
                (a, e)
                for q in plans
                if q["slot"] != p["slot"]
                for a, ends in zip(q["times"], q["releases"], strict=True)
                for e in ends
            }
            p = propose(p, key, acoustic_scores(p, pred, x), shared)
        out.append(p)
    return out
