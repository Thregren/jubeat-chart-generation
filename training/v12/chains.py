"""Rhythmic groups of sustained heads. All proposed attacks already exist."""

from bisect import bisect_left

import numpy as np

from core import SLOTS

from compound import holds
from rules import Chart, even
from v11.hold_intent import SCENES, acoustic_scores, valid_change
from v11.hold_moves import LONG_CONTROLS, guide, opportunities
from v11.motifs import CONTROLLED
from v11.phrases import bar_links, links, normalized
from v12 import COOLDOWN, GRACE
from v12.budget import prepare_holds
from v12.curve import curve
from v12.intensity import SYNC, WINDOW, limits


def windows(plan, *, longest=4):
    """Three or more nearly even steps, normally on consecutive attacks.

    An expert phrase can have intervening taps. Never skip another long
    head or an accent in order to complete the figure.
    """
    t = np.asarray(plan["times"])
    per = plan["grid"]["period"]
    solo = np.asarray(plan["counts"]) == 1
    held = np.array(list(map(bool, plan["releases"])), int)
    if not held.any() or len(t) < 3:
        return
    bad = np.r_[0, (~solo).cumsum()]
    starts = np.r_[0, held.cumsum()]
    expert = plan["slot"] == "EXT" and plan["level"] >= 8
    floor = 85 if plan["slot"] == "BSC" else 42
    max_moves = min(4, max(2, int(held.sum()) // 6))
    for interval in (per, per / 2):
        if interval + 5 < floor:
            continue
        # Search in musical time. The number of offbeat taps in consecutive
        # beats need not match, even within a strictly regular long phrase.
        target = t[:, None] + np.arange(longest) * interval
        right = np.searchsorted(t, target).clip(0, len(t) - 1)
        left = (right - 1).clip(0)
        nearest = np.where(abs(t[right] - target) < abs(t[left] - target), right, left)
        gaps = np.diff(t[nearest], axis=1)
        close = (abs(gaps - interval) <= min(5, 0.05 * per)) & (gaps >= floor)
        for size in range(longest, 2, -1):
            ix = nearest[:, :size]
            end = ix[:, -1]
            good = close[:, : size - 1].all(1) & (bad[end + 1] == bad[:-1])
            if not expert:
                good &= end - ix[:, 0] == size - 1
            else:
                good &= (np.diff(ix, axis=1) <= 4).all(1)
            anchors = max((size + 2) // 3, size - max_moves)
            known = held[ix].sum(1)
            good &= (known >= anchors) & (known == starts[end + 1] - starts[:-1])
            for i in np.flatnonzero(good):
                steps = gaps[i, : size - 1]
                if even(steps) and np.ptp(steps) <= 5:
                    yield tuple(map(int, ix[i]))


def ends_for(plan, ix, scores):
    """Score attack-aligned tails for the first steps and a free final duration."""
    head, logits, ends, valid = scores
    times = plan["times"]
    cost, chosen = 0.0, []
    for pos, i in enumerate(ix):
        old = plan["releases"][i]
        last = pos == len(ix) - 1
        stop = plan["end"] - 1 if last else times[ix[pos + 1]]
        if old and old[0] <= stop:
            chosen.append(old[0])
            continue
        if last:
            run, _ = limits(plan["slot"], plan["level"])
            # Do not turn the new final note into a hidden extra voice.
            for j in range(i + 1, min(len(times), i + run + 2)):
                if plan["releases"][j] or j == i + run + 1:
                    stop = times[j]
                    break
        if not old and head[i] < -3.25:
            return None
        ok = valid[i] & (ends[i] <= stop)
        if not ok.any():
            return None
        best = float(logits[i, valid[i]].max())
        handoff = (ends[i] == stop) & (not last)
        weight = logits[i] + 0.18 * handoff
        choice = int(np.argmax(np.where(ok, weight, -np.inf)))
        loss = best - float(logits[i, choice])
        if loss > 2.15:
            return None
        chosen.append(int(ends[i, choice]))
        cost += loss + 0.55 * bool(old) - 0.12 * handoff[choice]
    return chosen, float(cost)


def load_windows(plan, releases):
    """Number of fresh buttons under a hold in each trailing eight seconds."""
    t = np.asarray(plan["times"])
    n = np.array([len(row) for row in releases])
    ends = sorted(e for row in releases for e in row)
    active = np.cumsum(n) - n > np.searchsorted(ends, t + SYNC, side="right")
    total = np.r_[0, np.cumsum(active * plan["counts"])]
    return total[1:] - total[np.searchsorted(t, t - WINDOW, side="right")]


def propose(plan, scores, shared=(), *, key="hold_line", choices_at=None):
    """Trade a few nearby solo roles for a supported rhythmic figure.

    The role count, all onset times, all chord sizes, paired accents and
    previously shared long intervals remain fixed. Compare full passages
    against the regular hand budget before returning an alternative.
    """
    t, old, k = plan["times"], plan["releases"], plan["counts"]
    if plan["track"] != "hold" or plan.get("hold_intent"):
        return None
    head = scores[0]
    period = plan["grid"]["period"]
    donors = [i for i, r in enumerate(old) if k[i] == 1 and r and (t[i], r[0]) not in shared]
    floor = 85 if plan["slot"] == "BSC" else 42
    choices = []
    cap = 7 if key == "hold_alternate" else 4
    starts = {t[i] for i, row in enumerate(old) if row}
    tails = {row[0] for row in old if row}
    busy = {i for i in donors if bisect_left(t, old[i][0] - SYNC) > i + 4}
    allowance = None
    for ix in windows(plan, longest=cap) if choices_at is None else choices_at:
        add = [i for i in ix if not old[i]]
        start, end = t[ix[0]], t[ix[-1]]
        options = ends_for(plan, ix, scores)
        if options is None:
            continue
        proposed, loss = options
        if any(
            old[i] and old[i][0] != e and (t[i], old[i][0]) in shared
            for i, e in zip(ix, proposed, strict=True)
        ):
            continue
        before = bisect_left(t, start - floor + 1)
        after = bisect_left(t, end + floor)
        if any(old[before : ix[0]]) or any(old[ix[-1] + 1 : after]):
            continue
        spare = []
        for i in donors if add else ():
            distance = max(start - t[i], t[i] - end) / period
            if not 0 < distance <= 48:
                continue
            tied = t[i] in tails or old[i][0] in starts
            priority = float(head[i]) + 0.04 * distance + 0.45 * tied + 0.7 * (i in busy)
            spare.append((priority, i))
        if len(spare) < len(add):
            continue
        displaced = sorted(spare)[: len(add)]
        difference = sum(float(head[i]) for _, i in displaced) - sum(float(head[i]) for i in add)
        if difference > 2.5 * len(add):
            continue
        changes = {j: [] for _, j in displaced}
        for i, e in zip(ix, proposed, strict=True):
            if old[i] != [e]:
                changes[i] = [e]
        loss += 1.25 * len(add) + max(
            -0.5, sum(value for value, _ in displaced) - sum(float(head[i]) for i in add)
        )
        # Compare evidence per step. A sustained run of four or five
        # regular accents should not always lose to its cheapest triplet.
        loss *= 3 / len(ix)
        loss += 0.40 * (ix[1] - ix[0] > 1) - 0.92 * (len(ix) - 3)
        if choices_at is not None:
            loss += 1.5 * (0.6 - choices_at[ix])
        choices.append((loss, ix, changes))
    for loss, ix, changes in sorted(choices, key=lambda x: x[:2])[:24]:
        rel = old.copy()
        for j, target in changes.items():
            rel[j] = target
        if not valid_change(plan, rel):
            continue
        # Do not use a pending release to conceal extra work at either end.
        if any(row and row[0] > t[ix[0]] + SYNC for row in rel[: ix[0]]):
            continue
        intent = dict(
            frames=list(ix),
            changes=[
                dict(tick=int(t[i]), before=old[i], after=value) for i, value in sorted(changes.items())
            ],
        )
        variant = dict(plan, releases=rel, hold_intent=intent)
        if changes:
            if allowance is None:
                _, peak = limits(plan["slot"], plan["level"])
                allowance = np.maximum(peak, load_windows(plan, old))
            if (load_windows(plan, rel) > allowance).any():
                continue
            try:
                variant = prepare_holds(variant)
            except ValueError:
                # A suggested exchange can run out of cooldown capacity
                # with the longer release margin. Retain the original.
                continue
            if variant["counts"] != k or variant["releases"] != rel:
                continue
        if any(j not in variant.get("paired_accents", ()) for j in plan.get("paired_accents", ())):
            continue
        return variant, float(loss)
    return None


def responses(plan, ix):
    """Other statements of the same figure need supporting musical context.

    A matching meter alone is insufficient. Keep a full panel cooldown
    between passages so a repeated figure can reuse the original panels.
    """
    if "context" not in plan:
        return {}
    t = np.asarray(plan["times"])
    per = plan["grid"]["period"]
    z = normalized(plan["context"])
    found = {}
    for other in windows(plan, longest=len(ix)):
        if len(other) != len(ix):
            continue
        a, b = sorted((ix, other), key=lambda seq: seq[0])
        if t[b[0]] - t[a[0]] < max(1200, 5.5 * per) or t[b[0]] - t[a[-1]] < COOLDOWN:
            continue
        if any(e + GRACE >= t[b[0]] for e in plan["releases"][a[-1]]):
            continue
        delta = t[list(other)] - t[list(ix)]
        beats = float(np.median(delta)) / per
        if np.ptp(delta) > 8 or abs(beats - round(beats)) > 0.10:
            continue
        sim = (z[list(other)] * z[list(ix)]).sum(1)
        if sim.min() >= 0.12 and sim.mean() >= 0.46:
            found[other] = float(sim.mean())
    return found


def answer(first, scores, shared, limit):
    """Try one musically supported return without borrowing the first figure."""
    intent = first["hold_intent"]
    frames = intent["frames"]
    options = responses(first, frames)
    if not options:
        return first
    held = first["releases"]
    t = first["times"]
    protected = set(shared) | {(t[i], held[i][0]) for i in frames}
    spent = {v["tick"] for v in intent["changes"] if not v["after"]}
    budget = min(5, sum(bool(row) for row in held) // 5)
    choices = {
        ix: sim
        for ix, sim in options.items()
        if not any(t[i] in spent for i in ix) and len(spent) + sum(not held[i] for i in ix) <= budget
    }
    base = first.copy()
    base.pop("hold_intent")
    trial = propose(base, scores, protected, key=intent["tag"], choices_at=choices)
    if trial is None or trial[1] > limit:
        return first
    q, loss = trial
    second = q["hold_intent"]
    ix = second["frames"]
    a, b = sorted((frames, ix), key=lambda seq: seq[0])
    if q["releases"][a[-1]][0] + GRACE >= t[b[0]]:
        return first
    q["hold_intent"] = dict(
        intent,
        answer=ix,
        similarity=round(choices[tuple(ix)], 4),
        answer_cost=round(loss, 4),
        changes=intent["changes"] + second["changes"],
    )
    return q


def line_share(slot, target):
    """Compensate for the higher chance of spontaneous left-right alternation."""
    mass = target["line"] + target["alternate"]
    if not mass:
        return 0.0
    weight = 1.45 if slot == "EXT" else 2.0
    adjusted = weight * target["line"]
    return adjusted / (adjusted + target["alternate"])


def prepare(plans, prediction, features, seed, *, scores=None):
    """Offer one supported chain alongside the ordinary arrangement.

    The decision to try a phrase is independent of the target chart. Use
    the per-grade prevalence to admit weaker evidence only where this
    figure is common. Purely random placements never create an attack.
    """
    for p in plans:
        if p["track"] != "hold" or p["level"] < 4 or not any(windows(p)):
            continue
        target = curve(p["slot"], p["level"])
        mass = target["line"] + target["alternate"]
        if mass < 0.02:
            continue
        shared = {
            (t, e)
            for other in plans
            if other is not p
            for t, row in zip(other["times"], other["releases"], strict=True)
            for e in row
        }
        rng = np.random.default_rng([seed, p["id"], 519])
        key = "hold_line" if rng.random() < line_share(p["slot"], target) else "hold_alternate"
        cached = (scores or {}).get(SLOTS.index(p["slot"]))
        local = cached or acoustic_scores(p, prediction, features)
        trial = propose(p, local, shared, key=key)
        if trial is None:
            continue
        q, loss = trial
        limit = min(6.5, 3.0 + 7.0 * mass)
        if loss > limit:
            continue
        q["hold_intent"].update(tag=key, automatic=True, evidence_cost=round(loss, 4))
        q = answer(q, local, shared, limit)
        q.update(link_pool=links(q, features), bar_pool=bar_links(q, features))
        p["chain_option"] = q


def reserve(plan, ix):
    """Avoid spending a designated single on an accent, copied bar or tap motif."""
    space = list(plan["hand_room"])
    for j in ix:
        if plan["counts"][j] != 1:
            raise ValueError("a sustained gesture must use single attacks")
        space[j] = 1
    return dict(plan, reserved_frames=tuple(ix), hand_room=space)


def variation(plan, candidate, key, seed, decorate):
    """Keep ordinary alternatives. Explicit controls always take priority."""
    p = dict(plan, candidate=candidate)
    if key in SCENES:
        choices = list(opportunities(p, key))
        if choices:
            p = reserve(p, choices[candidate % len(choices)])
    if key is None and candidate % 4 and "chain_option" in plan:
        q = dict(plan["chain_option"], candidate=candidate)
        intent = q["hold_intent"]
        frames = intent["frames"]
        echo = intent.get("answer", [])
        v = decorate(reserve(q, frames + echo), seed=seed)
        v = guide(v, intent["tag"], seed, frames=frames)
        if "hold_hint" in v and echo:
            first = np.r_[0, np.cumsum(v["counts"])]
            shape = [v["guide"][first[i]] for i in frames]
            reply = guide(v, intent["tag"], seed, frames=echo, pattern=shape)
            if reply is not v:
                return dict(reply, hold_hint=dict(v["hold_hint"], answer=echo))
        elif "hold_hint" in v:
            return v
    v = decorate(p, request=key if key in CONTROLLED else None, seed=seed)
    return guide(v, key, seed) if key in LONG_CONTROLS else v


def realized(chart, plan):
    """Credit only actual, correctly located gestures surviving the hand solver."""
    intent = plan.get("hold_intent", {})
    if not intent.get("automatic"):
        return 0
    z = Chart(chart)
    holds(z)
    actual = {(a, b) for k, a, b, _ in z.events if k == intent["tag"]}
    times = plan["times"]
    return sum(
        (times[a], times[b]) in actual
        for ix in (intent["frames"], intent.get("answer", []))
        for a, b in zip(ix, ix[2:])
    )
