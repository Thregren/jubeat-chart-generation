"""Load while holding, distinguished from physical reach and from total notes."""

from bisect import bisect_left
from collections import deque
from itertools import groupby
from math import log2

import numpy as np

from v12 import GRACE
from v12.curve import curve
from v12.hands import SIDE

# The two left columns and the two right columns approximate hand preference.
# A release within 10 ms is measured as a hand-off, not a second attack inside.
SYNC = 3
WINDOW = 8 * 300
# Count the second or third action taken by a still-anchored hand.
TWO_HITS = 60
THREE_HITS = 135


def sides(mask):
    return int(bool(mask & SIDE)) | (int(bool(mask & ~SIDE)) << 1)


def load(notes, poses=(), *, occupied_times=None):
    """Count once per attack, even with several held fingers or a new chord.

    'same_side' is directly observable on official charts. 'same_hand' needs
    a feasible witness and can differ because the other hand can cross over.
    """
    out = dict(
        during=0,
        chord_during=0,
        linked_doubles=0,
        same_side=0,
        both_sides=0,
        release_side=0,
        peak_inside_keys=0,
        peak_same_side=0,
        pairs_with_work=0,
        same_side_pairs=0,
        same_hand=0 if poses else None,
        rapid_same_hand=0 if poses else None,
    )
    hands = {t: (left, right) for t, left, right, _ in poses}
    history = {}
    active = []
    recent = deque()
    current = 0
    durations = []
    pair_end, pair_side = 0, 0
    previous_double = None
    for t, group in groupby(sorted(notes, key=lambda n: n[0]), key=lambda n: n[0]):
        hits = list(group)
        keys = sum(1 << p for _, p, _, _ in hits)
        active = [a for a in active if a[1] >= t - SYNC]
        held = sum(1 << p for p, e, _ in active if e > t + SYNC)
        ending = sum(1 << p for p, e, _ in active if e <= t + SYNC)
        down = sides(keys)
        # Consecutive double accents played under the very same anchor.
        # A new anchor, intervening single, or mixed head breaks the pair.
        if held and len(hits) == 2 and all(not e for _, _, e, _ in hits):
            continuing = {(p, e) for p, e, _ in active if e > t + SYNC}
            if previous_double is not None:
                last, anchors = previous_double
                out["linked_doubles"] += int(t - last <= 135 and bool(anchors & continuing))
            previous_double = t, continuing
        else:
            previous_double = None
        # Only the first later attack counts for a pair, regardless of the
        # number of taps played under it. Exclude mixed tap/hold chords.
        if pair_end > t + SYNC:
            out["pairs_with_work"] += 1
            out["same_side_pairs"] += int(pair_side != 3)
        pair_end = min(hits[0][2], hits[1][2]) if len(hits) == 2 else 0
        pair_side = down
        out["release_side"] += int(bool(sides(ending) & down))
        if held:
            out["during"] += 1
            out["chord_during"] += int(len(hits) > 1)
            out["both_sides"] += int(sides(held) == 3)
            out["same_side"] += int(bool(sides(held) & down))
            if poses:
                occupied = rapid = False
                for p, end, _ in active:
                    if end <= t + SYNC or not any(
                        (hand >> p & 1) and (hand & keys) for hand in hands[t]
                    ):
                        continue
                    occupied = True
                    previous = history[p]
                    if previous and (
                        t - previous[-1] <= TWO_HITS
                        or (len(previous) == 2 and t - previous[0] <= THREE_HITS)
                    ):
                        rapid = True
                    previous.append(t)
                out["same_hand"] += int(occupied)
                out["rapid_same_hand"] += int(rapid)
                if occupied and occupied_times is not None:
                    occupied_times[t] = rapid
            while recent and recent[0][0] <= t - WINDOW:
                current -= recent.popleft()[1]
            recent.append((t, len(hits)))
            current += len(hits)
            out["peak_inside_keys"] = max(out["peak_inside_keys"], current)
            for a in active:
                if a[1] > t + SYNC and sides(1 << a[0]) & down:
                    a[2] += 1
                    out["peak_same_side"] = max(out["peak_same_side"], a[2])
        for _, p, e, _ in hits:
            if e:
                active.append([p, e, 0])
                if poses:
                    history[p] = deque(maxlen=2)
                durations.append(e - t)
    out["mean_hold_ms"] = round(sum(durations) * 1000 / (300 * max(1, len(durations))))
    out["longest_hold_ms"] = round(max(durations, default=0) * 1000 / 300)
    return out


def limits(slot, level):
    """Soft limits on a single hold and an eight-second passage."""
    goal = curve(slot, level)
    if level <= 3:
        return 0, 0
    return round(goal["peak"]), round(goal["peak_keys"])


def connect(plan, traces):
    """Prefer an acoustically plausible handoff to the next sustained head.

    This can restore a tail or stop one a little earlier. Do not displace
    an existing relay or introduce work beyond this grade's phrase length.
    """
    if not traces:
        return plan
    times, source = plan["times"], plan["releases"]
    heads = [i for i, row in enumerate(source) if row]
    onsets = {times[i] for i in heads}
    slot, level = plan["slot"], plan["level"]
    goal = curve(slot, level)
    target = round(len(heads) * goal["relay_ratio"])
    existing = sum(source[i][0] in onsets for i in heads)
    overlaps = sum(source[i][0] > times[j] for i, j in zip(heads, heads[1:]))
    interleaved = round(len(heads) * goal["overlap_ratio"])
    if existing >= target and overlaps <= interleaved:
        return plan
    run, _ = limits(slot, level)
    choices = []
    for i, j in zip(heads, heads[1:]):
        start, old, end = times[i], source[i][0], times[j]
        if old in onsets or j - i - 1 > run or len(source[i]) + plan["counts"][j] > 4:
            continue
        scores = traces.get(start, {})
        if end not in scores or old not in scores:
            continue
        ratio = (end - start) / (old - start)
        loss = scores[end] - scores[old] + 0.32 * abs(log2(ratio))
        if 0.40 <= ratio <= 1.8:
            choices.append((old < end, loss, i, end))
    ends = source.copy()
    linked = 0
    for later, loss, i, end in sorted(choices):
        # Prefer replacing an excess overlap over extending an unrelated rest.
        # Relax the acoustic tolerance only for a crowded transition.
        if not later and overlaps > interleaved:
            if loss > 2.15:
                continue
        elif existing + linked >= target or loss > 1.32:
            continue
        ends[i] = [end] * len(source[i])
        linked += 1
        overlaps -= int(not later)
    return dict(plan, releases=ends, linked_groups=linked)


def untangle(plan, traces):
    """Give surplus nested heads a clear handoff or a musical rest.

    Keep the grade's allowance for independent overlapping parts. Prefer
    preserving a pair that actually plays together, especially if the two
    voices resolve on the same beat. Never change simultaneous start groups
    into staggered releases, or extend an interval into a new attack.
    """
    if not traces or plan["slot"] == "BSC":
        return plan
    t, source = plan["times"], plan["releases"]
    ids = [i for i, row in enumerate(source) if row]
    pairs = [(i, j) for i, j in zip(ids, ids[1:]) if source[i][0] > t[j]]
    goal = curve(plan["slot"], plan["level"])
    extra = len(pairs) - round(len(ids) * goal["overlap_ratio"])
    if extra <= 0:
        return plan
    per = plan["grid"]["period"]
    attacks = {t[i] for i in ids}
    options = []
    for i, j in pairs:
        a, b = t[i], t[j]
        old, other = source[i][0], source[j][0]
        stop = min(old, other)
        inside = j + 1 < len(t) and t[j + 1] < stop - SYNC
        nested = old > other + SYNC
        short = stop - b < min(55, 0.55 * per)
        if not (nested or short) and (inside or old == other):
            continue
        possible = traces.get(a, {})
        if old not in possible:
            continue
        for e, loss in possible.items():
            if not a + max(42, 0.45 * per) <= e <= b:
                continue
            if e < b and (b - e < min(45, 0.35 * per) or old in attacks):
                continue
            ratio = (e - a) / (old - a)
            if ratio < 0.26:
                continue
            cost = loss - possible[old] - 0.55 * log2(ratio)
            cost += 0.7 * inside + 0.25 * (e == b) - 1.1 * nested - 1.3 * short
            if cost <= 1.5:
                options.append((float(cost), i, e))
    ends = source.copy()
    changed = 0
    for _, i, e in sorted(options):
        if ends[i] != source[i]:
            continue
        ends[i] = [e] * len(source[i])
        changed += 1
        if changed == extra:
            break
    return dict(plan, releases=ends, untangled_groups=changed)


def space_relays(plan, original, traces):
    """Break isolated ties into rests when a song offers few linked phrases.

    A global per-grade mean can scatter the same gesture across nearly
    every chart. Estimate the opportunity to sustain a phrase from the
    present recording's supported endpoints and spacing. Protect runs,
    and keep exactly the same number of attacks under the held finger.
    """
    if not traces:
        return plan
    t, rel = plan["times"], plan["releases"]
    ids = [i for i, row in enumerate(rel) if row]
    if len(ids) < 8:
        return plan
    per = plan["grid"]["period"]
    starts = {t[i] for i in ids}
    ends = {rel[i][0] for i in ids}
    tied = sum(rel[i][0] in starts for i in ids)
    supported = regular = 0
    choices = []
    for i, j in zip(ids, ids[1:]):
        a, b = t[i], t[j]
        scores = traces.get(a, {})
        proposed = original[i][0]
        beats = (b - a) / per
        regular += abs(beats - round(beats)) <= 0.05 and beats <= 4.05
        supported += b in scores and proposed in scores and scores[b] - scores[proposed] < 1.5
        if rel[i][0] != b or b not in scores or a in ends or rel[j][0] in starts:
            continue
        for e, loss in scores.items():
            ratio = (e - a) / (b - a)
            if ratio < 0.5 or e <= t[j - 1] + GRACE:
                continue
            if not a + max(50, 0.5 * per) <= e <= b - min(55, 0.45 * per):
                continue
            length = (e - a) / per
            cost = loss - scores[b] - 0.42 * log2(ratio) + 0.6 * abs(length - round(length))
            if cost <= 1.7:
                choices.append((cost, i, e))
    if not choices:
        return plan
    # More long heads lie close to one another on the denser slots.
    slot = plan["slot"]
    middle = {"BSC": 0.20, "ADV": 0.26, "EXT": 0.32}[slot]
    strength = (0.70 * supported + 0.30 * regular) / len(ids)
    weight = min(2.3, max(0.0, 0.60 + 6 * (strength - middle)))
    target = round(len(ids) * curve(slot, plan["level"])["relay_ratio"] * weight)
    result = rel.copy()
    count = 0
    for _, i, e in sorted(choices):
        if tied - count <= target:
            break
        if result[i] == rel[i]:
            result[i] = [e] * len(rel[i])
            count += 1
    return dict(plan, releases=result, spaced_relays=count)


def ease(plan, traces):
    """Shorten only overloaded groups, using the network's valid release times.

    A double that traps both hands is preferentially ended before the next
    active passage. If that cannot be done musically, one finger can tap
    instead. Do not move or delete the original attack or its last long head.
    """
    times = plan["times"]
    source = plan["releases"]
    ends = [r.copy() for r in source]
    slot, level = plan["slot"], plan["level"]
    run, peak = limits(slot, level)
    # One short exchange is distinct from a passage pinning both hands.
    paired_run = {"BSC": 0, "ADV": 1, "EXT": 2 + int(level >= 9.5) + int(level >= 10.5)}[slot]
    period = plan["grid"]["period"]
    # A shorter tail should still be a note, not a tap followed by an
    # almost immediate release. Shorter *original* lengths remain valid.
    floor = min(150, max(60, round(period * (0.75 if plan["slot"] == "BSC" else 0.50))))
    window = deque()
    trimmed = converted = 0
    for i, row in enumerate(ends):
        if not row:
            continue
        t, old = times[i], row[0]
        while window and window[0] <= t - WINDOW:
            window.popleft()
        stop = bisect_left(times, old - SYNC, i + 1)
        allowance = min(run, max(0, peak - len(window)))
        # Don't chain one occupied hand straight into a second sustained
        # passage. A release on the next long attack remains possible.
        for j in range(i + 1, stop):
            if source[j]:
                # The second head itself is not accompaniment. At upper ADV
                # grades leave room for a single response under the duet.
                reply = int(slot == "ADV" and level >= 7 and len(row) == len(source[j]) == 1)
                allowance = min(allowance, j - i - 1 + paired_run + reply)
                break
        possible = traces.get(t, {}) if traces else {}
        paired = len(row) > 1
        target = min(paired_run, allowance) if paired else allowance
        work = stop - i - 1
        if work > target:
            choices = []
            for e, loss in possible.items():
                if not t + floor <= e < old:
                    continue
                pos = bisect_left(times, e - SYNC, i + 1)
                if pos >= stop:
                    continue
                extra = max(0, pos - i - 1 - target)
                near = min(abs(e - times[j]) for j in (pos - 1, pos) if i < j < len(times))
                cost = (
                    2.0 * extra
                    + 0.32 * max(0, loss - possible.get(old, 0))
                    + 0.68 * log2((old - t) / (e - t))
                    + 0.70 * (SYNC < near <= 36)
                    + 0.16 * (near <= SYNC)
                )
                choices.append((cost, -e, pos))
            # A weak alternative that saves just one attack can cost more
            # than keeping this phrase. The physical contact check follows.
            choices.append((2.0 * (work - target), -old, stop))
            _, neg, pos = min(choices)
            end = -neg
            # If one hand can play the entire figure, prefer freeing the
            # other finger over truncating a long phrase to a tiny stub.
            if end < old and not (paired and work <= allowance and (end - t) * 3 < old - t):
                row[:] = [end] * len(row)
                trimmed += 1
                stop = pos
            if paired and stop > i + 1 + paired_run:
                converted += len(row) - 1
                del row[1:]
        for j in range(i + 1, stop):
            if not window or times[j] > window[-1]:
                window.append(times[j])
    return dict(plan, releases=ends, eased_groups=trimmed, freed_fingers=converted)


def inner_room(plan, room):
    """Reserve single-key passages under a hold, including future motifs.

    Keep a few musically strong doubles only when there is actually room.
    The availability mask is fixed before accent variations and replies.
    """
    t = np.asarray(plan["times"])
    r = plan["releases"]
    h = np.array(list(map(len, r)))
    ends = np.sort([e for row in r for e in row])
    held = (h.cumsum() - h) - np.searchsorted(ends, t + SYNC, side="right")
    busy = held > 0
    room = np.asarray(room).copy()
    goal = curve(plan["slot"], plan["level"])
    budget = round(goal["chord_ratio"] * int(busy.sum()))
    if plan["level"] < 6:
        budget = 0
    gap = np.diff(t)
    near = np.minimum(np.r_[10000, gap], np.r_[gap, 10000])
    gap_floor = 36 if plan["level"] >= 9 else 54
    mask = busy & (held == 1) & (h == 0) & (near >= gap_floor) & (np.asarray(plan["counts"]) >= 2)
    valid = mask & (room >= 2)
    ids = np.flatnonzero(valid)
    room[busy] = np.minimum(room[busy], np.maximum(h[busy], 1))
    kept = []
    accent = np.asarray(plan["accent"])
    separation = 135 if plan["level"] >= 9 else 300
    # Keep a two-accent figure intact if both fingers were already requested
    # by the acoustic arrangement. Each one spends a normal chord slot.
    pairs = min(budget // 2, round(budget * goal["linked_ratio"]))
    if pairs and plan["level"] >= 8:
        period = plan["grid"]["period"]
        choices = np.flatnonzero(valid[:-1] & valid[1:] & (gap <= 135))
        priority = accent[choices] + accent[choices + 1]
        for i in choices[np.argsort(-priority, kind="stable")]:
            parts = gap[i] / period
            if min(abs(parts - u) for u in (0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1, 1.5)) > 0.05:
                continue
            if any(min(abs(t[i] - t[j]), abs(t[i + 1] - t[j])) < separation for j in kept):
                continue
            room[i : i + 2] = 2
            kept.extend([i, i + 1])
            pairs -= 1
            if not pairs:
                break
    paired = [int(i) for i in kept]
    for i in ids[np.argsort(-accent[ids], kind="stable")]:
        if len(kept) >= budget:
            break
        if all(abs(t[i] - t[j]) >= separation for j in kept):
            room[i] = 2
            kept.append(i)
    return room.tolist(), paired
