"""Budget hands before freezing a hold plan or inserting decorative chords."""

from collections import Counter
from math import log2

import numpy as np

from arrange import budget_capacity
from v11.hold_features import candidates
from v11.texture import capacity
from v12 import COOLDOWN, GRACE
from v12.intensity import connect, ease, inner_room, space_relays, untangle
from v12.resolution import resolve


def allocate(times, counts, releases, accent):
    """Save a panel for every scheduled attack before spending extra fingers.

    A left-to-right allocator can spend the last panel on an earlier chord,
    silencing a later attack. Inspect the whole cooldown and sustain interval
    for each additional finger. Keep simultaneous long heads ahead of taps.
    """
    base = budget_capacity(times, counts, releases)
    dropped = len(times) - len(base[0])
    reduced = sum(map(len, releases)) - sum(map(len, base[2]))
    report = dict(reserved_attacks=0, unplaced_attacks=dropped, reduced_longs=reduced)
    if not dropped and not reduced:
        if not any(releases):
            return base, report
        proposed = dict(times=times, releases=releases, release_grace=GRACE)
        if np.all(capacity(proposed, np.asarray(base[1])) >= 0):
            return base, report

    t = np.asarray(times, dtype=int)
    sizes = np.ones(len(t), dtype=int)
    ends = [row[:1] for row in releases]
    minimal = dict(times=t, releases=ends, release_grace=GRACE)
    free = capacity(minimal, sizes)
    if np.any(free < 0):
        # Even singles need a seventeenth panel. First reserve the long
        # heads, then fit as many equal-duration tap intervals as possible.
        # One saturated run must not defeat reservations later in the song.
        sizes = np.array([int(bool(row)) for row in ends])
        free = capacity(minimal, sizes)
        if np.any(free < 0):
            raise ValueError("insufficient panels for sustained attacks alone")

    def add(i, number, until):
        if number < 1:
            return 0
        stop = np.searchsorted(t, max(t[i] + COOLDOWN, until))
        room = free[i:stop]
        extra = min(number, int(room.min()))
        sizes[i] += extra
        room -= extra
        return extra

    report["reduced_longs"] = 0
    for i in np.flatnonzero(sizes == 0):
        add(i, 1, 0)
    order = np.argsort(-np.asarray(accent, float), kind="stable")
    for i in order:
        row = releases[i]
        if len(row) > 1:
            # All members of a sustained chord release together.
            extra = add(i, len(row) - 1, row[0] + GRACE + 1)
            ends[i] = row[: 1 + extra]
            report["reduced_longs"] += len(row) - len(ends[i])
    for i in order:
        if sizes[i]:
            add(i, int(counts[i] - sizes[i]), 0)
    keep = np.flatnonzero(sizes).tolist()
    report.update(
        reserved_attacks=len(set(keep).difference(base[3])), unplaced_attacks=len(t) - len(keep)
    )
    return (t[keep].tolist(), sizes[keep].tolist(), [ends[i] for i in keep], keep), report


def validate(plan):
    source = plan["releases"]
    if not any(source) or any(len(set(row)) > 1 for row in source):
        raise ValueError("expected a common release at each proposed long onset")
    if any(
        len(row) > k or (row and not t < row[0] < plan["end"])
        for t, k, row in zip(plan["times"], plan["counts"], source, strict=True)
    ):
        raise ValueError("invalid long-note plan")


def prepare_holds(plan, traces=None):
    """Ease automatic tails once. Rebuild the hand budget after any explicit retiming."""
    if plan["track"] != "hold":
        return plan
    validate(plan)
    retry = "hold_intent" in plan
    timed = plan
    if not retry:
        timed = ease(connect(plan, traces), traces)
        timed = space_relays(untangle(timed, traces), plan["releases"], traces)
    p = balance(timed, traces)
    if not retry:
        p = resolve(p, traces)
    transfers = []
    room, paired = inner_room(p, p["hand_room"], moves=transfers)
    proposed = list(p["counts"])
    for i, j in transfers:
        proposed[i], proposed[j] = 1, 2
    counts = np.minimum(room, proposed).tolist()
    edits = Counter(p["hand_edits"])
    if not retry:
        edits["revoiced_doubles"] = len(transfers)
        edits["shared_cutoffs"] = p.get("shared_cutoffs", 0)
        edits["linked_groups"] = p.get("linked_groups", 0)
        edits["untangled_groups"] = p.get("untangled_groups", 0)
        edits["spaced_relays"] = p.get("spaced_relays", 0)
        edits["eased_groups"] = p["eased_groups"]
        edits["converted_to_tap"] += p["freed_fingers"]
    edits["trimmed_taps"] += sum(p["counts"]) - sum(counts)
    edits["lighter_chords"] = sum(a < b for a, b in zip(counts, plan["counts"], strict=True))
    if retry:
        edits.update(plan.get("hand_edits", {}))
    return dict(p, counts=counts, hand_room=room, paired_accents=paired, hand_edits=dict(edits))


def chord_room(times, slot):
    """Give a five-or-more-panel chord room on both sides, including in a copied phrase."""
    gap = np.diff(times)
    nearest = np.minimum(np.r_[10000, gap], np.r_[gap, 10000])
    space = {"BSC": 72, "ADV": 60, "EXT": 45}[slot]
    return np.where(nearest < space, 4, 10).tolist()


def limit(slot, held, continuing, starts):
    """Only constrain chords in contact with a hold. Allow clean paired relays."""
    if not held:
        return 4 if starts else 16
    return 3 if slot == "BSC" and continuing else 4


def balance(plan, traces=None):
    """Use music-supported shorter tails or fewer simultaneous long roles.

    Keep every attack and every long onset. All holds starting together keep
    their common ending. Once this stage completes, routing may move panels
    only. No use of a reference chart, title, or song-specific offsets.
    """
    if plan["track"] != "hold":
        return plan
    times = plan["times"]
    source = plan["releases"]
    validate(plan)
    ends = [row.copy() for row in source]
    sustained = 3 if plan["slot"] == "EXT" and plan["level"] >= 9 else 2
    active = []
    vocabulary = None

    def shorter(j, latest):
        nonlocal vocabulary
        t = times[j]
        old = ends[j][0]
        if traces and t in traces:
            choices = traces[t]
        else:
            if vocabulary is None:
                vocabulary = candidates(np.array(times), plan["grid"], plan["end"])
            values, valid = vocabulary
            choices = {int(e): 0.0 for e in values[j, valid[j]]}
        for e, loss in choices.items():
            if t < e < old and e <= latest:
                # Preserve long phrases over gratuitous very short notes.
                cost = 0.45 + 0.21 * max(0.0, loss) + 0.34 * log2((old - t) / (e - t))
                yield (cost, j, e)

    for i, t in enumerate(times):
        active = [j for j in active if ends[j][0] + GRACE >= t]
        while active:
            old = sum(len(ends[j]) for j in active)
            live = sum(len(ends[j]) for j in active if ends[j][0] > t)
            new = len(ends[i])
            cap = limit(plan["slot"], old, live, new)
            crowded = old + max(1, new) > cap
            overlap = live and new and live + new > sustained
            if not (crowded or overlap):
                break
            eligible = [j for j in active if crowded or ends[j][0] > t]
            # For an actual overload release before this attack. A clean
            # exchange at the attack is possible for excess sustain alone.
            latest = t - GRACE - 1 if crowded else t
            choices = [item for j in eligible for item in shorter(j, latest)]
            # A paired attack can become one hold plus one tap. Never drop
            # the last long head of a group or move its musical onset.
            for j in [*eligible, i]:
                if len(ends[j]) >= 2:
                    choices.append((1.7 + 0.05 * (j < i), j, 0))
            if not choices:
                raise ValueError("cannot preserve every long onset within the hand budget")
            _, j, e = min(choices)
            if e:
                ends[j] = [e] * len(ends[j])
            else:
                ends[j].pop()
            active = [j for j in active if ends[j][0] + GRACE >= t]
        if ends[i]:
            active.append(i)

    room, counts, active, busy = [], [], [], []
    edits = Counter()
    ceilings = chord_room(times, plan["slot"])
    for t, k, row, previous, ceiling in zip(times, plan["counts"], ends, source, ceilings, strict=True):
        active = [e for e in active if e + GRACE >= t]
        live = sum(e > t for e in active)
        cap = min(ceiling, limit(plan["slot"], len(active), live, len(row)) - len(active))
        room.append(cap)
        busy = [u for u in busy if u > t]
        n = min(k, cap, 16 - len(busy))
        if n < max(1, len(row)):
            raise ValueError("insufficient hand or cooldown capacity")
        counts.append(n)
        busy.extend(max(t + COOLDOWN, e + GRACE + 1) for e in row)
        busy.extend([t + COOLDOWN] * (n - len(row)))
        active.extend(row)
        edits["lighter_chords"] += int(n < k)
        edits["trimmed_taps"] += k - n
        edits["shorter_groups"] += int(bool(row) and row[0] != previous[0])
        edits["converted_to_tap"] += len(previous) - len(row)
    return dict(
        plan, counts=counts, releases=ends, hand_room=room, release_grace=GRACE, hand_edits=dict(edits)
    )
