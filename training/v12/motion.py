"""Prefer viable landings in the neural decoder and score the resulting phrase."""

from functools import lru_cache
from itertools import groupby

import numpy as np

from v12 import COOLDOWN, RAPID, TRAVEL_WINDOW
from v12.chains import realized
from v12.curve import curve
from v12.duets import ANSWER, CONTINUE, DOUBLE, LINKED
from v12.hands import DISTANCE, effort, partitions
from v12.intensity import SYNC, TWO_HITS, rapid_budget
from v12.repair import finish

BITS = 1 << np.arange(16)
LEFT = (np.arange(16) % 4 < 2).astype("f")
INNER = np.isin(np.arange(16) % 4, [1, 2])
NEIGHBORS = (LEFT[:, None] == LEFT) & (np.array(DISTANCE) <= 2) & ~np.eye(16, dtype=bool)
WINDOW = np.array([TRAVEL_WINDOW[key] for key in ("BSC", "ADV", "EXT")])
SPAN = np.asarray(DISTANCE)
# The decoder emits the two panels in ascending order.
LATER = np.triu(np.ones_like(NEIGHBORS), k=1)


def share_center(scores, age, reserved):
    """An outer hold leaves the near middle column open to the other hand.

    Offset part of the generic reach cost for that landing. Penalize
    successive returns to the occupied side only after the anchor began.
    The final hand solver checks who can actually take each point.
    """
    rows = np.flatnonzero(reserved.sum(1) == 1)
    if not len(rows):
        return
    anchor = reserved[rows].argmax(1)
    side = LEFT[anchor, None] == LEFT
    inside = INNER & ~INNER[anchor, None]
    distance = abs((anchor // 4)[:, None] - np.arange(16) // 4)
    free = 0.70 + 0.32 * (distance == 2) + 0.72 * (distance == 3)
    recent = (age[rows] <= TWO_HITS) & (age[rows] < age[rows, anchor, None])
    repeat = (recent & side).any(1)
    scores[rows] += side * (inside * free - 0.37 - 1.55 * repeat[:, None])


@lru_cache(8192)
def costs(keys, held):
    """Sixteen alternatives for the next panel in a projected contact set."""
    out = np.zeros(16, "f")
    for p in range(16):
        poses = partitions(keys | (1 << p))
        if not poses:
            out[p] = 1.0
        elif held:
            out[p] = min(0.8, 0.23 * min(effort(*pose, held) for pose in poses))
    return out


def answer(scores, age, reserved, partial, previous, final, cues):
    """Leave the answering hand a compact chord, with a consistent shape.

    Prefer a first panel with a free neighbor. Once the first panel is
    known, favor a pair that fits the same hand. These are soft scores.
    The decoder still applies cooldown, requested shapes and reservations.
    """
    rows = np.flatnonzero((cues > 0) & reserved.any(1))
    if not len(rows):
        return
    held = reserved[rows]
    left = (held @ LEFT)[:, None]
    one = (left == 0) | (left == held.sum(1, keepdims=True))
    free = ((left > 0) != LEFT) & one
    flags = cues[rows, None]
    double = (flags & DOUBLE) != 0
    linked = (flags & LINKED) != 0
    phrase = (flags & ANSWER) != 0
    bias = 0.25 * double + 0.52 * linked + 1.22 * phrase
    available = (age[rows] >= COOLDOWN) & ~held & free
    near = (available.astype(int) @ (NEIGHBORS & LATER).T) > 0
    first = ~final[rows, None]
    compact = NEIGHBORS[partial[rows].argmax(1)]
    scores[rows] += 0.85 * bias * free + 1.05 * double * (
        0.85 * first * near * free + (1.08 + 0.48 * linked) * ~first * compact
    )
    lines = np.flatnonzero(((cues & CONTINUE) != 0) & (previous.sum(1) == 2))
    if len(lines):
        p, q = np.nonzero(previous[lines])[1].reshape(-1, 2).T
        start = partial[lines].argmax(1)
        size = SPAN[p, q, None]
        open_keys = (age[lines] >= COOLDOWN) & ~reserved[lines]
        possible = (size[:, :, None] == SPAN) & LATER & open_keys[:, None, :]
        # Look ahead on the first tap, then match the previous pair up to
        # reflections or rotations. Never encourage copying a wide stretch.
        same = np.where(final[lines, None], size == SPAN[start], possible.any(2))
        scores[lines] += np.where(final[lines, None], 3.55, 1.45) * same * (size <= 5)


def steer(
    scores,
    age,
    reserved,
    partial,
    previous,
    slots,
    counts,
    final,
    *,
    pair_gap=None,
    side_bias=None,
    common_gap=None,
    cutoff_gap=None,
    duet=None,
):
    """Guide free choices only. Explicit guides are still verified after decoding."""
    before = age.min(axis=1)
    rapid = final & (before <= WINDOW[slots])
    singles = rapid & (counts == 1) & (previous.sum(axis=1) == 1)
    if singles.any():
        # A slight preference for alternating sides; adjacent runs, sweeps
        # and any prescribed forms can still win.
        same = (previous[singles] @ LEFT)[:, None] == LEFT
        scores[singles] -= np.where(slots[singles] == 2, 0.19, 0.30)[:, None] * same
    busy = reserved.any(axis=1)
    if pair_gap is not None:
        # Leave the free hand to play the following notes. Keep the normal
        # broad two-hand gestures when there is no work inside the pair.
        paired = (pair_gap > SYNC) & ~busy
        fingers = partial[paired].argmax(axis=1)
        bonus = np.choose(slots[paired], [3.4, 3.1, 2.6])
        scores[paired] += bonus[:, None] * NEIGHBORS[fingers]
    if busy.any():
        # Encourage use of the free side, including at the release. The
        # decoder can override this preference for a guide or a busy panel.
        occupied = np.column_stack((reserved @ LEFT, reserved @ (1 - LEFT))) > 0
        one = occupied.sum(axis=1) == 1
        same = occupied[:, 0, None] == LEFT
        penalty = np.choose(slots, [1.9, 1.35, 0.62]) if side_bias is None else side_bias
        scores -= (same & one[:, None]) * penalty[:, None]
        if side_bias is not None:
            share_center(scores, age, reserved)
        if common_gap is not None:
            together = (common_gap > SYNC) & (reserved.sum(1) == 1)
            panel = reserved[together].argmax(1)
            scores[together] += (penalty[together] + 2.6)[:, None] * NEIGHBORS[panel]
            if cutoff_gap is not None:
                # Two staggered voices finishing together can be played
                # with neighboring fingers. Keep fast entries independent.
                steady = (age * reserved).sum(1) > TWO_HITS
                paired = ~together & steady & (reserved.sum(1) == 1)
                paired &= (cutoff_gap >= 0) & (cutoff_gap <= SYNC)
                anchor = reserved[paired].argmax(1)
                scores[paired] += (penalty[paired] + 3.35)[:, None] * NEIGHBORS[anchor]
    for i in np.flatnonzero(final & (busy | (counts >= 3) | rapid)):
        pressed = int((partial[i] > 0) @ BITS)
        held = int(reserved[i] @ BITS)
        if held or counts[i] >= 3:
            scores[i] -= 4.0 * costs(pressed | held, held)
        if rapid[i]:
            recent = int((age[i] <= WINDOW[slots[i]]) @ BITS)
            keys = recent | pressed | held
            if 2 <= keys.bit_count() <= 6:
                penalty = 1.45 if before[i] <= RAPID else 0.57
                scores[i] -= penalty * costs(keys, 0)
    if duet is not None:
        answer(scores, age, reserved, partial, previous, final, duet)


def transitions(notes, slot):
    """A fast sequence that needs travel is a soft cost, never a simultaneous hit."""
    width = TRAVEL_WINDOW[slot]
    earlier = []
    fast = extreme = total = 0
    for t, group in groupby(notes, key=lambda n: n[0]):
        earlier = [(a, m) for a, m in earlier if t - a <= width]
        keys = sum(1 << n[1] for n in group)
        if earlier:
            total += 1
            projected = keys
            for a, m in reversed(earlier):
                projected |= m
                if projected.bit_count() >= 3 and not partitions(projected):
                    fast += 1
                    extreme += int(t - a <= RAPID)
                    break
        earlier.append((t, keys))
    return fast, extreme, total


def hold_pressure(plan, checks):
    """Compare candidates with a range of positions, conditioned on actual work.

    Leave quiet passages quiet. There is no bonus for rapid same-hand
    motions, filling both sides or forcing an uncomfortable reach.
    """
    goal = curve(plan["slot"], plan["level"])
    units = (plan["times"][-1] - plan["times"][0]) / 36000
    during = checks["during"]
    target = during * goal["side_ratio"]
    hand = during * goal["hand_ratio"]
    extra = max(0, checks["same_side"] - 1.23 * target)
    missing = max(0, 0.78 * target - checks["same_side"] - 1)
    crowded = max(0, checks["both_sides"] - goal["both"] * units)
    reach = max(0, (checks["same_hand"] or 0) - 1.24 * hand)
    rapid = checks["rapid_same_hand"] or 0
    allowance = rapid_budget(goal, units, during, 0.55)
    quick = max(0, rapid - allowance)
    peak = max(0, checks["peak_same_side"] - goal["peak_side"])
    release = max(0, checks["release_side"] - goal["release"] * units)
    checks.update(
        rapid_excess=quick,
        rapid_allowance=allowance,
        side_target=round(target, 2),
        hand_target=round(hand, 2),
        peak_side_reference=round(goal["peak_side"], 2),
    )
    return (
        0.009 * checks["hand_cost"]
        + 0.045 * checks["high_effort"]
        + 0.34 * quick
        + 0.17 * bool(rapid)
        + 0.049 * peak
        + 0.033 * crowded
        + 0.025 * reach
        + 0.018 * release
        + 0.034 * extra
        + 0.035 * missing
    )


def layout(chart, plan):
    result, checks = finish(chart, plan)
    return assess(result, plan, checks)


def assess(result, plan, checks):
    """Score the actual notes without routing them a second time."""
    fast, extreme, total = transitions(result["notes"], plan["slot"])
    checks.update(fast_travel=fast, rapid_travel=extreme, rapid_sections=total)
    checks["grouped_accents"] = plan.get("grouped_accents", 0)
    checks["recovered_attacks"] = len(plan.get("pickups", []))
    checks.update(plan.get("reservation", {}))
    checks["chord_reduction"] = plan.get("chord_reduction", 0)
    # Normalize by song length. Do not reward simply omitting all long notes.
    length = max(128, len(plan["times"]))
    pressure = 0.028 * fast + 0.082 * extreme
    if plan["track"] == "hold":
        pressure += hold_pressure(plan, checks)
        checks.update(plan.get("expression", {}))
        checks.update(plan["hand_edits"])
        checks["release_grace"] = plan["release_grace"]
    else:
        checks["relocated_accents"] = plan.get("relocated_accents", 0)
        checks["trimmed_taps"] = plan.get("trimmed_taps", 0)
    checks["motion_penalty"] = pressure * 340 / length
    if plan.get("hold_intent", {}).get("automatic"):
        count = realized(result, plan)
        checks["chain_hits"] = count
        # The bonus is independent of the nonnegative hand cost. A partial
        # chain can earn at most the fraction actually played as intended.
        intent = plan["hold_intent"]
        length = (len(intent["frames"]) - 2) * (2 if "answer" in intent else 1)
        credit = min(0.60, 0.48 + 0.08 * (count - 1)) * count / length
        checks["phrase_credit"] = credit / (1 + 2 * checks["rapid_excess"])
        if not count:
            checks["motion_penalty"] += 0.28
    return result, checks
