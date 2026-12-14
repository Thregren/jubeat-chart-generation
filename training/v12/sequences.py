"""Bring out short, regular parts in the existing sustain model's predictions."""

import numpy as np
from scipy.special import log_softmax

from v11.hold_features import BEATS

BEAT = int(np.searchsorted(BEATS, 1))
HALF = int(np.searchsorted(BEATS, 0.5))
LONG = np.clip(np.log2(BEATS) - 0.2, 0.0, 1.0)


def runs(times, ends, valid, slot, level, longest):
    """Return four to eight steps with a legal, exact handoff at each transition.

    The stepped search cannot reuse an attack or add one on an empty beat.
    BSC always uses consecutive attacks. On higher grades an accompaniment
    may be present between steps. All steps in a run use the same duration.
    """
    floor = (85, 60, 42)[slot]
    stride = 1 if slot == 0 or level < 6 else (2 if slot == 1 or level < 9 else 4)
    if len(times) < 4 or longest < 4:
        return
    for duration in (BEAT,) if slot == 0 else (BEAT, HALF):
        successor = np.searchsorted(times, ends[:, duration]).clip(0, len(times) - 1)
        path = [np.arange(len(times))]
        for _ in range(min(longest, 8) - 1):
            path.append(successor[path[-1]])
        frames = np.array(path).T
        first, second = frames[:, :-1], frames[:, 1:]
        gaps = times[second] - times[first]
        legal = (
            valid[first, duration]
            & (times[second] == ends[first, duration])
            & (second - first <= stride)
            & (gaps >= floor)
        )
        for n in range(4, frames.shape[1] + 1):
            group = frames[:, :n]
            even = np.ptp(gaps[:, : n - 1], axis=1) <= 5
            ok = legal[:, : n - 1].all(1) & even & valid[group[:, -1]].any(1)
            if ok.any():
                yield duration, group[ok]


def select(times, period, slot, level, heads, tails, ends, valid, groups):
    """Rank complete phrases and limit the share of the song they can occupy."""
    budget = min(round(0.38 * groups), 24)
    if level < 4 or budget < 4:
        return []
    likelihood = log_softmax(np.where(valid, tails, -1e12), axis=1)
    options = []
    for duration, frames in runs(times, ends, valid, slot, level, budget):
        strength = heads[frames]
        exits = likelihood[frames[:, :-1], duration]
        offbeats = (np.diff(frames, axis=1) > 1).mean(1)
        # The weakest onset matters. Do not let a single strong held note
        # turn the next few weak clicks into a new melodic part. Half-beats
        # tend to have substantially lower raw head logits than full beats.
        threshold = (-1.73, -1.84, -1.37)[slot] if duration == BEAT else (0, -3.67, -3.17)[slot]
        score = (
            0.70 * strength.mean(1)
            + 0.30 * strength.min(1)
            + 0.55 * exits.mean(1)
            - 0.72 * offbeats
            - threshold
            + 0.17 * (frames.shape[1] - 4)
        )
        ok = (score >= 0) & (exits.min(1) > -3.5) & (strength.min(1) > -5.9)
        for i in np.flatnonzero(ok):
            options.append((float(score[i]), duration, tuple(map(int, frames[i]))))
    selected = []
    for _, duration, group in sorted(options, reverse=True):
        if len(group) > budget:
            continue
        start, stop = times[group[0]], times[group[-1]]
        if any(
            times[ix[0]] - 2 * period <= stop and times[ix[-1]] + 2 * period >= start
            for _, ix in selected
        ):
            continue
        selected.append((duration, group))
        budget -= len(group)
        if budget < 4:
            break
    return selected


def emphasize(parts, heads, tails, times, ends, valid, slot, groups, spacing):
    """Bias a private copy of the logits. Keep the release vocabulary unchanged.

    Favor a single sustained head. The parts may still be interrupted by a
    stronger chord, a rest or a hand constraint. A series of short heads
    should not make every other sustained voice in a dense chart disappear.
    """
    if not parts:
        return 0
    chosen = np.zeros(len(times), dtype=bool)
    for _, frames in parts:
        chosen[list(frames)] = True
    rank = heads[:, 0] + spacing
    eligible = np.sort(rank[valid.any(1)])
    cutoff = eligible[-min(groups, len(eligible))]
    missing = int(np.count_nonzero(chosen & (rank < cutoff)))
    # Preserve sustained accompaniment away from the measured figure. Give
    # the last note freedom to continue, even if the first notes are short.
    if slot:
        share = min(1.0, chosen.sum() / groups / 0.30)
        tails[~chosen] += 0.58 * share * (1.0 if slot == 2 else 0.6) * LONG
    tails[~chosen] -= 0.15 * np.isin(ends[~chosen], times)
    for duration, frames in parts:
        ix = list(frames)
        heads[ix, 0] += np.clip(cutoff + 0.78 - rank[ix], 0.42, 3.5)
        heads[ix, 1] += 2.0
        heads[ix, 5] -= 1.6
        tails[ix[:-1], duration] += 2.9
        if duration == BEAT:
            tails[ix[:-1], HALF] += 2.1
        if slot:
            tails[ix[-1]] += 0.5 * LONG
        tails[ix[-1], duration] += 0.4
    # Only a small fraction of newly supported attacks may increase the
    # target. The rest compete with other notes for the existing places.
    return min(round(groups * 0.18), round(0.12 * missing))
