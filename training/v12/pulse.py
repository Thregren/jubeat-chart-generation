"""Restore locally supported attacks overlooked by song-wide peak ranking."""

from functools import partial
from typing import NamedTuple

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.special import expit

from arrange import pick_times, schedule
from v12 import COOLDOWN


class Evidence(NamedTuple):
    onset: np.ndarray
    present: np.ndarray
    contrast: np.ndarray
    near: np.ndarray


def beginner_pulse(frames, strength, role):
    """Allow half-time in busy BSC 1-2 hold passages before choosing holds.

    All arrays describe the same selected peaks at 50 Hz. Keep the strong
    pulse, likely long heads, and both ends of each regular phrase. Never
    introduce replacement peaks or cut more than 15% of this selection.
    """
    if len(frames) < 16:
        return frames
    gap = np.diff(frames)
    keep = np.ones(len(frames), bool)
    protected = (strength >= 0.70) | (role >= 0)
    budget = 3 * len(frames) // 20
    options = []
    for run in np.split(np.arange(len(frames)), np.flatnonzero(gap > 26) + 1):
        if len(run) < 5 or np.ptp(gap[run[:-1]]) > 3:
            continue
        delta = strength[run[::2]].mean() - strength[run[1::2]].mean()
        weak = run[1:-1:2] if delta > 0 else run[2:-1:2]
        if abs(delta) >= 0.15 and len(weak) >= 2 and not protected[weak].any():
            options.append((-abs(delta), weak))
        # A phrase that did not fit the budget must not be cut into
        # unrelated isolated omissions by the second pass.
        protected[run] = True
    for _, weak in sorted(options, key=lambda pair: pair[0]):
        if len(weak) <= budget:
            keep[weak] = False
            budget -= len(weak)

    # Isolated close pairs. Preserve the melody on either side and avoid
    # lengthening a rest or deleting two consecutive attacks.
    tight = np.minimum(gap[:-1], gap[1:]) < 22
    close = (frames[2:] - frames[:-2]) <= 70
    softer = strength[1:-1] + 0.15 <= (strength[:-2] + strength[2:]) * 0.5
    ids = np.flatnonzero(tight & close & softer & ~protected[1:-1] & keep[1:-1]) + 1
    for i in ids[np.argsort(strength[ids], kind="stable")]:
        if not budget:
            break
        if keep[i - 1] and keep[i + 1]:
            keep[i] = False
            budget -= 1
    return frames[keep]


def spaced_basic(scores, n, gap, centers, *, level, track, roles=None):
    """Prefer less crowded BSC peaks at levels 1-3 without spending weak frames.

    The spacing is in 20 ms model frames, before snapping and hold planning.
    Fall back to a tighter spacing if keeping the same number of attacks
    would require new peaks with little support.
    """
    original = pick_times(scores, n, gap, centers)
    if level > 3 or len(original) < 2:
        return original
    width = 18 if level < 2 else 16 if level <= 2 or track == "hold" else 14
    if np.diff(original).min() < width:
        for spacing in range(width, gap, -2):
            trial = pick_times(scores, n, spacing, centers)
            if len(trial) != len(original):
                continue
            new = np.setdiff1d(trial, original, assume_unique=True)
            if np.all(scores[new] >= -1.5):
                original = trial
                break
    if track == "hold" and level <= 2 and roles is not None:
        return beginner_pulse(original, scores[original], roles[original])
    return original


def timing(pred, x, flux, grid, track, levels, end):
    """Select the base attacks before sampling chords or deciding which notes to sustain."""
    picker = partial(spaced_basic, level=levels[0], track=track, roles=pred[0, :, 14])
    frames, times = schedule(pred, x, grid, track, levels, end, basic_picker=picker)
    revisions = complete(pred, x, flux, grid, levels, end, frames, times) if track == "tap" else {}
    return frames, times, revisions


def evidence(pred, x, flux, ticks):
    """Score onsets on the grid with independent checks on the actual sound."""
    f = np.rint(ticks / 6).astype(int).clip(0, len(x) - 1)
    fine = np.rint(ticks / 3).astype(int).clip(0, len(flux) - 1)
    model = maximum_filter1d(expit(pred[:, :, 0]), 3, axis=1)[:, f]
    near = maximum_filter1d(expit(pred[:, :, 1]), 3, axis=1)[:, f]
    rise = maximum_filter1d(flux, 5)[fine]
    base = median_filter(flux, size=31)[fine]
    contrast = rise / np.maximum(base, max(1e-5, np.quantile(flux, 0.50) * 0.8))
    melodic = maximum_filter1d(x[:, 216:].max(1).astype("f"), 3)[f]
    sounding = x[f, 124] > -2.4
    transient = (contrast >= 1.70) | ((contrast >= 1.12) & (melodic >= 1.5))
    present = sounding & transient & (rise >= max(1e-4, 0.38 * np.quantile(flux, 0.90)))
    return Evidence(model, present, contrast, near)


def eighth_context(ix, ticks, facts):
    """Distinguish a clear continuing part from repeated, intentional holes."""
    played = np.zeros(len(ticks), bool)
    played[ix[(ix >= 0) & (ix < len(ticks))]] = True
    reliable = facts.present & (facts.contrast >= 1.7) & (facts.onset.max(0) >= 0.21)

    # Two bars of straight eighths. Avoid filling over a syncopated lead.
    def count(seq):
        padded = np.pad(seq.astype(int), (8, 7))
        return np.convolve(padded, np.ones(16, dtype=int), mode="valid")

    sustained = np.zeros(len(ticks), bool)
    on = played[::2]
    sustained[::2] = (
        (count(reliable[::2]) >= 14)
        & (count(on) >= 8)
        & (count(np.pad(played[1::2], (0, len(ticks) % 2))) <= 1)
    )
    hole = np.zeros_like(played)
    hole[2:-2] = played[:-4] & ~played[2:-2] & played[4:]
    repeats = np.zeros(len(ticks), int)
    for stride in (16, 32, 64):
        repeats[stride:] += hole[:-stride]
        repeats[:-stride] += hole[stride:]
    return sustained & reliable, hole & (repeats >= 2)


def reentry(facts, slot, window, left, right, div, prob):
    """A complete audible lead-in after a rest, stronger than the preceding two beats."""
    if prob[window].mean() < 0.22:
        return None
    on = facts.onset[slot]
    prior = on[max(left + 1, right - 16) : right - 8]
    if not len(prior) or on[window].mean() <= prior.mean() + 0.05:
        return None
    if div == 2 and on[window].mean() < 0.45:
        return None
    if (facts.onset[:, window].max(0) >= 0.21).sum() < len(window) - 1:
        return None
    return 0.84 + prob[window].mean() + 0.03 * div


def continuation_score(facts, slot, window, div, support, continues, prob):
    """Check both the exact-frame and the neighbourhood predictions for the current level."""
    size = len(window)
    contrast = facts.contrast[window]
    local = facts.onset[slot, window].mean()
    nearby = facts.near[slot, window].mean()
    common = facts.onset[:, window].max(0).mean() - local
    sustained = div == 2 and (size >= 2 or support == 2) and contrast.min() >= 1.8
    continuous = div == 2 and continues[window].all()
    strong = sustained and contrast.min() >= 3.0 and common < 0.12
    if not support and not strong:
        return None
    if nearby < (0.50, 0.43, 0.44)[slot]:
        return None
    threshold = (0.46, 0.34, 0.38)[slot] + 0.055 * (div == 4) - 0.105 * (sustained or continuous)
    probability = prob[window]
    salience = (probability + 0.035 * np.minimum(contrast, 6)).mean()
    if probability.min() < threshold - 0.115 or salience < threshold + 0.08:
        return None
    if not support and probability.mean() < threshold + 0.03:
        return None
    if local < (0.20 if continuous else 0.34 if strong else 0.41):
        return None
    return (
        salience
        + 0.07 * support
        + 0.12 * strong
        + 0.09 * min(3, size - 1)
        + 0.19 * continuous
        + 0.04 * min(5, contrast.min())
        - 0.4 * common
        + 0.65 * (nearby - 0.45)
    )


def recover(times, frames, grid, level, slot, expected, ticks, facts):
    """Consider whole rhythmic figures, never fill an arbitrary unplayed beat.

    Frame indexes are retained for old attacks. New attacks are single-key
    pickups; the caller protects the new frames from optional chord additions.
    """
    n = len(times)
    if level < 6 or n < 16 or expected < n * 0.99:
        return frames, times
    period = grid["period"]
    ix = np.rint((times - grid["phase"]) * 4 / period).astype(int)
    if np.mean(abs(times - (grid["phase"] + ix * period / 4)) <= 6) < 0.80:
        return frames, times
    # Recover some of the mass lost to the global budget, never chase a
    # prediction on an already dense sixteenth stream.
    limit = (0.012, 0.064, 0.060)[slot]
    budget = round(min(n * limit, 0.007 * n + 0.83 * max(0, expected - n)))
    if not budget:
        return frames, times
    continues, deliberate = eighth_context(ix, ticks, facts)
    prob = 0.72 * facts.onset[slot] + 0.28 * facts.onset.max(0)
    candidates = []
    gap = max(2, round(10.5 - 0.76 * level))
    minimum = max(18, gap * 6 - 6)
    for div in (1, 2, 4):
        if (div >= 2 and (level < 6.5 or not slot)) or (div == 4 and level < 8):
            continue
        step = period / div
        if step < minimum:
            continue
        hop = 4 // div
        aligned = (ix % hop == 0) & (abs(times - (grid["phase"] + ix * period / 4)) <= 6)
        for j in np.flatnonzero((np.diff(times) >= step * 1.75) & aligned[1:]) + 1:
            left, right = ix[j - 1], ix[j]
            if right >= len(ticks) or left < 0:
                continue
            size = (right - left) // hop - 1
            pickup = div >= 2 and right % 4 == 0 and right - left >= 12
            if pickup:
                window = np.arange(right - 8, right, hop)
            else:
                if not aligned[j - 1] or not 1 <= size <= {1: 2, 2: 5, 4: 2}[div]:
                    continue
                window = np.arange(left + hop, right, hop)
            if not facts.present[window].all() or deliberate[window].any():
                continue
            if pickup:
                strength = reentry(facts, slot, window, left, right, div, prob)
            else:
                before = j >= 2 and aligned[j - 2] and left - ix[j - 2] == hop
                after = j + 1 < n and aligned[j + 1] and ix[j + 1] - right == hop
                support = int(before) + int(after)
                strength = continuation_score(facts, slot, window, div, support, continues, prob)
            if strength is None:
                continue
            proposed = ticks[window]
            if np.min(np.diff(np.r_[times[j - 1], proposed, times[j]])) < minimum:
                continue
            candidates.append((-float(strength), j, proposed))
    used = set()
    added = []
    for _, j, proposed in sorted(candidates, key=lambda v: v[:2]):
        if j in used or len(proposed) > budget:
            continue
        added.extend(proposed)
        used.add(j)
        budget -= len(proposed)
    if not added:
        return frames, times
    new = np.r_[times, added]
    ff = np.r_[frames, np.rint(np.asarray(added) / 6).astype(int)]
    order = np.argsort(new)
    return ff[order], new[order]


def insert(original, frames, times, counts):
    """Reserve every attack, restoring chord fingers only in overlapping windows."""
    old = np.searchsorted(times, original)
    if (
        len(times) != len(frames)
        or np.any(old >= len(times))
        or not np.array_equal(times[old], original)
    ):
        raise ValueError("timing revision must retain all original attacks")
    sizes = np.ones(len(times), dtype=int)
    pickups = np.delete(times, old).tolist()
    # Each window begins at an attack; an extra finger at index i spends
    # one free panel in each window actually containing i. A panel used
    # exactly COOLDOWN ticks earlier is already free.
    first = np.searchsorted(times, times - COOLDOWN, side="right")
    stop = np.searchsorted(times, times + COOLDOWN)
    slack = 16 - (stop - np.arange(len(times)))
    if np.any(slack < 0):
        raise ValueError("timing revision exceeds available panels")
    for i, k in zip(old, counts, strict=True):
        if k > 1:
            room = slack[first[i] : i + 1]
            extra = min(k - 1, room.min())
            sizes[i] += extra
            room -= extra
    return frames, times, sizes, pickups


def complete(pred, x, flux, grid, levels, end, frames, times):
    """Only modify ordinary tracks with a stable pulse. Holds have their own timing load."""
    revisions = {}
    if grid["coherence"] < 0.18 or not len(flux):
        return revisions
    ticks = np.rint(np.arange(grid["phase"], end, grid["period"] / 4)).astype(int)
    facts = evidence(pred, x, np.asarray(flux, "f"), ticks)
    upper = len(x)
    for s in (2, 1, 0):
        mass = float(expit(pred[s, :, 0]).sum())
        ff, ts = recover(times[s], frames[s], grid, levels[s], s, mass, ticks, facts)
        valid = len(ts) <= upper and not np.any(ts[16:] - ts[:-16] < COOLDOWN)
        upper = len(times[s])
        if not valid or len(ts) == len(times[s]):
            continue
        revisions[s] = partial(insert, times[s], ff, ts)
        upper = len(ts)
    return revisions
