"""Short, continuous pitch tracks as optional evidence for a sustained note."""

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d


def segments(x):
    """Return (start tick, end tick, strength) rows from the existing 50 Hz features.

    Accept one or two weak frames inside a voice. A new attack at the same
    pitch splits the voice only if it is present on both sides of the attack.
    """
    pitch = np.asarray(x[:, 128:216], dtype="f")
    onsets = np.asarray(x[:, 216:304], dtype="f")
    if pitch.shape[1] != 88 or onsets.shape != pitch.shape:
        raise ValueError("expected 88 note and onset channels")
    smooth = uniform_filter1d(pitch, 3, axis=0)
    active = minimum_filter1d(maximum_filter1d(smooth >= 0.80, 3, axis=0), 3, axis=0)
    attacks = (onsets >= 1.35) & (onsets == maximum_filter1d(onsets, 9, axis=0))
    attacks &= minimum_filter1d(active, 11, axis=0, mode="constant")
    # An onset plateau is one strike, even if several frames tie.
    attacks[1:] &= ~attacks[:-1].copy()
    padding = ((1, 0), (0, 0))
    left = active & (~np.pad(active[:-1], padding) | attacks)
    right = active & ~np.pad((active & ~attacks)[1:], ((0, 1), (0, 0)))
    # Pitch-major iteration pairs the two boundaries even for overlapping voices.
    tone, first = np.nonzero(left.T)
    _, last = np.nonzero(right.T)
    eligible = last + 1 - first >= 6
    tone, first, stop = tone[eligible], first[eligible], last[eligible] + 1
    amplitudes = np.pad(smooth.cumsum(axis=0, dtype=float), padding)
    level = (amplitudes[stop, tone] - amplitudes[first, tone]) / (stop - first)
    start = maximum_filter1d(onsets, 9, axis=0)[first, tone]
    weight = np.clip((start - 0.75) / 1.3, 0, 1) * np.clip((level - 0.7) / 0.95, 0, 1)
    rows = np.column_stack((first * 6, stop * 6, weight))
    return rows[np.argsort(first, kind="stable")]


def support(voices, times, ends, valid, period):
    """Rate only existing attacks and valid beat-relative release candidates.

    A sustained pitch can support a long head. Its decay favors a nearby
    musical release, with a small penalty for carrying on past that decay.
    The most compatible voice wins, so doubling an instrument does not
    double the evidence or turn a single attack into a chord.
    """
    starts = voices[:, 0]
    t = np.asarray(times)
    lo, hi = np.searchsorted(starts, [t - 27, t + 28])
    head = np.zeros(len(t))
    tails = np.zeros_like(ends, dtype=float)
    for i in np.flatnonzero((hi > lo) & valid.any(1)):
        a, b, weight = voices[lo[i] : hi[i]].T
        duration = b - t[i]
        power = weight * np.exp(-abs(a - t[i]) / 25) * np.clip((duration - 30) / 100, 0, 1)
        head[i] = power.max()
        if head[i] <= 0:
            continue
        radius = np.clip(duration * 0.13, 10, max(10, min(0.4 * period, 52)))
        delta = ends[i] - b[:, None]
        decay = np.exp(-abs(delta) / radius[:, None])
        early = np.clip((-delta - 10) / np.maximum(24, duration[:, None]), 0, 1)
        late = delta > radius[:, None]
        score = power[:, None] * (decay + 0.2 - 0.3 * early - 0.35 * late)
        tails[i] = score.max(0) * valid[i]
    return head, tails
