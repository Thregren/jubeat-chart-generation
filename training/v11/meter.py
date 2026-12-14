"""Phase-coherent sub-bin pulse refinement. Keep the v1 fallback for weak evidence."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import expit

from arrange import tempo_grid


def improve_grid(pred, flux):
    base = tempo_grid(pred, flux)
    n = pred.shape[1]
    if n < 420 or base["coherence"] < 0.085:
        return base
    period = base["period"]
    pulse = expit(pred[:, :, 56]).mean(0)
    attack = expit(pred[:, :, 0]).mean(0)
    signal = pulse + 0.6 * attack
    w = np.maximum(0, signal - 0.86 * uniform_filter1d(signal, 30)).astype(float)
    if w.sum() < 1e-5:
        return base
    x = np.arange(n) * 6.0
    # Estimate fractional drift of the pulse response across the song.
    chunk = max(200, int(round(period * 18 / 6)))
    start = np.arange(0, n, chunk)
    a = np.add.reduceat(w * np.exp(-2j * np.pi * x / period), start)
    mass = np.add.reduceat(w, start)
    xx = np.add.reduceat(w * x, start) / np.maximum(mass, 1e-8)
    rel = -np.angle(a * np.exp(2j * np.pi * base["phase"] / period)) / (2 * np.pi)
    power = np.abs(a)
    keep = (power > 0.11 * mass) & (np.abs(rel) < 0.23) & (mass > 0.1 * np.mean(mass))
    if keep.sum() < 3 or np.ptp(xx[keep]) < x[-1] * 0.45:
        return base
    X = np.column_stack((np.ones_like(xx), xx / period))
    weight = power * keep
    for _ in range(3):
        b = np.linalg.lstsq(X * weight[:, None] ** 0.5, rel * weight**0.5, rcond=None)[0]
        weight = power * keep / np.maximum(1.0, abs(X @ b - rel) / 0.02)
    if max(abs(b[0]), abs(b[0] + b[1] * x[-1] / period)) > 0.17:
        return base
    new_period = period * (1 + b[1])
    old_start = base["phase"] + period * b[0]
    # Prefer round BPM only inside a tolerance of two ticks over the whole song.
    bpm = 18000 / new_period
    rounded = round(bpm * 2) / 2
    if abs(bpm - rounded) * x[-1] / bpm < 2.0:
        old_start += (new_period - 18000 / rounded) * x[-1] / (2 * new_period)
        new_period = 18000 / rounded
    phase = old_start % new_period
    delta = round((old_start - phase) / new_period)
    beat0 = int(round((base["bars"][0] - base["phase"]) / period)) if base["bars"] else 0
    bar = (beat0 + delta) % 4
    beats = np.rint(np.arange(phase, n * 6, new_period)).astype(int)
    if not len(beats):
        return base
    return dict(
        base,
        period=float(new_period),
        phase=float(phase),
        bpm=float(18000 / new_period),
        beats=beats.tolist(),
        bars=beats[bar::4].tolist(),
        refined=True,
    )
