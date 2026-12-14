"""Label-free music character features for suite difficulty, at 50 frames per second."""

import numpy as np
from scipy.signal import correlate, find_peaks


def character(x):
    f = np.asarray(x, np.float32)
    if f.ndim != 2 or f.shape[1] < 216 or len(f) < 250 or not np.isfinite(f).all():
        raise ValueError("missing acoustic frames")
    n = len(f)
    pitch = f[:, 128:216]
    active = pitch > 0.75
    chord = np.sum(active, axis=1)
    chroma = f[:, 112:124]
    result = []

    def pool(signal):
        v = np.asarray(signal, float)
        result.extend((v.mean(), v.std(), *np.percentile(v, [10, 50, 90])))

    def distribution(signal):
        pool(signal)
        for width in (50, 200):
            avg = signal[: (n // width) * width].reshape(-1, width).mean(axis=1)
            pool(avg)

    top = pitch.max(1)
    peak = pitch.argmax(1)
    pitchchange = np.maximum(0, pitch - np.roll(pitch, 3, axis=0))
    pitchchange[:3] = 0
    change = pitchchange.max(1)
    shifts = np.mean(abs(chroma - np.roll(chroma, 4, axis=0)), axis=1)
    bass = pitch[:, :32].max(1)
    treble = pitch[:, 54:].max(1)
    shifts[:4] = 0
    for signal in (
        top,
        chord,
        bass,
        treble,
        change,
        pitchchange.sum(1),
        shifts,
        np.mean(np.maximum(f[:, 64:96], 0), axis=1),
    ):
        distribution(signal)
    for threshold in (0.50, 1.0, 1.75):
        mask = top >= threshold
        result.extend([mask.mean(), ((pitch > threshold).sum(1) >= 2).mean()])
        intervals = mask[1:] & mask[:-1]
        for semitones in (0, 2, 6, 12):
            result.append((intervals & (abs(np.diff(peak)) > semitones)).mean())
        contacts = (pitch[1:] >= threshold) & (pitch[:-1] < threshold)
        result.append(contacts.sum() / n)
    for y in (change, shifts, f[:, 127], f[:, 64:75].mean(1), f[:, 92:96].mean(1)):
        y = y - y.mean()
        r = correlate(y, y, mode="full", method="fft")[n - 1 : n + 99]
        r /= max(float(r[0]), 1.0e-7)
        for lo, hi in ((3, 7), (7, 14), (14, 26), (26, 40), (40, 70)):
            k = lo + r[lo:hi].argmax()
            result.extend((k, r[k]))
        idx = find_peaks(y, distance=3, prominence=max(0.01, 0.75 * float(y.std())))[0]
        gaps = np.diff(idx)
        result.extend([len(idx) / n, *[np.count_nonzero(gaps <= k) / n for k in (4, 6, 9, 13)]])
        counts = np.bincount(idx // 100, minlength=(n + 99) // 100)
        pool(counts)
    # Section recurrence: independent short-term spectral and melodic motifs.
    a = f[: n // 50 * 50, :64].reshape(-1, 50, 64).mean(1)
    b = pitch[: n // 50 * 50].reshape(-1, 50, 88).max(1)
    for z in (a, b):
        z = z - z.mean(0)
        z = z / np.maximum(0.001, np.linalg.norm(z, axis=1, keepdims=True))
        g = z @ z.T
        mask = np.abs(np.arange(len(z))[:, None] - np.arange(len(z))) <= 2
        if len(z) > 6:
            pool(np.where(mask, -1, g).max(1))
        else:
            pool(np.zeros(1))
    v = np.asarray(result, dtype="f")
    if not np.isfinite(v).all():
        raise ValueError("non-finite music character")
    return v
