"""The self-contained 306-column input transform of research_20261214/audio_probe.py."""

import numpy as np
from scipy.signal import correlate, find_peaks


def descriptors(x):
    if len(x) < 65536:
        raise ValueError("audio too short for the global descriptor")
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::160]
    mag = np.abs(np.fft.rfft(frames * np.hanning(512).astype("f"), axis=1)).astype("f")
    mag /= np.percentile(mag.max(1), 95) + 1e-7
    spec = np.log1p(100 * mag)
    bands = np.array(
        [
            spec[:, i:j].mean(1)
            for i, j in [(1, 4), (4, 9), (9, 20), (20, 45), (45, 100), (100, 180), (180, 256)]
        ]
    )
    flux = np.maximum(0, np.diff(spec, axis=0)).mean(1)
    low = np.maximum(0, np.diff(spec[:, :7], axis=0)).mean(1)
    high = np.maximum(0, np.diff(spec[:, 80:], axis=0)).mean(1)
    vals = []

    def stats(y):
        vals.extend([y.mean(), y.std(), *np.percentile(y, [10, 50, 90])])

    for y in [*bands, mag.mean(1), flux, low, high]:
        stats(y)
        for size in [100, 400]:
            stats(y[: len(y) // size * size].reshape(-1, size).mean(1))
    for y in [flux, low, high]:
        z = y - y.mean()
        ac = correlate(z, z, mode="full", method="fft")[len(z) - 1 : len(z) + 200]
        ac = ac / (ac[0] + 1e-9)
        for i, j in [(6, 12), (12, 20), (20, 30), (30, 50), (50, 80), (80, 120), (120, 200)]:
            vals.extend([i + int(ac[i:j].argmax()), ac[i:j].max()])
        for threshold in (0.5, 1, 2):
            pos = find_peaks(y, prominence=threshold * y.std(), distance=6)[0]
            vals.append(len(pos) * 100 / len(y))
            stats(np.diff(pos) if len(pos) > 1 else np.array([0]))
            stats(np.histogram(pos, bins=np.arange(0, len(y), 400))[0])
    return list(map(float, vals))
