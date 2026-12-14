"""Additional chart-scale context and separated re-strikes, independent of audio."""

from bisect import bisect_left
from collections import defaultdict
from statistics import median

from geometry import code
from rules import even


def restrikes(c):
    gaps = c.gaps
    for i, d in enumerate(gaps):
        if 180 < d <= 600 and c.ps[i] == c.ps[i + 1] == c.taps[i] == c.taps[i + 1]:
            label = "same_key_slow" if len(c.ps[i]) == 1 else "same_chord_slow"
            c.at(label, i, i + 1, f"{code(c.ps[i])} · {d} tick")
        if (
            i + 3 < len(c.ts)
            and c.single[i] >= 0
            and c.single[i + 1] >= 0
            and c.single[i] != c.single[i + 1]
            and c.single[i : i + 2] == c.single[i + 2 : i + 4]
        ):
            ds = gaps[i : i + 3]
            if 120 < max(ds) <= 300 and even(ds):
                c.at("abab_slow", i, i + 3, code(c.single[i : i + 4]))
        if 0 < i < len(gaps) - 1 and d <= 9 and min(gaps[i - 1], gaps[i + 1]) >= max(3 * d, 18):
            if c.taps[i] == c.ps[i] and c.taps[i + 1] == c.ps[i + 1]:
                c.at("offset_hit", i, i + 1, f"间隔 {d} tick · {d / 0.3:.1f} ms")


def peaks(c):
    """Use regular time samples, not onset-weighted estimates. No density-only difficulty claim."""
    if not c.ts or c.ts[-1] - c.ts[0] < 7200:
        return
    duration = 1200
    last = c.ts[-1] - duration + 1
    starts = list(range(c.ts[0], last, 300)) + [last]
    sums = [0]
    for ps in c.ps:
        sums.append(sums[-1] + len(ps))
    samples = []
    for a in starts:
        i = bisect_left(c.ts, a)
        j = bisect_left(c.ts, a + duration)
        samples.append((sums[j] - sums[i], i, j))
    base = median(n for n, _, _ in samples)
    picked = []
    cut = c.ts[0] + 0.85 * (c.ts[-1] - c.ts[0])
    earlier = max((n for n, i, j in samples if j > i and c.ts[j - 1] < cut), default=0)
    for n, i, j in sorted(samples, key=lambda x: -x[0]):
        if n < max(32, 1.5 * base):
            break
        if j - i < 20 or any(i < b and j > a for a, b in picked):
            continue
        picked.append((i, j))
        info = f"4 秒内 {n} 键、{j - i} 次起音 · 全谱窗口中位数 {base:g} 键"
        c.at("peak4", i, j - 1, info)
        if c.ts[i] >= cut and n >= 1.15 * earlier:
            c.at("late_peak", i, j - 1, info + f" · 前段最高 {earlier} 键")


def reuse_summary(charts):
    """Describe the previous-head interval on the very same key, including intervening notes."""
    result = defaultdict(list)
    for c in charts:
        prior = {}
        for t, p, r, q in c["notes"]:
            if p in prior:
                result[c["track"], c["slot"]].append(t - prior[p])
            prior[p] = t
    return result
