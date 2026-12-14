"""Diagnostics for hold design and panel motion on fitting families only."""

from collections import Counter

import numpy as np

from core import SLOTS, charts

from routing import plan_from_chart


def quant(v):
    return np.round(np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]), 3).tolist()


def stats(seq):
    stats = []
    for c in seq:
        p = plan_from_chart(c)
        ts = np.array(p["times"])
        n = np.array(p["counts"])
        beat = np.array(c["tempo"])
        h = np.array(list(map(len, p["releases"])))
        for i in np.flatnonzero(h):
            t = ts[i]
            e = max(p["releases"][i])
            ix = np.searchsorted(beat[:, 0], t, "right") - 1
            period = beat[max(ix, 0), 1] * 0.0003
            a = ts[i + 1] - t if i + 1 < len(ts) else 4000
            end = np.searchsorted(ts, e)
            nextgap = ts[end] - e if end < len(ts) else 4000
            gap = min(nextgap, e - ts[end - 1])
            stats.append(
                [
                    t,
                    e,
                    e - t,
                    period,
                    (e - t) / period,
                    n[i],
                    h[i],
                    a / period,
                    nextgap / period,
                    gap,
                    end - i - 1,
                    (a + t - e) / period,
                ]
            )
    t, e, d, p, r, n, h, a, nextgap, gap, busy, after = np.array(stats).T
    print(
        len(seq),
        len(d),
        "holds",
        int(h.sum()),
        "mixed",
        round((n > h).mean(), 3),
        "pair%",
        round((h >= 2).mean(), 3),
        "isolated",
        round((busy == 0).mean(), 3),
        "release%",
        round((gap == 0).mean(), 3),
        "near15",
        round((gap <= 15).mean(), 3),
    )
    print(
        "dur",
        quant(d),
        "nextIOI",
        quant(a),
        "most (beats)",
        Counter(np.round(r * 8) / 8).most_common(11),
    )
    print(
        "next/duration (most common)",
        Counter((round(u * 4) / 4, round(v * 4) / 4) for u, v in zip(a, r)).most_common(12),
    )
    print(
        "isolation margin",
        Counter(np.round(after[busy == 0] * 8) / 8).most_common(8),
        "median:",
        quant(after),
    )
    print("busy", quant(busy), "nextgap", quant(nextgap), "tail near", quant(gap))
    print(
        "lead freq",
        np.round([np.mean(abs(r - np.round(r * m) / m) * p <= 2) for m in [1, 2, 4, 8, 12, 24, 48]], 3),
    )
    print(
        "dur aligned | nextgap positive", Counter(np.round(nextgap[nextgap > 0] * 8) / 8).most_common(9)
    )


def main():
    fit = [c for c in charts() if not c["val"] and c["track"] == "hold"]
    assert len(fit) == 507
    for slot in SLOTS:
        print(slot)
        stats([c for c in fit if c["slot"] == slot])


if __name__ == "__main__":
    main()
