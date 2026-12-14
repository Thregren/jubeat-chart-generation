"""Composite layouts and multi-onset phrasing."""

from bisect import bisect_left

from geometry import SHAPES, change, code, delta, family, span
from rules import contiguous, even, line


def sequences(c):
    s, ps, g = c.single, c.ps, c.gaps
    for i in range(len(ps) - 2):
        a, b, d = s[i : i + 3]
        u, v = g[i : i + 2]
        if min(a, b, d) >= 0 and max(u, v) <= 120:
            if min(u, v) <= 60 and abs(max(u, v) - 2 * min(u, v)) <= 3:
                x, y = delta(a, b)
                w, z = delta(b, d)
                if (
                    x == 2 * w and y == 2 * z and u > v or w == 2 * x and z == 2 * y and v > u
                ) and max(abs(x + w), abs(y + z)) == 3:
                    c.at("missing_step", i, i + 2)
            if len({a, b, d}) == 3 and max(u, v) <= 24 and max(span(a, b)[1], span(b, d)[1]) <= 1:
                c.at("roll3", i, i + 2)
        if i + 3 >= len(ps):
            continue
        four = ps[i : i + 4]
        gaps = g[i : i + 3]
        if max(gaps) <= 100 and even(gaps):
            if all(len(v) == 2 for v in four) and all(len(v) == 2 for v in c.taps[i : i + 4]):
                for j in range(8):
                    a1 = tuple(four[h][(j >> h) & 1] for h in range(4))
                    a2 = tuple(four[h][1 - ((j >> h) & 1)] for h in range(4))
                    if line(a1) and line(a2) and len(set(a1 + a2)) == 8:
                        c.at("double_four", i, i + 3, code(a1) + " / " + code(a2))
                        break
            if all(len(p) >= 2 for p in four):
                if all(change(p, 3) == p for p in four):
                    c.at("sym_run", i, i + 3)
                if all(change(p, 1) == p for p in four):
                    c.at("mirror_run", i, i + 3)
                if all(change(four[j], 4) == four[j + 1] for j in range(3)) and four[0] != four[1]:
                    c.at("rotate_chord", i, i + 3)
            if len(set().union(*four)) == 16 and sum(map(len, four)) == 16:
                c.at("sweep16", i, i + 3)
        if max(gaps) <= 65 and min(s[i : i + 4]) >= 0:
            if len(set(s[i : i + 4])) == 4 and max(gaps) <= 25 and even(gaps):
                c.at("rapid_four", i, i + 3)
            if (
                i + 7 < len(s)
                and min(s[i : i + 8]) >= 0
                and max(g[i : i + 7]) <= 65
                and even(g[i : i + 7])
            ):
                t = s[i : i + 8]
                if line(t[:4]) and line(t[4:]):
                    l, r = delta(*t[:2]), delta(*t[4:6])
                    if l == r:
                        c.at("sweep_repeat", i, i + 7)
                    elif l == (-r[0], -r[1]):
                        c.at("sweep_reverse", i, i + 7)
                    elif not l[0] * r[0] + l[1] * r[1]:
                        c.at("sweep_corner", i, i + 7)
                if len(set(t)) == 8 and all(span(t[j], t[j + 1]) == (0, 1) for j in (0, 2, 4, 6)):
                    c.at("pairs_run", i, i + 7)
                if len(set(t)) == 8 and all(t[j] + t[j + 1] == 15 for j in (0, 2, 4, 6)):
                    c.at("point_run", i, i + 7)
                if any(t[0] == x for x in t[1:]):
                    continue
                if (
                    i + 15 < len(s)
                    and min(s[i : i + 16]) >= 0
                    and len(set(s[i : i + 16])) == 16
                    and max(g[i : i + 15]) <= 65
                    and even(g[i : i + 15])
                ):
                    c.at("all16", i, i + 15)
    for a, b in contiguous(x >= 2 and x == y for x, y in zip(map(len, ps), list(map(len, ps))[1:])):
        if b - a < 3:
            continue
        for i in range(a, b - 2):
            if max(g[i : i + 3]) > 105:
                continue
            keys = set().union(*ps[i : i + 4])
            if len(keys) < 5:
                continue
            if (
                all(len({p % 4 for p in ch}) == 1 for ch in ps[i : i + 4])
                and len({p % 4 for p in keys}) == 4
            ):
                c.at("columns", i, i + 3)
            if (
                all(len({p // 4 for p in ch}) == 1 for ch in ps[i : i + 4])
                and len({p // 4 for p in keys}) == 4
            ):
                c.at("rows", i, i + 3)
    # Detect literal repeated subsequences with equal gaps, independently of measure boundaries.
    last = {}
    for i in range(len(ps) - 5):
        for n in (3, 4, 5, 6, 8):
            j = i + n
            if i < last.get(n, 0) or j + n > len(ps) or ps[i] != ps[j] or ps[i:j] != ps[j : j + n]:
                continue
            if sum(g[i:j]) > c.period[i] * 6 or len(set(ps[i:j])) < 3:
                continue
            if any(abs(g[h] - g[h + n]) > 2 for h in range(i, j - 1)):
                continue
            c.at("repeat_unit", i, j + n - 1, f"{n} 个起音 × 2")
            last[n] = j + n
            break


def holds(c):
    ts = c.ts
    for (a, p, b, q), (t, r, e, s) in zip(c.long, c.long[1:]):
        if a < t and 0 < t - b <= 45:
            c.hit("release_gap", b, t)
        if a == t and q == r and s == p:
            c.hit("arrow_swap", a, min(b, e))
        if a < t < b and p % 4 // 2 != r % 4 // 2:
            c.hit("two_sides", t, min(b, e))
    starts = sorted({a for a, p, b, q in c.long})
    for i in range(len(starts) - 2):
        a, b, d = starts[i : i + 3]
        if d - a > 2.1 * c.beat(a):
            continue
        heads = [tuple(p for p in c.frames[t] if (t, p) in c.holds) for t in (a, b, d)]
        if all(len(v) == 1 for v in heads):
            x, y, z = [v[0] for v in heads]
            if x % 4 // 2 == z % 4 // 2 != y % 4 // 2:
                c.hit("hold_alternate", a, d)
            if line([x, y, z]):
                c.hit("hold_line", a, d)
    for t, ps in c.ends.items():
        # Full silhouette visible at a release even if some holds continue.
        if not c.frames.get(t):
            continue
        combo = set(c.frames[t]) | set(ps)
        if len(combo) >= 5:
            k = SHAPES.get(family(tuple(sorted(combo))))
            if k == "h8":
                c.hit("release_h", t)
        if len(ps) >= 2 and len(c.frames[t]) >= 2:
            c.hit("release_chord", t)
    for a, p, b, q in c.long:
        i = bisect_left(ts, b)
        if i < len(ts) and 0 < ts[i] - b <= 30 and c.taps[i]:
            c.hit("release_follow", b, ts[i])
        prev = bisect_left(ts, a) - 1
        if prev >= 0 and a - ts[prev] <= 45 and any(span(p, z)[1] == 3 for z in c.taps[prev]):
            c.hit("jump_hold", ts[prev], a)


def interleaved(c):
    """Eight-attack cells suggested by repeated cross-family phrases.

    A seven-note fragment can lead into or out of a chord, with a one- or
    two-step gap to the chord. Keep it separate from the simultaneous double slide.
    """
    s, g = c.single, c.gaps
    for i in range(len(s) - 7):
        block = s[i : i + 8]
        ds = g[i : i + 7]
        if min(block) >= 0:
            if max(ds) > 90 or not even(ds) or len(set(block)) != 8:
                continue
            first, second = block[::2], block[1::2]
            if line(first) and line(second):
                c.at("weave4", i, i + 7, code(first) + " / " + code(second))
            continue
        for first_chord in (True, False):
            j = i if first_chord else i + 7
            if len(c.taps[j]) < 2 or len(c.taps[j]) != len(c.ps[j]):
                continue
            route = block[1:] if first_chord else block[:-1]
            internal = ds[1:] if first_chord else ds[:-1]
            join = ds[0] if first_chord else ds[-1]
            if min(route) < 0 or len(set(route)) != 7 or max(internal) > 90 or not even(internal):
                continue
            step = sum(internal) / len(internal)
            if min(abs(join - step), abs(join - 2 * step)) > max(2, step * 0.08):
                continue
            first, second = route[::2], route[1::2]
            if line(first) and line(second):
                c.at(
                    "chord_weave" if first_chord else "weave_chord",
                    i,
                    i + 7,
                    code(first) + " / " + code(second),
                )
