"""Deterministic multi-label event detectors, 300 ticks/s. No trained weights."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, pairwise

from geometry import (
    R8,
    R12,
    SHAPES,
    SMALL,
    change,
    chords,
    code,
    delta,
    family,
    shape,
    span,
)


def even(gaps):
    return max(gaps) - min(gaps) <= max(2, min(gaps) * 0.08)


def line(ps):
    d = delta(ps[0], ps[1])
    if max(map(abs, d)) != 1 or any(delta(a, b) != d for a, b in pairwise(ps)):
        return ""
    return "v" if d[0] == 0 else "h" if d[1] == 0 else "d"


def contiguous(flags):
    start = None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        if not v and start is not None:
            yield start, i
            start = None
    if start is not None:
        yield start, i + 1


def subframes(frames, start, end):
    return [p for ps in frames[start:end] for p in ps]


class Chart:
    def __init__(self, c):
        assert c.get("tick_hz", 300) == 300
        self.c = c
        self.bars = c["bars"]
        self.beats = c["beats"]
        self.tempo = sorted(c["tempo"])
        self.frames = defaultdict(list)
        self.long = []
        self.ends = defaultdict(list)
        self.holds = {}
        self.events = []
        for t, p, r, q in c["notes"]:
            self.frames[t].append(p)
            if r:
                self.long.append((t, p, r, q))
                self.ends[r].append(p)
                self.holds[t, p] = (r, q)
        self.ts = sorted(self.frames)
        self.ps = [tuple(sorted(self.frames[t])) for t in self.ts]
        self.gaps = [b - a for a, b in pairwise(self.ts)]
        self.taps = [
            tuple(p for p in ps if (t, p) not in self.holds) for t, ps in zip(self.ts, self.ps)
        ]
        self.single = [
            ps[0] if len(ps) == 1 and len(us) == 1 else -1 for ps, us in zip(self.ps, self.taps)
        ]
        self.period = [self.beat(t) for t in self.ts]

    def beat(self, t):
        i = bisect_right(self.tempo, t, key=lambda a: a[0]) - 1
        return self.tempo[max(0, i)][1] * 0.0003

    def hit(self, k, a, b=None, detail=""):
        self.events.append((k, a, a if b is None else b, detail))

    def at(self, k, i, j, detail=""):
        self.hit(k, self.ts[i], self.ts[j], detail)

    def detect(self):
        for t, ps in zip(self.ts, self.ps):
            for key in chords(ps):
                self.hit(key, t)
        self.slides()
        self.rings()
        self.runs()
        self.rhythms()
        self.sustains()
        self.phrases()
        self.hands()
        from compound import holds, interleaved, sequences
        from context_rules import peaks, restrikes

        sequences(self)
        interleaved(self)
        restrikes(self)
        peaks(self)
        if self.long:
            from handoff import detect as handoffs

            holds(self)
            handoffs(self)
        return sorted(set(self.events), key=lambda e: (e[1], e[2], e[0], e[3]))

    def slides(self):
        s, g, ps = self.single, self.gaps, self.ps
        for i in range(len(s) - 2):
            if max(g[i : i + 2]) > 65 or not even(g[i : i + 2]):
                continue
            a, b, c = s[i : i + 3]
            if min(a, b, c) >= 0:
                orient = line((a, b, c))
                if orient:
                    self.at("three_" + orient, i, i + 2)
                    if (
                        i
                        and s[i - 1] >= 0
                        and g[i - 1] <= 65
                        and even(g[i - 1 : i + 2])
                        and line(s[i - 1 : i + 3])
                    ):
                        self.at("four_" + orient, i - 1, i + 2)
                        if (
                            i >= 5
                            and min(s[i - 5 : i - 1]) >= 0
                            and line(s[i - 5 : i - 1])
                            and max(g[i - 5 : i + 2]) <= 65
                            and even(g[i - 5 : i + 2])
                        ):
                            self.at("two_lines", i - 5, i + 2)
                elif a != c and span(a, b) == span(b, c) == (0, 1):
                    self.at("bend", i, i + 2)
                if i + 3 < len(s) and g[i + 2] <= 65 and s[i + 3] >= 0 and even(g[i : i + 3]):
                    d = s[i + 3]
                    if (a, b, c, d) in SMALL:
                        self.at("box_turn", i, i + 3)
                    if (
                        len({a, b, c, d}) == 4
                        and delta(a, b) == delta(c, d)
                        and span(a, b) == span(b, c) == (0, 1)
                        and not orient
                    ):
                        self.at("stair", i, i + 3)
                    if (
                        orient
                        and i + 4 < len(s)
                        and s[i + 3 : i + 5] == [b, a]
                        and max(g[i : i + 4]) <= 65
                        and even(g[i : i + 4])
                    ):
                        self.at("return5", i, i + 4)
            elif all(self.taps[i : i + 3]):
                paths = []
                for x in self.taps[i]:
                    for y in self.taps[i + 1]:
                        dx, dy = delta(x, y)
                        z = y + dy * 4 + dx
                        if z in self.taps[i + 2] and line((x, y, z)):
                            paths.append((x, y, z))
                if paths and any(len(u) > 1 for u in ps[i : i + 3]):
                    self.at("embedded", i, i + 2, code(paths[0]))
                    for left, right in combinations(paths, 2):
                        if len(set(left + right)) != 6:
                            continue
                        u, v = delta(*left[:2]), delta(*right[:2])
                        if u == v or u == (-v[0], -v[1]):
                            self.at(
                                "parallel" if u == v else "opposed",
                                i,
                                i + 2,
                                code(left) + " / " + code(right),
                            )
                            break
            if (
                i + 5 < len(s)
                and min(s[i : i + 6]) >= 0
                and max(g[i : i + 5]) <= 48
                and even(g[i : i + 5])
            ):
                left, right = s[i : i + 6 : 2], s[i + 1 : i + 6 : 2]
                if line(left) and line(right) and len(set(left + right)) == 6:
                    self.at("weave", i, i + 5)

    def rings(self):
        # Track every start including notes embedded in chords. A chain may contain several full revolutions.
        for seq, name in [(R8, "ring8"), (R12, "ring12")]:
            n = len(seq)
            pos = {v: i for i, v in enumerate(seq)}
            for step, label in [(1, "顺时针"), (-1, "逆时针")]:
                for i, ps in enumerate(self.taps):
                    for p in ps:
                        if p not in pos:
                            continue
                        k = pos[p]
                        if (
                            i
                            and self.gaps[i - 1] <= 120
                            and seq[(k - step) % n] in self.taps[i - 1]
                        ):
                            continue
                        j = i
                        while (
                            j + 1 < len(self.ts)
                            and self.gaps[j] <= 120
                            and seq[(k + step * (j + 1 - i)) % n] in self.taps[j + 1]
                        ):
                            j += 1
                        count = j - i + 1
                        if count < n // 2 + 1:
                            continue
                        if count < n:
                            self.at(name + "_arc", i, j, label + " · " + str(count) + " 格")
                        else:
                            for h in range(i, j + 2 - n, n):
                                composite = any(len(v) > 1 for v in self.ps[h : h + n])
                                self.at(
                                    name, h, h + n - 1, label + (" · 含同押" if composite else "")
                                )
                            if count >= 2 * n:
                                self.at("multi_ring", i, j, label + " · " + str(count // n) + " 圈")

    def runs(self):
        s = self.single
        g = self.gaps
        ps = self.ps

        def chain(name, minimum, fn, limit=75):
            for i, j in contiguous(d <= limit and fn(k) for k, d in enumerate(g)):
                if j - i + 1 >= minimum:
                    self.at(name, i, j)

        chain(
            "lr_alt",
            6,
            lambda i: s[i] >= 0 and s[i + 1] >= 0 and (s[i] % 4 < 2) != (s[i + 1] % 4 < 2),
            100,
        )
        chain(
            "ud_alt", 6, lambda i: s[i] >= 0 and s[i + 1] >= 0 and (s[i] < 8) != (s[i + 1] < 8), 100
        )
        chain("chord_rush", 4, lambda i: min(len(ps[i]), len(ps[i + 1])) >= 2, 100)
        chain("chord_single", 5, lambda i: (len(ps[i]) == 1) != (len(ps[i + 1]) == 1), 90)
        chain("triple_rush", 3, lambda i: min(len(ps[i]), len(ps[i + 1])) >= 3, 130)
        chain(
            "knight_rush",
            3,
            lambda i: all(len(v) == 2 and span(*v) == (1, 2) for v in ps[i : i + 2]),
            150,
        )
        chain(
            "side_rush",
            5,
            lambda i: s[i] >= 0 and s[i + 1] >= 0 and (s[i] % 4 < 2) == (s[i + 1] % 4 < 2),
        )
        chain(
            "split_chords",
            4,
            lambda i: len(ps[i]) == len(ps[i + 1]) == 2
            and abs(
                sum((1 if p % 4 < 2 else -1) for p in ps[i])
                - sum((1 if p % 4 < 2 else -1) for p in ps[i + 1])
            )
            == 4,
            110,
        )
        chain(
            "wide_jump", 4, lambda i: s[i] >= 0 and s[i + 1] >= 0 and span(s[i], s[i + 1])[1] == 3
        )
        chain("same_key", 3, lambda i: s[i] >= 0 and s[i] == s[i + 1], 180)
        chain("same_chord", 3, lambda i: len(ps[i]) >= 2 and ps[i] == ps[i + 1], 180)
        for i, d in enumerate(g):
            if d <= 120 and len(ps[i]) >= 2 and len(ps[i]) == len(ps[i + 1]) and ps[i] != ps[i + 1]:
                if shape(ps[i]) == shape(ps[i + 1]):
                    self.at("shift_chord", i, i + 1)
                if change(ps[i], 1) == ps[i + 1]:
                    self.at("mirror_chord", i, i + 1)
                if change(ps[i], 3) == ps[i + 1]:
                    self.at("point_chord", i, i + 1)
            if i + 3 >= len(s):
                continue
            if max(g[i : i + 3]) <= 120 and min(s[i : i + 4]) >= 0:
                a, b, c, e = s[i : i + 4]
                if a == c and b == e and a != b and even(g[i : i + 3]):
                    self.at("abab", i, i + 3)
                if a + b == c + e == 15 and a != c:
                    self.at("point_alternate", i, i + 3)
                if (
                    a % 4 + b % 4 == c % 4 + e % 4 == 3
                    and a // 4 == b // 4
                    and c // 4 == e // 4
                    and a != c
                ):
                    self.at("mirror_alternate", i, i + 3)
            if (
                i + 7 < len(s)
                and min(s[i : i + 8]) >= 0
                and max(g[i : i + 7]) <= 65
                and even(g[i : i + 7])
                and len(set(s[i : i + 8])) >= 7
            ):
                if all(not line(s[z : z + 3]) for z in range(i, i + 6)):
                    self.at("scatter", i, i + 7)

    def rhythms(self):
        ts = self.ts
        g = self.gaps
        periods = self.period
        # Quarter beat fractions are relative to the local TEMPO event.
        values = [
            (1, "beat"),
            (0.75, "dot8"),
            (2 / 3, "third2"),
            (0.5, "eighth"),
            (0.375, "dot16"),
            (1 / 3, "triplet"),
            (0.25, "sixteenth"),
            (1 / 6, "sext"),
            (0.125, "thirtytwo"),
        ]
        kinds = []
        for i, d in enumerate(g):
            per = periods[i]
            ratio = d / per
            v, k = min(values, key=lambda v: abs(v[0] - ratio))
            kinds.append(
                k if abs(v * per - d) <= min(max(2, v * per * 0.06), v * per * 0.16) else ""
            )
        for k in set(kinds) - {""}:
            for i, j in contiguous(x == k for x in kinds):
                if j - i >= (
                    3 if k in ("triplet", "sext", "thirtytwo", "dot8", "dot16", "third2") else 5
                ):
                    self.at(k, i, j)
        for i in range(len(g) - 3):
            a, b, c, d = g[i : i + 4]
            if abs(a - c) <= 2 and abs(b - d) <= 2 and abs(a + b - periods[i]) <= 3:
                if abs(a - 2 * b) <= 3:
                    self.at("swing", i, i + 4)
                elif abs(a - 3 * b) <= 3:
                    self.at("gallop", i, i + 4)
                elif abs(b - 3 * a) <= 3:
                    self.at("reverse_gallop", i, i + 4)
            if i + 5 < len(g) and kinds[i : i + 6] == ["sixteenth"] * 3 + ["triplet"] * 3:
                self.at("switch_43", i, i + 6)
            if i + 5 < len(g) and kinds[i : i + 6] == ["triplet"] * 3 + ["sixteenth"] * 3:
                self.at("switch_34", i, i + 6)
            if kinds[i : i + 4] == ["dot8", "dot8", "eighth", "dot8"] and kinds[i + 4 : i + 6] == [
                "dot8",
                "eighth",
            ]:
                self.at("tresillo", i, i + 6)
        if self.beats:

            def off(i):
                a = bisect_right(self.beats, ts[i]) - 1
                return a >= 0 and abs(ts[i] - self.beats[a] - periods[i] * 0.5) <= 3

            for i, j in contiguous(
                k == "beat" and off(i) and off(i + 1) for i, k in enumerate(kinds)
            ):
                if j - i >= 3:
                    self.at("offbeat", i, j)
        for (t, v), (u, w) in pairwise(self.tempo):
            if ts[0] <= u <= ts[-1] and abs(v / w - 1) >= 0.05:
                self.hit("tempo_change", u, detail=f"{6e7 / v:.1f} → {6e7 / w:.1f} BPM")
        # A burst and a final peak are chart-relative, not a skill rating.
        for i, j in contiguous(d <= 45 for d in g):
            if j - i >= 7:
                self.at("fast_burst", i, j)

    def sustains(self):
        if not self.long:
            return
        ts = self.ts
        for a, p, b, q in self.long:
            text = f"{p + 1} → {q + 1}"
            self.hit("hold", a, b, text)
            if b - a <= self.beat(a) / 2 + 2:
                self.hit("short_hold", a, b, text)
            if b - a >= self.beat(a) * 4 - 2:
                self.hit("long_hold", a, b, text)
            if span(p, q) == (0, 3):
                self.hit("full_arrow", a, b, text)
            x = bisect_right(ts, a)
            y = bisect_left(ts, b)
            if x == y:
                self.hit("hold_rest", a, b, text)
            else:
                hits = subframes(self.taps, x, y)
                if hits:
                    self.hit("hold_tap", a, b, text)
                if len(hits) >= 4:
                    self.hit("hold_busy", a, b, text)
                    if all((r % 4 < 2) != (p % 4 < 2) for r in hits):
                        self.hit("hold_opposite", a, b, text)
                    if any((r % 4 < 2) == (p % 4 < 2) and span(p, r)[1] == 3 for r in hits):
                        self.hit("hold_reach", a, b, text)
                    if len({r % 4 for r in hits}) == 4:
                        self.hit("hold_travel", a, b, text)
                if any(len(z) >= 2 for z in self.taps[x:y]):
                    self.hit("hold_chord", a, b, text)
                if any(t == q for t in hits):
                    self.hit("tail_tap", a, b, text)
                for i in range(x, y - 2):
                    v = self.single[i : i + 3]
                    if (
                        min(v) >= 0
                        and max(self.gaps[i : i + 2]) <= 65
                        and even(self.gaps[i : i + 2])
                        and line(v)
                    ):
                        self.hit("hold_slide", ts[i], ts[i + 2], text)
                        break
        active = {}
        for t in sorted(set(ts) | set(self.ends)):
            release = tuple(sorted(self.ends.get(t, ())))
            for p in release:
                active.pop(p)
            new = tuple(sorted(self.frames.get(t, ())))
            heads = tuple(p for p in new if (t, p) in self.holds)
            if release:
                if len(release) > 1:
                    self.hit("release_pair", t)
                if set(new) - set(heads):
                    self.hit("release_tap", t)
                if heads:
                    self.hit("relay", t)
                    for p in release:
                        for q in heads:
                            if span(p, q)[1] == 3:
                                self.hit("far_relay", t, detail=f"{p + 1} → {q + 1}")
                                if (p % 4 < 2) == (q % 4 < 2):
                                    self.hit(
                                        "relay_swap", t, self.holds[t, q][0], f"{p + 1} → {q + 1}"
                                    )
                if heads and any((p % 4 < 2) != (r % 4 < 2) for p in heads for r in release):
                    self.hit("relay_lr", t)
                if active:
                    self.hit("stagger_end", t)
                if new and len(set(release + new)) >= 5:
                    combo = tuple(sorted(set(release + new)))
                    self.hit("release_shape", t, detail=SHAPES.get(family(combo), code(combo)))
            if heads:
                if len(heads) != len(new):
                    self.hit("mixed_head", t)
                if len(heads) > 1:
                    tails = [self.holds[t, p] for p in heads]
                    ends = {r for r, _ in tails}
                    self.hit("hold_pair", t, max(ends))
                    self.hit("together" if len(ends) == 1 else "stagger_pair", t, max(ends))
                    vs = [delta(p, q) for p, (_, q) in zip(heads, tails)]
                    if len(set(vs)) == 1:
                        self.hit("arrow_parallel", t)
                    if any((-x, -y) in vs for x, y in vs):
                        self.hit("arrow_opposite", t)
                    if len({q for r, q in tails}) < len(heads):
                        self.hit("tail_shared", t)
                if active:
                    self.hit(
                        "overlap",
                        t,
                        min([v for v in active.values()] + [self.holds[t, p][0] for p in heads]),
                    )
                    if any(self.holds[t, p][0] < e for p in heads for e in active.values()):
                        self.hit("nested", t)
                for p in heads:
                    active[p] = self.holds[t, p][0]
                if len(active) >= 3:
                    self.hit("hold_stack", t, min(active.values()), str(len(active)) + " 格")
            if len(active) >= 2 and set(new) - set(heads) and len(active) > len(heads):
                self.hit("multi_hold_tap", t)
        assert not active

    def phrases(self):
        ts = self.ts
        ps = self.ps
        seen = {}
        routes = {}
        skeleton = {}
        prior = None
        # Separate recurrence of the onset skeleton from recurrence of the panel layout.
        for l, r in pairwise(self.bars):
            i = bisect_left(ts, l)
            j = bisect_left(ts, r)
            if j - i < 4:
                continue
            b = tuple(round(48 * (v - l) / (r - l)) for v in ts[i:j])
            if any(
                abs(round(48 * (v - l) / (r - l)) * (r - l) / 48 - (v - l)) > 2.1 for v in ts[i:j]
            ):
                continue
            layout = tuple(ps[i:j])
            items = (b, layout)
            if items in seen:
                old = seen[items]
                self.at(
                    "bar_copy" if old[1] == l else "bar_reprise",
                    i,
                    j - 1,
                    f"前次 {old[0] / 300:.2f} s",
                )
            elif b in skeleton:
                ref = skeleton[b]
                self.at("bar_reroute", i, j - 1, f"前次 {ref / 300:.2f} s")
                for k in (1, 2, 3, 4, 5):
                    alt = (b, tuple(change(u, k) for u in layout))
                    if alt in seen:
                        self.at(
                            "bar_mirror" if k in (1, 2) else "bar_rotate",
                            i,
                            j - 1,
                            f"前次 {seen[alt][0] / 300:.2f} s",
                        )
                        break
            seen[items] = (l, r)
            skeleton[b] = l
            if layout in routes and routes[layout][0] != b:
                self.at("bar_retime", i, j - 1, f"前次 {routes[layout][1] / 300:.2f} s")
            routes[layout] = (b, l)
            if prior and prior[0] == l:
                oldi, oldj = prior[1:]
                if j - i >= 2 * (oldj - oldi) and j - i >= 10:
                    self.at("density_up", oldi, j - 1)
                if oldj - oldi >= 2 * (j - i) and oldj - oldi >= 10:
                    self.at("density_down", oldi, j - 1)
            prior = (r, i, j)
        # Distinct recurring subdivisions in disjoint zones, on an inferred pulse.
        consecutive = {}
        for idx, l in enumerate(self.bars):
            period = self.beat(l)
            stop = l + round(4 * period)
            i = bisect_left(ts, l - 2)
            j = bisect_left(ts, stop - 2)
            if j - i < 6 or ts[-1] < stop - period or abs(self.beat(stop - 1) / period - 1) > 0.02:
                continue
            zones = [set() for _ in ZONES]
            for h in range(i, j):
                for p in ps[h]:
                    for z in ZONE_IDS[p]:
                        zones[z].add(h)
            for k, (name, _) in enumerate(ZONES):
                pulse = zones[k]
                if len(pulse) < 4:
                    continue
                other = set().union(*(zones[z] for z in COMPLEMENT[k]))
                if len(other) < 3 or len(other - pulse) < 2 or len(pulse - other) < 1:
                    continue
                times = sorted(pulse)
                if any(
                    min(abs(ts[v] - ts[u] - period / m) for m in (1, 2)) > 3
                    for u, v in pairwise(times)
                ):
                    continue
                steps = {round((ts[v] - ts[u]) / period * 2) for u, v in pairwise(times)}
                if len(steps) != 1 or ts[times[-1]] - ts[times[0]] < 2.45 * period:
                    continue
                if len(set(subframes(ps, i, j))) < 4:
                    continue
                tag = "mix_side" if k < 4 else "mix_rail"
                detail = name + (" · 四分" if 2 in steps else " · 八分")
                self.at(tag, i, j - 1, detail)
                prev = consecutive.get(detail)
                if prev and prev[0] == idx - 1 and abs(prev[1] - l) <= 3:
                    self.at(tag + "_long", prev[2], j - 1, detail)
                consecutive[detail] = (idx, stop, i)

    def hands(self):
        if not self.long and all(len(p) < 2 for p in self.ps):
            return
        fixed = defaultdict(list)
        active = {}
        for t, ps in zip(self.ts, self.ps):
            active = {p: res for p, res in active.items() if res[1] > t}
            for p in ps:
                if (t, p) in self.holds:
                    active[p] = (t, self.holds[t, p][0])
            contact = tuple(sorted(set(active).union(ps)))
            if len(contact) < 2:
                continue
            bits, reach, border, large = assign(contact)
            if reach:
                self.hit("reach", t, detail=code(contact))
            if border:
                self.hit("reach_border", t, detail=code(contact))
            if large:
                self.hit("span_load", t, detail=code(contact))
            if active and reach:
                self.hit("reach_hold", t)
            if bits and active:
                for p, (a, b) in active.items():
                    owners = {int(bool(m & (1 << contact.index(p)))) for m in bits}
                    if len(owners) == 1:
                        fixed[a, p, b].append((t, owners.pop()))
        for (a, p, b), seq in fixed.items():
            if len({v for t, v in seq}) > 1:
                self.hit("swap_hint", a, b, f"{p + 1} 号 · 分配偏好发生变化")


ZONES = [
    ("左半", set(p for p in range(16) if p % 4 < 2)),
    ("右半", set(p for p in range(16) if p % 4 >= 2)),
    ("上半", set(range(8))),
    ("下半", set(range(8, 16))),
]
ZONES += [("第%d行" % (r + 1), set(range(r * 4, r * 4 + 4))) for r in range(4)]
ZONES += [("第%d列" % (r + 1), set(range(r, 16, 4))) for r in range(4)]
ZONE_IDS = [[i for i, (_, z) in enumerate(ZONES) if p in z] for p in range(16)]
COMPLEMENT = [
    [k ^ 1] if k < 4 else [j for j in range(k // 4 * 4, k // 4 * 4 + 4) if k != j]
    for k in range(12)
]


@lru_cache(None)
def diameter(ps):
    if len(ps) > 5:
        return 100
    return max((sum(x * x for x in delta(p, q)) for p, q in combinations(ps, 2)), default=0)


@lru_cache(None)
def assign(ps):
    """Enumerate static two-hand partitions. No posture or individual training data."""
    half = tuple(p for p in ps if p % 4 < 2)
    other = tuple(p for p in ps if p % 4 >= 2)
    fixed = max(diameter(half), diameter(other))
    if len(ps) > 10:
        return (), False, False, True
    if fixed <= 4 and len(ps) < 3:
        return (), False, False, False
    costs = []
    best = 100
    for mask in range(1 << len(ps)):
        left = tuple(p for i, p in enumerate(ps) if mask >> i & 1)
        right = tuple(p for i, p in enumerate(ps) if not mask >> i & 1)
        d1, d2 = diameter(left), diameter(right)
        d = max(d1, d2)
        best = min(best, d)
        if d <= 5:
            cross = sum(p % 4 >= 2 for p in left) + sum(p % 4 < 2 for p in right)
            costs.append((cross * 3 + d1 + d2, mask))
    score = min((v for v, m in costs), default=0)
    return (
        tuple(m for v, m in costs if v <= score + 1),
        fixed > 8 and best <= 5,
        fixed == 5 and best <= 4,
        best > 5,
    )
