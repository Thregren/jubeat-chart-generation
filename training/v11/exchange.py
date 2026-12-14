"""Bounded local recolouring of panel reservations.

Swapping two labels on a connected range of incompatible presses preserves
the cooldown. Evaluate every affected simultaneous contact, including holds
already active when the edited phrase begins.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import groupby

from rules import assign


def exchange(notes):
    ticks = [r[0] for r in notes]
    releases = [r[2] for r in notes]
    orig = tuple(r[1] for r in notes)
    until = [max(t + 309, e) for t, e in zip(ticks, releases)]
    active = set()
    frames = []
    affect = defaultdict(set)
    # Ends equal to another press are legal in the file format but may be
    # awkward to play. Treat reuse of the released panel as a separate cost.
    done = defaultdict(list)
    for i, e in enumerate(releases):
        if e:
            done[e].append(i)
    for t, group in groupby(range(len(notes)), key=ticks.__getitem__):
        start = tuple(group)
        active = {i for i in active if releases[i] > t}
        contact = tuple(active) + start
        idx = len(frames)
        end = tuple(done.get(t, ()))
        for i in contact + end:
            affect[i].add(idx)
        frames.append((contact, start, end))
        active.update(i for i in start if releases[i])

    def evaluate(colors, idx):
        contact, start, end = frames[idx]
        equal = any(colors[i] == colors[j] for i in start for j in end)
        keys = tuple(sorted(colors[i] for i in contact))
        if len(keys) != len(set(keys)):
            return (20, 0)
        if len(keys) < 2:
            return (int(equal), 0)
        _, reach, _, too_wide = assign(keys)
        return (int(equal) + int(too_wide), int(reach))

    def options(colors, score, idx):
        contact, start, end = frames[idx]
        keys = {colors[i] for i in contact}
        panels = [[] for _ in range(16)]
        for j, p in enumerate(colors):
            panels[p].append(j)
        boundary = [[ticks[i] for i in row] for row in panels]
        seen = set()
        for i in contact:
            p = colors[i]
            for q in range(16):
                if q in keys:
                    continue
                touched = {i}
                stack = [i]
                while stack and len(touched) <= 48:
                    j = stack.pop()
                    other = p if colors[j] == q else q
                    row = panels[other]
                    a = max(0, bisect_right(boundary[other], ticks[j]) - 1)
                    b = bisect_left(boundary[other], until[j])
                    for k in row[a:b]:
                        if until[k] > ticks[j] and k not in touched:
                            touched.add(k)
                            stack.append(k)
                if len(touched) > 48:
                    continue
                signature = (p, q, frozenset(touched))
                if signature in seen:
                    continue
                seen.add(signature)
                new = list(colors)
                changed = set()
                for k in touched:
                    new[k] = q if new[k] == p else p
                    changed.update(affect[k])
                scores = score.copy()
                for k in changed:
                    scores[k] = evaluate(new, k)
                penalty = sum(s[0] for s in scores)
                # A shallow plateau may allow a second, improving swap.
                if penalty > sum(s[0] for s in score) + 1:
                    continue
                cost = (
                    penalty,
                    sum(p1 != p2 for p1, p2 in zip(new, orig))
                    + 0.65 * sum(s[1] for s in scores)
                    + 0.08 * ((p % 4 - q % 4) ** 2 + (p // 4 - q // 4) ** 2),
                )
                yield cost, new, scores

    colors = orig
    score = [evaluate(colors, i) for i in range(len(frames))]
    for _ in range(3):
        old = sum(z[0] for z in score)
        if not old:
            break
        for idx in [i for i, v in enumerate(score) if v[0]]:
            if not score[idx][0]:
                continue
            count = sum(z[0] for z in score)
            candidates = sorted(options(colors, score, idx), key=lambda c: c[0])
            if candidates and candidates[0][0][0] >= count:
                more = []
                for cost, c, s in candidates[:12]:
                    trouble = [k for k, z in enumerate(s) if z[0] and (k == idx or not score[k][0])]
                    if not trouble:
                        continue
                    best = min(options(c, s, trouble[0]), key=lambda c: c[0], default=None)
                    if best:
                        more.append(best)
                candidates = sorted(candidates + more, key=lambda c: c[0])
            if candidates and candidates[0][0][0] < count:
                _, colors, score = candidates[0]
        if sum(z[0] for z in score) >= old:
            break
    result = sorted([a, col, e, q if col == p else -1] for (a, p, e, q), col in zip(notes, colors))
    return result, sum(p1 != p2 for p1, p2 in zip(colors, orig))
