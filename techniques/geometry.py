"""Zero-based, row-major. Geometry is about layouts, not actual fingering."""

from functools import lru_cache
from itertools import combinations


def xy(p):
    return p % 4, p // 4


def delta(p, q):
    return q % 4 - p % 4, q // 4 - p // 4


def span(p, q):
    return tuple(sorted(map(abs, delta(p, q))))


def code(ps):
    return ".".join(str(p + 1) for p in ps)


def transforms(p):
    x, y = xy(p)
    return (
        p,
        3 - x + 4 * y,
        x + 4 * (3 - y),
        15 - p,
        3 - y + 4 * x,
        y + 4 * (3 - x),
        y + 4 * x,
        15 - y - 4 * x,
    )


D4 = list(zip(*(transforms(i) for i in range(16))))


@lru_cache(None)
def change(ps, k):
    return tuple(sorted(D4[k][p] for p in ps))


def shape(ps):
    x = min(p % 4 for p in ps)
    y = min(p // 4 for p in ps)
    return tuple(sorted(p - x - 4 * y for p in ps))


def family(ps):
    return min(shape(change(ps, k)) for k in range(8))


def draw(*lines):
    return tuple(i for i, v in enumerate("".join(s.ljust(4) for s in lines)) if v == "#")


SOURCE_STENCILS = {
    "l5": draw("#", "#", "###"),
    "l6": draw("#", "#", "#", "###"),
    "t5": draw("###", " #", " #"),
    "plus5": draw(" #", "###", " #"),
    "cross5": draw("# #", " #", "# #"),
    "v5": draw("# #", "# #", " #"),
    "h8": draw("#  #", "####", "#  #"),
    "x8": draw("#  #", " ##", " ##", "#  #"),
    "u7": draw("# #", "# #", "###"),
    "diamond4": draw(" #", "# #", " #"),
    "block6": draw("###", "###"),
    "diamond8": draw(" ##", "#  #", "#  #", " ##"),
    "block8": draw("####", "####"),
    "heart8": draw("#  #", "####", " ##"),
    "bracket5": draw("##", "#", "##"),
    "ladder6": draw("#  #", "#  #", "#  #"),
    "bar_mid6": draw("####", " ##"),
    "hourglass6": draw("# #", " #", " #", "# #"),
    "block5": draw("###", "##"),
    "zig_pair6": draw("##", " ##", "##"),
    "notches6": draw("## #", "# ##"),
    "bar_ends6": draw("####", "#  #"),
    "oval6": draw(" ##", "#  #", " ##"),
    "block_bar8": draw("##", "####", "   #", "  #"),
}
# Preserve the intended display orientation, then canonicalize for matching.
STENCILS = {key: family(ps) for key, ps in SOURCE_STENCILS.items()}
assert len(set(STENCILS.values())) == len(STENCILS)
SHAPES = {s: k for k, s in STENCILS.items()}
R8 = (1, 2, 7, 11, 14, 13, 8, 4)
R12 = (0, 1, 2, 3, 7, 11, 15, 14, 13, 12, 8, 4)
BOXES = [(p, p + 1, p + 5, p + 4) for p in (0, 1, 2, 4, 5, 6, 8, 9, 10)]


def cycles(seq):
    for t in (seq, seq[::-1]):
        for i in range(len(t)):
            yield t[i:] + t[:i]


SMALL = {s for box in BOXES for s in cycles(box)}
PAIRS = {
    (0, 1): "adj",
    (0, 2): "skip",
    (0, 3): "end",
    (1, 1): "diag",
    (1, 2): "knight",
    (1, 3): "far13",
    (2, 2): "far22",
    (2, 3): "far23",
    (3, 3): "corner",
}


@lru_cache(None)
def chords(ps):
    n = len(ps)
    labels = []
    if n < 2:
        return ()
    labels.append("n" + str(n) if n < 6 else "n6plus")
    xs = {p % 4 for p in ps}
    ys = {p // 4 for p in ps}
    if n == 2:
        a, b = ps
        dx, dy = delta(a, b)
        typ = PAIRS[span(a, b)]
        if dx == 0 or dy == 0:
            typ += "_v" if dx == 0 else "_h"
        labels.append(typ)
    else:
        if len(xs) == 1:
            labels.append("col" + str(n))
        if len(ys) == 1:
            labels.append("row" + str(n))
        if len({p % 4 - p // 4 for p in ps}) == 1 or len({p % 4 + p // 4 for p in ps}) == 1:
            labels.append("diagline")
        if n == 3 and len(xs) == len(ys) == 2:
            labels.append("mini_l" if max(xs) - min(xs) == max(ys) - min(ys) == 1 else "wide_l")
        if n == 3 and family(ps) == (0, 2, 5):
            labels.append("triangle")
        if n == 4 and len(xs) == len(ys) == 2:
            labels.append("square" if max(xs) - min(xs) == max(ys) - min(ys) == 1 else "rect")
            if ps == (0, 3, 12, 15):
                labels.append("corners4")
        key = SHAPES.get(family(ps))
        if key:
            labels.append(key)
        if any(span(p, q) == (1, 2) for p, q in combinations(ps, 2)):
            labels.append("knight_in")
    for i, k in enumerate(("sym_lr", "sym_ud", "sym_180"), 1):
        if ps == change(ps, i):
            labels.append(k)
    if n >= 4 and change(ps, 4) == ps:
        labels.append("sym_90")
    if len({p % 4 // 2 for p in ps}) == 1 and max(ys) - min(ys) == 3:
        labels.append("one_side_span")
    return tuple(labels)
