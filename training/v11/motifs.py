"""Phrase-aware movement, generated on the 4×4 grid without chart retrieval."""

import numpy as np

from core import SEED, TAGS

from geometry import D4, SMALL, SOURCE_STENCILS
from phrase_control import TEMPLATES, gesture
from v11.accents import EXPLICIT, draw_extra, restrict
from v11.phrases import answers, select
from v11.style import prior
from v11.texture import feasible, vary

# Size, number of panels per attack, largest interval, auxiliary prediction.
BANK = {k: (m, k2, dt, k) for k, (m, k2, dt) in TEMPLATES.items()}
BANK.update(
    {
        "sweep_reverse": (8, 1, 65, "four_h"),
        "sweep_repeat": (8, 1, 65, "four_h"),
        "four_d": (4, 1, 65, "four_v"),
        "box_turn": (4, 1, 65, "ring8"),
        "stair": (4, 1, 65, "weave4"),
        "sym_run": (4, 2, 100, "double_four"),
        "rotate_chord": (4, 2, 100, "double_four"),
        "columns": (4, 2, 100, "double_four"),
        "mini_l": (1, 3, 300, "knight"),
        "triangle": (1, 3, 300, "knight"),
        "row3": (1, 3, 300, "knight"),
        "col3": (1, 3, 300, "knight"),
        "square": (1, 4, 300, "knight"),
        "diamond4": (1, 4, 300, "knight"),
        "cross5": (1, 5, 300, "knight"),
        "plus5": (1, 5, 300, "knight"),
        "t5": (1, 5, 300, "knight"),
        "l5": (1, 5, 300, "knight"),
        "mirror_run": (4, 2, 100, "double_four"),
        "rows": (4, 2, 100, "double_four"),
        "pairs_run": (8, 1, 65, "lr_alt"),
        "point_run": (8, 1, 65, "lr_alt"),
        "all16": (16, 1, 65, "lr_alt"),
    }
)
CONTROLLED = BANK | EXPLICIT
# The route Transformer already produces some of these forms on its own.
# Scale the number of additional interventions relative to the fitted rate.
SCALE = {
    "four_h": 0.81,
    "four_v": 0.82,
    "lr_alt": 0.61,
    "weave4": 0.94,
    "double_four": 0.96,
    "ring8": 0.76,
    "ring12": 0.95,
    "sweep_reverse": 0.70,
    "sweep_repeat": 0.86,
    "four_d": 0.72,
    "stair": 0.54,
    "box_turn": 0.65,
    "sym_run": 0.65,
    "rotate_chord": 0.85,
    "columns": 0.65,
    "mini_l": 0.34,
    "triangle": 0.46,
    "row3": 0.38,
    "col3": 0.40,
    "square": 0.45,
    "diamond4": 0.76,
    "cross5": 0.74,
    "plus5": 0.74,
    "t5": 0.74,
    "l5": 0.74,
    "all16": 0.38,
    "mirror_run": 0.58,
    "rows": 0.52,
    "pairs_run": 0.31,
    "point_run": 0.22,
}

FORMS = {
    "mini_l": (0, 1, 4),
    "triangle": (0, 2, 5),
    "square": (0, 1, 4, 5),
    "row3": (0, 1, 2),
    "col3": (0, 4, 8),
    **{k: SOURCE_STENCILS[k] for k in ("diamond4", "cross5", "plus5", "t5", "l5")},
}


def place_form(points, rng, orient=True, sequence=False):
    # Pick a symmetry, normalize the footprint and translate it inside the pad.
    tr = D4[int(rng.integers(8)) if orient else int(rng.integers(4))]
    pts = [tr[p] for p in points]
    x, y = zip(*((p % 4, p // 4) for p in pts))
    dx = int(rng.integers(4 - max(x) + min(x))) - min(x)
    dy = int(rng.integers(4 - max(y) + min(y))) - min(y)
    result = [p + dx + 4 * dy for p in pts]
    return result if sequence else sorted(result)


def draw(tag, rng, gaps=None):
    if tag in EXPLICIT:
        return draw_extra(tag, rng, place_form, gaps)
    if tag in TEMPLATES:
        return gesture(tag, rng)
    order = rng.permutation(4).tolist()
    if tag in FORMS:
        return place_form(FORMS[tag], rng, orient=tag not in ("row3", "col3"))
    if tag == "four_d":
        return place_form((0, 5, 10, 15), rng, sequence=True)
    if tag == "stair":
        return place_form((0, 1, 5, 6), rng, sequence=True)
    if tag == "box_turn":
        return list(sorted(SMALL)[int(rng.integers(len(SMALL)))])
    if tag in ("sweep_reverse", "sweep_repeat"):
        f = list(range(4))[:: int(rng.choice([-1, 1]))]
        seq = [4 * order[0] + j for j in f] + [
            4 * order[1] + j for j in (f if tag == "sweep_repeat" else f[::-1])
        ]
        return [D4[6][p] for p in seq] if rng.random() < 0.19 else seq
    if tag == "sym_run":
        return [p for j in rng.choice(8, 4, replace=False) for p in (int(j), 15 - int(j))]
    if tag == "rotate_chord":
        # Two disjoint orbits of four panels give four unique rotating doubles.
        orbits = [(0, 3, 12, 15), (1, 7, 14, 8), (2, 11, 13, 4), (5, 6, 9, 10)]
        a, b = [int(rng.choice(orbits[i])) for i in order[:2]]
        out = []
        for _ in range(4):
            out.extend(sorted((a, b)))
            a, b = D4[4][a], D4[4][b]
        return out
    if tag == "mirror_run":
        return [
            p
            for i in order
            for p in sorted([4 * i + j for j in ([1, 2] if rng.integers(2) else [0, 3])])
        ]
    if tag in ("rows", "columns"):
        output = []
        for i in order:
            j = int(rng.integers(3))
            output.extend([4 * i + j, 4 * i + j + 1])
        return output if tag == "rows" else [D4[6][p] for p in output]
    if tag == "point_run":
        return [
            w
            for a in rng.choice(8, 4, replace=False)
            for w in ((int(a), 15 - int(a)) if rng.integers(2) else (15 - int(a), int(a)))
        ]
    if tag in ("pairs_run", "all16"):
        # A short adjacent pair in each gesture; the sixteen-key form
        # alternates sides and visits each panel once.
        keys = []
        flip = int(rng.integers(2))
        paths = rng.permutation([0, 1, 2, 3]).tolist()
        if tag == "all16":
            for j in range(4):
                for k in range(2):
                    a = 4 * (order if k == 0 else paths)[j] + 2 * (flip ^ k)
                    keys.extend([a, a + 1][:: int(rng.choice([-1, 1]))])
        else:
            for j, i in enumerate(order):
                a = 4 * i + 2 * (flip ^ (j % 2))
                keys.extend([a, a + 1][:: int(rng.choice([-1, 1]))])
        return keys
    raise ValueError(tag)


def eligible(plan, k, h, free, key, explicit):
    t = np.array(plan["times"])
    m, count, limit, aux = CONTROLLED[key]
    if len(t) < m:
        return np.empty(0, int), np.empty(0)
    roll = np.lib.stride_tricks.sliding_window_view
    window = roll(k, m)
    damage = abs(window - count).sum(1)
    ok = roll(free & (h == 0), m).all(1)
    if "hand_room" in plan:
        ok &= roll(np.asarray(plan["hand_room"]) >= count, m).all(1)
    if not explicit:
        # Preserve dense multi-panel accents. Moving some doubles between
        # adjacent passages is allowed if the new envelope is feasible.
        ok &= damage <= max(2, int(0.52 * m) if count == 1 else 3)
        ok &= window.max(1) <= max(2, count + 1)
        if key in FORMS:
            # Accents already in the arrangement can acquire a shape.
            # Never add a five-key hit just to satisfy a style prior.
            ok &= window[:, 0] == count
    if m > 1:
        gaps = roll(np.diff(t), m - 1)
        ok &= gaps.max(1) <= limit
        if key not in ("ring8", "ring12", "lr_alt", "rows", "columns", "missing_step", "roll3"):
            ok &= np.ptp(gaps, axis=1) <= np.maximum(2, gaps.min(1) * 0.08)
        if key == "lr_alt" and not explicit:
            ok &= gaps.max(1) <= 2.1 * gaps.min(1)
    if key in EXPLICIT:
        ok = restrict(key, t, window, ok, plan)
    pos = np.flatnonzero(ok)
    if not len(pos):
        return pos, np.empty(0)
    tag = np.log(0.001 + plan["tag_scores"][pos, TAGS.index(aux)])
    contrast = (tag - tag.mean()) / max(0.45, float(tag.std()))
    accent = roll(plan["accent"], m).mean(1)[pos]
    strong = roll(plan["onset_confidence"], m).mean(1)[pos]
    beat = plan["grid"]
    zero = beat["bars"][0] if beat["bars"] else beat["phase"]
    phase = (t[pos] - zero) / beat["period"]
    musical = 0.35 * np.cos(np.pi * phase * 2) + 0.18 * np.cos(np.pi * phase / 2)
    cost = (0.47 if count > 1 else 0.6) * damage[pos]
    return pos, contrast * 0.65 + musical + 0.19 * strong + 0.18 * (
        1 if count > 1 else -1
    ) * accent - cost


def draft(plan, k, free, h, settings, rng, request=None):
    if request and request not in CONTROLLED:
        raise ValueError("unknown movement")
    labels = [
        "ring12",
        "ring8",
        "all16",
        "weave4",
        "double_four",
        "mirror_run",
        "rows",
        "pairs_run",
        "point_run",
        "sweep_reverse",
        "four_v",
        "four_h",
        "lr_alt",
    ]
    labels.extend(k for k in BANK if k not in labels and k != "knight")
    if request:
        labels = [request] + [x for x in labels if x != request]
    n = len(k)
    hits = []
    budget = int(max(8, n * (0.125 if plan["slot"] == "BSC" else 0.16)))
    if request:
        budget += CONTROLLED[request][0]
    timing = plan["times"]
    for key in labels:
        m, amount, limit, _ = CONTROLLED[key]
        explicit = request == key
        goals = settings[key] if key in BANK else (0.0, 0.0)
        avg = goals[0] * n / 1000 * SCALE.get(key, 0.0)
        avg *= plan.get("motif_gain", {}).get(key, 1.0)
        if explicit:
            want = 1
        elif budget < m or avg <= 0:
            continue
        else:
            # Keep rare patterns rare and prefer distinctive paired returns.
            p = min(0.985, goals[1] * 1.14, max(0.001, avg))
            if rng.random() > p:
                continue
            want = min(4, max(1, int(avg / p + rng.random())))
        pos, weight = eligible(plan, k, h, free, key, explicit)
        if not len(pos):
            continue
        weight += 0.33 * rng.gumbel(size=len(pos))
        for raw in pos[np.argsort(-weight, kind="stable")[:30]]:
            j = int(raw)
            if not free[j : j + m].all():
                continue
            if not explicit and budget < m:
                break
            proposal = k.copy()
            proposal[j : j + m] = amount
            if not np.array_equal(k, proposal) and not feasible(plan, proposal):
                continue
            keys = draw(key, rng, np.diff(timing[j : j + m]) if key == "missing_step" else None)
            expected = m * amount
            if len(keys) != expected or len(set(keys)) != expected - int(key == "sweep_corner"):
                raise ValueError("self-collision in gesture")
            collision = False
            for i, tag, seq in hits:
                if abs(timing[i] - timing[j]) >= 2000:
                    continue
                for u, p in enumerate(keys):
                    if p in seq and any(
                        abs(timing[i + v // CONTROLLED[tag][1]] - timing[j + u // amount]) < 309
                        for v, old in enumerate(seq)
                        if old == p
                    ):
                        collision = True
                        break
                if collision:
                    break
            if collision:
                continue
            k[:] = proposal
            hits.append((j, key, keys))
            free[max(0, j - 1) : j + m + 1] = False
            budget -= m
            want -= 1
            if not want:
                break
    return hits


def adjacent(plan, k, h, frozen, rng):
    # Strengthen a repeated accent across chords if local acoustic support
    # and time allow. Never move an onset or add a hold.
    t = np.array(plan["times"])
    if len(k) < 4:
        return
    valid = (k == 1) & (h == 0) & (~frozen)
    prev = np.r_[False, (np.diff(t) <= 95) & (k[:-1] == 2)]
    nxt = np.r_[(np.diff(t) <= 95) & (k[1:] == 2), False]
    donors = np.flatnonzero((k == 2) & ~prev & ~nxt & ~frozen & (h == 0))
    possible = np.flatnonzero(valid & (prev | nxt))
    if not len(donors) or not len(possible):
        return
    strength = plan["accent"] + 0.25 * rng.gumbel(size=len(k))
    hot = possible[np.argsort(-(strength[possible] + 0.55 * (prev & nxt)[possible]))]
    cold = donors[np.argsort(strength[donors])]
    quota = min(len(hot), len(cold), int(0.075 * sum(k == 2)))
    test = k.copy()
    for a, b in zip(hot[:quota], cold[:quota]):
        if strength[a] < strength[b] - 0.75:
            continue
        test[b] = 1
        test[a] = 2
    if feasible(plan, test):
        k[:] = test


def decorate(plan, request=None, seed=SEED, reinforce=None):
    rng = np.random.default_rng([seed, plan.get("noise_id", plan["id"]), plan.get("candidate", 0), 71])
    settings = prior(plan)
    k = np.array(plan["counts"], int)
    h = np.array(list(map(len, plan["releases"])))
    vary(plan, k, h)
    pairs, locked = select(plan, settings, rng)
    # Do not tamper with the meter of an explicit movement request.
    free = ~locked
    if request:
        free[:] = True
    reserved = plan.get("reserved_frames", ())
    if reserved:
        free[list(reserved)] = False
    hits = draft(plan, k, free, h, settings, rng, request=request)
    if reinforce is None:
        adjacent(plan, k, h, ~free, rng)
    else:
        plan = dict(plan, grouped_accents=reinforce(plan, k, h, ~free, settings))
    accepted = []
    for i, j, n, sim in pairs:
        if any(j <= index < j + n for index in reserved):
            continue
        if request and not free[j : j + n].all():
            continue
        test = k.copy()
        test[j : j + n] = k[i : i + n]
        if not feasible(plan, test):
            continue
        k[:] = test
        accepted.append((i, j, n, sim))
    replies = answers(plan, settings, k, free, accepted, rng)
    first = np.r_[0, np.cumsum(k)].tolist()
    guide = {}
    for j, key, seq in hits:
        for u, p in enumerate(seq):
            guide[first[j] + u] = int(p)
    echoes = {}
    for i, j, n, _ in accepted:
        for u in range(first[j + n] - first[j]):
            echoes[first[j] + u] = first[i] + u
    if set(guide) & set(echoes):
        raise ValueError("competing hints")
    return dict(
        plan,
        counts=k.tolist(),
        guide=guide,
        echoes=echoes,
        returns=accepted,
        replies=replies,
        phrase_plan=[dict(start=j, tag=tag) for j, tag, _ in hits],
    )
