"""Favor recognizable shapes at selected, isolated four-key accents."""

import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, groupby, permutations
from pathlib import Path

from core import SLOTS

from geometry import chords
from rules import Chart
from v11.solver import refine
from v12 import COOLDOWN, TRAVEL_WINDOW
from v12.hands import DISTANCE, TRAVEL
from v12.motion import assess
from v12.phrasing import accent_strength
from v12.repair import locks, recheck

KINDS = ("rect", "square", "row4")
TABLE = Path(__file__).with_name("form_rates.json")


def templates():
    """Two compact, adjacent pairs or vertical pairs up to two rows apart."""
    for r in range(4):
        yield "row4", tuple(range(4 * r, 4 * r + 4))
    for x, y in combinations(range(4), 2):
        for a, b in combinations(range(4), 2):
            if b - a > 2 or (x // 2 == y // 2 and b - a > 1):
                continue
            kind = "square" if b - a == 1 and y - x == 1 else "rect"
            yield kind, (4 * a + x, 4 * a + y, 4 * b + x, 4 * b + y)


SHAPES = tuple(templates())


@dataclass(frozen=True)
class Accent:
    frame: int
    start: int
    tick: int
    panels: tuple
    kind: str
    gap: int
    free: bool


def accents(chart):
    """Use the same definition of a free four-key chord on either side."""
    notes = chart["notes"]
    times = [t for t, _ in groupby(notes, key=lambda n: n[0])]
    prior = -TRAVEL
    start = 0
    for i, (tick, g) in enumerate(groupby(notes, key=lambda n: n[0])):
        hits = list(g)
        if len(hits) == 4:
            ps = tuple(sorted(n[1] for n in hits))
            tags = chords(ps)
            kind = next((k for k in KINDS if k in tags), "other")
            gap = min(
                tick - times[i - 1] if i else COOLDOWN,
                times[i + 1] - tick if i + 1 < len(times) else COOLDOWN,
            )
            yield Accent(
                i, start, tick, ps, kind, gap, tick - prior >= TRAVEL and not any(n[2] for n in hits)
            )
        for _, _, end, _ in hits:
            if end:
                prior = max(prior, end)
        start += len(hits)


@lru_cache(maxsize=8192)
def moves(ps, basic):
    """Keep at least two cells and bound the displacement of each changed cell."""
    if {"diagline", "col4", "diamond4", "sym_lr", "sym_ud", "sym_180", "sym_90"}.intersection(
        chords(ps)
    ):
        return ()
    result = []
    for kind, target in SHAPES:
        before = set(ps) - set(target)
        if len(before) not in (1, 2):
            continue
        after = set(target) - set(ps)
        distance = min(
            max(DISTANCE[p][q] for p, q in zip(before, choice, strict=True))
            for choice in permutations(after)
        )
        if distance > 5:
            continue
        height = target[-1] // 4 - target[0] // 4
        if basic and height > 1:
            continue
        bonus = 0
        if kind == "rect":
            bonus = 0.18 * (target[1] - target[0] == 3) + 0.10 * (height == 1)
        if kind == "square":
            bonus = 0.12 * (target == (5, 6, 9, 10))
        if kind == "row4":
            bonus = 0.12 * (target[0] in (0, 12))
        result.append((kind, target, bonus - 0.42 * (len(before) - 1) - 0.08 * distance))
    return tuple(result)


@dataclass(frozen=True)
class Choice:
    slot: Accent
    kind: str
    target: tuple
    merit: float


def options(chart, plan, free, protected):
    """Use the actual panels on both sides of the selected chord."""
    notes = chart["notes"]
    times = [n[0] for n in notes]
    basic = plan["slot"] == "BSC" or float(plan["level"]) <= 5
    travel = max(TRAVEL, TRAVEL_WINDOW[plan["slot"]] + 1)
    for a in free:
        if a.kind != "other" or a.gap < travel or not a.free:
            continue
        if protected.intersection(range(a.start, a.start + 4)):
            continue
        left = bisect_right(times, a.tick - COOLDOWN)
        right = bisect_left(times, a.tick + COOLDOWN)
        blocked = {p for t, p, _, _ in notes[left:right] if t != a.tick}
        for kind, target, score in moves(a.panels, basic):
            if not blocked.intersection(target):
                yield Choice(a, kind, target, score)


def budget(n):
    return min(3, (n + 1) // 2)


def allowance(row, kind, *, guard=True):
    """First occurrences and repeats have separate quotas in the fitting data."""
    g, o = row["generated"], row["official"]
    count = o[kind] * min(1.0, g["free"] / max(o["free"], 1)) - g[kind]
    coverage = o[kind + "_charts"] * min(1.0, g["active"] / max(o["active"], 1)) - g[kind + "_charts"]
    first = min(max(0, count), max(0, coverage), row["first"][kind])
    more = min(max(0, count - first), row["repeat"][kind])
    # Total counts can be low even when a figure is already spread across
    # too many songs. Avoid amplifying it; allow small sampling fluctuations.
    if guard and -coverage > math.sqrt(g["active"]):
        more = 0
    return first / max(row["first"][kind], 1), more / max(row["repeat"][kind], 1)


def profile(c):
    return c["track"] + "-" + c["slot"]


def fraction(plan, kind):
    # Stable across batched and individual inference, independent of Python hash seeds.
    raw = f"{plan['id']}/{plan['track']}/{kind}".encode()
    return int.from_bytes(hashlib.blake2s(raw, digest_size=4).digest(), "big") / 2**32


def choose(plan, free, candidates, rates):
    previous = Counter(a.kind for a in free)
    room = budget(len(free))
    limits = {}
    for k in KINDS:
        n = len({z.slot.tick for z in candidates if z.kind == k})
        first, repeat = rates[k]
        value = min(room, n) * repeat if previous[k] else first
        limits[k] = math.floor(value + fraction(plan, k)) if n else 0
    if not any(limits.values()):
        return []
    weights = accent_strength(plan)

    def priority(z):
        a = z.slot
        familiar = any(x.kind == z.kind and x.panels == z.target for x in free)
        value = (
            z.merit
            + 0.19 * math.tanh(float(weights[a.frame]) / 2)
            + 0.14 * min(2, a.gap / 100)
            + 0.20 * familiar
        )
        return value, -a.tick, z.kind, z.target

    selected = []
    for z in sorted(candidates, key=priority, reverse=True):
        if limits[z.kind] <= 0:
            continue
        if any(
            q.slot.tick == z.slot.tick
            or (abs(q.slot.tick - z.slot.tick) < COOLDOWN and set(q.target).intersection(z.target))
            for q in selected
        ):
            continue
        limits[z.kind] -= 1
        selected.append(z)
        if len(selected) == room:
            break
    return selected


def propose(chart, plan, rates, protected):
    if 4 not in plan["counts"] or plan.get("requested"):
        return []
    free = [a for a in accents(chart) if a.free]
    candidates = list(options(chart, plan, free, protected))
    return choose(plan, free, candidates, rates[profile(chart)]) if candidates else []


def render(chart, selected):
    notes = list(chart["notes"])
    for z in selected:
        a = z.slot
        notes[a.start : a.start + 4] = [[a.tick, p, 0, -1] for p in z.target]
    return dict(chart, notes=notes)


def compile_rates(profiles, *, guard=True):
    """Validate the small aggregate table before generating a suite."""
    if set(profiles) != {f"{tr}-{s}" for tr in ("tap", "hold") for s in SLOTS}:
        raise ValueError("expected one four-key profile per track and difficulty")
    for row in profiles.values():
        for side in ("generated", "official"):
            data = row[side]
            if not (
                0 <= data["active"] <= min(row["charts"], data["free"])
                and sum(data[k] for k in KINDS) <= data["free"]
                and all(0 <= data[k + "_charts"] <= min(data[k], data["active"]) for k in KINDS)
            ):
                raise ValueError("inconsistent four-key counts")
        g = row["generated"]
        for k in KINDS:
            covered = g[k + "_charts"]
            if not (
                0 <= row["first"][k] <= g["active"] - covered
                and 0 <= row["repeat"][k] <= min(g["free"], 3 * covered)
            ):
                raise ValueError("inconsistent four-key opportunities")
    return {label: {k: allowance(r, k, guard=guard) for k in KINDS} for label, r in profiles.items()}


@lru_cache(maxsize=2)
def rates(*, guard=True):
    return compile_rates(json.loads(TABLE.read_text(encoding="utf-8"))["profiles"], guard=guard)


# A knight pair inside a larger chord is common in irregular shapes.
# Dedicated two-key knights and the rest of the technique library stay fixed.
REPLACEABLE = {"knight_in", "reach", "reach_border"}


def motifs(chart):
    return Counter((k, a, b) for k, a, b, _ in Chart(chart).detect() if k not in REPLACEABLE)


def acceptable(before, after):
    """Keep the original route on any lost figure, repetition, or extra effort."""
    old, new = before["checks"], after["checks"]
    if new.get("imperfect") or after["stats"]["repeated8"] < before["stats"]["repeated8"]:
        return False
    if any(
        new[k] > old[k] for k in ("fast_travel", "rapid_travel", "reach", "high_effort", "hand_cost")
    ):
        return False
    if before["chart"]["track"] == "hold":
        if any(
            new[k] != old[k]
            for k in (
                "during",
                "same_side",
                "same_hand",
                "rapid_same_hand",
                "release_side",
                "linked_doubles",
                "near_tip",
            )
        ):
            return False
    return not (motifs(before["chart"]) - motifs(after["chart"]))


def refine_chords(plan, row, preferences):
    if plan.get("requested") or 4 not in plan["counts"]:
        return None
    source = row["chart"]
    chosen = propose(source, plan, preferences, locks(plan))
    if not chosen:
        return None
    chart = render(source, chosen)
    details = dict(
        shaped_chords=len(chosen),
        shaped_panels=sum(len(set(z.slot.panels) - set(z.target)) for z in chosen),
        shaped_rectangles=sum(z.kind == "rect" for z in chosen),
        shaped_squares=sum(z.kind == "square" for z in chosen),
        shaped_rows=sum(z.kind == "row4" for z in chosen),
    )

    def rescore(c, p):
        checks = recheck(c, dict(row["checks"], **details))
        return assess(c, p, checks)

    revised = refine([plan], [chart], layout=rescore)[0]
    return revised if acceptable(row, revised) else None


def finish(options, rows, selected):
    if len(selected) != len(SLOTS):
        raise ValueError("expected one selected chart per difficulty")
    if any(options[j].get("requested") for j in selected):
        return
    for i in selected:
        if 4 in options[i]["counts"]:
            revised = refine_chords(options[i], rows[i], rates())
            if revised is not None:
                rows[i] = revised
