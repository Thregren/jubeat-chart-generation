"""Two-hand paths over complete sustained passages, in 300 Hz event time.

A pose assigns contact panels to hands, never the arrow graphic. A continuing
contact cannot silently change owners. Costs choose between feasible paths;
only collisions, spans, finger counts and lost ownership invalidate a path.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, groupby

from v12 import GRACE

SIDE = 0x3333  # left two columns
TRAVEL = 60
DISTANCE = tuple(
    tuple((p // 4 - q // 4) ** 2 + (p % 4 - q % 4) ** 2 for q in range(16)) for p in range(16)
)


@dataclass(frozen=True, slots=True)
class Frame:
    tick: int
    carry: tuple[int, ...]  # indices of earlier heads through release + grace, inclusive
    hits: tuple[int, ...]
    anchors: tuple[int, ...]  # carry and new holds
    recent: tuple[tuple[int, int], ...]  # previous contacts and available travel time

    @property
    def ids(self):
        return self.carry + self.hits


def passages(notes, grace=GRACE):
    """Split only when there is no ownership or short approach/departure to remember."""
    block = []
    if grace < 0:
        raise ValueError("negative release margin")
    for tick, group in groupby(range(len(notes)), lambda i: notes[i][0]):
        hits = tuple(group)
        fresh = tuple(i for i in hits if notes[i][2])
        prev = block[-1] if block else None
        if prev and tick <= prev.tick:
            raise ValueError("non-monotonic notes")
        carry = tuple(i for i in prev.anchors if notes[i][2] + grace >= tick) if prev else ()
        recent = ()
        if prev and (prev.anchors or fresh):
            # A long note might have ended just before this hit even when
            # the previous attack was several seconds ago.
            recent = tuple(
                (i, gap) for i in prev.ids if 0 < (gap := tick - max(prev.tick, notes[i][2])) < TRAVEL
            )
        if block and not (carry or recent):
            yield tuple(block)
            block = []
        block.append(Frame(tick, carry, hits, carry + fresh, recent))
    if block:
        yield tuple(block)


@lru_cache(65536)
def panels(mask):
    return tuple(i for i in range(16) if mask >> i & 1)


@lru_cache(65536)
def width(mask):
    if mask.bit_count() > 5:
        return 100
    return max((DISTANCE[p][q] for p, q in combinations(panels(mask), 2)), default=0)


def mask(ids, colors):
    bits = 0
    for i in ids:
        bits |= 1 << colors[i]
    return bits


@lru_cache(16384)
def partitions(keys):
    """Enumerate every admissible partition, including playing a chord with one hand."""
    if keys.bit_count() > 10:
        return ()
    result = []
    left = keys
    while True:
        right = keys ^ left
        if width(left) <= 5 and width(right) <= 5:
            result.append((left, right))
        if not left:
            return tuple(result)
        left = (left - 1) & keys


@lru_cache(32768)
def effort(left, right, anchors):
    """Soft preferences, measured in grid units. Crossings are allowed."""
    if not anchors:
        return 0.0
    score = 0.12 * ((left & ~SIDE).bit_count() + (right & SIDE).bit_count())
    if left and right:
        # Interleaved fingers cost less than actually crossing the arms.
        x = max(p % 4 for p in panels(left)) - min(p % 4 for p in panels(right))
        score += 0.38 * max(0, x)
    for hand in (left, right):
        n = hand.bit_count()
        if n < 2:
            continue
        d = width(hand)
        locked = (hand & anchors).bit_count()
        score += 0.035 * d + 0.20 * max(0, n - 2) ** 2
        if locked:
            score += 0.13 * max(0, d - 2) + 0.45 * (d == 5)
            score += 0.32 * max(0, locked - 1) + 0.52 * max(0, n - 2)
            # When neither hand is free, prefer placing the extra tap
            # within an easy reach of its anchor. Keep plain chords intact.
            if d == 5 and locked < n and left & anchors and right & anchors:
                score += 0.60
    return score


@lru_cache(32768)
def approach(before, after, gaps):
    """Prefer nearby landings of a recently occupied hand over large jumps."""
    cost = 0.0
    for old, new in zip(before, after, strict=True):
        if not old or not new:
            continue
        for p, gap in gaps:
            if not (old >> p & 1):
                continue
            # A reach within the same pose already gets its spatial cost.
            dist = max((DISTANCE[p][q] for q in panels(new)), default=0)
            cost = max(cost, (TRAVEL - gap) / TRAVEL * max(0, dist - 5) * 0.27)
    return cost


@dataclass(frozen=True, slots=True)
class Path:
    faults: tuple[tuple[int, str], ...]
    cost: float
    # One (left mask, right mask, incremental cost) per frame, only on success.
    poses: tuple[tuple[int, int, float], ...]


def solve(block, colors):
    """Exact shortest path across admissible poses. Never return a partial witness."""
    states = {}
    history = []
    faults = []
    for j, frame in enumerate(block):
        keys = mask(frame.ids, colors)
        carry = mask(frame.carry, colors)
        anchors = mask(frame.anchors, colors)
        choices = partitions(keys)
        if keys.bit_count() != len(frame.ids) or not choices:
            faults.append((j, "collision" if keys.bit_count() != len(frame.ids) else "span"))
            states = {}
            continue
        gaps = tuple((colors[i], gap) for i, gap in frame.recent)
        next_states = {}
        for pose in choices:
            base = effort(*pose, anchors)
            if not states:
                next_states[pose] = (base, None, base)
                continue
            best = None
            for prev, (value, _, _) in states.items():
                if (prev[0] ^ pose[0]) & carry:
                    continue
                delta = base + (approach(prev, pose, gaps) if gaps else 0.0)
                item = (value + delta, prev, delta)
                if best is None or item < best:
                    best = item
            if best:
                next_states[pose] = best
        if not next_states:
            # Continue to diagnose independent faults, but reject this path.
            faults.append((j, "owner"))
        history.append(next_states)
        states = next_states
    if faults:
        return Path(tuple(faults), 0.0, ())
    pos = min(states, key=lambda pose: states[pose][0])
    cost = states[pos][0]
    poses = []
    for layer in reversed(history):
        _, prev, delta = layer[pos]
        poses.append((*pos, delta))
        pos = prev
    return Path((), cost, tuple(reversed(poses)))


def audit(notes, grace=GRACE):
    """Recompute feasibility from the actual timed heads without generator metadata."""
    colors = [n[1] for n in notes]
    faults = []
    path = []
    for block in passages(notes, grace):
        result = solve(block, colors)
        faults.extend((block[j].tick, cause) for j, cause in result.faults)
        path.extend((f.tick, *pose) for f, pose in zip(block, result.poses))
    return faults, [] if faults else path
