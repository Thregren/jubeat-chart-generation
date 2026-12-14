"""Optional fit-prior motif control and same-song repetition. No chart retrieval."""

from itertools import combinations

import numpy as np

from core import SEED, TAGS

from arrange import budget_capacity
from geometry import R8, R12
from profiles import profile

TEMPLATES = {
    "four_h": (4, 1, 65),
    "four_v": (4, 1, 65),
    "double_four": (4, 2, 100),
    "weave4": (8, 1, 90),
    "ring8": (8, 1, 120),
    "ring12": (12, 1, 120),
    "knight": (1, 2, 300),
    "lr_alt": (6, 1, 100),
}
KNIGHTS = [
    (a, b)
    for a, b in combinations(range(16), 2)
    if sorted([abs(a % 4 - b % 4), abs(a // 4 - b // 4)]) == [1, 2]
]


def gesture(key, rng):
    if key in ("ring8", "ring12"):
        a = np.asarray(R8 if key == "ring8" else R12)
        return np.roll(a[:: int(rng.choice([-1, 1]))], rng.integers(len(a))).tolist()
    if key == "knight":
        return list(KNIGHTS[rng.integers(len(KNIGHTS))])
    if key == "lr_alt":
        side = int(rng.integers(2))
        left = rng.choice([0, 1, 4, 5, 8, 9, 12, 13], 3, replace=False)
        right = rng.choice([2, 3, 6, 7, 10, 11, 14, 15], 3, replace=False)
        return np.stack((left, right)[:: 1 - 2 * side], axis=1).flatten().tolist()
    a, b = rng.choice(4, 2, replace=False)
    vertical = (key == "four_v") or (key in ("weave4", "double_four") and rng.integers(2))

    def row(j):
        ps = np.arange(4) * 4 + j if vertical else np.arange(4) + j * 4
        return ps[:: int(rng.choice([-1, 1]))]

    x, y = row(a), row(b)
    if key in ("four_h", "four_v"):
        return x.tolist()
    both = np.stack([x, y], axis=1)
    if key == "double_four":
        both.sort(axis=1)
    return both.flatten().tolist()


def feasible(plan, counts):
    if any(len(ends) > n for ends, n in zip(plan["releases"], counts)):
        return False
    return budget_capacity(plan["times"], counts, plan["releases"])[1] == counts.tolist()


def motifs(plan, rng, request=None):
    """Assign at most a few supported geometries. Do not add or relocate any onsets."""
    t = np.array(plan["times"])
    k = np.asarray(plan["counts"]).copy()
    h = np.array([len(a) for a in plan["releases"]])
    priors = profile(plan["track"], plan["slot"], plan["level"])
    occ = np.zeros(len(k), bool)
    hits = []
    choices = ["ring12", "ring8", "weave4", "double_four", "four_v", "four_h"]
    if request:
        if request not in TEMPLATES:
            raise ValueError(request)
        choices = [request] + [c for c in choices if c != request]
    for key in choices:
        if len(hits) >= 4:
            break
        ix = TAGS.index(key)
        explicit = key == request
        chance = priors["prevalence"][ix]
        if key in ("four_h", "four_v"):
            chance *= 0.33
        if not explicit and rng.random() > chance:
            continue
        m, amount, limit = TEMPLATES[key]
        if len(k) < m:
            continue
        sliding = np.lib.stride_tricks.sliding_window_view
        free = sliding((h == 0) & ~occ, m).all(1)
        different = (sliding(k, m) != amount).sum(1)
        feasible_start = free & (different <= (m if explicit else max(1, m // 2)))
        if m > 1:
            gaps = sliding(np.diff(t), m - 1)
            feasible_start &= gaps.max(1) <= limit
            if key not in ("ring8", "ring12", "lr_alt"):
                feasible_start &= np.ptp(gaps, axis=1) <= np.maximum(2, gaps.min(1) * 0.08)
        options = np.flatnonzero(feasible_start)
        if not len(options):
            continue
        val = (
            np.log(0.002 + plan["tag_scores"][options, ix])
            - 0.72 * different[options]
            + 0.22 * rng.gumbel(size=len(options))
        )
        for start in options[np.argsort(-val)[:12]]:
            j = int(start)
            test = k.copy()
            test[j : j + m] = amount
            if not feasible(plan, test):
                continue
            k = test
            hits.append((j, key, gesture(key, rng)))
            occ[max(0, j - 2) : j + m + 2] = True
            break
    return k, occ, hits


def repeats(plan, x, k, occupied, rng):
    """Look for matching time intervals and similar audio around separated phrases."""
    ff = plan["frames"]
    times = np.array(plan["times"])
    n = len(times)
    if n < 24:
        return []
    # 8 onset windows. Use both melodic and spectral evidence at and after each attack.
    a = x[np.minimum(len(x) - 1, ff[:, None] + np.array([0, 2, 5])[None, :])].astype("f")
    band = a[:, :, :64].reshape(n, 3, 8, 8).mean(-1)
    pitch = a[:, :, 128:216].reshape(n, 3, 8, 11).mean(-1)
    v = np.concatenate([band, a[:, :, 112:124] * 0.5, pitch], axis=-1).reshape(n, -1)
    v -= v.mean(0)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-5)
    # Returns can span a hold if the two passages have the same number of
    # held heads at those onsets. Never rewrite the release schedule.
    mask = occupied.copy()
    nh = np.asarray(list(map(len, plan["releases"])))
    holds = np.lib.stride_tricks.sliding_window_view(nh, 8)
    good = ~np.lib.stride_tricks.sliding_window_view(mask, 8).any(1)
    gc = np.lib.stride_tricks.sliding_window_view(np.diff(times), 7)
    candidates = []
    for j in np.flatnonzero(good):
        if j < 8:
            continue
        pool = np.where(good[: j - 7] & (times[j] - times[: j - 7] > 1700))[0]
        if not len(pool):
            continue
        diff = np.abs(gc[pool] - gc[j])
        pool = pool[(diff.max(1) <= 13) & (diff.mean(1) <= 5.5) & (holds[pool] == holds[j]).all(1)]
        if not len(pool):
            continue
        sims = (v[pool[:, None] + np.arange(8)] * v[j : j + 8]).sum(2).mean(1)
        b = sims.argmax()
        if sims[b] > 0.56:
            candidates.append((float(sims[b]), int(pool[b]), int(j)))
    pairs = []
    for sim, i, j in sorted(candidates, reverse=True):
        if len(pairs) >= max(1, n // 48):
            break
        if any(mask[i : i + 8]) or any(mask[j : j + 8]):
            continue
        # A dense match may lie in the middle of the phrase. Recover the
        # preceding notes as well as the continuation, within a local budget.
        span = 8
        delta = times[j] - times[i]

        def similar(a, b):
            if mask[a] or mask[b] or nh[a] != nh[b]:
                return False
            if abs(times[b] - times[a] - delta) > 12:
                return False
            return v[a] @ v[b] > 0.21

        limit = min(32, j - i)
        while span < limit and i and similar(i - 1, j - 1):
            i -= 1
            j -= 1
            span += 1
        while span < limit and j + span < n and similar(i + span, j + span):
            span += 1
        test = k.copy()
        test[j : j + span] = k[i : i + span]
        if not feasible(plan, test):
            continue
        k[:] = test
        mask[i : i + span] = True
        mask[j : j + span] = True
        pairs.append((i, j, span, round(sim, 3)))
    return pairs


def decorate(plan, x, request=None, seed=SEED):
    plan = plan.copy()
    rng = np.random.default_rng([seed, plan.get("noise_id", plan["id"]), plan.get("candidate", 0), 33])
    k, used, hits = motifs(plan, rng, request)
    pairs = repeats(plan, x, k, used, rng)
    first = np.r_[0, np.cumsum(k)]
    guide = {}
    echoes = {}
    for j, key, seq in hits:
        for u, p in enumerate(seq):
            guide[int(first[j]) + u] = p
    for i, j, n, _ in pairs:
        for offset in range(int(first[j + n] - first[j])):
            echoes[int(first[j]) + offset] = int(first[i]) + offset
    plan.update(
        counts=k.tolist(),
        guide=guide,
        echoes=echoes,
        phrase_plan=[dict(start=j, tag=key) for j, key, _ in hits],
        returns=pairs,
    )
    return plan
