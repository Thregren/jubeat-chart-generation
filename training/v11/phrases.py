"""Find same-song replies using a timing fingerprint and centered audio.

A link contains indices only. No position from another song is available at
inference. Similar phrases whose timing or hold counts disagree remain free.
"""

import numpy as np
from scipy.spatial.distance import cdist


def normalized(x):
    x = x - x.mean(0)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-6)


def signature(x, ff):
    # Include both the attack and its immediate continuation. Center descriptors
    # within this recording so a louder section need not dominate all matches.
    a = x[np.minimum(len(x) - 1, ff[:, None] + np.array([0, 2, 5]))].astype("f")
    n = len(a)
    spectrum = a[:, :, :64].reshape(n, 3, 16, 4).mean(-1)
    pitch = np.sqrt(np.maximum(a[:, :, 128:216], 0)).mean(1)
    chroma = a[:, :, 112:124].mean(1)
    trans = a[:, :, [124, 126, 127]].reshape(n, -1)
    return np.concatenate(
        [
            normalized(spectrum.reshape(n, -1)) * 0.65,
            normalized(pitch) * 0.56,
            normalized(chroma) * 0.45,
            normalized(trans) * 0.24,
        ],
        axis=1,
    ).astype("f")


def links(plan, x):
    ff = plan["frames"]
    n = len(ff)
    t = np.array(plan["times"])
    if n < 16:
        return []
    z = signature(x, ff)
    h = np.asarray(list(map(len, plan["releases"])))
    # Single onset timing errors at both ends are tolerated. Requiring the
    # entire motif to maintain relative phase rules out drift over long runs.
    ticks = np.diff(t)
    period = plan["grid"]["period"]
    beat0 = plan["grid"]["bars"][0] if plan["grid"]["bars"] else plan["grid"]["phase"]
    phase = (t - beat0) / period
    m = 7
    g = np.lib.stride_tricks.sliding_window_view(ticks, m - 1)
    hit = []
    # Keep memory bounded for longer user-supplied recordings.
    for chunk in range(0, len(g), 192):
        stop = min(len(g), chunk + 192)
        delta = cdist(g[chunk:stop], g[:stop], metric="chebyshev")
        # Short expressive shifts need not erase a whole returning chorus.
        # A larger displacement must be backed by similar audio and a
        # consistently aligned phrase, never by tempo alone.
        r, c = np.nonzero(delta <= min(25, period * 0.24))
        r += chunk
        good = (r - c >= m) & (t[r] - t[c] >= min(1200, 6 * period))
        a, b = c[good], r[good]
        if not len(a):
            continue
        ix = np.arange(m)
        dt = t[b[:, None] + ix] - t[a[:, None] + ix]
        d0 = np.median(dt, axis=1)
        close = (np.ptp(dt, axis=1) <= min(27, 0.24 * period)) & (abs(np.diff(dt, axis=1)).mean(1) <= 9)
        close &= (h[a[:, None] + ix] == h[b[:, None] + ix]).all(1)
        jitter = np.ptp(dt, axis=1)[close]
        a, b, d0 = a[close], b[close], d0[close]
        if not len(a):
            continue
        sim = np.stack([np.einsum("ij,ij->i", z[a + i], z[b + i]) for i in ix], axis=1)
        score = 0.78 * sim.mean(1) + 0.22 * np.median(sim, axis=1)
        score += 0.037 * np.cos((phase[a] - phase[b]) * np.pi / 2)
        good = np.flatnonzero((score > 0.285 + 0.105 * (jitter > 14)) & ((sim > 0.20).sum(1) >= 4))
        if not len(good):
            continue
        # Restrict repeated choruses to one best origin for each possible start.
        order = good[np.argsort(-score[good], kind="stable")]
        _, ixs = np.unique(b[order], return_index=True)
        for k in order[ixs]:
            i, j = int(a[k]), int(b[k])
            span = m
            ref = d0[k]

            def extend(u, v):
                dev = abs(t[v] - t[u] - ref)
                return (
                    h[u] == h[v]
                    and dev <= min(24, 0.21 * period)
                    and z[u] @ z[v] > (-0.22 if dev <= 14 else 0.12)
                )

            while i and span < min(j - i, 40) and extend(i - 1, j - 1):
                i -= 1
                j -= 1
                span += 1
            while j + span < n and span < min(j - i, 40) and extend(i + span, j + span):
                span += 1
            if span < 8:
                continue
            confidence = float(np.einsum("ij,ij->", z[i : i + span], z[j : j + span]) / span)
            if confidence < 0.265:
                continue
            hit.append((i, j, span, round(confidence, 4)))
    return sorted(
        set(hit), key=lambda a: (a[3] + 0.024 * min(a[2], 28), a[2], -a[1], -a[0]), reverse=True
    )


def select(plan, prior, rng, block=None):
    """Protect the strongest common music passages before inserting ornaments."""
    n = len(plan["times"])
    used = np.zeros(n, bool) if block is None else block.copy()
    target = np.zeros(n, bool)
    goal = int(n * np.clip(1.4 * prior["r8"] + 0.185, 0.22, 0.43))
    occupied = 0
    connections = []
    for i, j, length, sim in plan["link_pool"]:
        if occupied >= goal:
            break
        if used[j : j + length].any():
            continue
        if target[i : i + length].any() and not target[i : i + length].all():
            continue
        if block is not None and block[i : i + length].any():
            continue
        if occupied and length > goal - occupied + 10:
            continue
        # Matching the onsets and held-head count lets the timestamps remain
        # untouched. Exclude returns that would replace many accented chords.
        k = plan["counts"]
        if sum(abs(k[a] - k[b]) for a, b in zip(range(i, i + length), range(j, j + length))) > max(
            4, 0.76 * length
        ):
            continue
        target[j : j + length] = True
        used[i : i + length] = True
        used[j : j + length] = True
        occupied += length
        connections.append((i, j, length, sim))
    return sorted(connections, key=lambda pair: pair[1]), target


def bar_links(plan, x):
    """Short antecedent/answer pairs, distinct from full chorus returns."""
    from collections import defaultdict

    t = np.asarray(plan["times"])
    bars = plan["grid"]["bars"]
    h = np.asarray(list(map(len, plan["releases"])))
    z = signature(x, plan["frames"])
    groups = defaultdict(list)
    result = []
    for lo, hi in zip(bars, bars[1:]):
        i, j = np.searchsorted(t, [lo, hi])
        n = j - i
        if not 4 <= n <= 16:
            continue
        grid = np.rint(48 * (t[i:j] - lo) / (hi - lo)).astype(int)
        if np.max(abs(t[i:j] - lo - (hi - lo) * grid / 48)) > 2.1:
            continue
        match = groups[(tuple(grid), tuple(h[i:j]))]
        for a, b in match[-24:]:
            sim = float(np.einsum("ij,ij->", z[a:b], z[i:j]) / n)
            if sim < 0.17:
                continue
            result.append((int(a), int(i), int(n), round(sim, 4)))
        match.append((i, j))
    return sorted(result, key=lambda u: u[-1] + 0.08 * (u[0] + u[2] == u[1]), reverse=True)


def answers(plan, settings, k, free, pairs, rng):
    from phrase_control import feasible

    n = len(k)
    ban = ~free
    for i, j, m, v in pairs:
        ban[j : j + m] = True
    source = np.zeros(n, bool)
    for i, j, m, v in pairs:
        source[i : i + m] = True
    replies = []
    mirror = round(settings["bar_mirror"][0] * n / 1000 + 0.66 * rng.random())
    count = max(1, min(mirror + 3, n // 30))
    occupied = 0
    for i, j, m, sim in plan.get("bar_pool", []):
        if len(replies) >= count or occupied >= 0.115 * n:
            break
        if source[j : j + m].any() or ban[j : j + m].any():
            continue
        if abs(k[i : i + m] - k[j : j + m]).sum() > max(3, 0.65 * m):
            continue
        if sim < 0.21 and not i + m == j:
            continue
        mode = 0 if j == i + m and sim > 0.47 else int(rng.choice([1, 2, 3], p=[0.64, 0.25, 0.11]))
        if mode and mirror <= 0:
            continue
        test = k.copy()
        test[j : j + m] = k[i : i + m]
        if not feasible(plan, test):
            continue
        k[:] = test
        ban[j : j + m] = True
        source[i : i + m] = True
        mirror -= int(mode != 0)
        replies.append((i, j, m, sim, mode))
        occupied += m
    return replies
