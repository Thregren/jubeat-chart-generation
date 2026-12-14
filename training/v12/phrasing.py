"""Accent placement and music-supported returns for the ordinary and hold tracks."""

import numpy as np

from profiles import profile
from v11.motifs import CONTROLLED
from v11.phrases import normalized
from v11.texture import feasible
from v12 import RAPID
from v12.budget import chord_room
from v12.curve import curve


def accent_strength(plan):
    beat = plan["grid"]
    zero = beat["bars"][0] if beat["bars"] else beat["phase"]
    phase = (np.asarray(plan["times"]) - zero) / beat["period"]
    accent = np.asarray(plan["accent"])
    return (
        (accent - accent.mean()) / max(0.45, accent.std())
        + 0.25 * np.cos(phase * 2 * np.pi)
        + 0.12 * np.cos(phase * np.pi / 2)
        + 0.09 * np.asarray(plan["onset_confidence"])
    )


def spread_accents(plan):
    """Exchange a weak, isolated double in a run for a nearby strong, spacious single.

    Work before motif planning. Preserve every onset, chord histogram and
    total head count. Adjacent repeated doubles are deliberately left alone.
    """
    t = np.asarray(plan["times"])
    if plan["track"] != "tap" or len(t) < 4:
        return plan
    k = np.asarray(plan["counts"]).copy()
    period = plan["grid"]["period"]
    gaps = np.diff(t)
    near = np.minimum(np.r_[10000, gaps], np.r_[gaps, 10000])
    width = {"BSC": 75, "ADV": 63, "EXT": 54}[plan["slot"]]
    strength = accent_strength(plan)
    isolated = ~(np.r_[False, (gaps <= 95) & (k[:-1] > 1)] | np.r_[(gaps <= 95) & (k[1:] > 1), False])
    donors = np.flatnonzero((k == 2) & (near <= width) & isolated)
    pickups = np.isin(t, plan.get("pickups", []))
    receivers = np.flatnonzero((k == 1) & (near > width) & isolated & ~pickups)
    budget = max(1, round(min(0.045 * len(k), 0.24 * (k == 2).sum())))
    changes = 0
    for i in donors[np.argsort(strength[donors], kind="stable")]:
        if changes >= budget:
            break
        distance = abs(t[receivers] - t[i]) / period
        good = (k[receivers] == 1) & (distance <= 8.1)
        gain = strength[receivers] - strength[i] - 0.035 * distance
        order = np.flatnonzero(good & (gain > 0))
        for j in receivers[order[np.argsort(-gain[order], kind="stable")]]:
            if any(k[q] > 1 and abs(t[q] - t[j]) < 95 for q in (j - 1, j + 1) if 0 <= q < len(t)):
                continue
            k[i], k[j] = 1, 2
            if feasible(plan, k):
                changes += 1
                break
            k[i], k[j] = 2, 1
    return dict(plan, counts=k.tolist(), relocated_accents=changes)


def group_accents(plan, k, h, frozen, settings):
    """Pair isolated doubles within a phrase, up to the learned adjacency rate.

    Called on the working counts after explicit gestures have been reserved.
    Move a weak accent only when music and both hand budgets allow the pair.
    """
    multi = k > 1
    total = int(multi.sum())
    pairs = int((multi[:-1] & multi[1:]).sum())
    missing = round(total * settings["adjacent"]) - pairs
    if total < 2 or missing <= 0:
        return 0
    t = np.asarray(plan["times"])
    beat = plan["grid"]["period"]
    close = np.diff(t) <= min(420, 2.05 * beat)
    free = (h == 0) & ~frozen & (np.asarray(plan["hand_room"]) >= 4)
    single = (k == 1) & free & plan["accent_space"]
    neighbor = np.r_[False, multi[:-1]] | np.r_[multi[1:], False]
    sources = np.flatnonzero(free & (k == 2) & ~neighbor)
    strength = accent_strength(plan)
    moved = 0
    for i in sources[np.argsort(strength[sources], kind="stable")]:
        if missing <= 0 or moved >= max(1, round(0.16 * total)):
            break
        if (i and k[i - 1] > 1) or (i + 1 < len(k) and k[i + 1] > 1):
            continue
        # The donor cannot also be the chord that makes the destination a pair.
        paired = (k == 2) & free
        paired[i] = False
        before = np.r_[False, paired[:-1] & close]
        after = np.r_[paired[1:] & close, False]
        distance = abs(t - t[i]) / beat
        targets = single & (k == 1) & (before | after) & (distance <= 8.1)
        gain = strength - strength[i] + 0.36 + 0.22 * (before & after) - 0.035 * distance
        hot = np.flatnonzero(targets & (gain > 0))
        for j in hot[np.argsort(-gain[hot], kind="stable")]:
            added = int(j > 0 and k[j - 1] > 1) + int(j + 1 < len(k) and k[j + 1] > 1)
            if added > missing:
                continue
            k[i], k[j] = 1, 2
            if feasible(plan, k):
                moved += 1
                missing -= added
                break
            k[i], k[j] = 2, 1
    return moved


def acoustic_links(t, z, h, beat):
    """Find coherent eight-attack diagonals in this recording's audio embeddings.

    Centering removes the common song and level component. Restrict memory
    on long recordings by matching a small block against the past at a time.
    Timing agreement alone is never evidence of a repeated phrase.
    """
    n = len(t)
    window = 8
    result = {}
    for start in range(window, n - window + 1, 128):
        stop = min(n - window + 1, start + 128)
        mat = z[start : stop + window - 1] @ z[:stop].T
        size = stop - start
        cols = stop - window
        mean = sum(mat[k : k + size, k : k + cols] for k in range(window)) / window
        later, earlier = np.nonzero(mean >= 0.42)
        later += start
        valid = (later - earlier >= window) & (t[later] - t[earlier] >= max(309, 5.5 * beat))
        a, b = earlier[valid], later[valid]
        if not len(a):
            continue
        # Retain at most two distinct origins per destination. The context
        # includes music around each attack, not just the beat phase.
        ix = np.arange(window)
        left = a[:, None] + ix
        right = b[:, None] + ix
        offsets = t[right] - t[left]
        ok = np.ptp(offsets, axis=1) <= min(22, 0.2 * beat)
        ok &= (h[left] == h[right]).all(1)
        ok &= (mat[right - start, left] >= 0.16).sum(1) >= 6
        a, b = a[ok], b[ok]
        scores = mean[b - start, a]
        seen = {}
        for r in np.argsort(-scores, kind="stable"):
            i, j = int(a[r]), int(b[r])
            if seen.get(j, 0) >= 2:
                continue
            seen[j] = seen.get(j, 0) + 1
            result[i, j, window] = round(float(scores[r]), 4)
    return [(*key, sim) for key, sim in result.items()]


def returns(plan):
    """Extend a confirmed same-song link while pulse, audio and long roles still match.

    Seed only from audio similarity or a pair of matching bars.
    Keep the unextended link as a fallback. No external chart lookup.
    """
    h = np.array(list(map(len, plan["releases"])))
    pool = [
        (i, j, n, sim)
        for i, j, n, sim in plan["link_pool"]
        if np.array_equal(h[i : i + n], h[j : j + n])
    ]
    if "context" not in plan:
        return pool
    t = np.asarray(plan["times"])
    z = normalized(plan["context"])
    beat = plan["grid"]["period"]
    pool.extend(acoustic_links(t, z, h, beat))
    expanded = {}
    for i, j, n, sim in pool + [tuple(row) for row in plan["bar_pool"]]:
        if sim < 0.26 or j - i < 8 or j - i < n or t[j] - t[i] < 5.5 * beat:
            continue
        offset = float(np.median(t[j : j + n] - t[i : i + n]))
        gap = j - i

        def similar(a):
            b = a + gap
            dev = abs(t[b] - t[a] - offset)
            return (
                h[a] == h[b]
                and dev <= min(26, beat * 0.24)
                and z[a] @ z[b] > (0.05 if dev <= 10 else 0.33)
            )

        left, end = i, i + n
        while left and end - left < min(48, gap) and similar(left - 1):
            left -= 1
        while end + gap < len(t) and end - left < min(48, gap) and similar(end):
            end += 1
        if end - left < max(8, n + 1):
            continue
        length = end - left
        a, b = left, left + gap
        quality = float(np.einsum("ij,ij->", z[a:end], z[b : b + length]) / length)
        if quality < 0.32 or n * 3 < length:
            continue
        key = (a, b, length)
        expanded[key] = max(expanded.get(key, 0), round(0.68 * sim + 0.32 * quality, 4))

    def priority(link):
        i, j, n, sim = link
        # Score usable eight-onset windows, not just the loudest short loop.
        return (sim + 0.030 * min(n - 7, 23), n, -j, -i)

    return sorted(
        set(pool) | {(*key, sim) for key, sim in expanded.items()}, key=priority, reverse=True
    )


def automatic_width(level, confidence):
    """Leave large automatic shapes for spacious, higher-level phrases."""
    if level <= 3 and confidence > 0.3:
        return 2
    if level < 8 or (level < 9 and confidence > 0.7):
        return 4
    if level < 9:
        return 5
    return 6 if level < 10.5 else 8


def shape_chords(plan, prior):
    """Use level and light-song confidence in addition to physical room.

    The profile is a distribution over all fitting songs near this level.
    Do not spend its full chord budget on a light arrangement. Keep the
    strongest spacious accents, including a few characteristic shapes.
    """
    k = np.array(plan["counts"])
    t = np.array(plan["times"])
    level = plan["level"]
    confidence = float(np.clip((plan["light"] - 0.55) / 0.35, 0, 1))
    # Level 7-8 light songs can have a regular double-chord voice.
    # Fade the density reduction faster than the width restriction.
    gentle = confidence**1.5 * float(np.clip((7.5 - level) / 1.5, 0, 1)) ** 2
    if plan["track"] == "hold":
        gentle *= 0.50
    width = automatic_width(level, confidence)
    h = np.asarray(list(map(len, plan["releases"])))
    physical = np.asarray(plan["hand_room"])
    room = physical.copy()
    room[np.isin(t, plan.get("pickups", []))] = 1
    gap = np.diff(t)
    near = np.minimum(np.r_[10000, gap], np.r_[gap, 10000])
    # A chord that needs several fingers should not interrupt a fast run.
    if level < 8:
        tight = near < (65 if level < 6 else 50)
        room[tight] = np.minimum(room[tight], 2)
    m, requested, *_ = CONTROLLED.get(plan.get("requested"), (0, 0))
    original = k.copy()
    k = np.minimum(k, np.maximum(h, np.minimum(room, width)))
    # Only an explicitly requested shape may exceed the automatic ceiling.
    if requested > width:
        room = np.minimum(physical, np.where(room >= 2, requested, room))
    else:
        room = np.minimum(room, width)
    room = np.maximum(room, h)
    limits = {}
    if requested > width:
        limits[width + 1] = m
    if gentle > 0.05:
        score = accent_strength(plan) + 0.15 * np.minimum(2, near / 75)
        score += 0.25 * np.minimum(2, k - 1)
        # A three- or four-button accent consumes both budgets. Trim weak
        # large shapes first so a later edit need not destroy the others.
        for size, reduction in ((3, 0.50), (2, {"BSC": 0.28, "ADV": 0.36, "EXT": 0.55}[plan["slot"]])):
            expected = len(t) * sum(prior["counts"][size - 1 :])
            quota = max(int((h >= size).sum()), round(expected * (1 - reduction * gentle)))
            minimum = int((h >= size).sum()) + m * (requested >= size)
            limits[size] = max(quota, minimum)
            active = k >= size
            free = np.flatnonzero(active & (h < size))
            excess = max(0, int(active.sum()) - quota)
            trim = free[np.argsort(score[free], kind="stable")[:excess]]
            k[trim] = size - 1
    return dict(
        plan,
        counts=k.tolist(),
        hand_room=room.tolist(),
        chord_limits=limits,
        chord_reduction=int((original - k).sum()),
        automatic_width=width,
    )


def arrange(plan):
    if "chain_option" in plan and not plan.get("requested"):
        plan = dict(plan, chain_option=arrange(plan["chain_option"]))
    p = spread_accents(plan)
    if p["track"] == "tap":
        room = chord_room(p["times"], p["slot"])
        counts = np.minimum(p["counts"], room).tolist()
        p = dict(
            p,
            hand_room=room,
            release_grace=-1,
            counts=counts,
            trimmed_taps=sum(p["counts"]) - sum(counts),
        )
    priors = profile(p["track"], p["slot"], p["level"])
    if p["track"] == "hold":
        goal = curve(p["slot"], p["level"])
        # Prefer leaving space for the unoccupied hand, less strongly on
        # grades where anchored-hand accents are characteristic.
        p = dict(p, side_bias=max(0.20, 2.08 - 5.5 * goal["side_ratio"]))
    if "light" in p:
        p = shape_chords(p, priors)
    light, strong, available = accompaniment(p, priors["rates"])
    if 2 in p.get("chord_limits", {}):
        spare = p["chord_limits"][2] - sum(k > 1 for k in p["counts"])
        strong = min(strong, max(0, spare))
    # Frequency priors from the existing weights remain the source of the
    # individual song's target. These are gains on optional insertions only.
    scale = {"lr_alt": 1.2, "four_v": 0.8}
    if p["slot"] == "EXT":
        scale.update(four_h=0.62, double_four=0.84)
    if p["track"] == "hold":
        scale["ring8"] = 0.55
    return dict(
        p,
        link_pool=returns(p),
        motif_gain=scale,
        accent_budgets=(light, strong),
        accent_space=available,
    )


def accompaniment(plan, rates):
    """Let alternatives bracket the level-specific head density without moving an onset."""
    t = np.asarray(plan["times"])
    n = len(t)
    heads = sum(plan["counts"])
    expected = rates[1] * (0.55 * n / max(rates[0], 1e-6) + 0.45 * plan["end"] / 300)
    # Both the learned rate per second and the song's current onset count
    # matter. A sparse song should keep a sparse alternative.
    envelope = min(0.068 * n, 0.22 * (heads - n))
    maximum = min(0.115 * n, 0.38 * (heads - n))
    light = round(min(maximum, envelope + 0.65 * max(0.0, heads - expected)))
    strong = round(min(maximum, envelope + 0.65 * max(0.0, expected - heads)))
    room = np.asarray(plan["hand_room"])
    if plan["track"] == "tap":
        # Keep optional accents outside the approach and exit of a big chord.
        physical = np.asarray(chord_room(t, plan["slot"]))
        available = (physical > 4) & (room >= 2)
    else:
        gap = np.diff(t)
        nearest = np.minimum(np.r_[10000, gap], np.r_[gap, 10000])
        space = {"BSC": 70, "ADV": 52, "EXT": RAPID + 1}[plan["slot"]]
        # No new double on a sustained hand or right at its release.
        available = (room >= 4) & (nearest >= space)
    return int(light), int(strong), available
