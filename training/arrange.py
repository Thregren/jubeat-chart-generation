"""Choose an audio-supported rhythm plan for each of three difficulties."""

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks
from scipy.special import expit, softmax

from core import SEED, SLOTS

from music_data import FRAMES
from profiles import profile
from symbolic import DUR


@torch.inference_mode()
def listen(net, x, levels, batch=16):
    """Half-overlapping 8 s acoustic windows, weighted stitching, silence padding."""
    dev = next(net.parameters()).device
    n = len(x)
    if n < 100:
        raise ValueError("at least two seconds of audio required")
    pad = FRAMES // 2
    padded = np.pad(x, ((pad, FRAMES), (0, 0)))
    offsets = np.arange(0, n + pad, pad)
    w = np.maximum(0.04, np.hanning(FRAMES)).astype("f")
    z = np.zeros((3, len(padded), 66), "f")
    c = np.zeros((3, len(padded), 128), "f")
    den = np.zeros(len(padded), "f")
    for start in range(0, len(offsets), batch):
        group = offsets[start : start + batch]
        chunk = torch.from_numpy(padded[group[:, None] + np.arange(FRAMES)]).to(dev).float()
        inp = torch.tensor([levels] * len(group), device=dev, dtype=torch.float32)
        pred, h = net(chunk, inp)
        raw = pred.cpu().numpy()
        state = h.cpu().numpy()
        for i, a in enumerate(group):
            z[:, a : a + FRAMES] += raw[i] * w[None, :, None]
            c[:, a : a + FRAMES] += state[i] * w[None, :, None]
            den[a : a + FRAMES] += w
    return (
        z[:, pad : pad + n] / den[None, pad : pad + n, None],
        c[:, pad : pad + n] / den[None, pad : pad + n, None],
    )


def tempo_grid(pred, flux):
    """Audio-only global pulse estimate. Low coherence disables tight snapping."""
    n = pred.shape[1]
    pulses = expit(pred[:, :, 56]).mean(0)
    attacks = expit(pred[:, :, 0]).mean(0)
    source = np.interp(np.arange(2 * n) / 2, np.arange(n), pulses + 0.6 * attacks)
    env = flux[: 2 * n].astype("f")
    if len(env) < 2 * n:
        env = np.pad(env, (0, 2 * n - len(env)))
    source += 0.10 * np.minimum(3, env / max(1e-5, np.quantile(env, 0.9)))
    weights = np.maximum(0, source - uniform_filter1d(source, 60) * 0.86)
    size = max(65536, 1 << int(np.ceil(np.log2(len(weights)))))
    f = np.fft.rfft(weights, size)
    energy = np.abs(f) / max(0.001, weights.sum())
    lo, hi = int(size * 78 / 6000), int(size * 214 / 6000)
    idx = np.arange(lo, hi)
    strength = energy[idx] + 0.22 * energy[2 * idx] + 0.12 * energy[3 * idx] + 0.10 * energy[4 * idx]
    # Do not interpret double and half tempo as separate hard difficulty bands.
    best = idx[np.argmax(strength)]
    period = size / best * 3
    phase = float((-np.angle(f[best]) / (2 * np.pi)) % 1 * period)
    beats = np.arange(phase, n * 6, period)
    bar_score = expit(pred[:, :, 57]).mean(0)
    beat_at = np.clip(np.rint(beats / 6).astype(int), 0, n - 1)
    bar = int(np.argmax([bar_score[beat_at[i::4]].sum() for i in range(4)]))
    return dict(
        period=float(period),
        phase=phase,
        bpm=float(18000 / period),
        coherence=float(energy[best]),
        beats=np.rint(beats).astype(int).tolist(),
        bars=np.rint(beats[bar::4]).astype(int).tolist(),
    )


def snap(values, grid):
    t = np.asarray(values, float)
    if grid["coherence"] < 0.085:
        return np.rint(t).astype(int)
    per, phase = grid["period"], grid["phase"]
    sub = np.array([1, 2, 4, 3, 6])
    v = (t[:, None] - phase) * sub / per
    hits = phase + np.round(v) * per / sub
    dist = abs(hits - t[:, None])
    ix = (dist + np.array([0, 0.6, 1.35, 2.8, 4.2])).argmin(1)
    mapped = hits[np.arange(len(t)), ix]
    tol = min(10, max(5, per * 0.095))
    return np.rint(np.where(abs(mapped - t) <= tol, mapped, t)).astype(int)


def pick_times(scores, n, min_gap, extra=None):
    seeds = find_peaks(scores, distance=2)[0]
    if extra is not None:
        seeds = np.union1d(seeds, extra)
    if not len(seeds):
        return np.asarray([scores.argmax()])
    order = seeds[np.argsort(-scores[seeds], kind="stable")]
    locked = np.zeros(len(scores), bool)
    keep = []
    for f in order:
        if len(keep) >= n or scores[f] < -13:
            break
        if not locked[f]:
            keep.append(f)
            locked[max(0, f - min_gap + 1) : f + min_gap] = True
    return np.array(sorted(keep), int)


def schedule(pred, x, grid, track, levels, max_tick, *, basic_picker=None):
    """Given local learned probabilities and fit-only difficulty priors, choose shared anchors."""
    n = len(x)
    energy = uniform_filter1d(x[:, 124].astype("f"), 13)
    sounding = (energy > max(-3.9, float(energy.min()) + 0.18)) | (
        maximum_filter1d(x[:, 128:216].max(1).astype("f"), 15) > 0.5
    )
    active = np.flatnonzero(sounding)
    if len(active) < 20:
        raise ValueError("no sufficiently active musical span")
    start = max(0, active[0] - 2)
    finish = min(n, active[-1] + 4)
    score = 0.50 * pred[:, :, 0] + 0.50 * pred[:, :, 1]
    score[:, ~sounding] -= 4
    score[:, :start] = -30
    score[:, finish:] = -30
    shared = np.max(score, 0) * 0.48 + np.mean(score, 0) * 0.52
    frames = {}
    times = {}
    order = (2, 1, 0)
    for s in order:
        rates = profile(track, SLOTS[s], float(levels[s]))["rates"]
        mean = rates[0] * n / 50
        estimate = float(expit(pred[s, :, 0]).sum())
        budget = int(round(0.6 * mean + 0.4 * np.clip(estimate, 0.55 * mean, 1.5 * mean)))
        if s < 2:
            budget = min(budget, max(1, int(0.94 * len(frames[s + 1]))))
        budget = max(1, budget)
        # The two lower slots already share an encoder and a timeline with EXT.
        # A second additive bonus for every EXT attack drowned out lighter voices.
        sc = 0.80 * score[s] + 0.20 * shared if s == 2 else score[s].copy()
        centers = frames[2] if s < 2 else None
        gap = max(2, int(round(10.5 - 0.76 * levels[s])))
        picker = basic_picker if s == 0 and basic_picker is not None else pick_times
        ff = picker(sc, budget, gap, centers)
        if not len(ff):
            raise ValueError("empty timing plan")
        t = snap(ff * 6 + 3 * np.tanh(pred[s, ff, 2]), grid)
        if s < 2:
            # Identical anchor frame means an identical authored tick across the three slots.
            anchors = dict(zip(frames[2], times[2]))
            t = np.array([anchors.get(i, v) for i, v in zip(ff, t)])
        t = np.clip(t, 3, max_tick - 2)
        keep = [0]
        for i in range(1, len(t)):
            if t[i] - t[keep[-1]] >= max(9, 6 * gap - 6):
                keep.append(i)
            elif sc[ff[i]] > sc[ff[keep[-1]]] and (len(keep) == 1 or t[i] - t[keep[-2]] >= 6 * gap):
                keep[-1] = i
        frames[s], times[s] = ff[keep], t[keep]
    return frames, times


def choose_sizes(z, prob, level, rng):
    # Across-song chord frequency comes from the track/slot/level prior.
    # Within a phrase, local logits decide where the accents should land.
    p = softmax(z[:, 3:14], axis=-1)
    expected = prob / (prob.sum() + 1e-8)
    weights = (expected + 0.0001) / (p.mean(0) + 0.0001)
    p = p * np.clip(weights, 0.08, 12) ** 0.75
    p = p / np.maximum(1e-6, p.sum(1, keepdims=True))
    n = np.ones(len(z), dtype=int)
    occupied = np.zeros(len(z), bool)
    for k in range(11, 1, -1):
        amount = (0.65 * expected[k - 1] + 0.35 * p[:, k - 1].mean()) * len(n)
        if k > 4 and expected[k - 1] < 1e-4:
            continue
        target = min(int(amount + rng.random()), int((~occupied).sum()))
        if target <= 0:
            continue
        priority = np.log(np.maximum(1e-8, p[:, k - 1])) + 0.52 * rng.gumbel(size=len(z))
        priority[occupied] = -1e7
        hit = np.argsort(-priority)[:target]
        n[hit] = k
        occupied[hit] = True
    return n


def hold_plan(t, ff, n, z, x, profile_data, grid, s, level, max_tick, rng):
    """Choose sustained events before routing. A missing viable sustain fails explicitly."""
    event = z[ff]
    scores = event[:, 14].copy()
    melody = uniform_filter1d(x[:, 128:216].astype("f"), 23, axis=0, origin=-11).max(1)
    score = scores + 0.28 * melody[ff] + 0.13 * rng.gumbel(size=len(t))
    rate = profile_data["rates"][2]
    k = round(0.68 * rate * len(z) / 50 + 0.32 * expit(scores).sum())
    k = max(1, min(int(k), max(1, len(t) // 3)))
    out = [[] for _ in range(len(t))]
    busy = []
    assigned = 0
    limit = 2 if s == 0 else (3 if level < 9 else 5)
    release = expit(z[:, 55])
    pulse = expit(z[:, 56])
    for i in np.argsort(-score):
        if assigned >= k:
            break
        head = int(t[i])
        if max_tick - head < 95:
            continue
        # Avoid stacking nearly identical long-note heads indiscriminately.
        if any(abs(head - a) < (100 if s == 0 else 50) for a, b, c in busy):
            continue
        nlong = int(1 + (event[i, 15:23] + rng.gumbel(size=8) * 0.6).argmax())
        nlong = min(nlong, int(n[i]), limit)
        dist = softmax(event[i, 23:55])
        # Rank possible releases by predicted time, pulse and duration distribution.
        bins = np.arange(ff[i] + 12, min(ff[i] + 351, len(z) - 2))
        if not len(bins):
            continue
        dur = bins * 6 - head
        b = np.clip(np.rint(np.log(dur / DUR[0]) * 31 / np.log(DUR[-1] / DUR[0])), 0, 31).astype(int)
        rank = np.log(dist[b] + 1e-5) * 0.7 + 2.4 * release[bins] + 0.55 * pulse[bins]
        rank += 0.20 * melody[bins] - 0.09 * np.maximum(0, (dur - 800) / 300)
        end = int(snap(np.array([bins[rank.argmax()] * 6]), grid)[0])
        near = t[np.argmin(abs(t - end))]
        if abs(near - end) < 14:
            end = int(near)
        if not (head + 45 < end <= max_tick - 1):
            continue
        times = [head] + [a for a, b, _ in busy if head < a < end]
        load = max(sum(count for a, b, count in busy if a <= tick < b) for tick in times)
        nlong = min(nlong, limit - load)
        if nlong <= 0:
            continue
        busy.append((head, end, nlong))
        out[i] = [end] * nlong
        assigned += 1
    if not assigned:
        raise ValueError("no feasible sustained passage")
    return out


def budget_capacity(ts, ns, releases):
    """A resource is busy for the movement cooldown or its actual hold duration, whichever is longer."""
    active = []
    out_t, out_n, out_h, which = [], [], [], []
    for i, (t, k, ends) in enumerate(zip(ts, ns, releases)):
        t = int(t)
        active = [a for a in active if a > t]
        k = min(int(k), 16 - len(active))
        if k < 1:
            continue
        ends = ends[:k]
        active.extend(max(t + 309, e) for e in ends)
        active.extend([t + 309] * (k - len(ends)))
        out_t.append(t)
        out_n.append(k)
        out_h.append(ends)
        which.append(i)
    return out_t, out_n, out_h, which


def plan_set(pred, ctx, x, flux, levels, track, uid, seed=SEED, max_tick=None):
    if max_tick is None:
        max_tick = len(x) * 6 - 6
    grid = tempo_grid(pred, flux)
    frames, times = schedule(pred, x, grid, track, levels, max_tick)
    plans = []
    for s, slot in enumerate(SLOTS):
        rng = np.random.default_rng([seed, uid, s])
        ff, t = frames[s], times[s]
        pr = profile(track, slot, float(levels[s]))
        n = choose_sizes(pred[s, ff], pr["counts"], levels[s], rng)
        releases = [[] for _ in t]
        if track == "hold":
            releases = hold_plan(t, ff, n, pred[s], x, pr, grid, s, levels[s], max_tick, rng)
        time, counts, ends, keep = budget_capacity(t, n, releases)
        if not time or ((track == "hold") != any(ends)):
            raise ValueError("schedule lost required notes")
        ids = ff[keep]
        item = dict(
            id=3 * uid + s + 1,
            track=track,
            slot=slot,
            level=float(levels[s]),
            times=time,
            counts=counts,
            releases=ends,
            frames=ids,
            grid=grid,
            tag_scores=expit(pred[s, ids, 58:66]),
            end=int(max_tick),
        )
        if ctx is not None:
            item["context"] = ctx[s, ids].astype("f")
        plans.append(item)
    return plans


def result_chart(plan, notes):
    g = plan["grid"]
    return dict(
        track=plan["track"],
        slot=plan["slot"],
        level=plan["level"],
        notes=notes,
        tempo=[[0, round(g["period"] / 0.0003)]],
        beats=[v for v in g["beats"] if v < plan["end"]],
        bars=[v for v in g["bars"] if v < plan["end"]],
        end=plan["end"],
    )
