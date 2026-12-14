"""Roll out new positions without exposing any reference layouts to the decoder."""

from collections import Counter, defaultdict

import numpy as np
import torch

from core import SEED, SLOTS, charts

from symbolic import ARROWS, DIM, GRID, MEM, SPAN, allowed, timing


def plan_from_chart(c):
    # Retain only shared timing, per-onset count and a sorted multiset of release ticks.
    frames = defaultdict(list)
    for t, p, e, q in c["notes"]:
        frames[t].append(e)
    return dict(
        id=c["id"],
        track=c["track"],
        slot=c["slot"],
        level=float(c["level"]),
        times=list(frames),
        counts=[len(v) for v in frames.values()],
        releases=[sorted(e for e in v if e) for v in frames.values()],
    )


def expand(plan):
    ts = np.array(plan["times"], dtype=int)
    ns = np.array(plan["counts"], dtype=int)
    nh = np.array(list(map(len, plan["releases"])), dtype=int)
    assert len(ts) > 0 and (np.diff(ts) > 0).all() and (ns >= 1).all() and (nh <= ns).all()
    idx = np.repeat(np.arange(len(ts)), ns)
    rank = np.arange(len(idx)) - (np.cumsum(ns) - ns)[idx]
    x = timing(ts, ns, nh, plan["slot"], plan["level"], plan["track"])[idx]
    x[:, 30] = rank / 4
    x[:, 31] = (ns[idx] - rank) / 4
    return x, ts[idx], ns[idx], nh[idx], rank, idx


def prior_id(slot, k, rank, ioi):
    return ((slot * 5 + np.minimum(k, 5) - 1) * 5 + np.minimum(rank, 4)) * 4 + np.searchsorted(
        [50, 85, 140], ioi
    )


class Frequency:
    """Laplace-smoothed 0-to-3 key backoff, with known chord size, sub-key and speed class."""

    def __init__(self, track):
        rows = []
        seen = set()
        for c in charts():
            if c["val"] or c["track"] != track or c["sha"] in seen:
                continue
            seen.add(c["sha"])
            p = np.array([a[1] for a in c["notes"]])
            x, t, n, h, r, idx = expand(plan_from_chart(c))
            ctx = prior_id(SLOTS.index(c["slot"]), n, r, np.r_[1200, np.diff(t)])
            history = np.lib.stride_tricks.sliding_window_view(np.pad(p, (3, 0), constant_values=16), 4)
            rows.append(np.column_stack([ctx, history]))
        rows = np.concatenate(rows).astype(np.int64)
        self.tables = []
        code = rows[:, 0]
        for d in range(4):
            if d:
                code = code * 17 + rows[:, 4 - d]
            ids, inv = np.unique(code, return_inverse=True)
            counts = np.bincount(inv * 16 + rows[:, 4], minlength=len(ids) * 16).reshape(-1, 16)
            self.tables.append((ids, counts.astype("f")))

    def scores(self, slot, k, r, gap, history):
        code = prior_id(slot, k, r, gap)
        prob = np.full((len(slot), 16), 1 / 16, dtype="f")
        for d, (ids, counts) in enumerate(self.tables):
            if d:
                code = code * 17 + history[:, -d]
            at = np.minimum(np.searchsorted(ids, code), len(ids) - 1)
            count = counts[at] * (ids[at] == code)[:, None]
            prob = (count + 16 * prob) / (count.sum(1, keepdims=True) + 16)
        return np.log(prob + 1e-10)


def rule_scores(history, rank):
    a, b, p = history.T
    d1 = GRID[None, :] % 4 - (p % 4)[:, None]
    d2 = GRID[None, :] // 4 - (p // 4)[:, None]
    near = abs(d1) + abs(d2) == 1
    alt = (GRID[None, :] % 4 < 2) != ((p % 4 < 2)[:, None])
    dx = p % 4 - b % 4
    dy = p // 4 - b // 4
    run = (dx == b % 4 - a % 4) & (dy == b // 4 - a // 4) & (abs(dx) + abs(dy) == 1) & (a < 16)
    finish = run[:, None] & (d1 == dx[:, None]) & (d2 == dy[:, None])
    return (
        0.75 * near + 0.7 * alt + 2.6 * finish + 0.28 * (rank > 0)[:, None] * (abs(d1) + abs(d2) <= 2)
    ) * (p[:, None] < 16)


def _arrays(plans, seed):
    parts = [expand(p) for p in plans]
    b = len(plans)
    m = max(len(p[1]) for p in parts)
    base = np.zeros((b, m, 32), "f")
    values = np.zeros((5, b, m), np.int32)
    valid = np.zeros((b, m), bool)
    noise = np.zeros((b, m, 17), "f")
    forced = np.full((b, m), -1, int)
    audio = None
    if "context" in plans[0]:
        audio = np.zeros((b, m, 128), "f")
    for i, (p, part) in enumerate(zip(plans, parts)):
        x, *rest = part
        n = len(x)
        base[i, :n] = x
        values[:, i, :n] = rest
        valid[i, :n] = True
        rng = np.random.default_rng(
            [int(p.get("noise_id", p.get("id", i))), int(seed), int(p.get("candidate", 0))]
        )
        # Derive the role draws per song, independently of batch padding.
        noise[i, :n] = rng.gumbel(size=(n, 17))
        noise[i, :n, -1] = rng.random(n)
        if audio is not None:
            audio[i, :n] = p["context"][rest[-1]]
        for j, key in p.get("guide", {}).items():
            forced[i, int(j)] = key
    return base, values, valid, noise, forced, audio


@torch.inference_mode()
def rollout(plans, model, seed=SEED, temperature=0.95, cooldown=309, debug=False):
    """Parallel across charts, autoregressive across all heads, including within a chord."""
    track = plans[0]["track"]
    assert all(p["track"] == track for p in plans)
    neural = isinstance(model, torch.nn.Module)
    base, values, valid, noise, guide, audio = _arrays(plans, seed)
    b, m, _ = base.shape
    # Planning hints may refer only to actions already generated in the same song.
    echo = np.full((b, m), -1, int)
    reserve = np.zeros((b, m, 16), bool)
    reservations = defaultdict(list)
    chosen = np.zeros((b, m), int)
    for i, plan in enumerate(plans):
        for dest, src in plan.get("echoes", {}).items():
            if not 0 <= src < dest < m or not valid[i, dest]:
                raise ValueError("invalid echo")
            echo[i, dest] = src
            # Once the source gesture has been played, leave its keys free for
            # the return. Occupancy and feasibility of the current chord win.
            a = int(np.searchsorted(values[0, i, :dest], values[0, i, dest] - cooldown, side="right"))
            reservations[src].append((i, max(a, src + 1), dest))
        for dest, key in plan.get("guide", {}).items():
            before = values[0, i, :dest]
            reserve[i, :dest, key] |= (values[0, i, dest] - before) < cooldown
    slots = np.array([SLOTS.index(p["slot"]) for p in plans])
    ids = np.arange(b)
    history = np.zeros((b, 3, 16), "f")
    current = np.zeros((b, 16), "f")
    prev = np.full(b, -1, int)
    last = np.full((b, 16), -1200, int)
    deadline = np.zeros((b, 16), int)
    pending = np.zeros((b, 16), int)
    left_h = np.zeros(b, int)
    previous = np.full((b, 3), 16, int)
    outputs = [[] for p in plans]
    diagnostics = Counter()
    if neural:
        dev = next(model.parameters()).device
        window = np.zeros((b, MEM + SPAN, DIM), "f")
        if audio is not None:
            ctx = np.zeros((b, MEM + SPAN, 128), "f")
    if debug:
        all_x = np.zeros((b, m, DIM), "f")
    for j in range(m):
        t, k, h, r, frame = values[:, :, j]
        live = valid[:, j]
        start = r == 0
        final = (r == k - 1) & live
        prev[start] = -1
        left_h[start] = h[start]
        active = deadline > t[:, None]
        age = t[:, None] - last
        can = allowed(active, prev, k - r)
        strict = allowed(active | (age < cooldown), prev, k - r)
        fallback = live & ~strict.any(1)
        if (live & ~can.any(1)).any():
            raise ValueError("infeasible chart capacity at action " + str(j))
        ok = np.where(fallback[:, None], can, strict)
        if neural:
            pos = MEM + j % SPAN
            if pos == MEM and j:
                window[:, :MEM] = window[:, -MEM:]
                window[:, MEM:] = 0
                if audio is not None:
                    ctx[:, :MEM] = 0
            if pos == MEM and audio is not None:
                span = audio[:, j : j + SPAN]
                ctx[:, MEM:] = 0
                ctx[:, MEM : MEM + span.shape[1]] = span
                cv = torch.from_numpy(ctx).to(dev)
            x = window[:, pos]
            x[:, :32] = base[:, j]
            x[:, 32:80] = history.reshape(b, -1)
            x[:, 80:96] = active
            x[:, 96:112] = np.clip((600 - age) / 300, 0, 2)
            x[:, 112:128] = np.clip((deadline - t[:, None]) / 600, 0, 2)
            x[:, 128:144] = current
            if debug:
                all_x[:, j] = x
            pred = (
                model(torch.from_numpy(window).to(dev), cv if audio is not None else None)[:, pos]
                .cpu()
                .numpy()
            )
            logits = pred[:, :16].copy()
        elif isinstance(model, Frequency):
            gap = t - values[0, :, j - 1] if j else np.full(b, 1200)
            logits = model.scores(slots, k, r, gap, previous)
        else:
            logits = rule_scores(previous, r)
        diagnostics["raw_occupancy_or_order"] += int((live & ~can[ids, logits.argmax(1)]).sum())
        diagnostics["cooldown_relax"] += int(fallback.sum())
        scores = logits + noise[:, j, :16] * temperature - 9 * reserve[:, j, :]
        scores -= fallback[:, None] * np.maximum(0, cooldown - age) * 0.055
        choice = np.where(ok, scores, -1e6).argmax(1)
        repeat = echo[:, j]
        req = np.where(repeat >= 0, chosen[ids, np.maximum(0, repeat)], guide[:, j])
        accepted = (req >= 0) & ok[ids, np.maximum(req, 0)]
        choice[accepted] = req[accepted]
        chosen[:, j] = choice
        for idx, begin, dest in reservations.get(j, ()):
            reserve[idx, begin:dest, choice[idx]] = True
        diagnostics["echo_requested"] += int((repeat >= 0).sum())
        diagnostics["echo_accepted"] += int(((repeat >= 0) & accepted).sum())
        diagnostics["guide_accepted"] += int(accepted.sum())
        diagnostics["guide_requested"] += int((req >= 0).sum())
        current[ids, choice] = 1
        prev = choice
        previous[:, :2] = previous[:, 1:]
        previous[:, -1] = choice
        if track == "hold":
            room = np.maximum(1, k - r)
            if neural:
                # Keep the planned number of holds. Include the model's panel-conditioned role.
                lp = np.clip(pred[ids, 24 + choice], -12, 12)
                prior = np.clip(left_h / room, 0.01, 0.99)
                prob = 1 / (1 + np.exp(-(0.8 * lp + 0.8 * np.log(prior / (1 - prior)))))
            else:
                prob = left_h / room
            want = live & (left_h > 0) & ((left_h >= room) | (noise[:, j, -1] < prob))
            for i in np.where(live)[0]:
                p = int(choice[i])
                end = 0
                tail = -1
                if want[i]:
                    end = plans[i]["releases"][frame[i]][h[i] - left_h[i]]
                    tails = ARROWS[p]
                    score = pred[i, 40 + 6 * p : 46 + 6 * p].copy() if neural else np.zeros(6)
                    score -= 2 * (active[i, tails] | (current[i, tails] > 0))
                    tail = int(tails[score.argmax()])
                    pending[i, p] = end
                outputs[i].append([int(t[i]), p, int(end), tail])
            left_h -= want
        else:
            for i in np.where(live)[0]:
                outputs[i].append([int(t[i]), int(choice[i]), 0, -1])
        if final.any():
            if left_h[final].any():
                raise ValueError("missed hold role")
            history[final, 1:] = history[final, :2]
            history[final, 0] = current[final]
            last = np.where(final[:, None] & (current > 0), t[:, None], last)
            deadline = np.where(final[:, None] & (current > 0), pending, deadline)
            pending[final] = 0
            current[final] = 0
    diagnostics["actions"] = int(valid.sum())
    if debug:
        return outputs, diagnostics, all_x
    return outputs, diagnostics
