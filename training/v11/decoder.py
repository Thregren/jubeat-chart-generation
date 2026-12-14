"""Music-conditioned, causal decoding with mirrored answer reservations."""

from collections import Counter, defaultdict

import numpy as np
import torch

from core import SEED, SLOTS

from geometry import D4
from routing import _arrays
from symbolic import ARROWS, DIM, MEM, SPAN, allowed
from v11.stream import Stepper

TRANSFORMS = np.asarray(D4, int)
G = np.arange(16)
DX = np.abs(G[:, None] % 4 - G % 4)
DY = np.abs(G[:, None] // 4 - G // 4)
KNIGHT = ((DX * DY == 2) & (DX + DY == 3)).astype("f")
REACH = ((DY == 3) & ((G[:, None] % 4 < 2) == (G % 4 < 2))).astype("f")
OPPOSITE = ((G[:, None] + G) == 15).astype("f")


def schedule_hints(plans, values, initial, cooldown):
    """Both copies and transformed replies depend only on already authored frames."""
    slots = defaultdict(list)
    n, m = initial.shape
    reserve = np.zeros((n, m, 16), bool)

    def start(i, j):
        return int(np.searchsorted(values[0, i, :j], values[0, i, j] - cooldown, side="right"))

    for i, p in enumerate(plans):
        # Reserving just one second before a motif misses an earlier long
        # note whose end lands on the motif. Include such chords too.
        ends = np.repeat([max(r, default=-1) for r in p["releases"]], p["counts"])
        held = np.flatnonzero(ends >= 0)
        ends[held] += p.get("release_grace", 0)
        for j, key in p.get("guide", {}).items():
            reserve[i, start(i, j) : j, key] = True
            if len(held):
                before = held[(held < j) & (ends[held] >= values[0, i, j])]
                reserve[i, before, key] = True
        offsets = np.r_[0, np.cumsum(p["counts"])]
        for u, v, length, sim, mode in [(*a, 0) for a in p.get("returns", [])] + list(
            p.get("replies", [])
        ):
            if not 0 <= u < u + length <= v < v + length <= len(p["times"]) or not 0 <= mode < 8:
                raise ValueError("forward reference")
            for k in range(length):
                a, b = map(int, offsets[u + k : u + k + 2])
                c, d = map(int, offsets[v + k : v + k + 2])
                if d - c != b - a or b > c or (initial[i, c:d] >= 0).any():
                    raise ValueError("mixed answer hints")
                slots[b - 1].append((i, a, b, c, d, mode, max(b, start(i, c))))
    # If an answered chord would consume a reserved key, guide the source
    # away from its inverse image, including left/right inversions.
    priority = reserve.copy()
    for group in reversed(sorted(slots)):
        for i, a, b, c, d, mode, lo in slots[group]:
            reserve[i, a:b] |= reserve[i, c][TRANSFORMS[mode]]
    return slots, reserve, priority


def draw_roles(
    raw, i, choice, j, t, frame, h, remaining, options, current, active, pending, want, output
):
    panel = int(choice[i])
    e, q = 0, -1
    if want[i]:
        e = int(options[i]["releases"][frame[i]][h[i] - remaining[i]])
        poss = ARROWS[panel]
        scores = raw[i, 40 + 6 * panel : 46 + 6 * panel].copy()
        scores -= 2 * (active[i, poss] | (current[i, poss] > 0))
        q = int(poss[scores.argmax()])
        pending[i, panel] = e
    output[i].append([int(t[i]), panel, e, q])


@torch.inference_mode()
def decode(options, model, seed=SEED, temperature=0.95, cooldown=309, incremental=None, steer=None):
    if not options or model.training:
        raise ValueError("empty request or non-evaluation network")
    track = options[0]["track"]
    if any(p["track"] != track for p in options) or model.track != track:
        raise ValueError("mixed tracks")
    device = next(model.parameters()).device
    if incremental is None:
        incremental = device.type == "cpu"
    stream = Stepper(model) if incremental else None
    base, values, valid, noise, wanted, audio = _arrays(options, seed)
    b, m, _ = base.shape
    creation, reserve, priority = schedule_hints(options, values, wanted, cooldown)
    is_guide = wanted >= 0
    slots = np.asarray([SLOTS.index(p["slot"]) for p in options])
    side_bias = None
    if steer is not None and all("side_bias" in p for p in options):
        side_bias = np.asarray([p["side_bias"] for p in options])
    accompaniment = None
    if steer is not None and any("duet_cues" in p for p in options):
        accompaniment = np.zeros((b, m), dtype=np.int8)
        for i, p in enumerate(options):
            if "duet_cues" in p:
                per_press = np.repeat(p["duet_cues"], p["counts"])
                accompaniment[i, : len(per_press)] = per_press
    margins = np.asarray([p.get("release_grace", -1) for p in options])[:, None]
    ids = np.arange(b)
    history = np.zeros((b, 3, 16), "f")
    partial = np.zeros((b, 16), "f")
    prev = np.full(b, -1, int)
    last = np.full((b, 16), -1200, int)
    deadline = np.zeros_like(last)
    pending = np.zeros_like(last)
    left = np.zeros(b, int)
    window = np.zeros((b, MEM + SPAN, DIM), "f")
    ctx = np.zeros((b, MEM + SPAN, 128), "f") if audio is not None else None
    out = [[] for _ in options]
    stats = Counter()
    chosen = np.zeros((b, m), int)
    cv = None
    is_mirror = np.zeros((b, m), bool)
    for j in range(m):
        t, k, h, r, frame = values[:, :, j]
        start = r == 0
        live = valid[:, j]
        final = (r == k - 1) & live
        prev[start] = -1
        left[start] = h[start]
        active = deadline > t[:, None]
        age = t[:, None] - last
        # Require spare keys for the rest of the unordered chord. Avoid
        # striking a panel directly on its own release when alternatives exist.
        reserved = (deadline > 0) & (deadline + margins >= t[:, None])
        busy = reserved | (age < cooldown)
        strict = allowed(busy, prev, k - r)
        if (live & ~strict.any(1)).any():
            raise ValueError("insufficient cooldown capacity")
        pos = MEM + j % SPAN
        if pos == MEM:
            if j:
                window[:, :MEM] = window[:, -MEM:]
            window[:, MEM:] = 0
            if ctx is not None:
                span = audio[:, j : j + SPAN]
                ctx.fill(0)
                ctx[:, MEM : MEM + span.shape[1]] = span
                cv = torch.from_numpy(ctx).to(device)
        x = window[:, pos]
        x[:, :32] = base[:, j]
        x[:, 32:80] = history.reshape(b, -1)
        x[:, 80:96] = active
        x[:, 96:112] = np.clip((600 - age) / 300, 0, 2)
        x[:, 112:128] = np.clip((deadline - t[:, None]) / 600, 0, 2)
        x[:, 128:144] = partial
        inp = torch.from_numpy(window).to(device)
        raw = (stream(inp, cv, pos) if stream else model(inp, cv)[:, pos]).cpu().numpy()
        logits = raw[:, :16].copy()
        stats["raw_occupied_order_or_cooldown"] += int((live & ~strict[ids, logits.argmax(1)]).sum())
        scores = logits + noise[:, j, :16] * temperature - 10.0 * reserve[:, j, :]
        # Wide same-side reaches and a lifted-and-repressed key cost more
        # on a simple arrangement. Preserve feasible, intentional exceptions.
        scores -= 10.0 * ((deadline == t[:, None]) & (t[:, None] > 0))
        scores -= ((active + partial) @ REACH).clip(0, 1) * np.where(slots == 0, 1.25, 0.88)[:, None]
        second = (k == 2) & (r == 1)
        if second.any():
            scores[second] -= (
                KNIGHT[prev[second]] * np.choose(slots[second], [1.65, 0.28, 0.01])[:, None]
            )
            scores[second] += 0.42 * OPPOSITE[prev[second]]
        # Choose the first panel such that *all* remaining presses can
        # still avoid future reservations in ascending panel order.
        if steer is not None:
            # At the second finger of a pure pair, the first finger already
            # has the shared end. Expose its overlap with the next attack.
            context = {}
            if side_bias is not None:
                context["side_bias"] = side_bias
            if accompaniment is not None and accompaniment[:, j].any():
                context["duet"] = accompaniment[:, j]
            if track == "hold" and j + 1 < m:
                # A staggered solo head can share the existing anchor's hand
                # if both must still be down when the next note arrives.
                overlap_solo = (h == 1) & (k == 1) & active.any(1) & valid[:, j + 1]
                if side_bias is not None and overlap_solo.any():
                    common = np.zeros(b, dtype=int)
                    cutoff = np.full(b, -1, dtype=int)
                    for i in np.flatnonzero(overlap_solo):
                        end = options[i]["releases"][frame[i]][0]
                        prior = deadline[i].max()
                        common[i] = min(end, prior) - values[0, i, j + 1]
                        cutoff[i] = abs(end - prior)
                    context["common_gap"] = common
                    context["cutoff_gap"] = cutoff
                pair = second & (h == 2) & valid[:, j + 1]
                if pair.any():
                    overlap = pending[ids, prev] - values[0, :, j + 1]
                    context["pair_gap"] = np.where(pair, overlap, 0)
            steer(scores, age, reserved, partial, history[:, 0], slots, k, final, **context)
        chord = allowed(busy | priority[:, j], prev, k - r)
        chord = np.where(chord.any(1)[:, None], chord, strict)
        clear = allowed(busy | reserve[:, j], prev, k - r)
        use = np.where(clear.any(1)[:, None], clear, chord)
        picked = np.where(use, scores, -1e8).argmax(1)
        request = wanted[:, j]
        honor = np.where(is_guide[:, j, None], strict, chord)
        accept = (request >= 0) & honor[ids, request.clip(min=0)]
        picked[accept] = request[accept]
        chosen[:, j] = picked
        for i, a, b1, c, d, mode, lo in creation.get(j, ()):
            src = chosen[i, a:b1]
            order = np.sort(TRANSFORMS[mode, src])
            wanted[i, c:d] = order
            is_mirror[i, c:d] = mode != 0
            reserve[i, lo:c, order] = True
        stats["hints"] += int((request >= 0).sum())
        stats["accepted"] += int(accept.sum())
        stats["mirrored"] += int(is_mirror[:, j].sum())
        stats["mirror_accepted"] += int((accept & is_mirror[:, j]).sum())
        partial[ids, picked] = 1
        prev = picked
        if track == "hold":
            room = np.maximum(1, k - r)
            prob = np.clip(left / room, 0.01, 0.99)
            role = np.clip(raw[ids, 24 + picked], -12, 12)
            prob = 1 / (1 + np.exp(-0.8 * (role + np.log(prob / (1 - prob)))))
            want = live & (left > 0) & ((left >= room) | (noise[:, j, -1] < prob))
            for i in np.flatnonzero(live):
                draw_roles(
                    raw, i, picked, j, t, frame, h, left, options, partial, active, pending, want, out
                )
            left -= want
        else:
            for i in np.flatnonzero(live):
                out[i].append([int(t[i]), int(picked[i]), 0, -1])
        if left[final].any():
            raise ValueError("unassigned release")
        history[final, 1:] = history[final, :2]
        history[final, 0] = partial[final]
        newly = final[:, None] & (partial > 0)
        last = np.where(newly, t[:, None], last)
        deadline = np.where(newly, pending, deadline)
        pending[final] = 0
        partial[final] = 0
    stats["presses"] = int(valid.sum())
    return out, stats
