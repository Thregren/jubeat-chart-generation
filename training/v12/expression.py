"""Use the number and shape of plausible sustained attacks across the song."""

from functools import partial

import numpy as np
from scipy.special import expit, logsumexp, softmax

from core import SLOTS

from v11.hold_features import BEATS
from v12.accompaniment import expert_adjustment, potential, preference
from v12.articulation import refine
from v12.curve import release_policy
from v12.resolution import coordinate
from v12.sequences import HALF, emphasize, select
from v12.voices import segments, support


def group_budget(probabilities, expected):
    """Interpolate between a few isolated phrases and a sustained rhythmic part.

    With equally strong support on m attacks, the effective count is m.
    This count is unchanged by a common scale factor. Also use total mass to
    prevent a uniform array of tiny scores from implying many long notes.
    """
    p = np.asarray(probabilities, dtype=float)
    mass = float(p.sum())
    effective = mass**2 / max(1e-12, float(p @ p))
    prior = max(1e-6, float(expected))
    coverage = effective / prior
    confidence = mass / prior
    # Typical fitting charts have about 2.6 effective candidates per
    # expected group. Do not amplify the raw confidence linearly.
    amount = 0.92 * (coverage / 2.65) * (confidence / 0.76) ** 0.25
    scale = np.clip(amount, 0.23, min(2.16, 0.28 + 3.3 * confidence))
    return float(scale), effective


def contrast(probability, center):
    """Bound a difference in log odds, including nearly certain predictions."""
    value = np.clip(probability, 1e-6, 1 - 1e-6)
    return float(np.log(value / (1 - value)) - np.log(center / (1 - center)))


def roles(head, selected, s, mixed_bias):
    """A consistent choice of simultaneous roles, still conditioned on each accent."""
    samples = head[selected]
    pair = expit(logsumexp(samples[:, 2:5], axis=1) - samples[:, 1]).mean()
    chord = np.clip(contrast(pair, 0.295), -1.25, 1.25)
    mixed = expit(samples[:, 5]).mean()
    offset = np.clip(contrast(mixed, (0.03, 0.086, 0.27)[s]), -1.1, 1.1)
    changed = head.copy()
    changed[:, 2:5] += 1.5 * chord + (0.08, 0.10, -0.08)[s]
    changed[:, 1:5] *= 1.45
    shift = mixed_bias + (2.0, 2.5, 2.5)[s] * offset + (0.0, -0.44, 0.18)[s]
    changed[:, 5] = (head[:, 5] + shift) * (1.35, 1.35, 1.15)[s]
    return changed


def adapt(voices, details, end, t, grid, s, seconds, prior, h, d, ends, valid, settings, *, level):
    """Adjust evidence before sampling. Neither attacks nor valid releases move."""
    period = grid["period"]
    expected = prior["rates"][2] * seconds
    eligible = np.flatnonzero(valid.any(1))
    if not len(eligible):
        # Let plan_holds explain the absence of legal intervals.
        return h, d, settings
    scale, effective = group_budget(expit(h[eligible, 0]), expected)
    limit = max(1, len(t) // 3)
    initial = min(max(1, round(expected * scale)), limit)
    factor, crossing, duration_shift = expert_adjustment(SLOTS[s], level, seconds, initial)
    scale *= factor
    groups = min(max(1, round(expected * scale)), limit)
    ahead = np.diff(np.r_[t, end]) / period
    spacing = settings["space"] * np.clip(np.log2(ahead + 0.016), -2, 2.8)
    rank = h[:, 0] + spacing
    selected = eligible[np.argsort(-rank[eligible], kind="stable")[:groups]]
    head = roles(h, selected, s, settings["mixed_bias"])
    onset, decay = support(voices, t, ends, valid, period)
    head[:, 0] += 0.80 * onset
    tails = d.copy()
    tails += 1.5 * decay

    # Use a passage of convincing short durations as evidence for half-beat
    # responses. A single weak tail cannot force the whole song into that style.
    duration = softmax(np.where(valid[selected], d[selected], -np.inf), axis=1)
    short = BEATS <= 0.5
    strongest = np.sort(duration[:, short].sum(1))[-5:]
    short_bias = 1.6 * np.clip((strongest.mean() - 0.24) * 2, 0, 1)
    tails[:, short] += short_bias
    typical = (1.17, 0.86, 0.72)[s]
    length = float((duration @ BEATS).mean() * period / 300)
    boost = (
        settings["tail_boost"]
        + duration_shift
        + (-0.20, 0.15, -0.03)[s]
        + 0.40 * np.clip(-np.log2(scale), -1, 1)
        + 0.50 * np.clip(np.log2(length / typical), -1, 1)
    )
    # Use both the model's original scores and the pitch-adjusted scores.
    # The scheduled times and permitted release candidates remain fixed.
    parts = select(
        t,
        period,
        s,
        level,
        h[:, 0] + 0.6 * (head[:, 0] - h[:, 0]),
        d + 0.6 * (tails - d),
        ends,
        valid,
        groups,
    )
    extra = emphasize(parts, head, tails, t, ends, valid, s, groups, spacing)
    extra = min(extra, max(0, len(t) // 3 - groups))
    if extra:
        scale = (groups + extra) / max(1e-6, expected)
    # Measure the original prediction. The newly emphasized notes must
    # not act as extra evidence for their own accompaniment.
    activity = potential(t, h[:, 0], d, ends, valid, groups + extra)
    base_cost = max(0.25, settings["crush_cost"] + crossing)
    cost = preference(SLOTS[s], level, activity, seconds, groups + extra, base_cost)
    concentration, adjustment = None, 0.0
    if s == 2:
        concentration, adjustment = refine(
            t, end, h[:, 0], d, tails, ends, valid, expected, level, parts, cost
        )
    details[s] = dict(
        expected_groups=round(float(expected), 2),
        effective_heads=round(effective, 2),
        target_groups=groups + extra,
        grade_budget_factor=round(float(factor), 4),
        grade_tail_shift=round(float(duration_shift), 4),
        release_concentration=round(concentration, 5) if concentration is not None else None,
        release_adjustment=round(float(adjustment), 5),
        expected_accompaniment=round(activity, 3),
        accompaniment_shift=round(float(cost - settings["crush_cost"]), 3),
        measured_phrases=len(parts),
        half_beat_phrases=sum(duration == HALF for duration, _ in parts),
        phrase_heads=sum(len(frames) for _, frames in parts),
        additional_groups=extra,
        supported_heads=int((onset > 0.25).sum()),
        short_bias=round(float(short_bias), 3),
    )
    # The legacy planner applies the shift to the grade prior. The audio
    # contribution and the mixed-role bias have already been included here.
    options = dict(
        settings,
        blend=1.0,
        budget_shift=scale,
        crush_cost=cost,
        tail_boost=float(boost),
        mixed_bias=0.0,
        coordinate=coordinate,
    )
    return head, tails, options


def policies(x, end, details):
    """Share the pitch extraction across all three levels of a hold suite."""
    instrument = partial(adapt, segments(x), details, end)

    def policy(slot, level):
        return dict(release_policy(slot, level), adapt=partial(instrument, level=level))

    return policy
