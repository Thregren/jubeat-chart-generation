"""Diagnostics. Every count is normalized within the relevant head, frame or chart population."""

from collections import defaultdict

import numpy as np

from core import SEED, SLOTS, events


def matches(a, b, tol):
    """One-to-one matching on two ascending time axes."""
    pairs = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - tol:
            i += 1
        elif b[j] < a[i] - tol:
            j += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return pairs


def score_time(a, b, tol=15):
    return 2 * len(matches(a, b, tol)) / max(1, len(a) + len(b))


def compare_schedule(official, plan):
    raw = np.array(official["notes"])
    ts, k = np.unique(raw[:, 0], return_counts=True)
    h = np.unique(raw[raw[:, 2] > 0, 0])
    f = plan["times"]
    pairs = matches(ts, f, 15)
    long_onsets = [t for t, ends in zip(f, plan["releases"]) if ends]
    res = dict(
        frames=len(f),
        reference_frames=len(ts),
        ratio=len(f) / len(ts),
        heads=sum(plan["counts"]),
        reference_heads=len(raw),
        precision_50=len(pairs) / len(f),
        recall_50=len(pairs) / len(ts),
        f1_50=2 * len(pairs) / (len(ts) + len(f)),
        f1_20=score_time(ts, f, 6),
        count_match=float(sum(k[i] == plan["counts"][j] for i, j in pairs) / max(1, len(pairs))),
    )
    if len(h):
        e = np.unique(raw[raw[:, 2] > 0, 2])
        t = sorted(set(t for r in plan["releases"] for t in r))
        res.update(
            hold_frames=len(long_onsets),
            hold_target=len(h),
            hold_f1=score_time(h, long_onsets),
            release_f1=score_time(e, t),
            hold_heads=sum(map(len, plan["releases"])),
            reference_hold_heads=int((raw[:, 2] > 0).sum()),
        )
    return res


def group_gap(rows, k1, k2, ns=2000):
    d = defaultdict(list)
    for r in rows:
        d[r["family"]].append(r[k1] - r[k2])
    a = np.array([np.mean(x) for x in d.values()])
    sims = np.random.default_rng(SEED).choice(a, size=(ns, len(a))).mean(1)
    return dict(n_groups=len(a), delta=float(a.mean()), ci95=np.quantile(sims, [0.025, 0.975]).tolist())


def summarize(rows):
    output = {}
    for key in ("all", *SLOTS):
        ss = [r for r in rows if key == "all" or r["slot"] == key]
        if not ss:
            continue
        fields = [k for k, v in ss[0].items() if isinstance(v, (int, float)) and k not in ("id", "sid")]
        res = {k: float(np.mean([r[k] for r in ss])) for k in fields}
        res["charts"] = len(ss)
        if "wrong_f1" in fields:
            res["paired_onset"] = group_gap(ss, "f1_50", "wrong_f1")
        output[key] = res
    return output


def set_consistency(plans):
    times = [p["times"] for p in plans]
    ext = set(times[2])
    return dict(
        bsc_ext=sum(t in ext for t in times[0]) / len(times[0]),
        adv_ext=sum(t in ext for t in times[1]) / len(times[1]),
        event_ordered=len(times[0]) <= len(times[1]) <= len(times[2]),
        head_ordered=sum(plans[0]["counts"]) <= sum(plans[1]["counts"]) <= sum(plans[2]["counts"]),
    )


def playback_checks(c):
    from prepare import decode

    read = decode(events(c))
    if read["track"] != c["track"] or read["notes"] != c["notes"]:
        raise ValueError("event round-trip failed")
    if not all(0 <= t < c["end"] and e < c["end"] for t, p, e, q in c["notes"]):
        raise ValueError("event outside audio")
    if not all(a[0] <= b[0] for a, b in zip(c["notes"], c["notes"][1:])):
        raise ValueError("non-monotonic")
    last = {}
    for t, p, e, q in c["notes"]:
        if t - last.get(p, -1200) < 309:
            raise ValueError("panel cooldown")
        last[p] = t
    return True
