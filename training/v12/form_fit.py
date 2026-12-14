"""Rebuild the shape priors from the fitting split; skip the adjustment being calibrated."""

import json
from collections import Counter

from core import SEED, SLOTS, charts, records, require_run

from v11.cache import rows
from v12 import VERSION
from v12.forms import KINDS, accents, budget, options, profile
from v12.repair import locks


def stats(frames):
    free = [a for a in frames if a.free]
    cnt = Counter(a.kind for a in free)
    return dict(
        free=len(free),
        active=int(bool(free)),
        **{k: cnt[k] for k in KINDS},
        **{k + "_charts": int(cnt[k] > 0) for k in KINDS},
    )


def chart_counts(c, p, ref, protected):
    free = [a for a in accents(c) if a.free]
    old = stats(free)
    possible = list(options(c, p, free, protected))
    first = {}
    repeat = {}
    for k in KINDS:
        n = len({z.slot.tick for z in possible if z.kind == k})
        first[k] = int(n > 0 and not old[k])
        repeat[k] = min(n, budget(len(free))) if old[k] else 0
    return dict(official=stats(accents(ref)), generated=old, first=first, repeat=repeat)


def slot_table(items):
    result = {}
    for c, p, ref, protected in items:
        label = profile(c)
        if label != profile(ref) or float(c["level"]) != float(ref["level"]):
            raise ValueError("expected equal difficulty")
        row = result.setdefault(label, {"charts": 0})
        row["charts"] += 1
        for name, vals in chart_counts(c, p, ref, protected).items():
            row.setdefault(name, Counter()).update(vals)
    return result


def fitting_references(track, source, recordings, originals, split):
    """Match the audio-index eligibility rules, including the excluded recording."""
    fit = set(split["fit_groups"])
    expected = {
        i: (a["sha"], a["group"])
        for i, a in enumerate(recordings)
        if a["match"] and a["track"] == track and a["group"] in fit
    }
    actual = {r["sid"]: (r["sha"], r["family"]) for r in source}
    if (
        not expected
        or len(source) != len(expected)
        or actual != expected
        or fit.intersection(split["valid_groups"])
    ):
        raise ValueError("expected all matched fitting recordings only")
    refs = {
        (c["sid"], c["slot"]): c
        for c in originals
        if c["track"] == track and not c["val"] and c["sid"] in expected
    }
    if refs.keys() != {(sid, slot) for sid in expected for slot in SLOTS}:
        raise ValueError("missing fitting difficulty")
    return refs


def pairs(track):
    from v12.benchmark import predict

    split = require_run()
    source = rows(track, False)
    references = fitting_references(track, source, records(), charts(), split)
    before = {}
    outputs = predict(track, source, 3, SEED, match_levels=True, before_forms=before, use_forms=False)
    for key, (chart, _) in outputs:
        plan, row = before.pop(key)
        if row["chart"] is not chart:
            raise ValueError("unexpected change during fitting")
        yield chart, plan, references.pop(key), locks(plan)
    if references or before:
        raise ValueError("unpaired fitting charts")


def build():
    import torch

    torch.set_num_threads(3)
    table = slot_table(item for tr in ("hold", "tap") for item in pairs(tr))
    return dict(version=VERSION, seed=SEED, candidates=3, profiles=table)


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, allow_nan=False, indent=2))
