"""Measure free-running positions under supplied rhythm and counts, never the original panels."""

import json
import time
from collections import Counter, defaultdict

import numpy as np

from core import FOLD, OUT, SEED, SLOTS, TAGS, charts, events, log, require_run, save

from compound import interleaved, sequences
from geometry import chords
from networks import load_route, train_device
from prepare import decode
from routing import Frequency, plan_from_chart, rollout
from rules import Chart
from runtime import monitor, snapshot, start_torch


def masks(c):
    frames = defaultdict(int)
    for t, p, e, q in c["notes"]:
        frames[t] |= 1 << p
    return list(frames.values())


def strings(m, k):
    raw = np.asarray(m, dtype="<u2").tobytes()
    return [raw[i : i + k * 2] for i in range(0, len(raw) - 2 * k + 1, 2)]


def metrics(c, seen):
    z = Chart(c)
    z.slides()
    z.rings()
    z.runs()
    sequences(z)
    interleaved(z)
    hits = Counter(e[0] for e in set(z.events) if e[0] in TAGS)
    hits["knight"] = sum("knight" in chords(ps) for ps in z.ps if len(ps) == 2)
    m = masks(c)
    s8 = strings(m, 8)
    s16 = strings(m, 16)
    last = {}
    close = 0
    hold = 0
    for t, p, e, q in c["notes"]:
        close += t - last.get(p, -1200) < 309
        last[p] = t
        hold += int(e > t)
    data = dict(
        charts=1,
        events=len(m),
        heads=len(c["notes"]),
        holds=hold,
        short_reuse=close,
        repeated8=len(s8) - len(set(s8)),
        windows8=len(s8),
        fit16=sum(s in seen for s in s16),
        windows16=len(s16),
    )
    data.update({tag: hits[tag] for tag in TAGS})
    data.update({tag + "_charts": int(hits[tag] > 0) for tag in TAGS})
    return data


def reduce_metrics(rows):
    out = {}
    for slot in (*SLOTS, "all"):
        total = Counter()
        for r in rows:
            if slot == "all" or r["slot"] == slot:
                total.update(r["stats"])
        if not total:
            continue
        out[slot] = dict(
            **total,
            per_1000={k: round(total[k] * 1000 / total["events"], 4) for k in TAGS},
            repeat8=total["repeated8"] / max(1, total["windows8"]),
            matching16=total["fit16"] / max(1, total["windows16"]),
        )
    return out


def distance(measured, ref):
    # A diagnostic over eight prespecified indicators. No playability claim.
    d = [
        abs(np.log((measured[slot]["per_1000"][k] + 0.1) / (ref[slot]["per_1000"][k] + 0.1)))
        for k in TAGS
        for slot in SLOTS
    ]
    return round(float(np.mean(d)), 5)


def evaluate(track, stage, model, cs, seen, path, ref):
    target = path / (stage + ".json")
    if target.exists():
        return json.load(open(target))["totals"]
    rows = []
    counters = Counter()
    start = time.monotonic()
    ordered = sorted(cs, key=lambda c: len(c["notes"]))
    batch = 64
    log("rollout_start", track=track, experiment=stage, charts=len(cs))
    for i in range(0, len(ordered), batch):
        part = ordered[i : i + batch]
        if stage == "reference":
            out = [c["notes"] for c in part]
        else:
            plans = [plan_from_chart(c) for c in part]
            out, stats = rollout(plans, model, temperature=0.95)
            counters.update(stats)
        for source, notes in zip(part, out):
            c = dict(source, notes=notes)
            assert decode(events(c))["notes"] == notes
            assert plan_from_chart(c) == plan_from_chart(source)
            rows.append(dict(id=c["id"], slot=c["slot"], stats=metrics(c, seen)))
    total = reduce_metrics(rows)
    if ref:
        total["descriptive_gap"] = distance(total, ref)
    save(target, dict(rows=rows, totals=total, decoder=counters))
    log(
        "rollout_done",
        track=track,
        experiment=stage,
        charts=len(rows),
        hard_errors=0,
        seconds=round(time.monotonic() - start, 1),
        gap=total.get("descriptive_gap"),
        cooldown_fallback=counters["cooldown_relax"],
        repeat8=round(total["all"]["repeat8"], 5),
    )
    return total


def main():
    require_run()
    start_torch()
    dev = train_device()
    all_charts = list(charts())
    for track, stages in [("tap", ["layout", "techniques"]), ("hold", ["hold_layout"])]:
        path = OUT / track / "rollout"
        snapshot(
            path,
            dict(
                track=track,
                fold=FOLD,
                temperature=0.95,
                seed=SEED,
                cooldown=309,
                setup="true timing, number of heads, release times. Empty generated history.",
            ),
        )
        val = [c for c in all_charts if c["track"] == track and c["val"]]
        seen = set(
            s for c in all_charts if c["track"] == track and not c["val"] for s in strings(masks(c), 16)
        )
        ref = evaluate(track, "reference", None, val, seen, path, None)
        for stage in ("rule", "frequency", *stages):
            if stage == "frequency":
                model = Frequency(track)
            elif stage == "rule":
                model = None
            else:
                model = load_route(track, OUT / track / stage / "best.pt", dev)
            evaluate(track, stage, model, val, seen, path, ref)
        del seen


if __name__ == "__main__":
    monitor(main)
