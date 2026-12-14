"""Paired control probes on recordings with both kinds of suite, internal fold only."""

import argparse
from collections import Counter

import numpy as np

from core import OUT, SEED, SLOTS, TAGS, log, records, require_run, save

from arrange import listen, plan_set, result_chart
from assessment import playback_checks
from evaluate_music import read, selection
from evaluate_route import metrics
from generate import read_models
from phrase_control import decorate
from profiles import load_metrics, models, recommend
from routing import rollout
from runtime import monitor, snapshot, start_torch


def control_probe(track, device):
    valid, _ = selection(track)
    others, _ = selection("hold" if track == "tap" else "tap")
    shared = {r["sha"] for r in others}
    subset = sorted([r for r in valid if r["sha"] in shared], key=lambda r: r["sha"])
    root = OUT / track / "controls"
    snapshot(
        root,
        dict(
            track=track,
            seed=SEED,
            device=device,
            n=len(subset),
            candidates=1,
            scope="all shared validation recordings. Vary one control at a time. No reference charts.",
        ),
    )
    net, route = read_models(track, device)
    audio = records()
    keys = []
    plans = []
    log("controls_start", track=track, songs=len(subset), device=device)
    for r in subset:
        digest = r["sha"]
        sid = r["sid"]
        x, flux = read(r)
        for direction in ["auto", "casual", "challenge"]:
            levels = recommend(track, audio[sid]["x"], direction)[0][0]
            pred, ctx = listen(net, x, levels)
            suite = plan_set(
                pred, ctx, x, flux, levels, track, int(digest[:7], 16), max_tick=int(r["sec"] * 300)
            )
            for p in suite:
                for req in [None, *TAGS] if direction == "auto" else [None]:
                    altered = decorate(p, x, request=req)
                    if p["times"] != altered["times"] or p["releases"] != altered["releases"]:
                        raise ValueError("a technique preference changed the rhythm")
                    plans.append(altered)
                    keys.append((digest, p["slot"], req or direction))
    out = {}
    total = Counter()
    order = sorted(range(len(plans)), key=lambda i: sum(plans[i]["counts"]))
    for k in range(0, len(order), 64):
        ids = order[k : k + 64]
        notes, diag = rollout([plans[i] for i in ids], route)
        for i, ns in zip(ids, notes):
            c = result_chart(plans[i], ns)
            playback_checks(c)
            out[i] = c
        total.update(diag)
    _, judge = models(track)
    estimate = judge.predict([load_metrics(out[i]["notes"]) for i in range(len(plans))])
    data = {}
    for i, key in enumerate(keys):
        counts = metrics(out[i], set())
        data[key] = dict(
            requested=plans[i]["level"],
            estimated=float(estimate[i]),
            heads=counts["heads"],
            holds=counts["holds"],
            found=[k for k in TAGS if counts[k] > 0],
            planned=[w["tag"] for w in plans[i]["phrase_plan"]],
        )
    rates = {}
    for slot in SLOTS:
        rates[slot] = {}
        for k in TAGS:
            count = planned = success = lift = 0
            for r in subset:
                item = data[r["sha"], slot, k]
                was = k in data[r["sha"], slot, "auto"]["found"]
                now_present = k in item["found"]
                count += int(was)
                success += int(now_present)
                planned += int(k in item["planned"])
                lift += int(now_present and not was)
            rates[slot][k] = dict(
                baseline=count, planned=planned, observed=success, new=lift, n=len(subset)
            )
    directions = {}
    for k in ("casual", "auto", "challenge"):
        items = [v for (_, _, cond), v in data.items() if cond == k]
        directions[k] = {
            p: float(np.mean([v[p] for v in items]))
            for p in ("requested", "estimated", "heads", "holds")
        }
    for tr in ("casual", "challenge"):
        sign = 1 if tr == "challenge" else -1
        for p in ("heads", "estimated"):
            gain = [sign * (v[p] - data[h, s, "auto"][p]) for (h, s, k), v in data.items() if k == tr]
            directions[tr][p + "_direction"] = float(np.mean(np.array(gain) > 0))
    result = dict(
        n=len(subset),
        charts=len(plans),
        techniques=rates,
        directions=directions,
        diagnostics=total,
        rows=[dict(sha=h, slot=s, setting=k, **v) for (h, s, k), v in data.items()],
    )
    if total["cooldown_relax"]:
        raise ValueError("safety fallback")
    save(root / "results.json", result)
    log(
        "controls_done",
        track=track,
        songs=len(subset),
        charts=len(plans),
        hard_errors=0,
        mean_heads=[round(directions[k]["heads"], 2) for k in ("casual", "auto", "challenge")],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["tap", "hold"])
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = p.parse_args()
    require_run()
    start_torch()
    for track in [args.only] if args.only else ("tap", "hold"):
        control_probe(track, args.device)


if __name__ == "__main__":
    monitor(main)
