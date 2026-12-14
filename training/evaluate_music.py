"""Internal validation: true audio vs duration-matched unrelated audio and free-run layouts."""

import argparse
import gzip
import json
import time
from collections import Counter

import numpy as np
import torch

from core import FOLD, OUT, SEED, charts, log, now, records, require_run, save, sha

from arrange import listen, plan_set, result_chart
from assessment import compare_schedule, playback_checks, score_time, set_consistency, summarize
from evaluate_route import distance, masks, metrics, reduce_metrics, strings
from features import CACHE
from generate import export_set, read_models, select_suite
from music_data import read_features
from phrase_control import decorate
from profiles import load_metrics, models, recommend
from routing import rollout
from runtime import monitor, snapshot, start_torch


def selection(track):
    data = json.load(open(OUT / "audio_index.json"))
    valid = [r for r in data.values() if r["track"] == track and r["val"]]
    by_hash = {r["sha"] for r in data.values() if r["track"] != track and r["val"]}
    # Deterministic examples chosen by hash parity with a shared recording when possible.
    common = sorted((r for r in valid if r["sha"] in by_hash), key=lambda r: r["sha"])
    demos = []
    if common:
        demos.append(common[0]["sid"])
    for r in sorted(valid, key=lambda r: sha(("v1" + r["sha"]).encode())):
        if r["sid"] not in demos:
            demos.append(r["sid"])
        if len(demos) == 3:
            break
    return valid, demos


def read(row):
    x = read_features(row["sha"])
    with np.load(CACHE / (row["sha"] + ".npz")) as src:
        flux = src["flux"]
    return x, flux


def order_negative(valid):
    # Third nearest duration after excluding the current family and recording.
    ordered = sorted(valid, key=lambda v: (v["sec"], v["sha"]))
    lookup = {}
    for j, row in enumerate(ordered):
        eligible = [r for r in ordered if r["family"] != row["family"] and r["sha"] != row["sha"]]
        eligible.sort(key=lambda r: (abs(row["sec"] - r["sec"]), r["sha"]))
        lookup[row["sid"]] = eligible[2]
    return lookup


def run_timing(track, net, valid, cc, root, variant):
    start = time.monotonic()
    rows = []
    wrong = order_negative(valid)
    log("timing_start", track=track, experiment=variant, n=len(valid))
    # Keep the acoustic records on CPU, never loading another split.
    inputs = {r["sid"]: read(r) for r in valid}
    for j, r in enumerate(valid):
        sid = r["sid"]
        alt = wrong[sid]
        tracks = []
        for source, delay in ((r, 0), (alt, 0), (r, 4)):
            x, flux = inputs[source["sid"]]
            if delay:
                # 80 ms later on the encoder time axis. Re-run the complete
                # listener and scheduler, instead of moving the predictions.
                x = np.pad(x, ((delay, 0), (0, 0)), mode="edge")[: len(x)]
                flux = np.pad(flux, (delay * 2, 0))[: len(flux)]
            out, ctx = listen(net, x, r["levels"])
            plans = plan_set(
                out,
                None,
                x,
                flux,
                r["levels"],
                track,
                int(r["sha"][:7], 16),
                max_tick=int(source["sec"] * 300),
            )
            tracks.append(plans)
        for s in range(3):
            c = cc[sid * 3 + s]
            ref = np.unique(np.asarray(c["notes"])[:, 0])
            a, b, later = tracks[0][s], tracks[1][s], np.asarray(tracks[2][s]["times"])
            result = compare_schedule(c, a)
            result.update(
                id=c["id"],
                sid=sid,
                family=r["family"],
                slot=c["slot"],
                wrong_f1=score_time(ref, b["times"]),
                wrong_seconds_diff=abs(r["sec"] - alt["sec"]),
                shifted_f1=score_time(ref, later),
                restored_f1=score_time(ref, later - 24),
                translation_f1=score_time(a["times"], later - 24, 6),
                pulse_f1=score_time(c["beats"], a["grid"]["beats"]),
                bar_f1=score_time(c["bars"], a["grid"]["bars"]),
            )
            rows.append(result)
        if (j + 1) % 25 == 0:
            log(
                "timing_progress",
                track=track,
                experiment=variant,
                songs=j + 1,
                seconds=round(time.monotonic() - start, 1),
            )
    report = summarize(rows)
    save(
        root / (variant + "_timing.json"),
        dict(experiment=variant, rows=rows, aggregate=report, created=now()),
    )
    log(
        "timing_done",
        track=track,
        experiment=variant,
        seconds=round(time.monotonic() - start, 1),
        f1=round(report["all"]["f1_50"], 4),
        wrong=round(report["all"]["wrong_f1"], 4),
        gap=report["all"]["paired_onset"],
    )


def create_plans(track, net, valid, root):
    """No target level, position, beat, onset or release is used when planning."""
    from_features = records()
    planned, controlled, candidates = [], [], []
    for j, r in enumerate(valid):
        sid = r["sid"]
        x, flux = read(r)
        suggested, raw = recommend(track, from_features[sid]["x"])
        levels = suggested[0]
        out, ctx = listen(net, x, levels)
        ps = plan_set(
            out, ctx, x, flux, levels, track, int(r["sha"][:7], 16), max_tick=int(r["sec"] * 300)
        )
        for s, p in enumerate(ps):
            p.update(
                regression=raw,
                level_options=suggested,
                noise_id=p["id"],
                id=3 * sid + s + 1,
                audio_sha256=r["sha"],
            )
            planned.append(p)
            controlled.append(decorate(p, x))
        candidates.extend(controlled[-3:])
        for k in (1, 2):
            candidates.extend(decorate(dict(p, candidate=k), x) for p in ps)
        if (j + 1) % 50 == 0:
            log("plan_progress", track=track, songs=j + 1)
    return planned, controlled, candidates


def layout_run(track, model, plans, seen, root, name, cc, ref, demos):
    where = root / (name + "_auto")
    where.mkdir(exist_ok=True)
    outputs = {}
    total = Counter()
    start = time.monotonic()
    log("autonomy_start", track=track, experiment=name, charts=len(plans))
    order = sorted(range(len(plans)), key=lambda j: sum(plans[j]["counts"]))
    for a in range(0, len(order), 64):
        ids = order[a : a + 64]
        charts_out, d = rollout([plans[i] for i in ids], model, temperature=0.95)
        total.update(d)
        for j, notes in zip(ids, charts_out):
            c = result_chart(plans[j], notes)
            playback_checks(c)
            outputs[j] = c
    _, judge = models(track)
    ratings = judge.predict([load_metrics(outputs[j]["notes"]) for j in range(len(plans))])
    number = 3 if name == "picked" else 1
    if number > 1:
        keep = []
        for a in range(0, len(plans), 3 * number):
            group = range(a, a + 3 * number)
            pick = select_suite(
                [plans[i] for i in group], [outputs[i] for i in group], ratings[list(group)]
            )
            keep.extend(a + j for j in pick)
        plans = [plans[i] for i in keep]
        outputs = {i: outputs[j] for i, j in enumerate(keep)}
        ratings = ratings[keep]
    rows = []
    sets = []
    for j in range(0, len(plans), 3):
        suite = plans[j : j + 3]
        cs = [outputs[k] for k in range(j, j + 3)]
        sid = (suite[0]["id"] - 1) // 3
        original = cc[sid * 3 : sid * 3 + 3]
        assert all(o["val"] and o["track"] == track for o in original)
        est = ratings[j : j + 3]
        con = set_consistency(suite)
        con.update(sid=sid, est_ordered=bool(np.all(np.diff(est) >= 0)))
        sets.append(con)
        metadata = dict(
            track=track,
            source_sid=sid,
            audio_sha256=suite[0]["audio_sha256"],
            suggested_levels=suite[0]["level_options"],
            chosen_levels=[p["level"] for p in suite],
            acoustic_regression=suite[0]["regression"],
            estimated_bpm=round(suite[0]["grid"]["bpm"], 3),
            pulse_coherence=round(suite[0]["grid"]["coherence"], 4),
            seed=SEED,
            version="v1",
            candidates=number,
            accepted_by_playtest=False,
        )
        if sid in demos:
            dest = where / f"sample_{sid:04d}"
            if not dest.exists():
                export_set(dest, suite, cs, est, metadata)
        for s, (p, c, src) in enumerate(zip(suite, cs, original)):
            dat = compare_schedule(src, p)
            row = metrics(c, seen)
            rows.append(
                dict(
                    id=p["id"],
                    sid=sid,
                    slot=c["slot"],
                    family=src["group"],
                    stats=row,
                    target=p["level"],
                    requested_gap=abs(p["level"] - float(src["level"])),
                    estimated=float(est[s]),
                    estimate_gap=abs(float(est[s]) - p["level"]),
                    candidate=p.get("candidate", 0),
                    echoes=len(p.get("returns", [])),
                    motifs=len(p.get("phrase_plan", [])),
                    **dat,
                )
            )
    counted = reduce_metrics(rows)
    summary = summarize(rows)
    consistency = {k: float(np.mean([v[k] for v in sets])) for k in sets[0] if k != "sid"}
    gap = distance(counted, ref)
    archive_sha = None
    if name == "picked":
        # Retain only the locally generated candidates that won. This allows
        # all 200 detectors to be applied later without re-selecting a chart.
        raw = "".join(
            json.dumps(dict(id=plans[j]["id"], **outputs[j]), separators=(",", ":")) + "\n"
            for j in range(len(plans))
        ).encode()
        encoded = gzip.compress(raw, compresslevel=6, mtime=0)
        archive_sha = sha(encoded)
        tmp = root / "generated.jsonl.gz.writing"
        tmp.write_bytes(encoded)
        tmp.replace(root / "generated.jsonl.gz")
    save(
        root / (name + "_autonomous.json"),
        dict(
            aggregate=summary,
            totals=counted,
            sets=sets,
            rows=rows,
            consistency=consistency,
            diagnostics=total,
            examples=demos,
            descriptive_gap=gap,
            candidates=number,
            created=now(),
            archive_sha=archive_sha,
        ),
    )
    log(
        "autonomy_done",
        track=track,
        experiment=name,
        charts=len(plans),
        sets=len(sets),
        hard_errors=0,
        seconds=round(time.monotonic() - start, 1),
        diagnostics=total,
        tech_gap=gap,
        nps_ratio=round(summary["all"]["ratio"], 3),
        f1=round(summary["all"]["f1_50"], 4),
        repeat8=round(counted["all"]["repeat8"], 4),
        estimated_mae=round(summary["all"]["estimate_gap"], 3),
    )


def evaluate(track, device, tasks):
    root = OUT / track / "validation_v1"
    for stage in set("joint" if k == "roll" else k for k in tasks):
        folder = OUT / track / stage
        expected = json.loads((folder / "finished.json").read_text())["hash"]
        if sha((folder / "best.pt").read_bytes()) != expected:
            raise ValueError("invalid checkpoint")
    valid, demos = selection(track)
    snapshot(
        root,
        dict(
            seed=SEED,
            fold=FOLD,
            examples=demos,
            onset_tolerance_ms=[20, 50],
            negative="third nearest duration from different family",
            delay_test="delay both acoustic feature streams by 80 ms before inference",
            models=["music", "joint"],
            generation="automatic levels and rhythm, no reference beat data",
            device=device,
            track=track,
            tasks=list(tasks),
            anchors="independent BSC/ADV scores with coincident ticks aligned",
        ),
    )
    save(
        root / ("manifest_" + "_".join(tasks) + ".json"),
        json.loads((root / "run_manifest.json").read_text()),
    )
    cc = list(charts())
    if "music" in tasks and not (root / "music_timing.json").exists():
        m, _ = read_models(track, device, "music")
        run_timing(track, m, valid, cc, root, "music")
    if "joint" in tasks or "roll" in tasks:
        net, model = read_models(track, device)
        if "joint" in tasks and not (root / "joint_timing.json").exists():
            run_timing(track, net, valid, cc, root, "joint")
        if "roll" in tasks:
            ref = json.load(open(OUT / track / "rollout" / "reference.json"))["totals"]
            seen = set(
                s for c in cc if c["track"] == track and not c["val"] for s in strings(masks(c), 16)
            )
            raw, controlled, candidates = create_plans(track, net, valid, root)
            for label, plans in [("unguided", raw), ("guided", controlled), ("picked", candidates)]:
                if not (root / (label + "_autonomous.json")).exists():
                    layout_run(track, model, plans, seen, root, label, cc, ref, demos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("tap", "hold"))
    ap.add_argument(
        "--tasks", nargs="+", choices=("music", "joint", "roll"), default=["music", "joint", "roll"]
    )
    ap.add_argument("--device", choices=["mps", "cpu"], default="mps")
    opts = ap.parse_args()
    require_run()
    start_torch()
    torch.set_num_threads(3)
    for track in [opts.only] if opts.only else ["tap", "hold"]:
        evaluate(track, opts.device, opts.tasks)


if __name__ == "__main__":
    monitor(main)
