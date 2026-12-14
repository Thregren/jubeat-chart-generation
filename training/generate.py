"""Generate a new three-chart set from a local audio file. No source chart required."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import torch

from core import OUT, SEED, SLOTS, TAGS, events, save, sha

from arrange import listen, plan_set, result_chart
from assessment import playback_checks, set_consistency
from descriptors import descriptors
from evaluate_route import metrics
from features import acoustic, wave
from music_data import combine
from networks import load_route
from phrase_control import TEMPLATES, decorate
from profiles import load_metrics, models, recommend
from rhythm import load_music
from routing import rollout
from transcribe import pitch


def input_audio(path):
    raw = Path(path).read_bytes()
    mono = wave(raw)
    if not 6 <= len(mono) / 16000 <= 720:
        raise ValueError("use a clip of 6 to 720 seconds")
    base, flux = acoustic(mono)
    feat = combine(base, pitch(wave(raw, 22050), len(base)))
    return feat, flux, descriptors(mono), int(len(mono) * 300 // 16000), sha(raw)


def read_models(track, device, prefer="joint"):
    model_dir = OUT / track
    if prefer == "joint":
        music, route, _ = load_music(model_dir / "joint" / "best.pt", device)
    else:
        music, _, _ = load_music(model_dir / "music" / "best.pt", device)
        route = load_route(
            track, model_dir / ("techniques" if track == "tap" else "hold_layout") / "best.pt", device
        )
    return music, route


def as_summary(plan, c, estimate):
    stats = metrics(c, set())
    return dict(
        slot=c["slot"],
        target=c["level"],
        estimated=round(float(estimate), 3),
        frames=stats["events"],
        heads=stats["heads"],
        longs=stats["holds"],
        candidate=plan.get("candidate", 0),
        techniques={k: stats[k] for k in TAGS},
        planned=plan.get("phrase_plan", []),
        repetitions=plan.get("returns", []),
        short_reuse=stats["short_reuse"],
    )


def select_suite(options, charts, estimates, technique=None):
    """Rank feasible sets jointly, without access to an original chart or its levels."""
    if len(options) % 3 or not (len(options) == len(charts) == len(estimates)):
        raise ValueError("ragged suite")
    if [p["slot"] for p in options] != list(SLOTS) * (len(options) // 3):
        raise ValueError("slot order")
    score = []
    for plan, c, estimated in zip(options, charts, estimates):
        missing = technique and not metrics(c, set())[technique]
        score.append(abs(plan["level"] - estimated) + (1.5 if missing else 0))

    def cost(ids):
        err = sum(score[i] for i in ids)
        for a, b in zip(ids, ids[1:]):
            err += 2.0 * max(0.0, estimates[a] - estimates[b])
            err += 0.75 * max(0.0, len(charts[a]["notes"]) / len(charts[b]["notes"]) - 1)
        return err

    return list(min(product(*(range(i, len(options), 3) for i in range(3))), key=cost))


def export_set(path, plans, cs, estimates, metadata):
    if path.exists():
        raise FileExistsError(path)
    if len(plans) != 3 or len(estimates) != 3 or [c["slot"] for c in cs] != list(SLOTS):
        raise ValueError("a set must contain all three slots")
    for p, c in zip(plans, cs):
        if c["track"] != metadata["track"] or c["slot"] != p["slot"] or c["track"] != p["track"]:
            raise ValueError("set type or slot mismatch")
        playback_checks(c)
    metadata = dict(
        metadata,
        schema="jubeat-v1-experimental",
        tick_hz=300,
        consistency=set_consistency(plans),
        charts=[as_summary(p, c, e) for p, c, e in zip(plans, cs, estimates)],
    )
    tmp = path.with_name(path.name + f".part-{os.getpid()}")
    tmp.mkdir(parents=True)
    for c in cs:
        save(tmp / (c["slot"] + ".events.json"), events(c))
    save(tmp / "set.json", metadata)
    tmp.rename(path)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--track", choices=["tap", "hold"], required=True)
    p.add_argument("--levels", nargs=3, type=float)
    p.add_argument("--direction", choices=["auto", "casual", "challenge"], default="auto")
    p.add_argument("--technique", choices=sorted(TEMPLATES))
    p.add_argument("--device", choices=["cpu", "mps", "auto"], default="auto")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists. Specify a new directory.")
    if args.levels and (
        sorted(args.levels) != args.levels or not all(1 <= lv <= 10.9 for lv in args.levels)
    ):
        p.error("Expected ascending levels in [1, 10.9].")
    if args.seed < 0:
        p.error("Use a non-negative seed.")
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    net, route = read_models(args.track, device)
    x, flux, inputs, end, digest = input_audio(args.audio)
    candidates, regression = recommend(args.track, inputs, args.direction)
    levels = args.levels or candidates[0]
    pred, ctx = listen(net, x, levels)
    plans = plan_set(pred, ctx, x, flux, levels, args.track, int(digest[:7], 16), args.seed, end)
    options = []
    for j in range(args.candidates):
        for plan in plans:
            options.append(decorate(dict(plan, candidate=j), x, request=args.technique, seed=args.seed))
    out, debug = rollout(options, route, seed=args.seed)
    charts = [result_chart(p, n) for p, n in zip(options, out)]
    _, check = models(args.track)
    estimates = check.predict([load_metrics(c["notes"]) for c in charts])
    best = select_suite(options, charts, estimates, args.technique)
    info = dict(
        audio_sha256=digest,
        track=args.track,
        seed=args.seed,
        direction=args.direction,
        acoustic_regression=regression,
        suggested_levels=candidates,
        chosen_levels=levels,
        technique_preference=args.technique,
        estimated_bpm=round(plans[0]["grid"]["bpm"], 3),
        pulse_coherence=round(plans[0]["grid"]["coherence"], 4),
        decoder_all_candidates=debug,
        version="v1",
        candidates=args.candidates,
        accepted_by_playtest=False,
    )
    result = export_set(
        args.output, [options[i] for i in best], [charts[i] for i in best], estimates[best], info
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
