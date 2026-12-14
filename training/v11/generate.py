"""Generate tap and/or hold suites from one recording without consulting reference charts."""

import argparse
import json
import tempfile
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

import torch

from core import SEED, SLOTS, save

from arrange import listen
from assessment import set_consistency
from generate import export_set, input_audio, read_models
from rules import Chart
from v11 import VERSION
from v11.cadence import shared
from v11.character import describe
from v11.hold_intent import SCENES, prepare
from v11.hold_moves import ARROW_CONTROLS, LONG_CONTROLS, apply_arrow, guide
from v11.levels import recommend_levels
from v11.motifs import CONTROLLED, decorate
from v11.phrases import bar_links, links
from v11.planning import plan_suite
from v11.retention import inspect_motifs
from v11.solver import batched, choose, objective, refine

TRACKS = ("tap", "hold")
CONTROLS = set(CONTROLLED) | LONG_CONTROLS


@dataclass(frozen=True)
class Pipeline:
    """Optional policy hooks. The frozen v1.1 entry point needs no newer modules."""

    version: str
    balance: Callable
    arrange: Callable
    reinforce: Callable
    steer: Callable
    layout: Callable
    verify: Callable
    plan: Callable | None = None
    variation: Callable | None = None
    finalize: Callable | None = None


def requests(tokens):
    slots = {}
    for token in tokens:
        slot, sep, key = token.partition("=")
        if not sep:
            key = slot
            dest = SLOTS
        elif slot.upper() in SLOTS:
            dest = (slot.upper(),)
        else:
            raise ValueError(f"unknown difficulty {slot}")
        if key not in CONTROLS:
            raise ValueError("choose a movement from " + ", ".join(sorted(CONTROLS)))
        for s in dest:
            if s in slots:
                raise ValueError(f"more than one request for {s}")
            slots[s] = key
    return slots


def optional_controls(plans, count, controls, seed, route, pipeline=None):
    propose = decorate
    if pipeline:
        plans = [pipeline.arrange(dict(p, requested=controls.get(p["slot"]))) for p in plans]
        propose = partial(decorate, reinforce=pipeline.reinforce)
    options = []
    for k in range(count):
        for p in plans:
            key = controls.get(p["slot"])
            if pipeline and pipeline.variation:
                options.append(pipeline.variation(p, k, key, seed, propose))
                continue
            v = propose(dict(p, candidate=k), request=key if key in CONTROLLED else None, seed=seed)
            options.append(guide(v, key, seed) if key in LONG_CONTROLS else v)
    charts, debug = batched(options, route, seed=seed, steer=pipeline.steer if pipeline else None)
    rows = refine(options, charts, layout=pipeline.layout if pipeline else None)
    for p, r in zip(options, rows, strict=True):
        target = controls.get(p["slot"])
        if target:
            if target in ARROW_CONTROLS:
                apply_arrow(r, target)
            r["missing"] = all(k != target for k, t, u, d in Chart(r["chart"]).detect())
            r["cost"] = objective(p, r)
    return options, rows, debug


def select_controls(plans, count, controls, seed, route, pred, x, strict, pipeline=None):
    """Keep satisfied choices. A retry can only add candidates for missed hold requests."""
    propose = partial(optional_controls, pipeline=pipeline) if pipeline else optional_controls
    options, rows, debug = propose(plans, count, controls, seed, route)
    for row in rows:
        if strict and row["missing"]:
            row["cost"] += 1000
    first = choose(options, rows)
    missing = {
        options[i]["slot"]: controls[options[i]["slot"]]
        for i in first
        if rows[i]["missing"] and controls.get(options[i]["slot"]) in SCENES
    }
    debug["extra_candidates"] = 0
    if not missing:
        # Refinement of an automatic suite must not affect a directed request
        # or feed a revised score back into the three-slot selection.
        if not controls and pipeline and pipeline.finalize:
            pipeline.finalize(options, rows, first)
        return options, rows, first, debug
    changed = [p for p in prepare(plans, missing, pred, x) if "hold_intent" in p]
    if not changed:
        return options, rows, first, debug
    if pipeline:
        changed = [pipeline.balance(p) for p in changed]
    for p in changed:
        p.update(link_pool=links(p, x), bar_pool=bar_links(p, x))
    extra, attempts, details = propose(changed, count, controls, seed, route)
    debug = dict(Counter(debug) + Counter(details))
    debug["extra_candidates"] = len(extra)
    return *merge_choices(options, rows, first, extra, attempts), debug


def merge_choices(options, rows, first, extra, attempts):
    # Pad with unchanged candidates for the other slots so the same three-slot
    # selector applies. A failed retry never overwrites a viable first choice.
    backup = options.copy()
    added = rows.copy()
    for p, row in zip(extra, attempts, strict=True):
        if row["missing"] or row["checks"].get("imperfect"):
            continue
        j = 3 * p["candidate"] + SLOTS.index(p["slot"])
        backup[j], added[j] = p, row
    options = options + backup
    rows = rows + added
    indices = choose(options, rows)
    before = {options[i]["slot"] for i in first if rows[i]["missing"]}
    after = {options[i]["slot"] for i in indices if rows[i]["missing"]}
    return options, rows, indices if after < before else first


def motion_info(p, row, key):
    hits = Chart(row["chart"]).detect()
    ok, miss = inspect_motifs(p, hits)
    observed = Counter(k for k, t, u, d in hits if k in CONTROLS)
    return dict(
        slot=p["slot"],
        requested=key,
        achieved=bool(observed.get(key)) if key else None,
        observed=observed,
        kept=ok,
        missed=miss,
        times=[dict(tag=k, tick=t, end=u) for k, t, u, d in hits if k in CONTROLS],
        hold_hint=p.get("hold_hint"),
        hold_intent=p.get("hold_intent"),
        checks=row["checks"],
        answers=p["replies"],
    )


def make_suite(
    inputs,
    folder,
    tr,
    direction="auto",
    levels=None,
    controls=None,
    count=3,
    seed=SEED,
    device="cpu",
    strict=False,
    original_levels=False,
    pipeline=None,
):
    if tr not in TRACKS or not 1 <= count <= 8 or seed < 0:
        raise ValueError("invalid suite request")
    controls = controls or {}
    x, flux, stats, end, digest = inputs
    net, route = read_models(tr, device)
    ranks, regression, predictor = recommend_levels(tr, stats, x, direction, original_levels)
    override = levels is not None
    levels = list(levels) if levels is not None else ranks[0]
    pred, ctx = listen(net, x, levels)
    character = describe(tr, stats, x)
    args = pred, ctx, x, flux, levels, tr, int(digest[:7], 16), end
    if pipeline and pipeline.plan:
        plans = pipeline.plan(*args, seed=seed, character=character)
        character["decision"] = plans[0].get("character_use", character["decision"])
    else:
        plans = plan_suite(*args, seed=seed, balance=pipeline.balance if pipeline else None)
    for p in plans:
        p.update(link_pool=links(p, x), bar_pool=bar_links(p, x))
    options, rows, indices, debug = select_controls(
        plans, count, controls, seed, route, pred, x, strict, pipeline=pipeline
    )
    selected = [options[i] for i in indices]
    picked = [rows[i] for i in indices]
    consistency = set_consistency(selected)
    if not consistency["head_ordered"] or not consistency["event_ordered"]:
        raise ValueError("no density-ordered suite among candidates")
    if strict and any(r["missing"] for r in picked):
        missing = [p["slot"] for p, r in zip(selected, picked, strict=True) if r["missing"]]
        raise ValueError(
            "movement cannot be placed at " + ", ".join(missing) + " without breaking the constraints"
        )
    motions = [
        motion_info(p, r, controls.get(p["slot"])) for p, r in zip(selected, picked, strict=True)
    ]
    for p, row in zip(selected, picked, strict=True):
        if (tr == "hold") != (row["stats"]["holds"] > 0):
            raise ValueError("incorrect set type")
        c = row["chart"]
        expected = sorted((a, e) for a, ends in zip(p["times"], p["releases"]) for e in ends)
        actual = sorted((a, e) for a, _, e, _ in c["notes"] if e)
        if actual != expected:
            raise ValueError("release changed during routing")
        if pipeline:
            pipeline.verify(p, c)
    g = selected[0]["grid"]
    info = dict(
        audio_sha256=digest,
        track=tr,
        seed=seed,
        direction=direction,
        level_predictor=predictor,
        level_source="manual" if override else predictor,
        acoustic_regression=regression,
        suggested_levels=ranks,
        chosen_levels=levels,
        audio_character=character,
        movement_requests=controls,
        estimated_bpm=round(g["bpm"], 3),
        pulse_coherence=round(g["coherence"], 4),
        refined_grid=bool(g.get("refined", False)),
        motion_details=motions,
        decoder_all_candidates=debug,
        version=pipeline.version if pipeline else VERSION,
        candidates=count,
        shared_holds=shared(selected) if tr == "hold" else None,
        accepted_by_playtest=False,
    )
    return export_set(
        folder, selected, [r["chart"] for r in picked], [r["estimated"] for r in picked], info
    )


def generate(audio, output, track, **kwargs):
    output = Path(output).expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    if track not in (*TRACKS, "both"):
        raise ValueError("unknown track")
    controls = kwargs.get("controls") or {}
    if track == "tap" and LONG_CONTROLS.intersection(controls.values()):
        raise ValueError("hold-only techniques cannot be used in a tap set")
    inputs = input_audio(audio)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory(prefix="jubeat.", dir=output.parent) as tmp:
        stage = Path(tmp) / "export"
        for tr in TRACKS if track == "both" else [track]:
            settings = dict(
                kwargs,
                controls={s: k for s, k in controls.items() if tr == "hold" or k not in LONG_CONTROLS},
            )
            result[tr] = make_suite(inputs, stage / tr if track == "both" else stage, tr, **settings)
        if track == "both":
            save(
                stage / "suites.json",
                dict(
                    version=result["hold"]["version"],
                    audio_sha256=inputs[-1],
                    sets={tr: f"{tr}/set.json" for tr in TRACKS},
                ),
            )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return result


def main(pipeline=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audio", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--track", choices=[*TRACKS, "both"], required=True)
    cli.add_argument("--direction", choices=["auto", "casual", "challenge"], default="auto")
    cli.add_argument("--levels", nargs=3, type=float)
    cli.add_argument("--v1-levels", action="store_true", help="Use v1 for both rating recommendations.")
    cli.add_argument(
        "--technique",
        action="append",
        default=[],
        metavar="[SLOT=]GESTURE",
        help=", ".join(sorted(CONTROLLED)) + ". Hold only: " + ", ".join(sorted(LONG_CONTROLS)),
    )
    cli.add_argument("--require-technique", action="store_true")
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = cli.parse_args()
    if args.levels and (
        sorted(args.levels) != args.levels or not all(1 <= v <= 10.9 for v in args.levels)
    ):
        cli.error("Choose three ascending levels within [1, 10.9].")
    if args.levels and args.direction != "auto":
        cli.error("Choose explicit levels or a direction.")
    if args.seed < 0:
        cli.error("The seed must be non-negative.")
    if args.require_technique and not args.technique:
        cli.error("Missing --technique.")
    torch.set_num_threads(3)
    try:
        result = generate(
            args.audio,
            args.output,
            args.track,
            direction=args.direction,
            levels=args.levels,
            controls=requests(args.technique),
            original_levels=args.v1_levels,
            strict=args.require_technique,
            count=args.candidates,
            seed=args.seed,
            device=args.device,
            pipeline=pipeline,
        )
    except (ValueError, FileExistsError) as ex:
        cli.error(str(ex))
    print(
        json.dumps(
            {
                tr: dict(
                    version=d["version"],
                    levels=d["chosen_levels"],
                    heads=[v["heads"] for v in d["charts"]],
                    holds=[v["longs"] for v in d["charts"]],
                    achieved=[v["achieved"] for v in d["motion_details"]],
                    character=d["audio_character"],
                )
                for tr, d in result.items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
