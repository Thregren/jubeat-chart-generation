"""Generate three difficulty levels using the v1.2 policy and v1.1 weights."""

import numpy as np

from core import SEED, SLOTS

from assessment import playback_checks
from routing import plan_from_chart
from v11 import generate as base
from v11.planning import plan_suite
from v11.quality import arrow_stats
from v11.texture import feasible
from v12 import VERSION
from v12.budget import allocate, chord_room, limit, prepare_holds
from v12.chains import prepare, variation
from v12.duets import cues
from v12.expression import policies
from v12.forms import finish as finish_forms
from v12.hands import audit
from v12.motion import layout, steer
from v12.phrasing import arrange, group_accents
from v12.pulse import timing
from v12.recovery import eligible
from v12.recovery import finalize as finish_releases


def plan(pred, ctx, x, flux, levels, track, uid, end, *, character, seed=SEED):
    scores = {}
    expression = {}
    endings = {}

    def balance(p, trace):
        if eligible(p):
            endings.update(trace)
        return prepare_holds(p, trace)

    plans = plan_suite(
        pred,
        ctx,
        x,
        flux,
        levels,
        track,
        uid,
        end,
        seed=seed,
        balance=balance,
        policy=policies(x, end, expression) if track == "hold" else None,
        scheduler=timing,
        hold_scores=scores,
        allocate=allocate,
    )
    for s, p in enumerate(plans):
        p["light"] = character["scores"]["light"]
        p["character_use"] = "accompaniment density and automatic chord widths"
        if s in expression:
            p["expression"] = expression[s]
    if track == "hold":
        if endings:
            plans[2]["endings"] = endings
        prepare(plans, pred, x, seed, scores=scores)
    return plans


def verify(plan, chart):
    """Final gate after all controls, including directed arrows and retries."""
    playback_checks(chart)
    actual = plan_from_chart(dict(chart, id=plan["id"]))
    if plan["slot"] not in SLOTS or any(
        actual[key] != plan[key] for key in ("track", "slot", "times", "counts", "releases", "level")
    ):
        raise ValueError("routing changed the locked plan")
    faults, _ = audit(chart["notes"])
    if faults:
        raise ValueError(f"no continuous hand assignment at tick {faults[0][0]}")
    if (chart["track"] == "hold") != any(actual["releases"]):
        raise ValueError("wrong suite type")
    ceilings = chord_room(actual["times"], actual["slot"])
    if any(k > cap for k, cap in zip(actual["counts"], ceilings, strict=True)):
        raise ValueError("insufficient space for large chord")
    if "chord_limits" in plan and not feasible(plan, np.asarray(actual["counts"])):
        raise ValueError("final chord or sustained-hand budget exceeded")
    if chart["track"] == "hold":
        if arrow_stats(chart["notes"])["tip_blocked"]:
            raise ValueError("blocked arrow tip")
        active = []
        for t, k, row in zip(actual["times"], actual["counts"], actual["releases"], strict=True):
            active = [e for e in active if e + plan["release_grace"] >= t]
            cap = limit(plan["slot"], len(active), sum(e > t for e in active), len(row))
            if k + len(active) > cap:
                raise ValueError(f"hold contact budget exceeded at tick {t}")
            active.extend(row)


def option(plan, candidate, key, seed, decorate):
    p = variation(plan, candidate, key, seed, decorate)
    return dict(p, duet_cues=cues(p)) if p["track"] == "hold" else p


def finalize(options, rows, selected, *, previous=None, use_forms=True):
    """Keep the release and chord decisions separate for paired evaluation."""
    finish_releases(options, rows, selected)
    if previous is not None:
        previous.extend((options[j], rows[j]) for j in selected)
    if use_forms:
        finish_forms(options, rows, selected)


PIPELINE = base.Pipeline(
    VERSION, prepare_holds, arrange, group_accents, steer, layout, verify, plan, option, finalize
)


def generate(audio, output, track, **kwargs):
    return base.generate(audio, output, track, pipeline=PIPELINE, **kwargs)


if __name__ == "__main__":
    base.main(PIPELINE)
