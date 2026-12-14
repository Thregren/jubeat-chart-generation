"""Decode candidate layouts with the frozen Transformer, then check shape and occupancy."""

from collections import Counter
from itertools import product

from core import SEED, SLOTS, TAGS

from arrange import result_chart
from evaluate_route import metrics
from profiles import load_metrics, models
from rules import Chart
from v11.decoder import decode
from v11.ergonomics import finish
from v11.motifs import decorate
from v11.style import prior


def proposals(plans, count, request=None, seed=SEED):
    return [
        decorate(dict(p, candidate=k), request=request, seed=seed) for k in range(count) for p in plans
    ]


def batched(options, route, seed=SEED, batch_size=56, callback=None, steer=None):
    """Keep a stable per-song RNG even if batches are packed differently."""
    ordered = sorted(range(len(options)), key=lambda i: sum(options[i]["counts"]))
    output = [None] * len(ordered)
    diagnostics = Counter()
    for j in range(0, len(ordered), batch_size):
        ids = ordered[j : j + batch_size]
        batch = [options[i] for i in ids]
        raw, summary = decode(batch, route, seed=seed, steer=steer)
        diagnostics.update(summary)
        for i, notes in zip(ids, raw, strict=True):
            output[i] = result_chart(options[i], notes)
        if callback:
            callback(j + len(ids), len(ordered))
    return output, dict(diagnostics)


def refine(options, raw, request=None, layout=None):
    candidates = []
    for p, c in zip(options, raw, strict=True):
        chart, checks = finish(c) if layout is None else layout(c, p)
        styles = metrics(chart, set())
        if checks["unresolved"] or checks["equal_release"]:
            checks["imperfect"] = True
        missing = False
        if request:
            if request in TAGS:
                missing = not styles[request]
            else:
                missing = all(k != request for k, _, _, _ in Chart(chart).detect())
        candidates.append(dict(chart=chart, checks=checks, stats=styles, missing=missing))
    if not candidates:
        return []
    _, judge = models(options[0]["track"])
    estimates = judge.predict([load_metrics(r["chart"]["notes"]) for r in candidates])
    for p, r, v in zip(options, candidates, estimates, strict=True):
        r["estimated"] = float(v)
        r["cost"] = objective(p, r)
    return candidates


def objective(p, row):
    checks = row["checks"]
    n = row["stats"]["events"]
    # Static invalid positions and contested releases take precedence over
    # the soft style terms. The rating model cannot see reference charts.
    hard = (checks["unresolved"] + checks["equal_release"]) * 100
    risk = 0.032 * checks["reach"] + 0.048 * checks["hold_reach"] + 0.03 * checks.get("near_tip", 0)
    risk += checks.get("motion_penalty", 0.0)
    expected = prior(p)
    repeats = row["stats"]["repeated8"] / max(row["stats"]["windows8"], 1)
    lack = max(0.0, expected["r8"] - repeats)
    excess = max(0.0, repeats - 0.28)
    # Only reward broad motion families when there is a budget for them.
    # Do not require every section or song to feature every gesture.
    merit = checks.get("phrase_credit", 0.0)
    for key in TAGS:
        rate = expected[key][0] * n / 1000
        count = row["stats"][key]
        if rate > 0.35:
            merit += 0.034 * min(1.6, count / max(1, rate))
        elif count > max(1, rate * 4):
            merit -= 0.03
    return float(
        hard
        + risk
        + 1.1 * lack
        + 2.0 * excess
        - merit
        + 1.38 * abs(row["estimated"] - p["level"])
        + 1.6 * row["missing"]
    )


def choose(options, rows):
    if len(options) != len(rows) or len(rows) % 3 or not rows:
        raise ValueError("three-slot suite expected")
    if [p["slot"] for p in options] != list(SLOTS) * (len(rows) // 3):
        raise ValueError("ordered slots required")

    def cost(ids):
        c = sum(rows[i]["cost"] for i in ids)
        invalid = sum(bool(rows[i]["checks"].get("imperfect")) for i in ids)
        inverted = 0
        for i, j in zip(ids, ids[1:]):
            c += 5.0 * max(0.0, rows[i]["estimated"] - rows[j]["estimated"])
            if rows[i]["stats"]["heads"] > rows[j]["stats"]["heads"]:
                inverted += 1
        return invalid, inverted, c

    groups = product(*(range(s, len(rows), 3) for s in range(3)))
    selection = list(min(groups, key=cost))
    if any(rows[i]["checks"].get("imperfect") for i in selection):
        raise ValueError("unresolved layout risk, try a different seed")
    return selection
