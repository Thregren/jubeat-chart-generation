"""Recover a holding hand before a rapid contact, after suite selection."""

from collections import Counter
from dataclasses import dataclass

from core import SLOTS

from rules import Chart
from v11.solver import refine
from v12 import GRACE, SYNC
from v12.hands import audit
from v12.intensity import load
from v12.motion import assess
from v12.repair import recheck, strain_cost

# Other expert bands already have fewer such contacts than their reference.
# Neither explicit requests nor automatically selected handoffs are edited.
PROTECTED = {"hold_alternate", "hold_line", "relay", "hold_slide", "hold_opposite", "hold_chord"}
MAX_GROUPS = 2


def eligible(plan):
    return plan["track"] == "hold" and plan["slot"] == "EXT" and 10 <= float(plan["level"]) < 10.5


def alternatives(plan, shared, rapid):
    """Use existing scored endpoints. A group of fingers always releases together."""
    t = plan["times"]
    rows = plan["releases"]
    period = plan["grid"]["period"]
    intent = plan.get("hold_intent", {})
    protected = set(intent.get("frames", ())) | set(intent.get("answer", ()))
    groups = [(i, a, r[0]) for i, (a, r) in enumerate(zip(t, rows, strict=True)) if r]
    for i, a, old in groups:
        scores = plan["endings"].get(a, {})
        if i in protected or (a, old) in shared or old not in scores:
            continue
        # Do not break a cutoff shared by different voices or move through
        # another sustained head. Never create a near-miss at the new end.
        if any(j != i and abs(end - old) <= SYNC for j, _, end in groups):
            continue
        for end, cost in scores.items():
            if not 0 < old - end <= period + SYNC or cost - scores[old] > 1.0:
                continue
            if end - a < max(85, (old - a) * 0.5):
                continue
            if not any(end + GRACE < tick < old - SYNC for tick in rapid):
                continue
            if any(end - SYNC <= start <= old + SYNC or abs(e - end) <= SYNC for _, start, e in groups):
                continue
            if sum(end - SYNC <= tick < old - SYNC for tick in t) > 4:
                continue
            # Prefer shorter adjustments when two endings have similar evidence.
            loss = max(0.0, cost - scores[old]) + 0.14 * (old - end) / period
            yield loss, -end, i, a, old


def actions(notes, poses, margin=False):
    """Check once by musical time and once through the physical release margin."""
    if margin:
        # The musical test uses end > tick + SYNC. Count up to and including
        # end + GRACE instead, using the same hand assignment and real notes.
        notes = [(t, p, e + GRACE + SYNC + 1 if e else 0, tip) for t, p, e, tip in notes]
    times = {}
    stats = load(notes, poses, occupied_times=times)
    return stats, {t for t, quick in times.items() if quick}


@dataclass(frozen=True)
class Evidence:
    musical: dict
    rapid: set
    contact: dict
    through: set
    effort: float
    peak: float
    high: int

    def improves(self, old):
        return (
            self.rapid < old.rapid
            and self.through < old.through
            and self.musical["same_hand"] <= old.musical["same_hand"]
            and self.contact["same_hand"] <= old.contact["same_hand"]
            and self.musical["linked_doubles"] == old.musical["linked_doubles"]
            and self.effort <= old.effort
            and self.peak <= old.peak
            and self.high <= old.high
        )


def evidence(notes):
    faults, poses = audit(notes)
    if faults or not poses:
        return None
    musical, rapid = actions(notes, poses)
    contact, through = actions(notes, poses, margin=True)
    effort = [v for *_, v in poses]
    return Evidence(
        musical,
        rapid,
        contact,
        through,
        sum(strain_cost(v) for v in effort),
        max(effort),
        sum(v >= 1.25 for v in effort),
    )


def gestures(chart):
    return Counter((k, a, b) for k, a, b, _ in Chart(chart).detect() if k in PROTECTED)


def recover(plan, chart, shared):
    """Return a new plan and matching chart, or keep the entire original pair."""
    if not eligible(plan) or not plan.get("endings") or plan.get("requested"):
        return None
    if plan.get("hold_intent") and not plan["hold_intent"].get("automatic"):
        return None
    baseline = evidence(chart["notes"])
    if not baseline or not baseline.rapid or not baseline.through:
        return None
    current = baseline
    releases = plan["releases"].copy()
    done = set()
    for _ in range(MAX_GROUPS):
        options = alternatives(dict(plan, releases=releases), shared, current.rapid)
        for _, neg, i, a, old in sorted(options):
            if i in done:
                continue
            notes = [[t, p, -neg if (t, e) == (a, old) else e, tip] for t, p, e, tip in chart["notes"]]
            candidate = evidence(notes)
            if not candidate or not candidate.improves(current):
                continue
            trial = dict(chart, notes=notes)
            if gestures(chart) - gestures(trial):
                continue
            releases[i] = [-neg] * len(releases[i])
            chart, current = trial, candidate
            done.add(i)
            break
        else:
            break
    if not done:
        return None
    details = dict(
        recovery_groups=len(done),
        recovery_heads=sum(len(releases[i]) for i in done),
        recovery_ticks=sum(plan["releases"][i][0] - releases[i][0] for i in done),
        recovery_rapid=len(baseline.rapid) - len(current.rapid),
        recovery_through=len(baseline.through) - len(current.through),
    )
    return dict(plan, releases=releases), chart, details


def finalize(options, rows, selected):
    """Replace only the chosen EXT entries. Never re-rank the other two charts."""
    if len(selected) != len(SLOTS):
        raise ValueError("expected one choice per difficulty")
    ext = selected[-1]
    plan, row = options[ext], rows[ext]
    if not eligible(plan) or not row["checks"].get("rapid_same_hand"):
        return
    shared = {
        (t, e)
        for j in selected[:-1]
        for t, releases in zip(options[j]["times"], options[j]["releases"], strict=True)
        for e in releases
    }
    change = recover(plan, row["chart"], shared)
    if change is None:
        return
    revised, chart, details = change

    def rescore(c, p):
        stats = recheck(c, dict(row["checks"], **details))
        return assess(c, p, stats)

    updated = refine([revised], [chart], layout=rescore)[0]
    if not updated["checks"].get("imperfect"):
        options[ext], rows[ext] = revised, updated
