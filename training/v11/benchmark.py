"""Paired audit of a frozen result on the v1 internal development partition."""

import argparse
import csv
import json
from collections import Counter

import numpy as np

from core import OUT, SLOTS, charts, require_run, save, sha

from assessment import compare_schedule, group_gap, playback_checks, score_time, set_consistency
from audit_techniques import aggregate
from evaluate_route import distance, masks, metrics, reduce_metrics, strings
from routing import plan_from_chart
from rules import Chart
from taxonomy import TAGS as CATALOG
from v11.check_contacts import archive
from v11.ergonomics import contacts
from v11.motifs import BANK
from v11.pick import data_path, load_frozen, verify_layout
from v11.quality import arrow_stats, compare_intervals, interval_stats, mean_dict
from v11.retention import inspect_motifs


def per_chart(c, ref, estimate, seen, check):
    if (c["id"], c["slot"], c["track"]) != (ref["id"], ref["slot"], ref["track"]):
        raise ValueError("unpaired chart")
    p = plan_from_chart(c)
    if check:
        playback_checks(c)
    time = compare_schedule(ref, p)
    times = sorted({n[0] for n in ref["notes"]})
    time.update(
        f1_10=score_time(times, p["times"], 3),
        beat_10=score_time(ref["beats"], c["beats"], 3),
        beat_50=score_time(ref["beats"], c["beats"], 15),
        count_rel=abs(time["ratio"] - 1),
        intended_level=float(c["level"]),
        level_error=abs(float(c["level"]) - float(ref["level"])),
        consistency_error=abs(float(c["level"]) - estimate),
    )
    hazard = contacts(c["notes"])
    if c["track"] == "hold":
        time.update(interval_stats(p), **compare_intervals(ref, p))
        hazard.update(arrow_stats(c["notes"]))
    return dict(
        id=c["id"],
        slot=c["slot"],
        family=ref["group"],
        timing=time,
        hazard=hazard,
        stats=metrics(c, seen),
        estimate=estimate,
    )


def summaries(measures):
    out = {}
    for slot in ("all", *SLOTS):
        subset = [r for r in measures if slot == "all" or r["slot"] == slot]
        hazard = Counter()
        for r in subset:
            hazard.update(r["hazard"])
        out[slot] = dict(
            charts=len(subset), timing=mean_dict([r["timing"] for r in subset]), risks=hazard
        )
    return out


def order(rows, cs):
    sets = []
    index = {r["id"]: r["estimate"] for r in rows}
    for sid in sorted({(i - 1) // 3 for i in cs}):
        ids = [3 * sid + i for i in (1, 2, 3)]
        suite = [plan_from_chart(cs[i]) for i in ids]
        if tuple(p["slot"] for p in suite) != SLOTS:
            raise ValueError("invalid slot order")
        s = set_consistency(suite)
        s["est_ordered"] = all(index[i] <= index[j] for i, j in zip(ids, ids[1:]))
        sets.append(s)
    return dict(
        n=len(sets),
        means=mean_dict(sets),
        failures={
            k: sum(not x[k] for x in sets) for k in ("event_ordered", "head_ordered", "est_ordered")
        },
    )


def paired(left, right):
    fields = ["f1_50", "f1_20", "f1_10", "beat_10", "count_match", "consistency_error", "count_rel"]
    if "complete" in left[0]["timing"]:
        fields += ["complete", "sustain", "release", "mixed", "near50", "rest", "long_heads", "seconds"]
    out = {}
    for key in fields:
        rr = []
        for a, b in zip(left, right, strict=True):
            if a["id"] != b["id"]:
                raise ValueError("chart ordering")
            rr.append(dict(family=a["family"], old=a["timing"][key], new=b["timing"][key]))
        out[key] = group_gap(rr, "new", "old")
    return out


def audit_tables(folder, old, new):
    ref = old["all"]["official"]["tags"]
    rows = []
    for slot in ("all", *SLOTS):
        for key, d in CATALOG.items():
            orig = old[slot]["official"]["tags"][key]
            v1 = old[slot]["generated"]["tags"][key]
            v11 = new[slot]["generated"]["tags"][key]
            row = dict(slot=slot, key=key, label=d["name"], grade=d["grade"], control=int(key in BANK))
            for version, item in (("reference", orig), ("v1", v1), ("v11", v11)):
                for k, v in item.items():
                    row[version + "_" + k] = v
            rows.append(row)
    with (folder / "techniques.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Secondary summaries. Exclude extremely rare rules from the log-rate gap;
    # do not report 200-rule coverage as 200 controllable movements.
    report = {}
    for subset, keys in [("library", CATALOG), ("controlled", BANK)]:
        use = [k for k in keys if ref[k]["charts"] >= 5]
        report[subset] = dict(
            reference_present=sum(ref[k]["charts"] > 0 for k in keys), eligible=len(use)
        )
        for name, d in [("v1", old), ("v11", new)]:
            source = d["all"]["generated"]["tags"]
            gap = np.mean(
                [abs(np.log((source[k]["rate"] + 0.1) / (ref[k]["rate"] + 0.1))) for k in use]
            )
            report[subset][name] = dict(
                present=sum(source[k]["charts"] > 0 for k in keys),
                shared=sum(source[k]["charts"] > 0 and ref[k]["charts"] > 0 for k in keys),
                mean_log_error=float(gap),
            )
    return report


def run(name, track):
    folder = data_path(name, track)
    split = require_run()
    frozen, selected = load_frozen(name, track)
    old = {c["id"]: c for c in archive(track)}
    a = OUT / track / "validation_v1" / "picked_autonomous.json"
    scores = json.loads(a.read_text())
    audit = json.loads((OUT / track / "technique_audit/summary.json").read_text())
    if audit["source"]["reference_sha"] != sha(a.read_bytes()) or audit["source"]["detectors"] != len(
        CATALOG
    ):
        raise ValueError("stale audit")
    byid = {r["id"]: r for r in audit["rows"]}
    past = {r["id"]: r for r in scores["rows"]}
    current = {row["plan"]["id"]: row for row in selected}
    new = {i: dict(r["chart"], id=i) for i, r in current.items()}
    audio = json.loads((OUT / "audio_index.json").read_text())
    refs = {}
    seen = set()
    for ref in charts():
        if ref["track"] != track:
            continue
        if ref["val"]:
            refs[ref["id"]] = ref
        else:
            seen.update(strings(masks(ref), 16))
    if not refs.keys() == old.keys() == new.keys() == byid.keys() == past.keys():
        raise ValueError("a chart was substituted or missing")
    if frozen["candidates"] != scores["candidates"] * len(refs):
        raise ValueError("unequal candidate budgets")
    groups = {r["group"] for r in refs.values()}
    if not groups.issubset(set(split["valid_groups"])) or groups.intersection(split["fit_groups"]):
        raise ValueError("split mismatch")
    rows = {k: [] for k in ["reference", "v1", "v11"]}
    ok = Counter()
    missing = Counter()
    v1audit = []
    newaudit = []
    for j, i in enumerate(sorted(refs)):
        c = refs[i]
        v = new[i]
        p = current[i]["plan"]
        if audio[str(c["sid"])]["sha"] != p["audio_sha256"]:
            raise ValueError("wrong audio")
        verify_layout(p, v)
        for version, chart, estimate in (
            ("reference", c, float(c["level"])),
            ("v1", old[i], past[i]["estimated"]),
            ("v11", v, current[i]["estimated"]),
        ):
            row = per_chart(chart, c, estimate, seen, version != "reference")
            rows[version].append(row)
        if abs(rows["v1"][-1]["timing"]["f1_50"] - past[i]["f1_50"]) > 1e-7:
            raise ValueError("failed to reproduce v1 score")
        events = Chart(v).detect()
        a, b = inspect_motifs(p, events)
        ok.update(a)
        missing.update(b)
        v1audit.append(byid[i])
        newaudit.append(
            dict(byid[i], generated=Counter(h[0] for h in events), generated_onsets=len(p["times"]))
        )
        if (j + 1) % 90 == 0:
            print(track, "checked", j + 1, flush=True)
    if dict(ok + missing) != frozen["planned"]:
        raise ValueError("missing movement audit")
    old_audit = aggregate(v1audit)
    new_audit = aggregate(newaudit)
    details = audit_tables(folder, old_audit, new_audit)
    result = dict(
        track=track,
        suites=len(refs) // 3,
        charts=len(refs),
        families=len(groups),
        seed=audit["source"]["seed"],
        reference_scope="v1 internal validation",
        selection_sha=frozen["sha256"],
        v1_sha=scores["archive_sha"],
        retained=ok,
        lost=missing,
        techniques=details,
    )
    for k, cs in (("reference", refs), ("v1", old), ("v11", new)):
        totals = reduce_metrics(rows[k])
        result[k] = dict(
            **summaries(rows[k]),
            totals=totals,
            ordered=order(rows[k], cs),
            gap=distance(totals, result["reference"]["totals"]) if k != "reference" else 0.0,
        )
    if abs(result["v1"]["gap"] - scores["descriptive_gap"]) > 1.0e-5:
        raise ValueError("v1 hand gap")
    result["paired"] = paired(rows["v1"], rows["v11"])
    save(folder / "diagnostics.json", rows)
    save(folder / "scores.json", result)
    print(
        track,
        "audited",
        len(refs),
        "families",
        len(groups),
        "preserved",
        sum(ok.values()),
        "lost",
        sum(missing.values()),
    )
    for k in ("reference", "v1", "v11"):
        d = result[k]
        print(
            k,
            d["gap"],
            round(d["totals"]["all"]["repeat8"], 4),
            {
                m: round(u, 4)
                for m, u in d["all"]["timing"].items()
                if m
                in (
                    "f1_50",
                    "f1_20",
                    "f1_10",
                    "complete",
                    "release",
                    "sustain",
                    "near50",
                    "mixed",
                    "rest",
                    "consistency_error",
                    "level_error",
                )
            },
        )
    print("risks", result["v11"]["all"]["risks"])
    print(details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--track", choices=["tap", "hold", "both"], default="both")
    a = p.parse_args()
    for tr in ["hold", "tap"] if a.track == "both" else [a.track]:
        run(a.name, tr)
