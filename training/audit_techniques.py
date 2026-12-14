"""Retrospective 200-rule audit on the already chosen outputs. Never used for fitting or selection."""

import argparse
import csv
import gzip
import json
import sqlite3
from collections import Counter

from core import DATA, LOCAL, OUT, SEED, SLOTS, TAGS, charts, log, require_run, save, sha

from assessment import playback_checks
from evaluate_music import selection
from evaluate_route import masks, metrics, strings
from rules import Chart
from runtime import monitor, snapshot, start_torch
from taxonomy import TAGS as CATALOG


def load_picked(track, scores):
    path = OUT / track / "validation_v1" / "generated.jsonl.gz"
    if sha(path.read_bytes()) != scores["archive_sha"]:
        raise ValueError("candidate archive hash")
    with gzip.open(path, "rt") as f:
        picked = {c["id"]: c for c in map(json.loads, f)}
    expected = {r["id"]: r["stats"] for r in scores["rows"]}
    if set(picked) != set(expected):
        raise ValueError("incomplete archive")
    seen = set(
        s for c in charts() if c["track"] == track and not c["val"] for s in strings(masks(c), 16)
    )
    for i, g in picked.items():
        playback_checks(g)
        if metrics(g, seen) != expected[i]:
            raise ValueError("candidate metrics mismatch")
    return picked


def aggregate(rows):
    # Each chart contributes once irrespective of how often a detector fires.
    result = {}
    for key in ("all", *SLOTS):
        group = [r for r in rows if key == "all" or r["slot"] == key]
        result[key] = {}
        for branch in ("official", "generated"):
            counts = Counter()
            charts_with = Counter()
            rates = Counter()
            for r in group:
                counts.update(r[branch])
                charts_with.update(r[branch].keys())
                rates.update({k: 1000 * n / r[branch + "_onsets"] for k, n in r[branch].items()})
            details = {
                k: dict(hits=counts[k], charts=charts_with[k], rate=rates[k] / len(group))
                for k in CATALOG
            }
            result[key][branch] = dict(
                n=len(group),
                present=sum(b["hits"] > 0 for b in details.values()),
                repeated=sum(b["charts"] >= 5 for b in details.values()),
                tags=details,
            )
        comparisons = {}
        for grade in ("几何", "结构", "候选", "全部"):

            def present(side):
                return {
                    k
                    for k, r in result[key][side]["tags"].items()
                    if r["charts"] and (grade == "全部" or CATALOG[k]["grade"] == grade)
                }

            a, b = present("official"), present("generated")
            comparisons[grade] = dict(
                official=len(a),
                generated=len(b),
                shared=len(a & b),
                missing=sorted(a - b),
                extra=sorted(b - a),
            )
        result[key]["overlap"] = comparisons
    return result


def review(track):
    d = OUT / track
    root = d / "technique_audit"
    samples = d / "validation_v1" / "picked_autonomous.json"
    scores = json.loads(samples.read_text())
    provenance = dict(
        joint_sha=sha((d / "joint/best.pt").read_bytes()),
        reference_sha=sha(samples.read_bytes()),
        seed=SEED,
        track=track,
        detectors=len(CATALOG),
    )
    if (root / "summary.json").exists() and json.loads((root / "summary.json").read_text())[
        "source"
    ] == provenance:
        log("audit_cached", track=track)
        return
    snapshot(root, provenance)
    valid, _ = selection(track)
    log("detectors_start", track=track, sets=len(valid), detectors=len(CATALOG))
    picked = load_picked(track, scores)
    log("replay_ok", track=track, charts=len(picked))
    ref = {r["id"]: r for r in charts() if r["val"] and r["track"] == track}
    truth = sqlite3.connect((DATA / "library.sqlite").as_uri() + "?mode=ro", uri=True)
    rows = []
    for i, g in sorted(picked.items()):
        c = ref[i]
        if c["sha"] != truth.execute("SELECT sha FROM charts WHERE id=?", (i,)).fetchone()[0]:
            raise ValueError("catalog indexing")
        source = dict(truth.execute("SELECT tag,n FROM tally WHERE chart=? AND n>0", (i,)))
        detected = Counter(k for k, a, b, v in Chart(g).detect())
        if set(detected) - set(CATALOG) or set(source) - set(CATALOG):
            raise ValueError("catalog version")
        rows.append(
            dict(
                id=i,
                slot=c["slot"],
                official=source,
                generated=dict(detected),
                official_onsets=len(masks(c)),
                generated_onsets=len(masks(g)),
            )
        )
    truth.close()
    results = aggregate(rows)
    save(
        root / "summary.json",
        dict(source=provenance, generated_sha=scores["archive_sha"], results=results, rows=rows),
    )
    log(
        "detectors_done",
        track=track,
        charts=len(rows),
        official=results["all"]["official"]["present"],
        generated=results["all"]["generated"]["present"],
        shared=results["all"]["overlap"]["全部"]["shared"],
    )


def output_table():
    local = LOCAL / "手法复核.csv"
    labels = {"tap": "普通", "hold": "长押"}
    with local.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "套型",
                "难度",
                "标签",
                "名称",
                "分组",
                "证据",
                "手法监督",
                "总谱数",
                "原谱出现张数",
                "生成出现张数",
                "原谱次数",
                "生成次数",
                "原谱每千起音均值",
                "生成每千起音均值",
            ]
        )
        for tr, name in labels.items():
            r = json.loads((OUT / tr / "technique_audit/summary.json").read_text())["results"]
            for s in ("all", *SLOTS):
                for k, meta in CATALOG.items():
                    a, b = (r[s][t]["tags"][k] for t in ("official", "generated"))
                    w.writerow(
                        [
                            name,
                            s,
                            k,
                            meta["name"],
                            meta["group"],
                            meta["grade"],
                            "是" if k in TAGS else "否",
                            r[s]["official"]["n"],
                            a["charts"],
                            b["charts"],
                            a["hits"],
                            b["hits"],
                            round(a["rate"], 5),
                            round(b["rate"], 5),
                        ]
                    )
    print("Technique audit:", local)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["tap", "hold"])
    p.add_argument("--table-only", action="store_true")
    args = p.parse_args()
    require_run()
    start_torch()
    if not args.table_only:
        for tr in [args.only] if args.only else ("tap", "hold"):
            review(tr)
    if all((OUT / tr / "technique_audit/summary.json").is_file() for tr in ("tap", "hold")):
        output_table()


if __name__ == "__main__":
    monitor(main)
