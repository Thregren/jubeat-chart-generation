"""Check the v1 report, aggregate metrics and 200-rule audit with the standard library."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results/v1"
SLOTS = ("BSC", "ADV", "EXT")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify():
    data = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    check(data["release"] == "v1.0.0" and not data["playtested"], "version")
    for f in ("REPORT.md", "techniques.csv"):
        check(hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == data["files"][f], f)
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    stages = [v for tr in data["checkpoints"].values() for v in tr.values()]
    check(len(stages) == 7 and sum(s["epochs"] for s in stages) == 140, "stages")
    for s in stages:
        check(1 <= s["best_epoch"] <= s["epochs"], "epoch")
        check(len(bytes.fromhex(s["sha256"])) == 32 and s["sha256"][:12] in report, "hash")
    counts = data["training"]["tracks"]
    check(sum(d["charts"] for d in counts.values()) == data["training"]["roundtrip_charts"], "charts")
    with (ROOT / "techniques.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 1600, "expected 2 tracks × 4 groups × 200 tags")
    for tr, title in (("tap", "普通"), ("hold", "长押")):
        block = data["summary"][tr]
        expected = counts[tr + "_valid"]["audio_sets"]
        auto = block["automatic"]
        totals = block["experiments"]["picked"]["totals"]
        for slot in ("all", *SLOTS):
            n = expected * (3 if slot == "all" else 1)
            group = [r for r in rows if r["套型"] == title and r["难度"] == slot]
            check(len(group) == len({r["标签"] for r in group}) == 200, "catalog")
            check(all(int(r["总谱数"]) == n for r in group), "sample count")
            check(auto[slot]["charts"] == n == totals[slot]["charts"], "aggregate count")
            check(totals[slot]["short_reuse"] == 0, "cooldown")
            check((totals[slot]["holds"] == 0) == (tr == "tap"), "hold track")
            check(round(auto[slot]["heads"] * n) == totals[slot]["heads"], "press count")
            if tr == "hold":
                check(round(auto[slot]["hold_heads"] * n) == totals[slot]["holds"], "hold count")
            supervised = {r["标签"] for r in group if r["手法监督"] == "是"}
            check(len(supervised) == 8 and supervised == set(totals[slot]["per_1000"]), "aux heads")
            for row in group:
                for side in ("原谱", "生成"):
                    seen = int(row[side + "出现张数"])
                    hits = int(row[side + "次数"])
                    check(0 <= seen <= min(hits, n), "hits")
                key = row["标签"]
                if key in supervised:
                    check(totals[slot][key] == int(row["生成次数"]), key)
            if slot == "all":
                overlap = block["technique_overlap"]["全部"]
                a = {r["标签"] for r in group if int(r["原谱出现张数"])}
                b = {r["标签"] for r in group if int(r["生成出现张数"])}
                check(
                    (len(a), len(b), len(a & b))
                    == (overlap["official"], overlap["generated"], overlap["shared"]),
                    "overlap",
                )
                check(sorted(a - b) == overlap["missing"] and sorted(b - a) == overlap["extra"], "tags")
        for key in ("f1_50", "f1_20", "heads", "frames", "count_match", "requested_gap"):
            check(math.isclose(sum(auto[s][key] for s in SLOTS) / 3, auto["all"][key]), key)
        check(f"{auto['all']['f1_50']:.3f}" in report, "reported onset F1")
        print(
            tr, expected, "sets,", totals["all"]["heads"], "presses,", totals["all"]["holds"], "holds"
        )
    print("v1.0.0 OK: 7 stages, 675 internal validation charts, 1,600 aggregate rows")


if __name__ == "__main__":
    verify()
