"""Verify portable aggregate reports with Python's standard library, without music or models."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DEFAULT = BASE / "results/v11"
if not DEFAULT.exists():
    DEFAULT = BASE / "local/v11"


def check(value, field):
    if not value:
        raise ValueError(field)


def verify(base):
    def read(name):
        return json.loads((base / name).read_bytes())

    def table(file, info, ncols):
        path = base / file
        check(hashlib.sha256(path.read_bytes()).hexdigest() == info["csv_sha256"], file)
        with path.open(encoding="utf-8-sig", newline="") as f:
            c = csv.DictReader(f)
            check(len(c.fieldnames) == ncols, file + " schema")
            return list(c)

    m = read("汇总指标.json")
    p = read("指定手法汇总.json")
    audit = table("手法对照.csv", m, 15)
    probes = table("指定手法测试.csv", p, 13)
    check(
        len(audit) == len({(r["标识"], r["谱面类型"], r["难度"]) for r in audit}) == 1600,
        "audit rows",
    )
    check(
        len(probes) == len({(r["标识"], r["套型"]) for r in probes}) == p["rows"] == 139, "probe rows"
    )
    check(len({r["标识"] for r in probes}) == p["controlled"] == m["controlled"] == 74, "control count")
    check(p["partition"] == "fit" and m["scope"] == "v1 internal development only", "separate samples")
    catalog = {r["标识"]: r["名称"] for r in audit}
    check(len(catalog) == 200, "catalog")
    for row in probes:
        key = row["标识"]
        check(row["手法"] == catalog[key] and int(row["请求总数"]) == 84, key)
        tr = {"普通": "tap", "长押": "hold"}[row["套型"]]
        mode = row["类别"]
        if mode in ("基础", "额外"):
            offered, kept, found = [
                int(row[k]) for k in ["有可用位置", "计划位置命中", "有可用位置且全谱检出"]
            ]
            check(0 <= kept <= found <= offered <= 84, key)
        elif mode == "组合":
            a = p["assists"][key]
            check(
                tr == "hold"
                and int(row["组合最终通过"]) == a["final_success"] >= a["fixed_success"]
                and a["final_lost"] == 0,
                key,
            )
        elif mode == "箭头":
            a = p["arrows"][key]
            check(
                tr == "hold" and int(row["有可用位置且全谱检出"]) == a["placed"] <= a["supported"], key
            )
        else:
            raise ValueError(mode)
    found = {}
    for tag, v in [("官方", "reference"), ("v1", "v1"), ("v1.1", "v11")]:
        found[v] = {r["标识"] for r in audit if r["难度"] == "全部" and int(r[tag + "出现谱数"]) > 0}
        check(
            len(found[v]) == m["presence"][v] and len(found[v] & found["reference"]) == m["shared"][v],
            tag,
        )
    check(sorted(found["reference"] - found["v11"]) == m["missing"], "missing patterns")
    defaults = (
        read("defaults_recheck.json")
        if (base / "defaults_recheck.json").is_file()
        else read("inner/defaults_recheck.json")
    )
    evidence = read("offline-check.json")
    check(evidence["no_overwrite"] and evidence["identical"], "offline export")
    tags = "knight four_h four_v lr_alt double_four weave4 ring8 ring12".split()
    for tr, name, n in [("tap", "普通", 177), ("hold", "长押", 48)]:
        a = m[tr]
        b = a["metrics"]
        check(b["suites"] == n and b["charts"] == n * 3 and a["candidates"] == n * 9, "scope")
        check(
            defaults[tr]["charts"] == b["charts"]
            and defaults[tr]["all_equal"]
            and defaults[tr]["base"] == b["selection_sha"],
            "default replay",
        )
        check((a["minimum_holds"] > 0 if tr == "hold" else a["maximum_holds"] == 0), "track mode")
        hard = b["v11"]["all"]["risks"]
        check(not any(hard.get(k) for k in ("unresolved", "equal_release", "tip_blocked")), "collision")
        check(
            b["v11"]["ordered"]["failures"] == dict(event_ordered=0, head_ordered=0, est_ordered=0),
            "ordering",
        )
        for v in ["v1", "v11"]:
            sample = b[v]["totals"]
            ref = b["reference"]["totals"]

            def rate(d, slot, k):
                return round(d[slot][k] * 1000 / d[slot]["events"], 4) + 0.1

            gap = (
                sum(
                    abs(math.log(rate(sample, s, k) / rate(ref, s, k)))
                    for s in ("BSC", "ADV", "EXT")
                    for k in tags
                )
                / 24
            )
            check(abs(gap - b[v]["gap"]) < 0.000006, tr + " gap")
        check(
            abs(a["gap_bootstrap"]["relative_drop"] - (1 - b["v11"]["gap"] / b["v1"]["gap"]))
            < 0.000025,
            "gap size",
        )
        for mode, group, count in [("基础", "motifs", 31), ("额外", "extra", 34)]:
            group_rows = [r for r in probes if r["套型"] == name and r["类别"] == mode]
            check(len(group_rows) == count, mode)
            for col, field in [
                ("请求总数", "tried"),
                ("有可用位置", "feasible"),
                ("计划位置命中", "at_location"),
                ("有可用位置且全谱检出", "anywhere"),
            ]:
                check(sum(int(r[col]) for r in group_rows) == p[tr][group][field], field)
        for key in ["directed", "auto", "challenge", "casual"]:
            charts = evidence[key][tr]
            check(
                [r["slot"] for r in charts] == ["BSC", "ADV", "EXT"]
                and all(bool(r["holds"]) == (tr == "hold") for r in charts),
                key,
            )
        print(
            tr,
            n,
            "suites",
            b["charts"],
            "charts, core log-rate gap",
            b["v1"]["gap"],
            "->",
            b["v11"]["gap"],
        )
    print("OK: 200 detectors, 74 controls, 1600 development rows, 139 probe rows")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", nargs="?", type=Path, default=DEFAULT)
    verify(arg.parse_args().folder)
