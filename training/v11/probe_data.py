"""Tabulate fit-only control probes separately from the automatic development audit."""

import csv
import json
from collections import Counter

from core import save, sha

from v11 import ROOT
from v11.accents import EXPLICIT
from v11.hold_intent import SCENES
from v11.hold_moves import ARROW_CONTROLS
from v11.motifs import BANK


def read(name, expected, budget, required=True):
    d = json.loads((ROOT / "inner" / f"{name}.json").read_bytes())
    keys = set(expected)
    tested = set(d["report"])
    if d["partition"] != "fit" or d["candidates"] != budget or not keys.issubset(tested):
        raise ValueError("incomplete control probe")
    if required and keys != tested:
        raise ValueError("different controls")
    return {k: d["report"][k] for k in sorted(keys)}


def main():
    with (ROOT / "手法对照.csv").open(encoding="utf-8-sig", newline="") as f:
        names = {r["标识"]: r["名称"] for r in csv.DictReader(f)}
    rows = []
    info = dict(partition="fit", charts_per_track=84)
    for tr, label in (("tap", "普通"), ("hold", "长押")):
        info[tr] = {}
        for tag, defs, mode in (("motifs", BANK, "基础"), ("extra", EXPLICIT, "额外")):
            records = read(f"{tag}_{tr}", defs, 1)
            tally = Counter()
            for k, v in records.items():
                n, available, kept, hit = (
                    v.get(key, 0) for key in ("tried", "feasible", "at_location", "anywhere")
                )
                if n != 84 or not 0 <= kept <= hit <= available <= n:
                    raise ValueError(k)
                rows.append(
                    [label, k, names[k], mode, "单候选", n, available, kept, hit, "", "", "", ""]
                )
                tally.update(v)
            info[tr][tag] = dict(tally)
    arrows = read("controls", ARROW_CONTROLS, 3, False)
    assists = read("intent", SCENES, 3)
    for k, v in arrows.items():
        if not 0 <= v["placed"] <= v["supported"] <= v["charts"] == 84:
            raise ValueError(k)
        rows.append(
            [
                "长押",
                k,
                names[k],
                "箭头",
                "三候选取并集",
                v["charts"],
                v["supported"],
                "",
                v["placed"],
                v["baseline_present"],
                "",
                "",
                "",
            ]
        )
    for k, v in assists.items():
        if (
            v["tried"] != 84
            or v["final_lost"]
            or not 0 <= v["fixed_success"] <= v["final_success"] <= 84
        ):
            raise ValueError(k)
        rows.append(
            [
                "长押",
                k,
                names[k],
                "组合",
                "整套严格筛选",
                v["tried"],
                "",
                "",
                "",
                v["fixed_success"],
                v["retried"],
                v["final_success"],
                v["final_lost"],
            ]
        )
    if len({(r[0], r[1]) for r in rows}) != 139 or len({r[1] for r in rows}) != 74:
        raise ValueError("unexpected request coverage")
    path = ROOT / "指定手法测试.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "套型",
                "标识",
                "手法",
                "类别",
                "检查方式",
                "请求总数",
                "有可用位置",
                "计划位置命中",
                "有可用位置且全谱检出",
                "箭头自然已有或组合首轮通过",
                "组合补试数",
                "组合最终通过",
                "组合首轮通过后丢失",
            ]
        )
        w.writerows(rows)
    info.update(
        arrows=arrows, assists=assists, controlled=74, rows=len(rows), csv_sha256=sha(path.read_bytes())
    )
    save(ROOT / "指定手法汇总.json", info)
    for tr in ("tap", "hold"):
        print(tr, info[tr])
    print(len(rows), "rows", len(names), "detectors", info["controlled"], "controls")


if __name__ == "__main__":
    main()
