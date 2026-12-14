"""Level-specific coverage and motif links between slots, within the same track."""

import math
import sqlite3
from collections import Counter, defaultdict

from export import csvfile
from prepare import LOCAL
from taxonomy import TAGS


def quant(vals, p):
    return sorted(vals)[math.ceil(len(vals) * p) - 1]


def run():
    db = sqlite3.connect((LOCAL / "library.sqlite").as_uri() + "?mode=ro", uri=True)
    level = defaultdict(list)
    group = {}
    sha = {}
    for i, t, s, l, g, h in db.execute("select id,track,slot,level,family,sha from charts"):
        band = (t, s, int(float(l)))
        level[band].append(i)
        group[i] = g
        sha[i] = h
    tally = defaultdict(Counter)
    for i, k, n in db.execute("select chart,tag,n from tally"):
        tally[k][i] = n
    rows = []
    for (t, s, l), ids in sorted(level.items()):
        for k, bychart in tally.items():
            counts = [bychart[i] for i in ids]
            actual = [x for x in counts if x]
            if not actual:
                continue
            rows.append(
                [
                    t,
                    s,
                    l,
                    k,
                    TAGS[k]["name"],
                    len(ids),
                    len({group[i] for i in ids}),
                    len(actual),
                    round(len(actual) / len(ids), 5),
                    quant(counts, 0.5),
                    quant(counts, 0.9),
                    quant(actual, 0.5),
                    len({sha[i] for i in ids}),
                    len({sha[i] for i in ids if bychart[i]}),
                    len({group[i] for i in ids if bychart[i]}),
                ]
            )
    csvfile(
        "level_coverage.csv",
        [
            "套型",
            "档位",
            "等级整数部",
            "ID",
            "手法",
            "样本谱数",
            "样本曲族",
            "命中谱数",
            "覆盖比例",
            "窗口P50含零",
            "窗口P90含零",
            "命中后窗口P50",
            "不同事件文件",
            "命中文件",
            "命中曲族",
        ],
        rows,
    )
    # For the same set, check whether the same label appears in both slots and whether onsets coincide.
    byslot = {}
    pairs = defaultdict(Counter)
    for i, t, s, g in db.execute("select id,track,slot,family from charts order by id"):
        if s == "BSC":
            byslot = {}
        byslot[s] = (t, g, defaultdict(set))
        for k, a in db.execute("select tag,start from hits where chart=?", (i,)):
            byslot[s][2][k].add(a)
        if s != "EXT":
            continue
        assert all((t, g) == z[:2] for z in byslot.values())
        for a, b in [("BSC", "ADV"), ("ADV", "EXT"), ("BSC", "EXT")]:
            left = byslot[a][2]
            right = byslot[b][2]
            for k in set(left) | set(right):
                x = left[k]
                y = right[k]
                c = pairs[t, a, b, k]
                c["lo"] += bool(x)
                c["hi"] += bool(y)
                c["both"] += bool(x and y)
                c["exact"] += bool(x & y)
                c["base"] += len(x)
                c["common"] += len(x & y)
    rows = [
        [
            t,
            a,
            b,
            k,
            TAGS[k]["name"],
            v["lo"],
            v["hi"],
            v["both"],
            v["exact"],
            v["base"],
            v["common"],
        ]
        for (t, a, b, k), v in sorted(pairs.items())
    ]
    csvfile(
        "across_slots.csv",
        [
            "套型",
            "低档",
            "高档",
            "ID",
            "手法",
            "低档有",
            "高档有",
            "两档均有",
            "至少一处同tick起始",
            "低档不同起点数",
            "两档相同起点数",
        ],
        rows,
    )


if __name__ == "__main__":
    run()
