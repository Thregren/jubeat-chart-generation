"""Export reproducible counts, shapes, paths, named anchors, and a local offline browser."""

import base64
import csv
import gzip
import json
import sqlite3
from collections import Counter

from build import charts
from prepare import LOCAL, ROOT
from taxonomy import TAGS

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def pack(obj):
    return base64.b64encode(
        gzip.compress(
            json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode(),
            compresslevel=3,
            mtime=0,
        )
    ).decode()


def csvfile(name, head, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)


def summarize(db):
    data = {
        k: dict(v, windows=0, charts=0, families=0, unique_charts=0, sets=0, slots={}, tracks={})
        for k, v in TAGS.items()
    }
    for k, n, c, g, u, sets in db.execute(
        "select tag,sum(n),count(*),count(distinct family),count(distinct sha),count(distinct (id-1)/3) from tally join charts on id=chart group by tag"
    ):
        data[k].update(windows=n, charts=c, families=g, unique_charts=u, sets=sets)
    rows = []
    for k, track, slot, n, c, g in db.execute(
        "select tag,track,slot,sum(n),count(*),count(distinct family) from tally join charts on id=chart group by tag,track,slot"
    ):
        data[k]["slots"][track + "_" + slot] = [n, c, g]
    for k, track, n, c, g in db.execute(
        "select tag,track,sum(n),count(*),count(distinct family) from tally join charts on id=chart group by tag,track"
    ):
        data[k]["tracks"][track] = [n, c, g]
    for k, v in data.items():
        rows.append(
            [k, v["group"], v["name"], v["grade"], v["windows"], v["charts"], v["families"]]
            + [
                v["slots"].get(t + "_" + s, [0, 0])[1]
                for t in ("tap", "hold")
                for s in ("BSC", "ADV", "EXT")
            ]
            + [v["rule"], v["unique_charts"], v["sets"]]
        )
    csvfile(
        "catalog.csv",
        [
            "ID",
            "类别",
            "名称",
            "证据",
            "窗口",
            "谱面",
            "曲族",
            "普通BSC",
            "普通ADV",
            "普通EXT",
            "长押BSC",
            "长押ADV",
            "长押EXT",
            "定义",
            "不同事件文件",
            "命中套数",
        ],
        rows,
    )
    dump("catalog.json", data)
    stats = json.loads((LOCAL / "source.json").read_text())
    stats.update(
        unique_charts=db.execute("select count(distinct sha) from charts").fetchone()[0],
        same_sha_across_groups=db.execute(
            "select count(*) from (select sha from charts group by sha having count(distinct family)>1)"
        ).fetchone()[0],
        tags=len(data),
        seen=sum(t["windows"] > 0 for t in data.values()),
        hits=sum(t["windows"] for t in data.values()),
    )
    for table in ("shapes", "paths"):
        stats[table] = dict(
            zip(
                ["instances", "raw", "canonical"],
                db.execute(
                    f"select count(*),count(distinct panels),count(distinct canonical) from {table}"
                ).fetchone(),
            )
        )
    stats["large_shapes"] = db.execute(
        "select count(distinct panels) from shapes where size>=5"
    ).fetchone()[0]
    dump("summary.json", stats)
    print(stats, flush=True)
    return data


def vocab(db):
    for table in ("shapes", "paths"):
        q = f"""select panels,canonical,count(*),count(distinct chart),count(distinct family),sum(track='hold'),sum(slot='BSC'),sum(slot='ADV'),sum(slot='EXT')
        from {table} join charts on chart=id group by panels,canonical order by count(distinct family) desc,count(*) desc,panels"""
        head = [
            "面板序列",
            "归一形",
            "窗口",
            "谱面",
            "曲族",
            "长押套窗口",
            "BSC窗口",
            "ADV窗口",
            "EXT窗口",
        ]
        csvfile(table + ".csv", head, db.execute(q))
        q = f"""select canonical,count(*),count(distinct chart),count(distinct family),count(distinct panels),sum(track='hold'),sum(slot='BSC'),sum(slot='ADV'),sum(slot='EXT')
        from {table} join charts on chart=id group by canonical order by count(distinct family) desc,count(*) desc,canonical"""
        csvfile(
            table + "_families.csv",
            [
                "归一形",
                "窗口",
                "谱面",
                "曲族",
                "原形数",
                "长押套窗口",
                "BSC窗口",
                "ADV窗口",
                "EXT窗口",
            ],
            db.execute(q),
        )
    csvfile(
        "hold_directions.csv",
        ["格位", "终端", "长度", "次数"],
        (
            [p + 1, q + 1, max(abs(p % 4 - q % 4), abs(p // 4 - q // 4)), v]
            for (p, q), v in sorted(
                Counter((p, q) for c in charts() for t, p, b, q in c["notes"] if b).items()
            )
        ),
    )


def anchors(db):
    # Positive references chosen from player descriptions. Not a blind benchmark.
    rows = []
    for song, slot, tag, needle, ref in [
        ("In Scottish Highlands", "EXT", "ring8", "逆时针", 232),
        ("ウィリアム・テル序曲", "EXT", "ring8", "顺时针", 232),
        ("GIGA BREAK", "BSC", "ring12", "", 232),
        ("GIGA BREAK", "ADV", "ring12", "", 232),
        ("GIGA BREAK", "EXT", "four_h", "", 232),
        ("Let's ダバダバ", "EXT", "ring12", "逆时针", 232),
        ("SWEET ANGEL", "EXT", "four_h", "", 232),
        ("Icicles", "ADV", "four_v", "", 232),
        ("Macuilxochitl", "ADV", "double_four", "", 232),
        ("Macuilxochitl", "EXT", "four_h", "", 232),
        ("Good-bye Chalon", "EXT", "four_v", "", 232),
        ("サマータイム", "ADV", "lr_alt", "", 232),
        ("STELLAR WIND", "ADV", "mix_rail", "第1列", 433),
        ("STELLAR WIND", "EXT", "mix_rail", "第4行", 433),
        ("We're so Happy [ 2 ]", "EXT", "release_h", "", 1245),
        ("WARNING×WARNING×WARNING [ 2 ]", "EXT", "reach_hold", "", 2051),
        ("veRtrageS", "BSC", "swap_hint", "", 107),
        ("veRtrageS", "BSC", "relay_swap", "4 → 16", 107),
        ("veRtrageS", "BSC", "swap_option", "16 号", 107),
    ]:
        res = db.execute(
            "select artist,level,sha,start,end,evidence from charts join hits on id=chart where song=? and slot=? and tag=? and instr(evidence,?)>0 order by start",
            (song, slot, tag, needle),
        ).fetchall()
        rows.append(
            [
                song,
                slot,
                tag,
                needle,
                len(res),
                round(res[0][3] / 300, 3) if res else "",
                res[0][5] if res else "",
                f"https://w.atwiki.jp/jubeat/pages/{ref}.html",
            ]
        )
    csvfile(
        "anchors.csv",
        ["曲名", "档位", "标签", "细节筛选", "命中", "首例秒", "证据", "玩家参考页"],
        rows,
    )


def phrase_data():
    """Additional multi-song phrase index, kept local like all individual timestamps."""
    source = LOCAL / "eight.sqlite"
    if not source.exists() or not (OUT / "phrases.csv").exists():
        return []
    rows = []
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as db:
        for row in list(csv.reader((OUT / "phrases.csv").open(encoding="utf-8-sig")))[1:]:
            code, panels, ratios, multi, groups = row[:5]
            examples = [
                [i - 1, a, b, u]
                for i, a, b, u in db.execute(
                    "select chart,start,end,unit from examples where code=? order by chart,start",
                    (code,),
                )
            ]
            assert len(examples) == int(row[6])
            rows.append(
                [code, panels, ratios, int(multi), int(groups), int(row[11]), row[12], examples]
            )
    return rows


def review_cases():
    path = OUT / "handoff_review.csv"
    if not path.exists():
        return []
    return [
        [r[5], r[6], int(r[8]), int(r[7]), int(r[0])]
        for r in list(csv.reader(path.open(encoding="utf-8-sig")))[1:]
    ]


def html(db, data):
    template = (ROOT / "viewer.html").read_text()
    ids = list(data)
    di = {k: i for i, k in enumerate(ids)}
    info = []
    chunks = []
    for idx, c in enumerate(charts(), 1):
        hits = []
        count = Counter()
        for tag, start, end, ev in db.execute(
            "select tag,start,end,evidence from hits where chart=? order by start,end,tag,evidence",
            (idx,),
        ):
            key = di[tag]
            count[key] += 1
            hits.append([key, start, end] + ([ev] if ev else []))
        assert db.execute("select sha from charts where id=?", (idx,)).fetchone()[0] == c["sha"]
        info.append(
            [
                c["name"],
                c["artist"],
                c["slot"],
                c["level"],
                c["track"],
                count,
                c["sha"][:12],
                c["version"],
                c["group"],
            ]
        )
        chunks.append(pack([c["notes"], hits, c["bars"]]))
    # One line per canonical shape/path. Entries carry original orientation and exact chart positions.
    dictionary = {}
    for mode, table, ending in [("s", "shapes", "tick"), ("p", "paths", "end")]:
        last = None
        group = []
        for canon, panels, idx, a, b in db.execute(
            f"select canonical,panels,chart,tick,{ending} from {table} order by canonical,chart,tick"
        ):
            label = mode + canon
            if last and last != label:
                dictionary[last] = pack(group)
                group = []
            group.append([idx - 1, a, b, panels])
            last = label
        if last:
            dictionary[last] = pack(group)
    template = template.replace("/*__DICT__*/{}", json.dumps(dictionary, separators=(",", ":")))
    cfile = OUT / "controls.json"
    ctl = json.loads(cfile.read_text())["counts"] if cfile.exists() else {}
    for k, v in ctl.items():
        assert v["actual"] == data[k]["slots"].get("tap_EXT", [0])[0]
    payload = json.dumps(
        dict(tags=data, songs=info, controls=ctl, phrases=phrase_data(), handoffs=review_cases()),
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    rendered = template.replace("/*__DATA__*/null", payload).replace(
        "/*__CHARTS__*/[]", json.dumps(chunks, separators=(",", ":"))
    )
    assert rendered != template and "/*__DATA__*/" not in rendered
    (ROOT / "手法图鉴.html").write_text(rendered)


if __name__ == "__main__":
    import sys

    db = sqlite3.connect((LOCAL / "library.sqlite").as_uri() + "?mode=ro", uri=True)
    if "--html-only" in sys.argv:
        data = json.loads((OUT / "catalog.json").read_text())
    else:
        data = summarize(db)
        vocab(db)
        anchors(db)
    if "--stats-only" not in sys.argv:
        html(db, data)
