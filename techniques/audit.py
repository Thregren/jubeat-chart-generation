"""Cross-check exported counts, interval bounds, source rows and recognition invariants."""

import csv
import hashlib
import json
import sqlite3
from bisect import bisect_left
from collections import Counter

from build import LOCAL, charts
from phrases import describe, encode, images, quantize
from prepare import ROOT
from rules import Chart
from taxonomy import TAGS


def run():
    db = sqlite3.connect((LOCAL / "library.sqlite").as_uri() + "?mode=ro", uri=True)
    assert db.execute("pragma integrity_check").fetchone() == ("ok",)
    d = ROOT / "results"
    catalog = json.loads((d / "catalog.json").read_text())
    s = json.loads((d / "summary.json").read_text())
    assert set(catalog) == set(TAGS)
    assert db.execute("select count(*) from hits where start>end or start<0").fetchone() == (0,)
    assert not db.execute(
        "select 1 from hits left join charts on chart=id where id is null or end>last limit 1"
    ).fetchone()
    assert not db.execute(
        "select 1 from (select chart,tag,count(*) from hits group by chart,tag except select chart,tag,n from tally)"
    ).fetchone()
    assert db.execute("select sum(n) from tally").fetchone()[0] == s["hits"]
    for k, v in catalog.items():
        assert db.execute(
            "select coalesce(sum(n),0), count(*) from tally where tag=?", (k,)
        ).fetchone() == (v["windows"], v["charts"])
    assert db.execute("select count(*) from charts where (track='tap')!=(holds=0)").fetchone() == (
        0,
    )
    phrase_db = sqlite3.connect((LOCAL / "eight.sqlite").as_uri() + "?mode=ro", uri=True)
    assert phrase_db.execute("pragma integrity_check").fetchone() == ("ok",)
    codes = {code: datum for code, datum in phrase_db.execute("select code,signature from phrases")}
    phrase_rows = list(csv.reader((d / "phrases.csv").open(encoding="utf-8-sig")))[1:]
    assert set(codes) == {r[0] for r in phrase_rows}
    for row in phrase_rows:
        sig = codes[row[0]]
        assert describe(sig) == (row[1], row[2], int(row[3]))
        assert row[0] == "P" + hashlib.sha256(sig).hexdigest()[:10].upper()
    phrase_count = Counter()
    groups = set()
    series = []
    checks = Counter()
    for i, c in enumerate(charts(), 1):
        groups.add(c["group"])
        if c["slot"] == "BSC":
            series = []
        series.append(c)
        if i % 3 == 0:
            assert [s["slot"] for s in series] == ["BSC", "ADV", "EXT"]
            assert len({(s["identity"], s["group"], s["track"]) for s in series}) == 1
        rows = list(
            phrase_db.execute(
                "select code,start,end,unit,transform from examples where chart=?", (i,)
            )
        )
        if rows:
            chart = Chart(c)
            for tag, a, b, unit, trans in rows:
                j = bisect_left(chart.ts, a)
                assert chart.ts[j] == a and chart.ts[j + 7] == b
                assert not any(start <= b and end >= a for start, p, end, q in chart.long)
                timing = [quantize(chart.gaps[h], chart.period[h]) for h in range(j, j + 7)]
                assert encode([images(ps) for ps in chart.ps[j : j + 8]], timing) == (
                    codes[tag],
                    unit,
                    trans,
                )
                phrase_count[tag] += 1
        assert db.execute(
            "select sha,slot,family,artist,level from charts where id=?", (i,)
        ).fetchone() == (c["sha"], c["slot"], c["group"], c["artist"], c["level"])
        heads = c["notes"]
        checks["charts"] += 1
        checks["heads"] += len(heads)
        holds = [(a, b, f"{p + 1} → {q + 1}") for a, p, b, q in heads if b]
        checks["holds"] += len(holds)
        assert sorted(holds) == sorted(
            db.execute("select start,end,evidence from hits where tag='hold' and chart=?", (i,))
        )
        counts = Counter(t for t, p, r, q in heads)
        expected = Counter("n" + str(v) if v < 6 else "n6plus" for v in counts.values() if v > 1)
        actual = dict(
            db.execute(
                "select tag,n from tally where tag in ('n2','n3','n4','n5','n6plus') and chart=?",
                (i,),
            )
        )
        assert dict(expected) == actual
        if c["track"] == "tap":
            assert not any(
                TAGS[k]["group"].startswith("长押")
                for (k,) in db.execute("select tag from tally where chart=?", (i,))
            )
    assert phrase_count == {row[0]: int(row[6]) for row in phrase_rows}
    for r in list(csv.reader((d / "handoff_review.csv").open(encoding="utf-8-sig")))[1:]:
        assert db.execute(
            "select count(*) from hits join charts on chart=id where substr(sha,1,12)=? and tag=? and start=? and end=? and evidence like ?",
            (r[5], r[6], r[8], r[9], r[7] + " 号 · %"),
        ).fetchone() == (1,)
    checks["groups"] = len(groups)
    for k, n in checks.items():
        assert s[k] == n
    for table in ("paths", "shapes"):
        for suffix in ("", "_families"):
            rows = list(csv.reader((d / (table + suffix + ".csv")).open(encoding="utf-8-sig")))[1:]
            assert len(rows) == s[table]["canonical" if suffix else "raw"]
            assert sum(int(row[1 if suffix else 2]) for row in rows) == s[table]["instances"]
    ctl = json.loads((d / "controls.json").read_text())
    for k, v in ctl["counts"].items():
        assert v["actual"] == catalog[k]["slots"].get("tap_EXT", [0])[0], k
    counts = Counter()
    for k, a, b in db.execute(
        "select tag,start,end from hits where tag in ('ring8','ring12','relay_swap','release_h')"
    ):
        assert b > a or k == "release_h"
        counts[k] += 1
    print("Verified", dict(checks), dict(counts), s["hits"])


if __name__ == "__main__":
    run()
