"""Read the verified train-only cache, index exact intervals and observed shapes locally."""

import gzip
import json
import sqlite3
import time
from collections import Counter
from functools import lru_cache

from geometry import D4, code, family
from prepare import LOCAL
from rules import Chart, even


@lru_cache(None)
def path_key(seq):
    def encode(seq):
        x = min(p % 4 for p in seq)
        y = min(p // 4 for p in seq)
        return tuple(p - x - 4 * y for p in seq)

    return code(min(encode([tr[v] for v in seq]) for tr in D4))


def charts():
    with gzip.open(LOCAL / "charts.jsonl.gz", "rt") as f:
        for line in f:
            yield json.loads(line)


SCHEMA = """
CREATE TABLE charts(id INTEGER PRIMARY KEY, song TEXT, slot TEXT, level TEXT, track TEXT, family TEXT, sha TEXT, heads INTEGER, holds INTEGER, last INTEGER, artist TEXT, identity TEXT, version TEXT);
CREATE TABLE hits(chart INTEGER, tag TEXT, start INTEGER, end INTEGER, evidence TEXT);
CREATE TABLE shapes(chart INTEGER, tick INTEGER, size INTEGER, panels TEXT, canonical TEXT, roles TEXT);
CREATE TABLE paths(chart INTEGER, tick INTEGER, end INTEGER, panels TEXT, canonical TEXT, division TEXT);
CREATE TABLE tally(chart INTEGER, tag TEXT, n INTEGER, PRIMARY KEY(chart,tag)) WITHOUT ROWID;
"""


def store(db, num, c):
    chart = Chart(c)
    events = chart.detect()
    db.execute(
        "insert into charts values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            num,
            c["name"],
            c["slot"],
            c["level"],
            c["track"],
            c["group"],
            c["sha"],
            len(c["notes"]),
            len(chart.long),
            max(max(t, r) for t, p, r, q in c["notes"]),
            c["artist"],
            c["identity"],
            c["version"],
        ),
    )
    db.executemany("insert into hits values(?,?,?,?,?)", ((num, *e) for e in events))
    db.executemany(
        "insert into tally values(?,?,?)",
        ((num, k, n) for k, n in Counter(e[0] for e in events).items()),
    )
    seq = []
    layouts = []
    for i, (t, ps) in enumerate(zip(chart.ts, chart.ps)):
        if len(ps) >= 2:
            layouts.append(
                (
                    num,
                    t,
                    len(ps),
                    code(ps),
                    code(family(ps)),
                    "".join("H" if (t, p) in chart.holds else "T" for p in ps),
                )
            )
        if i < 3:
            continue
        v = tuple(chart.single[i - 3 : i + 1])
        g = chart.gaps[i - 3 : i]
        if min(v) >= 0 and max(g) <= 90 and even(g):
            ratio = g[1] / chart.period[i - 3]
            div = min((4, 6, 8, 12, 16, 24, 32), key=lambda z: abs(4 / z - ratio))
            seq.append(
                (
                    num,
                    chart.ts[i - 3],
                    t,
                    code(v),
                    path_key(v),
                    str(div) if abs(4 / div - ratio) < 0.025 else "other",
                )
            )
    db.executemany("insert into shapes values(?,?,?,?,?,?)", layouts)
    db.executemany("insert into paths values(?,?,?,?,?,?)", seq)


def build():
    started = time.monotonic()
    tmp = LOCAL / "index.tmp"
    with sqlite3.connect(":memory:") as db:
        db.execute("PRAGMA temp_store=memory")
        db.executescript(SCHEMA)
        for i, c in enumerate(charts(), 1):
            store(db, i, c)
            if i % 500 == 0:
                print(i, round(time.monotonic() - started, 1), flush=True)
        db.executescript("""
        CREATE INDEX by_tag ON hits(tag,chart,start);
        CREATE INDEX by_song ON hits(chart,start);
        CREATE INDEX by_shape ON shapes(canonical);
        CREATE INDEX by_path ON paths(canonical);
        CREATE INDEX by_title ON charts(song,slot);
        """)
        with sqlite3.connect(tmp) as dest:
            db.backup(dest)
        dest.close()
        print("elapsed", round(time.monotonic() - started, 1))
    tmp.replace(LOCAL / "library.sqlite")


if __name__ == "__main__":
    build()
