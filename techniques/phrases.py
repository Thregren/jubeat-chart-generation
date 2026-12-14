"""Mine recurring eight-onset layouts with a rhythmic signature. No learned parameters."""

import hashlib
import math
import sqlite3
import struct
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache

from build import charts
from export import csvfile, dump
from geometry import D4
from prepare import LOCAL
from rules import Chart

STEP = (6, 8, 9, 12, 16, 18, 24, 32, 36, 48)  # parts of a 48-unit quarter note
MIN_GROUPS = 5
PACK = struct.Struct(">8H7B")


def quantize(gap, period):
    n = min(STEP, key=lambda v: abs(v * period / 48 - gap))
    target = n * period / 48
    return n if abs(gap - target) <= min(max(2, 0.04 * target), 0.14 * target) else 0


@lru_cache(None)
def images(frame):
    return tuple(sum(1 << tr[p] for p in frame) for tr in D4)


def encode(frames, steps):
    order, transform = min((s, i) for i, s in enumerate(zip(*frames)))
    unit = math.gcd(*steps)
    return PACK.pack(*order, *(k // unit for k in steps)), unit, transform


def describe(data):
    packed = PACK.unpack(data)
    panels = ["+".join(str(i + 1) for i in range(16) if mask >> i & 1) for mask in packed[:8]]
    return " → ".join(panels), "·".join(map(str, packed[8:])), sum("+" in s for s in panels)


def instances(z):
    # No hold begins, ends or remains held in these eight onsets.
    until = -1
    frames = []
    good = 0
    steps = [quantize(g, t) for g, t in zip(z.gaps, z.period)]
    for j, (t, ps) in enumerate(zip(z.ts, z.ps)):
        if len(z.taps[j]) != len(ps):
            until = max(until, max(z.holds.get((t, p), (-1,))[0] for p in ps))
        frames.append(images(ps))
        if t <= until:
            good = 0
            continue
        good += 1
        if good < 8:
            continue
        i = j - 7
        intervals = steps[i:j]
        if 0 in intervals or sum(intervals) > 288:
            continue
        seq = z.ps[i : j + 1]
        if len(set(seq)) < 6 or len(set().union(*seq)) < 6:
            continue
        sig, unit, orientation = encode(frames[i : j + 1], intervals)
        yield sig, z.ts[i], t, unit, orientation


def run():
    tmp = LOCAL / "eight.tmp"
    conn = sqlite3.connect(":memory:")
    conn.execute("pragma temp_store=memory")
    conn.execute(
        "create table raw(sig blob,chart integer,family integer,a integer,b integer,unit integer,orientation integer)"
    )
    families = {}
    timeline = {}
    for idx, c in enumerate(charts(), 1):
        group = families.setdefault(c["group"], len(families))
        z = Chart(c)
        timeline[idx] = array("I", z.ts)
        conn.executemany(
            "insert into raw values(?,?,?,?,?,?,?)",
            ((sig, idx, group, a, b, u, d) for sig, a, b, u, d in instances(z)),
        )
        if idx % 1000 == 0:
            print(idx, flush=True)
    conn.execute("create index raw_sig on raw(sig,family)")
    conn.execute(
        "create table eligible as select sig,count(*) n,count(distinct family) f from raw group by sig"
    )
    summary = dict(
        zip(["instances", "forms"], conn.execute("select sum(n),count(*) from eligible").fetchone())
    )
    freq = Counter({k: n for k, n in conn.execute("select f,count(*) from eligible group by f")})
    summary.update(
        at_least={m: sum(n for k, n in freq.items() if k >= m) for m in (2, 3, 5, 10, 20, 50)}
    )
    summary.update(threshold=MIN_GROUPS)
    lookup = sqlite3.connect((LOCAL / "library.sqlite").as_uri() + "?mode=ro", uri=True)
    ids = {i: (slot, t) for i, slot, t in lookup.execute("select id,slot,family from charts")}
    tags = "two_lines sweep_repeat sweep_reverse sweep_corner point_run pairs_run ring8 lr_alt ud_alt scatter wide_jump chord_rush chord_single triple_rush weave4 weave_chord chord_weave split_chords knight_rush side_rush ring12 all16".split()
    # Count only tag intervals covering the entire phrase, not incidental short subpatterns.
    known = {}
    for tag in tags:
        for i, a, b in lookup.execute("select chart,start,end from hits where tag=?", (tag,)):
            known.setdefault(i, []).append((a, b, tag))
    parts = "three_h three_v three_d four_h four_v four_d embedded parallel opposed double_four weave stair ring8_arc ring12_arc".split()
    evidence = {}
    for tag in parts + tags:
        for i, a, b in lookup.execute("select chart,start,end from hits where tag=?", (tag,)):
            x = bisect_left(timeline[i], a)
            y = bisect_right(timeline[i], b)
            evidence[i] = evidence.get(i, 0) | (((1 << (y - x)) - 1) << x)
    rows = []
    with sqlite3.connect(tmp) as output:
        output.executescript("""
        drop table if exists phrases;
        drop table if exists examples;
        create table phrases(code text primary key, signature blob, groups integer, instances integer);
        create table examples(code text, chart integer, start integer, end integer, unit integer, transform integer);
        """)
        unlabelled = 0
        residual = 0
        for sig, n, f in conn.execute(
            "select sig,n,f from eligible where f>=? order by f desc,n desc,sig", (MIN_GROUPS,)
        ):
            code = "P" + hashlib.sha256(sig).hexdigest()[:10].upper()
            layout, pattern, multi = describe(sig)
            values = conn.execute(
                "select chart,a,b,unit,orientation from raw where sig=? order by chart,a", (sig,)
            ).fetchall()
            output.execute("insert into phrases values(?,?,?,?)", (code, sig, f, n))
            output.executemany(
                "insert into examples values(?,?,?,?,?,?)", ((code, *v) for v in values)
            )
            spans = Counter()
            uncovered = 0
            open_groups = set()
            for i, a, b, _, _ in values:
                labels = {k for x, y, k in known.get(i, []) if x <= a and y >= b}
                spans.update(labels)
                uncovered += not labels
                start = bisect_left(timeline[i], a)
                if ((evidence.get(i, 0) >> start) & 255).bit_count() < 6:
                    open_groups.add(ids[i][1])
            unlabelled += uncovered == n
            residual += len(open_groups) >= MIN_GROUPS
            slots = Counter(ids[i][0] for i, a, b, u, d in values)
            rows.append(
                [
                    code,
                    layout,
                    pattern,
                    multi,
                    f,
                    len({v[0] for v in values}),
                    n,
                    *[slots[k] for k in ("BSC", "ADV", "EXT")],
                    uncovered,
                    len(open_groups),
                    " ".join(k for k, count in sorted(spans.items(), key=lambda z: (-z[1], z[0]))),
                ]
            )
        output.execute("create index by_code on examples(code,chart,start)")
        output.execute("create index by_chart on examples(chart,start)")
    output.close()
    tmp.replace(LOCAL / "eight.sqlite")
    summary.update(
        exported=len(rows),
        exported_windows=sum(r[6] for r in rows),
        without_anchor=unlabelled,
        anchor_tags=tags,
        subpatterns=parts,
        open_groups_at_least_threshold=residual,
        with_chords=sum(r[3] > 0 for r in rows),
        uneven=sum(r[2] != "1·1·1·1·1·1·1" for r in rows),
    )
    columns = [
        "ID",
        "八次起音",
        "七个相对间隔",
        "同押帧数",
        "曲族",
        "谱面",
        "窗口",
        "BSC窗口",
        "ADV窗口",
        "EXT窗口",
        "无所选长标签覆盖的窗口",
        "所选标签覆盖不足六帧的曲族",
        "完整覆盖标签",
    ]
    pending = [r for r in rows if r[-2] >= MIN_GROUPS and not r[-1]]
    summary["review_forms"] = len(pending)
    csvfile("phrases.csv", columns, rows)
    csvfile("phrase_review.csv", columns, pending)
    dump("phrases.json", summary)
    print(summary)


if __name__ == "__main__":
    run()
