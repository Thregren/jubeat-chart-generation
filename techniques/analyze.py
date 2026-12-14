"""Read a single arcade .events.json. Does not access the corpus or fit any model."""

import argparse
import csv
import hashlib
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from prepare import ROOT, decode
from rules import Chart
from taxonomy import TAGS


def phrase_matches(z):
    """Match mined phrases using the aggregate CSV, with no local cache required."""
    from phrases import describe, instances

    with (ROOT / "results" / "phrases.csv").open(encoding="utf-8-sig") as f:
        library = {r["ID"]: r for r in csv.DictReader(f)}
    result = []
    for sig, a, b, u, d in instances(z):
        label = "P" + hashlib.sha256(sig).hexdigest()[:10].upper()
        if label not in library:
            continue
        row = library[label]
        if describe(sig)[:2] != (row["八次起音"], row["七个相对间隔"]):
            continue
        result.append(
            dict(
                id=label,
                start_tick=a,
                end_tick=b,
                start_s=round(a / 300, 4),
                end_s=round(b / 300, 4),
                unit_48=u,
                d4=d,
                reference_families=int(row["曲族"]),
            )
        )
    return result


def analyze(raw, only=None, include_phrases=False):
    c = decode(json.loads(raw))
    z = Chart(c)
    counts = Counter()
    windows = []
    for k, a, b, ev in z.detect():
        if only and k not in only:
            continue
        counts[k] += 1
        windows.append(
            dict(
                tag=k,
                name=TAGS[k]["name"],
                evidence_type=TAGS[k]["grade"],
                start_tick=a,
                end_tick=b,
                start_s=round(a / 300, 4),
                end_s=round(b / 300, 4),
                measure_index=bisect_right(c["bars"], a) or None,
                detail=ev,
            )
        )
    result = dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        track=c["track"],
        tick_hz=300,
        heads=len(c["notes"]),
        holds=len(z.long),
        counts=dict(counts.most_common()),
        windows=windows,
    )
    if include_phrases:
        result["phrases"] = phrase_matches(z)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="识别 300 Hz 街机事件谱中的手法，输出 JSON")
    p.add_argument("chart", type=Path)
    p.add_argument("--tag", action="append", choices=list(TAGS))
    p.add_argument("--phrases", action="store_true", help="额外输出匹配到的跨曲八起音句式")
    p.add_argument("-o", "--output", type=Path)
    args = p.parse_args()
    try:
        if args.output and args.output.exists():
            p.error("请使用尚未存在的输出文件，避免覆盖源文件。")
        result = analyze(args.chart.read_bytes(), args.tag, args.phrases)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as f:
                f.write(text + "\n")
        else:
            print(text)
    except (OSError, KeyError, TypeError, ValueError) as e:
        p.error(str(e))
