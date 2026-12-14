"""Build a self-contained explorer only from the published aggregate tables."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def payload(directory):
    def table(name):
        with (directory / (name + ".csv")).open(encoding="utf-8-sig") as fp:
            return list(csv.reader(fp))[1:]

    def report(name):
        return json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))

    summary = report("summary")
    labels = report("catalog")
    phrases = table("phrases")
    review = [r[0] for r in table("phrase_review")]
    hands = [[r[i] for i in (0, 1, 2, 3, 4, 6, 7, 10, 11, 12, 13)] for r in table("handoff_review")]
    paths = {}
    for key in ("shapes", "paths"):
        raw = {r[0]: [r[1], *map(int, r[2:])] for r in table(key)}
        pooled = {r[0]: list(map(int, r[1:])) for r in table(key + "_families")}
        assert len(raw) == summary[key]["raw"]
        assert len(pooled) == summary[key]["canonical"]
        assert all(r[0] in pooled for r in raw.values())
        paths[key] = [raw, pooled]
    assert len(labels) == summary["tags"]
    assert set(review) <= {row[0] for row in phrases}
    return {
        "summary": summary,
        "labels": labels,
        "controls": report("controls")["counts"],
        "anchors": [r[:7] for r in table("anchors")],
        "phrases": phrases,
        "review": review,
        "hands": hands,
        **paths,
    }


def render():
    raw = payload(ROOT / "results")
    content = json.dumps(raw, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (ROOT / "public_viewer.html").read_text(encoding="utf-8")
    marker = "/*__AGGREGATES__*/null"
    assert template.count(marker) == 1
    return template.replace(marker, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从汇总文件构建独立的公开版手法图鉴")
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "local" / "Jubeat-Atlas.html")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(), encoding="utf-8")
    print(args.output.name, args.output.stat().st_size, "bytes")
