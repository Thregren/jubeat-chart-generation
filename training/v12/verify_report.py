"""Check the published aggregate tables using the Python standard library."""

import csv
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "v12"
SLOTS = ("BSC", "ADV", "EXT")


def check(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_study(study):
    """Check recomposition across bands, including medians and technique incidence."""
    count = study["overall"]["charts"]
    check(count > 0 and set(study["slots"]) == set(SLOTS), "missing slots")
    check(study["seed"] >= 0 and 1 <= study["candidates"] <= 8, "generation options")
    metrics = study["within_grade_gap"]
    groups = study["bands"]
    check(all(k.split()[0] in SLOTS for k in groups), "invalid grade band")
    check(sum(row["charts"] for row in groups.values()) == count, "missing band")
    for slot, total in [*study["slots"].items(), ("all", study["overall"])]:
        parts = [r for k, r in groups.items() if slot == "all" or k.startswith(slot + " ")]
        size = sum(r["charts"] for r in parts)
        check(0 < size == total["charts"], "incorrect chart count")
        check(slot == "all" or size * 3 == count, "incomplete suites")
        for name in ("generated", "official"):
            for row in [total, *parts]:
                n = row["charts"]
                summary = row[name]
                check(n > 0 and summary["mean"].keys() == metrics.keys(), "metrics")
                for k, value in summary["mean"].items():
                    check(math.isfinite(value) and value >= 0, k)
                    check(abs(value * n - round(value * n)) <= 0.0000051 * n, k)
                check(1 <= summary["mean"]["groups"] <= summary["mean"]["holds"], "long heads")
                check(summary["mean"]["rapid_same_hand"] <= summary["mean"]["same_hand"], "rapid")
                check(summary["mean"]["linked_doubles"] <= summary["mean"]["chord_during"], "double")
                for k in ("same_hand", "same_side", "chord_during", "both_sides"):
                    check(summary["mean"][k] <= summary["mean"]["during"], k)
                for k, value in summary["median"].items():
                    check(0 <= value <= 2 * summary["mean"][k] + 0.00002, k)
                for k, value in summary["present"].items():
                    events = round(summary["mean"][k] * n)
                    check(0 <= value <= min(events, n) and bool(value) == bool(events), k)
            for k in metrics:
                aggregate = sum(round(p[name]["mean"][k] * p["charts"]) for p in parts)
                check(round(total[name]["mean"][k] * size) == aggregate, "inconsistent " + k)
            for k, v in total[name]["present"].items():
                check(sum(p[name]["present"][k] for p in parts) == v, "inconsistent incidence")
    for k, gap in metrics.items():
        bound = sum(
            abs(row["generated"]["mean"][k] - row["official"]["mean"][k]) * row["charts"]
            for row in groups.values()
        )
        check(math.isfinite(gap) and gap + 0.00002 >= bound / count, "impossible gap for " + k)


def grade_csv(previous, current):
    """One line per band and statistic. Empty fields denote unreported quantiles or counts."""
    target = io.StringIO()
    writer = csv.writer(target, lineterminator="\n")
    names = ("previous", "generated", "official")
    modes = ("mean", "median", "present")
    writer.writerow(["slot", "grade", "charts", "metric", *(n + "_" + m for m in modes for n in names)])
    for grade, row in current["bands"].items():
        before = previous["bands"][grade]
        check(before["official"] == row["official"] and before["charts"] == row["charts"], grade)
        triples = (before["generated"], row["generated"], row["official"])
        for k in current["within_grade_gap"]:
            values = [item[mode].get(k, "") for mode in modes for item in triples]
            writer.writerow([*grade.split(), row["charts"], k, *values])
    return target.getvalue()


def verify(root=ROOT):
    previous = read(root / "v1.2.0/baseline.json")
    check(previous["version"] == "v1.2-dev.2", "missing development baseline")
    check_study(previous)
    for folder in sorted(root.glob("v1.2.*"), key=lambda p: int(p.suffix[1:])):
        current = read(folder / "study.json")
        check(current["version"] == folder.name, "version mismatch")
        check_study(current)
        for key in ("seed", "candidates"):
            check(current[key] == previous[key], "incompatible comparisons")
        check(current["bands"].keys() == previous["bands"].keys(), "incompatible grades")
        check(
            current["overall"]["charts"] == 144
            and current["slots"]
            and current["overall"]["official"] == previous["overall"]["official"],
            "changed reference",
        )
        check(
            (folder / "grades.csv").read_text(encoding="utf-8") == grade_csv(previous, current),
            "grade export",
        )
        check(
            folder.name in (folder / "report.md").read_text(encoding="utf-8"), "missing report version"
        )
        if (folder / "benchmark.json").exists():
            bench = read(folder / "benchmark.json")
            check(bench["version"] == folder.name, "benchmark mismatch")
            for track, total in (("tap", 531), ("hold", 144)):
                item = bench["results"][track]
                check(
                    item["generated"]["all"]["charts"] == item["official"]["all"]["charts"] == total,
                    "benchmark count",
                )
                check(
                    0 < item["below_8_charts"] <= total and item["below_8_large_chords"] == 0,
                    "chord limits",
                )
        print(
            folder.name,
            current["overall"]["charts"],
            "charts,",
            len(current["bands"]),
            "grade bands verified",
        )
        previous = current


if __name__ == "__main__":
    verify()
