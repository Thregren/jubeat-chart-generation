"""Measure movements at their requested time on the actual decoded panels."""

from collections import Counter

from rules import Chart
from v11.motifs import CONTROLLED


def inspect_motifs(p, events):
    """Longer runs can encompass a requested sequence; unrelated hits do not count."""
    ok = Counter()
    miss = Counter()
    for tag in p["phrase_plan"]:
        name = tag["tag"]
        a = tag["start"]
        b = a + CONTROLLED[name][0] - 1
        u, v = p["times"][a], p["times"][b]
        found = any(key == name and start <= u <= v <= end for key, start, end, _ in events)
        (ok if found else miss)[name] += 1
    return ok, miss


def probe(name, tr):
    from v11.pick import load_frozen

    m, rows = load_frozen(name, tr, "fit")
    ok, miss = Counter(), Counter()
    repeats = windows = 0
    for row in rows:
        hits = Chart(row["chart"]).detect()
        a, b = inspect_motifs(row["plan"], hits)
        ok.update(a)
        miss.update(b)
        repeats += row["stats"]["repeated8"]
        windows += row["stats"]["windows8"]
    print(
        name,
        tr,
        "preserved",
        sum(ok.values()),
        "lost",
        sum(miss.values()),
        "repeat8",
        round(repeats / max(1, windows), 4),
        miss,
    )


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        for tr in ["hold", "tap"]:
            probe(name, tr)
