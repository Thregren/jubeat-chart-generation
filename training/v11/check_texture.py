"""Compare candidate accompaniment policies using the fitting-family probe."""

import sys
from collections import Counter

from core import SLOTS, charts, save

from assessment import compare_schedule
from evaluate_route import distance, metrics, reduce_metrics
from profiles import profile
from v11 import ROOT
from v11.pick import load_frozen
from v11.quality import mean_dict


def inspect(name, tr, cc):
    info, rows = load_frozen(name, tr, "fit")
    values = []
    refs = []
    report = {}
    for r in rows:
        p = r["plan"]
        c = cc[p["id"]]
        if c["val"]:
            raise ValueError("fit records only")
        current = compare_schedule(c, p)
        delta = r["estimated"] - p["level"]
        prior = profile(tr, p["slot"], p["level"])
        rate = r["stats"]["heads"] / (p["end"] / 300)
        values.append(
            dict(
                error=abs(delta),
                signed=delta,
                head_error=abs(rate - prior["rates"][1]),
                heads=current["heads"],
                relative=abs(current["heads"] / current["reference_heads"] - 1),
                count_match=current["count_match"],
                reach=r["checks"]["reach"],
            )
        )
        refs.append(dict(slot=p["slot"], stats=metrics(c, set())))
    gap = distance(
        reduce_metrics([dict(slot=r["plan"]["slot"], stats=r["stats"]) for r in rows]),
        reduce_metrics(refs),
    )
    for i, slot in enumerate(SLOTS):
        report[slot] = mean_dict(values[i::3])
    report["all"] = mean_dict(values)
    report["gap"] = gap
    report["choices"] = dict(Counter(r["plan"]["candidate"] for r in rows))
    print(
        name,
        tr,
        {k: round(v, 4) for k, v in report["all"].items()},
        round(gap, 4),
        {s: round(report[s]["error"], 4) for s in SLOTS},
        report["choices"],
    )
    save(ROOT / "tests" / name / tr / "texture.json", report)


if __name__ == "__main__":
    fit = {c["id"]: c for c in charts() if not c["val"]}
    for tr in ("hold", "tap"):
        for name in sys.argv[1:]:
            inspect(name, tr, fit)
