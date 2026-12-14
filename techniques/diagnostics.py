"""Panel re-use intervals and sensitivity of the two-hand allocation comparison."""

from collections import Counter
from statistics import median

from build import charts
from context_rules import reuse_summary
from export import csvfile, dump
from handoff import compare, phrases
from rules import Chart


def run():
    rows = []
    by_group = reuse_summary(charts())
    all_gaps = [x for v in by_group.values() for x in v]
    for (track, slot), ds in sorted(by_group.items()) + [(("all", "all"), all_gaps)]:
        ds.sort()
        rows.append(
            [
                track,
                slot,
                len(ds),
                ds[0],
                sum(x <= 300 for x in ds),
                ds[(len(ds) - 1) // 100],
                median(ds),
            ]
        )
    csvfile(
        "panel_reuse.csv",
        [
            "套型",
            "档位",
            "同格相邻起按对数",
            "最短间隔tick",
            "不超过300tick",
            "P01 tick",
            "P50 tick",
        ],
        rows,
    )
    costs = (3, 6, 9)
    summary = Counter()
    alternatives = {v: Counter() for v in costs}
    common = {v: set() for v in costs}
    possible = {v: set() for v in costs}
    meta = {}
    for idx, c in enumerate(charts()):
        if c["track"] != "hold":
            continue
        z = Chart(c)
        meta[idx] = [c["name"], c["artist"], c["slot"], c["level"], c["sha"][:12]]
        summary["charts"] += 1
        summary["holds"] += len(z.long)
        for seq in phrases(z):
            summary["phrases"] += 1
            size = len(set(x for _, _, owner in seq for x in owner.values()))
            summary["included_holds"] += size
            for penalty in costs:
                tight = compare(seq, 5, penalty)
                broad = compare(seq, 8, penalty)
                counts = alternatives[penalty]
                if not tight or not broad:
                    counts["skipped_phrases"] += 1
                    counts["skipped_holds"] += size
                    continue
                counts["comparable_phrases"] += 1
                counts["comparable_holds"] += size
                if tight[0] <= tight[1] or broad[0] <= broad[1]:
                    continue
                counts["improved_phrases"] += 1
                for node in tight[2] & broad[2]:
                    common[penalty].add((idx, node))
                for node in tight[3] & broad[3]:
                    possible[penalty].add((idx, node))
    for p in costs:
        alternatives[p].update(
            swap_path=len(common[p]),
            swap_option=len(possible[p] - common[p]),
            union=len(possible[p]),
        )
    summary["stable_common_all_penalties"] = len(set.intersection(*common.values()))
    summary["stable_possible_all_penalties"] = len(set.intersection(*possible.values()))
    review = []
    for item in sorted(possible[6]):
        idx, (a, p, b) = item
        grade = (
            1
            if all(item in c for c in common.values())
            else 2
            if all(item in c for c in possible.values())
            else 3
        )
        tag = "swap_path" if item in common[6] else "swap_option"
        choices = [
            "一致" if item in common[k] else "可选" if item in possible[k] else "未入选"
            for k in costs
        ]
        review.append([grade, *meta[idx], tag, p + 1, a, b, round(a / 300, 3), *choices])
    csvfile(
        "handoff_review.csv",
        [
            "优先级",
            "曲名",
            "艺人",
            "档位",
            "等级",
            "SHA256前缀",
            "ID",
            "持有格",
            "开始tick",
            "结束tick",
            "开始秒",
            "代价3",
            "代价6",
            "代价9",
        ],
        sorted(review),
    )
    result = dict(summary=summary, penalty=alternatives)
    dump("handoff.json", result)
    print(result)


if __name__ == "__main__":
    run()
