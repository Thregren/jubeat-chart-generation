"""Verify the public aggregate tables without the local corpus, HTML, or databases."""

import csv
import json
from collections import Counter
from statistics import mean

from prepare import ROOT
from taxonomy import TAGS


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text())


def rows(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def run():
    s = read("summary")
    data = read("catalog")
    assert set(data) == set(TAGS) == {r["ID"] for r in rows("catalog")}
    assert s["tags"] == len(data)
    assert s["seen"] == sum(v["windows"] > 0 for v in data.values())
    assert s["charts"] == 3 * (s["sets_hold"] + s["sets_tap"])
    assert s["unique_charts"] <= s["charts"] and not s["same_sha_across_groups"]
    assert s["hits"] == sum(v["windows"] for v in data.values())
    for row in rows("catalog"):
        k = row["ID"]
        v = data[k]
        assert all(v[field] == value for field, value in TAGS[k].items())
        assert row["定义"] == v["rule"] and row["名称"] == v["name"]
        assert v["windows"] >= v["charts"] >= v["sets"] >= v["families"]
        assert v["charts"] >= v["unique_charts"] >= v["families"]
        assert v["windows"] == int(row["窗口"]) == sum(f[0] for f in v["slots"].values())
        assert v["charts"] == int(row["谱面"]) == sum(f[1] for f in v["slots"].values())
        assert v["sets"] == int(row["命中套数"]) and v["unique_charts"] == int(row["不同事件文件"])
        for track, prefix in (("hold", "长押"), ("tap", "普通")):
            for slot in ("BSC", "ADV", "EXT"):
                n = v["slots"].get(track + "_" + slot, [0, 0, 0])[1]
                assert int(row[prefix + slot]) == n <= s["sets_" + track]
    assert (
        data["hold"]["windows"]
        == s["holds"]
        == sum(int(r["次数"]) for r in rows("hold_directions"))
    )
    assert data["hold"]["charts"] == s["sets_hold"] * 3
    assert (
        sum(data[k]["windows"] for k in ["n2", "n3", "n4", "n5", "n6plus"])
        == s["shapes"]["instances"]
    )
    for name in ("shapes", "paths"):
        src = rows(name)
        dst = rows(name + "_families")
        assert len(src) == s[name]["raw"] and len(dst) == s[name]["canonical"]
        groups = Counter()
        for r in src:
            n = int(r["窗口"])
            assert n == sum(int(r[x + "窗口"]) for x in ("BSC", "ADV", "EXT"))
            groups[r["归一形"]] += n
        assert groups == {r["归一形"]: int(r["窗口"]) for r in dst}
        assert sum(groups.values()) == s[name]["instances"]
    levels = Counter()
    for r in rows("level_coverage"):
        levels[r["ID"], r["套型"] + "_" + r["档位"]] += int(r["命中谱数"])
        assert int(r["命中曲族"]) <= int(r["命中文件"]) <= int(r["命中谱数"]) <= int(r["样本谱数"])
    assert levels == {(k, slot): f[1] for k, v in data.items() for slot, f in v["slots"].items()}
    for r in rows("across_slots"):
        assert (
            int(r["至少一处同tick起始"])
            <= int(r["两档均有"])
            <= min(int(r["低档有"]), int(r["高档有"]))
        )
        assert int(r["两档相同起点数"]) <= int(r["低档不同起点数"])
    ctl = read("controls")
    assert ctl["n"] == s["sets_tap"]
    for k, v in ctl["counts"].items():
        assert v["actual"] == data[k]["slots"].get("tap_EXT", [0])[0]
        assert len(v["shuffled"]) == 4 and v["mean"] == mean(v["shuffled"])
    hand = read("handoff")
    cases = rows("handoff_review")
    assert hand["summary"]["holds"] == hand["summary"]["included_holds"] == s["holds"]
    assert sum(r["优先级"] == "1" for r in cases) == hand["summary"]["stable_common_all_penalties"]
    for k in ("swap_path", "swap_option"):
        assert sum(r["ID"] == k for r in cases) == data[k]["windows"] == hand["penalty"]["6"][k]
    ph = read("phrases")
    pats = rows("phrases")
    assert len(pats) == len({r["ID"] for r in pats}) == ph["exported"]
    assert sum(int(r["窗口"]) for r in pats) == ph["exported_windows"]
    assert all(int(r["曲族"]) >= ph["threshold"] for r in pats)
    assert all(
        len(r["八次起音"].split(" → ")) == 8 and len(r["七个相对间隔"].split("·")) == 7
        for r in pats
    )
    assert rows("phrase_review") == [
        r
        for r in pats
        if not r["完整覆盖标签"] and int(r["所选标签覆盖不足六帧的曲族"]) >= ph["threshold"]
    ]
    assert len(rows("phrase_review")) == ph["review_forms"]
    print(
        f"Verified {len(data)} labels, {len(pats)} phrase forms, {len(cases)} hand-off cases and {s['charts']} chart records."
    )


if __name__ == "__main__":
    run()
