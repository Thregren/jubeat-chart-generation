"""Recompute only aggregates for a paired local report. No chart identifiers are exported."""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from core import SEED, SLOTS, TAGS, charts, save, sha

from routing import plan_from_chart
from v11 import ROOT
from v11.accents import EXPLICIT
from v11.cadence import shared
from v11.check_contacts import archive
from v11.generate import CONTROLS
from v11.hold_moves import LONG_CONTROLS
from v11.motifs import BANK
from v11.pick import data_path, load_frozen, verify_layout
from v11.quality import mean_dict

VERSIONS = ("reference", "v1", "v11")


def clustered_gap(diagnostics, scores, draws=2000):
    # One row per song family, resampling all three slots together. The
    # reference frequency is recomputed in every draw using the same families.
    groups = sorted({r["family"] for r in diagnostics["reference"]})
    a = np.zeros((len(groups), 3, 3, 9), float)
    for v, name in enumerate(VERSIONS):
        for r in diagnostics[name]:
            i = groups.index(r["family"])
            s = SLOTS.index(r["slot"])
            a[i, v, s] = [r["stats"][key] for key in ("events", *TAGS)]
    if not np.all(a[..., 0] > 0) or len(groups) * 3 != scores["charts"]:
        raise ValueError("unmatched family or difficulty")

    def measure(w):
        tally = (w @ a.reshape(len(groups), -1)).reshape(len(w), 3, 3, 9)
        rates = np.round(1000 * tally[:, :, :, 1:] / tally[:, :, :, :1], 4)
        return np.abs(np.log((rates[:, 1:] + 0.1) / (rates[:, :1] + 0.1))).mean(axis=(2, 3))

    direct = measure(np.ones((1, len(groups))))[0]
    np.testing.assert_allclose(direct, [scores[v]["gap"] for v in VERSIONS[1:]], atol=0.00001)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=draws)
    old, new = measure(weights).T
    return dict(
        groups=len(groups),
        draws=draws,
        relative_drop=float(1 - direct[1] / direct[0]),
        delta=float(direct[1] - direct[0]),
        ci95=np.quantile(new - old, [0.025, 0.975]).tolist(),
    )


def compare_holds(sources):
    result = {}
    for version, items in sources.items():
        by = defaultdict(dict)
        for c in items:
            p = plan_from_chart(c)
            by[(c["id"] - 1) // 3][p["slot"]] = p
        if len(by) * 3 != len(items):
            raise ValueError("unequal hold suites")
        result[version] = mean_dict([shared([cells[k] for k in SLOTS]) for cells in by.values()])
    return result


def rates(folder, tr, writer):
    with (folder / "techniques.csv").open(encoding="utf-8-sig", newline="") as f:
        entries = list(csv.DictReader(f))
    if len({(r["key"], r["slot"]) for r in entries}) != 800:
        raise ValueError("incomplete technique audit")
    by = defaultdict(list)
    for r in entries:
        key = r["key"]
        if key in LONG_CONTROLS:
            mode = "仅长押" if tr == "hold" else "不适用"
        elif key in EXPLICIT:
            mode = "可指定（额外图形与扫键）"
        else:
            mode = "可指定" if key in BANK else "仅检测"
        z = [
            ("长押" if tr == "hold" else "普通"),
            r["slot"] if r["slot"] != "all" else "全部",
            key,
            r["label"],
            r["grade"],
            mode,
        ]
        for v in VERSIONS:
            z.extend([int(r[v + "_hits"]), int(r[v + "_charts"]), round(float(r[v + "_rate"]), 6)])
            if r["slot"] == "all" and int(r[v + "_charts"]) > 0:
                by[v].append(key)
        writer.writerow(z)
    for v in VERSIONS:
        by[v] = set(by[v])
    return by


def main(name):
    report = dict(experiment=name, seed=SEED, scope="v1 internal development only")
    all_families = set()
    sets = {v: set() for v in VERSIONS}
    csv_path = ROOT / "手法对照.csv"
    sample = [c for c in charts() if c["val"] and c["track"] == "hold"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "谱面类型",
                "难度",
                "标识",
                "名称",
                "证据层级",
                "指定方式",
                *[
                    k + u
                    for k in ("官方", "v1", "v1.1")
                    for u in ("次数", "出现谱数", "每千起音次数（逐谱平均）")
                ],
            ]
        )
        for tr in ("tap", "hold"):
            folder = data_path(name, tr)
            frozen, selected = load_frozen(name, tr)
            metrics = json.loads((folder / "scores.json").read_bytes())
            rows = json.loads((folder / "diagnostics.json").read_bytes())
            if frozen["sha256"] != metrics["selection_sha"] or frozen["candidates"] != 3 * len(
                selected
            ):
                raise ValueError("changed selection")
            if tr == "hold":
                sources = dict(
                    reference=sample,
                    v1=archive("hold"),
                    v11=[dict(r["chart"], id=r["plan"]["id"]) for r in selected],
                )
                if any(
                    sorted(c["id"] for c in x) != sorted(c["id"] for c in sample)
                    for x in sources.values()
                ):
                    raise ValueError("wrong hold IDs")
                report["hold_sharing"] = compare_holds(sources)
            for r in selected:
                verify_layout(r["plan"], r["chart"])
                if any(r["checks"].get(k, 0) for k in ("unresolved", "tip_blocked", "equal_release")):
                    raise ValueError("static conflicts")
            details = rates(folder, tr, w)
            for v in VERSIONS:
                sets[v].update(details[v])
            all_families.update(r["family"] for r in rows["reference"])
            report[tr] = dict(
                metrics=metrics,
                gap_bootstrap=clustered_gap(rows, metrics),
                candidates=frozen["candidates"],
                minimum_holds=min(r["stats"]["holds"] for r in selected),
                maximum_holds=max(r["stats"]["holds"] for r in selected),
                present={v: len(details[v]) for v in VERSIONS},
            )
    report.update(
        families=len(all_families),
        presence={v: len(sets[v]) for v in VERSIONS},
        shared={v: len(sets[v] & sets["reference"]) for v in VERSIONS},
        missing=sorted(sets["reference"] - sets["v11"]),
        controlled=len(CONTROLS),
        csv_sha256=sha(csv_path.read_bytes()),
    )
    save(ROOT / "汇总指标.json", report)
    for k in ("families", "presence", "shared", "missing", "hold_sharing"):
        print(k, report[k])
    for k in ("tap", "hold"):
        print(k, report[k]["gap_bootstrap"], report[k]["minimum_holds"], report[k]["maximum_holds"])


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("name", nargs="?", default="v11c")
    main(arg.parse_args().name)
