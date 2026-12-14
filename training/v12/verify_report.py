"""Check the published aggregate tables using the Python standard library."""

import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "v12"
SLOTS = ("BSC", "ADV", "EXT")


def check(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_distances(rows, reference, totals, gaps):
    """Validate grade errors in a full study or a compact repeat."""
    check(rows.keys() == reference.keys(), "different grade bands")
    count = sum(row["charts"] for row in reference.values())
    summed = dict.fromkeys(gaps, 0)
    errors = dict.fromkeys(gaps, 0)
    for name, row in rows.items():
        source = reference[name]
        n = source["charts"]
        official = source["official"]["mean"]
        check(
            all(key in row and row[key].keys() == gaps.keys() for key in ("mean", "gap", "paired_mae")),
            "missing grade error metrics",
        )
        for k, avg in row["mean"].items():
            gap, paired = row["gap"][k], row["paired_mae"][k]
            for value in (avg, gap, paired):
                check(
                    type(value) in (int, float)
                    and math.isfinite(value)
                    and value >= 0
                    and abs(value * n - round(value * n)) <= 0.0000051 * n,
                    "invalid grade value",
                )
            # All three sums are integers. The optimal one-dimensional
            # matching is at least as good as keeping the musical pairs.
            a, b = round(avg * n), round(official[k] * n)
            d, e = round(gap * n), round(paired * n)
            check(abs(a - b) <= d <= e <= a + b, "inconsistent grade errors")
            check((a - b - d) % 2 == (a - b - e) % 2 == 0, "invalid absolute differences")
            check(n != 1 or d == e == abs(a - b), "unpaired singleton")
            summed[k] += a
            errors[k] += d
    for k in gaps:
        check(round(totals[k] * count) == summed[k], "incorrect grade total")
        check(round(errors[k] / count, 5) == gaps[k], "incorrect weighted grade gap")


def distances(study):
    compact = {}
    for band, row in study["bands"].items():
        check("gap" in row and "paired_mae" in row, "missing grade errors")
        compact[band] = dict(
            mean=row["generated"]["mean"], gap=row["gap"], paired_mae=row["paired_mae"]
        )
    return compact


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
    if any("gap" in row or "paired_mae" in row for row in groups.values()):
        check_distances(distances(study), groups, study["overall"]["generated"]["mean"], metrics)


def grade_csv(previous, current):
    """One line per band and statistic. Empty fields denote unreported quantiles or counts."""
    target = io.StringIO()
    writer = csv.writer(target, lineterminator="\n")
    names = ("previous", "generated", "official")
    modes = ("mean", "median", "present")
    detailed = "gap" in next(iter(current["bands"].values()))
    errors = ("gap", "paired_mae") if detailed else ()
    columns = [n + "_" + m for m in modes for n in names]
    columns += [n + "_" + m for m in errors for n in names[:2]]
    writer.writerow(["slot", "grade", "charts", "metric", *columns])
    for grade, row in current["bands"].items():
        before = previous["bands"][grade]
        check(before["official"] == row["official"] and before["charts"] == row["charts"], grade)
        triples = (before["generated"], row["generated"], row["official"])
        for k in current["within_grade_gap"]:
            values = [item[mode].get(k, "") for mode in modes for item in triples]
            values += [item.get(field, {}).get(k, "") for field in errors for item in (before, row)]
            writer.writerow([*grade.split(), row["charts"], k, *values])
    return target.getvalue()


def check_figures(study, figures):
    """Recompose independent gesture counts and compare with the grade study."""
    for k in ("version", "seed", "candidates"):
        check(study[k] == figures[k], "incompatible figure comparison")
    for side in ("generated", "official", "fitting"):
        data = figures[side]
        overall = data["all"]
        check(set(data) == {*SLOTS, "all"}, "incomplete gesture slots")
        for k, count in overall.items():
            check(sum(data[s][k] for s in SLOTS) == count, "inconsistent figure total " + k)
        for slot, row in data.items():
            check(all(type(v) is int and v >= 0 for v in row.values()), "invalid count")
            check(
                row["charts"] == (169 if side == "fitting" else 48) * (3 if slot == "all" else 1),
                "missing gesture samples",
            )
            for key in ("hold_alternate", "hold_line"):
                for suffix in ("_regular", "_continued", "_uniform"):
                    check(row[key + suffix] <= row[key], "invalid group count")
                check(
                    row[key + "_continued"] <= row[key] - row[key + "_charts"], "invalid continuation"
                )
            for subset, total in (
                ("two_sides_work", "two_sides"),
                ("two_sides_short", "two_sides"),
                ("horizontal_parallel", "horizontal_pair"),
                ("corner_opposite", "corner_pair"),
                ("nested", "overlap"),
                ("near_tip", "tip_reuse"),
            ):
                check(row[subset] <= row[total], "impossible count " + subset)
            if side == "generated":
                check(row["tip_blocked"] == 0, "blocked generated arrow")
            if "solo" in row:
                for kind in ("solo", "hold_alternate", "hold_line"):
                    total = row[kind]
                    covered = row[kind + "_charts"]
                    six = row[kind + "_six"]
                    check(
                        six <= covered <= min(row["charts"], row["solo_charts"], total)
                        and covered + 5 * six <= total <= row["solo"]
                        and (six > 0 or total <= 5 * covered)
                        and row[kind + "_continued"] <= total - covered
                        and row[kind + "_regular"] <= total,
                        "inconsistent solo sustain windows",
                    )
                    for suffix in ("_half", "_tied", "_intervening", "_mixed"):
                        check(
                            row[kind + suffix] <= min(total, row["solo" + suffix]),
                            "impossible subset of solo sustain windows",
                        )
            if "staggered" in row:
                check(
                    row["shared_cutoff_exact"] <= row["shared_cutoff"] <= row["staggered"]
                    and max(row["two_sides"], row["staggered_inside"]) <= row["staggered"],
                    "staggered hold counts",
                )
            if "linked_doubles" in row:
                pairs = row["linked_doubles"]
                runs = row["double_runs"]
                check(
                    row["linked_charts"] <= min(row["charts"], runs)
                    and bool(row["linked_charts"]) == bool(runs) == bool(pairs)
                    and row["double_runs_regular"] <= row["double_runs_three"] <= runs
                    and row["double_runs_three"] <= pairs - runs
                    and pairs + runs <= row["pure_doubles"]
                    and row["linked_free"] + row["linked_both_work"] <= pairs
                    and max(
                        row["linked_opposite"],
                        row["linked_compact"],
                        row["linked_uniform"],
                        row["linked_two_holds"],
                    )
                    <= pairs,
                    "inconsistent accompaniment figures",
                )
            if side == "fitting":
                continue
            summary = (study["overall"] if slot == "all" else study["slots"][slot])[side]
            if "linked_doubles" in row:
                check(
                    row["linked_doubles"] == round(summary["mean"]["linked_doubles"] * row["charts"])
                    and row["pure_doubles"] <= round(summary["mean"]["chord_during"] * row["charts"]),
                    "different linked chord counts",
                )
            for key in (
                "hold_alternate",
                "hold_line",
                "relay",
                "two_sides",
                "arrow_parallel",
                "arrow_opposite",
            ):
                check(row[key] == round(summary["mean"][key] * row["charts"]), "different hits " + key)
                check(row[key + "_charts"] == summary["present"][key], "different coverage " + key)


def check_composition(study, data):
    """Verify that paired errors and rank summaries use the same development charts."""
    for key in ("version", "seed", "candidates"):
        check(data[key] == study[key], "incompatible composition data")
    check(data["quantiles"] == [10, 25, 50, 75, 90], "unexpected percentiles")
    sections = data["by_slot"]
    check(set(sections) == {*SLOTS, "all"}, "composition slots")
    total_fields = sections["all"].keys()
    for slot, values in sections.items():
        bands = [
            row for name, row in study["bands"].items() if slot == "all" or name.startswith(slot + " ")
        ]
        check(values.keys() == total_fields, "incomplete paired metrics")
        check(("activity" in values) == ("during_rank" in values), "incomplete accompaniment data")
        ref = study["overall"] if slot == "all" else study["slots"][slot]
        n = ref["charts"]
        check(values["charts"] == n, "paired chart count")
        rho = values["group_rank"]
        check(rho is None or -1 <= rho <= 1, "invalid rank")
        if "activity" in total_fields:
            rho = values["during_rank"]
            check(rho is None or -1 <= rho <= 1, "invalid accompaniment rank")
            activity = values["activity"]
            check(
                set(activity) == {"both_quiet", "both_active", "generated_only", "official_only"}
                and all(type(v) is int and v >= 0 for v in activity.values())
                and sum(activity.values()) == n
                and activity["both_quiet"] + activity["official_only"]
                == values["generated"]["during"]["zero"]
                and activity["both_quiet"] + activity["generated_only"]
                == values["official"]["during"]["zero"],
                "inconsistent accompaniment table",
            )
            if slot == "all":
                for key, value in activity.items():
                    check(
                        value == sum(sections[s]["activity"][key] for s in SLOTS),
                        "inconsistent accompaniment total",
                    )
        counts = []
        for side in ("generated", "official"):
            row = ref[side]
            counts.append(round(row["mean"]["groups"] * n))
            check(values[side].keys() == values["mae"].keys(), "incomplete error data")
            for key, metric in values[side].items():
                q = metric["percentiles"]
                check(
                    len(q) == 5
                    and q == sorted(q)
                    and all(math.isfinite(v) and v >= 0 for v in q)
                    and 0 <= metric["zero"] <= n,
                    "invalid distribution for " + key,
                )
                if key in row["median"]:
                    check(q[2] == row["median"][key], "median mismatch")
                if key in row["present"]:
                    check(metric["zero"] + row["present"][key] == n, "presence mismatch")
        timing = values["timing"]
        check(
            0 <= timing["interval_f1"] <= timing["onset_f1"] <= 1
            and 0 <= timing["matching_end"] <= timing["matched"] <= min(counts)
            and 0 <= timing["matching_width"] <= timing["matched"],
            "inconsistent onset and release counts",
        )
        for key, value in values["mae"].items():
            check(math.isfinite(value) and value >= 0, "invalid song-level error")
            if "paired_mae" in bands[0]:
                total_error = sum(round(b["paired_mae"][key] * b["charts"]) for b in bands)
                check(round(total_error / n, 5) == value, "incorrect grade pairing " + key)
            if slot == "all":
                check(value + 0.00002 >= study["within_grade_gap"][key], "invalid paired gap")
    total = sections["all"]
    for source in ("timing", "mae"):
        for key, value in total[source].items():
            sum_slots = sum(sections[s][source][key] for s in SLOTS)
            if key in ("matched", "matching_end", "matching_width"):
                check(value == sum_slots, "inconsistent matched group count")
            else:
                check(abs(sum_slots / 3 - value) < 0.00002, "inconsistent pooled error")
    for side in ("generated", "official"):
        ranks = data["suite_rank"][side]
        check(set(ranks) == {"BSC_ADV", "BSC_EXT", "ADV_EXT"}, "missing suite rank")
        check(all(v is None or -1 <= v <= 1 for v in ranks.values()), "invalid suite rank")


def seed_row(study):
    """Keep all metrics, without repeating reference distributions for each seed."""
    row = study["overall"]["generated"]
    result = dict(
        seed=study["seed"],
        mean=row["mean"],
        present=row["present"],
        within_grade_gap=study["within_grade_gap"],
    )
    if "gap" in next(iter(study["bands"].values())):
        result["bands"] = distances(study)
    return result


def check_seeds(study, repeated):
    for k in ("version", "candidates"):
        check(repeated[k] == study[k], "seed experiment version or candidates changed")
    n = study["overall"]["charts"]
    check(repeated["charts_per_seed"] == n, "seed experiment sample changed")
    samples = repeated["runs"]
    check(len(samples) >= 2 and samples[0] == seed_row(study), "missing primary seed")
    check(len({row["seed"] for row in samples}) == len(samples), "duplicate seed")
    for row in samples:
        check(type(row["seed"]) is int and row["seed"] >= 0, "invalid seed")
        check(row.keys() == samples[0].keys(), "different seed fields")
        for key in ("mean", "present", "within_grade_gap"):
            check(row[key].keys() == samples[0][key].keys(), "seed metrics differ")
            check(all(math.isfinite(v) and v >= 0 for v in row[key].values()), "invalid seed metric")
        for key, count in row["present"].items():
            check(
                type(count) is int and count <= min(n, round(n * row["mean"][key])), "invalid coverage"
            )
        for key, gap in row["within_grade_gap"].items():
            lower = abs(row["mean"][key] - study["overall"]["official"]["mean"][key])
            check(gap + 0.00002 >= lower, "inconsistent seed gap")
        if "bands" in row:
            check_distances(row["bands"], study["bands"], row["mean"], row["within_grade_gap"])


def combine_seeds(studies):
    check(len(studies) >= 2, "need multiple seed studies")
    first = studies[0]
    for study in studies:
        check_study(study)
        for k in ("version", "candidates"):
            check(study[k] == first[k], "incompatible repeated runs")
        check(study["bands"].keys() == first["bands"].keys(), "different grade bands")
        for band, row in study["bands"].items():
            baseline = first["bands"][band]
            check(
                row["official"] == baseline["official"] and row["charts"] == baseline["charts"],
                "inconsistent seed reference",
            )
    result = dict(
        version=first["version"],
        candidates=first["candidates"],
        charts_per_seed=first["overall"]["charts"],
        runs=[seed_row(s) for s in studies],
    )
    check_seeds(first, result)
    return result


def check_extension(original, replay, path="replay"):
    """A repeat measurement may add fields, but cannot rewrite old results."""
    if isinstance(original, dict):
        check(isinstance(replay, dict) and original.keys() <= replay.keys(), "missing " + path)
        for key, item in original.items():
            check_extension(item, replay[key], path + "." + key)
    else:
        check(original == replay, "changed " + path)


def check_response(previous, current, result):
    """Compare an isolated release ablation to two independent, full EXT runs."""
    for key in ("version", "seed", "candidates"):
        check(current[key] == result[key], "different release study settings")
    overall = result["overall"]
    parts = result["by_concentration"]
    n = current["slots"]["EXT"]["charts"]
    check(parts.keys() <= {"low", "middle", "high", "inactive"}, "unknown concentration band")
    check(overall["charts"] == n == sum(r["charts"] for r in parts.values()), "EXT sample size")
    directions = result["directions"]
    check(
        directions.keys() <= {"earlier", "later", "neutral"}
        and all(type(i) is int and i >= 0 for i in directions.values())
        and sum(directions.values()) == n,
        "release directions",
    )
    fields = {
        "groups",
        "mean_hold_ms",
        "during",
        "same_side",
        "same_hand",
        "rapid_same_hand",
        "peak_inside_keys",
    }
    counts = {
        "disabled",
        "enabled",
        "official",
        "error_disabled",
        "error_enabled",
        "increased",
        "decreased",
        "closer",
        "farther",
    }
    for row in (overall, *parts.values()):
        num = row["charts"]
        check(type(num) is int and num >= 1 and fields == row["metrics"].keys(), "release measures")
        for item in row["metrics"].values():
            check(
                counts <= item.keys() and all(type(item[k]) is int and item[k] >= 0 for k in counts),
                "invalid release totals",
            )
            check(
                item["closer"] + item["farther"] <= item["increased"] + item["decreased"] <= num,
                "invalid release changes",
            )
            for mode in ("enabled", "disabled"):
                x, y, d = item[mode], item["official"], item["error_" + mode]
                check(abs(x - y) <= d <= x + y and (x - y - d) % 2 == 0, "release error")
            if num > 1:
                lo, hi = item["omit_one_delta"]
                delta = (item["error_enabled"] - item["error_disabled"]) / num
                check(
                    math.isfinite(lo) and math.isfinite(hi) and lo <= round(delta, 5) <= hi,
                    "invalid sensitivity range",
                )
    for k, item in overall["metrics"].items():
        for key in counts:
            check(sum(r["metrics"][k][key] for r in parts.values()) == item[key], "release strata")
        for mode, study in (("disabled", previous), ("enabled", current)):
            bands = [r for name, r in study["bands"].items() if name.startswith("EXT ")]
            errors = sum(round(r["charts"] * r["paired_mae"][k]) for r in bands)
            ext = study["slots"]["EXT"]
            check(
                ext["charts"] == n
                and item[mode] == round(n * ext["generated"]["mean"][k])
                and item["official"] == round(n * ext["official"]["mean"][k])
                and item["error_" + mode] == errors,
                "release ablation disagrees with full run",
            )


def check_recovery(folder, old, new):
    """Check the paired release experiment against both published seed sweeps."""
    data = read(folder / "recovery.json")
    check(data["version"] == new["version"], "incorrect release study version")
    level = "EXT 10.0–10.4"
    expected = {("dev", seed, 3) for seed in (1412, 2718, 5099, 8111, 11233, 19937)}
    expected.update({("dev", 1412, 8), ("fit", 1412, 3)})
    repeats = {}
    for name, study in (("before", old), ("after", new)):
        rows = read(folder.parent / study["version"] / "stability.json")["runs"]
        repeats[name] = {r["seed"]: r["bands"][level] for r in rows}
    check(repeats["before"].keys() == repeats["after"].keys(), "different paired seeds")
    frozen = {"holds", "heads", "linked_doubles", "hold_alternate", "hold_line", "four_h", "four_v"}
    rapid = {"rapid_same_hand", "rapid_with_margin"}
    coverage = {"rapid_charts", "charts_with_margin"}
    inside = {"during", "same_side"}
    monitored = rapid | coverage | inside | {"same_hand", "hand_with_margin"}
    fields = frozen | monitored | {"release_side"}
    truth = {}
    for run in data["runs"]:
        split, seed, c = run["split"], run["seed"], run["candidates"]
        key = (split, seed, c)
        check(key in expected and run["version"] == new["version"], "unexpected release run")
        expected.remove(key)
        n = run["charts"]
        check(n == (14 if split == "dev" else 47), "different expert sample")
        values = [
            run[k]
            for k in (
                "changed_charts",
                "changed_groups",
                "changed_heads",
                "largest_shift",
                "earlier_ticks",
            )
        ]
        check(all(type(x) is int and x >= 0 for x in values), "invalid release counts")
        changed, groups, heads, largest, total = values
        check(changed <= n and changed <= groups <= 2 * changed, "too many changed groups")
        check(groups <= heads <= 4 * groups, "incorrect changed fingers")
        check(
            (not groups and largest == total == 0)
            or (groups and largest > 0 and largest + groups - 1 <= total <= groups * largest),
            "incorrect release shift",
        )
        metrics = run["metrics"]
        check(metrics.keys() == fields, "missing recovery metric")
        reference = {k: r["official"] for k, r in metrics.items()}
        check(reference == truth.setdefault(split, reference), "different recovery reference")
        for k, r in metrics.items():
            check(all(type(x) is int and x >= 0 for x in r.values()), "invalid recovery value")
            for mode in ("before", "after"):
                a, b = r[mode], r["official"]
                gap, error = r["gap_" + mode], r["error_" + mode]
                check(abs(a - b) <= gap <= error <= a + b, "inconsistent recovery error")
                check((a - b - gap) % 2 == (a - b - error) % 2 == 0, "recovery error parity")
                if split == "dev" and c == 3 and seed in repeats[mode]:
                    match = repeats[mode][seed]
                    if k in match["mean"]:
                        check(
                            a == round(n * match["mean"][k])
                            and gap == round(n * match["gap"][k])
                            and error == round(n * match["paired_mae"][k])
                            and b == round(n * new["bands"][level]["official"]["mean"][k]),
                            "inconsistent recovery ablation",
                        )
            if k in frozen or not changed:
                check(
                    all(r[p + "before"] == r[p + "after"] for p in ("", "gap_", "error_")),
                    "lost protected figure or changed head",
                )
            if k in monitored:
                # Each of these counters can only decrease, song by song.
                # Both L1 distances to a fixed reference are 1-Lipschitz.
                delta = r["before"] - r["after"]
                check(delta >= 0, "increased contact count")
                for prefix in ("gap_", "error_"):
                    check(
                        abs(r[prefix + "before"] - r[prefix + "after"]) <= delta,
                        "error changed by more than the contact count",
                    )
                if k in rapid:
                    check(delta >= groups, "no benefit in one timing window")
                if k in coverage:
                    check(delta <= changed, "too many charts lost rapid contacts")
                    for mode in ("before", "after"):
                        a, b = r[mode], r["official"]
                        check(
                            r["gap_" + mode] == abs(a - b) and r["error_" + mode] <= 2 * n - a - b,
                            "impossible binary coverage",
                        )
                if k in inside:
                    check(delta <= 4 * groups, "too many attacks affected by a release")
        for mode in ("before", "after", "official"):
            m = metrics
            check(m["rapid_charts"][mode] <= m["charts_with_margin"][mode] <= n, "invalid coverage")
            check(
                m["rapid_charts"][mode] <= m["rapid_same_hand"][mode] <= m["same_hand"][mode],
                "incorrect musical contact count",
            )
            check(
                m["charts_with_margin"][mode]
                <= m["rapid_with_margin"][mode]
                <= m["hand_with_margin"][mode],
                "incorrect release contact count",
            )
            check(
                m["rapid_same_hand"][mode] <= m["rapid_with_margin"][mode]
                and m["same_hand"][mode] <= m["hand_with_margin"][mode],
                "incorrect margin",
            )
    check(not expected, "missing paired release run")


def check_windows(row):
    """A relocated window counts as both a loss and an addition in one song."""
    before, after, target = row["before"], row["after"], row["official"]
    lost, added = row["lost"], row["added"]
    n, edited, changed = row["charts"], row["edited"], row["changed"]
    check(all(type(x) is int and x >= 0 for x in row.values()), "invalid tag statistic")
    check(lost <= before and before - lost + added == after, "inconsistent window counts")
    check(
        bool(changed) == bool(lost + added) and changed <= min(edited, lost + added) and edited <= n,
        "inconsistent number of affected charts",
    )
    for k in ("before", "after", "official"):
        c = row["covered_" + k]
        check(c <= min(n, row[k]) and bool(c) == bool(row[k]), "impossible tag coverage")
        if k != "official":
            error = row["error_" + k]
            check(
                abs(row[k] - target) <= error <= row[k] + target and (row[k] + target - error) % 2 == 0,
                "impossible paired tag error",
            )
    delta = row["covered_after"] - row["covered_before"]
    check(-lost <= delta <= added and abs(delta) <= changed, "incorrect tag coverage change")
    check(abs(row["error_before"] - row["error_after"]) <= lost + added, "tag error change")


def check_tags(folder, old, new):
    catalog = Path(__file__).resolve().parents[2] / "techniques/results/catalog.csv"
    with catalog.open(encoding="utf-8-sig", newline="") as f:
        names = {r["ID"]: r["名称"] for r in csv.DictReader(f)}
    check(len(names) == 200, "unexpected tag catalog")
    runs = {}
    for mode, data in (("before", old), ("after", new)):
        repeats = read(folder.parent / data["version"] / "stability.json")["runs"]
        runs[mode] = {r["seed"]: r for r in repeats}
    edits = {
        r["seed"]: r["changed_charts"]
        for r in read(folder / "recovery.json")["runs"]
        if r["split"] == "dev" and r["candidates"] == 3
    }
    tables = {seed: {} for seed in runs["after"]}
    reference = {}
    with (folder / "techniques.csv").open(encoding="utf-8", newline="") as f:
        for item in csv.DictReader(f):
            k, name = item.pop("tag"), item.pop("name")
            row = {field: int(x) for field, x in item.items()}
            seed = row["seed"]
            check(seed in tables and k not in tables[seed] and names.get(k) == name, "unexpected tag")
            check(
                row["candidates"] == 3
                and row["charts"] == 144
                and row["edited"] == edits[seed]
                and row["control"] in (0, 1),
                "incorrect tag sample",
            )
            check_windows(row)
            identity = row["official"], row["covered_official"], row["control"]
            check(reference.setdefault(k, identity) == identity, "inconsistent reference tag")
            tables[seed][k] = row
    for seed, table in tables.items():
        check(table.keys() == names.keys(), "incomplete tag study")
        check(sum(r["control"] for r in table.values()) == 74, "incorrect number of controls")
        check(len({r["heads"] for r in table.values()}) == 1, "inconsistent head count")
        for mode in ("before", "after", "official"):
            source = new["overall"]["official"] if mode == "official" else runs[mode][seed]
            for k, count in source["present"].items():
                check(
                    table[k][mode] == round(144 * source["mean"][k])
                    and table[k]["covered_" + mode] == count,
                    "inconsistent sustained tag count",
                )
            check(table["hold"][mode] == round(144 * source["mean"]["holds"]), "hold count")
            covered = sum(r["covered_" + mode] for r in table.values() if r["control"])
            variety = sum(round(144 * source["mean"][k]) for k in ("variety", "long_variety"))
            check(covered == variety, "inconsistent technique variety")


FORM_TAGS = ("rect", "row4", "square")
SHAPES = (*FORM_TAGS, "known", "other")


def check_shape_band(row):
    """Verify both distance numerators and chart coverage for one grade band."""
    n, changed = row["charts"], row["changed_chords"]
    edited, moved, fours = row["edited"], row["moved_panels"], row["fours"]
    check(all(type(x) is int and x >= 0 for k, x in row.items() if k != "shapes"), "invalid totals")
    check(n and row["heads"] >= 4 * fours, "invalid four-key count")
    check(
        edited <= n and edited <= changed <= min(3 * edited, fours) and changed <= moved <= changed * 2,
        "invalid shape budget",
    )
    data = row["shapes"]
    check(set(data) == set(SHAPES), "incomplete shape table")
    for k, s in data.items():
        check(all(type(v) is int and v >= 0 for v in s.values()), "invalid shape measure")
        for mode in ("before", "after", "official"):
            count, covered = s[mode], s["covered_" + mode]
            check(covered <= min(n, count) and bool(count) == bool(covered), "shape coverage")
            if mode == "official":
                continue
            d, e = s["gap_" + mode], s["error_" + mode]
            target = s["official"]
            check(
                abs(count - target) <= d <= e <= count + target
                and (count - target - d) % 2 == (count - target - e) % 2 == 0
                and abs(covered - s["covered_official"]) <= d,
                "invalid shape distance",
            )
            check(n != 1 or d == e == abs(count - target), "invalid single-chart gap")
        sign = -1 if k == "other" else 1
        delta = sign * (s["after"] - s["before"])
        change = sign * (s["covered_after"] - s["covered_before"])
        check(0 <= change <= min(edited, delta) and delta <= changed, "invalid shape change")
        for prefix in ("gap_", "error_"):
            check(abs(s[prefix + "before"] - s[prefix + "after"]) <= delta, "invalid error change")
    for mode in ("before", "after", "official"):
        count = row["reference_fours"] if mode == "official" else fours
        covered = [data[k]["covered_" + mode] for k in FORM_TAGS]
        check(
            sum(data[k][mode] for k in FORM_TAGS) == data["known"][mode]
            and data["known"][mode] + data["other"][mode] == count
            and max(covered) <= data["known"]["covered_" + mode] <= sum(covered),
            "invalid four-key partition",
        )
    check(data["known"]["after"] - data["known"]["before"] == changed, "missing shape edits")


def check_form_run(run):
    overall = run["overall"]
    check_shape_band(overall)
    totals = Counter()
    shapes = {k: Counter() for k in SHAPES}
    for row in run["bands"].values():
        check_shape_band(row)
        totals.update({k: v for k, v in row.items() if k != "shapes"})
        for k, counts in row["shapes"].items():
            shapes[k].update(counts)
    check(dict(totals, shapes=shapes) == overall, "inconsistent grade totals")


def form_csv(document):
    """One row per shape, grade and seed. Distances are per chart, not sums."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    totals = "charts edited changed_chords moved_panels fours reference_fours".split()
    counts = "before after official covered_before covered_after covered_official".split()
    writer.writerow(
        [
            "track",
            "seed",
            "slot",
            "grade",
            "shape",
            *totals,
            *counts,
            "gap_before",
            "gap_after",
            "mae_before",
            "mae_after",
        ]
    )

    def by_grade(name):
        slot, level = name.split("/")
        return SLOTS.index(slot), float(level.split("–")[0])

    for run in document["runs"]:
        for name in sorted(run["bands"], key=by_grade):
            row = run["bands"][name]
            for shape in SHAPES:
                data = row["shapes"][shape]
                metrics = (
                    round(data[f"{key}_{mode}"] / row["charts"], 5)
                    for key in ("gap", "error")
                    for mode in ("before", "after")
                )
                writer.writerow(
                    [
                        run["track"],
                        run["seed"],
                        *name.split("/"),
                        shape,
                        *(row[k] for k in totals),
                        *(data[k] for k in counts),
                        *metrics,
                    ]
                )
    return out.getvalue()


def check_surplus(document, trial):
    """Pair the alternative repeat policy with identical input charts and references."""
    check(
        trial.get("allow_surplus") is True
        and "allow_surplus" not in document
        and trial["version"] == document["version"],
        "wrong four-key ablation",
    )
    expected = {r["seed"]: r for r in document["runs"] if r["track"] == "tap"}
    for run in trial["runs"]:
        check(run["track"] == "tap" and run["seed"] in expected, "unexpected surplus run")
        check_form_run(run)
        main = expected.pop(run["seed"])
        check(
            run["candidates"] == main["candidates"] and run["bands"].keys() == main["bands"].keys(),
            "different surplus comparisons",
        )
        for band, item in main["bands"].items():
            old = run["bands"][band]
            check(
                all(item[k] == old[k] for k in ("charts", "heads", "fours", "reference_fours")),
                "unpaired four-key counts",
            )
            for k, values in item["shapes"].items():
                check(
                    all(
                        n == old["shapes"][k][field]
                        for field, n in values.items()
                        if field.endswith(("before", "official"))
                    ),
                    "different surplus targets",
                )
            square = item["shapes"]["square"]
            check(square["before"] == square["after"], "ordinary square count changed")
    check(not expected, "incomplete surplus comparison")


def check_grips(document, study):
    """Validate the independent geometric census against the primary paired run."""
    check(
        study["version"] == document["version"]
        and study["seed"] == 1412
        and study["candidates"] == 3
        and set(study["results"]) == {"tap", "hold"},
        "grip study identity",
    )
    primary = {r["track"]: r for r in document["runs"] if r["seed"] == study["seed"]}
    for track, rows in study["results"].items():
        check(set(rows) == set(SLOTS), "missing grip slot")
        for slot, row in rows.items():
            bands = {
                k.split("/")[1]: v
                for k, v in primary[track]["bands"].items()
                if k.startswith(slot + "/")
            }
            edits = sum(v["changed_chords"] for v in bands.values())
            basic = sum(
                v["changed_chords"]
                for k, v in bands.items()
                if slot == "BSC" or float(k.split("–")[0]) <= 5
            )
            check(
                row["charts"] == sum(v["charts"] for v in bands.values())
                and row["changed_chords"] == edits
                and row["basic_changes"] == basic,
                "grip and shape budgets disagree",
            )
            gap = row["min_gap_ticks"]
            minimum = {"BSC": 71, "ADV": 61, "EXT": 60}[slot]
            check(
                (not edits and gap is None) or (edits and type(gap) is int and minimum <= gap <= 309),
                "incorrect grip timing",
            )
            counts = {}
            for cell in row["spans"]:
                key = cell["before"], cell["after"]
                check(
                    key not in counts
                    and key[0] in (1, 2, 4, 5, 8, 9, 10, 13, 18)
                    and key[1] in (1, 4)
                    and all(type(n) is int and n > 0 for n in cell.values()),
                    "invalid grip span",
                )
                counts[key] = cell["count"]
            check(
                sum(counts.values()) == edits
                and sum(n for (_, b), n in counts.items() if b == 1) >= basic,
                "grip count mismatch",
            )


def check_omissions(document, result):
    """Each suite contributes to all but one of the paired error totals."""
    check(result["version"] == document["version"], "different omission version")
    expected = {(r["track"], r["seed"]): r for r in document["runs"]}
    for row in result["runs"]:
        run = expected.pop((row["track"], row["seed"]), None)
        check(run and row["candidates"] == run["candidates"], "unexpected omission study")
        counts = run["overall"]
        n = row["suites"]
        check(
            type(n) is int
            and n > 1
            and n * len(SLOTS) == counts["charts"]
            and row["retained_charts"] == (n - 1) * len(SLOTS),
            "incomplete suite exclusion",
        )
        parity = {}
        for name in ("gap", "error"):
            bins = row[name]
            check(
                all(
                    type(delta) is int
                    and abs(delta) <= counts["changed_chords"]
                    and type(number) is int
                    and number > 0
                    for delta, number in bins
                )
                and [d for d, _ in bins] == sorted({d for d, _ in bins})
                and sum(c for _, c in bins) == n,
                "invalid omission histogram",
            )
            parity[name] = sum(c for d, c in bins if d % 2)
        check(parity["gap"] == parity["error"], "inconsistent omission parity")
        known = counts["shapes"]["known"]
        check(
            sum(d * c for d, c in row["error"])
            == (n - 1) * (known["error_before"] - known["error_after"]),
            "omission totals disagree with paired errors",
        )
    check(not expected, "missing omission study")


def check_forms(folder, old, new):
    """Reconcile the six paired comparisons with the independent study and catalog."""
    document = read(folder / "forms.json")
    check(document["version"] == new["version"], "shape version")
    study = {}
    for mode, data in (("before", old), ("after", new)):
        repeats = read(folder.parent / data["version"] / "stability.json")["runs"]
        study[mode] = {r["seed"]: r for r in repeats}
    runs = {}
    references = {}
    for run in document["runs"]:
        track, seed = run["track"], run["seed"]
        key = track, seed
        check(key not in runs and run["candidates"] == 3, "unexpected shape run")
        check_form_run(run)
        sizes = {name: r["charts"] for name, r in run["bands"].items()}
        check(
            all(
                sum(n for k, n in sizes.items() if k.startswith(s + "/"))
                == (48 if track == "hold" else 177)
                for s in SLOTS
            ),
            "wrong track size",
        )
        if track == "hold":
            check(
                sizes == {k.replace(" ", "/"): v["charts"] for k, v in new["bands"].items()},
                "different hold grades",
            )
        for name, row in run["bands"].items():
            ref = (
                row["charts"],
                row["reference_fours"],
                {k: (s["official"], s["covered_official"]) for k, s in row["shapes"].items()},
            )
            check(references.setdefault((track, name), ref) == ref, "inconsistent reference shapes")
        runs[key] = run["overall"]
    expected = {(t, s) for t in ("hold", "tap") for s in study["after"]}
    check(expected == runs.keys(), "missing paired shape run")
    check_surplus(document, read(folder / "surplus.json"))
    check_grips(document, read(folder / "grips.json"))
    check_omissions(document, read(folder / "omissions.json"))
    check(
        (folder / "chords.csv").read_text(encoding="utf-8") == form_csv(document),
        "different four-key grade export",
    )
    catalog = Path(__file__).resolve().parents[2] / "techniques/results/catalog.csv"
    with catalog.open(encoding="utf-8-sig", newline="") as f:
        names = {r["ID"]: r["名称"] for r in csv.DictReader(f)}
    check(len(names) == 200, "unexpected tag catalog")
    tables = {k: {} for k in runs}
    reference_tags = {}
    with (folder / "techniques.csv").open(encoding="utf-8", newline="") as f:
        for item in csv.DictReader(f):
            track, k, label = item.pop("track"), item.pop("tag"), item.pop("name")
            row = {field: int(x) for field, x in item.items()}
            key = track, row["seed"]
            check(key in runs and names.get(k) == label and k not in tables[key], "unexpected tag")
            check_windows(row)
            data = runs[key]
            check(
                row["control"] in (0, 1)
                and row["candidates"] == 3
                and all(row[q] == data[q] for q in ("charts", "edited", "heads")),
                "incorrect shape sample",
            )
            check(
                not row["lost"] or (not row["control"] and k in ("knight_in", "reach", "reach_border")),
                "protected technique was lost",
            )
            identity = row["official"], row["covered_official"], row["control"]
            check(reference_tags.setdefault((track, k), identity) == identity, "different tag targets")
            if k in FORM_TAGS:
                check(
                    all(v == row[q] for q, v in data["shapes"][k].items() if not q.startswith("gap_")),
                    "shape and catalog counts disagree",
                )
            tables[key][k] = row
    for (track, seed), table in tables.items():
        check(
            table.keys() == names.keys() and sum(v["control"] for v in table.values()) == 74,
            "incomplete technique library",
        )
        run = runs[track, seed]
        for mode in ("before", "after", "official"):
            reference = mode == "official"
            check(
                table["n4"][mode] == run["reference_fours" if reference else "fours"], "missing fours"
            )
            if track == "tap":
                check(not table["hold"][mode], "hold in tap track")
                continue
            source = new["overall"]["official"] if reference else study[mode][seed]
            check(table["hold"][mode] == round(144 * source["mean"]["holds"]), "hold count")
            for k, count in source["present"].items():
                check(
                    table[k][mode] == round(144 * source["mean"][k])
                    and table[k]["covered_" + mode] == count,
                    "sustained technique changed",
                )
            covered = sum(t["covered_" + mode] for t in table.values() if t["control"])
            variety = sum(round(144 * source["mean"][k]) for k in ("variety", "long_variety"))
            check(covered == variety, "inconsistent variety")
    for seed, before in study["before"].items():
        after = study["after"][seed]
        for band, row in before["bands"].items():
            for part in ("gap", "mean", "paired_mae"):
                check(
                    all(
                        v == after["bands"][band][part][k]
                        for k, v in row[part].items()
                        if k != "variety"
                    ),
                    "changed hold workload",
                )


def verify(root=ROOT):
    previous = read(root / "v1.2.0/baseline.json")
    check(previous["version"] == "v1.2-dev.2", "missing development baseline")
    check_study(previous)
    for folder in sorted(root.glob("v1.2.*"), key=lambda p: int(p.suffix[1:])):
        current = read(folder / "study.json")
        check(current["version"] == folder.name, "version mismatch")
        check_study(current)
        if int(folder.suffix[1:]) >= 5:
            replay = read(folder / "previous-study.json")
            check_extension(previous, replay, "study")
            check_study(replay)
            check("gap" in next(iter(replay["bands"].values())), "missing earlier grade gaps")
            check("gap" in next(iter(current["bands"].values())), "missing grade gaps")
            for name in ("stability.json", "benchmark.json"):
                check((folder / name).is_file(), "missing " + name)
            previous = replay
        if int(folder.suffix[1:]) >= 4:
            for prefix in ("", "previous-"):
                figures = read(folder / (prefix + "figures.json"))
                paired = read(folder / (prefix + "composition.json"))
                check("solo" in figures["generated"]["all"], "missing melodic windows")
                check("activity" in paired["by_slot"]["all"], "missing accompaniment")
                if prefix:
                    prior = root / previous["version"]
                    check_extension(read(prior / "figures.json"), figures, "figures")
                    check_extension(read(prior / "composition.json"), paired, "composition")
        if (folder / "figures.json").exists():
            check_figures(current, read(folder / "figures.json"))
        if (folder / "previous-figures.json").exists():
            prior = read(folder / "previous-figures.json")
            check_figures(previous, prior)
            latest = read(folder / "figures.json")
            for key in ("fitting", "official"):
                check(prior[key] == latest[key], "different reference figures")
        if (folder / "composition.json").exists():
            check_composition(current, read(folder / "composition.json"))
        if (folder / "previous-composition.json").exists():
            check_composition(previous, read(folder / "previous-composition.json"))
        if (folder / "stability.json").exists():
            check_seeds(current, read(folder / "stability.json"))
        if folder.name == "v1.2.6":
            check_response(previous, current, read(folder / "release-response.json"))
        if folder.name == "v1.2.7":
            check_recovery(folder, previous, current)
            check_tags(folder, previous, current)
        if folder.name == "v1.2.8":
            check_forms(folder, previous, current)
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
                if "capacity" in item:
                    use = item["capacity"]
                    n = round(item["generated"]["all"]["mean"]["attacks"] * total)
                    check(
                        all(type(v) is int and v >= 0 for v in use.values())
                        and use["scheduled"] == n + use["unplaced_attacks"]
                        and use["charts_with_reservations"] <= min(total, use["reserved_attacks"])
                        and use["charts_with_omissions"] <= min(total, use["unplaced_attacks"]),
                        "capacity counters",
                    )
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
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--combine-seeds", type=Path, nargs="+", metavar="STUDY")
    mode.add_argument("--form-csv", type=Path, metavar="FORMS_JSON")
    args = cli.parse_args()
    if args.combine_seeds:
        data = combine_seeds([read(p) for p in args.combine_seeds])
        print(json.dumps(data, indent=2, allow_nan=False))
    elif args.form_csv:
        print(form_csv(read(args.form_csv)), end="")
    else:
        verify()
