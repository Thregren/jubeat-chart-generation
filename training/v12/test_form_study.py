"""Regression tests for placement comparisons and the public four-key tables."""

import csv
import io
import unittest
from copy import deepcopy
from itertools import permutations

from v12.form_omission import measure as omit_suites
from v12.form_study import combine, compare, diff, distances
from v12.forms import propose, render
from v12.grip_study import measure, span
from v12.tag_study import export
from v12.test_forms import ALL, ODD, sample
from v12.verify_report import check_form_run, check_omissions, check_shape_band, check_surplus, form_csv


class PairedStudyTests(unittest.TestCase):
    def setUp(self):
        c, self.p = sample((15,), ODD, (14,))
        self.c = c
        self.revised = render(c, propose(c, self.p, {"tap-EXT": ALL}, set()))

    def run_pair(self):
        return compare("tap", [(self.c, self.revised, self.revised, self.p, set())])

    def suites(self):
        original = self.c
        edited = self.revised
        for sid, (new, ref) in enumerate(((edited, edited), (edited, original), (original, original))):
            for slot in ("BSC", "ADV", "EXT"):
                old_chart, new_chart, target = (
                    dict(c, slot=slot, level=6, sid=sid) for c in (original, new, ref)
                )
                yield old_chart, new_chart, target, dict(self.p, slot=slot, level=6), set()

    def test_suite_omission_removes_all_three_charts_from_both_sides(self):
        data = omit_suites(self.suites())
        self.assertEqual((data["suites"], data["retained_charts"]), (3, 6))
        self.assertEqual(data["gap"], [(-3, 1), (0, 1), (3, 1)])
        self.assertEqual(data["error"], data["gap"])
        self.assertEqual(data, omit_suites(reversed(list(self.suites()))))

    def test_suite_omission_rejects_incomplete_and_duplicate_slots(self):
        rows = list(self.suites())
        for invalid in ([], rows[:3], rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                omit_suites(invalid)

    def test_omissions_reconcile_with_original_error_totals(self):
        meta = dict(track="tap", seed=1, candidates=3)
        overall = dict(
            charts=9, changed_chords=6, shapes={"known": {"error_before": 3, "error_after": 3}}
        )
        main = dict(version="test", runs=[dict(meta, overall=overall)])
        row = dict(meta, **omit_suites(self.suites()))
        result = dict(version="test", runs=[row])
        check_omissions(main, result)
        for fault in (dict(retained_charts=8), dict(gap=[]), dict(error=[(-3, 2), (0, 1)])):
            with self.assertRaises(ValueError):
                check_omissions(main, dict(result, runs=[dict(row, **fault)]))
        with self.assertRaises(ValueError):
            check_omissions(main, dict(result, runs=[]))

    def test_aggregate_records_one_changed_chord_and_one_panel(self):
        run, tags = self.run_pair()
        check_form_run(run)
        data = run["overall"]
        self.assertEqual(data["edited"], 1)
        self.assertEqual(data["fours"], 1)
        self.assertEqual(data["changed_chords"], 1)
        self.assertEqual(data["moved_panels"], 1)
        self.assertEqual(data["shapes"]["rect"]["gap_after"], 0)
        self.assertEqual(data["shapes"]["other"]["error_before"], 1)
        self.assertEqual(tags["tags"]["rect"]["added"], 1)
        self.assertEqual(tags["tags"]["n4"]["lost"], 0)

    def test_geometric_span_is_independent_of_panel_order_and_the_hand_solver(self):
        for ps in permutations((0, 2, 4, 7)):
            self.assertEqual(span(ps), 2)
        self.assertEqual(span((0, 3, 12, 15)), 9)
        self.assertEqual(span((0, 2, 8, 10)), 4)
        for ps in ((0, 1, 2), (0, 1, 2, 1), (1, 2, 3, 16), (-1, 0, 1, 2)):
            with self.assertRaises(ValueError):
                span(ps)

    def test_grips_keep_zero_change_slots_and_only_measure_edited_chords(self):
        data = measure(
            [(self.c, self.revised, self.c, self.p, set()), (self.c, self.c, self.c, self.p, set())]
        )
        self.assertEqual(data["EXT"]["charts"], 2)
        self.assertEqual(data["EXT"]["spans"], [dict(before=2, after=1, count=1)])
        self.assertEqual(data["BSC"]["spans"], [])
        self.assertIsNone(data["BSC"]["min_gap_ticks"])

    def test_reject_changed_release_time_grid_slot_or_protected_chord(self):
        for i, j in ((0, 0), (2, 2), (2, 3), (5, 1)):
            revised = deepcopy(self.revised)
            revised["notes"][i][j] += 1
            with self.subTest(i=i, j=j), self.assertRaises(ValueError):
                diff(self.c, revised, self.p, set())
        with self.assertRaises(ValueError):
            diff(self.c, self.revised, self.p, {1})
        with self.assertRaises(ValueError):
            diff(self.c, self.revised, dict(self.p, requested="square"), set())
        with self.assertRaises(ValueError):
            diff(self.c, dict(self.revised, end=100), self.p, set())
        with self.assertRaises(ValueError):
            compare("tap", [(self.c, self.revised, dict(self.c, slot="ADV"), self.p, set())])
        with self.assertRaises(ValueError):
            compare("tap", [])

    def test_aggregate_cannot_hide_mismatched_songs(self):
        a, b = {"rect": 1}, {"rect": 0}
        data = distances([(a, b, b), (b, a, a)], "rect")
        self.assertEqual(data["gap_before"], 0)
        self.assertEqual(data["error_before"], 2)
        self.assertEqual(data["error_after"], 0)
        self.assertEqual(data["covered_after"], 1)

    def test_reject_bad_shape_counts_distances_or_coverage(self):
        run, _ = self.run_pair()
        for field, value in (("edited", 0), ("fours", 2), ("moved_panels", 3), ("heads", 0)):
            with self.subTest(k=field), self.assertRaises(ValueError):
                check_shape_band(dict(run["overall"], **{field: value}))
        for field, value in (("gap_after", 1), ("covered_after", 2), ("before", -1)):
            broken = deepcopy(run["overall"])
            broken["shapes"]["rect"][field] = value
            with self.subTest(k=field), self.assertRaises(ValueError):
                check_shape_band(broken)
        altered = deepcopy(run)
        altered["overall"]["heads"] += 1
        with self.assertRaises(ValueError):
            check_form_run(altered)

    def test_merge_is_order_independent_and_includes_all_zero_rows(self):
        run, tags = self.run_pair()
        items = [
            (dict(run, track="tap", seed=seed, candidates=1), export(tags, seed, 1)) for seed in (3, 1)
        ]
        document, text = combine(items)
        self.assertEqual((document, text), combine(reversed(items)))
        self.assertEqual([item["seed"] for item in document["runs"]], [1, 3])
        table = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(table), 400)
        self.assertEqual({item["track"] for item in table}, {"tap"})
        with self.assertRaises(ValueError):
            combine(items + items)
        with self.assertRaises(ValueError):
            combine([])

    def test_surplus_study_keeps_the_same_baseline_and_reference(self):
        data, _ = self.run_pair()
        primary = dict(version="example", runs=[dict(data, track="tap", seed=12, candidates=3)])
        trial = dict(deepcopy(primary), allow_surplus=True)
        check_surplus(primary, trial)
        with self.assertRaises(ValueError):
            check_surplus(primary, dict(trial, runs=[]))
        with self.assertRaises(ValueError):
            check_surplus(primary, dict(trial, runs=trial["runs"] * 2))
        with self.assertRaises(ValueError):
            check_surplus(primary, primary)
        run = trial["runs"][0]
        for row in (run["overall"], *run["bands"].values()):
            row["heads"] += 1
        check_form_run(run)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            check_surplus(primary, trial)

    def test_grade_csv_uses_per_chart_errors_and_keeps_empty_categories(self):
        metrics, _ = compare(
            "tap",
            [
                (self.c, self.revised, self.revised, self.p, set()),
                (self.c, self.c, self.c, self.p, set()),
            ],
        )
        run = dict(metrics, track="tap", seed=12)
        rows = list(csv.DictReader(io.StringIO(form_csv(dict(runs=[run])))))
        self.assertEqual(len(rows), 5)
        rect = next(row for row in rows if row["shape"] == "rect")
        self.assertEqual(
            [rect[k] for k in ("charts", "grade", "mae_before", "gap_after")],
            ["2", "9.0–9.4", "0.5", "0.0"],
        )
        self.assertEqual(next(row for row in rows if row["shape"] == "square")["after"], "0")
