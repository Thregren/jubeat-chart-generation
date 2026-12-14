"""Synthetic checks for chart-level matching of named technique windows."""

import csv
import io
import unittest
from collections import Counter
from unittest.mock import patch

from v12.recovery import recover
from v12.tag_study import compare, counts, export, table, windows
from v12.test_recovery import example
from v12.verify_report import check_windows


class WindowTests(unittest.TestCase):
    def setUp(self):
        plan, initial = example(paired=True)
        _, updated, _ = recover(plan, initial, set())
        self.key = ("private-song", "EXT")
        self.initial = {self.key: initial}
        self.updated = {self.key: updated}

    def test_shift_preserves_total_and_changes_both_endpoints_in_the_audit(self):
        result = compare(self.initial, self.updated, self.initial)
        self.assertEqual((result["edited"], result["charts"]), (1, 1))
        self.assertEqual(result["heads"], 6)
        hold = result["tags"]["hold"]
        self.assertEqual((hold["before"], hold["after"], hold["official"]), (2, 2, 2))
        self.assertEqual((hold["lost"], hold["added"], hold["changed"]), (2, 2, 1))
        self.assertEqual(hold["error_after"], 0)
        sweep = result["tags"]["four_h"]
        self.assertEqual((sweep["before"], sweep["after"], sweep["changed"]), (1, 1, 0))

    def test_match_within_each_song_even_if_two_global_counts_cancel(self):
        k = ("another", "EXT")
        a = {**self.initial, k: self.initial[self.key]}
        b = {**self.updated, k: self.updated[self.key]}
        # Synthesize two valid local reductions. The same named window
        # disappears from song one and appears in song two.
        one = Counter({("hold_tap", 10, 40): 1})
        empty = Counter()
        with patch("v12.tag_study.windows", side_effect=[one, empty, one, empty, one, empty]):
            obs = compare(a, b, a)["tags"]["hold_tap"]
        self.assertEqual((obs["before"], obs["after"]), (1, 1))
        self.assertEqual((obs["lost"], obs["added"], obs["changed"]), (1, 1, 2))
        self.assertEqual((obs["error_before"], obs["error_after"]), (0, 2))

    def test_detector_detail_does_not_change_identity_or_collapse_multiplicity(self):
        with patch("v12.tag_study.Chart") as detector:
            detector.return_value.detect.return_value = [
                ("hold", 10, 100, "panel A"),
                ("hold", 10, 100, "panel B"),
            ]
            self.assertEqual(counts(windows({})), {"hold": 2})
            detector.return_value.detect.return_value = [("unknown", 10, 100, "")]
            with self.assertRaisesRegex(ValueError, "unknown tag"):
                windows({})

    def test_requires_complete_pairs_and_fixed_grades(self):
        for ref in ({}, {self.key: dict(self.initial[self.key], level=9.5)}):
            with self.assertRaises(ValueError):
                compare(self.initial, self.updated, ref)
        x, y = ({self.key: dict(z[self.key], level=9.9)} for z in (self.initial, self.updated))
        with self.assertRaisesRegex(ValueError, "outside"):
            compare(x, y, x)

    def test_reject_new_rhythm_metadata_even_with_equal_notes(self):
        other = {self.key: dict(self.initial[self.key], tempo=[[0, 918273]])}
        with self.assertRaisesRegex(ValueError, "musical grid"):
            compare(self.initial, other, self.initial)

    def test_export_covers_catalog_including_zeroes_and_omits_song_keys(self):
        result = compare(self.initial, self.updated, self.initial)
        text = export(result, 3, 1)
        self.assertNotIn(self.key[0], text)
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(rows), 200)
        self.assertEqual(sum(int(r["control"]) for r in rows), 74)
        for r in rows:
            check_windows({k: int(v) for k, v in r.items() if k not in ("tag", "name")})
        changes = {r["tag"] for r in rows if int(r["changed"])}
        self.assertIn("hold", changes)
        self.assertNotIn("four_h", changes)

    def test_repeats_share_one_csv_header_and_have_distinct_seeds(self):
        result = compare(self.initial, self.initial, self.initial)
        with patch("v12.tag_study.study", return_value=result):
            rows = list(csv.DictReader(io.StringIO(table([1, 3], 1))))
            self.assertEqual(Counter(r["seed"] for r in rows), {"1": 200, "3": 200})
            for seeds in [[], [1, 1], [-1, 3]]:
                with self.assertRaises(ValueError):
                    table(seeds, 1)

    def test_reject_corrupt_multiplicity_coverage_or_error(self):
        data = compare(self.initial, self.updated, self.initial)
        sample = dict(data["tags"]["hold"], edited=1, charts=1)
        check_windows(sample)
        for key, value in [
            ("lost", 0),
            ("changed", 0),
            ("changed", 2),
            ("covered_before", 2),
            ("covered_after", 0),
            ("error_before", 1),
            ("official", -1),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_windows(dict(sample, **{key: value}))
