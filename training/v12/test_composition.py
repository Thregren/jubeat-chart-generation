"""Pairing tests for public aggregate observations."""

import unittest
from copy import deepcopy

from core import SLOTS

from v11.test_v11 import chart
from v12.composition import accompaniment, alignment, correlation, spread, summarize, sustained
from v12.study import compare, measure
from v12.verify_report import check_composition


class CompositionTests(unittest.TestCase):
    def test_simultaneous_heads_count_once_even_with_multiple_endings(self):
        a = [[100, 3, 200, 7], [100, 4, 240, 0], [180, 6, 0, -1]]
        b = [[106, 4, 255, 8], [350, 7, 500, 3]]
        self.assertEqual(dict(sustained(a)), {100: [200, 240]})
        stats = alignment(a, b)
        self.assertEqual(stats["matched"], 1)
        self.assertEqual(stats["matching_end"], 1)
        self.assertEqual(stats["matching_width"], 0)
        self.assertAlmostEqual(stats["interval_f1"], 2 / 3)

    def test_different_tolerances_and_one_to_one_assignment(self):
        a = [[100, 1, 300, 5], [112, 2, 200, 6]]
        b = [[106, 9, 284, 5]]
        stats = alignment(a, b)
        self.assertEqual(stats["matched"], 1)
        self.assertEqual(stats["matching_end"], 0)
        self.assertEqual(stats["matching_width"], 1)
        self.assertEqual(alignment(a[:1], [[107, 9, 300, 5]])["matched"], 0)
        with self.assertRaises(ValueError):
            alignment([], a)

    def test_percentiles_and_constant_rank(self):
        self.assertEqual(spread([0, 0, 0, 10, 20])["zero"], 3)
        self.assertEqual(spread([0, 0, 0, 10, 20])["percentiles"], [0, 0, 0, 10, 16])
        self.assertIsNone(correlation([1, 1], [4, 3]))
        self.assertEqual(correlation([1, 2, 2, 5], [50, 40, 40, 30]), -1)

    def test_accompaniment_counts_the_correct_side_of_each_mismatch(self):
        counts = [(0, 0), (0, 5), (1, 3), (3, 0), (3, 0)]
        pairs = [(dict(during=a), dict(during=b), {}) for a, b in counts]
        row = accompaniment(pairs)
        self.assertLess(row["during_rank"], 0)
        self.assertEqual(
            row["activity"], dict(both_quiet=1, both_active=1, generated_only=2, official_only=1)
        )

    def test_zero_work_refers_to_the_open_interval_inside_a_hold(self):
        generated = deepcopy(self.suites)
        generated[1, "EXT"]["notes"].append([196, 6, 0, -1])
        generated[2, "EXT"]["notes"].insert(1, [197, 6, 0, -1])
        before = summarize(generated, self.suites)["by_slot"]
        self.assertEqual(before["EXT"]["activity"]["generated_only"], 1)
        self.assertEqual(before["all"]["activity"]["both_quiet"], 5)
        self.assertIsNone(before["EXT"]["during_rank"])

    def setUp(self):
        self.suites = {
            (song, slot): chart([[100, 0, 200, 4], [480, 10, 650, 6]][:song], slot)
            for slot in SLOTS
            for song in (1, 2)
        }

    def test_permuting_songs_preserves_distribution_but_changes_paired_error(self):
        generated = {(3 - song, slot): c for (song, slot), c in self.suites.items()}
        output = summarize(generated, self.suites)
        row = output["by_slot"]["EXT"]
        self.assertEqual(row["official"], row["generated"])
        self.assertEqual(row["mae"]["groups"], 1)
        self.assertEqual(row["group_rank"], -1)
        self.assertEqual(output["suite_rank"]["generated"]["BSC_EXT"], 1)
        self.assertEqual(output["by_slot"]["all"]["charts"], 6)

    def test_independent_paired_summary_must_match_the_grade_totals(self):
        opts = dict(version="example", seed=1412, candidates=3)
        generated = {(3 - song, slot): c for (song, slot), c in self.suites.items()}
        paired = dict(**opts, **summarize(generated, self.suites))
        data = [(measure(c), measure(self.suites[k])) for k, c in generated.items()]
        study = dict(**opts, **compare(data))
        check_composition(study, paired)
        first = next(iter(study["bands"].values()))
        first["paired_mae"]["groups"] = 0
        with self.assertRaisesRegex(ValueError, "grade pairing"):
            check_composition(study, paired)

    def test_reject_unpaired_or_incompatible_data(self):
        samples = deepcopy(self.suites)
        samples[1, "EXT"]["level"] = 4.5
        with self.assertRaises(ValueError):
            summarize(samples, self.suites)
        del samples[1, "EXT"]
        with self.assertRaises(ValueError):
            summarize(samples, self.suites)
        with self.assertRaises(ValueError):
            summarize(samples, samples)


if __name__ == "__main__":
    unittest.main()
