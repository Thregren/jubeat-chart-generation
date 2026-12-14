"""The release tables can be audited offline without any reference chart or model."""

import unittest
from copy import deepcopy

from v12.study import GESTURES, LOAD, compare
from v12.verify_report import (
    check_extension,
    check_seeds,
    check_study,
    combine_seeds,
    grade_csv,
)


def sample():
    rows = []
    for slot, level in (("BSC", 4), ("ADV", 7), ("EXT", 10.2)):
        for i in range(2):
            a = dict.fromkeys((*LOAD, *GESTURES), 0)
            a.update(
                slot=slot,
                level=level,
                during=i,
                groups=4,
                holds=5,
                variety=3,
                long_variety=2,
                hold_pair=1,
            )
            rows.append((a, dict(a, during=i + 1)))
    return dict(version="example", seed=123, candidates=3, **compare(rows))


class StudyIntegrityTests(unittest.TestCase):
    def test_replaying_previous_charts_can_add_but_cannot_replace_observations(self):
        first = {"generated": {"all": {"charts": 144, "percentiles": [0, 3, 9]}}}
        update = deepcopy(first)
        update["generated"]["all"]["solo_half"] = 1
        check_extension(first, update)
        with self.assertRaisesRegex(ValueError, "missing"):
            check_extension(update, first)
        update["generated"]["all"]["percentiles"][0] = 1
        with self.assertRaisesRegex(ValueError, "changed replay.generated.all.percentiles"):
            check_extension(first, update)

    def test_distributions_and_export(self):
        pair = sample()
        check_study(pair)
        table = grade_csv(pair, pair)
        self.assertEqual(len(table.splitlines()), 1 + 3 * len(pair["within_grade_gap"]))
        self.assertIn("EXT,10.0–10.4,2,during,0.5,0.5,1.5", table)
        self.assertTrue(
            table.splitlines()[0].endswith(
                "previous_gap,generated_gap,previous_paired_mae,generated_paired_mae"
            )
        )

    def test_rank_matching_can_be_perfect_for_the_wrong_songs(self):
        pairs = []
        for slot, level in (("BSC", 4), ("ADV", 7), ("EXT", 10.2)):
            for i in (0, 1):
                a = dict.fromkeys((*LOAD, *GESTURES, "variety", "long_variety"), 0)
                a.update(slot=slot, level=level, groups=1, holds=1, during=i)
                pairs.append((a, dict(a, during=1 - i)))
        data = dict(version="test", seed=1, candidates=3, **compare(pairs))
        check_study(data)
        self.assertEqual(data["within_grade_gap"]["during"], 0)
        for row in data["bands"].values():
            self.assertEqual(row["gap"]["during"], 0)
            self.assertEqual(row["paired_mae"]["during"], 1)

    def test_older_tables_keep_their_original_columns(self):
        current = sample()
        old = deepcopy(current)
        for row in old["bands"].values():
            del row["gap"], row["paired_mae"]
        check_extension(old, current)
        check_study(old)
        self.assertNotIn("previous_gap", grade_csv(old, old))
        self.assertIn("previous_gap", grade_csv(old, current))

    def test_grade_measurements_must_be_possible_integer_totals(self):
        for field, value in (
            ("gap", -1),
            ("gap", 0.4),
            ("paired_mae", 0.5),
            ("paired_mae", 1.5),
            ("paired_mae", 3),
            ("paired_mae", True),
            ("gap", None),
            ("paired_mae", float("inf")),
        ):
            with self.subTest(field=field, value=value):
                data = sample()
                data["bands"]["ADV 7"][field]["during"] = value
                with self.assertRaises(ValueError):
                    check_study(data)
        incomplete = sample()
        del incomplete["bands"]["BSC 4"]["gap"]
        with self.assertRaisesRegex(ValueError, "missing grade"):
            check_study(incomplete)

    def test_repeated_measurements_validate_per_grade_and_pooled_errors(self):
        study = sample()
        series = combine_seeds([study, dict(sample(), seed=789)])
        row = series["runs"][1]
        self.assertEqual(row["bands"]["ADV 7"]["paired_mae"]["during"], 1)
        row["within_grade_gap"]["during"] = 1.25
        with self.assertRaisesRegex(ValueError, "weighted grade gap"):
            check_seeds(study, series)
        row["within_grade_gap"]["during"] = 1
        del row["bands"]["ADV 7"]
        with self.assertRaisesRegex(ValueError, "grade bands"):
            check_seeds(study, series)

    def test_changed_reference_is_not_a_comparison(self):
        old = sample()
        new = deepcopy(old)
        new["bands"]["BSC 4"]["official"]["mean"]["during"] = 0
        with self.assertRaisesRegex(ValueError, "BSC"):
            grade_csv(old, new)

    def test_reject_impossible_chart_counts_exposure_or_small_gaps(self):
        for container, key, value in (
            ("mean", "holds", 0),
            ("mean", "rapid_same_hand", 1),
            ("present", "hold_pair", 9),
        ):
            obj = sample()
            obj["overall"]["generated"][container][key] = value
            with self.assertRaises(ValueError):
                check_study(obj)
        bad = sample()
        bad["within_grade_gap"]["during"] = 0.1
        with self.assertRaisesRegex(ValueError, "impossible gap"):
            check_study(bad)


if __name__ == "__main__":
    unittest.main()
