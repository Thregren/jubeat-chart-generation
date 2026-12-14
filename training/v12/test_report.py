"""The release tables can be audited offline without any reference chart or model."""

import unittest
from copy import deepcopy

from v12.study import GESTURES, LOAD, compare
from v12.verify_report import check_extension, check_study, grade_csv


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
