"""Paired comparisons must distinguish amounts, errors and direction of bias."""

import json
import unittest
from copy import deepcopy

from v12.release_study import compare, totals
from v12.study import GESTURES, LOAD
from v12.study import compare as grade_comparison
from v12.verify_report import check_response


def sample(n):
    row = dict.fromkeys((*LOAD, *GESTURES, "variety", "long_variety"), 0)
    row.update(level=10.2, slot="EXT", groups=1, holds=1, during=n)
    return row


def evidence(p, adjustment):
    return dict(release_concentration=p, release_adjustment=adjustment)


class ResponseStudyTests(unittest.TestCase):
    def setUp(self):
        keys = [f"private-key-{i}" for i in range(4)]

        def rows(*values):
            return {k: sample(v) for k, v in zip(keys, values, strict=True)}

        self.x = rows(9, 3, 2, 7)
        self.y = rows(6, 1, 5, 7)
        self.z = rows(5, 3, 4, 7)
        self.e = dict(
            zip(
                keys,
                [evidence(0.2, -1), evidence(0.40, -0.3), evidence(0.60, 0.6), evidence(None, 0)],
                strict=True,
            )
        )
        self.inputs = (self.x, self.y, self.z, self.e)

    def test_strata_have_clear_boundaries_and_do_not_export_identities(self):
        result = compare(*self.inputs)
        self.assertNotIn("private-key", json.dumps(result))
        self.assertEqual(result["directions"], {"earlier": 2, "later": 1, "neutral": 1})
        sets = result["by_concentration"]
        self.assertEqual(set(sets), {"low", "middle", "high", "inactive"})
        self.assertEqual(sets["middle"]["metrics"]["during"]["error_enabled"], 2)
        self.assertNotIn("omit_one_delta", sets["high"]["metrics"]["during"])

    def test_changes_in_both_directions_can_reduce_error(self):
        result = compare(*self.inputs)["overall"]["metrics"]["during"]
        self.assertEqual((result["increased"], result["decreased"]), (1, 2))
        self.assertEqual((result["closer"], result["farther"]), (2, 1))
        self.assertEqual((result["error_disabled"], result["error_enabled"]), (6, 4))
        self.assertEqual(result["omit_one_delta"], [-1.33333, 0.33333])

    def test_equal_absolute_error_despite_crossing_the_reference(self):
        result = totals([(sample(0), sample(6), sample(3))])["metrics"]["during"]
        self.assertEqual(result["increased"], 1)
        self.assertEqual(result["closer"] + result["farther"], 0)

    def test_require_matching_grades_and_songs(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            totals([])
        self.y["private-key-0"]["level"] = 8
        with self.assertRaisesRegex(ValueError, "incompatible"):
            compare(*self.inputs)
        self.y.pop("private-key-0")
        with self.assertRaisesRegex(ValueError, "unpaired"):
            compare(*self.inputs)

    def test_reject_bad_evidence(self):
        for item in (evidence(None, 1), evidence(1.2, 0), evidence(0.4, float("nan"))):
            self.e["private-key-0"] = item
            with self.assertRaises(ValueError):
                compare(*self.inputs)

    def test_aggregate_check_requires_independent_grade_results(self):
        settings = dict(version="test", seed=12, candidates=3)

        def study(generated):
            return dict(**settings, **grade_comparison([(v, self.z[k]) for k, v in generated.items()]))

        a, b = study(self.x), study(self.y)
        result = dict(**settings, **compare(*self.inputs))
        check_response(a, b, json.loads(json.dumps(result)))
        with self.assertRaisesRegex(ValueError, "full run"):
            check_response(b, a, result)
        for key, value in (("closer", 0), ("omit_one_delta", [0, 1]), ("error_enabled", 13)):
            bad = deepcopy(result)
            bad["overall"]["metrics"]["during"][key] = value
            with self.assertRaises(ValueError):
                check_response(a, b, bad)


if __name__ == "__main__":
    unittest.main()
