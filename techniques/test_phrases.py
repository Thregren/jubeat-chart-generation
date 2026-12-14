"""Structural tests for mining, geometry and rhythm scaling of phrases."""

import unittest

from geometry import D4
from phrases import describe, instances
from test_rules import found, make


class PhraseTests(unittest.TestCase):
    def test_woven(self):
        route = [1, 2, 5, 6, 9, 10, 13, 14]
        self.assertEqual(found(route)["weave4"], 1)
        self.assertNotIn("double_four", found(route))
        self.assertNotIn("weave4", found(route, 91))
        self.assertIn("weave_chord", found(route[:7] + [(0, 3)]))
        self.assertNotIn(
            "weave_chord", found(route[:7] + [(0, 3)], [0, 30, 60, 90, 120, 150, 180, 270])
        )
        self.assertIn(
            "chord_weave", found([(0, 3)] + route[:7], [0, 60, 90, 120, 150, 180, 210, 240])
        )
        self.assertNotIn("weave4", found([1, 2, 5, 10, 9, 6, 13, 14]))

    def test_rhythm_and_orientation(self):
        route = [0, 1, 7, 6, 8, 9, 15, 14]

        def example(v, ds):
            return next(instances(make(v, ds)))[0]

        gap = [0, 30, 90, 120, 180, 210, 270, 300]
        sig = example(route, gap)
        self.assertEqual(describe(sig)[1], "1·2·1·2·1·2·1")
        for transform in D4:
            self.assertEqual(example([transform[p] for p in route], [g * 2 for g in gap]), sig)
        self.assertNotEqual(example(route, 30), sig)
        self.assertNotEqual(
            example([0, 2, 5, 6, 8, 9, 11, 12], 30), example([12, 11, 9, 8, 6, 5, 2, 0], 30)
        )

    def test_analyze_matches(self):
        from analyze import phrase_matches
        from prepare import ROOT

        if not (ROOT / "results" / "phrases.csv").exists():
            self.skipTest("no reference catalog")
        route = [0, 1, 7, 6, 8, 9, 15, 14]
        result = phrase_matches(make(route, [0, 30, 90, 120, 180, 210, 270, 300]))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["id"], "P943CAD8F09")
        self.assertEqual(result[0]["unit_48"], 12)
        self.assertFalse(phrase_matches(make(route[:7])))

    def test_exclusions(self):
        self.assertFalse(list(instances(make(list(range(8)), 30, [(0, 15, 240, 14)]))))
        self.assertFalse(list(instances(make(list(range(8)), [0, 30, 60, 90, 120, 150, 180, 191]))))
        self.assertFalse(list(instances(make([0, 1, 2, 3, 0, 1, 2, 3], 30))))
        self.assertFalse(list(instances(make(list(range(8)), 120))))
        self.assertEqual(len(list(instances(make([(0, 1), 2, 3, 4, 5, 6, 7, 8], 30)))), 1)


if __name__ == "__main__":
    unittest.main()
