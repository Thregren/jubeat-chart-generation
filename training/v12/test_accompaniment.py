"""The same level should support both rests and active accompaniment."""

import unittest

import numpy as np

from v12.accompaniment import potential, preference


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.times = np.array([100, 150, 200, 250, 300])
        self.ends = np.array([[153, 154], [250, 310], [284, 307], [310, 333], [350, 444]])
        self.valid = np.ones_like(self.ends, dtype=bool)
        self.valid[-1] = False
        self.heads = np.array([4, 2, 2, 0, 5])
        self.tails = np.zeros_like(self.ends, dtype=float)

    def score(self, groups=1):
        return potential(self.times, self.heads, self.tails, self.ends, self.valid, groups)

    def test_probabilities_count_only_strict_interior_attacks(self):
        # At exactly 10 ms from release, a new attack is a handoff.
        self.assertEqual(self.score(), 0.5)
        self.tails[0, 0] = np.log(3)
        self.assertAlmostEqual(self.score(), 0.25)

    def test_ties_keep_earliest_onset_and_more_heads_do_not_hide_overlap(self):
        self.assertEqual(self.score(2), 2.5)
        self.assertEqual(self.score(3), 4)
        self.assertEqual(self.score(99), 5)

    def test_ineligible_head_and_illegal_release_are_invisible(self):
        self.valid[0, 1] = False
        self.tails[0, 1] = 1e6
        self.assertEqual(self.score(), 0)
        self.valid[:] = False
        self.assertEqual(self.score(3), 0)

    def test_no_budget_and_logit_offsets(self):
        self.assertEqual(self.score(0), 0)
        expected = self.score(4)
        self.tails += 10000
        self.heads -= 500
        self.assertEqual(self.score(4), expected)


class PreferenceTests(unittest.TestCase):
    def test_soft_brake_in_both_directions_at_same_grade(self):
        for slot, level in (("BSC", 5), ("ADV", 8)):
            sparse = preference(slot, level, 0, 120, 22, 2)
            medium = preference(slot, level, 22, 120, 22, 2)
            dense = preference(slot, level, 150, 120, 22, 2)
            self.assertGreater(sparse, medium)
            self.assertGreater(medium, dense)
            self.assertAlmostEqual(sparse, 7)
            self.assertAlmostEqual(dense, 0.6)
            self.assertEqual(preference(slot, level, 150, 120, 22, 1), 0.25)

    def test_entry_levels_and_expert_policy_are_unchanged(self):
        for slot, level in (("BSC", 1), ("BSC", 3), ("ADV", 3), ("EXT", 7), ("EXT", 10.6)):
            for amount in (0, 10, 120):
                self.assertEqual(preference(slot, level, amount, 120, 22, 1.7), 1.7)
        self.assertEqual(preference("ADV", 7, 15, 120, 0, 1.7), 1.7)

    def test_duration_and_per_candidate_rate_both_matter(self):
        def penalty(seconds, groups=20):
            return preference("ADV", 7, 24, seconds, groups, 2.3)

        self.assertGreater(penalty(120), penalty(60))
        self.assertGreater(penalty(120, 30), penalty(120, 10))
        self.assertEqual(penalty(30), penalty(45))

    def test_fractional_grade_is_continuous(self):
        def penalty(level):
            return preference("ADV", level, 25, 110, 20, 2.6)

        self.assertGreater(penalty(8), penalty(7))
        self.assertAlmostEqual(penalty(7.999999), penalty(8.000001), places=4)
        self.assertAlmostEqual(preference("BSC", 3.5, 0, 90, 10, 2), 4.5)


if __name__ == "__main__":
    unittest.main()
