"""The same level should support both rests and active accompaniment."""

import unittest

import numpy as np

from v12.accompaniment import expert_adjustment, potential, preference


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

    def test_quiet_song_signal_skips_entry_levels_and_expert(self):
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


class ExpertCurveTests(unittest.TestCase):
    def test_preserve_lower_grades_and_non_expert_slots(self):
        for slot, level in (("BSC", 4), ("ADV", 10), ("EXT", 9.5), ("EXT", 9.6), ("EXT", 10.4)):
            self.assertEqual(expert_adjustment(slot, level, 120, 48), (1, 0, 0))

    def test_budget_reduction_depends_on_density_and_is_bounded(self):
        def ratio(seconds, groups):
            return expert_adjustment("EXT", 10, seconds, groups)[0]

        self.assertEqual(ratio(120, 18), 1)
        self.assertAlmostEqual(ratio(120, 28), 0.92)
        self.assertAlmostEqual(ratio(120, 100), 0.84)
        self.assertEqual(ratio(120, 28), ratio(60, 14))
        self.assertEqual(ratio(15, 9), ratio(45, 9))
        self.assertAlmostEqual(expert_adjustment("EXT", 10.2, 120, 40)[0], 0.92)

    def test_more_room_for_accompaniment_at_the_top_without_extra_heads(self):
        self.assertEqual(expert_adjustment("EXT", 10, 120, 50), (0.84, 0.25, 0.07))
        ratio, cost, boost = expert_adjustment("EXT", 10.5, 120, 50)
        self.assertEqual(ratio, 1)
        self.assertAlmostEqual(cost, -0.4)
        self.assertAlmostEqual(boost, 0.05)
        self.assertEqual(expert_adjustment("EXT", 10.9, 120, 50), (1, -1, 0.125))

    def test_continuous_at_the_grade_knots(self):
        for level in (9.6, 10.0, 10.4, 10.65):
            sides = [expert_adjustment("EXT", level + delta, 120, 35) for delta in (-1e-6, 1e-6)]
            np.testing.assert_allclose(*sides, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
