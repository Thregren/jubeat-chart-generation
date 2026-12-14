"""Synthetic checks for local pitch evidence and song-specific sustained roles."""

import unittest
from copy import deepcopy

import numpy as np

from v11.hold_features import BEATS, candidates
from v11.sustain import plan_holds
from v12.expression import group_budget, policies, roles
from v12.voices import segments, support


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((160, 304), "f")

    def note(self, pitch, start, stop):
        self.audio[start:stop, 128 + pitch] = 1.8
        self.audio[start, 216 + pitch] = 2.3

    def test_polyphonic_boundaries_and_short_gaps(self):
        self.note(55, 8, 67)
        self.note(34, 22, 94)
        self.audio[31:33, 128 + 55] = 0
        notes = segments(self.audio)
        np.testing.assert_array_equal(notes[:, :2], np.array([[8, 67], [22, 94]]) * 6)
        self.assertTrue(np.all((notes[:, 2] > 0.7) & (notes[:, 2] <= 1)))

    def test_repeated_tone_does_not_extend_through_a_second_attack(self):
        self.note(22, 0, 145)
        self.audio[57:60, 216 + 22] = 2.3
        self.audio[78, 216 + 22] = 0.3
        notes = segments(self.audio)
        np.testing.assert_array_equal(notes[:, :2], np.array([[0, 57], [57, 145]]) * 6)

    def test_short_noise_has_no_sustain_and_missing_channels_are_rejected(self):
        self.note(23, 56, 60)
        self.assertEqual(segments(self.audio).shape, (0, 3))
        with self.assertRaises(ValueError):
            segments(self.audio[:, :240])

    def test_decay_breaks_ties_but_cannot_propose_invalid_times(self):
        self.note(22, 12, 62)
        voices = segments(self.audio)
        ts = np.array([72, 200, 500])
        ends = np.array([[192, 372, 492], [250, 350, 375], [650, 800, 950]])
        valid = np.ones_like(ends, bool)
        onset, tails = support(voices, ts, ends, valid, 120)
        self.assertGreater(onset[0], 0.6)
        self.assertEqual(tails[0].argmax(), 1)
        np.testing.assert_array_equal(onset[1:], 0)
        np.testing.assert_array_equal(tails[1:], 0)
        valid[0, 1] = False
        _, tails = support(voices, ts, ends, valid, 120)
        self.assertEqual(tails[0, 1], 0)
        # A doubled instrument cannot inflate the confidence.
        _, both = support(voices.repeat(2, axis=0), ts, ends, valid, 120)
        np.testing.assert_array_equal(both, tails)


class GroupBudgetTests(unittest.TestCase):
    def test_distributed_attacks_increase_the_budget_at_the_same_total_score(self):
        isolated = np.r_[np.full(8, 0.75), np.zeros(24)]
        repeated = np.full(32, 6 / 32)
        a, x = group_budget(isolated, 12)
        b, y = group_budget(repeated, 12)
        self.assertEqual((x, y), (8, 32))
        self.assertLess(a, b)
        self.assertEqual(group_budget(repeated * 0.5, 12)[1], y)

    def test_weak_or_extreme_confidence_is_bounded(self):
        self.assertLess(group_budget(np.full(600, 1e-6), 10)[0], 0.3)
        self.assertGreater(group_budget(np.zeros(600), 10)[0], 0)
        self.assertLessEqual(group_budget(np.ones(600), 10)[0], 2.16)

    def test_consistent_roles_retain_local_preferences(self):
        quiet = np.zeros((32, 6))
        quiet[:, 1] = 3
        quiet[4, 2] = 5
        strong = quiet.copy()
        strong[:, 2] += 2.1
        group = np.arange(30)
        low = roles(quiet, group, 2, -0.6)
        high = roles(strong, group, 2, -0.6)
        self.assertLess(low[0, 2] - low[0, 1], high[0, 2] - high[0, 1])
        self.assertGreater(low[4, 2] - low[4, 1], low[0, 2] - low[0, 1])
        np.testing.assert_array_equal(quiet[:, 1], 3)

    def test_both_sparse_and_dense_songs_have_three_nonempty_hold_levels(self):
        end = 24000
        grid = dict(period=120.0)
        t = np.arange(300, end - 80, 120)
        ends, valid = candidates(t, grid, end)
        prior = dict(rates=[0, 0, 0.25])
        for dense in (False, True):
            details = {}
            policy = policies(np.zeros((4000, 304), "f"), end, details)
            for s, (slot, level) in enumerate(zip(("BSC", "ADV", "EXT"), (3, 6, 10), strict=True)):
                h = np.zeros((len(t), 6), "f")
                h[:, 0] = -9
                h[: 90 if dense else 7, 0] = 0.5
                d = np.full(ends.shape, -4.0, "f")
                d[:, np.flatnonzero(BEATS == (0.5 if dense else 4))] = 4
                setting = policy(slot, level)
                change = setting.pop("adapt")
                original = deepcopy(setting)
                heads, tails, opts = change(t, grid, s, end / 300, prior, h, d, ends, valid, setting)
                self.assertEqual(setting, original)
                self.assertFalse(np.shares_memory(heads, h))
                self.assertFalse(np.shares_memory(tails, d))
                self.assertEqual(details[s]["short_bias"] > 0, dense)
                self.assertEqual(details[s]["target_groups"] > 20, dense)
                self.assertGreaterEqual(details[s]["expected_accompaniment"], 0)
                delta = opts["crush_cost"] - original["crush_cost"]
                self.assertAlmostEqual(details[s]["accompaniment_shift"], delta, places=3)
                if s == 1 and dense:
                    self.assertGreater(delta, 0)
                if s == 0:
                    self.assertEqual(delta, 0)
                if s == 2:
                    self.assertGreater(details[s]["release_concentration"], 0.90)
                    self.assertEqual(details[s]["release_adjustment"], 1.0)
                    self.assertAlmostEqual(delta, 0.25)
                    self.assertEqual(details[s]["grade_budget_factor"] < 1, dense)
                    self.assertAlmostEqual(details[s]["grade_tail_shift"], 0.07)
                else:
                    self.assertIsNone(details[s]["release_concentration"])
                    self.assertEqual(details[s]["release_adjustment"], 0)
                    self.assertEqual(details[s]["grade_budget_factor"], 1)
                    self.assertEqual(details[s]["grade_tail_shift"], 0)
                notes = plan_holds(
                    t,
                    np.ones(len(t), int),
                    grid,
                    s,
                    level,
                    end / 300,
                    end,
                    prior,
                    heads,
                    tails,
                    np.random.default_rng(123),
                    **opts,
                )
                self.assertTrue(any(notes))
                for i, row in enumerate(notes):
                    self.assertTrue(all(e in ends[i, valid[i]] for e in row))
            self.assertEqual(set(details), {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
