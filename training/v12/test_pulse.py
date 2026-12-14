"""Data-free checks for restoring a rhythmic figure without overwriting a rest."""

import unittest

import numpy as np

from v12.pulse import Evidence, beginner_pulse, complete, evidence, insert, recover, spaced_basic


class PulseTests(unittest.TestCase):
    def setUp(self):
        self.grid = dict(period=120.0, phase=0.0, coherence=0.8)
        self.ticks = np.arange(321) * 30
        self.facts = Evidence(
            np.full((3, 321), 0.8), np.arange(321) % 2 == 0, np.full(321, 4.0), np.full((3, 321), 0.8)
        )

    def restore(self, omitted, level=9.8, mass=180, drift=0):
        ix = np.setdiff1d(np.arange(0, 321, 2), omitted)
        t = self.ticks[ix] + drift
        f = t // 6 + 1
        ff, revised = recover(t, f, self.grid, level, 2, mass, self.ticks, self.facts)
        np.testing.assert_array_equal(ff[np.searchsorted(revised, t)], f)
        return np.setdiff1d(revised, t).tolist()

    def test_cadence_is_complete_or_skipped(self):
        omitted = [100, 102, 104]
        self.assertEqual(self.restore(omitted), self.ticks[omitted].tolist())
        self.assertEqual(self.restore(omitted, mass=158), [])
        self.assertEqual(self.restore(omitted, level=5.5), [])
        self.assertEqual(self.restore(omitted, drift=12), [])
        self.facts.present[102] = False
        self.assertEqual(self.restore(omitted), [])

    def test_repeated_holes_are_rests_even_over_a_regular_backing(self):
        self.assertEqual(self.restore([64, 96, 128]), [])
        self.assertEqual(self.restore([64]), [1920])
        self.facts.near[2, 64] = 0.05
        self.assertEqual(self.restore([64]), [])

    def test_reentry_keeps_the_gap_and_requires_a_change_in_activity(self):
        omitted = np.arange(82, 100, 2)
        self.facts.present[92:100] = True
        self.assertEqual(self.restore(omitted), [])
        self.facts.onset[:, 81:92] = 0.05
        self.assertEqual(self.restore(omitted), self.ticks[92:100].tolist())
        self.facts.present[94] = False
        self.assertEqual(self.restore(omitted), [])

    def test_silence_and_uncertain_meter(self):
        pred = np.full((3, 1700, 66), 4.0)
        x = np.ones((1700, 304))
        flux = np.zeros(3400)
        data = evidence(pred, x, flux, self.ticks)
        self.assertFalse(data.present.any())
        self.assertFalse(
            complete(pred, x, flux, dict(self.grid, coherence=0.03), [5, 7, 9], 10000, {}, {})
        )
        self.assertFalse(complete(pred, x, [], self.grid, [5, 7, 9], 10000, {}, {}))

    def test_basic_spacing_never_requires_a_new_weak_peak(self):
        scores = np.full(90, -20.0)
        scores[[10, 21, 42, 68]] = [1.2, 1.0, 0.7, 0.6]

        def select(level):
            return spaced_basic(scores, 3, 9, None, level=level, track="hold").tolist()

        self.assertEqual(select(2), [10, 42, 68])
        self.assertEqual(select(4), [10, 21, 42])
        scores[68] = -2.5
        self.assertEqual(select(2), [10, 21, 42])

    def test_beginner_half_time_preserves_strong_heads_and_phrase_endpoints(self):
        f = np.r_[np.arange(5) * 25, 150 + np.arange(15) * 40] + 1
        scores = np.full(f[-1] + 2, -20.0)
        scores[f] = 1.0
        scores[f[[1, 3]]] = -0.5
        roles = np.full_like(scores, -1.0)

        def choose(track="hold", level=2):
            return spaced_basic(scores, len(f), 9, None, track=track, level=level, roles=roles)

        np.testing.assert_array_equal(choose(), np.delete(f, [1, 3]))
        np.testing.assert_array_equal(choose("tap"), f)
        np.testing.assert_array_equal(choose(level=3), f)
        roles[f[1]] = 1.0
        np.testing.assert_array_equal(choose(), f)
        roles[f[1]] = -1.0
        scores[f] = 0.1
        np.testing.assert_array_equal(choose(), f)

    def test_beginner_simplification_does_not_break_a_phrase_for_budget(self):
        f = np.arange(20) * 20
        weights = np.tile([1.0, -1.0], 10)
        roles = -np.ones_like(weights)
        np.testing.assert_array_equal(beginner_pulse(f, weights, roles), f)
        # A short, uneven sequence with clearly softer intervening taps.
        f = np.cumsum([40, 18, 30, 18, 30] * 4)
        weights = np.tile([1.0, -1.0, 1.0, -0.8, 1.0], 4)
        roles[1] = 1.0
        result = beginner_pulse(f, weights, roles)
        self.assertEqual(len(result), 17)
        self.assertTrue({f[0], f[1], f[-1]} <= set(result) <= set(f))
        self.assertGreater(np.diff(np.flatnonzero(~np.isin(f, result))).min(), 1)

    def test_capacity_only_charges_overlapping_windows(self):
        t = np.arange(0, 601, 30)
        original = t[t != 150]
        k = np.where(original == 300, 2, 1)
        _, revised, sizes, added = insert(original, t // 6, t, k)
        self.assertEqual(added, [150])
        self.assertEqual(sizes[revised == 150].item(), 1)
        np.testing.assert_array_equal(sizes[revised != 150], k)

    def test_capacity_keeps_all_attacks_even_when_a_chord_must_shrink(self):
        t = np.r_[np.arange(16) * 20, 309]
        before = t[t != 120]
        k = np.ones_like(before)
        k[0] = 2
        _, _, sizes, added = insert(before, t // 6, t, k)
        self.assertEqual(added, [120])
        self.assertTrue(np.all(sizes == 1))
        with self.assertRaises(ValueError):
            insert(t, before // 6, before, k)
        with self.assertRaises(ValueError):
            crowded = np.arange(17) * 18
            insert(crowded, crowded // 6, crowded, np.ones_like(crowded))


if __name__ == "__main__":
    unittest.main()
