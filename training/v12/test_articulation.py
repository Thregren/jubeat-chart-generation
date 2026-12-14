"""Check song-level release evidence and preservation of local musical choices."""

import unittest

import numpy as np

from v12.articulation import refine, response


class ReleaseBalanceTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(6) * 300 + 100
        self.ends = self.t[:, None] + [75, 150, 300, 600]
        self.heads = np.array([4, 3, 2, 1, 50, 100])
        self.valid = np.ones(self.ends.shape, dtype=bool)
        self.valid[-2, 1:] = False
        self.valid[-1] = False
        self.raw = np.zeros(self.ends.shape)
        self.raw[~self.valid] = 1e6

    def run_adjustment(self, *, level=10, count=1, parts=(), cost=1.0):
        original = [a.copy() for a in (self.heads, self.raw, self.valid, self.ends)]
        shift = np.zeros_like(self.raw)
        evidence = refine(
            self.t,
            1700,
            self.heads,
            self.raw,
            shift,
            self.ends,
            self.valid,
            count,
            level,
            parts,
            cost,
        )
        for old, new in zip(original, (self.heads, self.raw, self.valid, self.ends), strict=True):
            np.testing.assert_array_equal(old, new)
        np.testing.assert_array_equal(shift[~self.valid], 0)
        self.assertTrue(np.isfinite(shift).all())
        return evidence, shift

    def test_grade_and_song_effect_is_bounded_and_continuous(self):
        self.assertEqual(response(0.1, 10.8), -1)
        self.assertEqual(response(0.9, 10.8), 1)
        self.assertEqual(response(0.48, 10), 0)
        self.assertAlmostEqual(response(0.95, 8.55), 0.5)
        for grade in (7.5, 9.6):
            self.assertAlmostEqual(response(1, grade - 1e-6), response(1, grade + 1e-6), places=5)

    def test_inactive_grades_and_fewer_than_two_legal_tails(self):
        for level in (5.5, 7.5, 10.4):
            if level == 10.4:
                self.valid[:, 1:] = False
            evidence, shift = self.run_adjustment(level=level)
            self.assertEqual(evidence, (None, 0))
            np.testing.assert_array_equal(shift, 0)

    def test_neutral_band_and_saturation_join_continuously(self):
        for center, expected in ((0.30, -1), (0.44, 0), (0.52, 0), (0.66, 1)):
            with self.subTest(center=center):
                self.assertAlmostEqual(response(center, 10), expected)
                for delta in (-1e-8, 1e-8):
                    self.assertAlmostEqual(response(center + delta, 10), expected, places=6)

    def test_only_strong_eligible_heads_contribute_to_song_evidence(self):
        self.raw[0] = np.log([0.97, 0.01, 0.01, 0.01])
        (confidence, amount), shift = self.run_adjustment()
        self.assertAlmostEqual(confidence, 0.97)
        self.assertEqual(amount, 1)
        np.testing.assert_array_equal(shift[0], 0)
        np.testing.assert_array_equal(shift[-2:], 0)
        self.assertGreater(shift[1, 3], 0)
        self.assertLess(shift[1, 0], 0)
        self.assertAlmostEqual(self.run_adjustment(count=2)[0][0], (0.97 + 0.25) / 2)

    def test_diffuse_endings_can_ease_otherwise_busy_material(self):
        evidence, shift = self.run_adjustment()
        self.assertEqual(evidence, (0.25, -1.0))
        self.assertGreater(shift[0, 0], 0)
        self.assertLess(shift[0, 3], 0)
        # Exactly 300 ms and at the next onset. No duration or crossing bias.
        self.assertEqual(shift[0, 2], 0)

    def test_middle_concentration_is_neutral(self):
        self.raw[0] = np.log([0.48, 0.32, 0.14, 0.06])
        (_, amount), shift = self.run_adjustment()
        self.assertEqual(amount, 0.0)
        np.testing.assert_array_equal(shift, 0)

    def test_protect_melodic_handoffs_but_allow_phrase_final_to_ring(self):
        _, shift = self.run_adjustment(parts=[(2, (0, 1, 2))])
        np.testing.assert_array_equal(shift[:2], 0)
        self.assertLess(shift[2, 3], 0)

    def test_local_confidence_and_crossing_room_limit_the_shift(self):
        self.raw[1] = np.log([0.75, 0.15, 0.07, 0.03])
        _, lower = self.run_adjustment(cost=0.25)
        _, higher = self.run_adjustment(cost=0.35)
        np.testing.assert_allclose(higher[:, :3], lower[:, :3])
        self.assertAlmostEqual(higher[0, 3] - lower[0, 3], -0.10)
        self.assertAlmostEqual(higher[1, 3], 0.5 * higher[0, 3])

    def test_constant_logit_offset_and_tied_head_scores(self):
        self.raw[0] = np.log([0.97, 0.01, 0.01, 0.01])
        self.heads[1] = self.heads[0]
        before, delta = self.run_adjustment()
        self.raw += 1000
        after, other = self.run_adjustment()
        self.assertAlmostEqual(after[0], 0.97)
        self.assertAlmostEqual(before[0], after[0])
        np.testing.assert_allclose(delta, other)


if __name__ == "__main__":
    unittest.main()
