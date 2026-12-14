"""Regression cases for cooldown saturation before the panel layout step."""

import unittest
from copy import deepcopy

import numpy as np

from arrange import budget_capacity
from v11.texture import capacity
from v12 import GRACE
from v12.budget import allocate


class ReservationTests(unittest.TestCase):
    def solve(self, t, k, r, accent=None):
        a = np.arange(len(t)) if accent is None else accent
        before = deepcopy(r)
        (ts, sizes, ends, ids), report = allocate(np.asarray(t), np.asarray(k), r, a)
        self.assertEqual(r, before)
        self.assertEqual(ts, list(t))
        self.assertEqual(ids, list(range(len(t))))
        self.assertEqual(report["unplaced_attacks"], 0)
        self.assertEqual([bool(row) for row in r], [bool(row) for row in ends])
        self.assertTrue(all(1 <= n <= old for n, old in zip(sizes, k, strict=True)))
        self.assertTrue(all(x == y[: len(x)] for x, y in zip(ends, r, strict=True)))
        p = dict(times=ts, releases=ends, release_grace=GRACE)
        self.assertGreaterEqual(capacity(p, np.asarray(sizes)).min(), 0)
        return sizes, ends, report

    def test_chords_cannot_erase_later_attacks(self):
        t = np.arange(15) * 20
        k = [3, 2] + [1] * 13
        sizes, _, report = self.solve(t, k, [[] for _ in t])
        self.assertEqual(sizes, [1, 2] + [1] * 13)
        self.assertEqual(report["reserved_attacks"], 2)

    def test_later_pair_has_priority_over_earlier_chord(self):
        t = np.arange(15) * 20
        k = [3] + [1] * 13 + [2]
        r = [[] for _ in t]
        r[-1] = [550, 550]
        sizes, end, report = self.solve(t, k, r, -t)
        self.assertEqual(end[-1], r[-1])
        self.assertEqual(sizes[0], 1)
        self.assertEqual(report["reduced_longs"], 0)

    def test_grace_consumes_a_panel_beyond_cooldown(self):
        t = np.r_[0, 370 + np.arange(15) * 20]
        k = [2] + [1] * 15
        for tail, allowed in ((637, 2), (638, 1)):
            r = [[tail, tail]] + [[] for _ in t[1:]]
            sizes, ends, report = self.solve(t, k, r)
            self.assertEqual(len(ends[0]), allowed)
            self.assertEqual(sizes[0], 2)
            self.assertEqual(report["reduced_longs"], 2 - allowed)

    def test_exact_cooldown_is_free(self):
        t = np.r_[0, 29 + np.arange(15) * 20]
        k = [2] + [1] * 15
        sizes, _, report = self.solve(t, k, [[] for _ in t])
        self.assertEqual(sizes, k)
        self.assertEqual(report["reserved_attacks"], 0)

    def test_unplaceable_singles_are_reported(self):
        t = np.arange(17) * 18
        k = np.ones(17, int)
        r = [[] for _ in t]
        allocated, report = allocate(t, k, r, np.arange(17))
        self.assertEqual(allocated, budget_capacity(t, k, r))
        self.assertEqual(report["unplaced_attacks"], 1)

    def test_saturation_preserves_the_only_hold_and_a_later_phrase(self):
        t = np.r_[np.arange(17) * 18, 1000 + np.arange(15) * 20]
        k = np.ones(len(t), int)
        k[17] = 4
        r = [[] for _ in t]
        r[16] = [590]
        (times, sizes, rows, kept), info = allocate(t, k, r, np.zeros(len(t)))
        self.assertEqual(info["unplaced_attacks"], 1)
        self.assertEqual(info["reserved_attacks"], 3)
        self.assertEqual(rows[kept.index(16)], [590])
        self.assertIn(31, kept)
        self.assertEqual(sizes[kept.index(17)], 2)
        p = dict(times=times, releases=rows, release_grace=GRACE)
        self.assertGreaterEqual(capacity(p, np.asarray(sizes)).min(), 0)

    def test_many_legal_windows(self):
        rng = np.random.default_rng(1841)
        for _ in range(80):
            t = np.cumsum(rng.integers(20, 38, size=60))
            k = rng.integers(1, 5, size=len(t))
            r = [[] for _ in t]
            for i in range(0, len(t), 23):
                r[i] = [int(t[i] + 460)] * min(2, k[i])
            self.solve(t, k, r)


if __name__ == "__main__":
    unittest.main()
