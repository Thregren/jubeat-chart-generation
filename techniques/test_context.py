"""Threshold checks, adversarial ties, monotonic penalties and exhaustive DP reference."""

import itertools
import unittest

from handoff import compare, options, phrases
from test_rules import found, make


class Context(unittest.TestCase):
    def test_slow(self):
        self.assertIn("same_key_slow", found([3, 3], 310))
        self.assertNotIn("same_key_slow", found([3, 3], 601))
        self.assertNotIn("same_key_slow", found([3, 3], 180))
        self.assertIn("same_chord_slow", found([(2, 3), (2, 3)], 360))
        self.assertIn("abab_slow", found([3, 6, 3, 6], 190))
        self.assertNotIn("abab_slow", found([3, 6, 3, 6], 120))
        self.assertNotIn("abab_slow", found([3, 6, 3, 6], [0, 200, 415, 650]))

    def test_offsets(self):
        self.assertIn("offset_hit", found([0, 1, 2, 3], [0, 30, 39, 71]))
        self.assertNotIn("offset_hit", found([0, 1, 2, 3], [0, 30, 40, 71]))
        self.assertNotIn("offset_hit", found([0, 1, 2, 3], 8))

    def test_late(self):
        ts = list(range(0, 10500, 150)) + list(range(10500, 11700, 30))
        seq = [i % 16 for i in range(len(ts))]
        self.assertIn("late_peak", found(seq, ts))
        self.assertNotIn("late_peak", found(seq, [ts[-1] - v for v in reversed(ts)]))
        self.assertNotIn("peak4", found(list(range(16)) * 24, 30))

    def test_handoff_ambiguity(self):
        seq = [(i * 210, p, (i + 1) * 210, p ^ 1) for i, p in enumerate((0, 3, 15, 0))]
        z = make([], extra=seq)
        segment = next(phrases(z))
        self.assertEqual(
            compare(segment, 5), (12, 9, frozenset(), frozenset({(420, 15, 630), (210, 3, 420)}))
        )
        self.assertEqual(found([], extra=seq)["swap_option"], 2)
        self.assertNotIn("swap_path", found([], extra=seq))
        self.assertEqual(compare(segment, 5, 12)[:2], (12, 12))

    def test_handoff_unique(self):
        f = [15] * 5 + [(12, 13)] * 6 + [15] * 5
        e = [(0, 0, len(f) * 360, 1)]
        self.assertEqual(found(f, 360, extra=e)["swap_path"], 1)
        self.assertNotIn("swap_option", found(f, 360, extra=e))

    def test_handoff_boundary(self):
        def groups(gap):
            return list(phrases(make([], extra=[(0, 0, 210, 1), (210 + gap, 12, 450, 13)])))

        self.assertEqual(len(groups(2)), 1)
        self.assertEqual(len(groups(3)), 2)
        self.assertEqual(len(list(phrases(make([], extra=[(0, 0, 210, 1), (210, 0, 420, 1)])))), 0)

    def test_against_enumeration(self):
        # Independent trajectory enumeration over every per-frame hand partition.
        for chain in itertools.permutations((0, 3, 12, 15)):
            z = make([], extra=[(i * 180, p, (i + 1) * 180, p ^ 1) for i, p in enumerate(chain)])
            seq = next(phrases(z))
            sets = [sum(1 << p for p in nodes) for _, _, nodes in seq]
            states = [options(ps, h, 5) for (_, ps, _), h in zip(seq, sets)]
            for penalty in (3, 6, 9):
                scores = []
                for route in itertools.product(*states):
                    swaps = []
                    for i in range(1, len(route)):
                        change = (route[i - 1][0] ^ route[i][0]) & sets[i - 1] & sets[i]
                        swaps.extend(v for p, v in seq[i][2].items() if change >> p & 1)
                    scores.append(
                        (sum(v for _, v in route) + penalty * len(swaps), frozenset(swaps))
                    )
                rigid = min(v for v, swaps in scores if not swaps)
                free = min(v for v, _ in scores)
                best = [s for v, s in scores if v == free]
                self.assertEqual(
                    compare(seq, 5, penalty),
                    (rigid, free, frozenset.intersection(*best), frozenset.union(*best)),
                )


if __name__ == "__main__":
    unittest.main()
