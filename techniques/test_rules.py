"""Run with python3 -B -m unittest discover -s techniques."""

import unittest
from collections import Counter
from itertools import combinations

from build import path_key
from geometry import D4, R8, R12, STENCILS, change, chords, family
from rules import Chart, assign
from taxonomy import TAGS


def make(groups, step=30, extra=(), tempo=400000):
    notes = list(extra)
    for i, v in enumerate(groups):
        if v is None:
            continue
        t = i * step if isinstance(step, int) else step[i]
        for p in [v] if isinstance(v, int) else v:
            notes.append((t, p, 0, -1))
    return Chart(
        dict(
            notes=sorted(notes),
            bars=list(range(0, 2000, 480)),
            beats=list(range(0, 2000, 120)),
            tempo=[[0, tempo]],
        )
    )


def found(*a, **kw):
    hits = make(*a, **kw).detect()
    assert all(k in TAGS and start <= end for k, start, end, _ in hits)
    return Counter(h[0] for h in hits)


class Geometry(unittest.TestCase):
    def test_all_pairs(self):
        pairs = list(combinations(range(16), 2))
        self.assertEqual(sum("knight" in chords(v) for v in pairs), 24)
        allowed = set(
            "adj_h adj_v skip_h skip_v end_h end_v diag knight far13 far22 far23 corner".split()
        )
        for pair in pairs:
            self.assertEqual(len(set(chords(pair)) & allowed), 1)

    def test_stencil_display(self):
        self.assertTrue(TAGS["h8"]["rule"].startswith("■□□■ / ■■■■ / ■□□■"))
        self.assertIn("h8", chords((0, 1, 2, 5, 9, 12, 13, 14)))

    def test_shapes(self):
        for k, shape in STENCILS.items():
            for i in range(8):
                ps = change(shape, i)
                self.assertEqual(family(ps), shape)
                self.assertIn(k, chords(ps))

    def test_permutation(self):
        for k in D4:
            self.assertEqual(sorted(k), list(range(16)))
        self.assertEqual(path_key((0, 1, 5, 6)), path_key((4, 5, 9, 10)))
        self.assertNotEqual(path_key((0, 1, 2, 6)), path_key((6, 2, 1, 0)))

    def test_off_by_one(self):
        self.assertNotIn("four_h", found([2, 3, 4, 5]))
        self.assertIn("four_h", found([0, 1, 2, 3], [0, 30, 61, 90]))
        self.assertNotIn("four_h", found([0, 1, 2, 3], [0, 30, 60, 108]))
        self.assertIn("four_v", found([12, 8, 4, 0]))
        self.assertIn("four_d", found([3, 6, 9, 12]))

    def test_sweeps(self):
        self.assertIn("double_four", found([(0, 3), (4, 7), (8, 11), (12, 15)]))
        self.assertIn("opposed", found([(0, 15), (1, 14), (2, 13)]))
        self.assertIn("embedded", found([0, (1, 15), 2]))
        self.assertNotIn("four_h", found([0, (1, 15), 2, 3]))
        self.assertIn("missing_step", found([0, 1, 3], [0, 30, 90]))
        self.assertNotIn("missing_step", found([0, 1, 3], [0, 30, 60]))

    def test_rings(self):
        for ring in (R8, R12):
            name = "ring" + str(len(ring))
            for seq in (ring, ring[::-1]):
                for i in range(len(seq)):
                    s = seq[i:] + seq[:i]
                    self.assertEqual(found(s)[name], 1)
                    self.assertEqual(found(s * 2)[name], 2)
                    self.assertNotIn(name, found(s[:-1]))
                    self.assertNotIn(name, found(s, 121))
                    self.assertEqual(found([(p, 6) for p in s])[name], 1)
        self.assertIn("box_turn", found([0, 1, 5, 4]))
        self.assertNotIn("ring8", found([0, 1, 5, 4]))

    def test_chord_vs_single(self):
        self.assertIn("diamond8", found([R8]))
        self.assertNotIn("ring8", found([R8]))
        self.assertNotIn("diamond8", found(R8))

    def test_repeated(self):
        self.assertEqual(found([0, 1, 2, 0, 1, 2], 120)["repeat_unit"], 1)
        self.assertNotIn("repeat_unit", found([0, 1, 2, 0, 1, 3], 120))

    def test_grid(self):
        self.assertIn("sixteenth", found(range(6), 30))
        self.assertIn("eighth", found(range(6), 30, tempo=200000))
        self.assertIn("triplet", found(range(4), 40))
        self.assertIn("swing", found(range(5), [0, 80, 120, 200, 240]))
        self.assertIn("offbeat", found(range(4), [60, 180, 300, 420]))
        self.assertNotIn("offbeat", found(range(4), 120))

    def test_bars(self):
        self.assertIn("bar_copy", found([0, 1, 2, 3] * 2, 120))
        self.assertIn("bar_mirror", found([0, 1, 2, 3, 3, 2, 1, 0], 120))
        self.assertNotIn("bar_mirror", found([0, 1, 2, 3] * 2, 120))

    def test_mix(self):
        frames = [12, 1, (13, 2), None, 14, 3, 15, 0] * 2
        self.assertIn("mix_rail_long", found(frames, 60))
        self.assertNotIn("mix_rail_long", found(frames[:8], 60))
        self.assertNotIn("mix_rail", found([(12, 0), (13, 1), (14, 2), (15, 3)], 120))

    def test_occupancy(self):
        z = found([1, None, 1], 60, [(0, 0, 120, 1)])
        self.assertIn("mixed_head", z)
        self.assertIn("release_tap", z)
        self.assertNotIn("hold_tap", z)
        self.assertNotIn("tail_tap", z)
        self.assertIn("tail_tap", found([None, 1], 60, [(0, 0, 120, 1)]))

    def test_hold_slide(self):
        z = found([None, 4, 5, 6, 7], 30, [(0, 0, 180, 3)])
        self.assertIn("hold_slide", z)
        self.assertIn("hold_travel", z)
        self.assertNotIn("hold_slide", found([None, 4, 5, 6], 30, [(0, 0, 90, 3)]))

    def test_nested(self):
        z = found([], extra=[(0, 0, 400, 1), (20, 15, 200, 14)])
        self.assertIn("nested", z)
        self.assertIn("overlap", z)
        self.assertIn("stagger_end", z)
        self.assertNotIn("relay", z)

    def test_relay(self):
        z = found([], extra=[(0, 3, 100, 2), (100, 15, 200, 14)])
        self.assertIn("relay_swap", z)
        self.assertNotIn("overlap", z)
        self.assertNotIn("relay_swap", found([], extra=[(0, 3, 100, 2), (101, 15, 200, 14)]))

    def test_release_silhouette(self):
        extra = [(0, p, 120, p ^ 2) for p in [0, 3, 4, 7, 8, 11]]
        z = found([(5, 6)], [120], extra)
        self.assertIn("release_h", z)
        self.assertNotIn("h8", z)
        self.assertNotIn("release_h", found([(5, 6)], [121], extra))

    def test_static(self):
        self.assertTrue(assign((0, 12))[1])
        self.assertFalse(assign((0, 3))[1])
        self.assertTrue(assign((0, 9))[2])
        self.assertFalse(assign((0, 4))[2])
        self.assertTrue(assign(tuple(range(11)))[3])

    def test_empty(self):
        self.assertEqual(found([]), {})


if __name__ == "__main__":
    unittest.main()
