"""Counterexamples for frame-only routing. No recordings or weights required."""

import random
import unittest
from itertools import combinations, groupby
from unittest.mock import patch

import numpy as np

from core import SEED

from assessment import playback_checks
from v11.ergonomics import contacts
from v11.test_v11 import chart
from v12 import GRACE
from v12.generate import verify
from v12.hands import audit, effort, partitions, passages, solve
from v12.repair import Layout, conflicts, exchanges, finish


def hit(t, p, e=0):
    return [t, p, e, (p ^ 1) if e else -1]


def enumerated(notes):
    """An independent exhaustive oracle on short, unique-panel phrases."""
    for owner in range(1 << len(notes)):
        ok = True
        for t in sorted({n[0] for n in notes}):
            active = [
                (i, p)
                for i, (a, p, e, _) in enumerate(notes)
                if a == t or (a < t and e and e + GRACE >= t)
            ]
            for hand in (0, 1):
                keys = [p for i, p in active if (owner >> i & 1) == hand]
                if len(keys) > 5 or any(
                    (p // 4 - q // 4) ** 2 + (p % 4 - q % 4) ** 2 > 5 for p, q in combinations(keys, 2)
                ):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return True
    return False


class HandTests(unittest.TestCase):
    def test_wide_reach_costs_more_when_both_hands_are_pinned(self):
        anchor, other = 1 << 9, 1 << 2
        wide, near = anchor | (1 << 0), anchor | (1 << 8)
        both = anchor | other
        self.assertGreater(effort(wide, other, both), effort(wide, other, anchor))
        self.assertEqual(effort(near, other, both), effort(near, other, anchor))
        self.assertEqual(effort(wide, other, 0), 0.0)

    def test_tail_is_a_contact_even_when_the_panel_is_not_reused(self):
        # Top right and bottom left are held up to a new top-left pair.
        notes = [hit(100, 3, 400), hit(100, 12, 400), hit(400, 0), hit(400, 1)]
        self.assertFalse(contacts(notes)["unresolved"])
        self.assertEqual(audit(notes)[0], [(400, "span")])
        self.assertFalse(audit([*notes[:2], hit(413, 0), hit(413, 1)])[0])

    def test_owner_may_not_switch_between_individually_legal_chords(self):
        # The bottom-row pair forces both holds onto one hand. The next
        # pair needs them on separate hands even though each frame fits.
        notes = [
            hit(100, 2, 500),
            hit(100, 4, 500),
            hit(200, 12),
            hit(200, 14),
            hit(300, 8),
            hit(300, 11),
        ]
        self.assertEqual(audit(notes), ([(300, "owner")], []))
        self.assertFalse(enumerated(notes))
        self.assertFalse(contacts(notes)["unresolved"])
        for frame in next(passages(notes)):
            self.assertTrue(partitions(sum(1 << notes[i][1] for i in frame.ids)))
        layout = Layout(notes, set())
        layout.repair("EXT")
        self.assertTrue(enumerated(layout.output()))

    def test_restrike_boundary_and_tip(self):
        for gap in (0, GRACE, GRACE + 1):
            notes = [hit(50, 3, 500), hit(500 + gap, 3)]
            self.assertEqual(bool(audit(notes)[0]), gap <= GRACE)
        # A tap on an arrow tip is not a second finger on the held head.
        self.assertFalse(audit([hit(50, 3, 500), hit(150, 2)])[0])

    def test_grace_and_cooldown_are_separate_in_the_reservation_graph(self):
        notes = [hit(0, 0), hit(0, 1, 500), hit(308, 2), hit(309, 3), hit(512, 4), hit(513, 5)]
        edges = conflicts(notes)
        self.assertIn(2, edges[0])
        self.assertNotIn(3, edges[0])
        self.assertIn(4, edges[1])
        self.assertNotIn(5, edges[1])
        colors = [n[1] for n in notes]
        for move in exchanges(colors, edges, range(len(notes))):
            changed = [move.get(i, p) for i, p in enumerate(colors)]
            self.assertTrue(all(changed[i] != changed[j] for i, row in enumerate(edges) for j in row))

    def test_exact_paths_match_exhaustive_ownership(self):
        rng = random.Random(SEED)
        for _ in range(180):
            keys = rng.sample(range(16), rng.randint(3, 8))
            notes = []
            for p in keys:
                t = rng.choice([50, 150, 250, 350])
                end = t + rng.choice([95, 100, 205, 300]) if rng.random() < 0.45 else 0
                notes.append(hit(t, p, end))
            notes.sort()
            faults, path = audit(notes)
            self.assertEqual(not faults, enumerated(notes), notes)
            if faults:
                self.assertEqual(path, [])
                continue
            owned = {}
            for (_, group), (t, left, right, _) in zip(
                groupby(notes, lambda n: n[0]), path, strict=True
            ):
                self.assertEqual(left & right, 0)
                owned = {p: (e, hand) for p, (e, hand) in owned.items() if e + GRACE >= t}
                for _, p, e, _ in group:
                    owned[p] = (e if e else t - GRACE, left >> p & 1)
                self.assertEqual(left | right, sum(1 << v for v in owned))
                self.assertTrue(all(left >> p & 1 == hand for p, (_, hand) in owned.items()))

    def test_stale_release_does_not_hide_recent_travel(self):
        # The preceding head was long ago, its release is recent.
        block = next(passages([hit(0, 0, 700), hit(717, 15)]))
        self.assertEqual(block[-1].recent, ((0, 17),))
        self.assertFalse(solve(block, [0, 15]).faults)

    @patch("v11.ergonomics.angle_prior", return_value=np.zeros((16, 16)))
    def test_repairs_preserve_locked_times_and_roundtrip(self, _):
        notes = [hit(90, 0, 500), hit(90, 15, 500), hit(500, 12), hit(500, 13)]
        c = chart(notes)
        p = dict(c, times=[90, 500], counts=[2, 2], releases=[[500, 500], []], release_grace=GRACE)
        with self.assertRaisesRegex(ValueError, "continuous"):
            verify(p, c)
        fixed, info = finish(c, p)
        self.assertGreater(info["panel_changes"], 0)
        self.assertFalse(info["path_faults"])
        self.assertFalse(info["tip_blocked"])
        self.assertTrue(playback_checks(fixed))
        verify(p, fixed)
        with self.assertRaisesRegex(ValueError, "locked plan"):
            verify(dict(p, times=[91, 500]), fixed)
        self.assertEqual(c["notes"], notes)

    def test_tap_chord_needing_two_exchanges(self):
        notes = [hit(120, p) for p in (0, 3, 12, 15)]
        fixed, info = finish(chart(notes), dict(counts=[4]))
        self.assertEqual(info["panel_changes"], 2)
        self.assertEqual(audit(fixed["notes"])[0], [])
        self.assertTrue(all(e == 0 and q == -1 for _, _, e, q in fixed["notes"]))


if __name__ == "__main__":
    unittest.main()
