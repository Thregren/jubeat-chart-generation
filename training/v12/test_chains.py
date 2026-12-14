"""Musical support, invariants, and actual detection of sustained phrases."""

import unittest
from copy import deepcopy

import numpy as np

from core import SEED

from v11.hold_moves import shape
from v11.test_v11 import bare, chart
from v12.chains import (
    answer,
    ends_for,
    line_share,
    propose,
    realized,
    reserve,
    responses,
    variation,
    windows,
)
from v12.hands import audit
from v12.intensity import untangle


class ShapePreferenceTests(unittest.TestCase):
    def test_no_evidence_never_creates_a_new_shape(self):
        for slot in ("BSC", "ADV", "EXT"):
            self.assertEqual(line_share(slot, dict(line=0, alternate=0)), 0)
            self.assertEqual(line_share(slot, dict(line=0, alternate=0.4)), 0)
            self.assertEqual(line_share(slot, dict(line=0.2, alternate=0)), 1)

    def test_partial_compensation_keeps_both_shapes_available(self):
        target = dict(line=0.12, alternate=0.36)
        a = line_share("ADV", target)
        b = line_share("EXT", target)
        self.assertTrue(0.25 < b < a < 0.5)
        self.assertAlmostEqual(a, line_share("ADV", dict(line=0.06, alternate=0.18)))
        self.assertEqual(target, dict(line=0.12, alternate=0.36))


def passage():
    p = bare([100, 220, 340, 820, 1300], [[220], [], [], [940], [1420]], "ADV")
    p.update(level=8, accent=np.arange(5), hand_room=[4] * 5)
    head = np.array([1, -0.1, -0.2, -0.3, -0.4])
    ends = np.array(p["times"])[:, None] + np.array([60, 120, 240])
    d = np.tile([-1.0, 0.0, -2.0], (5, 1))
    return p, (head, d, ends, np.ones_like(ends, bool))


class TimingTests(unittest.TestCase):
    def test_offbeats_can_differ_while_long_heads_keep_their_pulse(self):
        p = bare([100, 160, 220, 340, 400, 460], [[220], [], [], [460], [], []], "EXT")
        p["level"] = 9.5
        self.assertIn((0, 2, 3, 5), windows(p))
        p["times"][2] += 4  # 124 and 116 ticks are too far apart.
        self.assertNotIn((0, 2, 3, 5), windows(p))

    def test_longer_phrase_needs_existing_support(self):
        t = list(range(100, 940, 120))
        p = bare(t, [[a + 120] for a in t], "ADV")
        self.assertIn(tuple(range(7)), windows(p, longest=7))
        self.assertNotIn(tuple(range(7)), windows(p))
        p["releases"][2:] = [[] for _ in range(5)]
        self.assertNotIn(tuple(range(7)), windows(p, longest=7))

    def test_accept_beat_and_eighth_note_runs_not_an_uneven_triple(self):
        p, _ = passage()
        self.assertEqual(list(windows(p)), [(0, 1, 2)])
        p["times"][:3] = [100, 160, 220]
        self.assertEqual(list(windows(p)), [(0, 1, 2)])
        p["times"][1] = 172
        self.assertFalse(list(windows(p)))
        p["times"][:3] = [100, 170, 240]
        self.assertFalse(list(windows(p)))

    def test_skip_intervening_taps_only_on_expert_ratings(self):
        t = [100, 160, 220, 280, 340]
        p = bare(t, [[220], [], [340], [], []], "EXT")
        p["level"] = 9.0
        self.assertIn((0, 2, 4), windows(p))
        for slot, level in [("ADV", 8.0), ("EXT", 7.0)]:
            self.assertNotIn((0, 2, 4), windows(dict(p, slot=slot, level=level)))
        p["releases"][1] = [210]
        self.assertNotIn((0, 2, 4), windows(p))
        p["releases"][1] = []
        p["counts"][1] = 2
        self.assertNotIn((0, 2, 4), windows(p))

    def test_exchange_preserves_start_grid_polyphony_and_solo_count(self):
        p, scores = passage()
        original = deepcopy(p)
        q, _ = propose(p, scores)
        self.assertEqual(q["hold_intent"]["frames"], [0, 1, 2])
        self.assertEqual(q["releases"], [[220], [340], [460], [], []])
        self.assertEqual(q["counts"], p["counts"])
        self.assertEqual(q["times"], p["times"])
        self.assertEqual(sorted(map(len, q["releases"])), sorted(map(len, p["releases"])))
        self.assertEqual(p["releases"], original["releases"])
        self.assertNotIn("hold_intent", p)
        self.assertIsNone(propose(q, scores))

    def test_no_trade_against_stronger_evidence_or_a_shared_role(self):
        p, scores = passage()
        self.assertIsNone(propose(p, scores, {(820, 940)}))
        scores[0][2] = -5.0
        self.assertIsNone(propose(p, scores))
        scores[0][2] = -0.2
        scores[0][3:] = 4.0
        self.assertIsNone(propose(p, scores))

    def test_no_trade_without_valid_release_or_over_a_protected_interval(self):
        p, scores = passage()
        scores[3][1, :2] = False
        self.assertIsNone(ends_for(p, (0, 1, 2), scores))
        self.assertIsNone(propose(p, scores))
        scores[3][:] = True
        scores[1][1, :2] = -9.0
        self.assertIsNone(propose(p, scores))
        scores[1][1, 1] = 0
        p["releases"][0] = [340]
        self.assertIsNone(propose(p, scores, {(100, 340)}))
        self.assertIsNotNone(propose(p, scores))

    def test_overlapping_prior_hold_cannot_supply_a_free_hand(self):
        p, scores = passage()
        p["times"] = [5, 100, 220, 340, 820, 1300]
        p["releases"] = [[301]] + p["releases"]
        p["counts"] = [1] * 6
        p["accent"] = np.arange(6)
        scores = tuple(np.concatenate((s[:1], s)) for s in scores)
        self.assertIsNone(propose(p, scores, {(5, 301)}))


class RealizationTests(unittest.TestCase):
    def test_three_and_four_note_shapes_are_recognized_in_their_own_window(self):
        rng = np.random.default_rng(SEED)
        for key in ("hold_alternate", "hold_line"):
            for n in range(3, 8 if key == "hold_alternate" else 5):
                t = [100 + 120 * i for i in range(n)]
                for _ in range(12):
                    points = shape(key, n, rng)
                    self.assertEqual(len(set(points)), n)
                    notes = [[a, p, a + 120, p ^ 4] for a, p in zip(t, points, strict=True)]
                    self.assertFalse(audit(notes)[0])
                    p = dict(times=t, hold_intent=dict(automatic=True, tag=key, frames=list(range(n))))
                    self.assertEqual(realized(chart(notes), p), n - 2)
                    self.assertEqual(realized(chart(notes), dict(p, times=[x + 1 for x in t])), 0)

    def test_no_credit_for_a_missing_chain_or_an_explicit_hint(self):
        c = chart([[100, 0, 220, 4], [220, 1, 340, 5], [340, 7, 460, 3]])
        intent = dict(automatic=True, tag="hold_line", frames=[0, 1, 2])
        self.assertEqual(realized(c, dict(times=[100, 220, 340], hold_intent=intent)), 0)
        self.assertEqual(realized(c, dict(hold_intent=dict(intent, automatic=False))), 0)

    def test_reservations_do_not_mutate_the_parent_or_consume_a_chord(self):
        p, _ = passage()
        q = reserve(p, [0, 1, 2])
        self.assertEqual(q["hand_room"], [1, 1, 1, 4, 4])
        self.assertEqual(p["hand_room"], [4] * 5)
        p["counts"][1] = 2
        with self.assertRaises(ValueError):
            reserve(p, [0, 1, 2])

    def test_first_candidate_and_manual_motif_both_keep_the_base(self):
        def blank(p, request=None, seed=None):
            return dict(p, guide={}, returns=[], replies=[], picked=request)

        p, scores = passage()
        v, _ = propose(p, scores)
        v["hold_intent"].update(automatic=True, tag="hold_line")
        p["chain_option"] = v
        first = variation(p, 0, None, SEED, blank)
        self.assertEqual(first["releases"], p["releases"])
        manual = variation(p, 1, "rect", SEED, blank)
        self.assertEqual(manual["releases"], p["releases"])
        self.assertEqual(manual["picked"], "rect")
        alt = variation(p, 1, None, SEED, blank)
        self.assertEqual(alt["releases"], v["releases"])
        self.assertEqual(alt["hold_hint"]["tag"], "hold_line")
        self.assertEqual(set(alt["guide"]), {0, 1, 2})


class ReturningPhraseTests(unittest.TestCase):
    def setUp(self):
        t = [100, 220, 340, 1540, 1660, 1780]
        p = bare(t, [[a + 120] for a in t], "ADV")
        p.update(
            level=8, accent=np.ones(6), hand_room=[4] * 6, context=np.tile(np.eye(3), (2, 1)), end=2010
        )
        p["hold_intent"] = dict(frames=[0, 1, 2], changes=[], tag="hold_line", automatic=True)
        self.p = p
        self.scores = (np.zeros(6), np.zeros((6, 1)), np.array(p["releases"]), np.ones((6, 1), bool))

    def test_same_meter_alone_cannot_justify_a_repeat(self):
        p = self.p
        self.assertEqual(set(responses(p, [0, 1, 2])), {(3, 4, 5)})
        self.assertFalse(responses(dict(p, context=np.zeros((6, 3))), [0, 1, 2]))
        p["context"][3:] *= -1
        self.assertIs(answer(p, self.scores, (), 6), p)

    def test_exclude_off_phase_or_overlapping_answer(self):
        p = self.p
        p["times"][3:] = [a + 30 for a in p["times"][3:]]
        self.assertFalse(responses(p, [0, 1, 2]))
        p["times"][3:] = [a - 30 for a in p["times"][3:]]
        p["releases"][2] = [1540]
        self.assertFalse(responses(p, [0, 1, 2]))

    def test_response_reserves_the_same_panels_and_counts_only_actual_hits(self):
        def blank(p, request=None, seed=None):
            return dict(p, guide={}, returns=[], replies=[])

        q = answer(self.p, self.scores, (), 6)
        self.assertNotIn("answer", self.p["hold_intent"])
        self.assertEqual(q["hold_intent"]["answer"], [3, 4, 5])
        plan = dict(self.p, chain_option=q)
        v = variation(plan, 1, None, SEED, blank)
        self.assertEqual(v["reserved_frames"], tuple(range(6)))
        self.assertEqual([v["guide"][i] for i in range(3)], [v["guide"][i] for i in range(3, 6)])
        notes = [[t, v["guide"][i], t + 120, v["guide"][i] ^ 4] for i, t in enumerate(v["times"])]
        self.assertEqual(realized(chart(notes), v), 2)
        self.assertEqual(realized(chart(notes[:3]), v), 1)


class SeparationTests(unittest.TestCase):
    def test_supported_nested_handoff_keeps_all_attacks(self):
        p = bare([100, 340, 820], [[700], [580], []], "EXT")
        p.update(level=9.5)
        q = untangle(p, {100: {700: 0, 340: 0.1}})
        self.assertEqual(q["releases"], [[340], [580], []])
        self.assertEqual(p["releases"][0], [700])
        self.assertEqual(q["counts"], p["counts"])
        self.assertEqual(q["times"], p["times"])

    def test_preserve_unison_resolutions_and_real_counterpoint(self):
        p = bare([100, 340, 460, 800], [[610], [700], [], []], "EXT")
        p.update(level=10)
        for end in (610, 700):
            p["releases"][1] = [end]
            self.assertEqual(untangle(p, {100: {610: 0, 340: 0}})["releases"], p["releases"])

    def test_no_weak_exit_tiny_stubs_or_blanket_cut_on_basic(self):
        p = bare([100, 340, 820], [[700], [580], []], "ADV")
        for choices in ({}, {340: 4}, {140: 0}, {325: 0}):
            self.assertEqual(untangle(p, {100: {700: 0, **choices}})["releases"], p["releases"])
        q = dict(p, slot="BSC")
        self.assertIs(untangle(q, {100: {700: 0, 340: 0.1}}), q)


if __name__ == "__main__":
    unittest.main()
